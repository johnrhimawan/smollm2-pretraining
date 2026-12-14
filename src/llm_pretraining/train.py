"""Training loop.

Run on one GPU (or the CPU) with
    python -m llm_pretraining.train configs/360m.yaml
and on several GPUs of one node with
    torchrun --nproc_per_node=2 -m llm_pretraining.train configs/360m.yaml
Settings can be overridden on the command line as ``key=value``.

One update uses ``windows_per_update`` context windows. They are split evenly
between the GPUs, and each GPU works through its share in micro-batches of
``micro_batch_size``, adding up gradients before the optimiser step.

A run lives in ``out_dir/run_name``. Starting a run whose directory already
holds a checkpoint resumes from the newest one. Because the data order and the
learning rate are functions of the step number, a resumed run continues exactly
as an uninterrupted one would. A session can also stop early, after saving a
checkpoint: on a termination signal, or at its time or step limit. Either way
the process exits with status 0 and ``status.json`` in the run directory says
whether the run has finished. (A non-zero status would make torchrun treat the
stop as a crash and kill the other processes.)
"""

import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel

from llm_pretraining.data.loader import TrainingOrder, WindowReader
from llm_pretraining.model import Llama, build_model


@dataclass
class TrainConfig:
    run_name: str
    model: str  # a key of model.MODEL_SIZES
    data_dir: str  # output directory of pack_dataset
    out_dir: str  # the run's log goes to out_dir/run_name
    max_steps: int
    windows_per_update: int
    micro_batch_size: int  # windows per forward/backward pass on one GPU
    peak_lr: float
    warmup_steps: int
    final_lr_fraction: float = 0.1
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    grad_clip: float = 1.0
    seed: int = 0
    compile: bool = False
    log_every: int = 10
    eval_every: int = 500
    eval_batch_size: int = 32
    checkpoint_every: int = 500
    keep_checkpoints: int = 3
    # Stop early, after saving a checkpoint, once this session has run this long
    # or this many updates (0 = no limit). A later session resumes the run.
    session_hours: float = 0.0
    session_steps: int = 0
    wandb_project: str = ""  # empty = no Weights & Biases logging


# Settings that may differ between the sessions of one run without changing its result.
SESSION_SETTINGS = {
    "out_dir",
    "data_dir",
    "micro_batch_size",
    "compile",
    "log_every",
    "eval_every",
    "eval_batch_size",
    "checkpoint_every",
    "keep_checkpoints",
    "session_hours",
    "session_steps",
    "wandb_project",
}


def save_checkpoint(run_dir: Path, step: int, model, optimizer, config: TrainConfig) -> Path:
    """Write the state after ``step`` updates, then delete all but the newest few.

    The file is written under a temporary name and renamed, so a job killed
    mid-write never leaves a truncated file under a checkpoint's name.
    """
    directory = run_dir / "checkpoints"
    directory.mkdir(exist_ok=True)
    path = directory / f"step_{step:08d}.pt"
    temporary = path.with_suffix(".tmp")
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(config),
    }
    torch.save(state, temporary)
    temporary.rename(path)
    checkpoints = sorted(directory.glob("step_*.pt"))
    old_checkpoints = (
        checkpoints[: -config.keep_checkpoints] if config.keep_checkpoints > 0 else checkpoints
    )
    for old in old_checkpoints:
        old.unlink()
    return path


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = sorted((run_dir / "checkpoints").glob("step_*.pt"))
    return checkpoints[-1] if checkpoints else None


def load_checkpoint(path: Path, model, optimizer, config: TrainConfig, device) -> int:
    """Restore model and optimiser; return the number of updates already done."""
    state = torch.load(path, map_location=device, weights_only=True)
    current = asdict(config)
    changed = {
        key: (saved, current.get(key))
        for key, saved in state["config"].items()
        if key not in SESSION_SETTINGS and saved != current.get(key)
    }
    if changed:
        raise SystemExit(f"{path} was written with different settings (saved, now): {changed}")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    return state["step"]


def load_config(path: str, overrides: list[str]) -> TrainConfig:
    values = yaml.safe_load(Path(path).read_text())
    types = {f.name: f.type for f in fields(TrainConfig)}
    for override in overrides:
        key, value = override.split("=", 1)
        if key not in types:
            raise SystemExit(f"unknown setting: {key}")
        values[key] = yaml.safe_load(value)
    # YAML reads a number written without a decimal point, such as 3e-4, as text.
    for key, kind in types.items():
        if kind is float and key in values:
            values[key] = float(values[key])
    config = TrainConfig(**values)
    config.data_dir = os.path.expandvars(config.data_dir)
    config.out_dir = os.path.expandvars(config.out_dir)
    return config


def learning_rate(step: int, config: TrainConfig) -> float:
    """Linear warmup to the peak, then cosine decay to a fraction of it."""
    if step < config.warmup_steps:
        return config.peak_lr * (step + 1) / config.warmup_steps
    progress = (step - config.warmup_steps) / max(1, config.max_steps - config.warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return config.peak_lr * (config.final_lr_fraction + (1.0 - config.final_lr_fraction) * cosine)


def build_optimizer(model: Llama, config: TrainConfig, device: torch.device) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices (including the embedding) but not on norm gains."""
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    gains = [p for p in model.parameters() if p.dim() < 2]
    groups = [
        {"params": matrices, "weight_decay": config.weight_decay},
        {"params": gains, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=config.peak_lr,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
        fused=device.type == "cuda",
    )


def loss_on(model, windows: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Mean next-token cross-entropy over a batch of (T + 1)-token windows."""
    windows = windows.to(device, non_blocking=True)
    inputs, targets = windows[:, :-1], windows[:, 1:]
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(inputs)
    # The loss is computed in float32: bf16 is too coarse for a log-softmax over 49,152 entries.
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())


@torch.no_grad()
def evaluate(model, reader: WindowReader, n_windows: int, batch_size: int, device) -> float:
    """Mean loss per token over the first ``n_windows`` windows of a split."""
    model.eval()
    total = 0.0
    for start in range(0, n_windows, batch_size):
        ids = torch.arange(start, min(start + batch_size, n_windows)).numpy()
        total += loss_on(model, reader.read(ids), device).item() * len(ids)
    model.train()
    return total / n_windows


def train(config: TrainConfig) -> dict:
    # torchrun starts one process per GPU and tells each its rank through the environment.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world_size > 1
    if distributed:
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    windows_per_gpu, remainder = divmod(config.windows_per_update, world_size)
    micro_batches, remainder2 = divmod(windows_per_gpu, config.micro_batch_size)
    if remainder or remainder2 or micro_batches == 0:
        raise SystemExit(
            f"windows_per_update={config.windows_per_update} must be a multiple of "
            f"GPUs ({world_size}) x micro_batch_size ({config.micro_batch_size})"
        )

    # The same seed on every process, so that all of them build identical initial weights.
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high")
    raw_model = build_model(config.model).to(device)
    model = torch.compile(raw_model) if config.compile else raw_model
    evaluation_model = model
    if distributed:
        # Averages gradients across processes during backward().
        model = DistributedDataParallel(model, device_ids=[device.index])
    optimizer = build_optimizer(raw_model, config, device)

    run_dir = Path(config.out_dir) / config.run_name
    start_step = 0
    resumed_from = latest_checkpoint(run_dir)
    if resumed_from is not None:
        start_step = load_checkpoint(resumed_from, raw_model, optimizer, config, device)

    train_reader = WindowReader(config.data_dir, "train")
    val_reader = WindowReader(config.data_dir, "val")
    order = TrainingOrder(train_reader.n_windows, config.seed)
    context_length = train_reader.context_length
    val_windows = min(train_reader.manifest["validation_subset_windows"], val_reader.n_windows)
    tokens_per_update = config.windows_per_update * context_length

    log_file = None
    wandb_run = None
    if is_main:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps(asdict(config), indent=1))
        log_file = (run_dir / "log.jsonl").open("a")
        if config.wandb_project:
            import wandb

            # The run name is the W&B run ID, so a resumed session continues the same charts.
            wandb_run = wandb.init(
                project=config.wandb_project,
                name=config.run_name,
                id=config.run_name,
                resume="allow",
                dir=run_dir,
                config=asdict(config),
            )
        if resumed_from is not None:
            print(f"resumed from {resumed_from} at step {start_step}", flush=True)
        print(
            f"{config.model}: {sum(p.numel() for p in raw_model.parameters()):,} parameters | "
            f"{world_size} process(es) on {device.type} | {micro_batches} micro-batch(es) of "
            f"{config.micro_batch_size} per process | {tokens_per_update:,} tokens per update",
            flush=True,
        )

    def log(record: dict) -> None:
        if is_main:
            log_file.write(json.dumps(record) + "\n")
            log_file.flush()
            if wandb_run is not None:
                wandb_run.log({k: v for k, v in record.items() if k != "step"}, step=record["step"])
            print(
                " ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in record.items()
                ),
                flush=True,
            )

    def run_evaluation(step: int, n_windows: int, name: str) -> float:
        loss = evaluate(evaluation_model, val_reader, n_windows, config.eval_batch_size, device)
        log({"step": step, name: loss, "tokens": step * tokens_per_update})
        return loss

    # PBS sends SIGTERM shortly before it kills a job. We only note it here and act
    # on it between updates, where every process can agree to stop at the same step.
    stop_signalled = False

    def note_signal(signum, frame) -> None:
        nonlocal stop_signalled
        stop_signalled = True

    previous_handler = signal.signal(signal.SIGTERM, note_signal)

    def should_stop(steps_this_session: int) -> bool:
        over_time = (
            config.session_hours and time.time() - session_start > config.session_hours * 3600
        )
        over_steps = config.session_steps and steps_this_session >= config.session_steps
        stop = torch.tensor(float(stop_signalled or over_time or over_steps), device=device)
        if distributed:
            # If any process wants to stop, all of them do.
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        return bool(stop.item())

    last = {}
    session_start = interval_start = time.time()
    interval_steps = 0
    step = start_step  # number of updates completed so far
    already_finished = step >= config.max_steps
    finished = already_finished
    while not finished:
        if is_main and step % config.eval_every == 0:
            last["val_loss"] = run_evaluation(step, val_windows, "val_loss")
            interval_start, interval_steps = time.time(), 0

        lr = learning_rate(step, config)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # This process's share of the update's windows.
        first = step * config.windows_per_update + rank * windows_per_gpu
        step_loss = torch.zeros((), device=device)
        for micro in range(micro_batches):
            ids = order.window_ids(first + micro * config.micro_batch_size, config.micro_batch_size)
            batch = train_reader.read(ids)
            is_last = micro == micro_batches - 1
            if distributed and not is_last:
                # Gradients only need to be averaged across processes once per update.
                with model.no_sync():
                    loss = loss_on(model, batch, device) / micro_batches
                    loss.backward()
            else:
                loss = loss_on(model, batch, device) / micro_batches
                loss.backward()
            step_loss += loss.detach()

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), config.grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        interval_steps += 1
        finished = step >= config.max_steps

        if step % config.log_every == 0 or finished:
            if distributed:
                dist.all_reduce(step_loss, op=dist.ReduceOp.AVG)
            if device.type == "cuda":
                torch.cuda.synchronize()
            last.update(train_loss=step_loss.item(), grad_norm=grad_norm.item())
            record = {
                "step": step,
                "train_loss": step_loss.item(),
                "lr": lr,
                "grad_norm": grad_norm.item(),
                "tokens": step * tokens_per_update,
                "tokens_per_second": interval_steps
                * tokens_per_update
                / (time.time() - interval_start),
            }
            if device.type == "cuda":
                record["gpu_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
            log(record)
            interval_start, interval_steps = time.time(), 0

        stopping = not finished and should_stop(step - start_step)
        if is_main and (finished or stopping or step % config.checkpoint_every == 0):
            path = save_checkpoint(run_dir, step, raw_model, optimizer, config)
            print(f"saved {path}", flush=True)
            interval_start, interval_steps = time.time(), 0
        if stopping:
            break

    if is_main:
        if finished and not already_finished:
            last["val_loss"] = run_evaluation(step, val_windows, "val_loss")
            last["val_loss_full"] = run_evaluation(step, val_reader.n_windows, "val_loss_full")
        if wandb_run is not None:
            wandb_run.finish()
        log_file.close()
        # Read by job scripts to decide whether to submit a follow-up job.
        status = {"step": step, "max_steps": config.max_steps, "finished": finished}
        (run_dir / "status.json").write_text(json.dumps(status))
    if distributed:
        dist.destroy_process_group()
    signal.signal(signal.SIGTERM, previous_handler)
    last.update(model=raw_model, step=step, finished=finished)
    return last


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: python -m llm_pretraining.train CONFIG.yaml [key=value ...]")
    train(load_config(sys.argv[1], sys.argv[2:]))


if __name__ == "__main__":
    main()
