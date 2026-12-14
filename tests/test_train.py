import itertools
import json
import math
import signal
import subprocess
import sys
import time

import numpy as np
import pytest
import torch

from llm_pretraining.data.loader import TrainingOrder, WindowReader
from llm_pretraining.data.pack_dataset import pack
from llm_pretraining.model import build_model
from llm_pretraining.train import (
    TrainConfig,
    build_optimizer,
    learning_rate,
    load_config,
    train,
)

T = 16


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    """A small packed dataset of highly predictable text: each document counts upwards."""
    root = tmp_path_factory.mktemp("data")
    tokens_dir, packed_dir = root / "tokens", root / "packed"
    tokens_dir.mkdir()
    rng = np.random.default_rng(0)
    documents = []
    for _ in range(400):
        start, length = int(rng.integers(1, 50)), int(rng.integers(5, 60))
        documents.append(np.arange(start, start + length, dtype=np.uint16))
    np.concatenate(documents).tofile(tokens_dir / "000.tokens.bin")
    np.savez(
        tokens_dir / "000.docs.npz",
        n_tokens=np.array([len(d) for d in documents], dtype=np.int64),
        text_hash=np.arange(len(documents), dtype=np.uint64),
    )
    (tokens_dir / "manifest.json").write_text(json.dumps({"complete": True, "files": [{}]}))
    pack(tokens_dir, packed_dir, 0, 1000, 320, windows_per_shard=100, context_length=T)
    return packed_dir


def config_for(packed, tmp_path, **changes) -> TrainConfig:
    values = {
        "run_name": "test",
        "model": "tiny",
        "data_dir": str(packed),
        "out_dir": str(tmp_path),
        "max_steps": 30,
        "windows_per_update": 8,
        "micro_batch_size": 4,
        "peak_lr": 1e-3,
        "warmup_steps": 5,
        "log_every": 5,
        "eval_every": 15,
        "eval_batch_size": 8,
    }
    return TrainConfig(**{**values, **changes})


def test_learning_rate_schedule(packed, tmp_path):
    config = config_for(packed, tmp_path, max_steps=1000, warmup_steps=100, peak_lr=1.0)
    assert learning_rate(0, config) == pytest.approx(0.01)
    assert learning_rate(99, config) == pytest.approx(1.0)
    assert learning_rate(100, config) == pytest.approx(1.0)
    assert learning_rate(550, config) == pytest.approx(0.55)  # halfway down the cosine
    assert learning_rate(1000, config) == pytest.approx(0.1)
    rates = [learning_rate(step, config) for step in range(1000)]
    assert all(a < b for a, b in itertools.pairwise(rates[:100]))
    assert all(a > b for a, b in itertools.pairwise(rates[100:]))


def test_weight_decay_groups(packed, tmp_path):
    model = build_model("tiny")
    optimizer = build_optimizer(model, config_for(packed, tmp_path), torch.device("cpu"))
    decayed, undecayed = optimizer.param_groups
    assert decayed["weight_decay"] == 0.1 and undecayed["weight_decay"] == 0.0
    assert all(p.dim() == 2 for p in decayed["params"])
    assert len(undecayed["params"]) == 4 * 2 + 1  # two norms per block and the final norm
    counted = sum(p.numel() for group in optimizer.param_groups for p in group["params"])
    assert counted == sum(p.numel() for p in model.parameters())  # tied matrix counted once


def test_reader_returns_the_packed_windows(packed):
    reader = WindowReader(packed, "train")
    stream = []
    for number, shard in enumerate(reader.manifest["splits"]["train"]["shards"]):
        tokens = np.fromfile(packed / shard["file"], dtype=np.uint16)
        stream.append(tokens if number == 0 else tokens[1:])
    stream = np.concatenate(stream)
    assert len(reader.shards) > 1
    ids = np.array([0, 1, 99, 100, 101, reader.n_windows - 1])
    windows = reader.read(ids)
    assert windows.shape == (len(ids), T + 1) and windows.dtype == torch.int64
    for row, window in zip(windows, ids, strict=True):
        np.testing.assert_array_equal(row.numpy(), stream[window * T : window * T + T + 1])


def test_training_order_covers_each_window_once_per_epoch():
    order = TrainingOrder(n_windows=103, seed=0)
    first_epoch = order.window_ids(0, 103)
    assert sorted(first_epoch) == list(range(103))
    # Reading in pieces, as several GPUs and micro-batches do, gives the same order.
    pieces = np.concatenate([order.window_ids(start, 10) for start in range(0, 100, 10)])
    np.testing.assert_array_equal(pieces, first_epoch[:100])
    # A request that crosses the epoch boundary continues into a new shuffle.
    crossing = order.window_ids(100, 10)
    np.testing.assert_array_equal(crossing[:3], first_epoch[100:])
    second_epoch = TrainingOrder(103, seed=0).window_ids(103, 103)
    np.testing.assert_array_equal(crossing[3:], second_epoch[:7])
    assert sorted(second_epoch) == list(range(103)) and list(second_epoch) != list(first_epoch)
    assert list(TrainingOrder(103, seed=1).window_ids(0, 103)) != list(first_epoch)


def test_training_reduces_the_loss(packed, tmp_path):
    result = train(config_for(packed, tmp_path))
    records = [
        json.loads(line) for line in (tmp_path / "test" / "log.jsonl").read_text().splitlines()
    ]
    validation = [r["val_loss"] for r in records if "val_loss" in r]
    training = [r for r in records if "train_loss" in r]
    assert [r["step"] for r in records if "val_loss" in r] == [0, 15, 30]
    assert validation[0] == pytest.approx(math.log(49152), abs=0.5)
    assert validation[-1] < validation[0] - 3
    assert training[-1]["tokens"] == 30 * 8 * T
    assert result["val_loss"] == validation[-1]


def test_micro_batch_split_does_not_change_the_result(packed, tmp_path):
    """One pass of 8 windows and two accumulated passes of 4 give the same update."""
    whole = train(config_for(packed, tmp_path / "a", max_steps=3, micro_batch_size=8))
    split = train(config_for(packed, tmp_path / "b", max_steps=3, micro_batch_size=4))
    for a, b in zip(whole["model"].parameters(), split["model"].parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)


def test_rejects_indivisible_batch(packed, tmp_path):
    with pytest.raises(SystemExit, match="multiple"):
        train(config_for(packed, tmp_path, windows_per_update=10, micro_batch_size=4))


def test_resumed_run_matches_uninterrupted_run(packed, tmp_path):
    """Stopping after 7 updates and resuming gives exactly the weights of a straight run."""
    settings = {"max_steps": 12, "checkpoint_every": 5, "eval_every": 4}
    straight = train(config_for(packed, tmp_path / "straight", **settings))

    first = train(config_for(packed, tmp_path / "resumed", session_steps=7, **settings))
    assert not first["finished"] and first["step"] == 7
    second = train(config_for(packed, tmp_path / "resumed", **settings))
    assert second["finished"] and second["step"] == 12

    for a, b in zip(straight["model"].parameters(), second["model"].parameters(), strict=True):
        assert torch.equal(a, b)
    assert second["val_loss_full"] == straight["val_loss_full"]

    def records(name):
        lines = (tmp_path / name / "test" / "log.jsonl").read_text().splitlines()
        return [json.loads(line) for line in lines]

    def losses(name, key):
        return [(r["step"], r[key]) for r in records(name) if key in r]

    # The two sessions' logs together equal the straight run's log.
    assert losses("resumed", "val_loss") == losses("straight", "val_loss")
    assert losses("resumed", "train_loss") == losses("straight", "train_loss")


def test_keeps_only_the_newest_checkpoints(packed, tmp_path):
    train(config_for(packed, tmp_path, max_steps=10, checkpoint_every=2, keep_checkpoints=3))
    saved = sorted(p.name for p in (tmp_path / "test" / "checkpoints").iterdir())
    assert saved == ["step_00000006.pt", "step_00000008.pt", "step_00000010.pt"]


def test_finished_run_does_not_train_again(packed, tmp_path):
    train(config_for(packed, tmp_path, max_steps=4))
    log = tmp_path / "test" / "log.jsonl"
    before = log.read_text()
    again = train(config_for(packed, tmp_path, max_steps=4))
    assert again["finished"] and again["step"] == 4 and "train_loss" not in again
    assert log.read_text() == before


def test_resume_refuses_changed_settings(packed, tmp_path):
    train(config_for(packed, tmp_path, max_steps=4))
    with pytest.raises(SystemExit, match="different settings"):
        train(config_for(packed, tmp_path, max_steps=8, peak_lr=5e-4))


def test_sigterm_saves_a_checkpoint_and_stops(packed, tmp_path):
    """A real process that receives SIGTERM mid-run saves, exits cleanly and can resume."""
    config = config_for(packed, tmp_path, max_steps=100000, log_every=1, eval_every=100000)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(json.dumps(config.__dict__))  # JSON is valid YAML
    process = subprocess.Popen([sys.executable, "-m", "llm_pretraining.train", str(config_file)])
    log = tmp_path / "test" / "log.jsonl"
    deadline = time.time() + 120
    while not (log.exists() and "train_loss" in log.read_text()):
        assert process.poll() is None and time.time() < deadline
        time.sleep(0.2)
    process.send_signal(signal.SIGTERM)
    assert process.wait(timeout=120) == 0

    status = json.loads((tmp_path / "test" / "status.json").read_text())
    assert not status["finished"] and 0 < status["step"] < 100000
    saved = sorted(p.name for p in (tmp_path / "test" / "checkpoints").iterdir())
    assert saved[-1] == f"step_{status['step']:08d}.pt"
    resumed = train(config_for(packed, tmp_path, max_steps=100000, session_steps=2))
    assert resumed["step"] == status["step"] + 2


def test_config_overrides_and_exponent_numbers(tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "run_name: a\nmodel: tiny\ndata_dir: $HOME/d\nout_dir: o\nmax_steps: 5\n"
        "windows_per_update: 8\nmicro_batch_size: 4\npeak_lr: 6e-4\nwarmup_steps: 1\neps: 1e-08\n"
    )
    config = load_config(str(config_file), ["peak_lr=3e-4", "run_name=b", "compile=true"])
    assert config.peak_lr == 3e-4 and config.eps == 1e-8 and config.run_name == "b"
    assert config.compile is True and "$" not in config.data_dir
    with pytest.raises(SystemExit, match="unknown setting"):
        load_config(str(config_file), ["learning_rate=1"])
