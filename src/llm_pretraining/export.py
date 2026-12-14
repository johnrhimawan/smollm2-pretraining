"""Turn a training checkpoint into a Hugging Face model folder, and optionally upload it.

    python -m llm_pretraining.export RUN_DIR OUTPUT_DIR --repo REPO_ID [--push]

The folder holds the weights as safetensors in ``LlamaForCausalLM`` layout, the
tokenizer at its pinned revision, the run's settings and loss log, and a model
card. ``--push`` uploads the folder to a private repository.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from llm_pretraining.hf import to_hf_model
from llm_pretraining.model import PUBLISHED, TOKENIZER_NAME, TOKENIZER_REVISION, build_model
from llm_pretraining.train import latest_checkpoint

CARD = """---
library_name: transformers
license: apache-2.0
datasets:
- HuggingFaceFW/fineweb-edu
language:
- en
---

# {name}

A {parameters:,}-parameter Llama-style language model with the shape of
{shape}, trained from random initialisation on {tokens:.2f}B tokens of
FineWeb-Edu ({subsets}) as a learning project. It is a base model: it
continues text and has had no instruction or chat training.

- Validation loss after {step:,} updates: {val_loss:.3f} nats per token
  (perplexity {perplexity:.1f}) on {val_tokens_m:.1f}M held-out tokens of the same corpus.
- Context length {context_length:,} tokens. Tokenizer: `{tokenizer}` at revision `{revision}`.
- Optimiser: AdamW, peak learning rate {peak_lr}, {warmup} warmup updates, cosine
  decay, {tokens_per_update:,} tokens per update.

`training_config.json` and `training_log.jsonl` record the full settings and
loss curve. Code: https://github.com/johnrhimawan/llm-pretraining

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained("{repo}")
model = AutoModelForCausalLM.from_pretrained("{repo}")
ids = tokenizer("<|endoftext|>The water cycle", return_tensors="pt").input_ids
print(tokenizer.decode(model.generate(ids, max_new_tokens=60, do_sample=True, top_p=0.9)[0]))
```

Documents were separated by `<|endoftext|>` in training, so start prompts with it.
"""


def export(run_dir: Path, output_dir: Path, repo: str) -> None:
    status = json.loads((run_dir / "status.json").read_text())
    if not status["finished"]:
        raise SystemExit(f"{run_dir} is unfinished: {status}")
    path = latest_checkpoint(run_dir)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["step"] != status["step"]:
        raise SystemExit(
            f"newest checkpoint is update {state['step']}, run ended at {status['step']}"
        )
    config = state["config"]
    model = build_model(config["model"])
    model.load_state_dict(state["model"])  # strict: every name must match
    output_dir.mkdir(parents=True, exist_ok=False)
    to_hf_model(model).save_pretrained(output_dir)
    AutoTokenizer.from_pretrained(TOKENIZER_NAME, revision=TOKENIZER_REVISION).save_pretrained(
        output_dir
    )
    # The data and output paths name the machine and the user, and do not affect the model.
    public = {k: v for k, v in config.items() if k not in ("data_dir", "out_dir")}
    (output_dir / "training_config.json").write_text(json.dumps(public, indent=2) + "\n")
    shutil.copy(run_dir / "log.jsonl", output_dir / "training_log.jsonl")
    records = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines()]
    final = next(r for r in reversed(records) if "val_loss_full" in r)
    data = json.loads((Path(config["data_dir"]) / "manifest.json").read_text())
    context_length = data["context_length"]
    tokens_per_update = config["windows_per_update"] * context_length
    val_tokens_m = data["splits"]["val"]["stream_tokens"] / 1e6
    sources = [data["source"], *data.get("additional_sources", [])]
    (output_dir / "README.md").write_text(
        CARD.format(
            name=repo.split("/")[-1],
            repo=repo,
            shape=PUBLISHED[config["model"]][0].split("/")[-1],
            subsets="; ".join(f"`{source['subset']}`" for source in sources),
            parameters=sum(p.numel() for p in model.parameters()),
            tokens=state["step"] * tokens_per_update / 1e9,
            step=state["step"],
            val_loss=final["val_loss_full"],
            perplexity=torch.tensor(final["val_loss_full"]).exp().item(),
            val_tokens_m=val_tokens_m,
            context_length=context_length,
            tokenizer=TOKENIZER_NAME,
            revision=TOKENIZER_REVISION,
            peak_lr=config["peak_lr"],
            warmup=config["warmup_steps"],
            tokens_per_update=tokens_per_update,
        )
    )
    print(f"exported {path} to {output_dir}")


def push(output_dir: Path, repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=output_dir, repo_id=repo, commit_message="Upload the final model")
    print(f"uploaded to https://huggingface.co/{repo} (private)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--repo", required=True, help="repository id, used in the model card")
    parser.add_argument("--push", action="store_true")
    args = parser.parse_args()
    if not args.output_dir.exists():
        export(args.run_dir, args.output_dir, args.repo)
    if args.push:
        push(args.output_dir, args.repo)
