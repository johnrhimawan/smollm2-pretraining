# llm-pretraining

An explicit, resumable pre-training pipeline for small Llama-style decoder-only language models written in plain PyTorch, built to run on a two-GPU PBS cluster.

The full design rationale, measurements, evaluation results, and lessons learned are documented in the technical report: **[paper/main.pdf](paper/main.pdf)**.

## Summary of Runs

Both models use the [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M) tokenizer (vocabulary 49,152), context length 2,048, AdamW ($\beta_1 = 0.9$, $\beta_2 = 0.95$, weight decay 0.1 on matrices), peak learning rate $6 \times 10^{-4}$ with 500-step linear warmup and cosine decay to 10%, and 524,288 tokens per update (256 windows) on 2× NVIDIA H200 GPUs. Both are evaluated on the exact same 10M-token (4,884-window) held-out FineWeb-Edu validation set.

| Metric | 360M | 1.7B |
| --- | ---: | ---: |
| Architecture shape | SmolLM2-360M | SmolLM2-1.7B |
| Parameters | 361,821,120 | 1,711,376,384 |
| Training tokens (FineWeb-Edu) | 7.34B (20.3 tok/param) | 33.74B (19.7 tok/param) |
| Updates | 14,000 | 64,363 |
| Walltime (2× H200) | 7.5 h (~15 GPU-h, 1 job) | 112.9 h (~226 GPU-h, 2 chained jobs) |
| Throughput | ~273k tok/s | ~83.1k–84.1k tok/s |
| Validation loss (10M tokens) | 2.787 (PPL 16.2) | 2.394 (PPL 11.0) |
| WikiText-103 perplexity (bits/byte) | 19.7 (1.008) | 11.8 (0.835) |
| BLiMP | 81.3% | 82.3% |
| HellaSwag (0-shot, `acc_norm`) | 36.8% | 54.4% |
| ARC-Easy / ARC-Challenge (`acc_norm`) | 51.0% / 27.6% | 63.9% / 37.5% |
| PIQA (`acc_norm`) | 64.9% | 72.9% |
| Winogrande | 51.6% | 55.8% |
| OpenBookQA (`acc_norm`) | 32.8% | 37.6% |
| MMLU continuation | 27.5% | 32.4% |
| TriviaQA (0-shot EM) | 1.3% | 9.4% |
| GSM8K (5-shot `flexible-extract`) | 1.7% | 1.8% |

## Key Design Choices

- **Readable model with HF parity:** [`src/llm_pretraining/model.py`](src/llm_pretraining/model.py) implements pre-norm RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings, and GPT-2 depth-scaled initialization in ~260 lines of plain PyTorch. Parameter names match `LlamaForCausalLM` exactly ([`hf.py`](src/llm_pretraining/hf.py)) and are unit-tested against published SmolLM2 weights.
- **Stateless, exact resumption across jobs:** Data order ([`loader.py`](src/llm_pretraining/data/loader.py)) and learning rate are pure functions of the step number and seed, so a resumed run processes the exact same windows regardless of GPU count or micro-batch size. Checkpoints are written atomically, `SIGTERM` and session time/step limits stop cleanly between updates, and `status.json` drives automatic PBS job chaining.
- **Two-stage offline data pipeline:** Raw FineWeb-Edu parquet files are tokenized once into per-document `uint16` streams ([`tokenize_documents.py`](src/llm_pretraining/data/tokenize_documents.py)), then exact-deduplicated by 64-bit BLAKE2b text hash, filtered for literal `<|endoftext|>`, split by whole document, and packed into fixed 2,048-token windows ([`pack_dataset.py`](src/llm_pretraining/data/pack_dataset.py)). The `--validation-from` flag enlarges the corpus while keeping the validation stream byte-identical.
- **Reproducible evaluation & reporting:** WikiText-103 sliding-window perplexity and BLiMP are implemented directly in [`evaluate.py`](src/llm_pretraining/evaluate.py); downstream benchmarks use `lm-evaluation-harness` 0.4.13. Training logs (`paper/data/*.jsonl`) and evaluation JSONs (`paper/data/eval/*.json`) are committed alongside the plotting scripts and LaTeX source.

## Repository Layout

```text
src/llm_pretraining/
  model.py                 # Plain PyTorch Llama architecture and size presets (tiny, 360m, 1.7b)
  hf.py                    # Bidirectional conversion with Hugging Face LlamaForCausalLM
  train.py                 # Single/multi-GPU DDP training loop, checkpointing, resume, W&B logging
  export.py                # Export finished checkpoint to HF safetensors + tokenizer + model card
  evaluate.py              # Hand-written WikiText-103 perplexity and BLiMP evaluator
  data/
    tokenize_documents.py  # Parallel parquet -> uint16 per-document token streams & metadata
    pack_dataset.py        # Deduplication, document-level val split, concatenation & sharding
    loader.py              # Memory-mapped WindowReader and deterministic TrainingOrder
configs/
  360m.yaml                # 360M full-run hyperparameters
  1.7b.yaml                # 1.7B full-run hyperparameters
  fineweb-edu-100bt-files*.txt  # Pinned FineWeb-Edu 100BT file lists used to extend the corpus
jobs/                      # PBS job scripts (tokenize, pack, extend, benchmark, pilot, train, eval)
scripts/
  analyze_data.py          # Corpus statistics, tables, and figures for the report
  plot_architecture.py     # Regenerates model architecture and shape comparison figures
  plot_training.py         # Regenerates training & pilot figures from paper/data/*.jsonl
  smoke_env.py             # GPU, bf16, and network smoke test
tests/                     # Pytest suite covering model parity, packing, training/resume, and eval
paper/                     # LaTeX technical report, compiled PDF, figures, tables, and raw logs
PROJECT_DECISIONS.md       # Chronological record of project decisions and observations
env.sh                     # Cluster scratch & venv environment setup
```

## Setup

The project targets Python 3.12 with dependencies pinned in [`uv.lock`](uv.lock).

```bash
# Local or cluster setup with uv
uv sync                  # core + dev (pytest, ruff) + analysis groups
uv sync --group eval     # optional: adds lm-evaluation-harness for benchmark tasks
```

On the PBS cluster (where home storage is quota-limited and scratch holds datasets, venvs, and checkpoints), source [`env.sh`](env.sh) from the repository root before running commands:

```bash
source env.sh
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
```

## Usage

### 1. Prepare data

Tokenize raw FineWeb-Edu parquet files once, then pack into shuffled training and validation shards:

```bash
python -m llm_pretraining.data.tokenize_documents \
    --input-dir "$LLMPT_ROOT/data/raw/fineweb-edu/sample/10BT" \
    --output-dir "$LLMPT_ROOT/data/tokens/fineweb-edu-10bt" \
    --dataset-revision 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9

python -m llm_pretraining.data.pack_dataset \
    --tokens-dir "$LLMPT_ROOT/data/tokens/fineweb-edu-10bt" \
    --output-dir "$LLMPT_ROOT/data/packed/fineweb-edu-10bt-seed0"
```

To enlarge the corpus while preserving the exact validation set from an earlier pack, pass multiple `--tokens-dir` directories with `--validation-from` (see [`jobs/extend_data.pbs`](jobs/extend_data.pbs)).

### 2. Train

Run on one GPU (or CPU for smoke tests), or across multiple GPUs with `torchrun`. Any field in `TrainConfig` can be overridden as `key=value`:

```bash
# Single GPU
python -m llm_pretraining.train configs/360m.yaml

# Two GPUs (DDP)
torchrun --nproc_per_node=2 -m llm_pretraining.train configs/360m.yaml

# Override settings on the command line (e.g., short pilot without W&B)
torchrun --nproc_per_node=2 -m llm_pretraining.train configs/360m.yaml \
    run_name=pilot-lr6e-4 peak_lr=6e-4 session_steps=1000 eval_every=100 wandb_project=
```

On the PBS cluster, submit from the repository root (the scripts handle walltime stopping and automatic resubmission via `status.json`):

```bash
qsub -o /scratch/$USER/llm-pretraining/logs/ jobs/train_360m.pbs
qsub -o /scratch/$USER/llm-pretraining/logs/ jobs/train_1.7b.pbs
```

### 3. Export to Hugging Face format

Convert a finished run's final checkpoint into a `LlamaForCausalLM` safetensors folder with the pinned tokenizer, stripped training config, loss log, and model card:

```bash
python -m llm_pretraining.export \
    "$LLMPT_ROOT/runs/360m" "$LLMPT_ROOT/export/360m" \
    --repo johnrhimawan/llama-360m-fineweb-edu [--push]
```

### 4. Evaluate

Run WikiText-103 perplexity and BLiMP with the built-in scorer, or submit [`jobs/evaluate.pbs`](jobs/evaluate.pbs) to run both the built-in scorer and `lm-evaluation-harness`:

```bash
python -m llm_pretraining.evaluate "$LLMPT_ROOT/export/360m" results.json
qsub -o /scratch/$USER/llm-pretraining/logs/ jobs/evaluate.pbs
```

## Tests, Linting & Report

```bash
# Run unit tests (skip Hub downloads with -k "not published_smollm2")
pytest

# Lint
ruff check src scripts tests

# Regenerate training figures from paper/data/*.jsonl
python scripts/plot_training.py

# Rebuild the technical report (requires LaTeX + latexmk)
cd paper && latexmk -pdf -outdir=build main.tex && cp build/main.pdf main.pdf
```
