# LLM pre-training project decisions

Last updated: 2026-11-27 (Asia/Singapore).

This document records the decisions and working design discussed so far.
Sections 1–7 are the planning record of 2026-11-19. Section 8 records the
choices made on 2026-11-27 and the phase plan; where it is more specific than
an earlier section, section 8 applies. The W&B project and Hugging Face
repositories have not yet been created.

Status labels:

- **Confirmed:** a goal, constraint, or requirement established by the user.
- **Working default:** the recommended starting setup; still open to revision.
- **Open:** a choice or value that has not been finalized.
- **Observed:** environment information checked during planning, rather than a
  guarantee of future resource availability.

## 1. Goals and compute constraints

| Item | Status | Decision or finding |
| --- | --- | --- |
| Main objective | Confirmed | Build and understand a reliable pre-training pipeline. |
| Initial model | Confirmed | Start with approximately 300M parameters. |
| Eventual model | Confirmed | Progress to approximately 1B parameters. |
| GPU allocation | Confirmed | Up to two GPUs at once. |
| Job duration | Confirmed | Up to 72 hours per allocation; repeated allocations are possible. |
| Scheduler | Observed | The cluster uses PBS, with `qsub`, `qstat`, and `pbsnodes` available. |
| Relevant queue | Observed | The enabled `small` queue supports one or two GPUs on one node, with a 72-hour maximum walltime. |
| GPU types | Observed | H100 and H200 nodes exist in the relevant cluster pool. Actual allocation and availability are not guaranteed. |
| Total compute budget | Open | No fixed total GPU-hour budget or number of allocations has been selected. |

Treat successive PBS jobs as segments of the same experiment. A scheduler
restart must preserve training progress, rather than restart the learning-rate
schedule or silently replay the dataset from the beginning.

## 2. Model and software stack

The working design is a small, explicit training loop whose main operations are
easy to inspect: load a batch, predict the next token, compute loss, backpropagate,
accumulate gradients, and update the optimizer.

| Component | Working default |
| --- | --- |
| Model family | A Llama-style decoder initialized with random weights. |
| Model implementation | Hugging Face Transformers, with a configurable architecture. |
| Training loop | Explicit PyTorch code. |
| Distributed execution | Hugging Face Accelerate with distributed data parallel (DDP). |
| Initial topology | One node; validate on one GPU before enabling two-GPU training. |
| Context length | 2,048 tokens. |
| Precision | BF16 mixed precision. |
| Optimizer | AdamW. |
| Stability measures | Gradient clipping and learning-rate warmup. |
| Learning-rate schedule | Cosine decay after warmup, based on the full experiment budget. |
| Environment | A dedicated `uv` environment with pinned dependencies. |

With DDP, each GPU holds a model replica and processes different data. Begin
with this setup and measure memory use and throughput before introducing model
or optimizer-state sharding.

Reuse a published tokenizer and keep it fixed across experiments. The exact
tokenizer, architecture dimensions, parameter counts including embeddings,
software versions, and optimizer hyperparameters remain open. The 300M and 1B
configurations should use the same model family where practical.

## 3. Dataset and token budgets

### Working data design

- Use English text as the initial baseline assumption; the language and domain
  have not been explicitly finalized.
- Begin with a subset of FineWeb-Edu's published 10B-token sample.
- Preprocess once into shuffled token shards on scratch for repeated training.
- Split training and validation data by document before packing sequences.
- Preserve document boundaries in preprocessing, including an explicit
  end-of-document token policy.
- Record dataset revisions, preprocessing settings, shard manifests, and the
  tokenizer revision.
- Count the actual tokens produced by our tokenizer. The published dataset
  sample's token count may use a different tokenizer.

Streaming remains an option for preprocessing or reducing local storage.
Fixed, pretokenized local shards are the working baseline because they make
repeated experiments, data-order inspection, and recovery easier to manage.
The final shard format, packing behavior, shuffle algorithm, validation size,
and data-loader implementation remain open.

### Training stages

| Stage | Model and budget | Purpose |
| --- | --- | --- |
| Pipeline check | A tiny model and a small batch or dataset. | Verify loss computation, overfitting, checkpoint save/load, and recovery. |
| Initial pilot | Approximately 300M parameters, with 100M–1B training tokens as a working range. | Validate stability, data loading, evaluation, throughput, and continuation between jobs. |
| Longer 300M run | Choose the token budget after measuring throughput. | Establish a reliable baseline. |
| 1B run | Scale the same pipeline after the 300M baseline works. | Reach the eventual model-size goal. |

No final dataset size or training-token budget has been selected. Roughly
20 training tokens per parameter was discussed as a training-compute planning
heuristic: about 6B tokens for 300M parameters and 20B tokens for 1B parameters.
These are reference budgets, not requirements or promises of model quality.
Published small models can be trained for much longer. Tokens processed across
multiple passes are distinct from the number of unique tokens stored on disk.

## 4. Batch sizing and performance measurement

Choose the microbatch size after benchmarking the allocated GPU hardware.
Use gradient accumulation to reach the desired effective batch size.

An illustrative configuration discussed was:

```text
2 GPUs × 8 sequences per GPU × 4 accumulation steps × 2,048 tokens
= 131,072 tokens per optimizer update
```

This is an example, not a finalized batch configuration. Measure throughput
and peak memory on one GPU, then verify two-GPU execution. Use measured
tokens/second to estimate run duration and choose longer training budgets.
No tokens/second or time-to-completion estimate has been established yet.

## 5. Checkpoints and recovery across PBS jobs

Reliable continuation is a core requirement of the working design. Save:

- Model weights and optimizer state.
- Learning-rate scheduler state.
- Optimizer-step count and total tokens processed.
- Random-number generator states.
- Data order and each worker's position in the dataset.
- Configuration, tokenizer identity, dataset manifest, and code revision.
- W&B run ID and project identity.

Accelerate supplies training-state checkpoint facilities. Dataset progress and
project-specific metadata must also be handled explicitly.

Working checkpoint policy:

- Save approximately every 30 minutes initially; tune this after measuring
  checkpoint cost and acceptable lost work.
- Finish with a checkpoint and exit cleanly before the PBS walltime limit.
- Keep a completed recovery checkpoint while the next checkpoint is written.
- Keep local retention bounded, generally one or two completed recovery
  checkpoints plus any temporary write or upload staging space.
- Upload public milestones to Hugging Face, including resumable training state
  when recovery from that milestone is intended.
- Confirm upload completion before removing older local copies.

Verify recovery explicitly by comparing uninterrupted and interrupted runs:
check the next data batches, step and token counters, learning rate, and losses
within the numerical tolerance appropriate to the execution setup.

Exact checkpoint format, atomic-write handling, upload cadence, and PBS job
continuation mechanics remain open. Model-only exports and resumable training
checkpoints must have clearly identified contents.

## 6. W&B and local logging

**Confirmed requirement:** proper logging throughout the pipeline, including a
W&B project for monitoring training loss and related metrics.

Working organization:

- Project name: `llm-pretraining` (proposed; not created).
- One W&B run per experiment, continued across successive PBS jobs.
- Save the run ID with the checkpoint and explicitly resume that run.
- Aggregate training metrics across both GPUs, with token-weighted loss where
  appropriate, and log the aggregate from the main process.
- Plot loss against both optimizer steps and total tokens processed.
- Initially log training metrics every 10 optimizer updates.
- Give validation, checkpoint, and upload events their own logging intervals.

| Category | Metrics or events |
| --- | --- |
| Learning | Training loss, validation loss, validation perplexity. |
| Optimization | Learning rate and gradient norm. |
| Progress | Optimizer steps and total tokens processed. |
| Performance | Tokens/second, step time, and data-loading time. |
| Hardware | GPU utilization and GPU memory usage. |
| Reliability | Checkpoint duration, upload status, and restart count. |

Record the model configuration, tokenizer and dataset revisions, seed,
effective batch size, dependency versions, and Git commit with every run.
Retain local JSONL metrics and console logs on scratch so diagnostics remain
available during W&B connectivity problems. The precise retry and recovery
behavior for logging outages still needs implementation.

Use Hugging Face for large model artifacts and record checkpoint revision links
in W&B. W&B run resumption and training-state restoration are both necessary:
restoring a logging history alone does not restore training.

The W&B account/team, run naming and grouping conventions, validation cadence,
and dashboard layout remain open.

## 7. Storage and artifact placement

**Confirmed context:** training data, caches, and checkpoints belong on scratch
or appropriate project storage. Home storage is not the intended training
storage location.

On 2026-11-19, a direct `df` check of `/scratch/dcsv481` reported:

| Total | Used | Available |
| --- | --- | --- |
| 1 TiB | Approximately 730 GiB | Approximately 295 GiB |

That is sufficient for the proposed initial experiments with controlled cache
and checkpoint retention. Recheck before large downloads or long runs.

Earlier checks through `/scratch/dcsv481/tmp` and the project path reported
shared filesystem capacity rather than this allocation-level view. The shared
free-space figure is not a personal allowance. The RPC quota command was
unavailable, and the separate project allocation has not been established.

Working placement policy:

- Keep source code and small configuration files in this Git repository.
- Put environments, dataset shards, caches, logs, temporary files, and active
  checkpoints under a dedicated project directory on scratch; its exact path
  is not yet selected.
- Use Hugging Face public repositories for released model checkpoints and
  milestones. Public hosting materially reduces long-term local retention.
- Hugging Face's checked policy describes free public storage as best-effort;
  it is not a guaranteed unlimited allocation.

Illustrative disk calculations, using decimal GB:

| Assumption | 300M model / 6B tokens | 1B model / 20B tokens |
| --- | --- | --- |
| Token IDs stored as 32-bit integers | 24 GB | 80 GB |
| One checkpoint: FP32 weights plus two FP32 Adam moment arrays | 3.6 GB | 12 GB |
| Two such checkpoints | 7.2 GB | 24 GB |

These are explicit assumptions, not measured sizes for the eventual software
stack. Actual checkpoint contents and precision affect the result. Token
storage can use 16-bit IDs if every token ID, including special tokens, fits.

The previously discussed 100 GB and 250 GB allocations were conservative local
working budgets, not minimum requirements. Streaming, bounded caches, and
Hugging Face uploads can reduce local needs substantially. The smaller
20–30 GB / 40–60 GB targets discussed assumed streaming or limited local data;
they do not include the full tokenized datasets in the table above.

## 8. Choices made on 2026-11-27 and phase plan

### Resolved choices

| Choice | Status | Decision |
| --- | --- | --- |
| Tokenizer | Confirmed | `HuggingFaceTB/SmolLM2-360M`, revision `f8027fd0eaeea54caa13c31d31b9fdc459c38b49`. Vocabulary 49,152 (checked), so token IDs fit `uint16`. `<|endoftext|>` (ID 0) is the only BOS/EOS token and serves as the document separator; there is no pad token. |
| 360M configuration | Confirmed (2026-11-28) | SmolLM2-360M's published shape exactly: width 960, 32 layers, 15 heads sharing 5 key/value heads, MLP width 2560, tied embeddings, rotary base 100,000, norm epsilon 1e-5, initializer range 0.02: 361,821,120 parameters. Only the context length differs (2,048 against 8,192). `tests/test_model.py` checks the configuration against the published one. This replaces the earlier 20-layer, width-1024 default (307M), which had no evidence behind it; the released SmolLM2-360M now serves as a reference on our validation set. |
| 1B configuration | Working default | Width 1536, 32 layers, 24 heads, MLP width 4096, tied embeddings: 981,566,976 parameters (checked by the same test). |
| Shard format | Working default | Flat `uint16` files of about 100M tokens plus a JSON manifest. Documents are shuffled once at preprocessing and separated by `<|endoftext|>`. |
| Validation split | Working default | About 10M tokens, held out by document. |
| Data position | Working default | Shard index plus offset; each GPU rank reads interleaved windows. |
| Optimizer start point | Working default | AdamW, peak learning rate 6e-4 (360M) or 3e-4 (1B), betas 0.9/0.95, weight decay 0.1, clipping at 1.0, about 1% warmup, cosine decay to 10% of peak. To be checked by a short sweep in the pilot. |
| Effective batch | Working default | About 256 sequences × 2,048 tokens (roughly 0.5M tokens) per update; the microbatch is set after benchmarking. |
| Job continuation | Working default | Trap the walltime signal, write a checkpoint atomically (temporary directory, then rename), and resubmit the job. |
| Dependencies | Confirmed | Pinned in `uv.lock`: Python 3.12, torch 2.15.0 (CUDA 13.2 build), transformers 5.24.1, wandb 0.31.2. |
| Scratch layout | Confirmed | `/scratch/dcsv481/llm-pretraining/{data,ckpt,logs}`; environment at `/scratch/dcsv481/venvs/llm-pretraining`; Hugging Face cache at the existing `HF_HOME`. `env.sh` sets all of this. |
| PBS conventions | Observed | Project code `CFP04-CF-079` and queue `auto`, copied from the user's other job scripts. The `small` queue allows two running jobs per user. |

**Observed constraints (2026-11-27):** home has 4.2 GB free of 40 GB. Scratch
has 341 GB free, and files on scratch older than 60 days are purged, so
milestone checkpoints must be uploaded to Hugging Face to survive.

### Phases

| Phase | Work | Done when |
| --- | --- | --- |
| 0. Scaffold | `uv` project, environment on scratch, first commit, PBS smoke job. | The smoke job reports the GPU type and whether compute nodes reach Hugging Face and W&B. |
| 1. Data | Download the FineWeb-Edu 10BT sample, tokenize into shards, write the manifest. | Actual token counts are recorded and a shard round-trips through the tokenizer. |
| 2. Model and loop | Explicit training loop on the tiny model. | It overfits a single batch. |
| 3. Checkpoint and resume | Full training state saved and restored. | An interrupted run matches an uninterrupted one on batches, counters, learning rate and loss. |
| 4. Logging | Local JSONL metrics and W&B with run resumption. | One run continues across two jobs in a single W&B run. |
| 5. Benchmark | 360M model on one GPU, then two with DDP. | Peak memory and tokens/second are measured and the microbatch is chosen. |
| 6. Pilot | 360M model for about 500M tokens, with a deliberate kill and resubmission and a short learning-rate sweep. | Loss curves are sane and the resubmission is seamless. |
| 7. Full 360M run | About 7B tokens (20 per parameter). | Milestone uploaded to Hugging Face. |
| 8. 1B run | Re-benchmark, then about 20B tokens across chained jobs. | Milestone uploaded to Hugging Face. |

The 10BT sample holds only about 10B tokens, so the 1B run needs either two
passes or data from the 100BT sample.

### Phase 0 result (2026-11-27, job 737440)

The smoke job ran on an H200 (140 GiB, driver 595.112.07) with 12 CPUs and
225 GB of memory per GPU. The torch CUDA 13.2 build works with that driver, a
bf16 forward/backward pass through the tiny model succeeded, and the compute
node reached both `huggingface.co` and `api.wandb.ai`. W&B can therefore log
live and checkpoints can upload from inside jobs. Only the H200 was tested;
an H100 allocation (80 GiB) would need a smaller microbatch.

### Data analysis (2026-11-27, job 737478)

The full 10BT sample is downloaded (dataset revision
`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`) and tokenized once, keeping each
document's tokens in original order under
`/scratch/dcsv481/llm-pretraining/data/tokens/fineweb-edu-10bt` (20 GB).
It holds 9,672,101 documents and 10,097,145,032 tokens in our tokenizer.
`scripts/analyze_data.py` regenerates every number, table and figure in the
report's Data section, which records the findings. Findings that bear on
phase 1: 23.0% of tokens lie beyond the first 2,048 tokens of their document;
4.18% of documents are exact duplicates of an earlier one; the literal
`<|endoftext|>` string occurs inside 2 documents.

**Backlog (user, 2026-11-27):** analysis of subject areas, pending a scheme
for assigning subjects.

### Model (2026-11-28)

The user chose SmolLM2-360M's architecture for the small model, so "300M" in
sections 1–7 now means this 362M model, and its reference budget at 20 tokens
per parameter is about 7.2B tokens.

The user chose to write the model code ourselves and check it against Hugging
Face's Llama class, for the learning value of seeing the architecture in code.
`src/llm_pretraining/model.py` is the model in plain PyTorch, with the same
parameter names as `LlamaForCausalLM`; `src/llm_pretraining/hf.py` converts in
both directions. Loaded with SmolLM2-360M's published weights, our code gives
logits identical to the Hugging Face model's on CPU in float32 (maximum
difference 0), and the test fails when the rotary rotation, the key/value head
grouping or the rotary base is deliberately altered.

Weight initialisation (user's choice, 2026-11-29): depth-scaled, as in GPT-2.
Every weight matrix is Normal(0, 0.02) except the last matrix of each residual
branch (`o_proj`, `down_proj`), which is Normal(0, 0.02 / sqrt(2L)), 0.0025
for 32 layers; norm gains start at 1. This departs from Hugging Face's Llama
default of 0.02 everywhere. Step-0 measurements on the 360M model (8 x 512
corpus tokens) against the two alternatives:

| | Flat 0.02 | Depth-scaled | Zero branch outputs |
|---|---|---|---|
| Starting loss (ln V = 10.80) | 11.00 | 10.97 | 18.99 |
| Residual stream RMS, embedding -> block 32 | 0.02 -> 2.22 | 0.02 -> 0.255 | 0.02 -> 0.02 |
| Embedding share of stream variance after block 1 | 0.8% | 35% | 100% |
| Gradient amplification across block 1 | 47x | 3.8x | 1x |
| Gradient on q/k/v and MLP input matrices | non-zero | non-zero | exactly 0 |

Zero was ruled out because, with tied embeddings, each token gives itself a
logit of D x 0.02 = 19.2 and the model starts by predicting a repeat of the
current token. No training comparison has been run; a flat-versus-depth-scaled
comparison in the phase 6 pilot was offered and not requested.

The 1B model's shape is deferred (user, 2026-11-30: "Let's stick with 360M for
now"). SmolLM2 has no counterpart at that size, so it needs its own decision
when the 360M run is working.

### Data packing (2026-11-30)

The user accepted five choices for turning documents into training data,
implemented in `src/llm_pretraining/data/pack_dataset.py`:

1. Concatenate and chunk: documents are joined into one token stream, each
   preceded by the end-of-text ID, and the stream is cut into fixed
   2,048-token windows. Rejected: one document per sequence (loses the 23% of
   tokens beyond a document's first window and pads about 60% of each batch)
   and whole-document bin packing (more machinery, still pads).
2. Documents are shuffled once with a fixed seed before packing; windows are
   shuffled again during training.
3. Exact duplicates (same text hash) are removed, keeping the first copy.
4. Validation is a random set of whole documents holding 10M tokens, taken
   from the front of the shuffled order; its first 1M tokens are the subset
   for frequent checks.
5. The documents containing a literal `<|endoftext|>` are dropped, so the
   end-of-text ID only ever marks a document start. Other special-token
   strings in the text are left as they are.

Details chosen by Claude within those decisions: the separator goes before
each document; shards hold 48,828 windows (just under 100M tokens) plus one
token shared with the next shard, so every window has a target for its last
position; the final partial window of each stream is dropped.

Result (job 740863, 102 s, output in
`$LLMPT_ROOT/data/packed/fineweb-edu-10bt-seed0`, 19 GB, seed 0): of 9,672,101
documents, 403,945 duplicates and 2 end-of-text documents were removed.
Training: 9,258,545 documents, 9,688,915,969 tokens including separators,
4,730,916 windows in 97 shards. Validation: 9,609 documents, 10,002,433
tokens, 4,884 windows in one shard; the frequent-check subset is its first 488
windows. Checked afterwards: the splits share no document or text hash, the
separator count equals the document count in each split, and 2,000 randomly
chosen documents per split match their source tokens exactly.

### Training configuration (2026-11-30 and 2026-12-01)

The user asked for a suggested configuration for two H200 GPUs and accepted it
("Okay let's continue and start coding"). It is in `configs/360m.yaml`:

- AdamW, betas 0.9/0.95, eps 1e-8; weight decay 0.1 on matrices and the
  embedding, none on norm gains; gradient clipping at norm 1.0.
- Peak learning rate 6e-4 (to be checked in the pilot), linear warmup for 500
  updates, cosine decay to 10% of peak.
- 256 windows (524,288 tokens) per update, 14,000 updates = 7.34B tokens, 76%
  of the training stream.
- bf16 autocast with RMSNorm and the loss in float32; no dropout.
- Multi-GPU by plain PyTorch `DistributedDataParallel` under `torchrun`. This
  replaces Hugging Face Accelerate from section 8's earlier plan; the user
  asked why and agreed after the trade-offs were laid out (Accelerate's
  built-in state checkpointing against seeing and controlling the mechanism
  ourselves, with our deterministic data order).

Benchmark (job 742232, 360M model, H200, 2,048-token windows):

| Layout | Tokens/s | Peak GPU memory |
|---|---|---|
| 1 GPU, micro-batch 8, uncompiled | 78,000 | 39.9 GiB |
| 1 GPU, micro-batch 16, uncompiled | 83,000 | 75.0 GiB |
| 1 GPU, micro-batch 32, uncompiled | out of memory | over 139.8 GiB |
| 1 GPU, micro-batch 32, compiled | 143,000 | 108.6 GiB |
| 2 GPUs, micro-batch 32, compiled, 256 windows/update | 283,000 | 113.6 GiB each |

Uncompiled training needs about 4.4 GiB per window. Set from this by Claude,
reported to the user: `compile: true`, `micro_batch_size: 32` (4 micro-batches
per GPU per update). At 283,000 tokens/s the 7.34B-token run takes about 7.2
hours. An 80 GiB H100 could not hold a micro-batch of 32. The two-GPU job
waited about 4.4 hours in the queue (submitted 17:15, finished 21:45); single-GPU jobs had started within minutes.

Decisions taken by the user on 2026-12-01:

- Checkpoints every 500 updates, newest 3 kept on scratch (about 4.3 GB each).
- Hugging Face: upload the final model only, to a private repository.
- Tracking: Weights & Biases in addition to the JSONL log.
- Pilot: learning-rate comparison only (3e-4, 6e-4, 1.2e-3, about 300 updates
  each); no initialisation comparison.

Implementation notes: a checkpoint holds model, optimiser, step and config.
Data order and learning rate are functions of the step, so a resumed run
reproduces an uninterrupted one exactly (tested on CPU). A run stops early,
after saving, on SIGTERM or at a per-session time or step limit, and writes
`status.json` for job scripts.

Hardware checks (jobs 742764 and 742864, 360M model, two H200s): compiled and
uncompiled training give the same losses to four digits over 20 updates; a
run stopped after 10 updates and resumed reaches the same losses as a straight
run (validation 8.914 in both), with gradient norms differing in the fourth
digit, as they also do between two straight runs; SIGTERM sent to `torchrun`
mid-run produced a checkpoint within 7 seconds and `status.json` marked the
run unfinished. `torchrun` itself exits with status 1 after a signal, so job
scripts must read `status.json`, not the exit status. Early stops exit with
status 0, because `torchrun` kills the other processes on any non-zero exit.

### Learning-rate pilot (2026-12-01)

Job 742906 ran the first 1,000 updates of the full schedule (500 of warmup,
500 near the peak, 524M tokens) at three peak learning rates on two GPUs. The
plan had been 300 updates per run; that was changed because a 300-update run
ends at 60% of the peak rate.

| Update | 3e-4 | 6e-4 | 1.2e-3 |
|---|---|---|---|
| 300 (validation loss) | 5.195 | 4.931 | 4.855 |
| 400 | 4.903 | 4.612 | 6.693 |
| 500 | 4.597 | 4.368 | 4.190 |
| 700 | 4.103 | 3.904 | 3.822 |
| 900 | 3.832 | 3.688 | 3.638 |
| 1,000 (training loss) | 3.692 | 3.570 | 3.515 |

The 1.2e-3 run had a validation spike at update 400 (during warmup) and, found
later when plotting the logs, a gradient norm of 18.4 at update 540 at the
peak rate, where training loss rose from 4.06 to 4.70. Its lead over
6e-4 shrank from 0.18 at update 500 to 0.05 at update 900. User decision:
**peak learning rate 6e-4**. The pilot covers 7% of the run and cannot rule out
that 1.2e-3 would finish slightly ahead. Pilot checkpoints were deleted and
the logs kept under `runs/pilot-lr*`.

### Full run

`jobs/train_360m.pbs` (12 h walltime, stops itself after 11 h, resubmits
itself if unfinished and progressing). First submitted as job 743054 on
2026-12-01, run name `360m`.

The run finished in that one job on 2026-12-01: 14,000 updates in 7 h 32 min
at 273k tokens per second. Validation loss 2.787 on the full 10M held-out
tokens (perplexity 16.2), 2.828 on the 1M subset, final training loss 2.793.
Validation loss fell at every 500-update reading.

### Publishing (2026-12-01)

`python -m llm_pretraining.export` converts the final checkpoint to a Hugging
Face folder and uploads it. User decisions: private repository
`johnrhimawan/llama-360m-fineweb-edu`, Apache-2.0 on the model card, data and
output paths removed from the uploaded training config. The exported model's
logits equal the checkpoint's exactly.

### Evaluation (2026-12-02)

User decisions: run out-of-domain perplexity (WikiText-103), BLiMP, the
SmolLM2 multiple-choice set and the generation tasks (TriviaQA, GSM8K);
write perplexity and BLiMP ourselves (`src/llm_pretraining/evaluate.py`) and
use lm-evaluation-harness 0.4.13 for the benchmark tasks; run the published
SmolLM2-360M and GPT-2 medium through the same code as references.

Job 744437 (one GPU, 1 h 41 min). Our model is level with GPT-2 medium and 5
to 20 points behind SmolLM2-360M on multiple choice; all three are within 1.3
points on BLiMP. The harness reproduces SmolLM2's published scores to within
2 points except Winogrande. CommonsenseQA is uninformative in the harness's
letter format (all models at chance). Full table in the report's Evaluation
section; result files in `paper/data/eval/`. The user judged the result
reasonable for the amount of data.

### Job resubmission test (2026-12-03)

A 40-update run that stops after 20 was used to exercise the job script's
self-resubmission. The first attempt (job 745914) saved its checkpoint and then
failed with `qsub: command not found`: compute nodes do not have the PBS
commands on `PATH`. The script now falls back to
`/cm/shared/apps/pbspro/current/bin/qsub` and passes only `RUN_NAME` and
`TRAIN_ARGS` to the next job. The retest passed: job 746659 stopped at update 20
and submitted job 746723, which resumed at update 20 and finished at 40.

### 1.7B model (2026-12-02 and 2026-12-03)

Decisions, with who made them:

1. Size and shape. The user asked to move on to "the 1B model" and gave no
   preference on shape or data, then said to refer to SmolLM2-1.7B and chose to
   adopt its exact shape: hidden 2048, 24 blocks, 32 heads with 32 key/value
   heads, MLP 8192, RoPE base 130000, 1,711,376,384 parameters. The
   implementation reproduces the published model's logits.
2. Token budget. The user chose 34B tokens (20 per parameter, as for the 360M
   run) over one pass of the 19.0B already packed, two passes, or a shorter run.
3. Learning rate. The user chose a pilot of 3e-4 against 6e-4, 1,000 updates
   each (job 746850). Warmup stays at 500 updates, carried over from the 360M
   run by Claude; the pilot tests its stability.
4. Disk space. The scratch quota is 1 TB with about 160 GB free. The user chose
   to delete raw parquet files once tokenized, and the 19B packed set after the
   pilot. The dataset revision and file lists are pinned, so the raw files can
   be fetched again.

Data so far:

- First extension (job 746021): 16 files of the 100BT sample, 11,211,508
  documents and 11.72B tokens. Packed with the 10BT documents and the unchanged
  validation set into `fineweb-edu-19bt-seed0`: 18,155,628 training documents,
  19,039,240,262 stream tokens, 9,296,504 windows. 2,718,369 duplicate
  documents were removed, against 403,945 for the 10BT sample alone, so about a
  fifth of the new documents repeated existing ones.
- Second extension (job 747361): 28 more files
  (`configs/fineweb-edu-100bt-files-2.txt`), 19,480,497 documents and 20.36B
  tokens. All three token sets were packed with the unchanged validation set
  (byte-identical file) into `fineweb-edu-34bt-seed0`: 32,077,914 training
  documents, 33,744,756,933 stream tokens, 16,476,932 windows in 338 shards.
  8,276,578 duplicates were removed from 40,364,106 documents. The 19B packed
  set and all raw parquet files were then deleted.

Benchmark (jobs 746025 and 746667, compiled):

| Layout | Micro-batch | Tokens/s | GPU memory |
|---|---|---|---|
| 1 GPU, one micro-batch per update | 8 | 43,600 | 64.5 GiB |
| 1 GPU, one micro-batch per update | 16 | 45,300 | 106.7 GiB |
| 1 GPU | 32 | out of memory | |
| 2 GPUs, 256 windows per update | 8 | 83,700 | 86.2 GiB |
| 2 GPUs, 256 windows per update | 16 | out of memory | |

Accumulating gradients over several micro-batches under DDP costs about 22 GiB
more than a single micro-batch per update. The cause has not been investigated.
The run uses micro-batch 8. At 83,700 tokens/s, 34B tokens take about 113 hours
on two GPUs (226 GPU-hours), so two chained 72-hour jobs.

Learning-rate pilot (job 746850, 1,000 updates each on the 19B corpus, warmup
500): validation loss at update 900 was 3.580 at 3e-4 and 3.526 at 6e-4.
Neither diverged. At 6e-4 the training loss rose by 0.12 around update 780 and
recovered within 30 updates. The user chose 6e-4, and checkpoints every 1,000
updates keeping the last 3 (about 20 GB each).

The run (`configs/1.7b.yaml`, `jobs/train_1.7b.pbs`): 64,363 updates, one pass
over the 33.7B-token corpus, 19.7 tokens per parameter, about 113 hours on two
GPUs in two chained 72-hour jobs. Each job stops itself after 70.5 hours.

### 1.7B result, publishing and evaluation (2026-12-09)

- The run finished in two jobs (748562 and 753147): 70.5 hours to update
  40,007, self-resubmission, then 42.4 hours to update 64,363. 112.9 hours on
  two GPUs, 226 GPU-hours. Validation loss 2.394 on the full validation set
  (perplexity 11.0), 2.431 on the 488-window subset. The 360M model scored
  2.787 and 2.828 on the same tokens.
- Publishing: the user chose the private repository
  `johnrhimawan/llama-1.7b-fineweb-edu`, same licence and path stripping as the
  360M model. The exported model's logits were not compared with the
  checkpoint's for this model.
- Evaluation: the user chose the same suite on our model and the published
  SmolLM2-1.7B (job 756663, 1.2 hours on one GPU). Result files are in
  `paper/data/eval/`. Our 1.7B model is about level with SmolLM2-360M on the
  multiple-choice tasks and 5 to 17 points behind SmolLM2-1.7B.
- Storage: after the run the user chose to delete the older checkpoints, the
  packed training shards and the token files (about 212 GB). The final
  checkpoint of each run, the exports, the validation file, manifests, shuffle
  orders and per-document metadata remain. Training again on this data needs a
  fresh download, tokenization and packing.

- Exports (2026-12-10): the user approved deleting the exported model folders
  on scratch (7.8 GB) after every file was confirmed present on Hugging Face
  at the same size. The final training checkpoints remain.
- Report: the user asked for a "Lessons" section, added as
  `paper/sections/11_lessons.tex`.

### Still open

1. Cause of the extra 22 GiB under gradient accumulation at 1.7B.
2. Total GPU-hour budget and the next experiment.

## References consulted during planning

- [Hugging Face Llama model documentation](https://huggingface.co/docs/transformers/main/en/model_doc/llama)
- [Accelerate quicktour](https://huggingface.co/docs/accelerate/en/quicktour)
- [Accelerate checkpointing](https://huggingface.co/docs/accelerate/en/usage_guides/checkpoint)
- [FineWeb-Edu dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
- [FineWeb-Edu 10B-token sample files](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/main/sample/10BT)
- [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/html/2203.15556v1)
- [SmolLM2-360M model card, an example of a longer training budget](https://huggingface.co/HuggingFaceTB/SmolLM2-360M)
- [Hugging Face storage policy](https://huggingface.co/docs/hub/storage-limits)
- [Hugging Face dataset streaming](https://huggingface.co/docs/datasets/stream)
- [W&B SDK initialization and resume behavior](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_init.py)
