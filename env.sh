# Source from the repo root, on the login node and in every PBS job:
#   source env.sh
# Home has a 40 GB quota, so the environment, caches, data and checkpoints live on
# scratch. Scratch purges files older than 60 days: anything worth keeping
# (milestone checkpoints) must be uploaded to Hugging Face.
source ~/scratch_env.sh

export LLMPT_ROOT="$SCRATCH/llm-pretraining"        # data/, ckpt/, logs/
export UV_PROJECT_ENVIRONMENT="$SCRATCH/venvs/llm-pretraining"
export UV_LINK_MODE=copy
export PYTHONNOUSERSITE=1
mkdir -p "$LLMPT_ROOT"/{data,ckpt,logs}
