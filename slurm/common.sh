# Shared by setup.sh and every job. Change paths here only.
export WORK="${WORK:-/scratch/users/$USER/spectral}"     # clips, latents, environment; files unused for 90 days are deleted
export HF_HOME="${HF_HOME:-/scratch/users/$USER/hf}"     # model weights, 80 GB
export ROOT="${ROOT:-$WORK/video}"                       # --root of every script
export SCENES="${SCENES:-$WORK/takes/scenes.csv}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/uv-cache}"     # home has only 50 GB
export VENV="${VENV:-$WORK/venv}"

start_job() {
    source "$VENV/bin/activate"
    export HF_HUB_OFFLINE=1                              # a job must never download or silently change a model
    nvidia-smi --query-gpu=name,memory.total --format=csv
}
