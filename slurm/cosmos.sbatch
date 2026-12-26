#!/bin/bash
# Submit from the repository root. MODE is continue, text or chain; anything after the file name goes to the script:
#   MODE=continue sbatch slurm/cosmos.sbatch --seeds 0 1 2
#   MODE=chain    sbatch slurm/cosmos.sbatch --seeds 0        (after "continue", whose clips are the first chunk)
# The pilot sets the time limit. Override it, and the scenes, on the command line: sbatch --time=02:00:00 --array=0 slurm/cosmos.sbatch
#SBATCH --job-name=cosmos
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --array=0-19%4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
start_job
python scripts/11_generate_cosmos.py --mode "${MODE:?set MODE to continue, text or chain}" --scene "$SLURM_ARRAY_TASK_ID" \
    --scenes "$SCENES" --root "$ROOT" "$@"
