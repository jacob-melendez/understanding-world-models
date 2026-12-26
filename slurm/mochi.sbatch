#!/bin/bash
# Submit from the repository root:  sbatch slurm/mochi.sbatch
# Each stage skips finished files, so a job that ran out of time can simply be submitted again.
#SBATCH --job-name=mochi
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-19%4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
start_job
for stage in encode denoise decode; do
    python scripts/12_generate_mochi.py --stage "$stage" --scene "$SLURM_ARRAY_TASK_ID" --scenes "$SCENES" --root "$ROOT"
done
