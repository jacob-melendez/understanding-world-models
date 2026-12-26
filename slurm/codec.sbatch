#!/bin/bash
# Codec control for both models. Submit from the repository root:  sbatch slurm/codec.sbatch
#SBATCH --job-name=codec
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --array=0-19%4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/common.sh
start_job
for model in cosmos mochi; do
    python scripts/13_vae_roundtrip.py --model "$model" --scene "$SLURM_ARRAY_TASK_ID" --scenes "$SCENES" --root "$ROOT" "$@"
done
