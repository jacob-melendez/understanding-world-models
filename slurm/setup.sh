#!/bin/bash
# One-time setup:  bash slurm/setup.sh
# It hashes and loads large files, so run it on an interactive node rather than a login node:
#   srun --partition=interactive --qos=interactive --cpus-per-task=8 --mem=32G --time=04:00:00 --pty bash
# If it is interrupted, run it again: finished downloads are kept.
# Before running it: accept the terms of https://huggingface.co/nvidia/Cosmos-1.0-Guardrail and create a read token.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/common.sh
mkdir -p "$WORK" "$HF_HOME" "$ROOT" logs

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
# The versions the tests passed with. This PyTorch uses CUDA 13.2, which FarmShare's driver (595.112) supports.
uv pip install "torch==2.16.0" "torchvision==0.29.2" "diffusers==0.43.0" "transformers==5.27.1" accelerate sentencepiece "cosmos-guardrail==0.3.2" \
    pytest -e .

hf auth whoami >/dev/null 2>&1 || hf auth login
python -c "from spectral_forensics.video_gen import download; download()"

echo "Setup finished."
