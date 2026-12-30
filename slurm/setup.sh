#!/bin/bash
# One-time setup on a FarmShare login node:  bash slurm/setup.sh
# Before running it: accept the terms of https://huggingface.co/nvidia/Cosmos-1.0-Guardrail and create a read token.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/common.sh
mkdir -p "$WORK" "$HF_HOME" "$ROOT" logs

command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
# The versions the tests passed with. This PyTorch uses CUDA 13; if the GPU driver is too old for it, add --torch-backend=auto.
uv pip install "torch==2.16.0" "torchvision==0.29.2" "diffusers==0.43.0" "transformers==5.27.1" accelerate sentencepiece "cosmos-guardrail==0.3.2" \
    pytest -e .

hf auth whoami >/dev/null 2>&1 || hf auth login
python -c "from spectral_forensics.video_gen import download; download()"

command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null ||
    echo "ffmpeg not found: try 'module avail ffmpeg', or run scripts/10_prepare_clips.py on your laptop and copy clips/ to $ROOT"
echo "Setup finished."
