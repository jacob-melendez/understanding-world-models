#!/bin/bash
# One-time setup on a FarmShare login node:  bash slurm/setup.sh
# Before running it: accept the terms of https://huggingface.co/nvidia/Cosmos-1.0-Guardrail and create a read token.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/common.sh
mkdir -p "$WORK" "$HF_HOME" "$ROOT" logs

command -v uv >/dev/null || { python3 -m pip install --user uv; export PATH="$HOME/.local/bin:$PATH"; }
[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
source "$VENV/bin/activate"
uv pip install "torch>=2.6" torchvision "diffusers==0.43.0" "transformers>=5" accelerate sentencepiece "cosmos-guardrail==0.3.2" \
    pytest -e .

hf auth whoami >/dev/null 2>&1 || hf auth login
python -c "from spectral_forensics.video_gen import download; download()"

command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null ||
    echo "ffmpeg not found: try 'module avail ffmpeg', or run scripts/10_prepare_clips.py on your laptop and copy clips/ to $ROOT"
echo "Setup finished. GPU and limits:"
sinfo -p gpu -o "%P %N %G %l %D %t" || true
