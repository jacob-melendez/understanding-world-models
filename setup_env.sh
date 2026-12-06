#!/usr/bin/env bash
# Create the S2 environment: .venv (Python 3.11, CPU torch), DIAMOND dependencies, DIAMOND clone at a pinned commit,
# and this package in editable mode. Idempotent and non-interactive.
set -euo pipefail
cd "$(dirname "$0")"

UV="${UV:-$HOME/.local/bin/uv}"
command -v "$UV" >/dev/null 2>&1 || UV=uv
DIAMOND_COMMIT=5bcd1599755b4f2fae8e5e079e02f0728e174965

if [ ! -x .venv/bin/python ]; then
  "$UV" venv --python 3.11 .venv
fi
PY=.venv/bin/python

# The CPU index redirects to download-r2.pytorch.org, which the sandbox proxy blocks; fetch the wheel directly.
if ! "$PY" -c "import torch" 2>/dev/null; then
  mkdir -p data/wheels
  WHL=data/wheels/torch-2.4.1+cpu-cp311-cp311-linux_x86_64.whl
  [ -s "$WHL" ] || curl -fL --retry 4 -o "$WHL" "https://download.pytorch.org/whl/cpu/torch-2.4.1%2Bcpu-cp311-cp311-linux_x86_64.whl"
  "$UV" pip install --python "$PY" "$WHL"
fi
"$UV" pip install --python "$PY" \
  "numpy==1.26.0" "gymnasium==0.29.1" "ale-py==0.9.0" "hydra-core==1.3.2" "omegaconf" \
  "huggingface-hub" "torcheval==0.0.7" "opencv-python-headless" "h5py" "tqdm" "pillow" \
  scipy pandas matplotlib scikit-image pytest

mkdir -p third_party
if [ ! -d third_party/diamond/.git ]; then
  git clone https://github.com/eloialonso/diamond.git third_party/diamond
fi
git -C third_party/diamond fetch --quiet origin "$DIAMOND_COMMIT" 2>/dev/null || true
git -C third_party/diamond checkout --quiet "$DIAMOND_COMMIT"

"$UV" pip install --python "$PY" -e ".[dev]"
"$PY" -c "import torch, gymnasium, ale_py, hydra; print('torch', torch.__version__, 'gym', gymnasium.__version__, 'ale', ale_py.__version__)"
