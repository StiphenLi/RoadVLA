#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
"$PYTHON_BIN" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url "$TORCH_INDEX"
python -c 'import torch; assert tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 6), "Choose a PyTorch index providing torch >= 2.6 (cu128 or newer for your GPU)."'
python -m pip install -e ".[nuscenes,train,dev]"
python -m pip check
python scripts/verify_setup.py
