#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m dataset.preprocess_nuscenes --config "${1:-configs/surround.yaml}"
