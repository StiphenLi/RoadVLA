#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m dataset.download_nuscenes_mini --root "${1:-data/nuscenes}"

