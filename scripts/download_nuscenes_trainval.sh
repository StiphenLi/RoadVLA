#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m dataset.download_nuscenes_trainval \
  --root "${1:-data/nuscenes}" \
  --archive-dir "${2:-data/nuscenes-archives}" --cameras all
