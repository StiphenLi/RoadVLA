#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then echo "Usage: $0 CHECKPOINT [CONFIG] [SPLIT]"; exit 2; fi
cd "$(dirname "$0")/.."
source .venv/bin/activate
python evaluate.py --checkpoint "$1" --config "${2:-configs/surround.yaml}" --split "${3:-test}"
