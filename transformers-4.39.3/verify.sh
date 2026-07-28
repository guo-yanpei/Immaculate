#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

: "${IMMACULATE_DEEPSEEK_MODEL_PATH:?Set IMMACULATE_DEEPSEEK_MODEL_PATH to the local model snapshot.}"

python3 main_deepseek.py --log_dir=dpsk
python3 main_deepseek.py --log_dir=dpsk_fp8
