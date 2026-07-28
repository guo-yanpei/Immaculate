#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

mkdir -p vllm/vllm_flash_attn
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}" \
MAX_JOBS="${MAX_JOBS:-16}" \
python3 -m pip install -e . -v --no-build-isolation
