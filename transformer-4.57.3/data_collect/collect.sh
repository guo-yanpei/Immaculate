#!/usr/bin/env bash
# Reproduces the per-token TV-distance histograms in Table 1 (tab:global_threshold).
# Each call prints the count per histogram bin for one (model, deployment) log dir.
set -euo pipefail
cd "$(dirname "$0")"

# Dense models (LLaMA3-70B, Qwen3-32B) plus their substitution attackers.
python3 dense.py --log_dir=llama70b
python3 dense.py --log_dir=llama70b_fp8
python3 dense.py --log_dir=llama8b
python3 dense.py --log_dir=qwen32b
python3 dense.py --log_dir=qwen32b_fp8
python3 dense.py --log_dir=qwen14b

# MoE models (Qwen3-30B-A3B, DeepSeek-V2-Lite).
python3 moe.py --log_dir=qwen3moe
python3 moe.py --log_dir=qwen3moe_fp8
python3 moe.py --log_dir=dpsk
python3 moe.py --log_dir=dpsk_fp8
