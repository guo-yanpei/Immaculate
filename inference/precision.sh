#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 main_moe.py --model=Qwen/Qwen3-30B-A3B-Instruct-2507 --log_dir=qwen3moe
python3 main_moe.py --model=Qwen/Qwen3-30B-A3B-Instruct-2507 --quantization=fp8 --log_dir=qwen3moe_fp8
python3 main_moe.py --model=deepseek-ai/DeepSeek-V2-Lite --log_dir=dpsk
python3 main_moe.py --model=deepseek-ai/DeepSeek-V2-Lite --quantization=fp8 --log_dir=dpsk_fp8

python3 main_dense.py --model=Qwen/Qwen3-32B --log_dir=qwen32b
python3 main_dense.py --model=Qwen/Qwen3-32B --quantization=fp8 --log_dir=qwen32b_fp8
python3 main_dense.py --model=Qwen/Qwen3-14B --log_dir=qwen14b

python3 main_dense.py --model=meta-llama/Meta-Llama-3-70B-Instruct --log_dir=llama70b
python3 main_dense.py --model=meta-llama/Meta-Llama-3-70B-Instruct --quantization=fp8 --log_dir=llama70b_fp8
python3 main_dense.py --model=meta-llama/Meta-Llama-3-8B-Instruct --log_dir=llama8b
