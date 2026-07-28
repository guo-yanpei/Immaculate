#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python3 main_dense.py --model=meta-llama/Meta-Llama-3-70B-Instruct --fp16 --log_dir=llama70b
python3 main_dense.py --model=meta-llama/Meta-Llama-3-70B-Instruct --fp16 --log_dir=llama70b_fp8
python3 main_dense.py --model=meta-llama/Meta-Llama-3-8B-Instruct --fp16 --log_dir=llama8b
# python3 main_moe.py --model=Qwen/Qwen3-30B-A3B-Instruct-2507 --fp16 --log_dir=qwen3moe
# python3 main_moe.py --model=Qwen/Qwen3-30B-A3B-Instruct-2507 --fp16 --log_dir=qwen3moe_fp8
# python3 main_dense.py --model=Qwen/Qwen3-32B --fp16 --log_dir=qwen32b
# python3 main_dense.py --model=Qwen/Qwen3-32B --fp16 --log_dir=qwen32b_fp8
# python3 main_dense.py --model=Qwen/Qwen3-14B --fp16 --log_dir=qwen14b
