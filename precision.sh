HF_ENDPOINT=https://hf-mirror.com python main_moe.py --model=Qwen/Qwen3-30B-A3B-Instruct-2507 --log_dir=qwen3moe
HF_ENDPOINT=https://hf-mirror.com python main_moe.py --model=Qwen/Qwen3-30B-A3B-Instruct-2507 --quantization=fp8 --log_dir=qwen3moe_fp8
HF_ENDPOINT=https://hf-mirror.com python main_moe.py --model=deepseek-ai/DeepSeek-V2-Lite --log_dir=dpsk
HF_ENDPOINT=https://hf-mirror.com python main_moe.py --model=deepseek-ai/DeepSeek-V2-Lite --quantization=fp8 --log_dir=dpsk_fp8

HF_ENDPOINT=https://hf-mirror.com python main_dense.py --model=Qwen/Qwen3-4B-Instruct-2507 --log_dir=qwen_4b
HF_ENDPOINT=https://hf-mirror.com python main_dense.py --model=meta-llama/Meta-Llama-3-8B-Instruct --log_dir=llama_8b
