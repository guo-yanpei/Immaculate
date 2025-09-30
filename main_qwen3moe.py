from vllm import LLM, SamplingParams
import random
import numpy as np
import torch
import sys, io, traceback


def set_seed(seed):
    """Set seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
print("A) building LLM")
llm = LLM(
    model=MODEL,
    trust_remote_code=True,
    tensor_parallel_size=1,          # single GPU first
    # Remove kv_cache_dtype until confirmed stable
    kv_cache_dtype="fp8_e4m3",
    gpu_memory_utilization=0.85,     # give headroom
    max_model_len=4096,              # start modest, scale later
    download_dir="/root/autodl-tmp",
)

print("B) sampling params")
sp = SamplingParams(temperature=0.2, top_p=0.9, repetition_penalty=1.1, max_tokens=1024)

print("C) generate")
prompt = ["Where is capital of France?", "What's 2 + 3?", "Explain the theory of relativity in simple terms."]
out = llm.generate(prompt, sp)
print("finish inference")
print("output 0:\n", out[0].outputs[0].text)
print("output 1:\n", out[1].outputs[0].text)
print("output 2:\n", out[2].outputs[0].text)
print("expert_ids 0: \n", out[0].selected_expert_ids)