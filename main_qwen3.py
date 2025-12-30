from vllm import LLM, SamplingParams
import random
import pickle
import numpy as np
import torch
import sys, io, traceback
import math


def set_seed(seed):
    """Set seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
print("A) building LLM")
llm = LLM(
    model=MODEL,
    trust_remote_code=True,
    tensor_parallel_size=1,          # single GPU first
    gpu_memory_utilization=0.85,     # give headroom
    max_model_len=4096,              # start modest, scale later
    download_dir="/root/autodl-tmp",
    enforce_eager=True,
)

print("B) sampling params")
sp = SamplingParams(temperature=0.7, top_k=20, top_p=0.8, max_tokens=5)

print("C) generate")
prompt = ["Where is capital of France?"]
out = llm.generate(prompt, sp)
print("finish inference")
print("output 0:\n", out[0].outputs[0].text)
with open('/root/autodl-tmp/logs/topk_indices.pkl', 'wb') as f:
    pickle.dump(out[0].topk_indices, f)

with open('/root/autodl-tmp/logs/topp_indices.pkl', 'wb') as f:
    pickle.dump(out[0].topp_indices, f)

print("output 0 top_k:\n", out[0].topk_indices)
print("output 0 top_p:\n", out[0].topp_indices)
print("output 0 subset_probs:\n", out[0].subset_probs)

with open('/root/autodl-tmp/logs/subset_probs.pkl', 'wb') as f:
    pickle.dump(out[0].subset_probs, f)

np.save("/root/autodl-tmp/logs/output_token_ids.npy", np.array(out[0].outputs[0].token_ids))
