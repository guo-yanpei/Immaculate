from vllm import LLM, SamplingParams
import random
import numpy as np
import torch
import pickle
from datasets import load_dataset
from hashlib import md5
import os
import shutil

def set_seed(seed):
    """Set seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

CACHE_PREFIX = '/root/autodl-tmp/'
LOG_PREFIX = f"{CACHE_PREFIX}/logs/qwen3moe_fp8/"

dataset = load_dataset(
    "openai_humaneval", 
    split="test", 
    cache_dir=f"{CACHE_PREFIX}/dataset"
)

prompt = [sample['prompt'] for sample in dataset]

if os.path.exists(LOG_PREFIX):
    shutil.rmtree(LOG_PREFIX)
set_seed(42)
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
llm = LLM(
    model=MODEL,
    trust_remote_code=True,
    tensor_parallel_size=1,          # single GPU first
    gpu_memory_utilization=0.85,     # give headroom
    max_model_len=4096,              # start modest, scale later
    download_dir=CACHE_PREFIX,
    quantization="fp8",
    enforce_eager=True,
)
sp = SamplingParams(temperature=0.7, top_k=20, top_p=0.8, max_tokens=512)

out = llm.generate(prompt, sp)
for idx, text in enumerate(prompt):
    path = LOG_PREFIX + md5(text.encode('utf-8')).hexdigest()[:16]
    os.makedirs(path, exist_ok=True)
    assert len(out[idx].outputs[0].token_ids) == len(out[idx].topk_indices) == len(out[idx].topp_indices) == len(out[idx].topk_logits) == len(out[idx].selected_expert_ids)
    with open(f"{path}/topk_indices.pkl", 'wb') as f:
        pickle.dump(out[idx].topk_indices, f)

    with open(f"{path}/topp_indices.pkl", 'wb') as f:
        pickle.dump(out[idx].topp_indices, f)

    with open(f"{path}/topk_logits.pkl", 'wb') as f:
        pickle.dump(out[idx].topk_logits, f)

    np.save(f"{path}/output_token_ids.npy", np.array(out[idx].outputs[0].token_ids))

    with open(f"{path}/expert_ids.pkl", 'wb') as f:
        pickle.dump(out[idx].selected_expert_ids, f)

print("finish successfully!")
