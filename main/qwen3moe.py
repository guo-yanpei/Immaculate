from vllm import LLM, SamplingParams
import random
import numpy as np
import torch
import pickle
from datasets import load_dataset
from hashlib import md5
import os

def set_seed(seed):
    """Set seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

CACHE_PREFIX = '/root/autodl-tmp'

dataset = load_dataset(
    "openai_humaneval", 
    split="test", 
    cache_dir=f"{CACHE_PREFIX}/dataset"
)

prompt = [sample['prompt'] for sample in dataset]

set_seed(42)
MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"
llm = LLM(
    model=MODEL,
    trust_remote_code=True,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    max_model_len=4096,
    download_dir=CACHE_PREFIX,
    dtype="bfloat16",
    enforce_eager=True,
    enable_prefix_caching=False,
)
sp = SamplingParams(temperature=0.7, top_k=20, top_p=0.8, max_tokens=512)

out = llm.generate(prompt, sp)

for idx, text in enumerate(prompt):
    path = f"{CACHE_PREFIX}/logs/qwen3moe/" + md5(text.encode('utf-8')).hexdigest()[:16]
    os.makedirs(path, exist_ok=True)

    prefill_chunk = 0
    input_len = len(out[idx].prompt_token_ids)
    while input_len > 0:
        input_len -= out[idx].selected_expert_ids[prefill_chunk].shape[1]
        prefill_chunk += 1
    assert input_len == 0
    if prefill_chunk > 1:
        out[idx].selected_expert_ids[prefill_chunk - 1] = np.concatenate(out[idx].selected_expert_ids[:prefill_chunk], axis=1)
        out[idx].selected_expert_ids =  out[idx].selected_expert_ids[prefill_chunk-1:]

    assert len(out[idx].topk_indices) == len(out[idx].topk_logits) == len(out[idx].selected_expert_ids)
    assert len(out[idx].outputs[0].token_ids) == len(out[idx].topk_logits)
    
    with open(f"{path}/topk_indices.pkl", 'wb') as f:
        pickle.dump(out[idx].topk_indices, f)

    with open(f"{path}/topk_logits.pkl", 'wb') as f:
        pickle.dump(out[idx].topk_logits, f)

    np.save(f"{path}/output_token_ids.npy", np.array(out[idx].outputs[0].token_ids))
    np.save(f"{path}/input_token_ids.npy", np.array(out[idx].prompt_token_ids))

    with open(f"{path}/expert_ids.pkl", 'wb') as f:
        pickle.dump(out[idx].selected_expert_ids, f)

print("finish successfully!")
