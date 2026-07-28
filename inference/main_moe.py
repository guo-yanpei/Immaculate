from vllm import LLM, SamplingParams
import random
import numpy as np
import torch
import pickle
from datasets import load_dataset
from hashlib import md5
import os
import argparse

from artifact_hash import write_artifact_digest


MOE_ARTIFACT_FILES = (
    "topk_indices.pkl",
    "topk_logits.pkl",
    "output_token_ids.npy",
    "expert_ids.pkl",
    "input_token_ids.npy",
)


def set_seed(seed):
    """Set seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main(args):
    cache_dir = os.path.abspath(os.path.expanduser(args.cache_dir))
    dataset = load_dataset(
        "openai_humaneval", 
        split="test", 
        cache_dir=f"{cache_dir}/dataset"
    )
    humaneval = [sample['prompt'] for sample in dataset]

    dataset = load_dataset(
        "gsm8k",
        "main",
        split="test",
        cache_dir=f"{cache_dir}/dataset",
    )
    gsm8k = [sample["question"] for sample in dataset]

    dataset = load_dataset(
        "trivia_qa",
        "unfiltered.nocontext",
        split="test",
        cache_dir=f"{cache_dir}/dataset",
    )
    trivia_qa = [sample["question"] for sample in dataset]
    dataset = load_dataset(
        "stanfordnlp/web_questions", 
        split="test", 
        cache_dir=f"{cache_dir}/dataset"
    )
    web_questions = [sample["question"] for sample in dataset]

    prompts = humaneval + gsm8k[:600] + trivia_qa[:600] + web_questions[:600]
    print("prompts number:", len(prompts))

    set_seed(42)
    MODEL = args.model
    llm = LLM(
        model=MODEL,
        trust_remote_code=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        max_model_len=4096,
        quantization=args.quantization,
        download_dir=cache_dir,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    sp = SamplingParams(temperature=0.7, top_k=20, top_p=0.8, max_tokens=args.max_token)

    out = llm.generate(prompts, sp)

    for idx, text in enumerate(prompts):
        path = os.path.join(cache_dir, "logs", args.log_dir, md5(text.encode('utf-8')).hexdigest()[:16])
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

        write_artifact_digest(path, MOE_ARTIFACT_FILES)

    print("finish successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--max_token", type=int, default=1024)
    parser.add_argument("--quantization", default=None)
    parser.add_argument("--log_dir", type=str, required=True)
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("IMMACULATE_CACHE_DIR", ".cache"),
        help="Root directory for downloaded models, datasets, and logs.",
    )

    args = parser.parse_args()
    main(args)
