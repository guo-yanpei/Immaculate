import random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import pickle
from datasets import load_dataset
from hashlib import md5
from log import verification_log
import argparse
import os

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main(args):
    set_seed(42)

    MODEL = args.model
    CACHE_DIR = os.path.abspath(os.path.expanduser(args.cache_dir))
    MAX_NEW_TOKEN = args.max_token
    BATCH_SIZE = args.batch_size

    dataset = load_dataset(
        "openai_humaneval", 
        split="test", 
        cache_dir=f"{CACHE_DIR}/dataset"
    )
    humaneval = [sample['prompt'] for sample in dataset]

    dataset = load_dataset(
        "gsm8k",
        "main",
        split="test",
        cache_dir=f"{CACHE_DIR}/dataset",
    )
    gsm8k = [sample["question"] for sample in dataset]

    dataset = load_dataset(
        "trivia_qa",
        "unfiltered.nocontext",
        split="test",
        cache_dir=f"{CACHE_DIR}/dataset",
    )
    trivia_qa = [sample["question"] for sample in dataset]
    dataset = load_dataset(
        "stanfordnlp/web_questions", 
        split="test", 
        cache_dir=f"{CACHE_DIR}/dataset"
    )
    web_questions = [sample["question"] for sample in dataset]

    prompts = gsm8k[:600] + trivia_qa[:600] + web_questions[:600]
    print("prompts number:", len(prompts))

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL,
        cache_dir=CACHE_DIR,
        trust_remote_code=True,
    )

    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL,
        dtype=torch.float16 if args.fp16 else torch.float32,
        device_map="auto",
        cache_dir=CACHE_DIR,
        trust_remote_code=True,
    )
    model.eval()

    for start_idx in range(0, len(prompts), BATCH_SIZE):
        end_idx = min(len(prompts), start_idx + BATCH_SIZE)
        verification_log.__init__(end_idx - start_idx)
        vllm_topk_indices = []
        vllm_topk_logits = []
        vllm_output_token_ids = []
        for idx in range(start_idx, end_idx, 1):
            path = os.path.join(CACHE_DIR, "logs", args.log_dir, md5(prompts[idx].encode('utf-8')).hexdigest()[:16])

            with open(f"{path}/topk_indices.pkl", 'rb') as f:
                vllm_topk_indices.append(pickle.load(f))

            with open(f"{path}/topk_logits.pkl", 'rb') as f:
                vllm_topk_logits.append(pickle.load(f))

            vllm_output_token_ids.append(np.load(f"{path}/output_token_ids.npy"))
    
        enc = tokenizer(
            prompts[start_idx:end_idx],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}

        topk_indices = []
        topk_logits = []
        output_token_ids = []
        L_topk = vllm_topk_indices[0][1].shape[0]
        for i in range(MAX_NEW_TOKEN):
            arr_list = []
            for j in range(end_idx - start_idx):
                arr_list.append(vllm_topk_indices[j][i] if len(vllm_topk_indices[j]) > i else np.zeros(L_topk, dtype=np.int64))
            topk_indices.append(np.stack(arr_list))

            arr_list = []
            for j in range(end_idx - start_idx):
                arr_list.append(vllm_topk_logits[j][i] if len(vllm_topk_logits[j]) > i else np.zeros(L_topk))
            topk_logits.append(np.stack(arr_list))

            arr_list = []
            for j in range(end_idx - start_idx):
                arr_list.append(vllm_output_token_ids[j][i] if len(vllm_output_token_ids[j]) > i else tokenizer.eos_token_id)
            output_token_ids.append(np.array(arr_list, dtype=np.int64))

        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                do_sample=True,
                max_new_tokens=MAX_NEW_TOKEN,
                use_cache=True,
                top_k=20,
                top_p=0.8,
                temperature=0.7,
                topk_indices=topk_indices,
                topk_logits=topk_logits,
                output_token_ids=output_token_ids,
            )

        for idx in range(start_idx, end_idx, 1):
            path = os.path.join(CACHE_DIR, "logs", args.out_dir or args.log_dir, md5(prompts[idx].encode('utf-8')).hexdigest()[:16])
            os.makedirs(path, exist_ok=True)

            topk_diff = np.array(verification_log.topk_diff[idx - start_idx])
            topk_kl = np.array(verification_log.topk_kl[idx - start_idx])
            topk_tvp = np.array(verification_log.topk_tvp[idx - start_idx])
            with open(os.path.join(path, 'self.pkl'), 'wb') as f:
                pickle.dump([topk_diff, topk_kl, topk_tvp], f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--max_token", type=int, default=1024)
    parser.add_argument("--log_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Directory the verification results are written to. Defaults to --log_dir.")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("IMMACULATE_CACHE_DIR", ".cache"),
        help="Root directory for downloaded models, datasets, and logs.",
    )

    args = parser.parse_args()
    main(args)
