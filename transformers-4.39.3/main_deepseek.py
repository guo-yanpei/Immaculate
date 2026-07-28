import random
import os
import numpy as np
import torch
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
import pickle
from datasets import load_dataset
from hashlib import md5
from log import Log, verification_log
import argparse

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main(args):
    set_seed(42)

    CACHE_DIR = os.path.abspath(os.path.expanduser(args.cache_dir))
    MAX_NEW_TOKEN = args.max_token
    BATCH_SIZE = args.batch_size

    SNAP_DIR = os.path.abspath(os.path.expanduser(args.model_path))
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
    # prompts = gsm8k[:20]
    print("prompts number:", len(prompts))

    tok = Tokenizer.from_file(os.path.join(SNAP_DIR, "tokenizer.json"))

    BOS_TOKEN_ID = 100000
    EOS_TOKEN_ID = 100001
    PAD_TOKEN_ID = EOS_TOKEN_ID

    model = AutoModelForCausalLM.from_pretrained(
        SNAP_DIR,
        torch_dtype=torch.float32,
        device_map={"": args.device},
        # attn_implementation="flash_attention_2",
        trust_remote_code=False,
    )
    model.eval()

    eos_token_id = EOS_TOKEN_ID

    global verification_log
    for start_idx in range(0, len(prompts), BATCH_SIZE):
        end_idx = min(len(prompts), start_idx + BATCH_SIZE)
        B = end_idx - start_idx
        verification_log.__init__(B)

        paths = [
            os.path.join(CACHE_DIR, "logs", args.log_dir, md5(prompts[idx].encode('utf-8')).hexdigest()[:16])
            for idx in range(start_idx, end_idx)
        ]

        vllm_topk_indices = []
        vllm_topk_logits = []
        vllm_expert_ids = []
        vllm_output_token_ids = []
        for path in paths:
            with open(f"{path}/topk_indices.pkl", 'rb') as f:
                vllm_topk_indices.append(pickle.load(f))
            with open(f"{path}/topk_logits.pkl", 'rb') as f:
                vllm_topk_logits.append(pickle.load(f))
            with open(f"{path}/expert_ids.pkl", 'rb') as f:
                vllm_expert_ids.append(pickle.load(f))
            vllm_output_token_ids.append(np.load(f"{path}/output_token_ids.npy"))

        encodings = tok.encode_batch(prompts[start_idx:end_idx])
        ids_lists = [[BOS_TOKEN_ID] + enc.ids for enc in encodings]
        prompt_lens = [len(ids) for ids in ids_lists]
        max_prompt_len = max(prompt_lens)
        pad_lens = [max_prompt_len - L for L in prompt_lens]
        padded_ids = [[PAD_TOKEN_ID] * pad_lens[j] + ids_lists[j] for j in range(B)]
        attn_mask = [[0] * pad_lens[j] + [1] * prompt_lens[j] for j in range(B)]
        input_ids = torch.tensor(padded_ids, device=model.device)
        attention_mask = torch.tensor(attn_mask, device=model.device)

        L_topk = vllm_topk_indices[0][1].shape[0]
        sample_step0 = vllm_expert_ids[0][0]
        n_moe_layers = len(sample_step0)
        top_k_experts = sample_step0[0].shape[-1]
        expert_ids_dtype = sample_step0[0].dtype
        # Padded routing rows must use distinct expert ids so MoE's scatter-based
        # counting (cnts.scatter_(1, topk_ids, 1)) does not collapse duplicates.
        pad_expert_row = np.arange(top_k_experts, dtype=expert_ids_dtype)

        topk_indices = []
        topk_logits = []
        output_token_ids = []
        expert_ids = []
        for i in range(MAX_NEW_TOKEN):
            ti_list = []
            tl_list = []
            oi_list = []
            for j in range(B):
                ti_list.append(vllm_topk_indices[j][i] if len(vllm_topk_indices[j]) > i else np.zeros(L_topk, dtype=np.int64))
                tl_list.append(vllm_topk_logits[j][i] if len(vllm_topk_logits[j]) > i else np.zeros(L_topk))
                oi_list.append(vllm_output_token_ids[j][i] if len(vllm_output_token_ids[j]) > i else eos_token_id)
            topk_indices.append(np.stack(ti_list))
            topk_logits.append(np.stack(tl_list))
            output_token_ids.append(np.array(oi_list, dtype=np.int64))

            per_layer = []
            for layer_idx in range(n_moe_layers):
                rows = []
                for j in range(B):
                    if len(vllm_expert_ids[j]) > i:
                        layer_data = vllm_expert_ids[j][i][layer_idx]
                    elif i == 0:
                        layer_data = np.broadcast_to(pad_expert_row, (prompt_lens[j], top_k_experts)).copy()
                    else:
                        layer_data = np.broadcast_to(pad_expert_row, (1, top_k_experts)).copy()
                    if i == 0:
                        pad_len = max_prompt_len - layer_data.shape[0]
                        if pad_len > 0:
                            pad = np.broadcast_to(pad_expert_row, (pad_len, top_k_experts)).copy()
                            layer_data = np.concatenate([pad, layer_data], axis=0)
                    rows.append(layer_data)
                per_layer.append(np.concatenate(rows, axis=0))
            expert_ids.append(per_layer)

        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                max_new_tokens=MAX_NEW_TOKEN,
                use_cache=True,
                top_k=20,
                top_p=0.8,
                temperature=0.7,
                expert_ids=expert_ids,
                topk_indices=topk_indices,
                topk_logits=topk_logits,
                output_token_ids=output_token_ids,
            )

        for j, path in enumerate(paths):
            expert_diff = np.array(verification_log.expert_diff[j])
            topk_diff = np.array(verification_log.topk_diff[j])
            topk_kl = np.array(verification_log.topk_kl[j])
            topk_tvp = np.array(verification_log.topk_tvp[j])

            pad_len = pad_lens[j]
            if pad_len > 0 and expert_diff.size >= n_moe_layers * max_prompt_len:
                prefill = expert_diff[:n_moe_layers * max_prompt_len].reshape(n_moe_layers, max_prompt_len)
                prefill_clean = prefill[:, pad_len:].reshape(-1)
                rest = expert_diff[n_moe_layers * max_prompt_len:]
                expert_diff = np.concatenate([prefill_clean, rest])

            with open(os.path.join(path, 'self.pkl'), 'wb') as f:
                pickle.dump([expert_diff, topk_diff, topk_kl, topk_tvp], f)

        print(f"batch {start_idx}-{end_idx}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str, required=True)
    parser.add_argument("--max_token", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--cache-dir",
        default=os.environ.get("IMMACULATE_CACHE_DIR", ".cache"),
        help="Root directory containing the inference logs and dataset cache.",
    )
    parser.add_argument(
        "--model-path",
        default=os.environ.get("IMMACULATE_DEEPSEEK_MODEL_PATH"),
        help="Local DeepSeek-V2-Lite snapshot containing tokenizer.json.",
    )
    parser.add_argument(
        "--device",
        default=os.environ.get("IMMACULATE_DEVICE", "cuda"),
        help="Device used for verification.",
    )
    args = parser.parse_args()
    if args.model_path is None:
        parser.error(
            "--model-path is required unless "
            "IMMACULATE_DEEPSEEK_MODEL_PATH is set."
        )
    main(args)
