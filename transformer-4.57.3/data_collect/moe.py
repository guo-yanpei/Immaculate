from hashlib import md5
from dataset import CACHE_DIR, load_prompts
import pickle
import argparse
import os
import numpy as np

def main(args):
    LOG_DIR = os.path.join(CACHE_DIR, "logs", args.log_dir)

    prompts = load_prompts()
    print("prompts number:", len(prompts))

    expert_diff = []
    topk_diff = []
    topk_kl = []
    topk_tvp = []

    for idx in range(len(prompts)):
        path = os.path.join(LOG_DIR, md5(prompts[idx].encode('utf-8')).hexdigest()[:16], 'self.pkl')

        with open(path, 'rb') as f:
            verification_log = pickle.load(f)

        for diff in verification_log[0]:
            expert_diff.append(diff)

        for diff in verification_log[1]:
            topk_diff.append(diff)

        for kl in verification_log[2]:
            topk_kl.append(kl)

        for tvp in verification_log[3]:
            topk_tvp.append(tvp)
    
    print("=========START=========")
    print(args.log_dir)
    bins = [0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0]
    counts, _ = np.histogram(topk_tvp, bins=bins)
    for lo, hi, cnt in zip(bins[:-1], bins[1:], counts):
        print(f"[{lo}, {hi}]: {int(cnt)}")
    print("=========FINISH=========")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", type=str)
    parser.add_argument("--kl_bound", type=float, default=0.03)
    parser.add_argument("--tvp_bound", type=float, default=0.1)

    args = parser.parse_args()
    main(args)
