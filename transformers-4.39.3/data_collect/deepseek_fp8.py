from hashlib import md5
from dataset import load_prompts
import pickle
import numpy as np
from draw import plot_raw_hist_adaptive

CACHE_DIR = "/root/autodl-tmp"
LOG_DIR = f"{CACHE_DIR}/logs/dpsk_fp8/"

prompts = load_prompts()
print("prompts number:", len(prompts))

expert_diff = []
topk_diff = []
topk_kl = []
topk_tvp = []
for idx in range(len(prompts)):
    path = LOG_DIR + md5(prompts[idx].encode('utf-8')).hexdigest()[:16]

    with open(f"{path}/self.pkl", 'rb') as f:
        verification_log = pickle.load(f)

    moe = 1
    for diff in verification_log[0]:
        expert_diff.append(diff)

    for diff in verification_log[moe]:
        topk_diff.append(diff)

    for kl in verification_log[moe + 1]:
        topk_kl.append(kl)

    for tvp in verification_log[moe + 2]:
        topk_tvp.append(tvp)

bins = np.array([-1e-5, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3])
plot_raw_hist_adaptive(expert_diff, bins, 'deepseek_fp8/deepseek_expert_diff.pdf', width_ratio=(2, 0.5))

bins = np.array([-1e-5, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
plot_raw_hist_adaptive(topk_diff, bins, 'deepseek_fp8/deepseek_topk_diff.pdf', width_ratio=(2, 0.5))

bins = np.array([-1e-5, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
plot_raw_hist_adaptive(topk_tvp, bins, 'deepseek_fp8/deepseek_topk_tvp.pdf')

bins = np.array([-1e-5, 1e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
plot_raw_hist_adaptive(topk_kl, bins, 'deepseek_fp8/deepseek_topk_kl.pdf')
