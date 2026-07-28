import matplotlib.pyplot as plt
import numpy as np
from hashlib import md5
from dataset import load_prompts
import pickle
import os

def draw(data_v1: np.ndarray, data_v2: np.ndarray, edges, labels, file_name):
    counts1, _ = np.histogram(data_v1, bins=edges, density=True)
    counts1 /= np.sum(counts1)
    counts2, _ = np.histogram(data_v2, bins=edges, density=True)
    counts2 /= np.sum(counts2)

    # 4. Plotting
    x = np.arange(len(labels))
    width = 0.4

    fig, ax = plt.subplots(figsize=(8, 6))

    rects1 = ax.bar(x - width/2, counts1, width, label='BF16', color='#5DADE2', edgecolor='black')
    rects2 = ax.bar(x + width/2, counts2, width, label='FP8', color='#F4D03F', edgecolor='black')

    # --- Key Change: Set Y-axis to Logarithmic Scale ---
    ax.set_yscale('log')
    ax.tick_params(axis='y', which='major', labelsize=17)
    ax.minorticks_off()

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='center', fontsize=17)
    ax.legend(frameon=True, fontsize=19, edgecolor='black')


    # Show grid lines for both major and minor log intervals
    ax.grid(True, which="both", axis='y', linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.savefig(file_name)
    plt.show()



def main():
    CACHE_DIR = "/root/autodl-tmp"
    LOG_DIR = os.path.join(CACHE_DIR, "logs", 'dpsk')

    prompts = load_prompts()
    print("prompts number:", len(prompts))

    expert_diff_bf16 = []
    topk_diff_bf16 = []
    topk_kl_bf16 = []
    topk_tvp_bf16 = []

    for idx in range(len(prompts)):
        path = os.path.join(LOG_DIR, md5(prompts[idx].encode('utf-8')).hexdigest()[:16], 'self.pkl')

        with open(path, 'rb') as f:
            verification_log = pickle.load(f)

        for diff in verification_log[0]:
            expert_diff_bf16.append(diff)

        for diff in verification_log[1]:
            topk_diff_bf16.append(diff)

        for kl in verification_log[2]:
            topk_kl_bf16.append(kl)

        for tvp in verification_log[3]:
            topk_tvp_bf16.append(tvp)
    
    LOG_DIR = os.path.join(CACHE_DIR, "logs", 'dpsk_fp8')

    expert_diff_fp8 = []
    topk_diff_fp8 = []
    topk_kl_fp8 = []
    topk_tvp_fp8 = []

    for idx in range(len(prompts)):
        path = os.path.join(LOG_DIR, md5(prompts[idx].encode('utf-8')).hexdigest()[:16], 'self.pkl')

        with open(path, 'rb') as f:
            verification_log = pickle.load(f)

        for diff in verification_log[0]:
            expert_diff_fp8.append(diff)

        for diff in verification_log[1]:
            topk_diff_fp8.append(diff)

        for kl in verification_log[2]:
            topk_kl_fp8.append(kl)

        for tvp in verification_log[3]:
            topk_tvp_fp8.append(tvp)


    draw(np.array(expert_diff_bf16), np.array(expert_diff_fp8), 
            edges=[0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.3], 
            labels = [
                r'$[0, 10^{-4}]$',
                r'$(10^{-4}, 10^{-3}]$',
                r'$(10^{-3}, 10^{-2}]$',
                r'$(10^{-2}, 10^{-1}]$',
                r'$(0.1, 0.2]$',
                r'$(0.2, 0.3]$'
            ], 
            file_name='dpsk_expert_diff.pdf')
    draw(np.array(topk_diff_bf16), np.array(topk_diff_fp8), 
            edges=[0, 1e-4, 1e-3, 1e-2, 0.1], 
            labels=[
                r'$[0, 10^{-4}]$',
                r'$(10^{-4}, 10^{-3}]$',
                r'$(10^{-3}, 10^{-2}]$',
                r'$(10^{-2}, 10^{-1}]$',
            ], 
            file_name='dpsk_topk_diff.pdf')

    draw(np.array(topk_kl_bf16), np.array(topk_kl_fp8), 
            edges=[0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.3, 1.0], 
            labels = [
                r'$[0, 10^{-4}]$',
                r'$(10^{-4}, 10^{-3}]$',
                r'$(10^{-3}, 10^{-2}]$',
                r'$(10^{-2}, 10^{-1}]$',
                r'$(0.1, 0.2]$',
                r'$(0.2, 0.3]$',
                r'$(0.3, 1.0]$',
            ], 
            file_name='dpsk_kl.pdf')

    draw(np.array(topk_tvp_bf16), np.array(topk_tvp_fp8), 
            edges=[0, 1e-4, 1e-3, 1e-2, 0.1, 0.2, 0.3, 0.4, 1.0], 
            labels = [
                r'$[0, 10^{-4}]$',
                r'$(10^{-4}, 10^{-3}]$',
                r'$(10^{-3}, 10^{-2}]$',
                r'$(10^{-2}, 10^{-1}]$',
                r'$(0.1, 0.2]$',
                r'$(0.2, 0.3]$',
                r'$(0.3, 0.4]$',
                r'$(0.4, 1.0]$',
            ], 
            file_name='dpsk_tvp.pdf')


if __name__ == "__main__":
    main()


