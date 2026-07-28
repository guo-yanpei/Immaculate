import pickle
import os

CACHE_DIR = os.path.abspath(
    os.path.expanduser(os.environ.get("IMMACULATE_CACHE_DIR", ".cache"))
)
PATH = f"{CACHE_DIR}/logs/dataset.pkl"

def load_prompts():
    if os.path.exists(PATH):
        with open(PATH, "rb") as f:
            prompts = pickle.load(f)
        return prompts

    from datasets import load_dataset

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

    with open(PATH, "wb") as f:
        pickle.dump(prompts, f)
    return prompts
