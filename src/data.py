import os

import pandas as pd
from datasets import Dataset
from huggingface_hub import hf_hub_download

from src.prompts import SYSTEM_PROMPT

REPO_ID = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
FILENAME = "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
SEED = 42


def to_prompt_completion(row):
    # conversational format: system + user in the prompt, assistant in the completion
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": row["instruction"]},
        ],
        "completion": [
            {"role": "assistant", "content": row["response"]},
        ],
    }


def get_splits():
    # download the CSV once (cached in data/)
    path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME, repo_type="dataset", local_dir=DATA_DIR)
    df = pd.read_csv(path)

    # keep only the useful columns (flags are dropped)
    clean = df[["instruction", "response", "intent", "category"]].copy()

    # remove repeated instructions, keep the first answer
    clean = clean.drop_duplicates(subset="instruction", keep="first").reset_index(drop=True)

    # build the prompt/completion examples
    ds = Dataset.from_pandas(clean)
    ds = ds.map(to_prompt_completion, remove_columns=["instruction", "response"])

    # label-encode intent, then stratified split 80 / 10 / 10
    ds = ds.class_encode_column("intent")
    split1 = ds.train_test_split(test_size=0.2, stratify_by_column="intent", seed=SEED)
    split2 = split1["test"].train_test_split(test_size=0.5, stratify_by_column="intent", seed=SEED)
    train_ds, val_ds, test_ds = split1["train"], split2["train"], split2["test"]

    # same sizes as in the notebook
    assert (len(train_ds), len(val_ds), len(test_ds)) == (19708, 2463, 2464)
    return train_ds, val_ds, test_ds


if __name__ == "__main__":
    train_ds, val_ds, test_ds = get_splits()
    print(len(train_ds), len(val_ds), len(test_ds))
    print(train_ds[0])
