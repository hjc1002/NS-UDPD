import random

import torch
from datasets import load_dataset

from . import SEQUENCE_LENGTH


def get_c4(tokenizer, n_samples=128, seq_len=SEQUENCE_LENGTH):
    traindata = load_dataset(
        "allenai/c4", data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
        split="train",
        download_mode="reuse_cache_if_exists",
    )

    tokenized_samples, history = [], []
    for _ in range(n_samples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            tokenized_sample = tokenizer(traindata[i]["text"], return_tensors="pt")
            if tokenized_sample.input_ids.shape[1] >= seq_len and i not in history:
                history.append(i)
                break
        i = random.randint(0, tokenized_sample.input_ids.shape[1] - seq_len)
        tokenized_samples.append(tokenized_sample.input_ids[:, i:i + seq_len])
    return torch.cat(tokenized_samples, dim=0)


def get_wikitext2(tokenizer):
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    return tokenizer("\n\n".join(dataset["text"]), return_tensors="pt").input_ids
