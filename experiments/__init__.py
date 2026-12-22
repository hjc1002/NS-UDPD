import random

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL = "Qwen/Qwen3.5-4B"
SEED = 0
SEQUENCE_LENGTH = 2048


def load_model(device_map):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    options = {}
    if device_map == "balanced":
        if torch.cuda.device_count() != 2:
            raise RuntimeError("Allocation requires two visible CUDA devices")
        options["max_memory"] = {
            i: torch.cuda.get_device_properties(i).total_memory - 6 * 1024**3
            for i in range(2)
        }
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, trust_remote_code=True, device_map=device_map, dtype=torch.float16, **options
    )
    if device_map == "balanced" and {"cpu", "disk"}.intersection(model.hf_device_map.values()):
        raise RuntimeError("The allocation model must fit on the two GPUs")
    return tokenizer, model.eval()
