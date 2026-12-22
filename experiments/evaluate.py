import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from pruners import prune_wanda
from . import SEQUENCE_LENGTH, load_model
from .data import get_wikitext2


@torch.no_grad()
def perplexity(model, tokens):
    tokens = tokens.to(model.device)
    nsamples = tokens.numel() // SEQUENCE_LENGTH
    nlls = []
    loss_fct = nn.CrossEntropyLoss()
    for i in range(nsamples):
        start = i * SEQUENCE_LENGTH
        batch = tokens[:, start:start + SEQUENCE_LENGTH]
        lm_logits = model(batch).logits
        shift_logits = lm_logits[:, :-1, :].contiguous().float()
        shift_labels = batch[:, 1:]
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )
        neg_log_likelihood = loss.float() * SEQUENCE_LENGTH
        nlls.append(neg_log_likelihood)

    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * SEQUENCE_LENGTH))
    return ppl.item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    with np.load(args.plan, allow_pickle=False) as plan:
        pruner = plan["pruner"].item()
        if pruner != "wanda":
            raise ValueError("Expected a Wanda allocation")
        sparsity = plan["sparsity"].item()
        grid_size = plan["grid_size"].item()
        delta = plan["delta"].item()
        layer_sparsity = plan["layer_sparsity"].tolist()
        tokens = torch.from_numpy(plan["tokens"])

    tokenizer, model = load_model("auto")
    prune_wanda(model, layer_sparsity, tokens)
    ppl = perplexity(model, get_wikitext2(tokenizer))
    result = {"wikitext2_ppl": ppl}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"{pruner}_s{sparsity}_q{grid_size}_d{delta}.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
