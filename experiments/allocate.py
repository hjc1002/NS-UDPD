import argparse
import random
from pathlib import Path

import numpy as np

from ns_udpd import allocate, build_costs
from . import SEED, load_model
from .data import get_c4


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pruner", nargs="?", choices=["wanda"], default="wanda")
    parser.add_argument("sparsity", type=float, choices=[])
    parser.add_argument("grid_size", type=int, choices=[])
    parser.add_argument("delta", type=float, choices=[])
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()

    tokenizer, model = load_model("balanced")
    random.seed(SEED)
    tokens = get_c4(tokenizer)
    pruning_tokens = get_c4(tokenizer)
    costs = build_costs(model, tokens)
    layer_sparsity = allocate(costs, args.sparsity, args.grid_size, args.delta)
    with args.plan.open("wb") as plan:
        np.savez(
            plan, pruner=args.pruner, sparsity=args.sparsity, grid_size=args.grid_size,
            delta=args.delta, layer_sparsity=layer_sparsity, tokens=pruning_tokens.numpy()
        )


if __name__ == "__main__":
    main()
