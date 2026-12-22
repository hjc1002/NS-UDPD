# NS-UDPD: A Finite-Domain Joint Selection Method for Layer-Wise Sparsity Allocation in LLM Pruning

## Abstract

Layer-wise sparsity allocation improves unstructured post-training pruning of large language models (LLMs) by distributing a global sparsity budget across Transformer layers. Existing metric-based methods overlook pruning-cost variations across sparsity levels. Search-based and learning-based methods lack global optimality guarantees for discrete allocations, while reconstruction-based methods optimize Euclidean error rather than the language-modeling negative log-likelihood (NLL) objective. We therefore propose NS-UDPD, a finite-domain joint selection method that selects one candidate sparsity level per layer while exactly matching the target mean layer sparsity. Diagonal-Kronecker NLL Sensitivity (DKNS) combines squared weights, input-activation second moments, and squared output-NLL-gradient energies into per-weight DKNS proxy deletion costs, which candidate deletion masks aggregate into layer-level DKNS state costs. Cost-Only Allocation may concentrate state costs in shallow layers, where pruning perturbations propagate through subsequent layers. Uniform Depth-Prefix Dominance (UDPD) therefore bounds the cumulative state cost at every depth prefix using the uniform reference allocation. A three-level lexicographic objective first minimizes the full-depth DKNS state cost and then improves the depth-prefix cost distribution and layer-wise sparsity balance. We evaluate NS-UDPD on five LLaMA-3 and Qwen3.5 series models under three fixed local pruning rules and 40%–70% global unstructured sparsity. At 70% sparsity, it reduces WikiText-2 perplexity relative to the best competing allocation on Qwen3.5-2B with SparseGPT by 31.55% and raises six-task mean accuracy from 37.20% to 41.26% on Qwen3.5-4B with Wanda relative to Uniform.

## Overview

![NS-UDPD overview](figures/overview.png)

**Overview of NS-UDPD.** (a) DKNS combines squared weights, input-activation second moments, and squared output-NLL-gradient energies into per-weight proxy deletion costs, which candidate deletion masks select and aggregate into linear-level state costs. (b) UDPD jointly selects layer-wise sparsities while bounding every cumulative depth-prefix cost by the uniform prefix bound, preventing the shallow-layer cost concentration permitted by Cost-Only Allocation.

## Repository Structure

```text
.
├── run.sh
├── ns_udpd/
│   ├── __init__.py
│   ├── dkns.py
│   ├── gradients.py
│   ├── layers.py
│   └── udpd.py
├── pruners/
│   ├── __init__.py
│   └── wanda.py
├── experiments/
│   ├── __init__.py
│   ├── allocate.py
│   ├── data.py
│   └── evaluate.py
├── figures/
│   └── overview.png
├── requirements.txt
├── README.md
└── LICENSE
```

For each configuration, `run.sh` calls `experiments.allocate` to select layer-wise sparsities, then `experiments.evaluate` to prune the model with Wanda and compute WikiText-2 perplexity.

[Entry point](run.sh) · [Model loading](experiments/__init__.py) · [C4 sampling](experiments/data.py) · [DKNS](ns_udpd/dkns.py) · [UDPD](ns_udpd/udpd.py) · [Wanda](pruners/wanda.py) · [WikiText-2 PPL](experiments/evaluate.py)

## Installation

```bash
conda create -n ns-udpd python=3.11 -y
conda activate ns-udpd
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

## Model and Data

- **Model** — [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- **Calibration dataset** — [C4](https://huggingface.co/datasets/allenai/c4)
- **Evaluation dataset** — [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext)

## Usage

```bash
bash run.sh
```

The script iterates over all combinations of the following hyperparameters.

| Hyperparameter          | Values                     |
| ----------------------- | -------------------------- |
| Mean layer sparsity $S$ | `0.4`, `0.5`, `0.6`, `0.7` |
| Grid resolution $Q$     | `40`, `80`, `160`          |
| Half-width $\delta$     | `0.10`, `0.15`, `0.20`     |

You can change these values in [run.sh](run.sh).

## Output

By default, each configuration produces a JSON file in `results/` containing the WikiText-2 perplexity (`wikitext2_ppl`).

## Citation

If you find this work useful, please cite our paper:

```bibtex
@inproceedings{hao2027nsudpd,
  title     = {{NS-UDPD}: A Finite-Domain Joint Selection Method for Layer-Wise Sparsity Allocation in {LLM} Pruning},
  author    = {Junchen Hao and Weikang Meng and Yingjian Li and Zheng Zhang},
  booktitle = {Proc. International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## License

This project is released under the MIT License.
