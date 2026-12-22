import torch

from ns_udpd.layers import block_device, capture_inputs, linear_layers, move_to_device, run_block
from .wanda import Wanda


def prune_block(block, sparsity, inputs, outputs, kwargs):
    pruners = {m: Wanda(m) for m in linear_layers(block).values()}

    def collect(module, args, _output):
        pruners[module].add_batch(args[0].detach())

    handles = [module.register_forward_hook(collect) for module in pruners]
    try:
        for j, hidden in enumerate(inputs):
            outputs[j] = run_block(block, hidden.unsqueeze(0), kwargs)[0]
    finally:
        for handle in handles:
            handle.remove()

    for pruner in pruners.values():
        pruner.prune(sparsity)
    for j, hidden in enumerate(inputs):
        outputs[j] = run_block(block, hidden.unsqueeze(0), kwargs)[0]


@torch.no_grad()
def prune_wanda(model, layer_sparsity, tokens):
    if len(layer_sparsity) != len(model.model.layers):
        raise ValueError("Expected a sparsity for each transformer layer")
    use_cache = model.config.use_cache
    model.config.use_cache = False
    try:
        hiddens, params = capture_inputs(model, tokens)
        inputs = torch.cat(hiddens, dim=0)
        del hiddens
        keys = ("attention_mask", "position_ids", "position_embeddings")
        kwargs = {k: params[-1][k] for k in keys if k in params[-1]}
        del params
        outputs = torch.empty_like(inputs)
        for block, sparsity in zip(model.model.layers, layer_sparsity, strict=True):
            device = block_device(block)
            inputs, outputs = inputs.to(device), outputs.to(device)
            kwargs = move_to_device(kwargs, device)
            prune_block(block, sparsity, inputs, outputs, kwargs)
            inputs, outputs = outputs, inputs
            torch.cuda.empty_cache()
    finally:
        model.config.use_cache = use_cache
