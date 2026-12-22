import torch
from torch import nn


def linear_layers(block):
    return {name: layer for name, layer in block.named_modules() if type(layer) is nn.Linear}


def detach_to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, tuple):
        return tuple(detach_to_cpu(v) for v in value)
    if isinstance(value, list):
        return [detach_to_cpu(v) for v in value]
    if isinstance(value, dict):
        return {k: detach_to_cpu(v) for k, v in value.items()}
    return value


def move_to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(move_to_device(v, device) for v in value)
    if isinstance(value, list):
        return [move_to_device(v, device) for v in value]
    if isinstance(value, dict):
        return {k: move_to_device(v, device) for k, v in value.items()}
    return value


def block_device(block):
    return next(block.parameters()).device


def run_block(block, hidden_states, kwargs):
    output = block(hidden_states, **kwargs)
    return output[0] if isinstance(output, tuple) else output


class InputCaptured(Exception):
    pass


@torch.inference_mode()
def capture_inputs(model, tokens):
    inputs, kwargs = [], []

    def capture(_module, args, params):
        inputs.append(args[0].detach().cpu().clone())
        kwargs.append(detach_to_cpu({k: v for k, v in params.items() if v is not None}))
        raise InputCaptured

    device = model.get_input_embeddings().weight.device
    handle = model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for sample in tokens:
            try:
                model(sample.unsqueeze(0).to(device), use_cache=False)
            except InputCaptured:
                pass
    finally:
        handle.remove()

    if len(inputs) != len(tokens):
        raise RuntimeError("Could not capture all first-layer inputs")
    return inputs, kwargs
