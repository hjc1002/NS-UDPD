from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .layers import block_device, capture_inputs, linear_layers, move_to_device, run_block


def floating_dtypes(module):
    return (
        {
            name: parameter.dtype
            for name, parameter in module.named_parameters()
            if parameter.is_floating_point()
        },
        {
            name: buffer.dtype
            for name, buffer in module.named_buffers()
            if buffer.is_floating_point()
        },
    )


def restore_dtypes(module, snapshot):
    parameter_dtypes, buffer_dtypes = snapshot
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            dtype = parameter_dtypes.get(name)
            if dtype is not None and parameter.dtype != dtype:
                parameter.data = parameter.data.to(dtype=dtype)
        for name, buffer in module.named_buffers():
            dtype = buffer_dtypes.get(name)
            if dtype is not None and buffer.dtype != dtype:
                parent_name, _, leaf_name = name.rpartition(".")
                parent = module.get_submodule(parent_name) if parent_name else module
                current = getattr(parent, leaf_name)
                setattr(parent, leaf_name, current.to(dtype=dtype))


@contextmanager
def fp32(module):
    snapshot = floating_dtypes(module)
    module.float()
    try:
        yield
    finally:
        restore_dtypes(module, snapshot)


def hidden_gradient(decoder_norm, output_head, final_hidden, tokens, token_chunk=64):
    sequence_length = int(tokens.numel())
    if sequence_length < 2:
        raise RuntimeError("Qwen propagation requires at least two tokens per sample.")
    gradient = torch.zeros_like(final_hidden, dtype=torch.float32, device="cpu")
    norm_device = block_device(decoder_norm)
    head_device = block_device(output_head)
    denominator = float(sequence_length - 1)
    for start in range(0, sequence_length - 1, token_chunk):
        end = min(sequence_length - 1, start + token_chunk)
        hidden_chunk = (
            final_hidden[:, start:end]
            .to(device=norm_device, dtype=torch.float32)
            .detach()
            .requires_grad_(True)
        )
        normalized = decoder_norm(hidden_chunk)
        logits = output_head(normalized.to(head_device)).float()
        labels = tokens[start + 1:end + 1].reshape(-1).to(logits.device)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels,
            reduction="sum",
        ) / denominator
        if not bool(torch.isfinite(loss).item()):
            raise RuntimeError("Non-finite NLL")
        chunk_gradient = torch.autograd.grad(loss, hidden_chunk, retain_graph=False)[0]
        if not bool(torch.isfinite(chunk_gradient).all().item()):
            raise RuntimeError("Non-finite hidden gradient")
        gradient[:, start:end].copy_(chunk_gradient.detach().cpu())
        del hidden_chunk, normalized, logits, labels, loss, chunk_gradient
    return gradient


def gradient_hooks(layers):
    energy, calls, handles = {}, {}, []

    def collect(module, _inputs, output):
        if not output.requires_grad:
            return

        def accumulate(gradient):
            flattened = gradient.detach().float().reshape(-1, gradient.shape[-1])
            energy[module].add_(torch.sum(flattened.square(), dim=0).double())
            calls[module] += 1

        output.register_hook(accumulate)

    for block in layers:
        for layer in linear_layers(block).values():
            energy[layer] = torch.zeros(
                layer.out_features, dtype=torch.float64, device=layer.weight.device
            )
            calls[layer] = 0
            handles.append(layer.register_forward_hook(collect))
    return energy, calls, handles


def forward_chunk(layers, hiddens, kwargs):
    block_inputs = []
    for block in layers:
        block_inputs.append(hiddens)
        device = block_device(block)
        with fp32(block), torch.no_grad():
            outputs = []
            for hidden, params in zip(hiddens, kwargs, strict=True):
                output = run_block(
                    block, hidden.to(device=device, dtype=torch.float32), move_to_device(params, device)
                )
                if not torch.isfinite(output).all():
                    raise RuntimeError("Non-finite block output")
                outputs.append(output.detach().float().cpu())
                del output
            hiddens = outputs
        torch.cuda.empty_cache()
    return block_inputs, hiddens


def backward_chunk(layers, block_inputs, gradients, kwargs):
    for block, hiddens in zip(reversed(layers), reversed(block_inputs), strict=True):
        device = block_device(block)
        with fp32(block):
            next_gradients = []
            for hidden, gradient, params in zip(hiddens, gradients, kwargs, strict=True):
                hidden_leaf = (
                    hidden.to(device=device, dtype=torch.float32).detach().requires_grad_(True)
                )
                output = run_block(block, hidden_leaf, move_to_device(params, device))
                output_gradient = gradient.to(device=output.device, dtype=output.dtype)
                input_gradient = torch.autograd.grad(
                    output, hidden_leaf, grad_outputs=output_gradient, retain_graph=False
                )[0]
                if not torch.isfinite(input_gradient).all():
                    raise RuntimeError("Non-finite block gradient")
                next_gradients.append(input_gradient.detach().float().cpu())
                del hidden_leaf, output, output_gradient, input_gradient
            gradients = next_gradients
        torch.cuda.empty_cache()


def gradient_energy(model, tokens, sample_chunk=2):
    layers = model.model.layers
    norm, head = model.model.norm, model.get_output_embeddings()
    inputs, kwargs = capture_inputs(model, tokens)
    energy, calls, handles = gradient_hooks(layers)
    requires_grad = [p.requires_grad for p in model.parameters()]
    model.requires_grad_(False)
    try:
        with fp32(norm), fp32(head):
            for start in range(0, len(tokens), sample_chunk):
                chunk = slice(start, start + sample_chunk)
                hiddens = [hidden.float() for hidden in inputs[chunk]]
                block_inputs, outputs = forward_chunk(layers, hiddens, kwargs[chunk])
                gradients = [
                    hidden_gradient(norm, head, hidden, sample)
                    for hidden, sample in zip(outputs, tokens[chunk], strict=True)
                ]
                backward_chunk(layers, block_inputs, gradients, kwargs[chunk])
                del block_inputs, outputs, gradients
    finally:
        for handle in handles:
            handle.remove()
        for param, required in zip(model.parameters(), requires_grad, strict=True):
            param.requires_grad_(required)

    for layer, value in energy.items():
        if calls[layer] < len(tokens) or calls[layer] % len(tokens):
            raise RuntimeError("Incomplete output gradients")
        energy[layer] = (value / len(tokens)).detach().cpu()
        if not torch.isfinite(energy[layer]).all():
            raise RuntimeError("Non-finite gradient energy")
    return energy
