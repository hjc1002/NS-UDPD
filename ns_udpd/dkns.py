import numpy as np
import torch

from .gradients import gradient_energy
from .layers import block_device, capture_inputs, linear_layers, move_to_device, run_block


def wanda_order(module, diag):
    weight = module.weight.detach().float().cpu().abs()
    scale = torch.sqrt(torch.clamp(diag.float(), min=0.0)).reshape(1, -1)
    return torch.argsort(weight * scale, dim=1, stable=True)


def deletion_costs(module, activation_diag, token_count, output_gradient_diag):
    activation_factor = (
        activation_diag.detach().double().cpu() / max(1, int(token_count))
    )
    gradient_factor = output_gradient_diag.detach().double().cpu()
    weight_sq = module.weight.detach().double().cpu().square()
    per_weight = (
        0.5 * weight_sq * gradient_factor.reshape(-1, 1) * activation_factor.reshape(1, -1)
    )
    order = wanda_order(module, activation_diag)
    ordered = torch.gather(per_weight, dim=1, index=order.long().cpu())
    raw = np.maximum(ordered.sum(dim=0).numpy(), 0.0)
    return np.concatenate(([0.0], np.cumsum(raw, dtype=np.float64)))


@torch.inference_mode()
def activation_moments(block, modules, inputs, kwargs):
    device = block_device(block)
    diag = {m: torch.zeros(m.in_features, dtype=torch.float64) for m in modules}
    counts = {m: 0 for m in modules}

    def collect(module, args, _output):
        inp = args[0]
        flat32 = inp.reshape(-1, inp.shape[-1]).detach().float()
        counts[module] += flat32.shape[0]
        diag[module] += torch.sum(flat32 * flat32, dim=0).double().cpu()

    handles = [m.register_forward_hook(collect) for m in modules]
    try:
        outputs = [
            run_block(block, hidden.to(device), move_to_device(params, device)).detach().cpu()
            for hidden, params in zip(inputs, kwargs, strict=True)
        ]
    finally:
        for handle in handles:
            handle.remove()
    return diag, counts, outputs


def build_costs(model, tokens):
    gradients = gradient_energy(model, tokens)
    inputs, kwargs = capture_inputs(model, tokens)
    costs = []
    for block in model.model.layers:
        modules = linear_layers(block).values()
        diag, counts, inputs = activation_moments(block, modules, inputs, kwargs)
        layer_costs = [deletion_costs(m, diag[m], counts[m], gradients[m]) for m in modules]
        costs.append(layer_costs)
    return costs
