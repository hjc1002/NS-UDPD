import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def epsilon(value):
    return 1e-9 * (1.0 + abs(float(value)))


def sparsity_grid(sparsity, grid_size, delta):
    target = int(round(sparsity * grid_size))
    if not math.isclose(sparsity * grid_size, target, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("The target sparsity must lie on the grid")
    first = math.ceil(max(0.0, sparsity - delta) * grid_size - 1e-12)
    last = math.floor(min(0.999999, sparsity + delta) * grid_size + 1e-12)
    return list(range(first, last + 1)), target


def deletion_count(rate, columns):
    return min(columns, max(0, math.floor(rate * columns + 1e-12)))


def layer_rate(rate, widths):
    expected = [deletion_count(rate, width) for width in widths]
    for _ in range(16):
        realized = [int(width * rate) for width in widths]
        if realized == expected:
            return rate
        if all(a <= b for a, b in zip(realized, expected, strict=True)):
            rate = math.nextafter(rate, math.inf)
        elif all(a >= b for a, b in zip(realized, expected, strict=True)):
            rate = math.nextafter(rate, -math.inf)
        else:
            break
    raise RuntimeError("The selected rate cannot reproduce the deletion counts")


def state_costs(costs, rates):
    table = np.empty((len(costs), len(rates)), dtype=np.float64)
    for i, layer in enumerate(costs):
        for j, rate in enumerate(rates):
            table[i, j] = sum(curve[deletion_count(rate, len(curve) - 1)] for curve in layer)
        table[i] -= table[i].min()
    if not np.isfinite(table).all():
        raise ValueError("Non-finite DKNS state cost")
    return table


def prefix_bounds(table, uniform):
    depth = len(table)
    prefixes = np.zeros((depth, table.size), dtype=np.float64)
    bounds = np.zeros(depth, dtype=np.float64)
    for d in range(depth):
        prefix = table[:d + 1]
        uniform_cost = float(sum(prefix[:, uniform]))
        max_cost = float(sum(row.max() for row in prefix))
        scale = max(uniform_cost, max_cost, np.finfo(np.float64).tiny)
        prefixes[d, :prefix.size] = prefix.ravel() / scale
        bounds[d] = uniform_cost / scale
    return prefixes, bounds


def lexicographic_selection(table, ticks, target):
    depth, width = table.shape
    n = table.size
    budget = depth * target
    uniform = ticks.index(target)
    prefixes, bounds = prefix_bounds(table, uniform)
    total_cost = prefixes[-1]
    positive = bounds > 0
    ratios = prefixes[positive] / np.maximum(bounds[positive, None], np.finfo(np.float64).tiny)

    def solve(objective, cost_limit=None, ratio_limit=None, minimize_ratio=False):
        size = len(objective)
        rows, lower, upper = [], [], []
        for i in range(depth):
            row = np.zeros(size)
            row[i * width:(i + 1) * width] = 1.0
            rows.append(row)
            lower.append(1.0)
            upper.append(1.0)
        row = np.zeros(size)
        row[:n] = np.tile(ticks, depth)
        rows.append(row)
        lower.append(budget)
        upper.append(budget)

        for vector, cap in zip(prefixes, bounds, strict=True):
            row = np.zeros(size)
            row[:n] = vector
            rows.append(row)
            lower.append(-np.inf)
            upper.append(float(cap) + epsilon(cap) if cap > 0 else 0.0)

        if cost_limit is not None:
            row = np.zeros(size)
            row[:n] = total_cost
            rows.append(row)
            lower.append(-np.inf)
            upper.append(cost_limit)
        if minimize_ratio or ratio_limit is not None:
            for vector in ratios:
                row = np.zeros(size)
                row[:n] = vector
                if minimize_ratio:
                    row[-1] = -1.0
                rows.append(row)
                lower.append(-np.inf)
                upper.append(0.0 if minimize_ratio else ratio_limit)

        integrality = np.ones(size, dtype=np.int8)
        caps = np.ones(size)
        if minimize_ratio:
            integrality[-1] = 0
            caps[-1] = np.inf
        result = milp(
            c=objective,
            integrality=integrality,
            bounds=Bounds(np.zeros(size), caps),
            constraints=LinearConstraint(np.vstack(rows), np.asarray(lower), np.asarray(upper)),
            options={"mip_rel_gap": 0.0},
        )
        if not result.success or result.status != 0 or result.x is None:
            raise RuntimeError(result.message)
        states = result.x[:n].reshape(depth, width)
        selected = states.argmax(axis=1)
        if not np.allclose(states.sum(axis=1), 1.0, rtol=0.0, atol=1e-6):
            raise RuntimeError("Expected one state per layer")
        if sum(ticks[j] for j in selected) != budget:
            raise RuntimeError("Incorrect layer sparsity budget")
        return selected + width * np.arange(depth)

    def worst_prefix(selected):
        worst = 0.0
        for vector, bound in zip(prefixes, bounds, strict=True):
            cost = float(sum(vector[selected]))
            if bound > 0:
                worst = max(worst, cost / bound)
            elif cost > epsilon(0):
                raise RuntimeError("Nonzero cost under a zero uniform bound")
        if worst > 1.0 + epsilon(1.0):
            raise RuntimeError("UDPD bound exceeded")
        return worst

    first = solve(total_cost)
    optimum = float(sum(total_cost[first]))
    cost_limit = optimum + epsilon(optimum)

    second = solve(np.r_[np.zeros(n), 1.0], cost_limit, minimize_ratio=True)
    ratio = worst_prefix(second)
    ratio_limit = ratio + epsilon(ratio)
    if sum(total_cost[second]) > cost_limit + epsilon(cost_limit):
        raise RuntimeError("The prefix objective increased the total cost")

    variance = np.tile([(t - target) ** 2 for t in ticks], depth).astype(np.float64)
    third = solve(variance, cost_limit, ratio_limit)
    if sum(total_cost[third]) > cost_limit + epsilon(cost_limit):
        raise RuntimeError("The variance objective increased the total cost")
    if worst_prefix(third) > ratio_limit + epsilon(ratio_limit):
        raise RuntimeError("The variance objective increased the worst prefix ratio")
    uniform_cost = float(sum(table[:, uniform]))
    if sum(table.ravel()[third]) > uniform_cost + epsilon(uniform_cost):
        raise RuntimeError("Total cost exceeds the uniform allocation")
    return third % width


def allocate(costs, sparsity, grid_size, delta):
    ticks, target = sparsity_grid(sparsity, grid_size, delta)
    rates = [t / grid_size for t in ticks]
    table = state_costs(costs, rates)
    selected = lexicographic_selection(table, ticks, target)
    layer_sparsity = [
        layer_rate(rates[j], [len(curve) - 1 for curve in layer])
        for layer, j in zip(costs, selected, strict=True)
    ]
    if abs(sum(layer_sparsity) - len(costs) * sparsity) > 1e-5:
        raise RuntimeError("Layer sparsities do not meet the target budget")
    return layer_sparsity
