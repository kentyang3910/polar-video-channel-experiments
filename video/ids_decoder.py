"""Koremura–Kaneko bounded-drift channel and its SC recursion with list pruning."""

from math import log

import numpy as np
from numba import njit


@njit(cache=True)
def transmit(x, event, flips, p_i, p_d, p_s, drift_limit):
    """Return the received string and actual I/D/S counts; draws come from the caller."""
    y = np.empty(len(x) + drift_limit, dtype=np.uint8)
    end, inserted, deleted, substituted = 0, 0, 0, 0
    for i, bit in enumerate(x):
        drift = end - i
        n_out = 1
        if event[i] < p_d and drift > -drift_limit:
            n_out = 0
            deleted += 1
        elif p_d <= event[i] < p_d + p_i and drift < drift_limit:
            n_out = 2
            inserted += 1
        for j in range(n_out):
            flip = flips[i, j] < p_s
            y[end] = bit ^ flip
            end += 1
            substituted += flip
    return y[:end], inserted, deleted, substituted


@njit(cache=True)
def transition(start, end, limit, p_i, p_d):
    if end > start:
        return p_i
    if end < start:
        return p_d
    return 1 - (p_i if start < 2 * limit else 0) - (p_d if start > 0 else 0)


@njit(cache=True)
def leaves(n, y, p_i, p_d, p_s, drift):
    states = 2 * drift + 1
    matrices = np.zeros((n, 2, states, states))
    for i in range(n):
        for start in range(states):
            begin = i + start - drift
            if not 0 <= begin <= len(y):
                continue
            for end in range(max(0, start - 1), min(states, start + 2)):
                stop = i + 1 + end - drift
                if stop > len(y):
                    continue
                for bit in range(2):
                    weight = transition(start, end, drift, p_i, p_d)
                    for j in range(begin, stop):
                        weight *= 1 - p_s if y[j] == bit else p_s
                    matrices[i, bit, start, end] = weight
    return matrices


@njit(cache=True)
def combine(left, right, out, span, start_lo, start_hi, end_lo, end_hi, even, prior):
    """Sum over the same boundary drift in the left and right intervals."""
    states = out.shape[-1]
    out[:] = 0
    for a in range(start_lo, start_hi + 1):
        for b in range(max(0, a - span), min(states, a + span + 1)):
            l0, l1 = left[0, a, b], left[1, a, b]
            if l0 == 0 and l1 == 0:
                continue
            for c in range(max(end_lo, b - span), min(end_hi + 1, b + span + 1)):
                r0, r1 = right[0, b, c], right[1, b, c]
                if even:
                    out[0, a, c] += l0 * r0 + l1 * r1
                    out[1, a, c] += l1 * r0 + l0 * r1
                elif prior == 0:
                    out[0, a, c] += l0 * r0
                    out[1, a, c] += l1 * r1
                else:
                    out[0, a, c] += l1 * r0
                    out[1, a, c] += l0 * r1
    # The two bit hypotheses of this node use the same scale.
    scale = np.max(out)
    if scale > 0:
        out /= scale


@njit(cache=True)
def decode(y, frozen, limit, drift, p_i, p_d, p_s, inspect_prefix):
    """Return the best source word, failure flag, and an optional conditional probe.

    Heap indices identify physical intervals. A negative path index selects the
    shared first-phase kernel. Branching only copies path indices and decisions,
    so a prefix split never copies a drift matrix.
    """
    n = len(frozen)
    states = 2 * drift + 1
    final = drift + len(y) - n
    if final < 0 or final >= states:
        return np.zeros(n, dtype=np.uint8), True, np.zeros(2)
    leaf = leaves(n, y, p_i, p_d, p_s, drift)
    first = np.empty((n, 2, states, states))
    kernels = np.empty((limit, n, 2, states, states))
    lower = np.empty(n + 1, dtype=np.int64)
    upper = np.empty(n + 1, dtype=np.int64)
    for i in range(n + 1):
        lower[i] = max(0, drift - i, final - (n - i))
        upper[i] = min(states - 1, drift + i, final + n - i)
    depth = 0
    count = n
    while count > 1:
        count //= 2
        depth += 1
    for level in range(1, depth + 1):
        span = 1 << (level - 1)
        layer = n >> level
        for node in range(layer, 2 * layer):
            start = (node - layer) * 2 * span
            end = start + 2 * span
            left = leaf[2 * node - n] if level == 1 else first[2 * node]
            right = leaf[2 * node + 1 - n] if level == 1 else first[2 * node + 1]
            combine(left, right, first[node], span, lower[start], upper[start],
                    lower[end], upper[end], True, 0)

    paths = np.zeros((limit, n), dtype=np.uint8)
    even_decisions = np.zeros_like(paths)
    owners = np.full((limit, depth + 1), -1, dtype=np.int64)
    metrics = np.zeros(limit)
    active = 1
    observed = np.zeros(2)
    for phase in range(n):
        lowest = depth
        while lowest > 1 and (phase >> (depth - lowest)) % 2 == 0:
            lowest -= 1
        for level in range(lowest, depth + 1):
            span = 1 << (level - 1)
            local = phase >> (depth - level)
            if local % (2 * span) == 0:
                owners[:active, level] = -1
                continue
            layer = n >> level
            for path in range(active):
                owner = owners[path, level - 1]
                for node in range(layer, 2 * layer):
                    start = (node - layer) * 2 * span
                    end = start + 2 * span
                    if level == 1:
                        left, right = leaf[2 * node - n], leaf[2 * node + 1 - n]
                    elif owner < 0:
                        left, right = first[2 * node], first[2 * node + 1]
                    else:
                        left, right = kernels[owner, 2 * node], kernels[owner, 2 * node + 1]
                    combine(left, right, kernels[path, node], span, lower[start], upper[start],
                            lower[end], upper[end], local % 2 == 0, even_decisions[path, node])
                owners[path, level] = path
        n_bits = 1 if frozen[phase] else 2
        candidates = np.full((active, 2), -np.inf)
        for path in range(active):
            owner = owners[path, depth]
            root = first[1] if owner < 0 else kernels[owner, 1]
            a, b = root[:, drift, final]
            total = a + b
            if total <= 0:
                continue
            if inspect_prefix >= 0 and phase == inspect_prefix:
                observed[:] = (a / total, b / total)
                return paths[path], False, observed
            if a > 0:
                candidates[path, 0] = metrics[path] + log(a / total)
            if n_bits == 2 and b > 0:
                candidates[path, 1] = metrics[path] + log(b / total)
            if limit == 1 and n_bits == 2:
                # Compare the current conditional weights directly for SC.
                candidates[path, int(b <= a)] = -np.inf
        flat = candidates.ravel()
        selected = np.empty(limit, dtype=np.int64)
        next_bits = np.empty(limit, dtype=np.uint8)
        count = 0
        for slot in range(min(limit, n_bits * active)):
            best = np.argmax(flat)
            if not np.isfinite(flat[best]):
                break
            selected[slot] = best // 2
            next_bits[slot] = best % 2
            metrics[slot] = flat[best]
            flat[best] = -np.inf
            count += 1
        if count == 0:
            return np.zeros(n, dtype=np.uint8), True, observed
        selected = selected[:count]
        paths[:count] = paths[selected]
        owners[:count] = owners[selected]
        even_decisions[:count] = even_decisions[selected]
        bits = np.empty((count, n), dtype=np.uint8)
        bits[:, 0] = next_bits[:count]
        paths[:count, phase] = next_bits[:count]
        for level in range(depth, 0, -1):
            local = phase >> (depth - level)
            layer = n >> level
            if local % 2 == 0:
                even_decisions[:count, layer:2 * layer] = bits[:, :layer]
                break
            # Expand in reverse so the source bits can be reused in place.
            for path in range(count):
                for i in range(layer - 1, -1, -1):
                    bit = bits[path, i]
                    bits[path, 2 * i] = even_decisions[path, layer + i] ^ bit
                    bits[path, 2 * i + 1] = bit
        active = count
    return paths[0].copy(), False, observed


def exact_likelihood(x, y, drift, p_i, p_d, p_s):
    """Independent forward calculation over the number of consumed outputs."""
    previous = {0: 1.0}
    for i, bit in enumerate(x):
        current = {}
        for start, value in previous.items():
            d = start - i
            moves = ((0, p_d if d > -drift else 0),
                     (2, p_i if d < drift else 0))
            for count, prob in (*moves, (1, 1 - moves[0][1] - moves[1][1])):
                end = start + count
                if not prob or end > len(y):
                    continue
                for received in y[start:end]:
                    prob *= 1 - p_s if received == bit else p_s
                current[end] = current.get(end, 0.0) + value * prob
        previous = current
    return previous.get(len(y), 0.0)
