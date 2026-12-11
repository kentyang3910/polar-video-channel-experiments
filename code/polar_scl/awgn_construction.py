"""Tal–Vardy degrading construction for a BPSK/AWGN design point."""

from heapq import heappop, heappush
from math import erfc, log, log1p, sqrt

from shared_experiment import np


MAX_OUTPUT_SYMBOLS = 64


def degrading_merge(a, b, max_pairs):
    """Merge adjacent likelihood-ratio pairs with the least capacity loss."""
    mass = a + b
    valid = mass > 0
    a, b, mass = a[valid], b[valid], mass[valid]
    # 相同似然比的输出可以先无损合并。按 b/(a+b) 排序等价于按似然比排序。
    _, bins = np.unique(b / mass, return_inverse=True)
    correct = np.bincount(bins, weights=a).tolist()
    wrong = np.bincount(bins, weights=b).tolist()
    size = len(correct)
    if size <= max_pairs:
        return np.asarray(correct), np.asarray(wrong)

    def entropy_mass(x, y):
        # (x+y)*H(y/(x+y))，自然对数与以 2 为底的排序相同。
        return x * log1p(y / x) + y * (log(x + y) - log(y)) if y > 0 else 0.0

    entropy = [entropy_mass(x, y) for x, y in zip(correct, wrong)]
    previous = list(range(-1, size - 1))
    following = list(range(1, size)) + [-1]
    versions = [0] * size
    heap = []

    def queue_pair(left, right):
        combined = entropy_mass(correct[left] + correct[right], wrong[left] + wrong[right])
        loss = combined - entropy[left] - entropy[right]
        heappush(heap, (max(0.0, loss), left, right, versions[left], versions[right]))

    for left in range(size - 1):
        queue_pair(left, left + 1)

    while size > max_pairs:
        _, left, right, v_left, v_right = heappop(heap)
        if following[left] != right or versions[left] != v_left or versions[right] != v_right:
            continue
        correct[left] += correct[right]
        wrong[left] += wrong[right]
        entropy[left] = entropy_mass(correct[left], wrong[left])
        versions[left] += 1
        versions[right] += 1
        after = following[right]
        following[left], following[right] = after, -1
        if after >= 0:
            previous[after] = left
            queue_pair(left, after)
        before = previous[left]
        if before >= 0:
            queue_pair(before, left)
        size -= 1

    retained = [0]
    while following[retained[-1]] >= 0:
        retained.append(following[retained[-1]])
    return np.asarray(correct)[retained], np.asarray(wrong)[retained]


def bit_channel_error_bounds(a, b, n, max_pairs, initial_z):
    """Tal–Vardy Algorithm D, in natural SC source-bit order."""
    scores = np.empty(n, dtype=float)

    def visit(a, b, z, start, size):
        if size == 1:
            scores[start] = min(b.sum(), z)
            return
        aa, bb = np.outer(a, a), np.outer(b, b)
        ab, ba = np.outer(a, b), np.outer(b, a)
        # 两个代表输出的符号同向或相反时，将其配成 BMS 对称输出。
        minus_a, minus_b = aa + bb, ab + ba
        minus_z = 2 * np.sum(np.sqrt(minus_a) * np.sqrt(minus_b))
        child = size // 2
        visit(*degrading_merge(minus_a.ravel(), minus_b.ravel(), max_pairs),
              min(minus_z, z * (2 - z)), start, child)
        plus_a = np.concatenate((aa.ravel(), np.maximum(ab, ba).ravel()))
        plus_b = np.concatenate((bb.ravel(), np.minimum(ab, ba).ravel()))
        visit(*degrading_merge(plus_a, plus_b, max_pairs), z * z, start + child, child)

    visit(*degrading_merge(a, b, max_pairs), initial_z, 0, n)
    return scores


def construct_awgn_info_indices(n, k, design_snr_db):
    """Quantize AWGN, estimate each bit-channel error, then take the best K."""
    variance = 1 / (2 * (k / n) * 10 ** (design_snr_db / 10))
    scale = sqrt(2 * variance)
    # 对 y>=0 的区间积分，y<0 用对称性表示，最后一格含无穷远尾部。
    edges = [i / 16 for i in range(129)] + [float("inf")]
    tail_zero = np.array([0.5 * erfc((y - 1) / scale) for y in edges])
    tail_one = np.array([0.5 * erfc((y + 1) / scale) for y in edges])
    a, b = -np.diff(tail_zero), -np.diff(tail_one)
    # 原高斯通道的 Z；量化后计算的 Pe 与此上界递推取较小值。
    scores = bit_channel_error_bounds(a, b, n, MAX_OUTPUT_SYMBOLS // 2,
                                      np.exp(-0.5 / variance))
    return np.sort(np.argsort(scores, kind="stable")[:k])
