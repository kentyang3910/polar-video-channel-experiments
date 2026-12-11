"""Min-sum SCL in compiled loops. The caller parallelizes independent SNR points."""

from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

try:
    from numba import njit
except ModuleNotFoundError as error:
    # 可直接使用论文实验已安装的本地依赖。
    local = Path(__file__).resolve().parents[2] / "work/tal_vardy_figure1/deps"
    if error.name != "numba" or not local.is_dir():
        raise
    sys.path.append(str(local))
    from numba import njit


@lru_cache(maxsize=16)
def tree_schedule(n):
    """把递归的先左后右顺序记录一次，供每一帧共用。"""
    steps = []

    def visit(start, size, level):
        if size == 1:
            steps.append((0, start, size, level))
            return
        half = size // 2
        steps.append((1, start, size, level))  # f
        visit(start, half, level + 1)
        steps.append((2, start, size, level))  # g
        visit(start + half, half, level + 1)
        steps.append((3, start, size, level))  # 合并部分和

    visit(0, n, 0)
    return np.asarray(steps, dtype=np.intp)


@njit(cache=True)
def decode_words(llrs, frozen, limit, schedule):
    frames, n = llrs.shape
    # 同一层每次只处理一个节点。大小为 size 的节点占 [size, 2*size)。
    levels = schedule[:, 3].max() + 1
    alpha = np.empty((limit, 2 * n))
    beta = np.empty((limit, 2 * n), dtype=np.int8)
    left_bits = np.empty_like(beta)
    parents = np.empty((levels, limit), dtype=np.intp)
    left_parents = np.empty_like(parents)
    scores = np.empty(2 * limit)
    metrics = np.empty(limit)
    order = np.empty(2 * limit, dtype=np.intp)
    words = np.empty((frames, n), dtype=np.int8)
    for frame in range(frames):
        alpha[0, n:] = llrs[frame]
        active = 1
        metrics[0] = 0.
        for step in range(len(schedule)):
            action, start, size, level = schedule[step]
            half = size // 2
            if action == 0:
                choices = 1 if frozen[start] else 2
                for path in range(active):
                    llr = alpha[path, 1]
                    # 两个候选的惩罚共享 log(1 + exp(-|LLR|))。
                    base = np.log1p(np.exp(-abs(llr)))
                    scores[path * choices] = metrics[path] + (base + max(-llr, 0.))
                    if choices == 2:
                        scores[2 * path + 1] = metrics[path] + (base + max(llr, 0.))
                # 稳定排序。分数相等时沿用原父路径顺序，随后优先 0。
                count = active * choices
                if limit == 1 and choices == 2:
                    order[0] = int(alpha[0, 1] < 0.)
                else:
                    for i in range(count):
                        j = i
                        while j > 0 and scores[i] < scores[order[j-1]]:
                            order[j] = order[j-1]
                            j -= 1
                        order[j] = i
                active = min(limit, count)
                for path in range(active):
                    candidate = order[path]
                    parents[level, path] = candidate // choices
                    beta[path, 1] = candidate % choices
                    metrics[path] = scores[candidate]
            elif action == 1:
                for path in range(active):
                    for j in range(half):
                        a = alpha[path, size + j]
                        b = alpha[path, size + half + j]
                        magnitude = min(abs(a), abs(b))
                        alpha[path, half + j] = -magnitude if (a < 0) != (b < 0) else magnitude
            elif action == 2:
                for path in range(active):
                    parent = parents[level + 1, path]
                    left_parents[level, path] = parent
                    for j in range(half):
                        bit = beta[path, half + j]
                        left_bits[path, size + j] = bit
                        a = alpha[parent, size + j]
                        b = alpha[parent, size + half + j]
                        alpha[path, half + j] = b + (1 - 2 * bit) * a
            else:
                for path in range(active):
                    parent = parents[level + 1, path]
                    parents[level, path] = left_parents[level, parent]
                    for j in range(half):
                        right = beta[path, half + j]
                        beta[path, size + j] = left_bits[parent, size + j] ^ right
                        beta[path, size + half + j] = right
        words[frame] = beta[np.argmin(metrics[:active]), n:]
    return words
