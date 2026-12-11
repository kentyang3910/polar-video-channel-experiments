"""BPSK/AWGN experiment comparing Polar SCL list sizes."""

from shared_experiment import main, np, polar_encode

try:
    from awgn_scl_fast import decode_words, tree_schedule
except (ImportError, OSError):
    # 在只有 NumPy 的环境仍可运行相同的递归参考译码器。
    decode_words = None


def observe(x, rng, rate, snr_db, order):
    """对同一批码字做 BPSK 调制和 AWGN，返回基线 SC 顺序的 LLR。"""
    variance = 1 / (2 * rate * 10**(snr_db / 10))
    y = 1.0 - 2.0 * x + rng.normal(0, np.sqrt(variance), size=x.shape)
    return 2 * y[:, order] / variance, None


def decode_batch(llr, frozen, list_size, _snr_db):
    if decode_words is None or llr.dtype != np.float64:
        decoded = awgn_scl(llr, frozen, list_size)
    else:
        words = decode_words(np.ascontiguousarray(llr), frozen, list_size, tree_schedule(len(frozen)))
        decoded = polar_encode(words)
    return decoded, np.zeros(len(llr), dtype=bool)


def awgn_scl(llr, frozen, limit):
    """Decode a batch in the baseline's physical order (before bit reversal)."""
    batch = np.arange(len(llr))[:, None]

    def visit(alpha, metrics, start):
        size = alpha.shape[-1]
        if size == 1:
            # 信息位分裂，分数相同时优先保留原路径、再优先保留 0。
            bits = np.array([0] if frozen[start] else [0, 1], dtype=np.int8)
            score = metrics[..., None] + np.logaddexp(0, -(1 - 2 * bits) * alpha)
            flat = score.reshape(len(alpha), -1)
            if limit == 1 and not frozen[start]:
                # 直接比较符号，避免在累加浮点度量时把很小的差异舍入成平局。
                ids = (alpha[:, 0, :] < 0).astype(np.intp)
            else:
                ids = np.argsort(flat, axis=1, kind="stable")[:, :limit]
            return bits[ids % len(bits)][..., None], flat[batch, ids], ids // len(bits)

        half = size // 2
        a, b = alpha[..., :half], alpha[..., half:]
        f = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
        left, metrics, left_parent = visit(f, metrics, start)
        # 每条路径使用自己的父路径 LLR 和左子树部分和。
        g = b[batch, left_parent] + (1 - 2 * left) * a[batch, left_parent]
        right, metrics, right_parent = visit(g, metrics, start + half)
        left = left[batch, right_parent]
        return (np.concatenate((left ^ right, right), axis=-1),
                metrics, left_parent[batch, right_parent])

    codewords, metrics, _ = visit(llr[:, None, :], np.zeros((len(llr), 1)), 0)
    best = np.argmin(metrics, axis=1)
    # 蝶形变换是自身的逆。根节点的部分和是候选码字。
    return polar_encode(codewords[np.arange(len(llr)), best])


if __name__ == "__main__":
    main("awgn", observe, decode_batch)
