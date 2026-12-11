"""Polar (N, K) over BPSK/AWGN with recursive min-sum SC decoding."""

import csv
import os
import sys
from itertools import product
from math import erfc, expm1, log, sqrt
from pathlib import Path

# PyCharm 在 Windows 上可直接启动 Conda 的 python.exe。绘图所用的
# NumPy 矩阵运算需要能找到这个环境自己的 DLL。
if os.name == "nt" and (Path(sys.prefix) / "conda-meta").is_dir():
    conda_dll_dir = Path(sys.prefix) / "Library" / "bin"
    if conda_dll_dir.is_dir():
        os.environ["PATH"] = str(conda_dll_dir) + os.pathsep + os.environ.get("PATH", "")

import matplotlib
import numpy as np

# 仿真只导出 PNG。固定使用 Agg，避免依赖 PyCharm 的图形窗口后端。
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 实验参数。N 为 2 的幂，1 <= K <= N。
N = 1024
K = 512
DESIGN_EPSILON = 0.5
SNR_DB = np.arange(0.0, 4.0 + 0.25, 0.5)
SEED = 20261111
MIN_FRAMES = 1_000
TARGET_BLOCK_ERRORS = 100
MAX_FRAMES = 200_000
BATCH_SIZE = 512
OUTPUT_DIR = Path(__file__).resolve().parent / "result"


def bec_reliabilities(n, epsilon):
    """按自然下标返回 u[0], ..., u[N-1] 的 BEC 巴氏参数。"""
    if n < 1 or n & (n - 1):
        raise ValueError("N must be a positive power of two.")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1].")

    z = np.array([epsilon], dtype=float)
    while len(z) < n:
        # 每个父节点的 f (minus) 和 g (plus) 子节点相邻。
        # N=4 的顺序为 --, -+, +-, ++，对应无比特反转的 SC 遍历。
        next_z = np.empty(2 * len(z))
        next_z[0::2] = 2 * z - z**2
        next_z[1::2] = z**2
        z = next_z
    return z


def construct_info_indices(n, k, epsilon=0.5):
    """选出巴氏参数最小的 K 个位置，再按自然下标排列。"""
    if not 1 <= k <= n:
        raise ValueError("K must be in [1, N].")
    z = bec_reliabilities(n, epsilon)
    most_reliable = np.argsort(z, kind="stable")[:k]
    return np.sort(most_reliable)


def polar_encode(u):
    """在最后一维计算 x = u F^(⊗log2(N))，u 和 x 均无比特反转。"""
    x = np.array(u, dtype=np.int8, copy=True, order="C")
    n = x.shape[-1]
    distance = 1
    while distance < n:
        # 每组 2*distance 个比特。左半异或右半，右半保留。
        blocks = x.reshape(*x.shape[:-1], -1, 2 * distance)
        blocks[..., :distance] ^= blocks[..., distance:]
        distance *= 2
    return x


def sc_decode(llr, frozen):
    """返回源比特估计 u_hat，最后一维是码长，前面可以是帧维。"""
    llr = np.asarray(llr, dtype=float)
    u_hat = np.empty(llr.shape, dtype=np.int8)

    def decode_node(alpha, start):
        size = alpha.shape[-1]
        if size == 1:
            # LLR = log(P(y|0)/P(y|1))。LLR 为 0 时也判 0。
            bit = u_hat[..., start:start + 1]
            bit[...] = 0 if frozen[start] else alpha < 0
            return bit

        half = size // 2
        a, b = alpha[..., :half], alpha[..., half:]
        # f 运算先得到左半源比特的软信息。
        left_llr = np.sign(a) * np.sign(b) * np.minimum(np.abs(a), np.abs(b))
        left_bits = decode_node(left_llr, start)
        # g 使用左子树返回的部分和，即该子树内已判决比特的编码结果。
        right_llr = b + (1 - 2 * left_bits) * a
        right_bits = decode_node(right_llr, start + half)
        # 把本节点的部分和交还给上一级。源比特估计已写入 u_hat。
        return np.concatenate((left_bits ^ right_bits, right_bits), axis=-1)

    decode_node(llr, 0)
    return u_hat


def simulate_snr(ebn0_db, n, info, rng, min_frames=MIN_FRAMES,
                 target_block_errors=TARGET_BLOCK_ERRORS, max_frames=MAX_FRAMES):
    """仿真一个 SNR 点，返回一行可写入 CSV 的数据。"""
    k = len(info)
    frozen = np.ones(n, dtype=bool)
    frozen[info] = False
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    variance = 1.0 / (2.0 * (k / n) * ebn0)
    noise_std = sqrt(variance)
    frames = bit_errors = block_errors = 0

    while frames < max_frames:
        batch = min(BATCH_SIZE, max_frames - frames)
        message = rng.integers(0, 2, size=(batch, k), dtype=np.int8)
        u = np.zeros((batch, n), dtype=np.int8)
        u[:, info] = message
        x = polar_encode(u)
        # 每个编码比特对应一个能量为 1 的 BPSK 符号。
        tx = 1.0 - 2.0 * x
        y = tx + rng.normal(0.0, noise_std, size=tx.shape)
        decoded = sc_decode(2.0 * y / variance, frozen)[:, info]
        errors = np.count_nonzero(decoded != message, axis=1)

        # 一帧里只要有一个信息比特出错，就计为一个错误帧。
        # 批量译码后，只统计到首次同时满足两个门槛的帧。
        cumulative_block_errors = np.cumsum(errors > 0)
        reached_target = (
            frames + batch >= min_frames
            and block_errors + cumulative_block_errors[-1] >= target_block_errors
        )
        if reached_target:
            remaining_block_errors = target_block_errors - block_errors
            frames_to_target = np.searchsorted(cumulative_block_errors, remaining_block_errors) + 1
            used_frames = max(min_frames - frames, int(frames_to_target))
            errors = errors[:used_frames]
        frames += len(errors)
        bit_errors += int(errors.sum())
        block_errors += int(np.count_nonzero(errors))
        if reached_target:
            break

    return {
        "ebn0_db": float(ebn0_db),
        "ber": bit_errors / (frames * k),
        "bler": block_errors / frames,
        "frames": frames,
        "bit_errors": bit_errors,
        "block_errors": block_errors,
    }


def uncoded_bpsk_ber(ebn0_db):
    """Q(sqrt(2*Eb/N0)) = erfc(sqrt(Eb/N0))/2。"""
    return 0.5 * erfc(sqrt(10.0 ** (ebn0_db / 10.0)))


def self_check(n, info):
    # 对 N=4 枚举全部 16 个输入，逐列验证题给矩阵。
    inputs = np.array(list(product((0, 1), repeat=4)), dtype=np.int8)
    u1, u2, u3, u4 = inputs.T
    expected = np.column_stack((u1 ^ u2 ^ u3 ^ u4, u2 ^ u4, u3 ^ u4, u4))
    np.testing.assert_array_equal(polar_encode(inputs), expected)
    np.testing.assert_array_equal(bec_reliabilities(4, 0.5), [0.9375, 0.5625, 0.4375, 0.0625])
    print("PASS 1: N=4 encoding and BEC bit order")

    rng = np.random.default_rng(SEED)
    u = np.zeros((32, n), dtype=np.int8)
    u[:, info] = rng.integers(0, 2, size=(len(u), len(info)), dtype=np.int8)
    u[0, info[0]] = 1  # 确保包含非零信息帧。
    frozen = np.ones(n, dtype=bool)
    frozen[info] = False
    noiseless_llr = 20.0 * (1.0 - 2.0 * polar_encode(u))
    np.testing.assert_array_equal(sc_decode(noiseless_llr, frozen), u)
    print(f"PASS 2: noiseless SC recovered all {len(u)} frames")

    # 固定参考码和 4 dB，使修改主实验参数后仍能复跑此基准。
    reference_info = construct_info_indices(128, 64, 0.5)
    check = simulate_snr(4.0, 128, reference_info, rng, min_frames=2_000, max_frames=2_000)
    uncoded = uncoded_bpsk_ber(4.0)
    if check["ber"] >= uncoded / 10:
        raise AssertionError(f"High-SNR check failed: Polar BER = {check['ber']:.3e}")
    print(f"PASS 3: 4 dB Polar BER = {check['ber']:.3e}, uncoded BPSK = {uncoded:.3e}")


def plot_results(rows, n, k, output_dir):
    snr = np.array([row["ebn0_db"] for row in rows])
    for key, title in (("ber", "Bit Error Rate"), ("bler", "Block Error Rate")):
        rates = np.array([row[key] for row in rows])
        fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
        # 对数坐标无法画 0。用空心倒三角标记零错误点的 95% 单侧上界。
        ax.semilogy(snr, np.where(rates > 0, rates, np.nan), "o-", label="Polar SC")
        zero = rates == 0
        if np.any(zero):
            # 独立帧的零错 BLER 上界为 1 - 0.05**(1/frames)，也是 BER 的保守上界。
            upper = [-expm1(log(0.05) / row["frames"]) for row in rows if row[key] == 0]
            ax.semilogy(snr[zero], upper, "v", mfc="none", color="C0", label="95% upper limit (zero errors)")
        if key == "ber":
            dense_snr = np.linspace(snr.min(), snr.max(), 201)
            ax.semilogy(dense_snr, [uncoded_bpsk_ber(db) for db in dense_snr],
                        "--", label="Uncoded BPSK (theory)")
        ax.set(xlabel="Eb/N0 (dB)", ylabel=key.upper(),
               title=f"Polar SC (N={n}, K={k}): {title}")
        ax.grid(True, which="both", alpha=0.35)
        ax.legend()
        fig.savefig(output_dir / f"{key}.png", dpi=300)
        plt.close(fig)


def main():
    info = construct_info_indices(N, K, DESIGN_EPSILON)
    self_check(N, info)
    # 每个 SNR 点用单独的随机数流，上一点何时停止不影响下一点的随机数。
    seeds = np.random.SeedSequence(SEED).spawn(len(SNR_DB))
    rows = []
    for db, seed in zip(SNR_DB, seeds):
        row = simulate_snr(db, N, info, np.random.default_rng(seed))
        rows.append(row)
        print(f"{db:4.1f} dB | BER {row['ber']:.6e} | BLER {row['bler']:.6e} | "
              f"frames {row['frames']:6d} | bit errors {row['bit_errors']:5d} | "
              f"block errors {row['block_errors']:5d}", flush=True)

    # 两张图和 CSV 每次写到同一目录，同名文件直接覆盖。
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / "polar_awgn.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_results(rows, N, K, OUTPUT_DIR)
    print(f"Saved CSV and PNG files (overwriting previous results) to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
