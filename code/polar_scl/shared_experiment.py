"""Shared simulation and plotting for AWGN SCL and deletion SC/SCL."""

import argparse
import csv
import gzip
import json
import os
from pathlib import Path
from shutil import copyfile
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

# 大量小矩阵运算不需要让 BLAS 为每个矩阵启动多个线程。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# 导入相邻的普通 Polar 基线，同时沿用其 Windows Conda 绘图设置。
CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT / "polar_awgn"))
from polar_awgn import construct_info_indices, np, plt, polar_encode, sc_decode


RESULTS_DIR = Path(__file__).resolve().parent / "result"
CONSTRUCTION = "BEC Bhattacharyya (epsilon=0.5)"


def bit_reverse_order(n):
    index = np.arange(n)
    reverse = np.zeros(n, dtype=np.intp)
    for _ in range(n.bit_length() - 1):
        reverse = (reverse << 1) | (index & 1)
        index >>= 1
    return reverse


def bler_interval(errors, frames):
    """Wilson 95% interval; exact one-sided 95% upper bound for zero errors."""
    if errors == 0:
        return 0.0, float(-np.expm1(np.log(0.05) / frames))
    z = 1.959963984540054
    p = errors / frames
    denominator = 1 + z**2 / frames
    center = (p + z**2 / (2 * frames)) / denominator
    radius = z * np.sqrt(p * (1 - p) / frames + z**2 / (4 * frames**2)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)


def simulate(args, channel, value, info, point_seed, observe, decode_batch, deletion_log=None,
             *, decode_lists=None, previous=None, checkpoint=None):
    rng = np.random.default_rng(point_seed)
    frozen = np.ones(args.n, dtype=bool)
    frozen[info] = False
    order = bit_reverse_order(args.n)
    rate = args.k / args.n
    lists = args.lists
    bit_errors = np.zeros(len(lists), dtype=int)
    block_errors = np.zeros_like(bit_errors)
    failures = np.zeros_like(bit_errors)
    seconds = np.zeros(len(lists))
    frames = max_drift = 0
    prior_seconds = 0.0
    if previous is not None:
        rng.bit_generator.state = previous["rng_state"]
        old = previous["rows"]
        frames = int(old[0]["frames"])
        max_drift = int(old[0]["max_abs_drift"] or 0)
        prior_seconds = float(old[0]["point_seconds"])
        bit_errors[:] = [int(row["bit_errors"]) for row in old]
        block_errors[:] = [int(row["block_errors"]) for row in old]
        failures[:] = [int(row["decoder_failures"]) for row in old]
        seconds[:] = [float(row["decoder_seconds"] or 0) for row in old]
    start = perf_counter()

    def result_rows():
        rows = []
        for index, limit in enumerate(lists):
            errors = int(block_errors[index])
            lower, upper = bler_interval(errors, frames)
            rows.append({
                "channel": channel, "ebn0_db": value if channel == "awgn" else "",
                "pd": value if channel == "deletion" else "", "N": args.n, "K": args.k,
                "L": limit, "frames": frames, "bit_errors": int(bit_errors[index]),
                "block_errors": errors, "BER": int(bit_errors[index]) / (frames * args.k),
                "BLER": errors / frames, "BLER_CI95_lower": lower, "BLER_CI95_upper": upper,
                "decoder_failures": int(failures[index]),
                "decoder_seconds": float(seconds[index]) if decode_lists is None else "",
                "point_seconds": prior_seconds + perf_counter() - start,
                "seed": args.seed, "point_seed": point_seed,
                "max_abs_drift": max_drift if channel == "deletion" else "",
                "truncated_frames": 0 if channel == "deletion" else "",
                "stop": stop,
            })
        return rows

    stop = "error_target" if np.all(block_errors >= args.target_errors) else "frame_cap"
    while stop != "error_target" and (args.max_frames is None or frames < args.max_frames):
        batch = args.batch if args.max_frames is None else min(args.batch, args.max_frames - frames)
        message = rng.integers(0, 2, size=(batch, args.k), dtype=np.int8)
        u = np.zeros((batch, args.n), dtype=np.int8)
        u[:, info] = message
        x = polar_encode(u)[:, order]
        frame_failures = np.zeros((len(lists), batch), dtype=bool)
        counts = np.zeros((len(lists), batch), dtype=int)
        received, keep = observe(x, rng, rate, value, order)

        if decode_lists is None:
            for slot, limit in enumerate(lists):
                began = perf_counter()
                decoded, frame_failures[slot] = decode_batch(received, frozen, limit, value)
                seconds[slot] += perf_counter() - began
                counts[slot] = np.count_nonzero(decoded[:, info] != message, axis=1)
        else:
            decoded, frame_failures = decode_lists(received, frozen, lists, value)
            counts = np.count_nonzero(decoded[:, :, info] != message, axis=2)

        # 找到首次所有列表都达标的共同帧号。时间包含已计算的整个批次。
        running = block_errors[:, None] + np.cumsum(counts > 0, axis=1)
        reached = np.flatnonzero(np.all(running >= args.target_errors, axis=0))
        used = int(reached[0]) + 1 if len(reached) else batch
        frames += used
        bit_errors += counts[:, :used].sum(axis=1)
        block_errors = running[:, used - 1]
        failures += frame_failures[:, :used].sum(axis=1)
        if keep is not None:
            max_drift = max(max_drift, args.n - int(keep[:used].sum(axis=1).min()))
            if deletion_log is not None:
                for offset, mask in enumerate(keep[:used]):
                    record = {"pd": value, "point_seed": point_seed,
                              "frame": frames - used + offset,
                              "deleted_indices": np.flatnonzero(~mask).tolist()}
                    deletion_log.write(json.dumps(record, separators=(",", ":")) + "\n")
        stop = "error_target" if len(reached) else "frame_cap" if frames == args.max_frames else "in_progress"
        if checkpoint is not None:
            checkpoint({"rng_state": rng.bit_generator.state, "rows": result_rows()})
    return result_rows()


def save_csv(rows, channel, out):
    with (out / f"{channel}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plots(rows, args, channel, out, construction):
    awgn = channel == "awgn"
    field = "ebn0_db" if awgn else "pd"
    xlabel = "Eb/N0 (dB)" if awgn else "Deletion probability"
    plots = (("BLER", "WER", "wer"),) if awgn else (("BER", "BER", "ber"), ("BLER", "BLER", "bler"))
    markers = ("^", "s", "D", "P", "*", "o", "h", "X")
    for metric, label, suffix in plots:
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        for idx, limit in enumerate(args.lists):
            points = [row for row in rows if row["L"] == limit]
            x = np.array([row[field] for row in points])
            y = np.array([row[metric] for row in points])
            marker = markers[idx % len(markers)] if awgn else "o"
            line, = ax.semilogy(x, np.where(y > 0, y, np.nan), marker=marker,
                               markersize=7 if awgn else 6, label=f"L={limit}",
                               markerfacecolor="none" if awgn else None)
            zero = y == 0
            if zero.any():
                upper = [row["BLER_CI95_upper"] for row in points if row[metric] == 0]
                ax.semilogy(x[zero], upper, "v", mfc="none", color=line.get_color())
            early = np.array([row.get("stop") == "user_stopped" for row in points])
            if early.any():
                ax.plot(x[early], y[early], marker=marker, linestyle="none", color=line.get_color())
        ax.set(xlabel=xlabel, ylabel="Word error rate (WER)" if awgn else label,
               title=f"{channel.upper()} {'SCL ' if awgn else ''}{label} | N={args.n}, K={args.k}, R={args.k/args.n:g}")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.subplots_adjust(bottom=0.23)
        fig.text(0.5, 0.08, f"{construction} | No CRC", ha="center", fontsize=9)
        notes = []
        if any(row[metric] == 0 for row in rows):
            notes.append("Open downward triangles: 95% upper bounds for zero observed errors")
        if any(row.get("stop") == "user_stopped" for row in rows):
            notes.append("Filled markers: stopped early")
        fig.text(0.5, 0.04, " | ".join(notes), ha="center", fontsize=8)
        fig.savefig(out / f"{channel}_{suffix}.png", dpi=300)
        plt.close(fig)


def main(channel, observe, decode_batch):
    awgn = channel == "awgn"
    parser = argparse.ArgumentParser(description="Compare Polar SCL over AWGN." if awgn
                                     else "Compare Polar SC/SCL over the deletion channel.")
    parser.set_defaults(channel=channel)
    parser.add_argument("--n", type=int, default=2048 if awgn else 4096)
    parser.add_argument("--k", type=int, default=None, help="Information bits (default: N/2)")
    parser.add_argument("--lists", nargs="+", type=int,
                        default=[2, 4, 8, 16, 32] if awgn else [1, 4, 8, 16])
    if awgn:
        parser.add_argument("--snr", nargs="+", type=float, default=[1 + i / 4 for i in range(9)])
        parser.add_argument("--design-snr", type=float, default=2.0,
                            help="AWGN code construction Eb/N0 in dB")
    else:
        parser.add_argument("--pd", nargs="+", type=float, default=[0, 0.001, 0.002, 0.005, 0.01])
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--max-frames", type=int, default=None if awgn else 2000,
                        help="Optional frame cap for a short run (AWGN default: no cap).")
    parser.add_argument("--target-errors", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128 if awgn else 16)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR,
                        help="Parent directory for the fixed channel output folder")
    args = parser.parse_args()
    if args.k is None:
        args.k = max(1, args.n // 2)
    grid = args.snr if awgn else args.pd
    if (args.n < 1 or args.n & (args.n - 1) or not 1 <= args.k <= args.n
            or min(args.lists + [args.target_errors, args.batch]) < 1
            or (args.max_frames is not None and args.max_frames < 1)
            or args.seed < 0 or len(set(args.lists)) != len(args.lists)
            or not all(np.isfinite(v) for v in grid)
            or (awgn and (min(args.lists) < 2 or not np.isfinite(args.design_snr)))
            or (not awgn and not all(0 <= v <= 1 for v in grid))):
        parser.error("Check N, K, distinct list sizes (AWGN: L >= 2), limits, seed and grid values.")

    out = (args.out / channel).resolve()
    if awgn and args.n != 2048:
        # 不同码长分别保存，同一码长重复运行会覆盖该目录内的结果。
        out = out / f"N{args.n}"
    print(f"Experiment: {channel.upper()} ({Path(sys.argv[0]).name})", flush=True)
    print(f"Code: N={args.n}, K={args.k}, L={args.lists}", flush=True)
    if awgn:
        from awgn_construction import MAX_OUTPUT_SYMBOLS, construct_awgn_info_indices

        construction = f"Tal–Vardy degrading, design Eb/N0 = {args.design_snr:g} dB"
        print(construction, flush=True)
        info = construct_awgn_info_indices(args.n, args.k, args.design_snr)
    else:
        construction = CONSTRUCTION
        info = construct_info_indices(args.n, args.k)
    config = vars(args).copy()
    config.update({"out": str(out), "info_indices": info.tolist(), "construction": construction,
                   "crc": False, "wire_order": "u B_N F^(tensor n), u in natural SC order",
                   "interval_note": "Fixed-sample descriptive intervals; sequential stopping may change coverage"})
    if awgn:
        config.update(construction_max_output_symbols=MAX_OUTPUT_SYMBOLS, plot_metric="WER (BLER)",
                      decoder="min-sum SCL")
    else:
        config.update(deletion_drift="d=j-i in [-(N-len(y)), 0]; no state truncation",
                      deletion_failure_estimate="all-zero; count actual information-bit errors")
    print(f"Output (overwrites previous files on completion): {out}", flush=True)
    # 整组实验和绘图完成后再覆盖旧结果。临时文件放在系统临时目录。
    with TemporaryDirectory() as staging_dir:
        staging = Path(staging_dir)
        rows = []
        for value in grid:
            channel_id = 0 if awgn else 1
            # SNR 与 p_d 的种子互相独立，单跑一种信道也能复现。
            value_id = np.float64(value).view(np.uint64).item()
            seed = int(np.random.SeedSequence([args.seed, channel_id, value_id]).generate_state(1)[0])
            if awgn:
                points = simulate(args, channel, value, info, seed, observe, decode_batch)
            else:
                with gzip.open(staging / "deletion_masks.jsonl.gz", "at", encoding="utf-8") as log:
                    points = simulate(args, channel, value, info, seed, observe, decode_batch, log)
            rows.extend(points)
            errors = [row["block_errors"] for row in points]
            print(f"{channel} {value:g} | frames={points[0]['frames']} | "
                  f"block errors={errors} | {points[0]['point_seconds']:.2f} s", flush=True)
        save_csv(rows, channel, staging)
        save_plots(rows, args, channel, staging, construction)
        (staging / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        out.mkdir(parents=True, exist_ok=True)
        filenames = ["awgn.csv", "awgn_wer.png"] if awgn else [
            "deletion.csv", "deletion_ber.png", "deletion_bler.png", "deletion_masks.jsonl.gz"
        ]
        for filename in [*filenames, "config.json"]:
            copyfile(staging / filename, out / filename)
    print(f"Saved results: {out}", flush=True)
