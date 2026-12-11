"""读取三种码长的 AWGN 实验结果，绘制 WER 并检查曲线次序是否反转。"""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.ticker import MaxNLocator

from shared_experiment import RESULTS_DIR, np, plt, save_csv, save_plots, simulate


OUTPUT = RESULTS_DIR / "awgn"
LENGTHS = (512, 1024, 2048)
LISTS = (2, 4, 8, 16, 32)
TARGET_ERRORS = 100

# 用颜色区分码长，保留原有的采样点形状。
LENGTH_STYLES = {
    512:  {"color": "#2166AC", "marker": "o"},
    1024: {"color": "#C45612", "marker": "s"},
    2048: {"color": "#007C63", "marker": "D"},
}
PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titlepad": 4,
    "axes.labelpad": 3,
    "axes.linewidth": 0.8,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "lines.linestyle": "-",
    "lines.linewidth": 0.9,
    "lines.markersize": 3.8,
    "lines.markeredgewidth": 0.85,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "ytick.minor.width": 0.5,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "ytick.minor.size": 1.6,
}


def finish_point(config, snr, old, folder):
    """从同一随机流继续，逐批保存进度，直到每个 L 都达到错帧目标。"""
    from awgn_comparison import observe, decode_batch

    n = config["n"]
    seed = int(np.random.SeedSequence([config["seed"], 0, np.float64(snr).view(np.uint64).item()])
               .generate_state(1)[0])
    assert all(int(row["point_seed"]) == seed and int(row["N"]) == n and
               int(row["K"]) == config["k"] and int(row["frames"]) == int(old[0]["frames"])
               for row in old)
    progress = folder / f".progress_{snr:g}dB.json"
    signature = {key: config[key] for key in
                 ("n", "k", "lists", "seed", "batch", "info_indices", "decoder", "wire_order")}
    signature.update(snr=snr, target_errors=TARGET_ERRORS)
    if progress.exists():
        previous = json.loads(progress.read_text(encoding="utf-8"))
        if previous["settings"] != signature:
            raise ValueError(f"Incompatible checkpoint: {progress}")
    else:
        old_frames = int(old[0]["frames"])
        rng = np.random.default_rng(seed)
        if min(int(row["block_errors"]) for row in old) < TARGET_ERRORS:
            if old[0]["stop"] not in ("frame_cap", "user_stopped"):
                raise ValueError("Incomplete legacy point without a frame-cap record.")
            # 旧 CSV 没有保存随机数状态。重放消息和噪声的生成，不重复译码旧帧。
            for start in range(0, old_frames, config["batch"]):
                size = min(config["batch"], old_frames - start)
                rng.integers(0, 2, size=(size, config["k"]), dtype=np.int8)
                rng.standard_normal((size, n))
        previous = {"rng_state": rng.bit_generator.state, "rows": old}

    def checkpoint(state):
        state["settings"] = signature
        temp = progress.with_suffix(".tmp")
        temp.write_text(json.dumps(state), encoding="utf-8")
        temp.replace(progress)

    args = argparse.Namespace(**{**config, "max_frames": None, "target_errors": TARGET_ERRORS})
    rows = simulate(args, "awgn", snr, np.array(config["info_indices"]), seed,
                    observe, decode_batch, previous=previous, checkpoint=checkpoint)
    return rows


def run_to_target(workers, *, save_progress=False):
    configs, folders, results, tasks = {}, {}, {}, {}
    jobs = []
    for n in LENGTHS:
        folder = OUTPUT if n == 2048 else OUTPUT / f"N{n}"
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        if config["n"] != n or tuple(config["lists"]) != LISTS:
            raise ValueError(f"Unexpected configuration in {folder}")
        with (folder / "awgn.csv").open(encoding="utf-8") as file:
            saved = list(csv.DictReader(file))
        for snr in config["snr"]:
            old = [row for row in saved if float(row["ebn0_db"]) == snr]
            if tuple(int(row["L"]) for row in old) != LISTS:
                raise ValueError(f"Incomplete data at N={n}, {snr} dB")
            jobs.append((n, snr, old))
        configs[n], folders[n] = config, folder
    # 优先启动长码的高信噪比点。其余点完成后持续保存各自的计数。
    jobs.sort(key=lambda job: job[1] + np.log2(job[0] / 512) * 0.25, reverse=True)
    if save_progress:
        for n, snr, old in jobs:
            progress = folders[n] / f".progress_{snr:g}dB.json"
            if progress.exists():
                state = json.loads(progress.read_text(encoding="utf-8"))
                settings = state["settings"]
                if (settings["snr"] != snr or settings["target_errors"] != TARGET_ERRORS
                        or any(settings[k] != configs[n][k] for k in settings.keys() - {"snr", "target_errors"})):
                    raise ValueError(f"Incompatible checkpoint: {progress}")
                rows = state["rows"]
            else:
                rows = old
            stop = "error_target" if min(int(r["block_errors"]) for r in rows) >= TARGET_ERRORS else "user_stopped"
            for row in rows:
                row.update(stop=stop, L=int(row["L"]), ebn0_db=float(row["ebn0_db"]),
                           BLER=float(row["BLER"]), BLER_CI95_upper=float(row["BLER_CI95_upper"]))
            results[n, snr] = rows
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for n, snr, old in jobs:
                tasks[pool.submit(finish_point, configs[n], snr, old, folders[n])] = n, snr
            for future in as_completed(tasks):
                n, snr = tasks[future]
                rows = future.result()
                if min(row["block_errors"] for row in rows) < TARGET_ERRORS:
                    raise RuntimeError("A curve point stopped below the required error count.")
                results[n, snr] = rows
                print(f"N={n}, {snr:g} dB | {rows[0]['frames']} frames | "
                      f"errors={[row['block_errors'] for row in rows]}", flush=True)
    for n in LENGTHS:
        config, folder = configs[n], folders[n]
        config.update(target_errors=TARGET_ERRORS, max_frames=None)
        rows = [row for snr in config["snr"] for row in results[n, snr]]
        with TemporaryDirectory(dir=folder) as temp:
            stage = Path(temp)
            save_csv(rows, "awgn", stage)
            save_plots(rows, argparse.Namespace(**config), "awgn", stage, config["construction"])
            (stage / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            for path in stage.iterdir():
                path.replace(folder / path.name)


def read_curves(channel="awgn", *, output=OUTPUT, flat_length=2048):
    field = "ebn0_db" if channel == "awgn" else "pd"
    curves = {}
    for n in LENGTHS:
        folder = output if n == flat_length else output / f"N{n}"
        with (folder / f"{channel}.csv").open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                key = (n, int(row["L"]))
                point = float(row[field])
                # 用实际错帧数和总帧数比较，避免小数四舍五入造成假交叉。
                wer = Fraction(int(row["block_errors"]), int(row["frames"]))
                curves.setdefault(key, {})[point] = (wer, float(row["BLER_CI95_upper"]), row["stop"])
    grid = set(curves[LENGTHS[0], LISTS[0]])
    if any(set(curves[n, limit]) != grid for n in LENGTHS for limit in LISTS):
        raise ValueError("The channel grid must match for all lengths and list sizes.")
    return curves


def compare(curves, *, output=OUTPUT, unit="dB"):
    rows = []
    for a, b in combinations(curves, 2):
        if a[0] != b[0] and a[1] != b[1]:
            continue
        previous = None
        for snr in sorted(curves[a]):
            first, second = curves[a][snr][0], curves[b][snr][0]
            if first == second:
                continue  # 先重合后分开时，比较重合前、后的次序。
            direction = first > second
            if previous and direction != previous[1]:
                start, _, old_first, old_second = previous
                rows.append((a[0], a[1], b[0], b[1], start, snr, float(old_first),
                             float(old_second), float(first), float(second),
                             min(first, second, old_first, old_second) == 0))
            previous = (snr, direction, first, second)
    with (output / "wer_crossings.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("N_A", "L_A", "N_B", "L_B", f"from_{unit}", f"to_{unit}", "WER_A_from",
                         "WER_B_from", "WER_A_to", "WER_B_to", "zero_at_endpoint"))
        writer.writerows(rows)
    return rows


@plt.rc_context(PAPER_STYLE)
def plot_lengths(curves, *, output=OUTPUT, title="AWGN SCL", xlabel=None,
                 panels=LISTS, panel_label="L"):
    """按统一版式绘制码长比较，每种点形直接对应 CSV 中的采样点。"""
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.55), sharex=True, sharey=True,
                             layout="constrained")
    for index, (ax, limit) in enumerate(zip(axes.flat, panels)):
        for n, bound_size in zip(LENGTHS, (6, 4.5, 3)):
            style = LENGTH_STYLES[n]
            points = sorted(curves[n, limit].items())
            x = [value for value, _ in points]
            y = [float(wer) if wer else float("nan") for _, (wer, _, _) in points]
            ax.semilogy(x, y, markerfacecolor="white", label=rf"$N = {n}$", **style)
            for value, (wer, upper, stop) in points:
                if wer == 0:
                    # 上界相同时，各码长的空心倒三角仍能同时看到。
                    ax.plot(value, upper, linestyle="none", marker="v", markersize=bound_size,
                            markerfacecolor="none", color=style["color"])
                elif stop in ("user_stopped", "frame_cap"):
                    ax.plot(value, float(wer), linestyle="none",
                            marker=style["marker"], color=style["color"])
        panel = rf"$L = {limit}$" if panel_label == "L" else f"{panel_label} = {limit}"
        ax.set_title(f"({chr(ord('a') + index)})  {panel}")
        ax.set_ylabel("WER")
        ax.tick_params(axis="x", which="major", labelbottom=True)
        ax.tick_params(axis="y", which="major", labelleft=True)
        ax.set_axisbelow(True)
        ax.grid(which="major", color="#E1E1E1", linewidth=0.55)
        ax.grid(axis="y", which="minor", color="#F0F0F0", linewidth=0.35)

    first = axes.flat[0]
    first.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    points = [point for curve in curves.values() for point in curve.values()]
    if xlabel is None:
        # AWGN 两张图用同一纵轴范围。若今后的结果更低，向下扩展。
        lowest = min(float(wer) if wer else upper for wer, upper, _ in points)
        first.set_ylim(min(7e-5, 0.8 * lowest), 1.40)
    fig.supxlabel(xlabel or r"$E_b/N_0$ (dB)", fontsize=10)

    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    notes = []
    if any(wer == 0 for wer, _, _ in points):
        notes.append("Open triangles show the\n95% upper bound for zero errors.")
    if any(wer > 0 and stop in ("user_stopped", "frame_cap") for wer, _, stop in points):
        notes.append("Filled markers indicate runs\nstopped below the error target.")
    handles, labels = first.get_legend_handles_labels()
    center = 0.75 if notes else 0.5
    legend = legend_ax.legend(handles, labels, title="Block length", loc="center",
                              bbox_to_anchor=(0.5, center), handlelength=2.8,
                              frameon=True, fancybox=False, facecolor="white",
                              edgecolor="#BFBFBF", framealpha=1)
    legend.get_frame().set_linewidth(0.6)
    if notes:
        legend_ax.text(0.5, 0.44, "\n\n".join(notes), transform=legend_ax.transAxes,
                       ha="center", va="top", fontsize=8.5, linespacing=1.2)
    fig.suptitle(f"{title} by block length", fontsize=11)
    fig.savefig(output / "wer_by_length.png", dpi=600)
    plt.close(fig)


def repeat_check(lengths, lists, snr_points, frames, base_seed, filename):
    """使用独立随机样本，在指定端点收满固定帧数后比较 WER。"""
    from awgn_comparison import decode_batch, observe
    from awgn_construction import construct_awgn_info_indices
    from shared_experiment import np, simulate

    rows = []
    for n in lengths:
        # 错帧目标设在帧数上限之上，使复核实验始终收满指定帧数。
        args = argparse.Namespace(n=n, k=n // 2, lists=lists, batch=128, seed=base_seed,
                                  max_frames=frames, target_errors=frames + 1)
        info = construct_awgn_info_indices(n, args.k, 2.0)
        for snr in snr_points:
            # 将码长也纳入种子，使不同码长的复核样本独立于彼此和主实验。
            seed = int(np.random.SeedSequence([args.seed, n, int(snr * 100)]).generate_state(1)[0])
            points = simulate(args, "awgn", snr, info, seed, observe, decode_batch)
            rows.extend(points)
            for result in points:
                print(f"N={n}, L={result['L']}, {snr} dB: {result['block_errors']}/{frames}", flush=True)
    with (OUTPUT / filename).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    check = parser.add_mutually_exclusive_group()
    check.add_argument("--plot-only", action="store_true", help="Redraw the WER figure from saved CSV data.")
    check.add_argument("--run-to-target", action="store_true",
                       help="Continue the three AWGN experiments until every L has 100 frame errors.")
    check.add_argument("--save-progress", action="store_true", help="Export the last completed batches and draw the curves.")
    parser.add_argument("--workers", type=int, default=6)
    check.add_argument("--repeat-length-check", action="store_true",
                        help="Independently repeat L=2 at 1.0 and 1.5 dB with fixed frame counts.")
    check.add_argument("--repeat-list-check", action="store_true",
                       help="Repeat N=1024 at 2.75 and 3.0 dB for L=2 and L=4.")
    args = parser.parse_args()
    if args.plot_only:
        plot_lengths(read_curves())
        print(f"Saved {OUTPUT / 'wer_by_length.png'}")
    elif args.repeat_length_check:
        repeat_check(LENGTHS, [2], (1.0, 1.5), 4096, 20261126, "wer_length_repeat.csv")
    elif args.repeat_list_check:
        repeat_check([1024], [2, 4], (2.75, 3.0), 16384, 20261127, "wer_list_repeat.csv")
    else:
        if args.run_to_target or args.save_progress:
            if args.workers < 1:
                parser.error("--workers must be positive")
            run_to_target(args.workers, save_progress=args.save_progress)
        curves = read_curves()
        reversals = compare(curves)
        plot_lengths(curves)
        print(f"{len(reversals)} observed order reversals. Results: {OUTPUT}")
