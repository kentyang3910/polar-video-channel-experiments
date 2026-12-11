"""Compare Sionna Polar BP over BPSK/AWGN with the saved SCL experiment."""

import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path
import sys
from time import perf_counter

from awgn_comparison import observe
from awgn_length_comparison import LENGTHS, OUTPUT as SCL_OUTPUT, plot_lengths, read_curves
from shared_experiment import RESULTS_DIR, np, plt, polar_encode, simulate

# CUDA 版 PyTorch 单独存放，避免替换现有 Conda 环境的 CPU 版。
cuda_packages = Path(__file__).resolve().parents[2] / "work" / "awgn_bp_cuda"
if (cuda_packages / "torch" / "__init__.py").is_file():
    sys.path.insert(0, str(cuda_packages))

import torch
from sionna import __version__ as sionna_version
from sionna.phy.fec.polar import PolarBPDecoder, PolarEncoder


OUTPUT = RESULTS_DIR / "awgn_bp"
ITERATIONS = (5, 10, 15, 20, 30)
TARGET_ERRORS = 100


@torch.inference_mode()
def bp_snapshots(decoder, llr, iterations, frozen_prior):
    """Run Sionna's BP sweeps once and read the same hard decisions at each I."""
    frozen_prior = frozen_prior.expand_as(llr)
    zeros = torch.zeros_like(llr[:, :decoder.n // 2])
    messages = None
    estimates = []
    for sweep in range(iterations[-1]):
        messages, _ = decoder._bp_single_iteration(sweep, llr, messages, frozen_prior, zeros)
        if sweep + 1 in iterations:
            estimates.append(messages[0][:, decoder._info_pos_t] <= 0)
    return torch.stack(estimates)


class BatchedBP:
    def __init__(self, frozen, iterations, device):
        self.iterations = iterations
        self.device = device
        self.decoder = PolarBPDecoder(np.flatnonzero(frozen), len(frozen), precision="single", device=device)
        self.frozen_prior = torch.as_tensor(np.where(frozen, self.decoder.llr_max, 0.),
                                            dtype=torch.float32, device=device)
        self.graphs = {}

    @torch.inference_mode()
    def verify(self, info):
        rng = np.random.default_rng(427)
        message = rng.integers(0, 2, size=(8, len(info)), dtype=np.int8)
        source = np.zeros((len(message), self.decoder.n), dtype=np.int8)
        source[:, info] = message
        encoded = polar_encode(source)
        encoder = PolarEncoder(self.decoder.frozen_pos, self.decoder.n, device=self.device)
        bits = torch.as_tensor(message, dtype=torch.float32, device=self.device)
        torch.testing.assert_close(encoder(bits), torch.as_tensor(encoded, dtype=bits.dtype, device=self.device))
        llr = torch.as_tensor(12. * (1 - 2 * encoded), dtype=bits.dtype, device=self.device)
        torch.testing.assert_close(bp_snapshots(self.decoder, llr, self.iterations, self.frozen_prior)[-1],
                                   bits.bool())
        noise = rng.normal(size=encoded.shape)
        llr = torch.as_tensor(4. * (1 - 2 * encoded + noise), dtype=bits.dtype, device=self.device)
        snapshots = bp_snapshots(self.decoder, llr, self.iterations, self.frozen_prior)
        for index, count in enumerate(self.iterations):
            self.decoder.num_iter = count
            torch.testing.assert_close(snapshots[index], self.decoder(-llr).bool())

    @torch.inference_mode()
    def decode_batch(self, llrs, frozen, iterations, _snr):
        # 原实验 LLR 正数代表 0，正是 Sionna 内部 sweep 接受的方向。
        received = torch.as_tensor(np.ascontiguousarray(llrs, dtype=np.float32), device=self.device)
        if self.device == "cuda:0":
            size = len(received)
            if size not in self.graphs:
                graph = torch.cuda.CUDAGraph()
                fixed = received.clone()
                # 预热之后捕获整组 sweep，后续批次重放同一执行图。
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    expected = bp_snapshots(self.decoder, fixed, iterations, self.frozen_prior)
                torch.cuda.current_stream().wait_stream(stream)
                with torch.cuda.graph(graph):
                    output = bp_snapshots(self.decoder, fixed, iterations, self.frozen_prior)
                graph.replay()
                torch.testing.assert_close(output, expected)
                self.graphs[size] = graph, fixed, output
            graph, fixed, output = self.graphs[size]
            fixed.copy_(received)
            graph.replay()
        else:
            output = bp_snapshots(self.decoder, received, iterations, self.frozen_prior)
        words = np.zeros((len(iterations), len(llrs), len(frozen)), dtype=np.int8)
        words[:, :, ~frozen] = output.cpu().numpy()
        return words, np.zeros(words.shape[:2], dtype=bool)


def save_json(path, data):
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(data), encoding="utf-8")
    staging.replace(path)


def draw_length_results(rows, output):
    """从仿真记录或 CSV 重画码长对比，共用 SCL 的绘图样式。"""
    curves = {}
    for row in rows:
        wer = Fraction(int(row["block_errors"]), int(row["frames"]))
        key = (int(row["N"]), int(row["iterations"]))
        curves.setdefault(key, {})[float(row["ebn0_db"])] = (
            wer, float(row["BLER_CI95_upper"]), row["stop"])
    expected = {(n, count) for n in LENGTHS for count in ITERATIONS}
    if curves.keys() != expected or len({frozenset(points) for points in curves.values()}) != 1:
        return
    plot_lengths(curves, output=output, title="AWGN BP", panels=ITERATIONS, panel_label="Iterations")
    return curves


def draw_results(rows, output):
    curves = draw_length_results(rows, output)
    if curves is None:
        return
    scl = read_curves()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7), sharey=True, layout="constrained")
    for ax, n in zip(axes, LENGTHS):
        for points, label, marker in ((curves[n, ITERATIONS[-1]], "BP, 30 iterations", "D"),
                                      (scl[n, 2], "SCL, L = 2", "o"),
                                      (scl[n, 32], "SCL, L = 32", "s")):
            x = sorted(points)
            y = [float(points[snr][0]) or np.nan for snr in x]
            line, = ax.semilogy(x, y, marker=marker, mfc="none", label=label)
            for snr in x:
                wer, upper, stop = points[snr]
                if not wer:
                    ax.plot(snr, upper, marker="v", mfc="none", color=line.get_color())
                elif stop in ("user_stopped", "frame_cap"):
                    ax.plot(snr, float(wer), marker=marker, color=line.get_color())
        ax.set(title=f"N = {n}", xlabel="Eb/N0 (dB)", ylabel="Word error rate (WER)")
        ax.tick_params(labelleft=True)
        ax.grid(which="both", alpha=0.22)
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("AWGN Polar BP vs SCL | rate 1/2, no CRC\n"
                 "Filled markers: stopped before the 100-error target", fontsize=12)
    fig.savefig(output / "wer_bp_vs_scl.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw the WER-by-length figure from the saved AWGN BP CSV.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=200_000)
    parser.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS, default=LENGTHS)
    parser.add_argument("--snr", type=float, nargs="+")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.plot_only:
        with (args.out / "awgn_bp.csv").open(encoding="utf-8") as file:
            curves = draw_length_results(list(csv.DictReader(file)), args.out)
        if curves is None:
            parser.error("The saved CSV must contain matching SNR grids for all lengths and iterations.")
        print(f"Saved {args.out / 'wer_by_length.png'}")
        return
    if min(args.threads, args.max_frames) < 1:
        parser.error("--threads and --max-frames must be positive.")
    device = "cuda:0" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {"sionna": sionna_version, "torch": str(torch.__version__), "device": device,
                "iterations": list(ITERATIONS), "max_frames": args.max_frames,
                "target_errors": TARGET_ERRORS, "codes": {}}
    print(f"Sionna {sionna_version}, torch {torch.__version__}, device={device}", flush=True)
    rows = []
    for n in args.lengths:
        folder = SCL_OUTPUT if n == 2048 else SCL_OUTPUT / f"N{n}"
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        info = np.array(config["info_indices"])
        frozen = np.ones(n, dtype=bool)
        frozen[info] = False
        decoder = BatchedBP(frozen, ITERATIONS, device)
        decoder.verify(info)
        settings["codes"][n] = config
        point_args = argparse.Namespace(n=n, k=config["k"], lists=ITERATIONS, batch=config["batch"],
                                        seed=config["seed"], max_frames=args.max_frames,
                                        target_errors=TARGET_ERRORS)
        for snr in args.snr or config["snr"]:
            path = args.out / f".N{n}_{snr:g}dB.json"
            signature = {"info": config["info_indices"], "batch": config["batch"], "seed": config["seed"],
                         "snr": snr, "iterations": list(ITERATIONS), "sionna": sionna_version,
                         "torch": str(torch.__version__), "device": device}
            previous = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
            if previous and previous["settings"] != signature:
                raise ValueError(f"Incompatible point configuration: {path}")
            seed = int(np.random.SeedSequence([config["seed"], 0, np.float64(snr).view(np.uint64).item()])
                       .generate_state(1)[0])

            def save_progress(state):
                state["settings"] = signature
                save_json(path, state)
                frame = state["rows"][0]["frames"]
                if frame % 4096 == 0:
                    print(f"N={n}, {snr:g} dB | {frame} frames | "
                          f"errors={[r['block_errors'] for r in state['rows']]}", flush=True)

            start = perf_counter()
            point = simulate(point_args, "awgn", snr, info, seed, observe, None,
                             decode_lists=decoder.decode_batch, previous=previous, checkpoint=save_progress)
            print(f"N={n}, {snr:g} dB | {point[0]['frames']} frames | "
                  f"errors={[r['block_errors'] for r in point]} | {perf_counter()-start:.1f}s", flush=True)
            for row in point:
                row["iterations"] = row.pop("L")
            rows.extend(point)
            with (args.out / "awgn_bp.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        del decoder
    save_json(args.out / "config.json", settings)
    draw_results(rows, args.out)


if __name__ == "__main__":
    main()
