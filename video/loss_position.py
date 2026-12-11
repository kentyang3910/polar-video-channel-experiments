"""Drop one Foreman P picture at frame 17 or 31 and compare the propagation."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from video_common import (DECODER, ROOT, decode_aligned, load_sequence, pooled_psnr,
                          save_csv, save_json, scores, write_stream)


def plot(rows, output):
    styles = (("clean", "Clean", "#333333"), ("early", "Drop frame 17", "#2166AC"),
              ("late", "Drop frame 31", "#C45612"))
    with plt.rc_context({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"],
                         "font.size": 9, "axes.linewidth": 0.8, "lines.linewidth": 0.9}):
        fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(7.16, 4.1),
                                         layout="constrained")
        for key, label, color in styles:
            group = [r for r in rows if r["case"] == key and 15 <= r["display_frame"] <= 33]
            frames = [r["display_frame"] for r in group]
            top.plot(frames, [r["original_y_psnr_db"] for r in group], color=color,
                     marker="o", markersize=2, label=label)
            bottom.plot(frames, [r["clean_y_mse"] for r in group], color=color,
                        marker="o", markersize=2)
        for ax in (top, bottom):
            ax.axvline(32, color="#777777", linestyle=":", linewidth=0.75)
            ax.grid(axis="y", color="#E4E4E4", linewidth=0.5)
            ax.set_axisbelow(True)
        top.text(32, 0.05, "IDR 32", transform=top.get_xaxis_transform(), ha="center",
                 color="#555555", bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        top.set_ylabel("Y-PSNR vs original (dB)")
        bottom.set_ylabel("Y-MSE vs clean HEVC")
        bottom.set_xlabel("Original display frame (zero-based)")
        bottom.set_xticks([15, 17, 20, 24, 28, 31, 32, 33])
        top.legend(loc="center", bbox_to_anchor=(0.61, 0.54), ncols=3,
                   frameon=True, fancybox=False, framealpha=1)
        fig.suptitle("Effect of one missing P picture in Foreman QCIF", fontsize=11)
        fig.savefig(output / "loss_position.png", dpi=600)
        plt.close(fig)


def run(output):
    source, meta, units = load_sequence(output, "foreman")
    with (source / "frame_map.csv").open(encoding="utf-8") as file:
        frame_map = list(csv.DictReader(file))
    result = output / "B_loss_position"
    result.mkdir(parents=True, exist_ok=True)
    clean, reference = source / "clean.yuv", source / "original.yuv"
    rows, summaries = [], []
    for case, lost in (("clean", None), ("early", 17), ("late", 31)):
        prefix = result / case
        if lost is None:
            aligned = clean
            mapping = [{"frame": i, "decoder_output": 1, "reconstruction": "decoder_output"}
                       for i in range(len(units))]
        else:
            assert frame_map[lost]["type"] == "P"
            stream = prefix.with_suffix(".hevc")
            offsets = write_stream(stream, units, {lost: None})
            aligned = prefix.with_suffix(".yuv")
            mapping, _ = decode_aligned(stream, offsets, meta, aligned)
        against_clean = scores(clean, aligned, meta, prefix)
        against_src = scores(reference, aligned, meta, prefix)
        affected = [i for i, metric in enumerate(against_clean) if metric["y_mse"] > 0]
        missing = [m["frame"] for m in mapping if not m["decoder_output"]]
        for frame, (record, info, src, dec) in enumerate(zip(mapping, frame_map, against_src,
                                                              against_clean, strict=True)):
            rows.append({"case": case, "removed_frame": lost, "display_frame": frame,
                         "frame_type": info["type"], "poc": info["poc"], "gop": info["gop"],
                         "decoder_output": record["decoder_output"],
                         "app_concealment": record["reconstruction"],
                         **{f"original_{k}": value for k, value in src.items()},
                         **{f"clean_{k}": value for k, value in dec.items()}})
        if lost is not None and (not affected or affected[0] < lost or any(i >= 32 for i in affected)):
            raise ValueError(f"Unexpected damage interval for frame {lost}: {affected}")
        summaries.append({"case": case, "removed_frame": lost, "affected_frames": len(affected),
                          "first_affected": min(affected, default=None),
                          "last_affected": max(affected, default=None),
                          "sustained_match_from": max(affected) + 1 if affected else None,
                          "return_to_clean_frame_intervals": max(affected) + 1 - min(affected)
                          if affected else None, "missing_display_ids": " ".join(map(str, missing)),
                          "y_psnr_db_pooled": pooled_psnr([p["y_mse"] for p in against_src]),
                          "y_ssim_mean": sum(p["y_ssim"] for p in against_src) / len(against_src)})
    save_csv(result / "loss_position.csv", rows)
    save_csv(result / "summary.csv", summaries)
    save_json(result / "config.json", {
        "sequence": "foreman", "frames": len(units), "fps": meta["fps"],
        "drop_vcl_at_zero_based_frames": [17, 31], "target_gop": [16, 31],
        "next_idr": 32, "ffmpeg": meta["ffmpeg"], "x265": meta["x265"],
        "decoder_options": DECODER, "alignment": "FFprobe packet byte positions mapped to original VCL IDs",
        "concealment": "Decoder output kept; missing display slots copy the previous output or start at neutral gray.",
        "internal_concealment": "Per-picture internal FFmpeg recovery cannot be classified from emitted frames.",
    })
    plot(rows, result)
    for row in summaries:
        print(row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    run(parser.parse_args().out.resolve())
