"""Run the paired drift-aware SC/SCL experiment on actual HEVC VCL payloads."""

import argparse
from binascii import crc_hqx
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from itertools import product
import json
import os
from pathlib import Path
import platform
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, thread_time_ns

import numba
import numpy as np

from ids_decoder import decode, exact_likelihood, transmit
from video_common import (COUNT, ROOT, SEQUENCES, decode_aligned, load_sequence, nal_type,
                          pooled_psnr, save_csv, save_json, scores, write_stream)

PROJECT = next(p for p in ROOT.parents if (p / "code" / "polar_scl").is_dir())
sys.path.insert(0, str(PROJECT / "code" / "polar_scl"))
from shared_experiment import bit_reverse_order, polar_encode


N, K, D = 512, 256, 8
P_S = 0.01
CANDIDATES = (0.001, 0.005, 0.01)
LISTS = (1, 8)
PILOT_SEEDS = (71001, 71002)
FORMAL_SEEDS = tuple(range(81001, 81021))
INFO_CONFIG = PROJECT / "code/polar_scl/result/awgn/N512/config.json"


def crc16(data):
    return crc_hqx(data, 0xFFFF).to_bytes(2, "big")


def encode(u):
    return polar_encode(u)[:, bit_reverse_order(u.shape[1])]


def verify(frozen):
    """Independent all-word enumeration at N=8, and an N=512 noiseless round trip."""
    rng = np.random.default_rng(543)
    words = np.array(list(product((0, 1), repeat=8)), dtype=np.uint8)
    codes = encode(words)
    channel = (2, 0.18, 0.13, 0.07)
    y, *_ = transmit(codes[155], rng.random(8), rng.random((8, 2)),
                     *channel[1:], channel[0])
    weights = np.array([exact_likelihood(x, y, *channel) for x in codes])
    for i in range(8):
        prefix, failed, measured = decode(y, np.zeros(8, dtype=bool), 1, *channel, i)
        matching = (words[:, :i] == prefix[:i]).all(axis=1)
        expected = [weights[matching & (words[:, i] == b)].sum() for b in (0, 1)]
        assert not failed
        np.testing.assert_allclose(measured, expected / np.sum(expected), rtol=1e-12)
    frozen8 = np.array([True, True, True, False, True, False, False, False])
    legal = ~(words[:, frozen8].any(axis=1))
    candidate, failed, _ = decode(y, frozen8, 16, *channel, -1)
    weight = weights[(words == candidate).all(axis=1)][0]
    assert not failed and np.isclose(weight, weights[legal].max(), rtol=1e-12, atol=0)
    u = np.zeros((4, N), dtype=np.uint8)
    u[:, ~frozen] = rng.integers(0, 2, (4, K), dtype=np.uint8)
    for sent, original in zip(encode(u), u, strict=True):
        for limit in LISTS:
            actual, failed, _ = decode(sent, frozen, limit, D, 0.0, 0.0, 0.0, -1)
            assert not failed
            np.testing.assert_array_equal(actual, original)
    assert crc16(b"123456789").hex() == "29b1"
    print("PASS: N=8 exhaustive SC weights and list ML; N=512 noiseless SC/SCL; CRC-16 check", flush=True)


def pack_video(units, frozen):
    chunks, fragments, targets = [], [], []
    reliable = {"parameter_set_bytes": 0, "other_non_vcl_bytes": 0, "start_code_bytes": 0,
                "fragment_index_bytes": 0, "nal_length_bytes": 0}
    for frame, nals in enumerate(units):
        nal, = [nal for nal in nals if nal_type(nal) < 32]
        prefix = 4 if nal.startswith(b"\x00\x00\x00\x01") else 3
        for other in nals:
            kind = nal_type(other)
            if 32 <= kind <= 34:
                reliable["parameter_set_bytes"] += len(other)
            elif kind >= 35:
                reliable["other_non_vcl_bytes"] += len(other)
        target = nal[prefix:]
        protected = target + crc16(target)
        targets.append((nal[:prefix], target))
        reliable["nal_length_bytes"] += 4
        reliable["start_code_bytes"] += prefix
        data = np.unpackbits(np.frombuffer(protected, dtype=np.uint8), bitorder="big")
        padded = np.pad(data, (0, (-len(data)) % K)).reshape(-1, K)
        for block, word in enumerate(padded):
            valid = min(K, len(data) - block * K)
            fragments.append((frame, block, valid))
            chunks.append(word)
            reliable["fragment_index_bytes"] += 4  # two uint16 values (frame, fragment)
    chunks = np.stack(chunks)
    u = np.zeros((len(chunks), N), dtype=np.uint8)
    u[:, ~frozen] = chunks
    return chunks, encode(u), fragments, targets, reliable


def run_case(output, mode, sequence, point, seed, frozen, representative=False):
    result = output / "A_ids_video"
    label = f"{sequence}_p{point:g}_seed{seed}"
    archive = result / "checkpoints" / mode / label
    archive.mkdir(parents=True, exist_ok=True)
    complete = archive / "complete.json"
    if complete.exists():
        return json.loads(complete.read_text(encoding="utf-8"))
    source, meta, units = load_sequence(output, sequence)
    messages, codewords, fragments, targets, reliable = pack_video(units, frozen)
    rng = np.random.default_rng(np.random.SeedSequence([seed, SEQUENCES.index(sequence),
                                                       round(point * 1_000_000)]))
    outputs = {limit: np.empty_like(messages) for limit in LISTS}
    blocks = []
    for index, (x, (frame, block, valid)) in enumerate(zip(codewords, fragments, strict=True)):
        y, insertions, deletions, substitutions = transmit(x, rng.random(N), rng.random((N, 2)),
                                                            point, point, P_S, D)
        # Alternate which decoder goes first. Both see the exact same received array.
        for limit in LISTS if index % 2 == 0 else LISTS[::-1]:
            wall = perf_counter_ns()
            cpu = thread_time_ns()
            u, failed, _ = decode(y, frozen, limit, D, point, point, P_S, -1)
            cpu = thread_time_ns() - cpu
            wall = perf_counter_ns() - wall
            decoded = outputs[limit][index] = u[~frozen]
            errors = decoded != messages[index]
            blocks.append({"sequence": sequence, "seed": seed, "p_i": point, "p_d": point,
                           "p_s": P_S, "L": limit, "frame": frame, "block": block,
                           "protected_bits": valid, "bit_errors": int(errors[:valid].sum()),
                           "k_bit_errors": int(errors.sum()), "block_error": int(errors.any()),
                           "decoder_failure": int(failed), "decoder_cpu_ns": cpu,
                           "decoder_wall_ns": wall, "received_bits": len(y),
                           "insertions": insertions, "deletions": deletions,
                           "substitutions": substitutions})
    frames, trials = [], []
    with TemporaryDirectory(dir=archive) as temp:
        temp = Path(temp)
        for limit in LISTS:
            received = [bytearray() for _ in range(COUNT)]
            for word, (frame, _, valid) in zip(outputs[limit], fragments, strict=True):
                received[frame].extend(np.packbits(word[:valid], bitorder="big").tobytes())
            replacements, reports = {}, []
            for frame, (decoded, (prefix, expected)) in enumerate(zip(received, targets, strict=True)):
                body = bytes(decoded[:-2])
                accepted = crc16(body) == decoded[-2:]
                replacements[frame] = prefix + body if accepted else None
                reports.append({"nal_bytes": len(expected), "crc_ok": int(accepted),
                                "nal_exact": int(accepted and body == expected)})
            if representative:
                streams = result / "representative"
                streams.mkdir(exist_ok=True)
                stream = streams / f"{label}_L{limit}.hevc"
            else:
                stream = temp / f"L{limit}.hevc"
            offsets = write_stream(stream, units, replacements)
            aligned = temp / f"L{limit}.yuv"
            mapping, _ = decode_aligned(stream, offsets, meta, aligned)
            distortion = scores(source / "original.yuv", aligned, meta, temp / f"L{limit}")
            internal_log = aligned.with_suffix(".decode.log").read_text(encoding="utf-8")
            if representative:
                stream.with_suffix(".decode.log").write_text(internal_log, encoding="utf-8")
            case_key = {"sequence": sequence, "p_i": point, "p_d": point, "p_s": P_S,
                        "seed": seed, "L": limit}
            for frame, (report, record, metric) in enumerate(zip(reports, mapping, distortion, strict=True)):
                frames.append({**case_key, "frame": frame, "poc": frame % 16,
                               "picture_type": "IDR" if frame % 16 == 0 else "P",
                               **report, "decoder_output": record["decoder_output"],
                               "application_output": record["reconstruction"], **metric})
            rows = [row for row in blocks if row["L"] == limit]
            nal_lost = COUNT - sum(row["crc_ok"] for row in reports)
            filled = COUNT - sum(row["decoder_output"] for row in mapping)
            trials.append({**case_key, "blocks": len(rows), "block_errors": sum(r["block_error"] for r in rows),
                           "protected_bits": sum(r["protected_bits"] for r in rows),
                           "bit_errors": sum(r["bit_errors"] for r in rows),
                           "nal_lost": nal_lost, "application_filled": filled, "frames": COUNT,
                           "y_mse": float(np.mean([m["y_mse"] for m in distortion])),
                           "y_psnr_db_pooled": pooled_psnr([m["y_mse"] for m in distortion]),
                           "y_ssim_mean": float(np.mean([m["y_ssim"] for m in distortion])),
                           "decode_cpu_ns": sum(r["decoder_cpu_ns"] for r in rows),
                           "decode_wall_ns": sum(r["decoder_wall_ns"] for r in rows),
                           "decoder_logged_warning": int(bool(internal_log.strip())), **reliable})
    save_csv(archive / "blocks.csv", blocks)
    save_csv(archive / "frames.csv", frames)
    staging = complete.with_suffix(".tmp")
    save_json(staging, trials)
    staging.replace(complete)
    return trials


def collect(output, mode, jobs, frozen, workers):
    status = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_case, output, mode, sequence, point, seed, frozen,
                               mode == "formal" and seed == FORMAL_SEEDS[0]): (sequence, point, seed)
                   for sequence, point, seed in jobs}
        for future in as_completed(futures):
            sequence, point, seed = key = futures[future]
            rows = status[key] = future.result()
            print(f"{mode} {len(status)}/{len(jobs)} {sequence} p={point:g} seed={seed} "
                  f"NAL lost SC/SCL: {rows[0]['nal_lost']}/{rows[1]['nal_lost']}", flush=True)
    all_trials = []
    folder = output / "A_ids_video"
    prefix = "" if mode == "formal" else "pilot_"
    for name in ("blocks", "frames"):
        with (folder / f"{prefix}{name}.csv").open("w", encoding="utf-8", newline="") as target:
            writer = None
            for sequence, point, seed in sorted(status):
                label = f"{sequence}_p{point:g}_seed{seed}"
                path = folder / "checkpoints" / mode / label / f"{name}.csv"
                with path.open(encoding="utf-8") as source:
                    reader = csv.DictReader(source)
                    if writer is None:
                        writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(reader)
    for key in sorted(status):
        all_trials.extend(status[key])
    save_csv(folder / f"{prefix}trials.csv", all_trials)
    return all_trials


def summarize(trials, points, output):
    # Child processes can load the JIT cache on their first decode. Omit the
    # first physical block of every trial from both timing averages only.
    folder = output / "A_ids_video"
    timing = {}
    with (folder / "blocks.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["frame"] == "0" and row["block"] == "0":
                continue
            key = (row["sequence"], float(row["p_i"]), int(row["L"]), int(row["seed"]))
            values = timing.setdefault(key, [0, 0, 0])
            values[0] += 1
            values[1] += int(row["decoder_cpu_ns"])
            values[2] += int(row["decoder_wall_ns"])
    rows = []
    for sequence, point in product(SEQUENCES, points):
        paired = [[row for row in trials if row["sequence"] == sequence and row["p_i"] == point
                   and row["L"] == limit] for limit in LISTS]
        assert [r["seed"] for r in paired[0]] == [r["seed"] for r in paired[1]] == list(FORMAL_SEEDS)
        rng = np.random.default_rng(918271)
        resampled = rng.integers(0, len(FORMAL_SEEDS), (10_000, len(FORMAL_SEEDS)))
        comparison = {}
        for metric in ("y_psnr_db_pooled", "y_ssim_mean", "nal_lost"):
            differences = np.array([b[metric] - a[metric] for a, b in zip(*paired, strict=True)])
            low, high = np.quantile(differences[resampled].mean(axis=1), [0.025, 0.975])
            comparison.update({f"paired_{metric}_delta": differences.mean(),
                               f"paired_{metric}_ci95_low": low, f"paired_{metric}_ci95_high": high})
        for trial_rows in paired:
            def total(key):
                return sum(r[key] for r in trial_rows)
            blocks, frames = total("blocks"), total("frames")
            measured = [timing[sequence, point, row["L"], row["seed"]] for row in trial_rows]
            timed_blocks, cpu_ns, wall_ns = map(sum, zip(*measured, strict=True))
            rows.append({"sequence": sequence, "p_i": point, "p_d": point, "p_s": P_S,
                         "L": trial_rows[0]["L"], "seeds": len(trial_rows), "blocks": blocks,
                         "block_errors": total("block_errors"), "bler": total("block_errors") / blocks,
                         "ber": total("bit_errors") / total("protected_bits"), "frames": frames,
                         "nal_lost": total("nal_lost"), "nal_loss_rate": total("nal_lost") / frames,
                         "application_filled": total("application_filled"),
                         "application_fill_rate": total("application_filled") / frames,
                         "y_psnr_db_pooled": pooled_psnr([r["y_mse"] for r in trial_rows]),
                         "y_ssim_mean": total("y_ssim_mean") / len(trial_rows),
                         "timed_blocks": timed_blocks, "ms_cpu_per_block": cpu_ns / timed_blocks / 1e6,
                         "ms_wall_per_block": wall_ns / timed_blocks / 1e6, **comparison})
    save_csv(folder / "summary.csv", rows)
    config_file = folder / "config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    config["decoder_timing"] = ("Single block per call; thread CPU and wall time measured around IDS decode only. "
                                "Order alternates per block. Summary timing excludes the first physical block "
                                "of every trial for both list sizes to account for possible JIT cache loading.")
    save_json(config_file, config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--summarize-only", action="store_true",
                        help="Recompute the formal summary from existing trial and block CSVs.")
    args = parser.parse_args()
    output = args.out.resolve()
    folder = output / "A_ids_video"
    config_file = folder / "config.json"
    if args.summarize_only:
        points = json.loads(config_file.read_text(encoding="utf-8"))["formal_points"]
        keys = ("p_i", "p_d", "p_s", "y_mse", "y_psnr_db_pooled", "y_ssim_mean")
        with (folder / "trials.csv").open(encoding="utf-8") as file:
            summary_rows = [{k: v if k == "sequence" else float(v) if k in keys else int(v)
                             for k, v in row.items()} for row in csv.DictReader(file)]
        summarize(summary_rows, points, output)
        return
    frozen = np.ones(N, dtype=bool)
    source_config = json.loads(INFO_CONFIG.read_text(encoding="utf-8"))
    frozen[source_config["info_indices"]] = False
    assert np.count_nonzero(~frozen) == K
    verify(frozen)
    if args.verify:
        return
    folder.mkdir(exist_ok=True)
    if config_file.exists():
        config = json.loads(config_file.read_text(encoding="utf-8"))
        points = config["formal_points"]
        if config["workers"] != args.workers:
            if any((folder / "checkpoints" / "formal").glob("*/complete.json")):
                parser.error("Resume with the same --workers value to preserve the timing conditions.")
            config["workers"] = args.workers
            save_json(config_file, config)
    else:
        jobs = list(product(SEQUENCES, CANDIDATES, PILOT_SEEDS))
        pilot = collect(output, "pilot", jobs, frozen, args.workers)
        rates = {point: float(np.mean([r["nal_lost"] / COUNT for r in pilot
                                      if r["p_i"] == point and r["L"] == 1])) for point in CANDIDATES}
        eligible = [p for p in CANDIDATES if 0 < rates[p] < 0.8]
        points = [eligible[0], eligible[-1]] if len(eligible) >= 2 else []
        config = {"n": N, "k": K, "rate": K / N, "drift_limit": D, "p_s": P_S,
                  "candidates": CANDIDATES, "pilot_seeds": PILOT_SEEDS, "pilot_mean_sc_loss": rates,
                  "selection_rule": "Lowest and highest candidate with 0 < mean pilot SC NAL loss < 80%.",
                  "formal_points": points, "formal_seeds": FORMAL_SEEDS, "lists": LISTS,
                  "bootstrap": {"seed": 918271, "resamples": 10000, "resampling_unit": "paired seed"},
                  "construction": source_config["construction"], "info_indices": source_config["info_indices"],
                  "wire_order": source_config["wire_order"], "workers": args.workers,
                  "hardware": {"processor": platform.processor(), "logical_cpus": os.cpu_count()},
                  "python": platform.python_version(), "numpy": np.__version__, "numba": numba.__version__,
                  "crc": "CRC-16/CCITT-FALSE per VCL NAL, including NAL header; excluded from list selection",
                  "fragmentation": "MSB-first, 256 bits per block; last block zero-padded. Annex B start codes, all non-VCL, block indices and NAL lengths travel reliably.",
                  "decoder_timing": "Single block per call, JIT verified before timing; thread CPU and wall time measured around IDS decode only. Order alternates per block.",
                  "internal_concealment": "Per-picture decoder-internal concealment cannot be identified conclusively. Only actual output and application fill are flagged."}
        save_json(config_file, config)
        print(f"Frozen formal working points {points}; pilot SC NAL losses {rates}", flush=True)
    if args.pilot_only:
        return
    if len(points) != 2:
        raise SystemExit("Pilot did not find two eligible working points. See pilot CSVs and config.json.")
    jobs = list(product(SEQUENCES, points, FORMAL_SEEDS))
    summarize(collect(output, "formal", jobs, frozen, args.workers), points, output)


if __name__ == "__main__":
    main()
