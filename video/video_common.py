"""Prepare the HEVC inputs, preserve original display IDs, and score Y quality."""

import argparse
import csv
from fractions import Fraction
import hashlib
import json
from math import inf, log10
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import numpy as np


ROOT = Path(__file__).resolve().parent
SEQUENCES = ("akiyo", "foreman")
COUNT = 64
XIPH = "https://media.xiph.org/video/derf/y4m/"
X265 = ("qp=32:keyint=16:min-keyint=16:scenecut=0:open-gop=0:bframes=0:"
        "ref=1:slices=1:repeat-headers=1:aud=1:pools=1:frame-threads=1")
DECODER = ["-threads", "1", "-ec", "guess_mvs+deblock+favor_inter"]
START_CODE = re.compile(rb"\x00\x00\x00?\x01")


def ff(program, args, *, cwd=None):
    binary = os.environ.get(program.upper(), program)
    return subprocess.run([binary, *map(str, args)], cwd=cwd, capture_output=True,
                          text=True, encoding="utf-8", errors="replace", check=True)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def probe(path, *show):
    return json.loads(ff("ffprobe", ["-v", "error", *DECODER, "-select_streams", "v:0",
                                     *show, "-of", "json", path]).stdout)


def nal_type(nal):
    prefix = 4 if nal.startswith(b"\x00\x00\x00\x01") else 3
    return (nal[prefix] >> 1) & 63


def access_units(stream):
    starts = [m.start() for m in START_CODE.finditer(stream)] + [len(stream)]
    units = []
    for start, end in zip(starts, starts[1:]):
        nal = stream[start:end]
        if nal_type(nal) == 35:
            units.append([])
        units[-1].append(nal)
    return units


def write_stream(path, units, replacements):
    """A replacement is one complete VCL NAL or None for a lost VCL."""
    offsets = {}
    with path.open("wb") as file:
        for frame, nals in enumerate(units):
            for nal in nals:
                if nal_type(nal) < 32:
                    nal = replacements.get(frame, nal)
                    if nal is None:
                        continue
                    offsets[frame] = file.tell()
                file.write(nal)
    return offsets


def read_yuv(path, width, height):
    stride = width * height * 3 // 2
    raw = np.fromfile(path, dtype=np.uint8)
    return raw.reshape(-1, stride)


def decode_aligned(stream, offsets, meta, out):
    """Use the VCL byte position carried by the decoder's input packet as frame ID."""
    with TemporaryDirectory(dir=out.parent) as temp:
        temp = Path(temp)
        log = out.with_suffix(".decode.log")
        records = {}
        raw = np.empty((0, meta["width"] * meta["height"] * 3 // 2), dtype=np.uint8)
        if offsets:
            packets = probe(stream, "-show_packets", "-show_entries", "packet=pos,size")["packets"]
            ordered = sorted((offset, frame) for frame, offset in offsets.items())
            packet_to_frame = {}
            index = 0
            for packet in packets:
                begin, size = int(packet["pos"]), int(packet["size"])
                while index < len(ordered) and ordered[index][0] < begin + size:
                    offset, frame = ordered[index]
                    if offset < begin or begin in packet_to_frame:
                        raise ValueError("Cannot uniquely map a VCL NAL to one FFmpeg packet")
                    packet_to_frame[begin] = frame
                    index += 1
            if index != len(ordered):
                raise ValueError("Some submitted VCL NALs were not found in FFmpeg packets")
            decoded_frames = probe(stream, "-show_frames", "-show_entries", "frame=pkt_pos").get("frames", [])
            result = ff("ffmpeg", ["-hide_banner", "-loglevel", "warning", "-y", *DECODER,
                                    "-i", stream, "-fps_mode", "passthrough",
                                    "-pix_fmt", "yuv420p", "-f", "rawvideo", temp / "decoded.yuv"])
            log.write_text(result.stderr, encoding="utf-8")
            raw = read_yuv(temp / "decoded.yuv", meta["width"], meta["height"])
            if len(decoded_frames) != len(raw):
                raise ValueError(f"FFprobe recorded {len(decoded_frames)} positions for {len(raw)} frames")
            for i, item in enumerate(decoded_frames):
                position = int(item["pkt_pos"])
                if position not in packet_to_frame or packet_to_frame[position] in records:
                    raise ValueError(f"Unknown or duplicate displayed packet position {position}")
                records[packet_to_frame[position]] = i
        else:
            log.write_text("No VCL NALs survived. No decoded frames.\n", encoding="utf-8")
        if list(records) != sorted(records):
            raise ValueError("Decoder reordered frames despite the no-B-frame configuration")
        size = raw.shape[1]
        previous = np.full(size, 128, dtype=np.uint8)
        aligned = []
        mapping = []
        for frame in range(COUNT):
            if frame in records:
                previous = raw[records[frame]]
                status = "decoder_output"
            else:
                status = "copy_previous" if aligned and records and frame > min(records) else "neutral_gray"
            aligned.append(previous)
            mapping.append({"frame": frame, "decoder_output": int(frame in records),
                            "reconstruction": status})
        aligned = np.stack(aligned)
        aligned.tofile(out)
        return mapping, aligned


def scores(reference, reconstruction, meta, prefix):
    """Run FFmpeg's filters and retain exact Y-MSE for the pooled PSNR."""
    width, height = meta["width"], meta["height"]
    with TemporaryDirectory(dir=prefix.parent) as temp:
        spec = ["-f", "rawvideo", "-pixel_format", "yuv420p", "-video_size", f"{width}x{height}",
                "-framerate", meta["fps"]]
        filtergraph = ("[0:v]split[a][b];[1:v]split[c][d];"
                       "[a][c]psnr=stats_file=psnr.log[p];[b][d]ssim=stats_file=ssim.log[s]")
        ff("ffmpeg", ["-v", "error", *spec, "-i", reconstruction, *spec, "-i", reference,
                      "-filter_complex_threads", "1", "-filter_complex", filtergraph,
                      "-map", "[p]", "-map", "[s]", "-f", "null", "-"], cwd=temp)
        psnr_log = (Path(temp) / "psnr.log").read_text()
        ssim_log = (Path(temp) / "ssim.log").read_text()
    pixels = width * height
    orig = read_yuv(reference, width, height)[:, :pixels].astype(np.int32)
    out = read_yuv(reconstruction, width, height)[:, :pixels].astype(np.int32)
    exact = np.square(orig - out).mean(axis=1)
    mse = [float(m) for m in re.findall(r"\bmse_y:([\d.]+)", psnr_log)]
    psnr = [float(m) for m in re.findall(r"\bpsnr_y:([\d.]+|inf)", psnr_log)]
    ssim = [float(m) for m in re.findall(r"\bY:([\d.]+)", ssim_log)]
    if len(mse) != COUNT or len(ssim) != COUNT or not np.allclose(exact, mse, atol=0.005001, rtol=0):
        raise ValueError("FFmpeg and exact per-frame luma MSE did not agree")
    return [{"y_mse": value, "y_psnr_db": p, "y_ssim": s}
            for value, p, s in zip(exact, psnr, ssim, strict=True)]


def pooled_psnr(mse):
    mean = float(np.mean(mse))
    return 10 * log10(255**2 / mean) if mean else inf


def prepare(output):
    shared = output / "shared"
    source = shared / "source"
    source.mkdir(parents=True, exist_ok=True)
    versions = {p: ff(p, ["-version"]).stdout.splitlines()[0] for p in ("ffmpeg", "ffprobe")}
    for name in SEQUENCES:
        folder = shared / name
        folder.mkdir(exist_ok=True)
        config = folder / "config.json"
        reference, stream = folder / "original.yuv", folder / "clean.hevc"
        if all(path.exists() for path in (config, reference, stream, folder / "clean.yuv")):
            print(f"Reusing {config}", flush=True)
            continue
        media = f"{name}_qcif.y4m"
        y4m = source / media
        if not y4m.exists():
            pending = y4m.with_suffix(".part")
            urlretrieve(XIPH + media, pending)
            pending.replace(y4m)
        original_meta = probe(y4m, "-show_streams")["streams"][0]
        width, height = (original_meta[k] for k in ("width", "height"))
        if (width, height, original_meta["pix_fmt"]) != (176, 144, "yuv420p"):
            raise ValueError(f"Unexpected source format for {media}")
        fps = original_meta["r_frame_rate"]
        ff("ffmpeg", ["-v", "error", "-y", "-i", y4m, "-frames:v", COUNT,
                      "-pix_fmt", "yuv420p", "-f", "rawvideo", reference])
        command = ["-hide_banner", "-y", "-i", y4m, "-frames:v", COUNT, "-an",
                   "-pix_fmt", "yuv420p", "-c:v", "libx265", "-x265-params", X265,
                   "-f", "hevc", stream]
        encode_log = folder / "encode.log"
        if not (stream.exists() and (encode_log.exists() or config.exists())):
            encode_log.write_text(ff("ffmpeg", command).stderr, encoding="utf-8")
        with y4m.open("rb") as file:
            source_hash = hashlib.file_digest(file, "sha256").hexdigest()
        prior = json.loads(config.read_text(encoding="utf-8")) if config.exists() else {}
        encoder = prior.get("x265")
        if encoder is None:
            encoder = next(line for line in encode_log.read_text(encoding="utf-8").splitlines()
                           if "HEVC encoder version" in line)
        if prior and prior["source_sha256"] != source_hash:
            raise ValueError(f"Source SHA-256 changed for {media}")
        meta = {**versions, "x265": encoder,
                "source": XIPH + media, "source_sha256": source_hash,
                "width": width, "height": height, "fps": fps, "frames": COUNT,
                "encode_command": ["ffmpeg", *(str(arg.relative_to(shared).as_posix())
                                                if isinstance(arg, Path) else str(arg) for arg in command)],
                "encode_working_directory": "shared", "decoder_flags": DECODER}
        units = access_units(stream.read_bytes())
        clean_vcl = [[nal_type(nal) for nal in nals if nal_type(nal) < 32] for nals in units]
        frame_info = probe(stream, "-show_frames", "-show_entries", "frame=pkt_pos,pict_type")["frames"]
        traces = ff("ffmpeg", ["-hide_banner", "-i", stream, "-c", "copy",
                                "-bsf:v", "trace_headers", "-f", "null", "-"]).stderr
        pocs = [int(p) for p in re.findall(r"\bslice_pic_order_cnt_lsb\s+[01]+\s+=\s+(\d+)", traces)]
        idrs = [i for i, nals in enumerate(clean_vcl) if nals in ([19], [20])]
        if (len(units) != COUNT or len(frame_info) != COUNT or any(len(nals) != 1 for nals in clean_vcl)
                or idrs != list(range(0, COUNT, 16)) or pocs != list(range(1, 16)) * 4
                or [f["pict_type"] for f in frame_info] != ["I", *["P"] * 15] * 4):
            raise ValueError(f"Unexpected slice, IDR, POC, or picture order for {name}: {idrs}, {pocs}")
        offsets = write_stream(folder / "clean.hevc", units, {})
        mapping, _ = decode_aligned(stream, offsets, meta, folder / "clean.yuv")
        if not all(row["decoder_output"] for row in mapping):
            raise ValueError(f"Clean {name} did not decode 64 frames")
        rate = Fraction(fps)
        rows = [{**row, "pts_seconds": str(i / rate), "gop": i // 16, "poc": i % 16,
                 "type": f["pict_type"], "vcl_type": clean_vcl[i][0], "vcl_offset": offsets[i],
                 "packet_position": f["pkt_pos"]}
                for i, (row, f) in enumerate(zip(mapping, frame_info, strict=True))]
        save_csv(folder / "frame_map.csv", rows)
        save_csv(folder / "compression.csv",
                 [{"frame": i, **s} for i, s in enumerate(scores(reference, folder / "clean.yuv", meta, folder / "clean"))])
        save_json(config, meta)
        print(f"{name}: {width} x {height}, {fps} fps, {COUNT} pictures, IDRs {idrs}", flush=True)


def load_sequence(output, name):
    folder = output / "shared" / name
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    units = access_units((folder / "clean.hevc").read_bytes())
    return folder, meta, units


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    prepare(parser.parse_args().out.resolve())
