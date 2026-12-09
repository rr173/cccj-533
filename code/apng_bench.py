#!/usr/bin/env python3
"""
apng_bench.py -- workload generator and memory/playback checker for the
PyPNG APNG acceptance entry.

Two subcommands:

    python3 apng_bench.py gen  --ref R.apng --cand C.apng [--frames 256]
                                [--size 384] [--seed 20261209]

        Generates the scenario from the acceptance spec: both files share a
        high-detail full-canvas first frame (the default image / frame 0),
        followed by hundreds of local patches that are added, blended and
        removed at interleaving switch times on the two versions.

    python3 apng_bench.py check --ref R.apng --cand C.apng --out PKG_DIR

        Runs png.accept_apng, then plays the whole package to completion
        (every union interval pair and every side frame), and prints a JSON
        report including the process peak RSS (Linux ru_maxrss, KiB).

Input generation is deliberately a separate process: the 96 MiB limit
applies to the acceptance/playback process, not to generation.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import resource
import struct
import sys
import time
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import apng_accept as aa  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal strict APNG writer (layout: default image is frame 0)
# ---------------------------------------------------------------------------

def _chunk(typ: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(typ, 0) & 0xFFFFFFFF
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", crc)


def _zlib_rgba(img: bytes, w: int, h: int, level: int = 6) -> bytes:
    raw = bytearray()
    rb = w * 4
    for y in range(h):
        raw.append(0)
        raw.extend(img[y * rb:(y + 1) * rb])
    return zlib.compress(bytes(raw), level)


def _fctl(seq: int, w: int, h: int, x: int, y: int,
          dn: int, dd: int, dispose: int, blend: int) -> bytes:
    return _chunk(b"fcTL", struct.pack(
        ">IIIIIHHBB", seq, w, h, x, y, dn, dd, dispose, blend))


def _fdat(seq: int, payload: bytes) -> bytes:
    return _chunk(b"fdAT", struct.pack(">I", seq) + payload)


def _base_image(size: int, rng: random.Random) -> bytes:
    """High-detail deterministic full-canvas RGBA8 base."""
    s = size
    img = bytearray(s * s * 4)
    # A structured, high-frequency but deterministic "底图" with gradients
    # and a noise field; alpha is fully opaque.  No RNG consumption here so
    # the base is reproducible from (size).
    for y in range(s):
        for x in range(s):
            i = (y * s + x) * 4
            n = (x * 37 + y * 91 + ((x * y) & 255)) & 255
            img[i] = (x * 2 + (y // 2) + n) & 255
            img[i + 1] = (y * 2 + (x // 3) + ((n * 7) & 255)) & 255
            img[i + 2] = ((x ^ y) + n * 3) & 255
            img[i + 3] = 255
    return bytes(img)


def _patch(size: int, pw: int, ph: int, rng: random.Random,
           alpha: int = 255) -> bytes:
    """A small local patch with a simple high-contrast pattern."""
    base_r = rng.randrange(256)
    base_g = rng.randrange(256)
    base_b = rng.randrange(256)
    img = bytearray(pw * ph * 4)
    for y in range(ph):
        for x in range(pw):
            i = (y * pw + x) * 4
            checker = ((x // 6 + y // 6) & 1)
            img[i] = (base_r + (40 if checker else 0)) & 255
            img[i + 1] = (base_g + (40 if not checker else 0)) & 255
            img[i + 2] = (base_b + (80 if (x + y) % 12 < 2 else 0)) & 255
            img[i + 3] = alpha
    return bytes(img)


def generate(ref_path: str, cand_path: str, frames: int, size: int,
             seed: int) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(ref_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(cand_path)), exist_ok=True)

    def build(path: str, side: int, delay_mode: str) -> None:
        rng = random.Random(seed + side * 100003)
        out = bytearray(aa.PNG_SIGNATURE)
        out += _chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6,
                                           0, 0, 0))
        out += _chunk(b"acTL", struct.pack(">II", frames, 0))

        seq = 0
        # Frame 0: high-detail base, also the default IDAT image (layout A).
        base = _base_image(size, rng)
        out += _fctl(0, size, size, 0, 0, 10, 100,
                     aa.DISPOSE_NONE, aa.BLEND_SOURCE)
        seq = 1
        out += _chunk(b"IDAT", _zlib_rgba(base, size, size, 6))

        for k in range(1, frames):
            pw = rng.choice((24, 32, 40, 48, 56, 64))
            ph = rng.choice((24, 32, 40, 48, 56, 64))
            max_x = max(0, size - pw)
            max_y = max(0, size - ph)
            # Interleaving switch moments: the two sides use different
            # delay schedules and position mappings.
            if delay_mode == "ref":
                dn = 4 + (k % 5)          # 4..8 centiseconds
                x = (k * 53 + side * 17) % (max_x + 1)
                y = (k * 97 + side * 29) % (max_y + 1)
            else:
                dn = 5 + (k % 7)          # 5..11 centiseconds
                x = (k * 71 + side * 13 + 11) % (max_x + 1)
                y = (k * 113 + side * 31 + 7) % (max_y + 1)

            # Exercise OVER with partial alpha on some frames.
            blend = aa.BLEND_OVER if (k % 3 == 0) else aa.BLEND_SOURCE
            alpha = 200 if blend == aa.BLEND_OVER else 255
            patch = _patch(size, pw, ph, rng, alpha)

            # Add / remove / revert cycle: every 11th local frame disposes
            # its region to background after display ("撤去"), and every
            # 17th uses PREVIOUS disposal.
            if k % 17 == 0:
                dispose = aa.DISPOSE_PREVIOUS
            elif k % 11 == 0:
                dispose = aa.DISPOSE_BACKGROUND
            else:
                dispose = aa.DISPOSE_NONE

            out += _fctl(seq, pw, ph, x, y, dn, 100, dispose, blend)
            seq += 1
            out += _fdat(seq, _zlib_rgba(patch, pw, ph, 6))
            seq += 1

        out += _chunk(b"IEND", b"")
        with open(path, "wb") as f:
            f.write(out)
        print("generated %s: %d frames, %dx%d, %d bytes"
              % (path, frames, size, size, len(out)))

    build(ref_path, 0, "ref")
    build(cand_path, 1, "cand")


def check(ref_path: str, cand_path: str, out_dir: str) -> int:
    t0 = time.monotonic()
    pkg = aa.accept_apng(ref_path, cand_path, package_dir=out_dir)
    t_accept = time.monotonic() - t0

    # Play the complete package: every union interval pair and every frame
    # of both sides, streaming pixel buffers one at a time.
    intervals_played = 0
    pixels_seen = 0
    for iv, ref_px, cand_px in pkg.iter_playback():
        if ref_px is not None:
            pixels_seen += len(ref_px)
        if cand_px is not None:
            pixels_seen += len(cand_px)
        intervals_played += 1
    frames_read = 0
    for side in ("reference", "candidate"):
        cover = pkg.default_image(side)
        pixels_seen += len(cover.pixels)
        for fv in pkg.frames(side):
            buf = fv.read_rgba()
            pixels_seen += len(buf)
            frames_read += 1
    t_play = time.monotonic() - t0

    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report = {
        "ok": True,
        "package_root": pkg.root,
        "canvas": [pkg.width, pkg.height],
        "reference_frames": pkg.frame_count("reference"),
        "candidate_frames": pkg.frame_count("candidate"),
        "intervals": len(pkg.intervals),
        "intervals_played": intervals_played,
        "frames_read": frames_read,
        "pixels_bytes_streamed": pixels_seen,
        "has_difference": pkg.has_difference,
        "first_difference_seconds": pkg.first_difference_time,
        "first_difference_at": pkg.manifest["comparison"][
            "first_difference_at"],
        "accept_seconds": round(t_accept, 3),
        "total_seconds": round(t_play, 3),
        "peak_rss_kib": rss_kib,
        "peak_rss_mib": round(rss_kib / 1024.0, 2),
        "limit_mib": 96,
        "within_limit": rss_kib <= 96 * 1024,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["within_limit"] else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="apng_bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gen")
    g.add_argument("--ref", required=True)
    g.add_argument("--cand", required=True)
    g.add_argument("--frames", type=int, default=256)
    g.add_argument("--size", type=int, default=384)
    g.add_argument("--seed", type=int, default=20261209)

    c = sub.add_parser("check")
    c.add_argument("--ref", required=True)
    c.add_argument("--cand", required=True)
    c.add_argument("--out", required=True)

    args = p.parse_args(argv)
    if args.cmd == "gen":
        generate(args.ref, args.cand, args.frames, args.size, args.seed)
        return 0
    if args.cmd == "check":
        return check(args.ref, args.cand, args.out)
    return 2


if __name__ == "__main__":
    sys.exit(main())
