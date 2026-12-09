#!/usr/bin/env python3
"""
Tests for the PyPNG APNG acceptance entry (``apng_accept.py``).

Run directly:

    python3 test_apng_accept.py

or with pytest (the repository CI uses pytest).  The heavy 256-frame /
384x384 RSS check is gated behind ``APNG_RUN_HEAVY=1`` (it spawns
``apng_bench.py`` and takes ~15 s); the fast unit suite always runs.
"""

import io
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

import apng_accept as aa  # noqa: E402
import png  # noqa: E402

ASSET_DIR = os.path.join(CODE_DIR, "..", "asset")


# ---------------------------------------------------------------------------
# Tiny APNG writer / fault-injection kit
# ---------------------------------------------------------------------------

SIG = b"\x89PNG\r\n\x1a\n"


def chunk(typ, data, crc=None):
    if crc is None:
        crc = zlib.crc32(typ, 0) & 0xFFFFFFFF
        crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", crc)


def rgba_zlib(img, w, h, level=6, filters=None):
    raw = bytearray()
    rb = w * 4
    for y in range(h):
        raw.append(0 if filters is None else filters[y])
        raw.extend(img[y * rb:(y + 1) * rb])
    return zlib.compress(bytes(raw), level)


def solid(w, h, r, g, b, a):
    return bytes((r, g, b, a)) * (w * h)


def fctl_bytes(seq, w, h, x, y, dn, dd, dispose, blend):
    return chunk(b"fcTL", struct.pack(
        ">IIIIIHHBB", seq, w, h, x, y, dn, dd, dispose, blend))


def fdat_bytes(seq, payload):
    return chunk(b"fdAT", struct.pack(">I", seq) + payload)


def ihdr_bytes(w, h, bd=8, ct=6, interlace=0):
    return chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bd, ct, 0, 0,
                                      interlace))


def acTL_bytes(nf, np_=0):
    return chunk(b"acTL", struct.pack(">II", nf, np_))


def iend_bytes():
    return chunk(b"IEND", b"")


def write_apng(path, w, h, frames, layout="first", cover=None,
               ct=6, bd=8, palette=None, trns=None, nframes=None,
               split_idat=1, split_fdat=1, trailing=b"",
               actl_position="before_idat"):
    """Write a legal APNG.

    Each frame spec: dict(img=RGBA bytes of the rect, w, h, x, y, dn, dd,
    dispose, blend).  For layout='first' frames[0] is the full-canvas
    default image carried by IDAT and its fcTL has sequence 0.  For
    layout='cover' *cover* is the standalone IDAT default and every frame
    is fdAT-backed.
    """
    out = bytearray(SIG)
    out += ihdr_bytes(w, h, bd, ct)
    if palette is not None:
        out += chunk(b"PLTE", bytes(palette))
    if trns is not None:
        out += chunk(b"tRNS", bytes(trns))
    nf = nframes if nframes is not None else len(frames)
    actl = acTL_bytes(nf)

    def emit_idat(payload):
        step = max(1, (len(payload) + split_idat - 1) // split_idat)
        for i in range(0, len(payload), step):
            out.extend(chunk(b"IDAT", payload[i:i + step]))

    seq = 0
    if layout == "first":
        if actl_position == "before_idat":
            out += actl
        f0 = frames[0]
        out += fctl_bytes(0, f0["w"], f0["h"], f0["x"], f0["y"],
                          f0["dn"], f0["dd"], f0["dispose"], f0["blend"])
        seq = 1
        emit_idat(rgba_zlib(f0["img"], f0["w"], f0["h"]))
        if actl_position == "after_idat":
            out += actl
        for f in frames[1:]:
            out += fctl_bytes(seq, f["w"], f["h"], f["x"], f["y"],
                              f["dn"], f["dd"], f["dispose"], f["blend"])
            seq += 1
            pl = rgba_zlib(f["img"], f["w"], f["h"])
            step = max(1, (len(pl) + split_fdat - 1) // split_fdat)
            for i in range(0, len(pl), step):
                out += fdat_bytes(seq, pl[i:i + step])
                seq += 1
    else:
        out += actl
        cov = cover if cover is not None else frames[0]["img"]
        emit_idat(rgba_zlib(cov, w, h))
        for f in frames:
            out += fctl_bytes(seq, f["w"], f["h"], f["x"], f["y"],
                              f["dn"], f["dd"], f["dispose"], f["blend"])
            seq += 1
            pl = rgba_zlib(f["img"], f["w"], f["h"])
            step = max(1, (len(pl) + split_fdat - 1) // split_fdat)
            for i in range(0, len(pl), step):
                out += fdat_bytes(seq, pl[i:i + step])
                seq += 1
    out += iend_bytes()
    out += trailing
    with open(path, "wb") as fh:
        fh.write(out)
    return bytes(out)


def frame_full(w, h, img, dn=10, dd=100, dispose=0, blend=0,
               x=0, y=0, fw=None, fh=None):
    return {"img": img, "w": fw or w, "h": fh or h, "x": x, "y": y,
            "dn": dn, "dd": dd, "dispose": dispose, "blend": blend}


class SlowStream:
    """File-like stream that returns at most *step* bytes per read and has
    no seek (models a short-reading, non-rereadable upload stream)."""

    def __init__(self, data, step=1):
        self.data = data
        self.i = 0
        self.step = step
        self.reads = 0

    def read(self, n=-1):
        self.reads += 1
        if n is None or n < 0:
            n = len(self.data) - self.i
        n = min(n, self.step)
        b = self.data[self.i:self.i + n]
        self.i += len(b)
        return b

    def seek(self, *a, **k):
        raise OSError("stream is not seekable")

    def tell(self):
        return self.i


def pair_paths(tmp, ref_bytes, cand_bytes, name="pair"):
    rp = os.path.join(tmp, name + "_ref.apng")
    cp = os.path.join(tmp, name + "_cand.apng")
    with open(rp, "wb") as f:
        f.write(ref_bytes)
    with open(cp, "wb") as f:
        f.write(cand_bytes)
    return rp, cp


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestStaticPngStillWorks(unittest.TestCase):
    def test_asset_static_png_readable_by_png_reader(self):
        p = os.path.join(ASSET_DIR, "basn0g08.png")
        self.assertTrue(os.path.exists(p))
        w, h, rows, info = png.Reader(filename=p).read()
        self.assertEqual((w, h), (32, 32))
        self.assertEqual(info["bitdepth"], 8)
        self.assertEqual(info["greyscale"], True)
        rows = list(rows)
        self.assertEqual(len(rows), h)
        self.assertEqual(len(rows[0]), w)

    def test_png_writer_roundtrip(self):
        buf = io.BytesIO()
        png.Writer(2, 2, greyscale=False, alpha=True).write(
            buf, [[255, 0, 0, 255, 0, 255, 0, 128] for _ in range(2)])
        buf.seek(0)
        w, h, rows, info = png.Reader(file=buf).asRGBA8()
        self.assertEqual((w, h), (2, 2))
        row0 = list(next(rows))
        self.assertEqual(row0[:4], [255, 0, 0, 255])
        self.assertEqual(row0[4:8], [0, 255, 0, 128])


class TestBasicAcceptance(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="apng_test_")
        self.W = self.H = 8
        red = solid(8, 8, 255, 0, 0, 255)
        blue = solid(4, 4, 0, 0, 255, 255)
        self.f0 = frame_full(8, 8, red, dn=10)
        self.f1 = frame_full(8, 8, blue, dn=20, x=2, y=2, fw=4, fh=4)
        self.ref = write_apng(
            os.path.join(self.tmp, "ref.apng"), 8, 8, [self.f0, self.f1],
            split_idat=3, split_fdat=2)
        green = solid(4, 4, 0, 255, 0, 255)
        self.cand = write_apng(
            os.path.join(self.tmp, "cand.apng"), 8, 8,
            [self.f0, frame_full(8, 8, green, dn=30, x=2, y=2, fw=4, fh=4)])

    def test_identical_pair_delivers_package_no_difference(self):
        pkg = aa.accept_apng(io.BytesIO(self.ref), io.BytesIO(self.ref),
                             package_dir=os.path.join(self.tmp, "pkg_same"))
        self.assertFalse(pkg.has_difference)
        self.assertIsNone(pkg.first_difference_at)
        self.assertEqual(pkg.frame_count("reference"), 2)
        self.assertEqual(pkg.frame_count("candidate"), 2)
        # Same timings -> boundaries 0, 1/10, 3/10 -> 2 intervals.
        self.assertEqual(len(pkg.intervals), 2)
        # Package is on disk and manifest is valid JSON.
        with open(pkg.manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertEqual(manifest["format"], aa.PACKAGE_FORMAT)
        self.assertTrue(os.path.exists(pkg.default_png_path("reference")))
        d = pkg.default_image("reference")
        self.assertEqual((d.width, d.height), (8, 8))
        self.assertEqual(d.pixels[:4], b"\xff\x00\x00\xff")
        # Every frame file is full-canvas RGBA8.
        for side in ("reference", "candidate"):
            for fv in pkg.frames(side):
                self.assertEqual(len(fv.read_rgba()), 8 * 8 * 4)

    def test_different_pair_reports_first_time_but_still_delivers(self):
        pkg = aa.accept_apng(io.BytesIO(self.ref), io.BytesIO(self.cand),
                             package_dir=os.path.join(self.tmp, "pkg_diff"))
        self.assertTrue(pkg.has_difference)
        self.assertEqual(pkg.first_difference_interval, 1)
        self.assertEqual(pkg.first_difference_at, __import__("fractions")
                         .Fraction(1, 10))
        self.assertAlmostEqual(pkg.first_difference_time, 0.1)
        # Interval 1 carries the blue vs green 4x4 patch difference.
        iv = pkg.intervals[1]
        self.assertTrue(iv.different)
        self.assertEqual(iv.diff_pixels, 16)
        rp, cp = iv.pair()
        self.assertEqual(rp[(4 * 8 + 4) * 4:(4 * 8 + 4) * 4 + 4],
                         b"\x00\x00\xff\xff")
        self.assertEqual(cp[(4 * 8 + 4) * 4:(4 * 8 + 4) * 4 + 4],
                         b"\x00\xff\x00\xff")
        # Interval 2: reference finished at 0.3s, candidate runs to 0.4s.
        iv2 = pkg.intervals[2]
        self.assertIsNone(iv2.reference_frame)
        self.assertIsNotNone(iv2.candidate_frame)
        self.assertTrue(iv2.different)
        self.assertIsNone(iv2.reference_pixels())
        self.assertIsNotNone(iv2.candidate_pixels())

    def test_streams_are_consumed_once_and_package_detached(self):
        r = io.BytesIO(self.ref)
        c = io.BytesIO(self.cand)
        pkg = aa.accept_apng(r, c,
                            package_dir=os.path.join(self.tmp, "pkg_detach"))
        r.close()
        c.close()
        # Package still fully readable from disk.
        self.assertTrue(pkg.intervals[0].reference_pixels() is not None)
        self.assertEqual(pkg.default_image("candidate").pixels[:4],
                         b"\xff\x00\x00\xff")

    def test_png_namespace_entry(self):
        pkg = png.accept_apng(io.BytesIO(self.ref), io.BytesIO(self.ref),
                             package_dir=os.path.join(self.tmp, "pkg_pngns"))
        self.assertIsInstance(pkg, aa.AcceptancePackage)


class TestTimelineSemantics(unittest.TestCase):
    def test_consecutive_identical_frames_keep_separate_intervals(self):
        tmp = tempfile.mkdtemp(prefix="apng_tl_")
        img = solid(4, 4, 10, 20, 30, 255)
        frames = [frame_full(4, 4, img, dn=5),
                  frame_full(4, 4, img, dn=5),
                  frame_full(4, 4, img, dn=5)]
        data = write_apng(os.path.join(tmp, "a.apng"), 4, 4, frames)
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                             package_dir=os.path.join(tmp, "pkg"))
        # boundaries 0, 5/100=1/20, 2/20=1/10, 3/20 -> 3 intervals even
        # though all pictures are identical.
        self.assertEqual([(iv.start, iv.end) for iv in pkg.intervals],
                         [(__import__("fractions").Fraction(0),
                           __import__("fractions").Fraction(1, 20)),
                          (__import__("fractions").Fraction(1, 20),
                           __import__("fractions").Fraction(1, 10)),
                          (__import__("fractions").Fraction(1, 10),
                           __import__("fractions").Fraction(3, 20))])
        self.assertFalse(pkg.has_difference)

    def test_zero_denominator_means_100_and_zero_duration_folds(self):
        tmp = tempfile.mkdtemp(prefix="apng_z_")
        red = solid(4, 4, 255, 0, 0, 255)
        blue = solid(4, 4, 0, 0, 255, 255)
        green_px = solid(1, 1, 0, 255, 0, 255)
        # dd=0 -> denominator treated as 100: dn=50 => 0.5s.
        f0 = frame_full(4, 4, red, dn=50, dd=0)
        # Zero-duration full blue frame mutates the canvas instantly.
        f1 = frame_full(4, 4, blue, dn=0, dd=100)
        # Positive green pixel patch at (0,0).
        f2 = frame_full(4, 4, green_px, dn=10, fw=1, fh=1)
        data = write_apng(os.path.join(tmp, "z.apng"), 4, 4, [f0, f1, f2])
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                            package_dir=os.path.join(tmp, "pkg"))
        # Positive segments: f0 [0, 1/2); f2 starts at 1/2 (f1 adds 0).
        self.assertEqual(len(pkg.intervals), 2)
        self.assertEqual(pkg.intervals[0].end,
                         __import__("fractions").Fraction(1, 2))
        p1 = pkg.intervals[1].reference_pixels()
        self.assertEqual(tuple(p1[0:4]), (0, 255, 0, 255))   # green patch
        self.assertEqual(tuple(p1[4:8]), (0, 0, 255, 255))   # blue remains
        # The transient zero-duration frame was still rendered to its file.
        f1_snapshot = pkg.frame("reference", 1).read_rgba()
        self.assertEqual(tuple(f1_snapshot[0:4]), (0, 0, 255, 255))

    def test_interleaved_switch_times_union(self):
        from fractions import Fraction
        tmp = tempfile.mkdtemp(prefix="apng_il_")
        W = H = 2
        base = solid(2, 2, 0, 0, 0, 255)
        # ref switches at 0.1 (f0 10cs) then 0.3 (f1 20cs);
        # cand switches at 0.1 then 0.25 (f1 15cs).
        rframes = [frame_full(2, 2, base, dn=10),
                   frame_full(2, 2, solid(2, 2, 255, 0, 0, 255), dn=20)]
        cframes = [frame_full(2, 2, base, dn=10),
                   frame_full(2, 2, solid(2, 2, 0, 255, 0, 255), dn=15)]
        rp, cp = pair_paths(tmp,
                            write_apng(os.path.join(tmp, "r.apng"), 2, 2,
                                       rframes),
                            write_apng(os.path.join(tmp, "c.apng"), 2, 2,
                                       cframes), "il")
        pkg = aa.accept_apng(rp, cp, package_dir=os.path.join(tmp, "pkg"))
        bounds = [tuple(b) for b in pkg.manifest["timeline"]["boundaries"]]
        self.assertEqual(bounds, [(0, 1), (1, 10), (1, 4), (3, 10)])
        # First difference at 0.1 (both switch to different colors).
        self.assertEqual(pkg.first_difference_at, Fraction(1, 10))


class TestLayoutCover(unittest.TestCase):
    def test_standalone_cover_not_animated_frame(self):
        tmp = tempfile.mkdtemp(prefix="apng_cover_")
        W = H = 4
        cover = solid(4, 4, 255, 255, 255, 255)
        fa = frame_full(4, 4, solid(4, 4, 10, 20, 30, 255), dn=10)
        fb = frame_full(4, 4, solid(2, 2, 255, 255, 0, 255), dn=10,
                        x=0, y=0, fw=2, fh=2)
        data = write_apng(os.path.join(tmp, "c.apng"), W, H, [fa, fb],
                          layout="cover", cover=cover)
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                             package_dir=os.path.join(tmp, "pkg"))
        info = pkg.manifest["reference"]
        self.assertEqual(info["frame_count"], 2)
        self.assertFalse(info["default_image"]["is_first_animation_frame"])
        self.assertEqual(pkg.default_image("reference").pixels[:4],
                         b"\xff\xff\xff\xff")
        # Animation starts from transparent canvas; frame 0 paints full.
        p0 = pkg.intervals[0].reference_pixels()
        self.assertEqual(tuple(p0[0:4]), (10, 20, 30, 255))
        # Cover PNG preview is a valid PNG readable by PyPNG.
        w, h, rows, _ = png.Reader(
            filename=pkg.default_png_path("reference")).read()
        self.assertEqual((w, h), (4, 4))


class TestBlendAndComparisonRules(unittest.TestCase):
    def test_over_pixel_round_half_up_exact(self):
        # Opaque blue backdrop + half-alpha red -> (128,0,127,255).
        self.assertEqual(
            aa.over_blend_pixel((0, 0, 255, 255), (255, 0, 0, 128)),
            (128, 0, 127, 255))
        # Transparent backdrop keeps source straight color/alpha.
        self.assertEqual(
            aa.over_blend_pixel((0, 0, 0, 0), (255, 0, 0, 128)),
            (255, 0, 0, 128))
        # Identical half-alpha layers accumulate alpha to 192.
        self.assertEqual(
            aa.over_blend_pixel((255, 0, 0, 128), (255, 0, 0, 128)),
            (255, 0, 0, 192))
        # Fully transparent source is a no-op.
        self.assertEqual(
            aa.over_blend_pixel((10, 20, 30, 7), (1, 2, 3, 0)),
            (10, 20, 30, 7))

    def test_transparent_rgb_differences_ignored(self):
        tmp = tempfile.mkdtemp(prefix="apng_cmp_")
        W = H = 2
        # Both frames fully transparent but with different junk RGB; the
        # canonical render yields transparent black anyway via SOURCE? Use
        # SOURCE with alpha 0 and arbitrary RGB: SOURCE copies it verbatim.
        junk1 = bytes([255, 0, 0, 0]) * 4
        junk2 = bytes([0, 0, 255, 0]) * 4
        f1 = frame_full(2, 2, junk1, dn=10)
        f2 = frame_full(2, 2, junk2, dn=10)
        r = write_apng(os.path.join(tmp, "r.apng"), 2, 2, [f1])
        c = write_apng(os.path.join(tmp, "c.apng"), 2, 2, [f2])
        pkg = aa.accept_apng(io.BytesIO(r), io.BytesIO(c),
                             package_dir=os.path.join(tmp, "pkg"))
        self.assertFalse(pkg.has_difference)
        self.assertEqual(pkg.intervals[0].diff_pixels, 0)

    def test_over_end_to_end_quantisation(self):
        tmp = tempfile.mkdtemp(prefix="apng_over_")
        W = H = 1
        blue = solid(1, 1, 0, 0, 255, 255)
        red_half = solid(1, 1, 255, 0, 0, 128)
        frames = [frame_full(1, 1, blue, dn=10, blend=aa.BLEND_SOURCE),
                  frame_full(1, 1, red_half, dn=10, blend=aa.BLEND_OVER)]
        data = write_apng(os.path.join(tmp, "o.apng"), 1, 1, frames)
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                             package_dir=os.path.join(tmp, "pkg"))
        p = pkg.intervals[1].reference_pixels()
        self.assertEqual(tuple(p[0:4]), (128, 0, 127, 255))


class TestDisposeOperations(unittest.TestCase):
    def test_background_disposal_clears_region(self):
        tmp = tempfile.mkdtemp(prefix="apng_bg_")
        W = H = 4
        f0 = frame_full(4, 4, solid(4, 4, 255, 0, 0, 255), dn=10,
                        dispose=aa.DISPOSE_BACKGROUND)
        f1 = frame_full(4, 4, solid(2, 2, 0, 0, 255, 255), dn=10,
                        x=1, y=1, fw=2, fh=2)
        data = write_apng(os.path.join(tmp, "bg.apng"), 4, 4, [f0, f1])
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                             package_dir=os.path.join(tmp, "pkg"))
        p = pkg.intervals[1].reference_pixels()
        self.assertEqual(tuple(p[0:4]), (0, 0, 0, 0))
        self.assertEqual(tuple(p[(1 * 4 + 1) * 4:(1 * 4 + 1) * 4 + 4]),
                         (0, 0, 255, 255))

    def test_previous_disposal_restores_prior_region(self):
        tmp = tempfile.mkdtemp(prefix="apng_prev_")
        W = H = 4
        f0 = frame_full(4, 4, solid(4, 4, 0, 255, 0, 255), dn=10,
                        dispose=aa.DISPOSE_NONE)
        f1 = frame_full(4, 4, solid(2, 2, 255, 0, 0, 255), dn=10,
                        x=1, y=1, fw=2, fh=2, dispose=aa.DISPOSE_PREVIOUS)
        f2 = frame_full(4, 4, solid(1, 1, 0, 0, 255, 255), dn=10,
                        x=0, y=0, fw=1, fh=1)
        data = write_apng(os.path.join(tmp, "p.apng"), 4, 4, [f0, f1, f2])
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                             package_dir=os.path.join(tmp, "pkg"))
        p2 = pkg.intervals[2].reference_pixels()
        self.assertEqual(tuple(p2[0:4]), (0, 0, 255, 255))
        self.assertEqual(tuple(p2[(1 * 4 + 1) * 4:(1 * 4 + 1) * 4 + 4]),
                         (0, 255, 0, 255))
        self.assertEqual(tuple(p2[(2 * 4 + 2) * 4:(2 * 4 + 2) * 4 + 4]),
                         (0, 255, 0, 255))

    def test_first_frame_previous_treated_as_background(self):
        tmp = tempfile.mkdtemp(prefix="apng_prev0_")
        W = H = 2
        # First fcTL PREVIOUS over transparent canvas -> behaves as clear;
        # frame paints opaque blue anyway (SOURCE full canvas), so just
        # ensure acceptance and correct pixels.
        f0 = frame_full(2, 2, solid(2, 2, 1, 2, 3, 255), dn=10,
                        dispose=aa.DISPOSE_PREVIOUS)
        data = write_apng(os.path.join(tmp, "p0.apng"), 2, 2, [f0])
        pkg = aa.accept_apng(io.BytesIO(data), io.BytesIO(data),
                             package_dir=os.path.join(tmp, "pkg"))
        self.assertFalse(pkg.has_difference)
        self.assertEqual(tuple(pkg.intervals[0].reference_pixels()[:4]),
                         (1, 2, 3, 255))


class TestIndexedColor(unittest.TestCase):
    def test_indexed8_with_trns(self):
        tmp = tempfile.mkdtemp(prefix="apng_idx_")
        W = H = 4
        palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]
        trns = [0, 128, 255, 255]
        idx0 = [0] * 16
        idx1 = [1] * 16

        def enc(indices, bd=8):
            raw = bytearray()
            for y in range(H):
                raw.append(0)
                row = indices[y * W:(y + 1) * W]
                if bd == 8:
                    raw += bytes(row)
                else:
                    packed = bytearray((W * bd + 7) // 8)
                    for x, i in enumerate(row):
                        bp = x * bd
                        packed[bp // 8] |= (i & ((1 << bd) - 1)) << (
                            8 - bd - (bp % 8))
                    raw += packed
            return zlib.compress(bytes(raw), 6)

        # Build manually because the kit's frame img is RGBA-oriented.
        out = bytearray(SIG)
        out += ihdr_bytes(W, H, 8, 3)
        out += chunk(b"PLTE", bytes(palette))
        out += chunk(b"tRNS", bytes(trns))
        out += acTL_bytes(2)
        out += fctl_bytes(0, W, H, 0, 0, 10, 100, 0, 0)
        out += chunk(b"IDAT", enc(idx0))
        out += fctl_bytes(1, W, H, 0, 0, 10, 100, 0, 0)
        out += fdat_bytes(2, enc(idx1))
        out += iend_bytes()
        p = os.path.join(tmp, "i.apng")
        with open(p, "wb") as f:
            f.write(out)
        pkg = aa.accept_apng(p, p, package_dir=os.path.join(tmp, "pkg"))
        self.assertEqual(tuple(pkg.default_image("reference").pixels[:4]),
                         (255, 0, 0, 0))
        f1 = pkg.frame("reference", 1).read_rgba()
        self.assertEqual(tuple(f1[:4]), (0, 255, 0, 128))

    def test_indexed4_without_trns(self):
        tmp = tempfile.mkdtemp(prefix="apng_idx4_")
        W = H = 4
        palette = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0]
        indices = [(x + y) % 4 for y in range(4) for x in range(4)]
        raw = bytearray()
        for y in range(H):
            raw.append(0)
            packed = bytearray((W * 4 + 7) // 8)
            for x in range(W):
                i = indices[y * W + x]
                bp = x * 4
                packed[bp // 8] |= (i & 0xF) << (8 - 4 - (bp % 8))
            raw += packed
        payload = zlib.compress(bytes(raw), 6)
        out = bytearray(SIG)
        out += ihdr_bytes(W, H, 4, 3)
        out += chunk(b"PLTE", bytes(palette))
        out += acTL_bytes(1)
        out += fctl_bytes(0, W, H, 0, 0, 10, 100, 0, 0)
        out += chunk(b"IDAT", payload)
        out += iend_bytes()
        p = os.path.join(tmp, "i4.apng")
        with open(p, "wb") as f:
            f.write(out)
        pkg = aa.accept_apng(p, p, package_dir=os.path.join(tmp, "pkg"))
        img = pkg.default_image("reference")
        self.assertEqual(tuple(img.pixels[0:4]), (255, 0, 0, 255))
        self.assertEqual(tuple(img.pixels[4:8]), (0, 255, 0, 255))


class TestShortReadStream(unittest.TestCase):
    def test_one_byte_reads_nonseekable(self):
        tmp = tempfile.mkdtemp(prefix="apng_slow_")
        img = solid(4, 4, 1, 2, 3, 255)
        data = write_apng(os.path.join(tmp, "a.apng"), 4, 4,
                          [frame_full(4, 4, img, dn=10)])
        pkg = aa.accept_apng(SlowStream(data, 1), SlowStream(data, 3),
                             package_dir=os.path.join(tmp, "pkg"))
        self.assertFalse(pkg.has_difference)
        self.assertEqual(pkg.intervals[0].reference_pixels()[:4],
                         b"\x01\x02\x03\xff")


class TestValidationMatrix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="apng_bad_")
        W = H = 8
        self.f0 = frame_full(8, 8, solid(8, 8, 255, 0, 0, 255), dn=10)
        self.f1 = frame_full(8, 8, solid(2, 2, 0, 0, 255, 255), dn=10,
                             x=2, y=2, fw=2, fh=2)
        self.good = write_apng(os.path.join(self.tmp, "good.apng"), 8, 8,
                                [self.f0, self.f1])

    def reject(self, bad, code, side="candidate"):
        oc = aa.run_acceptance(io.BytesIO(self.good), io.BytesIO(bad),
                              package_dir=os.path.join(
                                  self.tmp, "pkg_" + code + "_" + side))
        self.assertFalse(oc.ok, "expected rejection for %s" % code)
        codes = [(f.side, f.code) for f in oc.failures]
        self.assertIn((side, code), codes,
                      "expected (%s,%s) in %s" % (side, code, codes))
        return oc

    def test_empty_and_bad_signature(self):
        self.reject(b"", "truncated")
        self.reject(b"NOTPNG!!" + b"\0" * 32, "signature")
        self.reject(SIG[:5], "truncated")

    def test_chunk_truncation(self):
        self.reject(SIG + b"\x00\x00", "truncated")
        self.reject(SIG + struct.pack(">I", 13) + b"IHDR" + b"\1\2\3\4\5",
                    "truncated")

    def test_crc_error(self):
        bad = (SIG + chunk(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 6,
                                                0, 0, 0), crc=0xDEADBEEF)
               + acTL_bytes(2) + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
               + fdat_bytes(2, rgba_zlib(self.f1["img"], 2, 2))
               + iend_bytes())
        self.reject(bad, "crc")

    def test_actl_must_precede_idat(self):
        bad = (SIG + ihdr_bytes(8, 8)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + acTL_bytes(2)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
               + fdat_bytes(2, rgba_zlib(self.f1["img"], 2, 2))
               + iend_bytes())
        self.reject(bad, "actl_order")

    def test_sequence_errors(self):
        # First fcTL declares sequence 1 instead of 0.
        bad = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
               + fctl_bytes(1, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(2, 2, 2, 2, 2, 10, 100, 0, 0)
               + fdat_bytes(3, rgba_zlib(self.f1["img"], 2, 2))
               + iend_bytes())
        self.reject(bad, "sequence")
        # Duplicate fdAT sequence.
        dup = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
               + chunk(b"fdAT", struct.pack(">I", 1)
                       + rgba_zlib(self.f1["img"], 2, 2))
               + iend_bytes())
        self.reject(dup, "sequence")

    def test_frame_count_mismatch(self):
        bad = (SIG + ihdr_bytes(8, 8) + acTL_bytes(5)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
               + fdat_bytes(2, rgba_zlib(self.f1["img"], 2, 2))
               + iend_bytes())
        self.reject(bad, "frame_count")

    def test_rect_outside_canvas(self):
        bad = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 100, 2, 0, 0, 10, 100, 0, 0)
               + fdat_bytes(2, rgba_zlib(solid(100, 2, 0, 0, 255, 255),
                                          100, 2))
               + iend_bytes())
        self.reject(bad, "rect")

    def test_missing_iend_and_trailing(self):
        no_iend = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
                   + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
                   + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
                   + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
                   + fdat_bytes(2, rgba_zlib(self.f1["img"], 2, 2)))
        oc = self.reject(no_iend, "missing_iend")
        # A truncated tail also reports truncation.
        self.assertTrue(any(f.code == "truncated" for f in oc.failures))
        self.reject(self.good + b"AFTER_IEND", "trailing_bytes")

    def test_truncated_zlib_stream(self):
        pl = rgba_zlib(self.f1["img"], 2, 2)
        bad = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
               + fdat_bytes(2, pl[:len(pl) // 2]) + iend_bytes())
        self.reject(bad, "compressed_stream")

    def test_pixel_data_length_mismatch(self):
        # fcTL declares 4x4 but the encoded frame is 2x2.
        bad = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 4, 4, 0, 0, 10, 100, 0, 0)
               + fdat_bytes(2, rgba_zlib(self.f1["img"], 2, 2))
               + iend_bytes())
        self.reject(bad, "pixel_data")

    def test_missing_fdAT(self):
        bad = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + fctl_bytes(1, 2, 2, 2, 2, 10, 100, 0, 0)
               + iend_bytes())
        self.reject(bad, "frame_data")

    def test_interlace_rejected(self):
        bad = (SIG + ihdr_bytes(8, 8, interlace=1) + acTL_bytes(1)
               + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
               + chunk(b"IDAT", rgba_zlib(self.f0["img"], 8, 8))
               + iend_bytes())
        self.reject(bad, "interlace")


class TestBothSidesAndReuse(unittest.TestCase):
    def test_both_sides_fail_are_reported(self):
        tmp = tempfile.mkdtemp(prefix="apng_both_")
        bad_seq = (SIG + ihdr_bytes(8, 8) + acTL_bytes(2)
                   + fctl_bytes(9, 8, 8, 0, 0, 10, 100, 0, 0)
                   + chunk(b"IDAT", rgba_zlib(solid(8, 8, 1, 2, 3, 255),
                                              8, 8))
                   + iend_bytes())
        bad_no_iend = (SIG + ihdr_bytes(8, 8) + acTL_bytes(1)
                       + fctl_bytes(0, 8, 8, 0, 0, 10, 100, 0, 0)
                       + chunk(b"IDAT", rgba_zlib(solid(8, 8, 4, 5, 6, 255),
                                                  8, 8)))
        oc = aa.run_acceptance(io.BytesIO(bad_seq), io.BytesIO(bad_no_iend),
                              package_dir=os.path.join(tmp, "pkg"))
        self.assertFalse(oc.ok)
        sides = {f.side for f in oc.failures}
        self.assertIn("reference", sides)
        self.assertIn("candidate", sides)
        # No package object delivered.
        self.assertIsNone(oc.package)

    def test_process_reuses_after_failure(self):
        tmp = tempfile.mkdtemp(prefix="apng_reuse_")
        good = write_apng(os.path.join(tmp, "good.apng"), 2, 2,
                          [frame_full(2, 2, solid(2, 2, 9, 9, 9, 255),
                                      dn=10)])
        # First call fails on the reference side.
        oc1 = aa.run_acceptance(io.BytesIO(b"not a png"),
                                io.BytesIO(good),
                                package_dir=os.path.join(tmp, "p1"))
        self.assertFalse(oc1.ok)
        # Second call in the same process succeeds.
        pkg = aa.accept_apng(io.BytesIO(good), io.BytesIO(good),
                             package_dir=os.path.join(tmp, "p2"))
        self.assertFalse(pkg.has_difference)
        # Third call with a real file path also works.
        pkg2 = aa.accept_apng(
            os.path.join(tmp, "good.apng"), os.path.join(tmp, "good.apng"),
            package_dir=os.path.join(tmp, "p3"))
        self.assertFalse(pkg2.has_difference)


class TestCli(unittest.TestCase):
    def test_cli_success_and_failure(self):
        tmp = tempfile.mkdtemp(prefix="apng_cli_")
        img = solid(4, 4, 7, 8, 9, 255)
        good = write_apng(os.path.join(tmp, "a.apng"), 4, 4,
                          [frame_full(4, 4, img, dn=10)])
        bad = b"broken"
        script = os.path.join(CODE_DIR, "apng_accept.py")
        ok_dir = os.path.join(tmp, "okpkg")
        r = subprocess.run([sys.executable, script,
                            os.path.join(tmp, "a.apng"),
                            os.path.join(tmp, "a.apng"),
                            "--out", ok_dir, "--json"],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.exists(os.path.join(ok_dir, "manifest.json")))
        json.loads(r.stdout[r.stdout.index("{"):])

        bad_path = os.path.join(tmp, "bad.apng")
        with open(bad_path, "wb") as f:
            f.write(bad)
        r2 = subprocess.run([sys.executable, script, bad_path,
                             os.path.join(tmp, "a.apng"),
                             "--out", os.path.join(tmp, "badpkg")],
                            capture_output=True, text=True)
        self.assertEqual(r2.returncode, 2)
        self.assertIn("参考版", r2.stderr)
        # Failed run must not leave a deliverable manifest.
        self.assertFalse(os.path.exists(
            os.path.join(tmp, "badpkg", "manifest.json")))


@unittest.skipUnless(os.environ.get("APNG_RUN_HEAVY"),
                      "set APNG_RUN_HEAVY=1 to run the 256-frame RSS test")
class TestMemoryBudget256(unittest.TestCase):
    def test_256_frames_384_rss_under_96mib(self):
        tmp = tempfile.mkdtemp(prefix="apng_mem_")
        ref = os.path.join(tmp, "ref.apng")
        cand = os.path.join(tmp, "cand.apng")
        bench = os.path.join(CODE_DIR, "apng_bench.py")
        g = subprocess.run([sys.executable, bench, "gen",
                            "--ref", ref, "--cand", cand,
                            "--frames", "256", "--size", "384"],
                           capture_output=True, text=True)
        self.assertEqual(g.returncode, 0, g.stderr)
        c = subprocess.run([sys.executable, bench, "check",
                            "--ref", ref, "--cand", cand,
                            "--out", os.path.join(tmp, "pkg")],
                           capture_output=True, text=True, timeout=600)
        self.assertEqual(c.returncode, 0, c.stderr)
        report = json.loads(c.stdout[c.stdout.index("{"):])
        self.assertEqual(report["reference_frames"], 256)
        self.assertEqual(report["candidate_frames"], 256)
        self.assertLessEqual(report["peak_rss_kib"], 96 * 1024,
                             report)
        print("\nMEMORY REPORT:", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    unittest.main(verbosity=2)
