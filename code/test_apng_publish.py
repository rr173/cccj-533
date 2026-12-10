#!/usr/bin/env python3
"""Tests for the PyPNG APNG publishing entry (``apng_publish.py``).

Run directly:

    python3 test_apng_publish.py

The 512x512 / 123-frame size-and-pixel workload is gated behind
``APNG_PUBLISH_HEAVY=1`` because generation and acceptance take a few seconds.
"""

import io
import os
import random
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from fractions import Fraction

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE_DIR)

import apng_publish as ap  # noqa: E402
import apng_accept as aa  # noqa: E402
import png  # noqa: E402


SIG = ap.PNG_SIGNATURE


def chunk(typ, data, crc=None):
    if crc is None:
        crc = ap._crc32_chunk(typ, data)
    return struct.pack(">I", len(data)) + typ + data + struct.pack(">I", crc)


def ihdr(w=4, h=4, interlace=0, color_type=6, bit_depth=8):
    return chunk(ap.T_IHDR, struct.pack(
        ">IIBBBBB", w, h, bit_depth, color_type, 0, 0, interlace))


def rgba_image(w, h, pixel):
    return bytes(pixel) * (w * h)


def filtered_raw(rgba, w, h, filter_type=0):
    raw = bytearray()
    row_bytes = w * 4
    for y in range(h):
        raw.append(filter_type)
        raw.extend(rgba[y * row_bytes:(y + 1) * row_bytes])
    return bytes(raw)


def static_png(rgba, w=4, h=4, *, level=9, raw_override=None,
               ihdr_bytes=None):
    raw = raw_override if raw_override is not None else filtered_raw(rgba, w, h)
    payload = zlib.compress(raw, level)
    head = ihdr_bytes if ihdr_bytes is not None else ihdr(w, h)
    return SIG + head + chunk(ap.T_IDAT, payload) + chunk(ap.T_IEND, b"")


class SlowStream:
    """File-like stream returning at most *step* bytes per read."""

    def __init__(self, data, step=1):
        self.data = data
        self.i = 0
        self.step = step

    def read(self, n=-1):
        if n is None or n < 0:
            n = len(self.data) - self.i
        n = min(n, self.step)
        b = self.data[self.i:self.i + n]
        self.i += len(b)
        return b

    def seek(self, *args):
        raise OSError("stream is not seekable")


class TestPublisherBasic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="apub_test_")
        self.w = self.h = 8
        self.cover = rgba_image(self.w, self.h, (255, 255, 255, 255))
        self.f0 = rgba_image(self.w, self.h, (255, 0, 0, 255))
        self.f1 = rgba_image(self.w, self.h, (0, 0, 255, 255))
        patch = bytearray(self.f0)
        for y in range(2, 6):
            for x in range(2, 6):
                o = (y * self.w + x) * 4
                patch[o:o + 4] = bytes((0, 255, 0, 128))
        self.f2 = bytes(patch)
        self.cover_png = static_png(self.cover, self.w, self.h)
        self.frame_pngs = [
            static_png(self.f0, self.w, self.h),
            static_png(self.f1, self.w, self.h),
            static_png(self.f2, self.w, self.h),
            static_png(self.f2, self.w, self.h),
        ]
        self.delays = [Fraction(1, 10), Fraction(1, 3),
                       Fraction(2, 7), Fraction(5, 11)]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def publish(self, name="out.apng", **kwargs):
        out = os.path.join(self.tmp, name)
        specs = [(SlowStream(data, 1), delay)
                 for data, delay in zip(self.frame_pngs, self.delays)]
        result = ap.publish_apng(
            out, SlowStream(self.cover_png, 1), specs, loops=0, **kwargs)
        return out, result

    def test_exact_pixels_timing_cover_and_short_reads(self):
        out, result = self.publish()
        self.assertTrue(os.path.exists(out))
        self.assertEqual(result.frame_count, 4)
        self.assertEqual(result.size, os.path.getsize(out))

        pkg = aa.accept_apng(out, out,
                            package_dir=os.path.join(self.tmp, "pkg"))
        self.assertEqual(pkg.frame_count("reference"), 4)
        for i, expected in enumerate((self.f0, self.f1, self.f2, self.f2)):
            self.assertEqual(pkg.frame("reference", i).read_rgba(), expected)

        records = pkg.manifest["reference"]["frames"]
        got = [Fraction(r["delay_num"], r["delay_den"])
               if r["delay_den"] else Fraction(r["delay_num"], 100)
               for r in records]
        self.assertEqual(got, self.delays)
        self.assertEqual(pkg.manifest["reference"]["acTL"],
                         {"num_frames": 4, "num_plays": 0})
        self.assertEqual(pkg.default_image("reference").pixels, self.cover)

        # The static PNG reader used by old viewers sees the cover.
        _w, _h, rows, _info = png.Reader(filename=out).asRGBA8()
        self.assertEqual(b"".join(bytes(row) for row in rows), self.cover)

    def test_identical_frames_keep_independent_delay(self):
        img = rgba_image(4, 4, (9, 9, 9, 255))
        png_data = static_png(img, 4, 4)
        out = os.path.join(self.tmp, "same.apng")
        delays = [Fraction(5, 100), Fraction(5, 100), Fraction(5, 100)]
        ap.publish_apng(out, png_data,
                        [(png_data, d) for d in delays], loops=0)
        pkg = aa.accept_apng(out, out,
                            package_dir=os.path.join(self.tmp, "samepkg"))
        self.assertEqual(len(pkg.intervals), 3)
        self.assertEqual(
            [(iv.start, iv.end) for iv in pkg.intervals],
            [(Fraction(0), Fraction(1, 20)),
             (Fraction(1, 20), Fraction(1, 10)),
             (Fraction(1, 10), Fraction(3, 20))])

    def test_transparent_pixel_rgb_is_preserved(self):
        # Alpha is zero but RGB contains non-zero samples.  The first frame is
        # compared with the transparent APNG canvas on all four bytes.
        transparent_junk = bytes((255, 0, 0, 0)) * 16
        cover = static_png(rgba_image(4, 4, (1, 2, 3, 255)), 4, 4)
        frame = static_png(transparent_junk, 4, 4)
        out = os.path.join(self.tmp, "junk.apng")
        ap.publish_apng(out, cover, [(frame, Fraction(1, 10))], loop=0)
        pkg = aa.accept_apng(out, out,
                            package_dir=os.path.join(self.tmp, "junkpkg"))
        self.assertEqual(pkg.frame("reference", 0).read_rgba(),
                         transparent_junk)

    def test_call_conventions_and_builder(self):
        out1 = os.path.join(self.tmp, "positional.apng")
        r1 = ap.publish_apng(out1, self.cover_png,
                             [(self.frame_pngs[0], self.delays[0])], 1)
        self.assertEqual(r1.loops, 1)
        raw = open(out1, "rb").read()
        self.assertIn(struct.pack(">II", 1, 1), raw)  # acTL body

        builder = ap.ApngPublisher(os.path.join(self.tmp, "builder.apng"),
                                   self.cover_png, loops=2)
        builder.add_frame(self.frame_pngs[0], self.delays[0])
        r2 = builder.publish()
        self.assertEqual(r2.loops, 2)
        self.assertEqual(r2.frame_count, 1)

        r3 = ap.write_apng(os.path.join(self.tmp, "alias.apng"),
                           self.cover_png,
                           [ap.FrameSpec(self.frame_pngs[0],
                                         self.delays[0])],
                           loop_count=0)
        self.assertEqual(r3.frame_count, 1)


class TestCorruptionAndAtomicity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="apub_bad_")
        self.good_cover = static_png(rgba_image(4, 4, (255, 255, 255, 255)))
        self.good_frame = static_png(rgba_image(4, 4, (1, 2, 3, 255)))
        raw = filtered_raw(rgba_image(4, 4, (1, 2, 3, 255)), 4, 4)
        self.good_comp = zlib.compress(raw, 9)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def assertPublishCode(self, bad_cover=None, bad_frames=None,
                          code=None, target_kind="cover", frame_number=None):
        out = os.path.join(self.tmp, "failure.apng")
        frames = bad_frames if bad_frames is not None else [
            (self.good_frame, Fraction(1, 10))]
        cover = self.good_cover if bad_cover is None else bad_cover
        with self.assertRaises(ap.ApngPublishError) as cm:
            ap.publish_apng(out, cover, frames, loops=0)
        err = cm.exception
        self.assertEqual(err.code, code, (err.code, code, str(err)))
        if target_kind == "cover":
            self.assertIsNotNone(err.target)
            self.assertEqual(err.target.kind, "cover")
            self.assertEqual(err.frame_number, None)
        else:
            self.assertEqual(err.frame_number, frame_number)
            self.assertEqual(err.target.frame_number, frame_number)
        self.assertFalse(os.path.exists(out))
        return err

    def test_cover_error_matrix(self):
        cases = [
            ("empty", b"", ap.CODE_TRUNCATED),
            ("signature", b"NOTPNG!!" + b"\0" * 32, ap.CODE_SIGNATURE),
            ("chunk", SIG + struct.pack(">I", 13) + ap.T_IHDR + b"\1\2\3\4\5",
             ap.CODE_TRUNCATED),
            ("crc", SIG + struct.pack(">I", 13) + ap.T_IHDR
             + struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0)
             + struct.pack(">I", 0xDEADBEEF), ap.CODE_CRC),
            ("idat_order", SIG + ihdr()
             + chunk(ap.T_IDAT, self.good_comp[:3])
             + chunk(b"tEXt", b"comment\0x")
             + chunk(ap.T_IDAT, self.good_comp[3:])
             + chunk(ap.T_IEND, b""), ap.CODE_IDAT_ORDER),
            ("compressed", SIG + ihdr()
             + chunk(ap.T_IDAT, self.good_comp[:len(self.good_comp) // 2])
             + chunk(ap.T_IEND, b""), ap.CODE_COMPRESSED_STREAM),
            ("scanline", SIG + ihdr()
             + chunk(ap.T_IDAT, zlib.compress(b"\0" * 60, 9))
             + chunk(ap.T_IEND, b""), ap.CODE_PIXEL_DATA),
            ("filter", SIG + ihdr()
             + chunk(ap.T_IDAT, zlib.compress(
                 bytes([9] + [0] * 16) * 4, 9))
             + chunk(ap.T_IEND, b""), ap.CODE_INVALID_FILTER),
            ("missing_iend", SIG + ihdr() + chunk(ap.T_IDAT, self.good_comp),
             ap.CODE_MISSING_IEND),
            ("trailing", static_png(
                rgba_image(4, 4, (1, 2, 3, 255))) + b"AFTER_IEND",
             ap.CODE_TRAILING_BYTES),
        ]
        for label, bad, code in cases:
            with self.subTest(label=label):
                err = self.assertPublishCode(bad_cover=bad, code=code)
                self.assertIn(code, err.to_dict()["code"])
                self.assertTrue(err.to_dict()["message"])

    def test_last_frame_error_reports_frame_and_preserves_old_file(self):
        existing = os.path.join(self.tmp, "existing.apng")
        result = ap.publish_apng(
            existing, self.good_cover,
            [(self.good_frame, Fraction(1, 10))], loops=0)
        old_bytes = open(existing, "rb").read()
        old_stat = os.stat(existing)
        self.assertEqual(result.size, len(old_bytes))

        bad_last = static_png(
            rgba_image(4, 4, (1, 2, 3, 255)),
            raw_override=zlib.compress(b"\0" * 10, 9))
        frames = [
            (self.good_frame, Fraction(1, 10)),
            (bad_last, Fraction(2, 10)),
        ]
        with self.assertRaises(ap.ApngPublishError) as cm:
            ap.publish_apng(existing, self.good_cover, frames, loops=0)
        err = cm.exception
        self.assertEqual(err.code, ap.CODE_PIXEL_DATA)
        self.assertEqual(err.frame_number, 2)

        new_bytes = open(existing, "rb").read()
        new_stat = os.stat(existing)
        self.assertEqual(new_bytes, old_bytes)
        self.assertEqual(new_stat.st_ino, old_stat.st_ino)
        self.assertEqual(new_stat.st_mtime_ns, old_stat.st_mtime_ns)

        # First publication to a fresh path also leaves no path on last error.
        fresh = os.path.join(self.tmp, "fresh.apng")
        with self.assertRaises(ap.ApngPublishError):
            ap.publish_apng(fresh, self.good_cover, frames, loops=0)
        self.assertFalse(os.path.exists(fresh))

        # Same process remains usable.
        recovery = os.path.join(self.tmp, "recovery.apng")
        ok = ap.publish_apng(
            recovery, self.good_cover,
            [(self.good_frame, Fraction(1, 10)),
             (static_png(rgba_image(4, 4, (0, 0, 255, 255))),
              Fraction(1, 20))], loops=0)
        pkg = aa.accept_apng(recovery, recovery,
                            package_dir=os.path.join(self.tmp, "pkg"))
        self.assertEqual(pkg.frame_count("reference"), 2)
        self.assertEqual(os.path.getsize(recovery), ok.size)

        # A later good call atomically replaces the protected old file.
        ap.publish_apng(
            existing, self.good_cover,
            [(static_png(rgba_image(4, 4, (0, 255, 0, 255))),
              Fraction(1, 10))], loops=0)
        self.assertNotEqual(open(existing, "rb").read(), old_bytes)


@unittest.skipUnless(os.environ.get("APNG_PUBLISH_HEAVY"),
                     "set APNG_PUBLISH_HEAVY=1 for the 512x512 workload")
class TestWorkload512(unittest.TestCase):
    def test_three_scenes_123_frames_under_4_5_mib_exact(self):
        w = h = 512
        block = 32
        scenes = 3
        variants = 40
        corners = [(0, 0), (w - block, 0), (w - block, h - block), (0, h - block)]
        tmp = tempfile.mkdtemp(prefix="apub_heavy_")
        try:
            in_dir = os.path.join(tmp, "inputs")
            os.makedirs(in_dir)
            cover = bytes((23, 124, 201, 255)) * (w * h)
            cover_path = os.path.join(in_dir, "cover.png")
            with open(cover_path, "wb") as f:
                png.Writer(w, h, greyscale=False, alpha=True,
                           compression=6).write(
                    f, (bytes(cover[y * w * 4:(y + 1) * w * 4])
                        for y in range(h)))

            paths = [cover_path]
            expected_delays = []
            for scene in range(scenes):
                rng = random.Random(20261210 + scene * 1009)
                base = bytearray(w * h * 4)
                rgb = rng.randbytes(w * h * 3)
                for i in range(w * h):
                    o, q = i * 4, i * 3
                    base[o:o + 3] = rgb[q:q + 3]
                    base[o + 3] = 255
                base_path = os.path.join(in_dir, "base%d.png" % scene)
                with open(base_path, "wb") as f:
                    png.Writer(w, h, greyscale=False, alpha=True,
                               compression=6).write(
                        f, (bytes(base[y * w * 4:(y + 1) * w * 4])
                            for y in range(h)))
                paths.append(base_path)
                expected_delays.append(Fraction(10, 100))
                for k in range(variants):
                    frame = bytearray(base)
                    x, y = corners[k % 4]
                    block_rgb = rng.randbytes(block * block * 3)
                    for yy in range(block):
                        for xx in range(block):
                            i = yy * block + xx
                            o = ((y + yy) * w + x + xx) * 4
                            q = i * 3
                            frame[o:o + 3] = block_rgb[q:q + 3]
                            frame[o + 3] = 255
                    p = os.path.join(in_dir, "s%d_%02d.png" % (scene, k))
                    with open(p, "wb") as f:
                        png.Writer(w, h, greyscale=False, alpha=True,
                                   compression=6).write(
                            f, (bytes(frame[y * w * 4:(y + 1) * w * 4])
                                for y in range(h)))
                    paths.append(p)
                    expected_delays.append(Fraction((k % 5) + 1, 100))

            out = os.path.join(tmp, "film.apng")

            class SlowFile:
                def __init__(self, path):
                    self.f = open(path, "rb")

                def read(self, n=-1):
                    if n is None or n < 0:
                        return self.f.read()
                    return self.f.read(min(n, 4096))

                def close(self):
                    self.f.close()

            sources = [SlowFile(p) for p in paths]
            try:
                result = ap.publish_apng(
                    out, sources[0],
                    list(zip(sources[1:], expected_delays)), loops=0)
            finally:
                for s in sources:
                    s.close()

            size = os.path.getsize(out)
            self.assertLessEqual(size, int(4.5 * 1024 * 1024), size)
            self.assertEqual(result.frame_count, scenes * (1 + variants))

            pkg = aa.accept_apng(out, out,
                                package_dir=os.path.join(tmp, "pkg"))
            self.assertEqual(pkg.frame_count("reference"), 123)
            for i, path in enumerate(paths[1:]):
                _w, _h, expected = ap.decode_png_rgba8(path)
                self.assertEqual(pkg.frame("reference", i).read_rgba(),
                                 expected, i)
            got_delays = [
                Fraction(r["delay_num"], r["delay_den"])
                if r["delay_den"] else Fraction(r["delay_num"], 100)
                for r in pkg.manifest["reference"]["frames"]]
            self.assertEqual(got_delays, expected_delays)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
