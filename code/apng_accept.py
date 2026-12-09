"""
apng_accept.py -- APNG acceptance entry point for PyPNG.

This module provides :func:`accept_apng`, a strict, streaming, disk-backed
acceptance pipeline for two Animated PNG (APNG, PNG Third Edition semantics)
binary streams: a *reference* version and a *candidate* version.

The pipeline:

1. Walks every chunk of both streams with full framing and CRC checking.
   Upload streams may short-read and are never seeked or re-read.
2. Validates APNG structure (acTL/fcTL/fdAT ordering and shared sequence
   numbers, frame counts, rectangles, IEND and trailing bytes).
3. Decompresses and verifies every image datastream (default IDAT image and
   every frame's fdAT stream), reverses PNG filters and converts the supported
   pixel forms (RGBA8; indexed colour with 1/2/4/8-bit indices and optional
   tRNS) to full-canvas RGBA8.
4. Renders each animation from a transparent canvas using the PNG Third
   Edition APNG rules: ``SOURCE`` / ``OVER`` blending and the three dispose
   operations (NONE / BACKGROUND / PREVIOUS).  Colours are composited on
   linear sample values; after every blend each component is quantised to the
   nearest 8-bit value with halves rounded up.
5. Persists every rendered full-canvas frame and the standalone default image
   to a package directory on local disk, so the package is usable after the
   upload streams are gone.
6. Builds the union timeline of positive-duration switch moments of both
   versions (exact :class:`fractions.Fraction` times), compares the two
   pictures of every interval (fully transparent pixels' RGB is ignored),
   and records whether/when a difference first appears.

Any validation failure on either side raises :class:`ApngAcceptanceError`
carrying structured :class:`SideFailure` records (which side and why).  No
package or comparison result is delivered when either side is invalid.
A failed call leaves no package behind; the same process may immediately
accept further files (the module keeps no per-call global state).

The original :mod:`png` static-PNG reader is untouched and remains usable;
:mod:`png` re-exports :func:`accept_apng` when this module is importable.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import struct
import sys
import tempfile
import zlib
from bisect import bisect_right
from fractions import Fraction
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple


__all__ = [
    "accept_apng",
    "run_acceptance",
    "accept_streams",
    "compare_apng",
    "apng_acceptance",
    "ApngAcceptanceError",
    "AcceptanceOutcome",
    "AcceptancePackage",
    "load_package",
    "SideFailure",
    "RGBAImage",
    "IntervalView",
    "FrameView",
    "write_rgba_png",
    "over_blend_pixel",
    "main",
]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

# Chunk types.
T_IHDR = b"IHDR"
T_PLTE = b"PLTE"
T_tRNS = b"tRNS"
T_IDAT = b"IDAT"
T_IEND = b"IEND"
T_acTL = b"acTL"
T_fcTL = b"fcTL"
T_fdAT = b"fdAT"

# APNG control values (PNG Third Edition, 11.3.6).
DISPOSE_NONE = 0
DISPOSE_BACKGROUND = 1
DISPOSE_PREVIOUS = 2

BLEND_SOURCE = 0
BLEND_OVER = 1

DISPOSE_NAMES = {
    DISPOSE_NONE: "NONE",
    DISPOSE_BACKGROUND: "BACKGROUND",
    DISPOSE_PREVIOUS: "PREVIOUS",
}
BLEND_NAMES = {
    BLEND_SOURCE: "SOURCE",
    BLEND_OVER: "OVER",
}


# ---------------------------------------------------------------------------
# PNG scanline filter reversal (PNG clause 9.3)
#
# These are the same proven bytearray routines used by PyPNG's png.py
# (MIT licensed, Copyright David Jones and contributors); they are inlined
# here so the acceptance module is self-contained regardless of how it is
# imported.  Arithmetic is unsigned byte modulo 256.
# ---------------------------------------------------------------------------

def _undo_filter_sub(filter_unit, scanline, previous, result):
    ai = 0
    for i in range(filter_unit, len(result)):
        x = scanline[i]
        a = result[ai]
        result[i] = (x + a) & 0xff
        ai += 1


def _undo_filter_up(filter_unit, scanline, previous, result):
    for i in range(len(result)):
        x = scanline[i]
        b = previous[i]
        result[i] = (x + b) & 0xff


def _undo_filter_average(filter_unit, scanline, previous, result):
    ai = -filter_unit
    for i in range(len(result)):
        x = scanline[i]
        if ai < 0:
            a = 0
        else:
            a = result[ai]
        b = previous[i]
        result[i] = (x + ((a + b) >> 1)) & 0xff
        ai += 1


def _undo_filter_paeth(filter_unit, scanline, previous, result):
    ai = -filter_unit
    for i in range(len(result)):
        x = scanline[i]
        if ai < 0:
            a = c = 0
        else:
            a = result[ai]
            c = previous[ai]
        b = previous[i]
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        if pa <= pb and pa <= pc:
            pr = a
        elif pb <= pc:
            pr = b
        else:
            pr = c
        result[i] = (x + pr) & 0xff
        ai += 1


_FILTER_FUNCS = {
    1: _undo_filter_sub,
    2: _undo_filter_up,
    3: _undo_filter_average,
    4: _undo_filter_paeth,
}

SIDE_REFERENCE = "reference"
SIDE_CANDIDATE = "candidate"
SIDE_LABELS = {
    SIDE_REFERENCE: "参考版（reference）",
    SIDE_CANDIDATE: "候选版（candidate）",
    "both": "两版（both）",
}

PACKAGE_FORMAT = "pypng-apng-acceptance/1"


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

try:  # Integrate with PyPNG's exception hierarchy when png is available.
    import png as _png
    _AcceptanceErrorBase = _png.Error
except ImportError:  # pragma: no cover - standalone loading by path
    _AcceptanceErrorBase = Exception


class SideFailure:
    """A single validation failure attached to one input side."""

    __slots__ = ("side", "code", "reason", "offset", "chunk")

    def __init__(self, side: str, code: str, reason: str,
                 offset: Optional[int] = None,
                 chunk: Optional[bytes] = None):
        self.side = side
        self.code = code
        self.reason = reason
        self.offset = offset
        self.chunk = chunk.decode("ascii", "replace") if isinstance(
            chunk, (bytes, bytearray)) else chunk

    def to_dict(self) -> Dict[str, Any]:
        d = {"side": self.side, "code": self.code, "reason": self.reason}
        if self.offset is not None:
            d["offset"] = self.offset
        if self.chunk is not None:
            d["chunk"] = self.chunk
        return d

    def __repr__(self) -> str:
        return "SideFailure(%r, %r, %r)" % (self.side, self.code, self.reason)

    def __str__(self) -> str:
        return "[%s] %s: %s" % (
            SIDE_LABELS.get(self.side, self.side), self.code, self.reason)


class ApngAcceptanceError(_AcceptanceErrorBase):
    """Raised when one or both APNG inputs fail strict validation."""

    def __init__(self, message: str,
                 failures: Optional[Sequence[SideFailure]] = None):
        super().__init__(message)
        self.message = message
        self.failures: List[SideFailure] = list(failures or ())
        # Convenience aliases for callers/tests.
        self.errors = self.failures

    def __str__(self) -> str:
        base = super().__str__()
        if not self.failures:
            return base
        details = "\n".join("  %s" % f for f in self.failures)
        return "%s\n%s" % (base, details)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": "ApngAcceptanceError",
            "message": str(self),
            "failures": [f.to_dict() for f in self.failures],
        }


class AcceptanceOutcome:
    """Result of :func:`run_acceptance`; never raises for input faults."""

    def __init__(self, ok: bool,
                 package: Optional["AcceptancePackage"],
                 failures: Sequence[SideFailure]):
        self.ok = ok
        self.package = package
        self.failures = list(failures)
        self.errors = self.failures

    def raise_if_failed(self) -> "AcceptancePackage":
        if self.ok:
            assert self.package is not None
            return self.package
        msg = "APNG 验收失败：%d 个问题。" % len(self.failures)
        raise ApngAcceptanceError(msg, self.failures)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _round_half_up_positive(numerator: int, denominator: int) -> int:
    """Round ``numerator/denominator`` to the nearest integer, halves up.

    Both arguments are non-negative and ``denominator > 0``.
    """
    return (2 * numerator + denominator) // (2 * denominator)


def over_blend_pixel(dst: Tuple[int, int, int, int],
                     src: Tuple[int, int, int, int]
                     ) -> Tuple[int, int, int, int]:
    """Composite one straight-RGBA source pixel over a straight-RGBA
    destination canvas using linear sample values and round-half-up 8-bit
    quantisation after the blend.

    The 8-bit sample values are treated as linear-light fractions on the
    0..255 scale (the inputs in scope carry no gamma/colour-management
    chunks).  Porter-Duff source-over with accumulated alpha is evaluated
    exactly in integer arithmetic::

        a_out      = sa/255 + da/255 * (1 - sa/255)
        C_out      = (Cs*sa + Cd*da*(255-sa)/255) / (sa + da*(255-sa)/255)

    Every resulting component (including alpha) is quantised with
    round-half-up to 0..255.  Two fully transparent pixels yield
    ``(0, 0, 0, 0)``.
    """
    dr, dg, db, da = dst
    sr, sg, sb, sa = src

    if sa == 0:
        # Source contributes nothing; destination already quantised.
        return (dr, dg, db, da)
    if sa == 255:
        # Opaque source completely replaces the pixel (OVER == SOURCE here).
        return (sr, sg, sb, 255)

    a_num = sa * 255 + da * (255 - sa)          # alpha_out * 65025
    a_out = _round_half_up_positive(a_num, 255)
    if a_num == 0:
        return (0, 0, 0, 0)

    r = _round_half_up_positive(
        sr * sa * 255 + dr * da * (255 - sa), a_num)
    g = _round_half_up_positive(
        sg * sa * 255 + dg * da * (255 - sa), a_num)
    b = _round_half_up_positive(
        sb * sa * 255 + db * da * (255 - sa), a_num)
    return (min(255, r), min(255, g), min(255, b), min(255, a_out))


def write_rgba_png(path: str, width: int, height: int,
                   rgba: bytes, compress_level: int = 6) -> None:
    """Write a non-interlaced 8-bit RGBA PNG (filter 0 scanlines)."""
    if len(rgba) != width * height * 4:
        raise ValueError("rgba length does not match width*height*4")

    def chunk(ctype: bytes, data: bytes) -> bytes:
        out = struct.pack(">I", len(data)) + ctype + data
        crc = zlib.crc32(ctype, 0) & 0xFFFFFFFF
        crc = zlib.crc32(data, crc) & 0xFFFFFFFF
        return out + struct.pack(">I", crc)

    raw = bytearray()
    row_bytes = width * 4
    for y in range(height):
        raw.append(0)  # filter type None
        start = y * row_bytes
        raw.extend(rgba[start:start + row_bytes])

    with open(path, "wb") as f:
        f.write(PNG_SIGNATURE)
        f.write(chunk(T_IHDR, struct.pack(">IIBBBBB",
                                          width, height, 8, 6, 0, 0, 0)))
        f.write(chunk(T_IDAT, zlib.compress(bytes(raw), compress_level)))
        f.write(chunk(T_IEND, b""))


def _fraction_pair(fr: Fraction) -> List[int]:
    return [fr.numerator, fr.denominator]


def _fraction_from_pair(pair: Sequence[int]) -> Fraction:
    return Fraction(int(pair[0]), int(pair[1]))


# ---------------------------------------------------------------------------
# Streaming chunk reader (short-read tolerant, never seeks)
# ---------------------------------------------------------------------------

class _StreamTruncated(Exception):
    def __init__(self, expected: int, got: int, what: str = "bytes"):
        super().__init__("truncated %s: expected %d, got %d"
                         % (what, expected, got))
        self.expected = expected
        self.got = got


class _ChunkStream:
    """Read PNG chunks from a binary file-like object.

    ``read(n)`` loops until exactly *n* bytes arrive or EOF, so upload
    streams that perform short reads are handled.  The stream is never
    seeked and is never closed by this class (the caller owns it).
    """

    def __init__(self, stream: Any):
        self.f = stream
        self.bytes_read = 0
        self._leftover = bytearray()

    def _raw_read(self, n: int) -> bytes:
        """Return at most *n* bytes from the underlying stream."""
        if self._leftover:
            take = bytes(self._leftover[:n])
            del self._leftover[:len(take)]
            return take
        try:
            chunk = self.f.read(n)
        except TypeError:
            # Minimal stream implementing only read(): consume once and
            # buffer any excess so chunk framing stays intact.
            chunk = self.f.read()
            if chunk is None:
                return b""
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise TypeError(
                    "binary stream read() returned %r" % type(chunk))
            self._leftover.extend(chunk)
            take = bytes(self._leftover[:n])
            del self._leftover[:len(take)]
            return take
        if chunk is None:
            return b""
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError(
                "binary stream read() returned %r" % type(chunk))
        return bytes(chunk)

    def read_exact(self, n: int) -> bytes:
        if n < 0:
            raise ValueError("negative read")
        buf = bytearray()
        while len(buf) < n:
            chunk = self._raw_read(n - len(buf))
            if len(chunk) == 0:
                break
            buf.extend(chunk)
            self.bytes_read += len(chunk)
        if len(buf) < n:
            raise _StreamTruncated(n, len(buf))
        return bytes(buf)

    def read_one_byte(self) -> Optional[bytes]:
        b = self._raw_read(1)
        return b if b else None

    def read_chunk_header(self) -> Tuple[int, bytes]:
        head = self.read_exact(8)
        length, ctype = struct.unpack(">I4s", head)
        if not all(65 <= b <= 90 or 97 <= b <= 122 for b in ctype):
            # Invalid chunk type byte range; still return it so the caller
            # can report precisely.
            pass
        return length, ctype

    def read_chunk_body_crc(self, length: int) -> Tuple[bytes, bytes]:
        body = self.read_exact(length)
        crc = self.read_exact(4)
        return body, crc


def _as_binary_stream(source: Any) -> Tuple[Any, bool]:
    """Normalise an entry input to a binary file-like object.

    Returns ``(stream, owned)`` where *owned* streams (paths or byte buffers)
    are closed by the caller.  Caller-supplied streams are never closed.
    """
    if hasattr(source, "read"):
        return source, False
    if isinstance(source, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(source)), True
    if isinstance(source, (str, os.PathLike)):
        return open(os.fspath(source), "rb"), True
    raise TypeError(
        "accept_apng expects a binary file stream, bytes, or a path; "
        "got %r" % type(source))


# ---------------------------------------------------------------------------
# Pixel decoding: filtered PNG scanlines -> RGBA8
# ---------------------------------------------------------------------------

class _PixelError(Exception):
    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason


def _decompress_image_payload(payload: bytes, expected_len: int,
                              where: str) -> bytes:
    """Decompress one PNG/zlib image datastream and verify its end and size."""
    d = zlib.decompressobj()
    out = bytearray()
    try:
        # Feed in one go; per-frame payloads are bounded by the declared
        # rectangle in the supported formats.
        out.extend(d.decompress(payload))
        out.extend(d.flush())
    except zlib.error as exc:
        raise _PixelError(
            "compressed_stream",
            "%s 的压缩流解压失败（zlib 错误：%s）；压缩流可能被截断或损坏"
            % (where, exc))
    if not d.eof:
        raise _PixelError(
            "compressed_stream",
            "%s 的压缩流未正常结束：缺少 zlib 结束块或校验值（流被截断）"
            % where)
    if d.unused_data:
        raise _PixelError(
            "compressed_stream",
            "%s 的 zlib 流结束后仍有 %d 字节多余数据"
            % (where, len(d.unused_data)))
    if len(out) != expected_len:
        raise _PixelError(
            "pixel_data",
            "%s 解压后像素数据长度为 %d 字节，与声明尺寸/位深所需的 %d 字节"
            "（含每行过滤字节）不符" % (where, len(out), expected_len))
    return bytes(out)


def _unfilter_to_samples(raw: bytes, width: int, height: int,
                         color_type: int, bitdepth: int
                         ) -> bytearray:
    """Reverse PNG filters; return packed sample bytes (filter bytes removed)."""
    if color_type == 6:
        channels = 4
    elif color_type == 3:
        channels = 1
    else:  # pragma: no cover - validated earlier
        raise _PixelError("unsupported_format",
                          "不支持的颜色类型 %d" % color_type)

    row_bytes = (width * channels * bitdepth + 7) // 8
    filter_unit = max(1, (channels * bitdepth) // 8)

    samples = bytearray(height * row_bytes)
    prev: Optional[bytearray] = None
    src_off = 0
    dst_off = 0
    for _y in range(height):
        if src_off >= len(raw):
            raise _PixelError("pixel_data", "扫描行数据不足（缺少过滤类型字节）")
        ftype = raw[src_off]
        src_off += 1
        line_end = src_off + row_bytes
        if line_end > len(raw):
            raise _PixelError("pixel_data", "扫描行像素数据不足")
        line = bytearray(raw[src_off:line_end])
        src_off = line_end
        if ftype == 0:
            recon = line
        elif ftype in _FILTER_FUNCS:
            prev_line = prev if prev is not None else bytearray(row_bytes)
            recon = line
            _FILTER_FUNCS[ftype](filter_unit, recon, prev_line, recon)
        else:
            raise _PixelError(
                "filter", "遇到非法 PNG 过滤器类型 %d（每行首字节应为 0..4）"
                % ftype)
        samples[dst_off:dst_off + row_bytes] = recon
        dst_off += row_bytes
        prev = recon
    if src_off != len(raw):
        raise _PixelError("pixel_data", "解压数据末尾存在未消费字节")
    return samples


def _samples_to_rgba8(samples: bytes, width: int, height: int,
                     color_type: int, bitdepth: int,
                     palette: Optional[bytes],
                     trns: Optional[bytes]) -> bytearray:
    """Convert packed decoded samples to a full RGBA8 buffer."""
    n_pixels = width * height
    rgba = bytearray(n_pixels * 4)

    if color_type == 6:
        if bitdepth != 8:
            raise _PixelError("unsupported_format",
                              "RGBA 仅支持 8 位，实际 bit_depth=%d" % bitdepth)
        if len(samples) != n_pixels * 4:
            raise _PixelError("pixel_data", "RGBA 样本长度不符")
        rgba[:] = samples
        return rgba

    # Indexed colour.
    if not palette:
        raise _PixelError("palette", "索引色图像缺少 PLTE 调色板")
    entry_count = len(palette) // 3
    if len(palette) % 3 != 0 or entry_count == 0:
        raise _PixelError("palette", "PLTE 调色板长度非法：%d 字节" % len(palette))
    alpha_table = trns if trns is not None else b""
    if len(alpha_table) > entry_count:
        raise _PixelError("palette",
                          "tRNS 透明度表长度 %d 超过 PLTE 条目数 %d"
                          % (len(alpha_table), entry_count))
    mask = (1 << bitdepth) - 1

    for y in range(height):
        row_byte_offset = (y * width * bitdepth) // 8
        for x in range(width):
            px = y * width + x
            if bitdepth == 8:
                idx = samples[y * width + x]
            else:
                bit_index = x * bitdepth
                byte_index = row_byte_offset + bit_index // 8
                shift = 8 - bitdepth - (bit_index % 8)
                if byte_index >= len(samples):
                    raise _PixelError("pixel_data", "索引位读取越界")
                idx = (samples[byte_index] >> shift) & mask
            if idx >= entry_count:
                # PNG Third Edition mandates opaque-black recovery for
                # out-of-range indexes; for a strict acceptance gate such
                # data is a declaration/pixel mismatch and is rejected.
                raise _PixelError(
                    "palette",
                    "像素索引 %d 超出 PLTE 调色板条目数 %d" % (idx, entry_count))
            o = px * 4
            p = idx * 3
            rgba[o] = palette[p]
            rgba[o + 1] = palette[p + 1]
            rgba[o + 2] = palette[p + 2]
            rgba[o + 3] = (alpha_table[idx]
                           if idx < len(alpha_table) else 255)
    return rgba


def decode_image_to_rgba8(payload: bytes, width: int, height: int,
                          color_type: int, bitdepth: int,
                          palette: Optional[bytes], trns: Optional[bytes],
                          where: str) -> bytearray:
    expected = height * ((width * (4 if color_type == 6 else 1)
                          * bitdepth + 7) // 8 + 1)
    raw = _decompress_image_payload(payload, expected, where)
    samples = _unfilter_to_samples(raw, width, height, color_type, bitdepth)
    return _samples_to_rgba8(samples, width, height, color_type, bitdepth,
                             palette, trns)


# ---------------------------------------------------------------------------
# Rendering simulation
# ---------------------------------------------------------------------------

class _FrameRecord:
    __slots__ = ("ord", "seq", "x", "y", "w", "h",
                 "delay_num", "delay_den", "dispose", "blend",
                 "start", "end", "duration", "data_source", "file",
                 "payload_len")

    def __init__(self, ord_: int, ctl: Dict[str, int], data_source: str):
        self.ord = ord_
        self.seq = ctl["sequence_number"]
        self.x = ctl["x_offset"]
        self.y = ctl["y_offset"]
        self.w = ctl["width"]
        self.h = ctl["height"]
        self.delay_num = ctl["delay_num"]
        self.delay_den = ctl["delay_den"]
        self.dispose = ctl["dispose_op"]
        self.blend = ctl["blend_op"]
        if self.delay_den == 0:
            self.duration = Fraction(self.delay_num, 100)
        else:
            self.duration = Fraction(self.delay_num, self.delay_den)
        self.start = Fraction(0)
        self.end = Fraction(0)
        self.data_source = data_source  # 'idat' or 'fdat'
        self.file: Optional[str] = None
        self.payload_len = 0

    def timing_dict(self) -> Dict[str, Any]:
        return {
            "index": self.ord,
            "sequence": self.seq,
            "x_offset": self.x,
            "y_offset": self.y,
            "width": self.w,
            "height": self.h,
            "delay_num": self.delay_num,
            "delay_den": self.delay_den,
            "delay_seconds": float(self.duration),
            "start": _fraction_pair(self.start),
            "end": _fraction_pair(self.end),
            "duration": _fraction_pair(self.duration),
            "positive_duration": self.duration > 0,
            "dispose_op": self.dispose,
            "dispose_name": DISPOSE_NAMES.get(self.dispose, "UNKNOWN"),
            "blend_op": self.blend,
            "blend_name": BLEND_NAMES.get(self.blend, "UNKNOWN"),
            "data_source": self.data_source,
            "frame_rgba8": self.file,
            "compressed_payload_bytes": self.payload_len,
        }


def _copy_rect(dst: bytearray, dw: int, dh: int,
               x: int, y: int, w: int, h: int) -> bytearray:
    """Copy the canvas rectangle into a fresh RGBA buffer."""
    out = bytearray(w * h * 4)
    for row in range(h):
        src_off = ((y + row) * dw + x) * 4
        dst_off = row * w * 4
        out[dst_off:dst_off + w * 4] = dst[src_off:src_off + w * 4]
    return out


def _paste_rect(dst: bytearray, dw: int,
                x: int, y: int, w: int, h: int,
                src: bytes) -> None:
    for row in range(h):
        dst_off = ((y + row) * dw + x) * 4
        src_off = row * w * 4
        dst[dst_off:dst_off + w * 4] = src[src_off:src_off + w * 4]


def _clear_rect(canvas: bytearray, dw: int,
               x: int, y: int, w: int, h: int) -> None:
    zero = b"\x00" * (w * 4)
    for row in range(h):
        off = ((y + row) * dw + x) * 4
        canvas[off:off + w * 4] = zero


def composite_frame(canvas: bytearray, canvas_w: int, canvas_h: int,
                    x: int, y: int, fw: int, fh: int,
                    src: bytes, blend_op: int) -> None:
    """Composite a decoded frame image into the full-canvas RGBA buffer."""
    if blend_op == BLEND_SOURCE:
        _paste_rect(canvas, canvas_w, x, y, fw, fh, src)
        return

    # BLEND_OVER: linear-value source-over with round-half-up per blend.
    # Fast path: a fully transparent frame changes nothing.
    any_alpha = False
    for i in range(3, len(src), 4):
        if src[i]:
            any_alpha = True
            break
    if not any_alpha:
        return

    for row in range(fh):
        cy = y + row
        dst_base = (cy * canvas_w + x) * 4
        src_base = row * fw * 4
        for col in range(fw):
            so = src_base + col * 4
            do = dst_base + col * 4
            sa = src[so + 3]
            if sa == 0:
                continue
            if sa == 255:
                canvas[do] = src[so]
                canvas[do + 1] = src[so + 1]
                canvas[do + 2] = src[so + 2]
                canvas[do + 3] = 255
                continue
            dr = canvas[do]
            dg = canvas[do + 1]
            db = canvas[do + 2]
            da = canvas[do + 3]
            sr = src[so]
            sg = src[so + 1]
            sb = src[so + 2]

            a_num = sa * 255 + da * (255 - sa)
            a_out = _round_half_up_positive(a_num, 255)
            if a_num == 0:
                canvas[do:do + 4] = b"\x00\x00\x00\x00"
                continue
            r = _round_half_up_positive(
                sr * sa * 255 + dr * da * (255 - sa), a_num)
            g = _round_half_up_positive(
                sg * sa * 255 + dg * da * (255 - sa), a_num)
            b = _round_half_up_positive(
                sb * sa * 255 + db * da * (255 - sa), a_num)
            canvas[do] = 255 if r > 255 else r
            canvas[do + 1] = 255 if g > 255 else g
            canvas[do + 2] = 255 if b > 255 else b
            canvas[do + 3] = 255 if a_out > 255 else a_out


# ---------------------------------------------------------------------------
# Per-side strict parser / renderer
# ---------------------------------------------------------------------------

class SideBuild:
    def __init__(self, side: str, root: str):
        self.side = side
        self.root = root
        self.frames_dir = os.path.join(root, "frames")
        os.makedirs(self.frames_dir, exist_ok=True)
        self.failures: List[SideFailure] = []
        self.width: Optional[int] = None
        self.height: Optional[int] = None
        self.bitdepth: Optional[int] = None
        self.color_type: Optional[int] = None
        self.palette: Optional[bytes] = None
        self.trns: Optional[bytes] = None
        self.actl_frames: Optional[int] = None
        self.actl_plays: Optional[int] = None
        self.frames: List[_FrameRecord] = []
        self.default_path_raw = os.path.join(root, "default.rgba8")
        self.default_path_png = os.path.join(root, "default.png")
        self.default_decoded = False
        self.default_ok = False
        self.iend_seen = False
        self.trailing_bytes = 0
        self.chunks_walked = 0

    def fail(self, code: str, reason: str,
             offset: Optional[int] = None, chunk: Optional[bytes] = None
             ) -> None:
        self.failures.append(SideFailure(self.side, code, reason,
                                         offset=offset, chunk=chunk))

    @property
    def ok(self) -> bool:
        return not self.failures


def _parse_fctl(data: bytes) -> Dict[str, int]:
    if len(data) != 26:
        raise _PixelError("fctl_length",
                          "fcTL 块数据长度应为 26 字节，实际 %d 字节" % len(data))
    (seq, w, h, xo, yo, dn, dd,
     dispose, blend) = struct.unpack(">IIIIIHHBB", data)
    return {
        "sequence_number": seq, "width": w, "height": h,
        "x_offset": xo, "y_offset": yo,
        "delay_num": dn, "delay_den": dd,
        "dispose_op": dispose, "blend_op": blend,
    }


def decode_side(side: str, stream: Any, package_side_dir: str,
                write_default_png: bool = True) -> SideBuild:
    """Fully walk and validate one APNG stream, rendering frame files.

    Always walks to IEND (or EOF) and records every problem it can; it never
    raises for a format fault (unexpected environmental errors propagate).
    """
    build = SideBuild(side, package_side_dir)
    cs = _ChunkStream(stream)

    # --- signature -------------------------------------------------------
    try:
        sig = cs.read_exact(8)
    except _StreamTruncated as exc:
        build.fail("truncated",
                   "PNG 签名读取截断（需要 8 字节，实际 %d）：%s"
                   % (exc.got, "流在签名结束前终止"))
        return build
    if sig != PNG_SIGNATURE:
        build.fail("signature",
                   "PNG 签名不正确：得到 %s，期望 89 50 4E 47 0D 0A 1A 0A"
                   % sig.hex(" "))
        # No point framing further; but caller still validates the other
        # side.  We cannot reliably resync, so stop this side here.
        return build

    # Parser state.
    ihdr_seen = False
    actl_seen = False
    sequence_next = 0
    idat_seen = False
    idat_run_active = False
    idat_run_ended = False
    default_payload = bytearray()
    pre_idat_fctl: Optional[Dict[str, int]] = None
    pre_idat_record: Optional[_FrameRecord] = None
    current: Optional[_FrameRecord] = None
    current_payload = bytearray()
    canvas: Optional[bytearray] = None
    pending_dispose: Optional[Tuple[int, int, int, int, int,
                                  Optional[bytearray]]] = None
    # pending tuple: (dispose_op, x, y, w, h, backup_or_None)

    def apply_pending_disposal() -> None:
        nonlocal pending_dispose
        if pending_dispose is None or canvas is None:
            pending_dispose = None
            return
        op, x, y, w, h, backup = pending_dispose
        if op == DISPOSE_BACKGROUND:
            _clear_rect(canvas, build.width, x, y, w, h)
        elif op == DISPOSE_PREVIOUS and backup is not None:
            _paste_rect(canvas, build.width, x, y, w, h, bytes(backup))
        # DISPOSE_NONE: leave canvas as is.
        pending_dispose = None

    def render_record(rec: _FrameRecord, img: bytearray) -> None:
        """Apply previous disposal, render this frame, persist canvas."""
        nonlocal canvas, pending_dispose
        if canvas is None:
            canvas = bytearray(build.width * build.height * 4)
        apply_pending_disposal()

        backup: Optional[bytearray] = None
        if rec.dispose == DISPOSE_PREVIOUS:
            # First fcTL with PREVIOUS is equivalent to BACKGROUND because
            # the canvas starts fully transparent; the uniform save/restore
            # below already produces that result.
            backup = _copy_rect(canvas, build.width, build.height,
                                rec.x, rec.y, rec.w, rec.h)

        composite_frame(canvas, build.width, build.height,
                         rec.x, rec.y, rec.w, rec.h, bytes(img),
                         rec.blend)

        fname = "%04d.rgba8" % rec.ord
        fpath = os.path.join(build.frames_dir, fname)
        with open(fpath, "wb") as out:
            out.write(canvas)
        rec.file = os.path.join(os.path.basename(build.root),
                                "frames", fname)
        # Store repo-relative path later relative to package root; build.root
        # is <pkg>/<side>, so rec.file currently is "<side>/frames/f".
        pending_dispose = (rec.dispose, rec.x, rec.y, rec.w, rec.h, backup)

    def finalize_fdat_frame(rec: _FrameRecord, payload: bytearray) -> None:
        where = "第 %d 个动画帧（fcTL 序号 %d，矩形 %dx%d+%d+%d）" % (
            rec.ord + 1, rec.seq, rec.w, rec.h, rec.x, rec.y)
        try:
            img = decode_image_to_rgba8(
                bytes(payload), rec.w, rec.h,
                build.color_type or 6, build.bitdepth or 8,
                build.palette, build.trns, where)
        except _PixelError as exc:
            build.fail(exc.code, exc.reason, chunk=T_fdAT)
            return
        rec.payload_len = len(payload)
        try:
            render_record(rec, img)
        except Exception as exc:  # defensive: keep walking
            build.fail("render_error",
                       "%s 渲染失败：%s: %s" % (where, type(exc).__name__, exc),
                       chunk=T_fcTL)

    def finalize_default_idat() -> None:
        """Decode the IDAT run: either the standalone cover or frame 0."""
        nonlocal pre_idat_record
        payload = bytes(default_payload)
        if pre_idat_fctl is not None:
            rec = pre_idat_record
            assert rec is not None
            where = ("默认图/首帧（fcTL 序号 0，矩形 %dx%d）"
                     % (build.width, build.height))
            try:
                img = decode_image_to_rgba8(
                    payload, build.width, build.height,
                    build.color_type or 6, build.bitdepth or 8,
                    build.palette, build.trns, where)
            except _PixelError as exc:
                build.fail(exc.code, exc.reason, chunk=T_IDAT)
                build.default_ok = False
                return
            build.default_decoded = True
            build.default_ok = True
            rec.payload_len = len(payload)
            # Also keep the standalone default-image view.
            _write_default_outputs(build, img, write_default_png)
            try:
                render_record(rec, img)
            except Exception as exc:
                build.fail("render_error",
                           "首帧渲染失败：%s: %s" % (type(exc).__name__, exc))
        else:
            # Layout where the static image is NOT part of the animation:
            # IDAT is the independent cover only.  Animation starts from a
            # transparent canvas with the first post-IDAT fcTL frame.
            where = "独立默认图（IDAT，%dx%d）" % (build.width, build.height)
            try:
                img = decode_image_to_rgba8(
                    payload, build.width, build.height,
                    build.color_type or 6, build.bitdepth or 8,
                    build.palette, build.trns, where)
            except _PixelError as exc:
                build.fail(exc.code, exc.reason, chunk=T_IDAT)
                build.default_ok = False
                return
            build.default_decoded = True
            build.default_ok = True
            _write_default_outputs(build, img, write_default_png)

    def _write_default_outputs(build: SideBuild, img: bytearray,
                              write_png: bool) -> None:
        with open(build.default_path_raw, "wb") as out:
            out.write(img)
        if write_png:
            try:
                write_rgba_png(build.default_path_png,
                               build.width, build.height, bytes(img))
            except Exception as exc:
                build.fail("default_png",
                           "默认图 PNG 预览写出失败：%s" % exc)

    # --- chunk loop ------------------------------------------------------
    while True:
        try:
            length, ctype = cs.read_chunk_header()
        except _StreamTruncated as exc:
            build.fail(
                "truncated",
                "读取下一个块头时流被截断（需要 8 字节块头，实际得到 %d）；"
                "缺少完整的块结构或 IEND" % exc.got)
            break

        build.chunks_walked += 1
        type_name = ctype.decode("ascii", "replace")
        if build.chunks_walked == 1 and ctype != T_IHDR:
            build.fail("order",
                       "PNG 签名后的第一个块必须是 IHDR，实际第一个块为 %s"
                       % type_name, chunk=ctype)
        try:
            body, crc_bytes = cs.read_chunk_body_crc(length)
        except _StreamTruncated as exc:
            build.fail(
                "truncated",
                "块 %s 数据/CRC 截断：声明长度 %d，至少还需 %d 字节，"
                "实际只读到 %d" % (type_name, length,
                                  (length + 4) - exc.got, exc.got),
                chunk=ctype)
            break

        # CRC check (covers chunk type followed by data).
        crc_value = zlib.crc32(ctype, 0) & 0xFFFFFFFF
        crc_value = zlib.crc32(body, crc_value) & 0xFFFFFFFF
        expected_crc = struct.pack(">I", crc_value)
        if crc_bytes != expected_crc:
            got_crc = struct.unpack(">I", crc_bytes)[0]
            want_crc = struct.unpack(">I", expected_crc)[0]
            build.fail("crc",
                       "块 %s CRC 错误：记录 0x%08X，计算 0x%08X"
                       % (type_name, got_crc, want_crc),
                       offset=cs.bytes_read - length - 12, chunk=ctype)

        # The IDAT chain of the default image is consecutive.  As soon as a
        # non-IDAT chunk is fully framed, finalise that datastream BEFORE
        # dispatching the new chunk.  This also covers IEND directly after
        # IDAT (single-frame APNG where the default image is frame 0).
        if ctype != T_IDAT and idat_run_active:
            idat_run_active = False
            idat_run_ended = True
            try:
                finalize_default_idat()
            except Exception as exc:  # noqa: BLE001 - keep walking
                build.fail("decode_error",
                           "默认 IDAT 图像解码失败：%s: %s"
                           % (type(exc).__name__, exc))

        # Dispatch.  Every handler is guarded so one bad chunk does not
        # stop the walk to IEND.
        try:
            if ctype == T_IHDR:
                if ihdr_seen:
                    build.fail("order", "IHDR 块出现不止一次；IHDR 必须是第一个块")
                if len(body) != 13:
                    build.fail("chunk_length",
                               "IHDR 块长度应为 13 字节，实际 %d" % len(body),
                               chunk=ctype)
                else:
                    (w, h, bd, ct, comp, filt, inter) = struct.unpack(
                        ">IIBBBBB", body)
                    if w == 0 or h == 0:
                        build.fail("rect",
                                   "IHDR 画布尺寸非法：%dx%d（必须大于 0）"
                                   % (w, h), chunk=ctype)
                    build.width, build.height = w, h
                    build.bitdepth, build.color_type = bd, ct
                    if comp != 0:
                        build.fail("unsupported_format",
                                   "IHDR 压缩方法字段=%d，仅支持 0（deflate）"
                                   % comp, chunk=ctype)
                    if filt != 0:
                        build.fail("unsupported_format",
                                   "IHDR 滤波方法字段=%d，仅支持 0" % filt,
                                   chunk=ctype)
                    if inter != 0:
                        build.fail("interlace",
                                   "输入范围仅限非隔行 APNG，IHDR interlace=%d"
                                   % inter, chunk=ctype)
                    if not ((ct == 6 and bd == 8) or
                            (ct == 3 and bd in (1, 2, 4, 8))):
                        build.fail(
                            "unsupported_format",
                            "不支持的像素格式：color_type=%d bit_depth=%d；"
                            "验收范围为 RGBA8（color type 6, 8 位）与带或不带 "
                            "tRNS 的索引色（color type 3, 1/2/4/8 位）"
                            % (ct, bd), chunk=ctype)
                    ihdr_seen = True

            elif ctype == T_PLTE:
                if not ihdr_seen:
                    build.fail("order", "PLTE 出现在 IHDR 之前", chunk=ctype)
                if build.palette is not None:
                    build.fail("order", "PLTE 块出现不止一次", chunk=ctype)
                if len(body) == 0 or len(body) % 3 != 0:
                    build.fail("palette",
                               "PLTE 长度必须是 3 的正整数倍，实际 %d"
                               % len(body), chunk=ctype)
                elif build.bitdepth == 3 and False:  # pragma: no cover
                    pass
                else:
                    max_entries = 256
                    if build.color_type == 3 and build.bitdepth:
                        max_entries = min(256, 1 << build.bitdepth)
                    if len(body) // 3 > max_entries:
                        build.fail(
                            "palette",
                            "PLTE 条目数 %d 超过该位深允许的 %d"
                            % (len(body) // 3, max_entries), chunk=ctype)
                    build.palette = body

            elif ctype == T_tRNS:
                if build.trns is not None:
                    build.fail("order", "tRNS 块出现不止一次", chunk=ctype)
                if build.color_type == 3:
                    if build.palette is None:
                        build.fail("order", "tRNS 位于 PLTE 之前", chunk=ctype)
                    elif len(body) > len(build.palette) // 3:
                        build.fail(
                            "palette",
                            "tRNS 长度 %d 超过 PLTE 条目数 %d"
                            % (len(body), len(build.palette) // 3),
                            chunk=ctype)
                    build.trns = body
                elif build.color_type == 6:
                    build.fail("unsupported_format",
                               "RGBA（color type 6）不应携带 tRNS 块",
                               chunk=ctype)
                else:
                    # Greyscale/RGB tRNS is outside the declared scope; the
                    # strict gate rejects it rather than guessing.
                    build.fail("unsupported_format",
                               "当前验收范围不支持 color_type=%d 的 tRNS"
                               % (build.color_type), chunk=ctype)

            elif ctype == T_acTL:
                if actl_seen:
                    build.fail("order", "acTL 块出现不止一次", chunk=ctype)
                if idat_seen:
                    build.fail("actl_order",
                               "acTL 必须出现在第一个 IDAT 块之前", chunk=ctype)
                if len(body) != 8:
                    build.fail("chunk_length",
                               "acTL 块长度应为 8 字节，实际 %d" % len(body),
                               chunk=ctype)
                else:
                    nf, np_ = struct.unpack(">II", body)
                    build.actl_frames = nf
                    build.actl_plays = np_
                    if nf == 0:
                        build.fail("frame_count",
                                   "acTL.num_frames=0 非法（至少为 1）",
                                   chunk=ctype)
                    actl_seen = True

            elif ctype == T_fcTL:
                ctl = _parse_fctl(body)
                # Shared sequence-number ordering.
                seq = ctl["sequence_number"]
                if seq != sequence_next:
                    build.fail(
                        "sequence",
                        "动画块序号误序：fcTL 声明序号 %d，按文件顺序期望 %d；"
                        "fcTL 与 fdAT 共享从 0 开始的连续序号，不得缺号、"
                        "重复或乱序" % (seq, sequence_next), chunk=ctype)
                sequence_next += 1

                ord_ = len(build.frames)
                rec = _FrameRecord(ord_, ctl,
                                   "idat" if (not idat_seen and
                                              pre_idat_fctl is None)
                                   else "fdat")
                # Rectangle validation against the IHDR canvas.
                if build.width is None or build.height is None:
                    build.fail("order", "fcTL 出现在 IHDR 之前", chunk=ctype)
                else:
                    if ctl["width"] == 0 or ctl["height"] == 0:
                        build.fail("rect",
                                   "第 %d 帧 fcTL 宽/高必须大于 0" % (ord_ + 1),
                                   chunk=ctype)
                    if (ctl["x_offset"] + ctl["width"] > build.width or
                            ctl["y_offset"] + ctl["height"] > build.height):
                        build.fail(
                            "rect",
                            "第 %d 帧矩形 %dx%d+%d+%d 超出画布 %dx%d"
                            % (ord_ + 1, ctl["width"], ctl["height"],
                               ctl["x_offset"], ctl["y_offset"],
                               build.width, build.height), chunk=ctype)
                if ctl["dispose_op"] not in (0, 1, 2):
                    build.fail("rect",
                               "第 %d 帧 dispose_op=%d 非法（应为 0/1/2）"
                               % (ord_ + 1, ctl["dispose_op"]), chunk=ctype)
                if ctl["blend_op"] not in (0, 1):
                    build.fail("rect",
                               "第 %d 帧 blend_op=%d 非法（应为 0/1）"
                               % (ord_ + 1, ctl["blend_op"]), chunk=ctype)

                if not idat_seen:
                    # fcTL before the first IDAT: it controls the default
                    # image which is frame 0 (Table 3 layout).
                    if pre_idat_fctl is not None:
                        build.fail("order",
                                    "第一个 IDAT 之前出现了多个 fcTL；默认图只能"
                                    "对应一个首帧 fcTL", chunk=ctype)
                    if (ctl["x_offset"] != 0 or ctl["y_offset"] != 0 or
                            (build.width is not None and
                             (ctl["width"] != build.width or
                              ctl["height"] != build.height))):
                        build.fail(
                            "rect",
                            "对应默认图的首帧 fcTL 必须为 x=0,y=0 且宽高等于 "
                            "IHDR 画布（得到 %dx%d+%d+%d，画布 %sx%s）"
                            % (ctl["width"], ctl["height"],
                               ctl["x_offset"], ctl["y_offset"],
                               build.width, build.height), chunk=ctype)
                    pre_idat_fctl = ctl
                    pre_idat_record = rec
                    build.frames.append(rec)
                else:
                    # A new fdAT-backed frame begins; finalise previous one.
                    if current is not None:
                        finalize_fdat_frame(current, current_payload)
                        current = None
                        current_payload = bytearray()
                    # If the IDAT run was the standalone cover it was already
                    # finalised when the first post-IDAT chunk arrived.
                    current = rec
                    current_payload = bytearray()
                    build.frames.append(rec)

            elif ctype == T_fdAT:
                if len(body) < 4:
                    build.fail("sequence",
                               "fdAT 块长度 %d < 4（缺少 4 字节 sequence_number）"
                               % len(body), chunk=ctype)
                else:
                    fseq = struct.unpack(">I", body[:4])[0]
                    if fseq != sequence_next:
                        build.fail(
                            "sequence",
                            "动画块序号误序：fdAT 声明序号 %d，按文件顺序期望 %d；"
                            "fcTL 与 fdAT 共享从 0 开始的连续序号，不得缺号、"
                            "重复或乱序" % (fseq, sequence_next), chunk=ctype)
                    sequence_next += 1
                    if current is None:
                        build.fail("order",
                                   "fdAT 块没有对应的前置 fcTL 块（动画块误序）",
                                   chunk=ctype)
                    else:
                        current_payload.extend(body[4:])

            elif ctype == T_IDAT:
                if not ihdr_seen:
                    build.fail("order", "IDAT 出现在 IHDR 之前", chunk=ctype)
                if idat_run_ended:
                    build.fail("order",
                               "IDAT 块不连续：IDAT 链结束后又出现 IDAT；"
                               "同一图像的所有 IDAT 必须连续", chunk=ctype)
                if not idat_seen:
                    idat_seen = True
                    idat_run_active = True
                default_payload.extend(body)

            elif ctype == T_IEND:
                if len(body) != 0:
                    build.fail("chunk_length",
                               "IEND 块数据长度必须为 0，实际 %d" % len(body),
                               chunk=ctype)
                # Any bytes after the IEND chunk (including its CRC, already
                # consumed) are rejected.
                tail = cs.read_one_byte()
                if tail is not None:
                    n = 1
                    # Drain a little more for an accurate count (best effort).
                    while True:
                        b = cs.read_one_byte()
                        if b is None:
                            break
                        n += 1
                        if n > 65536:
                            break
                    build.trailing_bytes = n
                    build.fail("trailing_bytes",
                               "IEND 之后仍有字节（至少 %d 字节）；PNG 数据流"
                               "必须在 IEND 处结束" % n, chunk=ctype)
                build.iend_seen = True
                break

            else:
                # Unknown / ancillary chunk: CRC and framing already checked;
                # ignored per PNG rules.  Animation-adjacent ordering is
                # handled by the explicit chunk types above.
                pass

        except _PixelError as exc:
            build.fail(exc.code, exc.reason, chunk=ctype)
        except Exception as exc:  # noqa: BLE001 - keep validating to IEND
            build.fail("chunk_error",
                       "处理块 %s 时发生异常：%s: %s"
                       % (type_name, type(exc).__name__, exc), chunk=ctype)

    # --- end of stream ---------------------------------------------------
    if not build.iend_seen:
        build.fail("missing_iend",
                   "未找到 IEND 块：数据流在完整结束前终止（块截断或缺失 IEND）")

    # Finalise a trailing fdAT-backed frame.
    if current is not None:
        if not current_payload and current.data_source == "fdat":
            build.fail("frame_data",
                       "第 %d 帧（fcTL 序号 %d）缺少 fdAT 图像数据：每个非"
                       "IDAT 首帧的动画帧至少需要一个 fdAT 块"
                       % (current.ord + 1, current.seq))
        else:
            finalize_fdat_frame(current, current_payload)
        current = None

    # Structural cross-checks.
    if not actl_seen:
        build.fail("missing_actl",
                   "缺少 acTL 动画控制块：该文件不是 APNG 动画（验收入口要求"
                   "两份多帧 APNG；普通静态 PNG 请继续使用 png.Reader）")
    else:
        if build.actl_frames is not None and build.actl_frames != len(
                build.frames):
            build.fail(
                "frame_count",
                "acTL.num_frames=%d 与实际 fcTL 帧数 %d 不一致"
                % (build.actl_frames, len(build.frames)))
    if idat_seen and build.color_type == 3 and build.palette is None:
        build.fail("palette", "索引色图像在第一个 IDAT 之前缺少 PLTE 块")
    if not idat_seen:
        build.fail("missing_idat", "数据流中没有任何 IDAT 块（默认图缺失）")

    # Assign exact cumulative timing.
    total = Fraction(0)
    for rec in build.frames:
        rec.start = total
        rec.end = total + rec.duration
        total = rec.end
    build.total_duration = total

    return build


# ---------------------------------------------------------------------------
# Timeline union and comparison
# ---------------------------------------------------------------------------

class FrameView:
    """One rendered APNG frame (a full-canvas RGBA8 snapshot on disk)."""

    def __init__(self, package: "AcceptancePackage", side: str,
                 record: Dict[str, Any]):
        self._package = package
        self.side = side
        self.index = record["index"]
        self.start = _fraction_from_pair(record["start"])
        self.end = _fraction_from_pair(record["end"])
        self.duration = _fraction_from_pair(record["duration"])
        self.delay_num = record["delay_num"]
        self.delay_den = record["delay_den"]
        self.dispose_op = record["dispose_op"]
        self.blend_op = record["blend_op"]
        self.rect = (record["x_offset"], record["y_offset"],
                     record["width"], record["height"])
        self._relpath = record["frame_rgba8"]

    @property
    def path(self) -> str:
        return os.path.join(self._package.root, self._relpath)

    def read_rgba(self) -> bytes:
        with open(self.path, "rb") as f:
            return f.read()

    def __repr__(self) -> str:
        return "FrameView(%s #%d t=[%s,%s))" % (
            self.side, self.index, self.start, self.end)


class IntervalView:
    """One union-timeline acceptance interval with both side pictures."""

    def __init__(self, package: "AcceptancePackage", data: Dict[str, Any]):
        self._package = package
        self.index = data["index"]
        self.start = _fraction_from_pair(data["start"])
        self.end = _fraction_from_pair(data["end"])
        self.duration = _fraction_from_pair(data["duration"])
        self.reference_frame = data["reference"]["frame"]
        self.candidate_frame = data["candidate"]["frame"]
        self.different = data["different"]
        self.diff_pixels = data["diff_pixels"]
        self.first_diff_xy = tuple(data["first_diff_xy"]) \
            if data["first_diff_xy"] else None
        self._ref_path = data["reference"]["path"]
        self._cand_path = data["candidate"]["path"]

    def _load(self, rel: Optional[str]) -> Optional[bytes]:
        if rel is None:
            return None
        with open(os.path.join(self._package.root, rel), "rb") as f:
            return f.read()

    def reference_pixels(self) -> Optional[bytes]:
        """Full-canvas RGBA8 for the reference at this interval; None if the
        reference round has already finished (marked 无画面)."""
        return self._load(self._ref_path)

    def candidate_pixels(self) -> Optional[bytes]:
        return self._load(self._cand_path)

    def pair(self) -> Tuple[Optional[bytes], Optional[bytes]]:
        return self.reference_pixels(), self.candidate_pixels()

    def __repr__(self) -> str:
        return ("IntervalView(#%d [%s,%s) diff=%s pixels=%d)"
                % (self.index, self.start, self.end,
                   self.different, self.diff_pixels))


class RGBAImage:
    """A decoded full-canvas RGBA8 image held in memory (small helpers)."""

    def __init__(self, width: int, height: int, pixels: bytes):
        if len(pixels) != width * height * 4:
            raise ValueError("bad RGBA buffer size")
        self.width = width
        self.height = height
        self.pixels = pixels

    def save_png(self, path: str) -> None:
        write_rgba_png(path, self.width, self.height, self.pixels)

    def to_png_bytes(self) -> bytes:
        import io
        buf = io.BytesIO()
        # write_rgba_png writes to a path; use a temp-free inline encoder.
        raw = bytearray()
        rb = self.width * 4
        for y in range(self.height):
            raw.append(0)
            raw.extend(self.pixels[y * rb:(y + 1) * rb])

        def chunk(ctype: bytes, data: bytes) -> bytes:
            out = struct.pack(">I", len(data)) + ctype + data
            crc = zlib.crc32(ctype, 0) & 0xFFFFFFFF
            crc = zlib.crc32(data, crc) & 0xFFFFFFFF
            return out + struct.pack(">I", crc)

        buf.write(PNG_SIGNATURE)
        buf.write(chunk(T_IHDR, struct.pack(">IIBBBBB",
                                            self.width, self.height,
                                            8, 6, 0, 0, 0)))
        buf.write(chunk(T_IDAT, zlib.compress(bytes(raw), 6)))
        buf.write(chunk(T_IEND, b""))
        return buf.getvalue()

    def __repr__(self) -> str:
        return "RGBAImage(%dx%d)" % (self.width, self.height)


class AcceptancePackage:
    """Disk-backed acceptance package; usable after the upload streams close.

    All pixel data lives under :attr:`root`; this object keeps only the
    small manifest and loads frames on demand, so iterating a full package
    stays within the memory budget.
    """

    def __init__(self, root: str, manifest: Dict[str, Any]):
        self.root = os.path.abspath(root)
        self.manifest = manifest
        canvas = manifest["canvas"]
        self.width = canvas["width"]
        self.height = canvas["height"]
        self.intervals: List[IntervalView] = [
            IntervalView(self, d) for d in manifest["timeline"]["intervals"]
        ]
        self._side_frames: Dict[str, List[FrameView]] = {}
        for side in (SIDE_REFERENCE, SIDE_CANDIDATE):
            records = manifest[side]["frames"]
            self._side_frames[side] = [FrameView(self, side, r)
                                       for r in records]

    @classmethod
    def load(cls, root: str) -> "AcceptancePackage":
        """Reload a previously written package from its ``manifest.json``.

        This lets a caller (or an external player/driver) use the package in
        a fresh process long after the upload streams and the accepting
        process call are gone.
        """
        manifest_path = os.path.join(os.fspath(root), "manifest.json")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        return cls(os.fspath(root), manifest)

    # -- metadata ---------------------------------------------------------
    @property
    def manifest_path(self) -> str:
        return os.path.join(self.root, "manifest.json")

    @property
    def has_difference(self) -> bool:
        return bool(self.manifest["comparison"]["has_difference"])

    @property
    def first_difference_at(self) -> Optional[Fraction]:
        pair = self.manifest["comparison"]["first_difference_at"]
        return _fraction_from_pair(pair) if pair else None

    @property
    def first_difference_time(self) -> Optional[float]:
        return self.manifest["comparison"]["first_difference_seconds"]

    @property
    def first_difference_interval(self) -> Optional[int]:
        return self.manifest["comparison"]["first_difference_interval"]

    @property
    def total_duration(self) -> Dict[str, Fraction]:
        return {
            side: _fraction_from_pair(self.manifest[side]["total_duration"])
            for side in (SIDE_REFERENCE, SIDE_CANDIDATE)
        }

    def side_info(self, side: str) -> Dict[str, Any]:
        return self.manifest[side]

    def frame_count(self, side: str) -> int:
        return len(self._side_frames[side])

    # -- pixel access -----------------------------------------------------
    def default_image(self, side: str) -> RGBAImage:
        """Load the standalone default (cover) image as RGBA8."""
        rel = self.manifest[side]["default_image"]["rgba8"]
        with open(os.path.join(self.root, rel), "rb") as f:
            pixels = f.read()
        return RGBAImage(self.width, self.height, pixels)

    def default_png_path(self, side: str) -> str:
        return os.path.join(
            self.root, self.manifest[side]["default_image"]["png"])

    def frame(self, side: str, index: int) -> FrameView:
        return self._side_frames[side][index]

    def frames(self, side: str) -> List[FrameView]:
        """All fcTL frames in playback order (each a full-canvas snapshot)."""
        return list(self._side_frames[side])

    def positive_frames(self, side: str) -> List[FrameView]:
        """Frames that occupy a positive-duration display interval."""
        return [f for f in self._side_frames[side] if f.duration > 0]

    def iter_intervals(self) -> Iterator[IntervalView]:
        """Yield union-timeline intervals in exact time order."""
        return iter(self.intervals)

    def iter_playback(self) -> Iterator[Tuple[IntervalView,
                                              Optional[bytes],
                                              Optional[bytes]]]:
        """Yield ``(interval, ref_rgba, cand_rgba)`` for side-by-side play.

        Pixel buffers are loaded one interval at a time and released.
        """
        for iv in self.intervals:
            yield iv, iv.reference_pixels(), iv.candidate_pixels()

    def summary(self) -> Dict[str, Any]:
        c = self.manifest["comparison"]
        return {
            "package_root": self.root,
            "canvas": [self.width, self.height],
            "reference_frames": self.frame_count(SIDE_REFERENCE),
            "candidate_frames": self.frame_count(SIDE_CANDIDATE),
            "intervals": len(self.intervals),
            "has_difference": c["has_difference"],
            "first_difference_interval": c["first_difference_interval"],
            "first_difference_at_seconds": c["first_difference_seconds"],
            "difference_intervals": c["difference_intervals"],
            "manifest": self.manifest_path,
        }

    def to_json(self, indent: int = 2, ensure_ascii: bool = False) -> str:
        return json.dumps(self.manifest, indent=indent,
                          ensure_ascii=ensure_ascii)

    # -- lifecycle --------------------------------------------------------
    def close(self, remove: bool = False) -> None:
        if remove and os.path.isdir(self.root):
            shutil.rmtree(self.root, ignore_errors=True)

    def __enter__(self) -> "AcceptancePackage":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Packages are intentionally persistent by default; do not delete.
        return None

    def __repr__(self) -> str:
        return ("AcceptancePackage(root=%r, intervals=%d, difference=%s)"
                % (self.root, len(self.intervals), self.has_difference))


def load_package(root: str) -> AcceptancePackage:
    """Load an acceptance package previously written to *root*."""
    return AcceptancePackage.load(root)


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------

def _compare_canvas(ref: bytes, cand: bytes, width: int, height: int
                    ) -> Tuple[bool, int, Optional[Tuple[int, int]]]:
    """Rule-aware exact comparison of two RGBA8 canvas samples.

    Fully transparent pixels (alpha 0 on both sides) ignore RGB differences.
    Returns ``(different, differing_pixel_count, first_xy)``.

    On little-endian platforms the four bytes of a pixel are one native
    uint32 word ``R | G<<8 | B<<16 | A<<24``; comparing words implements
    the exact same rule with four times fewer Python iterations.
    """
    n = width * height
    if len(ref) != n * 4 or len(cand) != n * 4:
        raise ValueError("canvas buffer size mismatch during comparison")
    if ref == cand:
        return False, 0, None

    diff_count = 0
    first_xy: Optional[Tuple[int, int]] = None

    use_words = (sys.byteorder == "little"
                 and struct.calcsize("I") == 4
                 and len(ref) % 4 == 0)
    if use_words:
        import array as _array
        if _array.array("I").itemsize != 4:
            use_words = False
    if use_words:
        wr = _array.array("I")
        wc = _array.array("I")
        wr.frombytes(ref)
        wc.frombytes(cand)
        for px in range(n):
            a = wr[px]
            b = wc[px]
            ra = a >> 24
            ca = b >> 24
            if ra == 0 and ca == 0:
                continue
            if a != b:
                diff_count += 1
                if first_xy is None:
                    first_xy = (px % width, px // width)
        return diff_count > 0, diff_count, first_xy

    for px in range(n):
        j = px * 4
        ra = ref[j + 3]
        ca = cand[j + 3]
        if ra == 0 and ca == 0:
            continue
        if (ref[j] != cand[j] or ref[j + 1] != cand[j + 1] or
                ref[j + 2] != cand[j + 2] or ra != ca):
            diff_count += 1
            if first_xy is None:
                first_xy = (px % width, px // width)
    return diff_count > 0, diff_count, first_xy


def _build_segments(records: List[Dict[str, Any]]
                    ) -> Tuple[List[Fraction], List[Fraction], List[int]]:
    """Positive-duration display segments as parallel start/end/index lists.

    Segments are produced in frame order, hence non-decreasing starts.
    """
    starts: List[Fraction] = []
    ends: List[Fraction] = []
    indices: List[int] = []
    for r in records:
        if not r["positive_duration"]:
            continue
        starts.append(_fraction_from_pair(r["start"]))
        ends.append(_fraction_from_pair(r["end"]))
        indices.append(r["index"])
    return starts, ends, indices


def _active_frame(segments: Tuple[List[Fraction], List[Fraction], List[int]],
                  t: Fraction) -> Optional[int]:
    """Index of the positive-duration frame displayed at time t."""
    starts, ends, indices = segments
    # Last segment whose start <= t; then verify t < its end (a segment
    # ending exactly at t belongs to the next interval).
    pos = bisect_right(starts, t) - 1
    if pos >= 0 and t < ends[pos]:
        return indices[pos]
    return None


def build_timeline_and_compare(pkg_root: str,
                               ref_build: SideBuild,
                               cand_build: SideBuild) -> Dict[str, Any]:
    ref_records = [r.timing_dict() for r in ref_build.frames]
    cand_records = [r.timing_dict() for r in cand_build.frames]

    # Fix frame paths to be relative to the package root.  render_record
    # stored "<side>/frames/XXXX.rgba8" where build.root = pkg/<side>, so
    # os.path.basename(build.root) is the side directory name.
    side_dirs = {SIDE_REFERENCE: os.path.basename(ref_build.root),
                 SIDE_CANDIDATE: os.path.basename(cand_build.root)}
    for recs, side in ((ref_records, SIDE_REFERENCE),
                       (cand_records, SIDE_CANDIDATE)):
        sdir = side_dirs[side]
        for r in recs:
            if r["frame_rgba8"] is not None:
                fname = os.path.basename(r["frame_rgba8"])
                r["frame_rgba8"] = "%s/frames/%s" % (sdir, fname)

    bounds_set = {Fraction(0)}
    for recs in (ref_records, cand_records):
        for r in recs:
            if r["positive_duration"]:
                bounds_set.add(_fraction_from_pair(r["start"]))
                bounds_set.add(_fraction_from_pair(r["end"]))
    ref_total = ref_build.total_duration
    cand_total = cand_build.total_duration
    bounds_set.add(ref_total)
    bounds_set.add(cand_total)
    bounds = sorted(bounds_set)

    # Degenerate all-zero-duration case: one zero-length interval showing
    # the final post-simulation canvas of each side.
    intervals: List[Dict[str, Any]] = []
    if len(bounds) == 1:
        bounds = [bounds[0], bounds[0]]

    ref_segments = _build_segments(ref_records)
    cand_segments = _build_segments(cand_records)

    comparison_intervals: List[int] = []
    first_diff: Optional[Dict[str, Any]] = None

    for k in range(len(bounds) - 1):
        t0 = bounds[k]
        t1 = bounds[k + 1]
        ri = _active_frame(ref_segments, t0)
        ci = _active_frame(cand_segments, t0)

        ref_rel = ref_records[ri]["frame_rgba8"] if ri is not None else None
        cand_rel = cand_records[ci]["frame_rgba8"] if ci is not None else None

        different = True
        diff_pixels = 0
        first_xy = None
        if ri is not None and ci is not None:
            with open(os.path.join(pkg_root, ref_rel), "rb") as f:
                ref_px = f.read()
            with open(os.path.join(pkg_root, cand_rel), "rb") as f:
                cand_px = f.read()
            different, diff_pixels, first_xy = _compare_canvas(
                ref_px, cand_px, ref_build.width, ref_build.height)
        # If either side has finished (None), the missing picture counts as a
        # difference by definition.

        iv = {
            "index": k,
            "start": _fraction_pair(t0),
            "end": _fraction_pair(t1),
            "duration": _fraction_pair(t1 - t0),
            "reference": {"frame": ri, "path": ref_rel},
            "candidate": {"frame": ci, "path": cand_rel},
            "different": different,
            "diff_pixels": diff_pixels,
            "first_diff_xy": list(first_xy) if first_xy else None,
        }
        intervals.append(iv)
        if different:
            comparison_intervals.append(k)
            if first_diff is None:
                first_diff = {
                    "interval": k,
                    "at": _fraction_pair(t0),
                    "seconds": float(t0),
                    "reason": ("one_side_without_picture"
                               if ri is None or ci is None
                               else "pixel_samples"),
                    "reference_frame": ri,
                    "candidate_frame": ci,
                }

    has_diff = first_diff is not None
    manifest = {
        "format": PACKAGE_FORMAT,
        "canvas": {"width": ref_build.width, "height": ref_build.height},
        "comparison_rule": {
            "compositing": "linear sample values; nearest 8-bit component "
                           "after each blend; round halves up",
            "transparent_rgb_ignored": True,
            "timeline": "union of positive-duration switch moments of both "
                        "versions; intervals [start,end); start belongs to "
                        "this interval, end to the next",
            "one_round": True,
            "finished_side": "marked no-picture and counted as difference",
        },
        SIDE_REFERENCE: _side_manifest(ref_build, ref_records),
        SIDE_CANDIDATE: _side_manifest(cand_build, cand_records),
        "timeline": {
            "boundaries": [_fraction_pair(b) for b in bounds],
            "intervals": intervals,
        },
        "comparison": {
            "has_difference": has_diff,
            "first_difference_interval": first_diff["interval"]
            if first_diff else None,
            "first_difference_at": first_diff["at"] if first_diff else None,
            "first_difference_seconds": first_diff["seconds"]
            if first_diff else None,
            "first_difference_reason": first_diff["reason"]
            if first_diff else None,
            "difference_intervals": comparison_intervals,
            "interval_count": len(intervals),
        },
    }
    return manifest


def _side_manifest(build: SideBuild,
                   records: List[Dict[str, Any]]) -> Dict[str, Any]:
    sdir = os.path.basename(build.root)
    return {
        "label": SIDE_LABELS.get(build.side, build.side),
        "acTL": {"num_frames": build.actl_frames,
                 "num_plays": build.actl_plays},
        "pixel_format": {
            "color_type": build.color_type,
            "bit_depth": build.bitdepth,
            "palette_entries": (len(build.palette) // 3
                                if build.palette else 0),
            "has_tRNS": build.trns is not None,
        },
        "default_image": {
            "rgba8": "%s/default.rgba8" % sdir,
            "png": "%s/default.png" % sdir if os.path.exists(
                build.default_path_png) else None,
            "decoded": build.default_decoded,
            "is_first_animation_frame":
                any(r["data_source"] == "idat" for r in records),
        },
        "frame_count": len(records),
        "total_duration": _fraction_pair(build.total_duration),
        "frames": records,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _prepare_package_dir(package_dir: Optional[str]) -> Tuple[str, bool]:
    """Return ``(root, owned)``; owned temp dirs are removed on failure."""
    if package_dir is None:
        return tempfile.mkdtemp(prefix="apng_accept_"), True
    path = os.path.abspath(os.fspath(package_dir))
    os.makedirs(path, exist_ok=True)
    return path, False


def run_acceptance(reference: Any, candidate: Any, *,
                   package_dir: Optional[str] = None,
                   write_default_png: bool = True
                   ) -> AcceptanceOutcome:
    """Validate and accept two APNG streams.

    Never raises for input-format faults; returns an
    :class:`AcceptanceOutcome`.  Environmental errors (e.g. inability to
    create the package directory) propagate.
    """
    root, root_owned = _prepare_package_dir(package_dir)
    ref_dir = os.path.join(root, SIDE_REFERENCE)
    cand_dir = os.path.join(root, SIDE_CANDIDATE)

    def discard_partial() -> None:
        if root_owned:
            shutil.rmtree(root, ignore_errors=True)
        else:
            # Only remove the subtrees this pipeline created inside a
            # caller-provided directory.
            shutil.rmtree(ref_dir, ignore_errors=True)
            shutil.rmtree(cand_dir, ignore_errors=True)

    ref_stream, ref_owned = _as_binary_stream(reference)
    cand_stream, cand_owned = _as_binary_stream(candidate)
    ref_build: Optional[SideBuild] = None
    cand_build: Optional[SideBuild] = None
    failures: List[SideFailure] = []
    try:
        # Always validate BOTH sides fully, even if the first is broken or
        # a picture difference is already known.
        try:
            ref_build = decode_side(SIDE_REFERENCE, ref_stream, ref_dir,
                                    write_default_png=write_default_png)
        except Exception as exc:  # noqa: BLE001 - isolate sides
            ref_build = SideBuild(SIDE_REFERENCE, ref_dir)
            ref_build.fail("read_error",
                           "读取/解析参考版流时发生未预期错误：%s: %s"
                           % (type(exc).__name__, exc))
        failures.extend(ref_build.failures)

        try:
            cand_build = decode_side(SIDE_CANDIDATE, cand_stream, cand_dir,
                                     write_default_png=write_default_png)
        except Exception as exc:  # noqa: BLE001 - isolate sides
            cand_build = SideBuild(SIDE_CANDIDATE, cand_dir)
            cand_build.fail("read_error",
                           "读取/解析候选版流时发生未预期错误：%s: %s"
                           % (type(exc).__name__, exc))
        failures.extend(cand_build.failures)

        # Pair-level canvas agreement (input contract: same canvas size).
        if (ref_build is not None and cand_build is not None and
                ref_build.width and cand_build.width and
                (ref_build.width != cand_build.width or
                 ref_build.height != cand_build.height)):
            failures.append(SideFailure(
                "both", "canvas_mismatch",
                "两版画布尺寸不同：参考版 %dx%d，候选版 %dx%d；验收要求画布"
                "尺寸相同" % (ref_build.width, ref_build.height,
                            cand_build.width, cand_build.height)))

        if failures or ref_build is None or cand_build is None or \
                not ref_build.ok or not cand_build.ok:
            discard_partial()
            return AcceptanceOutcome(False, None, failures)

        manifest = build_timeline_and_compare(root, ref_build, cand_build)

        # Write the manifest last (atomic-ish visibility of a complete
        # package).
        manifest_path = os.path.join(root, "manifest.json")
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
            f.write("\n")

        _write_package_readme(root, manifest)

        package = AcceptancePackage(root, manifest)
        return AcceptanceOutcome(True, package, [])
    finally:
        if ref_owned and hasattr(ref_stream, "close"):
            try:
                ref_stream.close()
            except Exception:
                pass
        if cand_owned and hasattr(cand_stream, "close"):
            try:
                cand_stream.close()
            except Exception:
                pass


def accept_apng(reference: Any, candidate: Any, *,
                package_dir: Optional[str] = None,
                write_default_png: bool = True) -> AcceptancePackage:
    """Accept a reference APNG stream and a candidate APNG stream.

    Parameters
    ----------
    reference, candidate:
        Binary file-like objects with a ``read(n)`` method (upload streams
        may short-read and need not be seekable), ``bytes``, or filesystem
        paths.  The streams are consumed once and are not closed when they
        are caller-owned.
    package_dir:
        Optional directory for the disk-backed acceptance package.  When
        omitted a new temporary directory is created and its path is
        available as ``package.root`` / in ``package.summary()``.
    write_default_png:
        Whether to also encode each default cover as ``default.png``
        (``default.rgba8`` is always written).

    Returns
    -------
    AcceptancePackage
        A disk-backed package with default images, every rendered full-canvas
        RGBA8 frame and the exact union timeline with comparison results.

    Raises
    ------
    ApngAcceptanceError
        If either side fails any strict validation.  ``error.failures`` is a
        list of :class:`SideFailure` with ``side`` (``'reference'`` /
        ``'candidate'``), stable ``code`` and Chinese ``reason``.  No package
        is delivered.  The process remains usable for further calls.
    """
    outcome = run_acceptance(reference, candidate,
                             package_dir=package_dir,
                             write_default_png=write_default_png)
    return outcome.raise_if_failed()


# Descriptive aliases for callers that prefer another verb.
accept_streams = accept_apng
compare_apng = accept_apng
apng_acceptance = accept_apng
accept = accept_apng
acceptance = accept_apng
apng_check = accept_apng
check_apng = accept_apng
verify_apng = accept_apng
verify_apng_pair = accept_apng


def _write_package_readme(root: str, manifest: Dict[str, Any]) -> None:
    txt = """PyPNG APNG 验收包
=================

本目录由 code/apng_accept.py 生成，脱离原始上传流即可使用。

布局
----
manifest.json
    完整清单：画布尺寸、两版 acTL/fcTL 控制信息、精确分数时间
    （时间均以 [分子, 分母] 表示秒）、并集时间轴区间与逐区间比较结果。
reference/  参考版
candidate/  候选版
    default.rgba8          各自默认图（独立封面），W*H*4 字节 RGBA8
    default.png            同一默认图的标准 PNG 预览
    frames/NNNN.rgba8      按 fcTL 顺序渲染的全画布 RGBA8 画面
                           （每次混合已按线性值合成并做 8 位半值向上量化；
                           处置规则已应用）

时间轴
------
timeline.intervals 是两版“正时长画面切换时刻”的并集划分；每个区间
[start, end) 给出精确起止时间，reference.frame / candidate.frame 指向
当时两边的 frames/NNNN.rgba8（null 表示该版已播完、标为无画面）。
起点计入本段，终点计入下一段。

Python 用法
-----------
    import sys
    sys.path.insert(0, "/workspace/code")   # 或安装后的 pypng
    import png
    pkg = png.accept_apng(ref_stream, cand_stream)
    print(pkg.has_difference, pkg.first_difference_time)
    for iv, ref_px, cand_px in pkg.iter_playback():
        ...  # ref_px / cand_px 为 384*384*4 之类的 RGBA8 字节
    cover = pkg.default_image("reference")

也可直接运行命令行：
    python3 apng_accept.py 参考.apng 候选.apng --out 验收包目录 --json
"""
    try:
        with open(os.path.join(root, "README.txt"), "w", encoding="utf-8") as f:
            f.write(txt)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="apng_accept",
        description="PyPNG APNG 双版本验收：校验两份 APNG 二进制流，生成"
                    "可离线播放/比对的验收包并报告最早画面差异。")
    parser.add_argument("reference", help="参考版 APNG 文件路径（或 - 表示标准输入）")
    parser.add_argument("candidate", help="候选版 APNG 文件路径（或 - 表示标准输入）")
    parser.add_argument("--out", default=None,
                        help="验收包输出目录（默认创建临时目录并打印路径）")
    parser.add_argument("--json", action="store_true",
                        help="在标准输出打印 JSON 摘要")
    parser.add_argument("--no-default-png", action="store_true",
                        help="不生成 default.png 预览（仅写 RGBA8）")
    args = parser.parse_args(argv)

    def open_arg(p: str):
        if p == "-":
            return sys.stdin.buffer, False
        return open(p, "rb"), True

    ref_stream, ref_owned = open_arg(args.reference)
    cand_stream, cand_owned = open_arg(args.candidate)
    try:
        try:
            pkg = accept_apng(
                ref_stream, cand_stream,
                package_dir=args.out,
                write_default_png=not args.no_default_png)
        except ApngAcceptanceError as exc:
            print("APNG 验收未通过：", file=sys.stderr)
            for f in exc.failures:
                print("  %s" % f, file=sys.stderr)
            return 2
        except (OSError, TypeError) as exc:
            print("验收入口错误：%s: %s" % (type(exc).__name__, exc),
                  file=sys.stderr)
            return 3

        s = pkg.summary()
        print("验收包：%s" % pkg.root)
        print("画布：%dx%d；参考帧 %d，候选帧 %d；时间区间 %d"
              % (s["canvas"][0], s["canvas"][1],
                 s["reference_frames"], s["candidate_frames"],
                 s["intervals"]))
        if pkg.has_difference:
            print("结论：存在画面差异；最早差异位于区间 #%s，时间 t=%s 秒"
                  "（精确分数 %s）"
                  % (pkg.first_difference_interval,
                     pkg.first_difference_time,
                     pkg.manifest["comparison"]["first_difference_at"]))
            print("存在差异的区间：%s"
                  % pkg.manifest["comparison"]["difference_intervals"])
        else:
            print("结论：同一时间轴上两版画面完全一致（透明像素 RGB 差异不计）。")
        if args.json:
            print(json.dumps(s, ensure_ascii=False, indent=2))
        return 0
    finally:
        if ref_owned:
            try:
                ref_stream.close()
            except Exception:
                pass
        if cand_owned:
            try:
                cand_stream.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
