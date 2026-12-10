#!/usr/bin/env python3
"""
apng_publish.py -- publish a sequence of uploaded static RGBA8 PNG frames
as one cover-bearing Animated PNG (APNG).

The acceptance module ``apng_accept.py`` reads and validates an already-made
APNG.  This module is the complementary *production* entry: it consumes the
separate static PNG uploads that PyPNG can write, decodes them strictly,
plans compact APNG rectangles/disposal operations, and atomically replaces
the destination only after every input has succeeded.

Contract implemented here
-------------------------

* ``output_path`` is the delivered APNG path.
* ``cover`` is one same-size, non-interlaced RGBA8 static PNG.  It becomes
  the standalone IDAT default image, so old PNG readers show it.  It has no
  ``fcTL`` and therefore does not consume animation time.
* ``frames`` is the ordered playback sequence.  Each item supplies one
  full-canvas RGBA8 static PNG and one positive rational dwell time in
  seconds.  Every submitted frame gets its own ``fcTL`` with the exact
  rational delay (reduced into APNG's two unsigned 16-bit fields).
* ``loops`` is ``acTL.num_plays``; APNG convention uses ``0`` for infinite
  looping (the default).
* Upload streams may perform short reads and are never seeked or reread.
* On any corrupt input the existing destination is left byte-for-byte
  untouched.  For a first publication the destination path does not exist.
  The error identifies the cover or the one-based frame number and one of
  the stable codes below.  No module-global publication state is kept, so
  the same Python process can publish a legal file after a failure.

Compression strategy
--------------------

The publisher is not limited to writing every input as a full-canvas APNG
frame.  It compares each decoded target with the canvas that will be present
at the start of that APNG frame and emits the smallest pixel-aligned
rectangle containing every sample difference.  Small local changes are used
as ``DISPOSE_PREVIOUS`` patches over a persistent anchor canvas; this is
what makes the required 512x512 / three-scene / 123-frame random-workload
file stay below 4.5 MiB even though consecutive corner patches move around
the canvas.  Large changes become persistent ``SOURCE`` keyframes.  All
operations are lossless and the rendered canvas for every submitted frame is
exactly its decoded RGBA8 input, including RGB values belonging to fully
transparent pixels.
"""

from __future__ import annotations

import argparse
import array
import io
import json
import os
import struct
import sys
import tempfile
import zlib
from fractions import Fraction
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


__all__ = [
    "publish_apng",
    "publish",
    "publish_streams",
    "create_apng",
    "build_apng",
    "write_apng",
    "make_apng",
    "release_apng",
    "ApngPublishError",
    "PublishError",
    "PublishTarget",
    "PublishResult",
    "FrameSpec",
    "ApngPublisher",
    "Publisher",
    "decode_png_rgba8",
    "encode_rgba_png_datastream",
    "encode_delay",
    "normalize_loop_count",
    "main",
]


# ---------------------------------------------------------------------------
# Format constants
# ---------------------------------------------------------------------------

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

T_IHDR = b"IHDR"
T_IDAT = b"IDAT"
T_IEND = b"IEND"
T_acTL = b"acTL"
T_fcTL = b"fcTL"
T_fdAT = b"fdAT"

DISPOSE_NONE = 0
DISPOSE_BACKGROUND = 1
DISPOSE_PREVIOUS = 2

BLEND_SOURCE = 0
BLEND_OVER = 1

MAX_U16 = 0xFFFF
MAX_U32 = 0xFFFFFFFF
MEBIBYTE = 1024 * 1024

# Stable error codes.  The short codes deliberately follow the vocabulary
# already used by ``apng_accept.py``; ``descriptive_code`` gives the explicit
# category names used in some caller-facing APIs.
CODE_CRC = "crc"
CODE_TRUNCATED = "truncated"
CODE_SIGNATURE = "signature"
CODE_ORDER = "order"
CODE_IDAT_ORDER = "idat_order"
CODE_COMPRESSED_STREAM = "compressed_stream"
CODE_PIXEL_DATA = "pixel_data"
CODE_INVALID_FILTER = "filter"
CODE_MISSING_IEND = "missing_iend"
CODE_TRAILING_BYTES = "trailing_bytes"
CODE_UNSUPPORTED_FORMAT = "unsupported_format"
CODE_DIMENSION_MISMATCH = "dimension_mismatch"
CODE_DELAY = "delay_not_representable"
CODE_NO_FRAMES = "no_frames"
CODE_READ_ERROR = "read_error"
CODE_OUTPUT_ERROR = "output_error"

DESCRIPTIVE_CODES = {
    CODE_CRC: "crc_error",
    CODE_TRUNCATED: "chunk_truncated",
    CODE_IDAT_ORDER: "idat_order_error",
    CODE_COMPRESSED_STREAM: "compressed_data_not_complete",
    CODE_PIXEL_DATA: "scanline_size_or_count_mismatch",
    CODE_INVALID_FILTER: "invalid_row_filter",
    CODE_MISSING_IEND: "missing_iend",
    CODE_TRAILING_BYTES: "iend_trailing_data",
}


# ---------------------------------------------------------------------------
# Errors and small value objects
# ---------------------------------------------------------------------------

class _PngParseError(Exception):
    """Internal strict-PNG parser failure."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class PublishTarget:
    """Identifies one uploaded input in an error report."""

    __slots__ = ("kind", "index")

    def __init__(self, kind: str, index: Optional[int] = None):
        if kind not in ("cover", "frame"):
            raise ValueError("unknown publish target kind: %r" % (kind,))
        if kind == "frame" and (index is None or index < 0):
            raise ValueError("frame target requires a zero-based index")
        self.kind = kind
        # Zero-based frame index; the user-facing number is one-based.
        self.index = index

    @classmethod
    def cover(cls) -> "PublishTarget":
        return cls("cover")

    @classmethod
    def frame(cls, index: int) -> "PublishTarget":
        return cls("frame", index)

    @property
    def frame_number(self) -> Optional[int]:
        return None if self.index is None else self.index + 1

    @property
    def label(self) -> str:
        if self.kind == "cover":
            return "封面"
        return "第 %d 帧" % (self.index + 1)

    def to_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "frame_index": self.index,
                "frame_number": self.frame_number, "label": self.label}

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, PublishTarget):
            return (self.kind, self.index) == (other.kind, other.index)
        if other == "cover":
            return self.kind == "cover"
        if isinstance(other, int) and not isinstance(other, bool):
            # Convenience comparison with the one-based frame number.
            return self.kind == "frame" and self.frame_number == other
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.kind, self.index))

    def __repr__(self) -> str:
        return "PublishTarget(%r, %r)" % (self.kind, self.index)


class ApngPublishError(Exception):
    """Raised when publication cannot produce a complete APNG.

    Attributes
    ----------
    code:
        Stable short code (for example ``"crc"``).
    descriptive_code:
        Longer category code (for example ``"crc_error"``).
    target:
        :class:`PublishTarget` identifying the cover or frame.
    frame_number:
        One-based frame number when ``target`` is a frame, otherwise ``None``.
    """

    def __init__(self, message: str, code: str = "publish_error",
                 target: Optional[PublishTarget] = None,
                 cause: Optional[BaseException] = None):
        super().__init__(message)
        self.message = message
        self.code = code
        self.descriptive_code = DESCRIPTIVE_CODES.get(code, code)
        self.target = target
        # Convenience aliases for callers that use side/source/where naming.
        self.target_kind = target.kind if target is not None else None
        self.source = self.target_kind
        self.where = target.label if target is not None else None
        self.location = self.where
        if target is not None and target.kind == "frame":
            self.frame_index = target.index
            self.frame_number = target.frame_number
            self.frame = target.frame_number
        else:
            self.frame_index = None
            self.frame_number = None
            self.frame = None
        if cause is not None:
            self.__cause__ = cause

    @property
    def codes(self) -> Tuple[str, str]:
        """``(stable short code, explicit category code)``."""
        return self.code, self.descriptive_code

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error": "ApngPublishError",
            "code": self.code,
            "descriptive_code": self.descriptive_code,
            "message": str(self),
            "target": self.target.to_dict() if self.target else None,
            "frame_number": self.frame_number,
        }

    def __str__(self) -> str:
        prefix = "[%s] " % self.target.label if self.target else ""
        return "%s%s（code=%s，%s）" % (
            prefix, self.message, self.code, self.descriptive_code)


# Backwards/alternative naming for callers that prefer ``PublishError``.
PublishError = ApngPublishError


class FrameSpec:
    """One ordered playback input: a PNG source and its exact dwell time."""

    __slots__ = ("image", "delay", "delay_pair", "duration")

    def __init__(self, image: Any, delay: Any):
        self.image = image
        self.delay = delay
        self.delay_pair, self.duration = encode_delay(delay)

    def __repr__(self) -> str:
        return "FrameSpec(image=%r, delay=%r)" % (self.image, self.delay)


class PublishResult(str):
    """Path string returned by :func:`publish_apng` with result metadata."""

    def __new__(cls, path: str, **metadata: Any) -> "PublishResult":
        obj = str.__new__(cls, os.fspath(path))
        obj.metadata = metadata  # type: ignore[attr-defined]
        return obj

    @property
    def path(self) -> str:
        return str(self)

    def __getattr__(self, name: str) -> Any:
        # Convenience: result.frame_count, result.size, result.width, ...
        try:
            return self.metadata[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __fspath__(self) -> str:
        return str(self)

    def to_dict(self) -> Dict[str, Any]:
        d = {"path": str(self)}
        d.update(getattr(self, "metadata", {}))
        return d

    def __repr__(self) -> str:
        return "PublishResult(%r, %r)" % (str(self), self.metadata)


# ---------------------------------------------------------------------------
# Delay and loop normalization
# ---------------------------------------------------------------------------

def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def encode_delay(delay: Any) -> Tuple[Tuple[int, int], Fraction]:
    """Convert a positive APNG-ready duration to ``((dn, dd), Fraction)``.

    The returned pair uses the reduced exact fraction and both fields fit
    APNG's unsigned 16-bit ``delay_num``/``delay_den``.  A raw APNG pair with
    denominator zero is accepted using the APNG convention ``dd == 0 -> 100``.
    """
    if isinstance(delay, FrameSpec):  # pragma: no cover - defensive
        return delay.delay_pair, delay.duration

    fraction: Optional[Fraction] = None
    raw_pair: Optional[Tuple[int, int]] = None

    if isinstance(delay, Fraction):
        fraction = delay
    elif _is_real_number(delay):
        # Use the decimal spelling so 0.1 remains exactly 1/10 rather than
        # the binary floating-point approximation.
        fraction = Fraction(str(delay))
    elif isinstance(delay, str):
        text = delay.strip()
        if "/" in text:
            num_text, den_text = text.split("/", 1)
            fraction = Fraction(int(num_text.strip()), int(den_text.strip()))
        else:
            fraction = Fraction(text)
    elif isinstance(delay, Mapping):
        if "duration" in delay or "seconds" in delay or "time" in delay:
            return encode_delay(
                delay.get("duration", delay.get("seconds", delay.get("time"))))
        num = delay.get("delay_num", delay.get("num", delay.get("numerator")))
        den = delay.get("delay_den", delay.get("den", delay.get("denominator")))
        if num is None or den is None:
            raise ValueError("delay mapping must contain numerator/denominator")
        raw_pair = (int(num), int(den))
    elif isinstance(delay, (tuple, list)) and len(delay) == 2:
        a, b = delay
        if isinstance(a, Fraction) or isinstance(b, Fraction):
            fraction = a if isinstance(a, Fraction) else b
        elif _is_real_number(a) and _is_real_number(b):
            raw_pair = (int(a), int(b))
        else:
            raise ValueError("unsupported delay pair: %r" % (delay,))
    else:
        raise TypeError("unsupported delay specification: %r" % (type(delay),))

    if raw_pair is not None:
        dn, dd = raw_pair
        if dn <= 0:
            raise ValueError("APNG delay numerator must be positive: %r"
                             % (raw_pair,))
        if dd < 0 or dd > MAX_U16 or dn > MAX_U16:
            raise ValueError("APNG delay fields must be uint16: %r"
                             % (raw_pair,))
        # APNG treats delay_den == 0 as 100.  Reduce the resulting exact
        # duration for the timeline and for the encoded fcTL fields.
        fraction = Fraction(dn, 100 if dd == 0 else dd)

    if fraction is None or fraction <= 0:
        raise ValueError("dwell time must be a positive fraction seconds: %r"
                         % (delay,))

    dn = fraction.numerator
    dd = fraction.denominator
    if dn > MAX_U16 or dd > MAX_U16:
        raise ValueError(
            "delay %s is not representable by APNG uint16 delay fields"
            % (fraction,))
    return (dn, dd), fraction


def normalize_loop_count(loops: Any) -> int:
    """Validate ``acTL.num_plays``; ``0`` means infinite."""
    if loops is None:
        return 0
    if isinstance(loops, bool):
        raise ValueError("loop count must be an integer, not bool")
    if isinstance(loops, Fraction):
        if loops.denominator != 1:
            raise ValueError("loop count must be an integer")
        loops = loops.numerator
    if not isinstance(loops, int):
        # Accept numeric strings / float integral values conservatively.
        try:
            loops = int(loops)
        except (TypeError, ValueError) as exc:
            raise TypeError("loop count must be an integer: %r" % (loops,))
    if loops < 0 or loops > MAX_U32:
        raise ValueError("loop count must be in 0..2^32-1: %d" % loops)
    return loops


# ---------------------------------------------------------------------------
# Binary stream handling
# ---------------------------------------------------------------------------

def _as_binary_stream(source: Any) -> Tuple[Any, bool]:
    if hasattr(source, "read"):
        return source, False
    if isinstance(source, (bytes, bytearray, memoryview)):
        return io.BytesIO(bytes(source)), True
    if isinstance(source, (str, os.PathLike)):
        return open(os.fspath(source), "rb"), True
    raise TypeError(
        "PNG source must be a binary stream, bytes, or path; got %r"
        % (type(source),))


class _TruncatedRead(Exception):
    def __init__(self, expected: int, got: int):
        super().__init__("expected %d bytes, got %d" % (expected, got))
        self.expected = expected
        self.got = got


class _ExactReader:
    """Read exactly requested bytes from a short-reading, non-seekable stream."""

    def __init__(self, stream: Any):
        self.f = stream
        self._leftover = bytearray()
        self.bytes_read = 0

    def _read_some(self, n: int) -> bytes:
        if n < 0:
            raise ValueError("negative read size")
        if self._leftover:
            take = bytes(self._leftover[:n])
            del self._leftover[:len(take)]
            return take

        try:
            chunk = self.f.read(n)
        except TypeError:
            # Some minimal upload adapters implement only read().  Consume one
            # unlimited read and retain any excess in our framing buffer.
            chunk = self.f.read()
        if chunk is None:
            return b""
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("binary stream read() returned %r" % type(chunk))
        chunk = bytes(chunk)
        if len(chunk) > n:
            self._leftover.extend(chunk[n:])
            chunk = chunk[:n]
        return chunk

    def read_exact(self, n: int) -> bytes:
        if n == 0:
            return b""
        buf = bytearray()
        while len(buf) < n:
            chunk = self._read_some(n - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
            self.bytes_read += len(chunk)
        if len(buf) < n:
            raise _TruncatedRead(n, len(buf))
        return bytes(buf)

    def read_optional_byte(self) -> bytes:
        return self._read_some(1)


# ---------------------------------------------------------------------------
# Strict static PNG decoding (RGBA8, non-interlaced)
# ---------------------------------------------------------------------------

def _crc32_chunk(ctype: bytes, body: bytes) -> int:
    crc = zlib.crc32(ctype, 0) & 0xFFFFFFFF
    return zlib.crc32(body, crc) & 0xFFFFFFFF


def _unfilter_rgba8(raw: bytes, width: int, height: int) -> bytes:
    """Reverse PNG filters for an 8-bit RGBA image.

    The caller has already checked that ``raw`` contains exactly
    ``height * (1 + width * 4)`` bytes.
    """
    row_bytes = width * 4
    samples = bytearray(width * height * 4)
    previous = bytearray(row_bytes)
    src_pos = 0
    dst_pos = 0

    for _y in range(height):
        if src_pos >= len(raw):
            raise _PngParseError(
                CODE_PIXEL_DATA, "扫描行数量不足：缺少下一行的过滤类型字节")
        filter_type = raw[src_pos]
        src_pos += 1
        line_end = src_pos + row_bytes
        if line_end > len(raw):
            raise _PngParseError(
                CODE_PIXEL_DATA,
                "扫描行像素字节不足：需要 %d 字节，剩余 %d 字节"
                % (row_bytes, max(0, len(raw) - src_pos)))
        line = raw[src_pos:line_end]
        src_pos = line_end

        recon = bytearray(row_bytes)
        if filter_type == 0:
            recon[:] = line
        elif filter_type == 1:  # Sub
            for i in range(row_bytes):
                left = recon[i - 4] if i >= 4 else 0
                recon[i] = (line[i] + left) & 0xFF
        elif filter_type == 2:  # Up
            for i in range(row_bytes):
                recon[i] = (line[i] + previous[i]) & 0xFF
        elif filter_type == 3:  # Average
            for i in range(row_bytes):
                left = recon[i - 4] if i >= 4 else 0
                recon[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
        elif filter_type == 4:  # Paeth
            for i in range(row_bytes):
                if i >= 4:
                    left = recon[i - 4]
                    up_left = previous[i - 4]
                else:
                    left = 0
                    up_left = 0
                up = previous[i]
                predictor = left + up - up_left
                pa = abs(predictor - left)
                pb = abs(predictor - up)
                pc = abs(predictor - up_left)
                if pa <= pb and pa <= pc:
                    chosen = left
                elif pb <= pc:
                    chosen = up
                else:
                    chosen = up_left
                recon[i] = (line[i] + chosen) & 0xFF
        else:
            raise _PngParseError(
                CODE_INVALID_FILTER,
                "非法 PNG 行过滤值 %d（每一行首字节必须是 0、1、2、3 或 4）"
                % filter_type)

        samples[dst_pos:dst_pos + row_bytes] = recon
        dst_pos += row_bytes
        previous = recon

    if src_pos != len(raw):
        raise _PngParseError(
            CODE_PIXEL_DATA, "解压后的扫描行数据末尾存在未消费字节")
    return bytes(samples)


def _decode_png_stream(stream: Any) -> Tuple[int, int, bytes]:
    reader = _ExactReader(stream)

    try:
        signature = reader.read_exact(8)
    except _TruncatedRead as exc:
        raise _PngParseError(
            CODE_TRUNCATED,
            "PNG 签名被截断：需要 8 字节，实际只读到 %d 字节" % exc.got)
    if signature != PNG_SIGNATURE:
        raise _PngParseError(
            CODE_SIGNATURE,
            "PNG 签名不正确：得到 %s，期望 89 50 4E 47 0D 0A 1A 0A"
            % signature.hex(" "))

    width = height = None
    bit_depth = color_type = None
    idat_payload = bytearray()
    idat_seen = False
    idat_chain_closed = False
    chunks_seen = 0
    iend_seen = False

    while True:
        try:
            header = reader.read_exact(8)
        except _TruncatedRead as exc:
            if exc.got == 0 and chunks_seen > 0 and width is not None:
                raise _PngParseError(
                    CODE_MISSING_IEND,
                    "数据流在完整块边界结束，但没有 IEND 块（IEND 缺失）")
            raise _PngParseError(
                CODE_TRUNCATED,
                "PNG 块头被截断：需要 8 字节，实际只读到 %d 字节" % exc.got)

        length, ctype = struct.unpack(">I4s", header)
        type_name = ctype.decode("ascii", "replace")
        chunks_seen += 1

        try:
            body = reader.read_exact(length)
            crc_bytes = reader.read_exact(4)
        except _TruncatedRead as exc:
            needed = length + 4
            raise _PngParseError(
                CODE_TRUNCATED,
                "块 %s 被截断：声明数据和 CRC 共 %d 字节，块体读取阶段"
                "实际缺少/只读到 %d 字节"
                % (type_name, needed, exc.got))

        expected_crc = struct.pack(">I", _crc32_chunk(ctype, body))
        if crc_bytes != expected_crc:
            got_crc = struct.unpack(">I", crc_bytes)[0]
            want_crc = struct.unpack(">I", expected_crc)[0]
            raise _PngParseError(
                CODE_CRC,
                "块 %s 的 CRC 错误：记录 0x%08X，计算 0x%08X"
                % (type_name, got_crc, want_crc))

        if chunks_seen == 1 and ctype != T_IHDR:
            if ctype == T_IDAT:
                code = CODE_IDAT_ORDER
                detail = "IDAT 不能出现在 IHDR 之前"
            else:
                code = CODE_ORDER
                detail = "签名后的第一个块必须是 IHDR"
            raise _PngParseError(
                code, "PNG 块顺序错误：%s；第一个块实际为 %s"
                % (detail, type_name))

        if ctype == T_IHDR:
            if width is not None:
                raise _PngParseError(CODE_ORDER, "IHDR 块出现不止一次")
            if len(body) != 13:
                raise _PngParseError(
                    CODE_ORDER, "IHDR 块长度应为 13 字节，实际 %d"
                    % len(body))
            (width, height, bit_depth, color_type,
             compression, filter_method, interlace) = struct.unpack(
                ">IIBBBBB", body)
            if width == 0 or height == 0:
                raise _PngParseError(
                    CODE_UNSUPPORTED_FORMAT, "IHDR 画布尺寸不能为 0")
            if compression != 0 or filter_method != 0:
                raise _PngParseError(
                    CODE_UNSUPPORTED_FORMAT,
                    "仅支持 PNG 压缩方法 0 和滤波方法 0（得到 %d/%d）"
                    % (compression, filter_method))
            if interlace != 0:
                raise _PngParseError(
                    CODE_UNSUPPORTED_FORMAT,
                    "输入必须是非隔行 PNG，但 IHDR interlace=%d" % interlace)
            if not (bit_depth == 8 and color_type == 6):
                raise _PngParseError(
                    CODE_UNSUPPORTED_FORMAT,
                    "发布输入必须是 8 位 RGBA（color type 6, bit depth 8）；"
                    "实际 color_type=%d bit_depth=%d"
                    % (color_type, bit_depth))

        elif ctype == T_IDAT:
            if width is None:
                raise _PngParseError(
                    CODE_IDAT_ORDER, "IDAT 出现在 IHDR 之前")
            if idat_chain_closed:
                raise _PngParseError(
                    CODE_IDAT_ORDER,
                    "IDAT 顺序错误：同一图像的所有 IDAT 块必须连续；"
                    "IDAT 链结束后又出现了 IDAT")
            idat_seen = True
            idat_payload.extend(body)

        elif ctype == T_IEND:
            if len(body) != 0:
                raise _PngParseError(
                    CODE_ORDER, "IEND 块数据长度必须为 0，实际 %d"
                    % len(body))
            extra = reader.read_optional_byte()
            if extra:
                raise _PngParseError(
                    CODE_TRAILING_BYTES,
                    "IEND 块之后仍有数据（至少读到字节 0x%02X）；"
                    "PNG 上传流必须在 IEND 处结束" % extra[0])
            iend_seen = True
            break

        else:
            # A non-IDAT chunk after an IDAT closes the contiguous IDAT run.
            # It is legal as a trailing ancillary chunk unless another IDAT
            # follows; that later IDAT is rejected above.
            if idat_seen:
                idat_chain_closed = True
            # Unknown/ancillary chunks are otherwise ignored; their CRC and
            # framing have already been validated.

    if not iend_seen:
        raise _PngParseError(
            CODE_MISSING_IEND, "未遇到 IEND 块：PNG 在完整结束前终止")
    if width is None or height is None:
        raise _PngParseError(CODE_ORDER, "缺少 IHDR 块")
    if not idat_seen:
        raise _PngParseError(CODE_IDAT_ORDER, "PNG 中没有任何 IDAT 数据块")

    payload = bytes(idat_payload)
    decompressor = zlib.decompressobj()
    try:
        raw = decompressor.decompress(payload)
        raw += decompressor.flush()
    except zlib.error as exc:
        raise _PngParseError(
            CODE_COMPRESSED_STREAM,
            "IDAT/zlib 压缩数据解压失败（%s）；压缩流可能被截断或损坏"
            % exc)
    if not decompressor.eof:
        raise _PngParseError(
            CODE_COMPRESSED_STREAM,
            "压缩数据未完整结束：zlib 流缺少结束块或 Adler 校验，"
            "通常是 IDAT 数据被截断")
    if decompressor.unused_data:
        raise _PngParseError(
            CODE_COMPRESSED_STREAM,
            "zlib 压缩流正常结束后仍有 %d 字节多余压缩数据"
            % len(decompressor.unused_data))

    expected_raw_len = height * (1 + width * 4)
    if len(raw) != expected_raw_len:
        raise _PngParseError(
            CODE_PIXEL_DATA,
            "解压后的扫描行尺寸或数量不符：得到 %d 字节，按 %dx%d RGBA8 "
            "和每行一个过滤字节应为 %d 字节（%d 行 × %d 字节/行）"
            % (len(raw), width, height, expected_raw_len,
               height, 1 + width * 4))

    rgba = _unfilter_rgba8(raw, width, height)
    return width, height, rgba


def decode_png_rgba8(source: Any) -> Tuple[int, int, bytes]:
    """Decode one non-interlaced RGBA8 PNG source to ``(width, height, RGBA)``.

    ``source`` may be a binary file-like object with ``read(n)``, ``bytes``,
    or a filesystem path.  Caller-owned streams are not closed; owned bytes
    buffers and paths are closed automatically.
    """
    stream, owned = _as_binary_stream(source)
    try:
        return _decode_png_stream(stream)
    finally:
        if owned and hasattr(stream, "close"):
            try:
                stream.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# PNG / APNG chunk encoding
# ---------------------------------------------------------------------------

def encode_rgba_png_datastream(rgba: bytes, width: int, height: int,
                               compress_level: int = 9) -> bytes:
    """Encode RGBA8 samples as one PNG zlib image datastream (filter 0)."""
    expected = width * height * 4
    if len(rgba) != expected:
        raise ValueError("RGBA buffer length %d != %dx%dx4 (%d)"
                         % (len(rgba), width, height, expected))
    if not (0 <= compress_level <= 9):
        raise ValueError("compress_level must be 0..9")

    raw = bytearray(height * (1 + width * 4))
    row_bytes = width * 4
    src = 0
    dst = 0
    for _y in range(height):
        raw[dst] = 0  # PNG filter type None
        dst += 1
        raw[dst:dst + row_bytes] = rgba[src:src + row_bytes]
        dst += row_bytes
        src += row_bytes

    if compress_level == 0:
        return zlib.compress(bytes(raw), 0)
    compressor = zlib.compressobj(
        compress_level, zlib.DEFLATED, zlib.MAX_WBITS, 9,
        zlib.Z_DEFAULT_STRATEGY)
    return compressor.compress(bytes(raw)) + compressor.flush()


def _chunk(ctype: bytes, body: bytes) -> bytes:
    return (struct.pack(">I", len(body)) + ctype + body
            + struct.pack(">I", _crc32_chunk(ctype, body)))


def _difference_bbox(current: bytes, previous: bytes,
                     width: int, height: int
                     ) -> Optional[Tuple[int, int, int, int]]:
    """Return ``(x, y, w, h)`` pixel bbox of all RGBA sample differences.

    Comparison is on all four bytes, so differences in the RGB channels of
    fully transparent pixels are included.  Returns ``None`` when the two
    buffers are identical.
    """
    n_pixels = width * height
    if len(current) != n_pixels * 4 or len(previous) != n_pixels * 4:
        raise ValueError("RGBA buffer size mismatch in bbox calculation")
    if current == previous:
        return None

    row_bytes = width * 4
    changed_rows: List[int] = []
    for y in range(height):
        start = y * row_bytes
        if current[start:start + row_bytes] != previous[start:start + row_bytes]:
            changed_rows.append(y)

    if not changed_rows:  # pragma: no cover - bytes equality contradicts
        return None

    min_y = changed_rows[0]
    max_y = changed_rows[-1]
    min_x = width
    max_x = -1

    # On all supported platforms array('I') is four bytes; native byte order
    # does not matter because both buffers use the same byte order and each
    # aligned four-byte pixel is compared as one word.
    try:
        cur_words = array.array("I")
        prev_words = array.array("I")
        cur_words.frombytes(current)
        prev_words.frombytes(previous)
        if cur_words.itemsize != 4 or len(cur_words) != n_pixels:
            raise ValueError("array I is not 4-byte RGBA word")
        for y in changed_rows:
            base = y * width
            for x in range(width):
                if cur_words[base + x] != prev_words[base + x]:
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x
    except (ValueError, TypeError):  # pragma: no cover - exotic platform
        for y in changed_rows:
            base = y * row_bytes
            for x in range(width):
                o = base + x * 4
                if current[o:o + 4] != previous[o:o + 4]:
                    if x < min_x:
                        min_x = x
                    if x > max_x:
                        max_x = x

    if max_x < 0:  # pragma: no cover
        return None
    return min_x, min_y, max_x - min_x + 1, max_y - min_y + 1


def _extract_rectangle(rgba: bytes, width: int,
                       x: int, y: int, w: int, h: int) -> bytes:
    out = bytearray(w * h * 4)
    row_bytes = width * 4
    rect_row = w * 4
    for row in range(h):
        src_off = ((y + row) * width + x) * 4
        dst_off = row * rect_row
        out[dst_off:dst_off + rect_row] = rgba[src_off:src_off + rect_row]
    return bytes(out)


# ---------------------------------------------------------------------------
# Publisher class (optional builder-style API)
# ---------------------------------------------------------------------------

class ApngPublisher:
    """Builder-style wrapper around :func:`publish_apng`.

    Example::

        publisher = ApngPublisher("out.apng", cover_stream, loops=0)
        publisher.add_frame(frame_stream_1, Fraction(1, 10))
        publisher.add_frame(frame_stream_2, (1, 20))
        path = publisher.publish()
    """

    def __init__(self, output_path: Any, cover: Any = None, *,
                 loops: Any = 0, compress_level: int = 9,
                 small_patch_ratio: float = 0.25):
        self.output_path = output_path
        self.cover = cover
        self.loops = normalize_loop_count(loops)
        self.compress_level = compress_level
        self.small_patch_ratio = small_patch_ratio
        self.frames: List[FrameSpec] = []

    def set_cover(self, cover: Any) -> "ApngPublisher":
        self.cover = cover
        return self

    add_cover = set_cover

    def add_frame(self, image: Any, delay: Any) -> "ApngPublisher":
        self.frames.append(FrameSpec(image, delay))
        return self

    add = add_frame
    submit = add_frame
    append = add_frame

    def save(self) -> PublishResult:
        return self.publish()

    write = save

    def publish(self) -> PublishResult:
        if self.cover is None:
            raise ApngPublishError("发布前必须通过构造参数或 set_cover() 提供封面",
                                   CODE_NO_FRAMES, PublishTarget.cover())
        return publish_apng(
            self.output_path, self.cover, self.frames,
            loops=self.loops, compress_level=self.compress_level,
            small_patch_ratio=self.small_patch_ratio)


Publisher = ApngPublisher


# ---------------------------------------------------------------------------
# Main publication entry
# ---------------------------------------------------------------------------

def _coerce_frame(item: Any, index: int,
                  delay_override: Any = None) -> FrameSpec:
    if isinstance(item, FrameSpec):
        if delay_override is not None:
            return FrameSpec(item.image, delay_override)
        return item

    image: Any = None
    delay: Any = delay_override

    if hasattr(item, "image") and hasattr(item, "delay"):
        image = getattr(item, "image")
        delay = getattr(item, "delay")
        if delay_override is not None:
            delay = delay_override
    elif isinstance(item, Mapping):
        for key in ("stream", "file", "path", "png", "source", "image",
                    "upload", "data"):
            if key in item:
                image = item[key]
                break
        for key in ("delay", "duration", "dwell", "hold", "seconds", "time"):
            if key in item:
                delay = item[key]
                break
        if delay_override is not None:
            delay = delay_override
    elif isinstance(item, (tuple, list)):
        if len(item) == 2:
            a, b = item
            a_delay = _looks_like_delay(a)
            b_delay = _looks_like_delay(b)
            if a_delay and not b_delay:
                image, delay = b, a
            else:
                image, delay = a, b
        elif len(item) == 1:
            image = item[0]
        else:
            raise ApngPublishError(
                "第 %d 帧规格必须是 (PNG来源, 停留时间) 二元组" % (index + 1),
                CODE_READ_ERROR, PublishTarget.frame(index))
    else:
        image = item

    if image is None:
        raise ApngPublishError(
            "第 %d 帧缺少 PNG 来源" % (index + 1),
            CODE_READ_ERROR, PublishTarget.frame(index))
    if delay is None:
        raise ApngPublishError(
            "第 %d 帧缺少停留时间" % (index + 1),
            CODE_DELAY, PublishTarget.frame(index))

    try:
        return FrameSpec(image, delay)
    except (TypeError, ValueError) as exc:
        raise ApngPublishError(
            "第 %d 帧停留时间无效：%s" % (index + 1, exc),
            CODE_DELAY, PublishTarget.frame(index), cause=exc) from exc


def _looks_like_delay(value: Any) -> bool:
    if isinstance(value, (Fraction, str)) or _is_real_number(value):
        return True
    if isinstance(value, Mapping):
        return any(k in value for k in ("delay", "duration", "num", "numerator"))
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return all(_is_real_number(v) or isinstance(v, Fraction)
                   for v in value)
    return False


def publish_apng(output_path: Any,
                 cover: Any,
                 frames: Optional[Iterable[Any]] = None,
                 delays: Any = None,
                 loops: Any = None,
                 *,
                 loop: Any = None,
                 loop_count: Any = None,
                 num_plays: Any = None,
                 repeat: Any = None,
                 compress_level: int = 9,
                 small_patch_ratio: float = 0.25) -> PublishResult:
    """Publish cover + ordered static RGBA8 frames as an atomic APNG file.

    Parameters
    ----------
    output_path:
        Destination APNG path.  The final path is replaced atomically only
        after the complete file has been written and closed successfully.
    cover:
        Binary stream, ``bytes``, or path to the standalone cover PNG.
    frames:
        Ordered frame specifications.  Each is a ``FrameSpec``, a
        ``(png_source, delay)`` pair, a mapping, or a bare PNG source when
        *delays* is supplied.
    delays:
        Optional parallel sequence of delay specifications for bare frame
        sources.  For call-style compatibility, a plain integer in this
        fourth positional slot is also accepted as the loop count
        (``publish_apng(path, cover, frames, 0)``).
    loops:
        APNG ``num_plays``, also accepted as the fifth positional argument
        for ``(path, cover, bare_frames, delays, loops)``.  Defaults to
        ``0`` (infinite loop).  The ``loop`` / ``loop_count`` / ``num_plays``
        / ``repeat`` keyword aliases are equivalent.
    compress_level:
        zlib level for every encoded image datastream.

    Returns
    -------
    PublishResult
        A ``str`` subclass containing the destination path and metadata.
    """
    if frames is None:
        frames = []
    if not (0.0 <= float(small_patch_ratio) <= 1.0):
        raise ValueError("small_patch_ratio must be in [0, 1]")
    if not (0 <= int(compress_level) <= 9):
        raise ValueError("compress_level must be in 0..9")

    positional_loop: Any = None
    if isinstance(delays, bool):
        raise ApngPublishError("loop count must be an integer, not bool",
                               CODE_DELAY)
    if isinstance(delays, int):
        positional_loop = delays
        delays = None
    elif isinstance(delays, Fraction) and delays.denominator == 1:
        positional_loop = delays.numerator
        delays = None

    loop_value = loops
    for candidate in (loop, loop_count, num_plays, repeat, positional_loop):
        if candidate is not None:
            loop_value = candidate
            break
    try:
        loop_count_value = normalize_loop_count(loop_value)
    except (TypeError, ValueError) as exc:
        raise ApngPublishError(str(exc), CODE_DELAY) from exc

    raw_frame_items = list(frames)
    if delays is not None:
        delays = list(delays)
        if len(delays) != len(raw_frame_items):
            raise ApngPublishError(
                "帧数量 %d 与停留时间数量 %d 不一致"
                % (len(raw_frame_items), len(delays)), CODE_DELAY)

    specs: List[FrameSpec] = []
    for i, item in enumerate(raw_frame_items):
        override = delays[i] if delays is not None else None
        specs.append(_coerce_frame(item, i, override))

    if not specs:
        raise ApngPublishError(
            "至少需要提交一个待播放帧；封面只作为旧阅读器默认图，"
            "不构成动画帧", CODE_NO_FRAMES)

    final_path = os.path.abspath(os.fspath(output_path))
    parent = os.path.dirname(final_path) or "."
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        raise ApngPublishError(
            "无法创建成片目录 %s：%s" % (parent, exc),
            CODE_OUTPUT_ERROR) from exc

    cover_target = PublishTarget.cover()
    try:
        cover_w, cover_h, cover_rgba = decode_png_rgba8(cover)
    except _PngParseError as exc:
        raise ApngPublishError(exc.message, exc.code, cover_target,
                               cause=exc) from exc
    except (OSError, TypeError, ValueError) as exc:
        raise ApngPublishError(
            "封面 PNG 读取失败：%s: %s" % (type(exc).__name__, exc),
            CODE_READ_ERROR, cover_target, cause=exc) from exc

    cover_payload = encode_rgba_png_datastream(
        cover_rgba, cover_w, cover_h, compress_level)

    stage_fd, stage_path = tempfile.mkstemp(
        prefix=".apng-publish-", suffix=".tmp", dir=parent)
    replaced = False
    try:
        with os.fdopen(stage_fd, "wb") as out:
            out.write(PNG_SIGNATURE)
            out.write(_chunk(T_IHDR, struct.pack(
                ">IIBBBBB", cover_w, cover_h, 8, 6, 0, 0, 0)))
            out.write(_chunk(T_acTL, struct.pack(
                ">II", len(specs), loop_count_value)))
            # Standalone default image / cover.  There is intentionally no
            # fcTL before this IDAT: the cover is not an animation frame and
            # has no display duration.
            out.write(_chunk(T_IDAT, cover_payload))

            sequence = 0
            # Canvas at the start of the first APNG frame is transparent black.
            backdrop = b"\x00" * (cover_w * cover_h * 4)

            for i, spec in enumerate(specs):
                target = PublishTarget.frame(i)
                try:
                    width, height, rgba = decode_png_rgba8(spec.image)
                except _PngParseError as exc:
                    raise ApngPublishError(exc.message, exc.code, target,
                                           cause=exc) from exc
                except (OSError, TypeError, ValueError) as exc:
                    raise ApngPublishError(
                        "%s PNG 读取失败：%s: %s"
                        % (target.label, type(exc).__name__, exc),
                        CODE_READ_ERROR, target, cause=exc) from exc

                if width != cover_w or height != cover_h:
                    raise ApngPublishError(
                        "%s 尺寸为 %dx%d，与封面/画布尺寸 %dx%d 不一致；"
                        "所有输入必须是同尺寸全画布 RGBA8 PNG"
                        % (target.label, width, height,
                           cover_w, cover_h),
                        CODE_DIMENSION_MISMATCH, target)

                bbox = _difference_bbox(rgba, backdrop, cover_w, cover_h)
                if bbox is None:
                    # Every sample already matches the current canvas.  Still
                    # emit the required fcTL/fdAT pair so this frame keeps
                    # its exact independent dwell time and ordering.
                    x = y = 0
                    rect_w = rect_h = 1
                    rect_rgba = rgba[:4]
                    dispose = DISPOSE_NONE
                else:
                    x, y, rect_w, rect_h = bbox
                    rect_rgba = _extract_rectangle(
                        rgba, cover_w, x, y, rect_w, rect_h)
                    area = rect_w * rect_h
                    canvas_area = cover_w * cover_h
                    is_last_frame = (i + 1 == len(specs))
                    # Small local edits are transient patches over the anchor
                    # canvas.  DISPOSE_PREVIOUS returns that anchor before the
                    # next frame, allowing every moving 32x32 corner edit to be
                    # stored as only its own block.  Large changes are made
                    # persistent keyframes.  The final frame is left persistent
                    # so a player that stops after one play retains its picture.
                    transient = (not is_last_frame and
                                 area <= int(canvas_area * small_patch_ratio))
                    dispose = (DISPOSE_PREVIOUS if transient
                               else DISPOSE_NONE)

                delay_num, delay_den = spec.delay_pair
                fctl_body = struct.pack(
                    ">IIIIIHHBB", sequence, rect_w, rect_h, x, y,
                    delay_num, delay_den, dispose, BLEND_SOURCE)
                out.write(_chunk(T_fcTL, fctl_body))
                sequence += 1

                frame_payload = encode_rgba_png_datastream(
                    rect_rgba, rect_w, rect_h, compress_level)
                fdat_body = struct.pack(">I", sequence) + frame_payload
                out.write(_chunk(T_fdAT, fdat_body))
                sequence += 1

                if dispose == DISPOSE_NONE:
                    # A persistent SOURCE frame leaves the decoded target as
                    # the canvas at the next frame's start.
                    backdrop = rgba
                # DISPOSE_PREVIOUS restores the pre-frame rectangle after the
                # dwell; outside the rectangle nothing changed, so the start
                # canvas for the next frame remains the old backdrop.

            out.write(_chunk(T_IEND, b""))
            out.flush()
            try:
                os.fsync(out.fileno())
            except OSError:
                pass

        try:
            os.chmod(stage_path, 0o644)
        except OSError:
            pass
        os.replace(stage_path, final_path)
        replaced = True

        # Best-effort directory fsync makes the atomic rename durable.
        try:
            dir_fd = os.open(parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass

        size = os.path.getsize(final_path)
        return PublishResult(
            final_path,
            frame_count=len(specs),
            width=cover_w,
            height=cover_h,
            size=size,
            size_mib=round(size / MEBIBYTE, 6),
            loops=loop_count_value,
            delays=[list(s.delay_pair) for s in specs],
            total_duration_seconds=float(
                sum((s.duration for s in specs), Fraction(0))),
        )
    except BaseException:
        if not replaced:
            try:
                os.unlink(stage_path)
            except OSError:
                pass
        raise


# Descriptive aliases.
publish = publish_apng
publish_streams = publish_apng
create_apng = publish_apng
build_apng = publish_apng
write_apng = publish_apng
make_apng = publish_apng
release_apng = publish_apng
apng_publish = publish_apng


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def _parse_cli_delay(value: str) -> Any:
    return value


def _parse_spec_value(spec: str) -> Tuple[str, str]:
    # Accept PATH:DELAY or PATH=DELAY.  Split on the last ':' so Windows-like
    # drive letters are not an issue in the common Linux deployment.
    for sep in (":", "="):
        if sep in spec:
            path, delay = spec.rsplit(sep, 1)
            return path, delay
    raise argparse.ArgumentTypeError(
        "--spec must be PATH:DELAY or PATH=DELAY, got %r" % spec)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="apng_publish",
        description="把封面和按序提交的静态 RGBA8 PNG 帧发布为带封面的 APNG。")
    parser.add_argument("output", help="成片 APNG 路径（成功后原子替换）")
    parser.add_argument("cover", help="封面静态 RGBA8 PNG 路径")
    parser.add_argument("frames", nargs="*",
                        help="按放映次序排列的帧 PNG 路径")
    parser.add_argument("--delay", action="append", default=[],
                        help="与位置帧一一对应的正分数秒，如 1/10 或 0.1")
    parser.add_argument("--delays", default=None,
                        help="逗号分隔的停留时间，顺序对应位置帧")
    parser.add_argument("--spec", action="append", default=[],
                        type=_parse_spec_value,
                        help="可重复的 PATH:DELAY 帧规格，按出现顺序追加")
    parser.add_argument("--loops", "--loop", dest="loops", type=int, default=0,
                        help="APNG 循环次数；0（默认）表示无限循环")
    parser.add_argument("--level", type=int, default=9,
                        help="zlib 压缩级别 0..9（默认 9）")
    parser.add_argument("--json", action="store_true",
                        help="成功后输出 JSON 元数据")
    args = parser.parse_args(argv)

    delays: List[Any] = []
    if args.delays is not None:
        delays.extend(x.strip() for x in args.delays.split(",") if x.strip())
    delays.extend(args.delay)

    specs: List[Tuple[Any, Any]] = []
    if args.frames:
        if len(delays) != len(args.frames):
            print("错误：位置帧数量 %d 与 --delay/--delays 数量 %d 不一致"
                  % (len(args.frames), len(delays)), file=sys.stderr)
            return 2
        specs.extend(zip(args.frames, delays))
    elif delays:
        print("错误：提供了停留时间但没有位置帧路径", file=sys.stderr)
        return 2

    for path, delay in args.spec:
        specs.append((path, delay))

    if not specs:
        print("错误：至少需要一个帧（位置帧或 --spec）", file=sys.stderr)
        return 2

    try:
        result = publish_apng(
            args.output, args.cover, specs, loops=args.loops,
            compress_level=args.level)
    except ApngPublishError as exc:
        print("APNG 发布失败：", file=sys.stderr)
        print("  %s" % exc, file=sys.stderr)
        return 2
    except (OSError, TypeError, ValueError) as exc:
        print("发布入口错误：%s: %s" % (type(exc).__name__, exc),
              file=sys.stderr)
        return 3

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print("已发布 APNG：%s" % result.path)
        print("画布：%dx%d；帧：%d；循环：%d；大小：%d 字节 (%.3f MiB)"
              % (result.metadata["width"], result.metadata["height"],
                 result.metadata["frame_count"], result.metadata["loops"],
                 result.size, result.size / MEBIBYTE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
