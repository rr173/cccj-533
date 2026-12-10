#!/usr/bin/env python3
"""
atlas_restore.py -- streaming restoration entry for packed RGBA16 atlases.

The material library keeps only the packed PNG atlas and the packing
manifest.  This module restores every selected manifest entry into its own
standalone RGBA16 PNG:

* the source atlas is a static RGBA 16-bit PNG (color type 6, bit depth 16),
  either plain scan order or Adam7 interlaced;
* the binary stream may perform short reads and is never seeked or re-read;
* every chunk is framed and CRC-checked, the whole zlib image datastream is
  decompressed, every scanline is length- and filter-validated and the
  IEND / trailing-byte rules are enforced -- including regions that no
  manifest entry selects;
* decoding is streaming: only the per-entry output canvases (each at most
  the declared original size) and a couple of scanline buffers are resident,
  so a 4096x4096 Adam7 atlas with a single >64 MiB IDAT stays inside the
  64 MiB process RSS budget;
* source rectangle samples are copied verbatim (all four big-endian 16-bit
  channels, including RGB where alpha is zero);
* rectangles packed with a 90-degree clockwise rotation are rotated back;
  trimmed-away areas are filled with transparent black (0, 0, 0, 0);
* the target directory is published atomically (staging directory + rename)
  only after the whole source image has passed every check and all outputs
  are written.  Any invalid manifest or bad image raises
  :class:`AtlasRestoreError` and leaves no target directory or partial
  files; the module keeps no per-call global state, so the same process can
  immediately serve a later valid request.

Primary entry::

    from atlas_restore import restore_atlas
    paths = restore_atlas(stream, entries, "/path/to/out")

``entries`` is a list of mappings; the canonical schema is::

    {
      "name": "hero.png",          # distinct single *.png file name
      "rect": [x, y, w, h],        # rectangle on the atlas (top-left origin)
      "rotated": true,             # rect was rotated 90 CW while packing
      "width": 128, "height": 96,  # original image dimensions
      "crop_x": 3, "crop_y": 5     # cropped content top-left in original
    }

A broad set of alternative key names / flat layouts is accepted (see
:func:`normalize_entries`).  The command line is::

    python3 atlas_restore.py ATLAS.png MANIFEST.json OUT_DIR [--json]
"""

from __future__ import annotations

import os
import struct
import sys
import zlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:  # io is always available; imported here so the module stays lean.
    import io
except ImportError:  # pragma: no cover
    io = None  # type: ignore[assignment]


__version__ = "1.0.0"

__all__ = [
    "AtlasRestoreError",
    "RestoreError",
    "restore_atlas",
    "restore",
    "restore_assets",
    "restore_materials",
    "restore_sprites",
    "unpack_atlas",
    "unpack",
    "extract_atlas",
    "extract",
    "recover_atlas",
    "recover",
    "restore_atlas_assets",
    "atlas_to_sprites",
    "split_atlas",
    "atlas_restore",
    "normalize_entries",
    "main",
]


# ---------------------------------------------------------------------------
# PNG constants
# ---------------------------------------------------------------------------

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

T_IHDR = b"IHDR"
T_IDAT = b"IDAT"
T_IEND = b"IEND"

# Adam7 passes: (xstart, ystart, xstep, ystep), PNG clause 8.2.
ADAM7: Tuple[Tuple[int, int, int, int], ...] = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)

# We read the underlying stream in bounded blocks and never buffer a whole
# chunk (a single IDAT may be far larger than 64 MiB).
READ_BLOCK = 1 << 16
DECOMPRESS_CAP = 1 << 19
STAGE_IDAT_FLUSH = 1 << 20

BYTES_PER_PIXEL_RGBA16 = 8


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class AtlasRestoreError(ValueError):
    """Raised when the manifest or the source PNG fails the strict contract.

    Subclasses :class:`ValueError` so callers using ``pytest.raises(ValueError)``
    or generic input-error handling still catch it.  ``code`` is a stable
    machine-readable category; ``reason`` is a human-readable (Chinese)
    explanation that always names the violated rule.  The target directory
    is never left behind when this is raised.
    """

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason

    def __str__(self) -> str:  # pragma: no cover - trivial
        return "[%s] %s" % (self.code, self.reason)


# Convenience alias.
RestoreError = AtlasRestoreError


class _Truncated(Exception):
    """Internal: a read could not supply the requested number of bytes."""

    def __init__(self, expected: int, got: int):
        super().__init__("truncated: expected %d, got %d" % (expected, got))
        self.expected = expected
        self.got = got


# ---------------------------------------------------------------------------
# Manifest normalization
# ---------------------------------------------------------------------------

_TRUE_TOKENS = {
    "true", "1", "yes", "y", "on", "cw", "clockwise",
    "90", "90cw", "rot90", "rotate90",
    "顺时针", "顺时针90", "顺时针旋转", "已顺时针旋转", "旋转90",
    "打包旋转", "已旋转", "是", "真",
}
_FALSE_TOKENS = {
    "false", "0", "no", "n", "off", "none", "",
    "不旋转", "否", "假",
}


class _Entry:
    __slots__ = (
        "name", "rx", "ry", "rw", "rh", "rotated",
        "ow", "oh", "cx", "cy", "cw", "ch",
    )

    def __init__(self, name: str, rx: int, ry: int, rw: int, rh: int,
                 rotated: bool, ow: int, oh: int, cx: int, cy: int):
        self.name = name
        self.rx = rx
        self.ry = ry
        self.rw = rw
        self.rh = rh
        self.rotated = rotated
        self.ow = ow
        self.oh = oh
        self.cx = cx
        self.cy = cy
        # Cropped content dimensions.  A 90-degree CW pack swaps the crop
        # axes: atlas rect (rw x rh) == (crop height x crop width).
        if rotated:
            self.cw = rh
            self.ch = rw
        else:
            self.cw = rw
            self.ch = rh

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return ("_Entry(%r rect=%d,%d,%d,%d rotated=%s original=%dx%d "
                "crop@%d,%d crop=%dx%d)" % (
                    self.name, self.rx, self.ry, self.rw, self.rh,
                    self.rotated, self.ow, self.oh, self.cx, self.cy,
                    self.cw, self.ch))


def _field(raw: Any, *keys: str) -> Any:
    """Fetch the first present field from a mapping or attribute object."""
    for key in keys:
        try:
            if isinstance(raw, dict):
                if key in raw:
                    return raw[key]
            elif hasattr(raw, key):
                return getattr(raw, key)
        except Exception:  # pragma: no cover - defensive
            continue
    return None


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise AtlasRestoreError("manifest", "清单字段 %s 必须是整数，实际为 %r"
                                % (what, value))
    if isinstance(value, str):
        text = value.strip()
        try:
            return int(text, 10)
        except ValueError:
            try:
                f = float(text)
            except ValueError:
                f = None
            if f is not None and f.is_integer():
                return int(f)
    raise AtlasRestoreError("manifest", "清单字段 %s 必须是整数，实际为 %r"
                            % (what, value))


def _parse_rotation(value: Any, what: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        iv = int(value)
        if float(value) != iv:
            raise AtlasRestoreError("manifest",
                                    "条目 %s 的旋转角度必须是 0 或 90（顺时针），"
                                    "实际为 %r" % (what, value))
        if iv == 0:
            return False
        if iv == 90:
            return True
        raise AtlasRestoreError(
            "manifest",
            "条目 %s 仅支持“打包时顺时针旋转 90°”这一种旋转，"
            "收到角度 %d；请用布尔字段 rotated=true 表示" % (what, iv))
    if isinstance(value, str):
        token = value.strip().lower().replace(" ", "").replace("°", "")
        if token in _TRUE_TOKENS:
            return True
        if token in _FALSE_TOKENS:
            return False
    raise AtlasRestoreError(
        "manifest",
        "条目 %s 的旋转标记无法识别：%r（应为布尔值，或 0/90 表示"
        "是否曾顺时针旋转 90° 打包）" % (what, value))


def _parse_box(value: Any, what: str) -> Tuple[int, int, int, int]:
    """Parse a rectangle as [x, y, w, h] or a mapping."""
    if isinstance(value, (list, tuple)):
        if len(value) != 4:
            raise AtlasRestoreError(
                "manifest", "条目 %s 的矩形必须是 [x, y, 宽, 高] 四个整数，"
                "实际长度为 %d：%r" % (what, len(value), value))
        x, y, w, h = [_as_int(v, what + " 矩形") for v in value]
        return x, y, w, h
    if isinstance(value, dict):
        x = _field(value, "x", "left", "rx", "rect_x", "atlas_x")
        y = _field(value, "y", "top", "ry", "rect_y", "atlas_y")
        w = _field(value, "width", "w", "rect_width", "rect_w", "rw",
                   "atlas_w")
        h = _field(value, "height", "h", "rect_height", "rect_h", "rh",
                   "atlas_h")
        if x is None or y is None or w is None or h is None:
            raise AtlasRestoreError(
                "manifest", "条目 %s 的矩形对象必须包含 x/y/width/height"
                "（或 x/y/w/h），实际为 %r" % (what, value))
        return (_as_int(x, what + " 矩形 x"), _as_int(y, what + " 矩形 y"),
                _as_int(w, what + " 矩形宽"), _as_int(h, what + " 矩形高"))
    raise AtlasRestoreError(
        "manifest", "条目 %s 的矩形必须是 [x,y,w,h] 或包含 x/y/w/h 的对象，"
        "实际为 %r" % (what, value))


def _first_int(raw: Any, keys: Sequence[str], what: str,
               default: Optional[int] = None) -> Optional[int]:
    for key in keys:
        value = _field(raw, key)
        if value is not None:
            return _as_int(value, what + "（字段 %s）" % key)
    return default


def _parse_xy_pair(value: Any, what: str) -> Optional[Tuple[int, int]]:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise AtlasRestoreError("manifest",
                                    "条目 %s 的坐标必须是 [x, y] 两个整数：%r"
                                    % (what, value))
        return _as_int(value[0], what + " x"), _as_int(value[1], what + " y")
    if isinstance(value, dict):
        x = _field(value, "x", "left", "cx", "crop_x")
        y = _field(value, "y", "top", "cy", "crop_y")
        if x is None or y is None:
            raise AtlasRestoreError("manifest",
                                    "条目 %s 的坐标对象必须包含 x/y：%r"
                                    % (what, value))
        return _as_int(x, what + " x"), _as_int(y, what + " y")
    raise AtlasRestoreError("manifest",
                            "条目 %s 的坐标无法识别：%r" % (what, value))


def _validate_name(name: Any, seen: set) -> str:
    if not isinstance(name, str):
        raise AtlasRestoreError("manifest",
                                "条目的文件名必须是字符串，实际为 %r"
                                % type(name).__name__)
    if name == "":
        raise AtlasRestoreError("manifest", "存在没有文件名的清单条目")
    if "\x00" in name:
        raise AtlasRestoreError("manifest", "文件名 %r 含有 NUL 字符" % name)
    if "/" in name or "\\" in name:
        raise AtlasRestoreError(
            "manifest",
            "文件名 %r 不是单个文件名：不得包含路径分隔符（/ 或 \\）" % name)
    if name in (".", ".."):
        raise AtlasRestoreError("manifest", "文件名 %r 非法" % name)
    if not name.endswith(".png"):
        raise AtlasRestoreError(
            "manifest",
            "文件名 %r 必须是各不相同的单个 .png 文件名（以 .png 结尾）" % name)
    if name in seen:
        raise AtlasRestoreError("manifest",
                                "文件名重复：%r；所有条目必须使用各不相同的"
                                " .png 文件名" % name)
    seen.add(name)
    return name


def normalize_entry(raw: Any, index: int, seen_names: set) -> _Entry:
    what = "第 %d 个条目" % (index + 1)
    if raw is None or (not isinstance(raw, dict) and not hasattr(raw, "get")
                       and not hasattr(raw, "__dict__")):
        raise AtlasRestoreError("manifest",
                                "%s 必须是字段映射，实际为 %r"
                                % (what, type(raw).__name__))

    name = _field(raw, "name", "filename", "file_name", "file", "output",
                  "output_name", "png", "png_name", "asset", "asset_name",
                  "sprite", "id", "文件名", "名称", "素材名", "图片名")
    name = _validate_name(name, seen_names)
    what = "条目 %r" % name

    # --- atlas rectangle --------------------------------------------------
    box: Optional[Tuple[int, int, int, int]] = None
    for key in ("rect", "rectangle", "atlas_rect", "source_rect",
                "pack_rect", "rect_box", "box", "bounds", "region",
                "frame", "atlas", "source",
                "矩形", "图集矩形", "源矩形", "打包矩形", "区域", "图集区域"):
        value = _field(raw, key)
        if value is not None:
            box = _parse_box(value, what + " 的图集矩形（%s）" % key)
            break
    if box is None:
        rx = _first_int(raw, ("rect_x", "rx", "atlas_x", "source_x",
                              "src_x", "pack_x", "矩形x", "矩形左上角x"),
                        what + " 矩形 x", 0)
        ry = _first_int(raw, ("rect_y", "ry", "atlas_y", "source_y",
                              "src_y", "pack_y", "矩形y", "矩形左上角y"),
                        what + " 矩形 y", 0)
        rw = _first_int(raw, ("rect_width", "rect_w", "rw", "atlas_w",
                              "source_w", "src_w", "pack_w", "w",
                              "矩形宽", "矩形宽度"),
                        what + " 矩形宽")
        rh = _first_int(raw, ("rect_height", "rect_h", "rh", "atlas_h",
                              "source_h", "src_h", "pack_h", "h",
                              "矩形高", "矩形高度"),
                        what + " 矩形高")
        if rw is None or rh is None:
            # Last-resort layout: plain width/height describe the rectangle
            # while the original size uses original_width / ow / ...
            if _field(raw, "original_width", "orig_width", "original_w",
                      "orig_w", "ow", "canvas_width", "image_width") is not None \
                    and _field(raw, "original_height", "orig_height",
                               "original_h", "orig_h", "oh",
                               "canvas_height", "image_height") is not None:
                rw = _as_int(_field(raw, "width"), what + " 矩形宽")
                rh = _as_int(_field(raw, "height"), what + " 矩形高")
                rx = _first_int(raw, ("x", "left"), what + " 矩形 x", 0)
                ry = _first_int(raw, ("y", "top"), what + " 矩形 y", 0)
            else:
                raise AtlasRestoreError(
                    "manifest",
                    "%s 缺少图集矩形：需要 rect=[x,y,w,h]，或 "
                    "x/y/w/h（或 rx/ry/rw/rh）字段" % what)
        box = (rx or 0, ry or 0, rw, rh)
    rx, ry, rw, rh = box
    if rw <= 0 or rh <= 0:
        raise AtlasRestoreError("manifest",
                                "%s 的图集矩形宽高必须为正整数，得到 %dx%d"
                                % (what, rw, rh))
    if rx < 0 or ry < 0:
        raise AtlasRestoreError("manifest",
                                "%s 的图集矩形坐标不能为负：%d,%d"
                                % (what, rx, ry))

    # --- original image dimensions ---------------------------------------
    ow = _first_int(raw, (
        "original_width", "orig_width", "original_w", "orig_w",
        "canvas_width", "image_width", "original_pixel_width", "ow",
        "width", "原图宽", "原图宽度", "原图宽"), what + " 原图宽")
    oh = _first_int(raw, (
        "original_height", "orig_height", "original_h", "orig_h",
        "canvas_height", "image_height", "original_pixel_height", "oh",
        "height", "原图高", "原图高度", "原图高"), what + " 原图高")
    size_pair = _parse_xy_pair(_field(raw, "original_size", "orig_size",
                                      "size", "canvas_size", "原图尺寸",
                                      "原图大小"),
                               what + " 原图尺寸")
    if size_pair is not None:
        if ow is None:
            ow = size_pair[0]
        if oh is None:
            oh = size_pair[1]
    if ow is None or oh is None:
        raise AtlasRestoreError(
            "manifest",
            "%s 缺少原图宽高：需要 width/height（或 original_width/"
            "original_height、ow/oh、size=[w,h]）" % what)
    if ow <= 0 or oh <= 0:
        raise AtlasRestoreError("manifest",
                                "%s 的原图尺寸必须为正整数，得到 %dx%d"
                                % (what, ow, oh))

    # --- cropped content top-left in the original ------------------------
    cx = _first_int(raw, ("crop_x", "crop_left", "crop_origin_x",
                          "crop_offset_x", "origin_x", "offset_x",
                          "position_x", "pos_x", "cropX", "left", "x",
                          "crop_left_x", "裁剪x", "裁剪左上角x",
                          "裁后内容x", "裁后左上角x"),
                    what + " 裁后内容左上角 x", 0)
    cy = _first_int(raw, ("crop_y", "crop_top", "crop_origin_y",
                          "crop_offset_y", "origin_y", "offset_y",
                          "position_y", "pos_y", "cropY", "top", "y",
                          "crop_top_y", "裁剪y", "裁剪左上角y",
                          "裁后内容y", "裁后左上角y"),
                    what + " 裁后内容左上角 y", 0)
    for pair_key in ("crop", "crop_offset", "offset", "position", "crop_pos",
                     "裁剪", "裁剪偏移", "裁后位置", "左上角"):
        pair = _parse_xy_pair(_field(raw, pair_key),
                              what + " 的 %s" % pair_key)
        if pair is not None:
            cx, cy = pair
            break
    if cx < 0 or cy < 0:
        raise AtlasRestoreError(
            "manifest",
            "%s 的裁后内容左上角坐标不能为负：crop=(%d,%d)"
            % (what, cx, cy))

    # --- rotation flag ---------------------------------------------------
    rotated = _parse_rotation(_field(
        raw, "rotated", "rotate", "rotation", "rotated_cw", "rotate_cw",
        "cw_rotated", "packed_rotated", "is_rotated", "rotated_90",
        "rotate90", "clockwise", "is_cw",
        "旋转", "是否旋转", "顺时针旋转", "已顺时针旋转", "旋转90",
        "打包旋转", "顺时针90"), what)

    entry = _Entry(name, rx, ry, rw, rh, rotated, ow, oh, cx, cy)

    # The restored crop (after undoing the pack rotation) must lie wholly
    # inside the declared original canvas.
    if cx + entry.cw > ow or cy + entry.ch > oh:
        raise AtlasRestoreError(
            "manifest",
            "%s 还原后的内容范围 x=[%d,%d) y=[%d,%d) 超出原图 %dx%d"
            "（crop 左上角=(%d,%d)，裁后尺寸=%dx%d，旋转=%s）"
            % (what, cx, cx + entry.cw, cy, cy + entry.ch, ow, oh,
               cx, cy, entry.cw, entry.ch,
               "顺时针90打包" if rotated else "未旋转"))
    return entry


def _load_manifest_file(path: str) -> Any:
    import json
    with open(os.fspath(path), "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_entries(entries: Any) -> List[_Entry]:
    """Validate and canonicalize the manifest group.

    Accepts a list of entry mappings, a JSON manifest mapping (list under
    ``entries``/``items``/... or a ``name -> spec`` mapping), a JSON text
    string, or a path to a JSON manifest file.
    """
    if isinstance(entries, (str, os.PathLike)):
        text = os.fspath(entries)
        stripped = text.lstrip()
        if stripped[:1] in ("[", "{"):
            import json
            entries = json.loads(text)
        else:
            entries = _load_manifest_file(text)

    if isinstance(entries, dict):
        # A single entry mapping passed directly (has both a file name and a
        # rectangle) is treated as a one-element group.
        has_name = _field(entries, "name", "filename", "file_name", "file",
                          "output", "png", "asset", "id",
                          "文件名", "名称", "素材名") is not None
        has_rect = _field(entries, "rect", "rectangle", "atlas_rect",
                          "source_rect", "box", "bounds", "region",
                          "矩形", "图集矩形", "源矩形") is not None
        if has_name and has_rect:
            entries = [entries]
        else:
            for key in ("entries", "items", "assets", "sprites", "materials",
                        "list", "data", "files", "manifest",
                        "条目", "清单", "素材", "资源", "图集条目", "恢复条目"):
                candidate = entries.get(key)
                if isinstance(candidate, list):
                    entries = candidate
                    break
            else:
                # Bare name -> entry-spec mapping.
                expanded: List[Any] = []
                for key, value in entries.items():
                    if isinstance(value, dict):
                        spec = dict(value)
                        spec.setdefault("name", key)
                        expanded.append(spec)
                    else:
                        raise AtlasRestoreError(
                            "manifest",
                            "清单对象的键 %r 对应的条目必须是字段映射" % key)
                entries = expanded

    if not isinstance(entries, (list, tuple)):
        # Also accept any other finite iterable (e.g. a generator).
        try:
            entries = list(entries)
        except TypeError:
            raise AtlasRestoreError(
                "manifest",
                "清单条目必须是列表（或含 entries 列表的清单对象），实际为 %r"
                % type(entries).__name__)
    if len(entries) == 0:
        raise AtlasRestoreError("manifest", "清单为空：至少需要一个条目")

    seen: set = set()
    result: List[_Entry] = []
    for index, raw in enumerate(entries):
        result.append(normalize_entry(raw, index, seen))
    return result


# ---------------------------------------------------------------------------
# Short-read tolerant, non-seekable binary reader with bounded read-ahead
# ---------------------------------------------------------------------------

class _Reader:
    """Read exactly from a binary stream; underlying ``read(n)`` may short
    read.  Never seeks and never re-reads.  A small internal buffer turns
    many tiny framing reads into bounded block reads."""

    __slots__ = ("f", "buf")

    def __init__(self, stream: Any):
        self.f = stream
        self.buf = bytearray()

    def _refill(self) -> int:
        try:
            try:
                chunk = self.f.read(READ_BLOCK)
            except TypeError:
                # Minimal stream implementing only read() with no size arg.
                chunk = self.f.read()
        except OSError as exc:
            raise AtlasRestoreError(
                "stream", "读取图集二进制流时发生 I/O 错误：%s: %s"
                % (type(exc).__name__, exc))
        if chunk is None:
            return 0
        if isinstance(chunk, memoryview):
            chunk = chunk.tobytes()
        elif not isinstance(chunk, (bytes, bytearray)):
            raise AtlasRestoreError(
                "stream",
                "二进制流的 read() 返回了不支持的类型 %r" % type(chunk))
        if len(chunk):
            self.buf.extend(chunk)
        return len(chunk)

    def read_exact(self, n: int) -> bytes:
        if n < 0:
            raise ValueError("negative read length")
        while len(self.buf) < n:
            if self._refill() == 0:
                break
        if len(self.buf) < n:
            got = len(self.buf)
            raise _Truncated(n, got)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def read_some(self, max_n: int) -> bytes:
        if max_n <= 0:
            return b""
        if not self.buf:
            self._refill()
        if not self.buf:
            return b""
        k = min(max_n, len(self.buf))
        out = bytes(self.buf[:k])
        del self.buf[:k]
        return out


# ---------------------------------------------------------------------------
# Adam7 plan and filter reversal
# ---------------------------------------------------------------------------

def _build_plan(width: int, height: int, interlace: int
                ) -> List[Tuple[int, int, int, int, int, int]]:
    """Ordered scanline descriptors.

    Each descriptor is ``(pass, y, x0, dx, npx, line_len)`` where the
    reconstructed pass row holds ``npx`` compact RGBA16 pixels at global
    atlas x = x0 + i*dx and global y = y; ``line_len`` includes the filter
    byte.
    """
    plan: List[Tuple[int, int, int, int, int, int]] = []
    if interlace == 0:
        line_len = 1 + width * BYTES_PER_PIXEL_RGBA16
        for y in range(height):
            plan.append((0, y, 0, 1, width, line_len))
        return plan

    for pass_index, (x0, y0, dx, dy) in enumerate(ADAM7):
        # PyPNG's adam7_generate skips a pass whose x start is at/beyond
        # the width; range(...) naturally yields no rows when y0 >= height.
        if x0 >= width:
            continue
        npx = (width - x0 + dx - 1) // dx
        line_len = 1 + npx * BYTES_PER_PIXEL_RGBA16
        for y in range(y0, height, dy):
            plan.append((pass_index, y, x0, dx, npx, line_len))
    return plan


def _unfilter(line: bytearray, offset: int, rb: int, ftype: int,
              prev: bytearray, cur: bytearray) -> None:
    """Reverse one PNG filter for an RGBA16 scanline.

    ``line[offset:offset+rb]`` is the filtered payload (filter byte already
    consumed); reconstructed bytes are written to ``cur[0:rb]``.  Arithmetic
    is unsigned byte modulo 256 per PNG clause 9.
    """
    bpp = BYTES_PER_PIXEL_RGBA16  # 8 bytes per complete RGBA16 pixel
    if ftype == 0:
        cur[0:rb] = line[offset:offset + rb]
        return

    if ftype == 1:  # Sub
        head = min(bpp, rb)
        for i in range(head):
            cur[i] = line[offset + i]
        for i in range(bpp, rb):
            cur[i] = (line[offset + i] + cur[i - bpp]) & 0xFF
        return

    if ftype == 2:  # Up
        for i in range(rb):
            cur[i] = (line[offset + i] + prev[i]) & 0xFF
        return

    if ftype == 3:  # Average
        for i in range(rb):
            a = cur[i - bpp] if i >= bpp else 0
            b = prev[i]
            cur[i] = (line[offset + i] + ((a + b) >> 1)) & 0xFF
        return

    # ftype == 4: Paeth
    for i in range(rb):
        if i >= bpp:
            a = cur[i - bpp]
            c = prev[i - bpp]
        else:
            a = 0
            c = 0
        b = prev[i]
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
        cur[i] = (line[offset + i] + pr) & 0xFF


# ---------------------------------------------------------------------------
# Streaming decode + selective extraction
# ---------------------------------------------------------------------------

class _DecodeJob:
    def __init__(self, entries: Sequence[_Entry]):
        self.entries = entries
        self.width = 0
        self.height = 0
        self.interlace = 0
        self.plan: List[Tuple[int, int, int, int, int, int]] = []
        self.canvases: Optional[List[bytearray]] = None
        self.max_row_bytes = 0

        # Reconstruction scratch buffers (swapped each scanline).
        self.buf_a = bytearray(0)
        self.buf_b = bytearray(0)
        self.cur: Optional[bytearray] = None
        self.prev: Optional[bytearray] = None
        self.active_pass = -1

        # Decompressed-byte queue and plan cursor.
        self.queue = bytearray()
        self.plan_pos = 0
        self.lines_done = 0

        # Chunk / stream state.
        self.ihdr_seen = False
        self.idat_count = 0
        self.idat_run_open = False
        self.idat_run_ended = False
        self.iend_seen = False

    def apply_ihdr(self, body: bytes) -> None:
        if len(body) != 13:
            raise AtlasRestoreError(
                "chunk_length",
                "IHDR 块数据长度应为 13 字节，实际 %d 字节" % len(body))
        width, height, bitdepth, color_type, comp, filt, interlace = \
            struct.unpack(">IIBBBBB", body)
        if width == 0 or height == 0:
            raise AtlasRestoreError(
                "ihdr", "IHDR 画布尺寸非法：%dx%d（宽高必须大于 0）"
                % (width, height))
        if comp != 0:
            raise AtlasRestoreError(
                "unsupported_format",
                "IHDR 压缩方法字段=%d：仅支持 0（zlib/deflate）" % comp)
        if filt != 0:
            raise AtlasRestoreError(
                "unsupported_format",
                "IHDR 滤波方法字段=%d：仅支持 0（自适应滤波）" % filt)
        if bitdepth != 16 or color_type != 6:
            raise AtlasRestoreError(
                "unsupported_format",
                "本入口仅接受静态 RGBA16 PNG（IHDR bit_depth=16、"
                "color_type=6）；实际 bit_depth=%d、color_type=%d"
                % (bitdepth, color_type))
        if interlace not in (0, 1):
            raise AtlasRestoreError(
                "unsupported_format",
                "IHDR 隔行方法=%d 未知：仅支持 0（普通扫描顺序）或 1"
                "（Adam7）" % interlace)

        for entry in self.entries:
            if (entry.rx < 0 or entry.ry < 0 or
                    entry.rx + entry.rw > width or
                    entry.ry + entry.rh > height):
                raise AtlasRestoreError(
                    "rect_out_of_atlas",
                    "条目 %r 的图集矩形 x=%d y=%d 宽=%d 高=%d 超出图集尺寸"
                    " %dx%d（矩形必须完整位于图集内）"
                    % (entry.name, entry.rx, entry.ry, entry.rw, entry.rh,
                       width, height))

        self.width = width
        self.height = height
        self.interlace = interlace
        self.plan = _build_plan(width, height, interlace)
        self.max_row_bytes = max(d[4] * BYTES_PER_PIXEL_RGBA16
                                 for d in self.plan)
        self.buf_a = bytearray(self.max_row_bytes)
        self.buf_b = bytearray(self.max_row_bytes)
        self.cur = self.buf_a
        self.prev = self.buf_b
        # One zero canvas per entry: transparent black, original dimensions.
        self.canvases = [bytearray(e.ow * e.oh *
                                   BYTES_PER_PIXEL_RGBA16)
                         for e in self.entries]
        self.ihdr_seen = True

    def feed_decompressed(self, data: bytes) -> None:
        self.queue.extend(data)
        self.pump()

    def pump(self, final: bool = False) -> None:
        assert self.cur is not None and self.prev is not None
        assert self.canvases is not None
        while self.plan_pos < len(self.plan):
            desc = self.plan[self.plan_pos]
            pass_index, y, x0, dx, npx, line_len = desc
            row_bytes = npx * BYTES_PER_PIXEL_RGBA16
            if len(self.queue) < line_len:
                if final:
                    raise AtlasRestoreError(
                        "scanline_mismatch",
                        "扫描行数量或长度不符：第 %d/%d 条扫描行"
                        "（%s，原图 y=%d，需要 %d 字节含过滤字节）"
                        "数据不足，解压队列仅剩 %d 字节；图像可能被截断或"
                        "扫描行数量/长度与 IHDR 不一致"
                        % (self.plan_pos + 1, len(self.plan),
                           ("Adam7 第 %d 遍" % (pass_index + 1))
                           if self.interlace else "普通扫描",
                           y, line_len, len(self.queue)))
                return
            line = bytearray(self.queue[:line_len])
            del self.queue[:line_len]

            ftype = line[0]
            if ftype > 4:
                raise AtlasRestoreError(
                    "invalid_filter",
                    "过滤类型无效：第 %d 条扫描行（%s，原图 y=%d）的过滤"
                    "类型字节为 %d；PNG 合法过滤类型只有 0..4"
                    % (self.plan_pos + 1,
                       ("Adam7 第 %d 遍" % (pass_index + 1))
                       if self.interlace else "普通扫描",
                       y, ftype))

            # First row of each Adam7 pass has no previous reconstructed
            # row (PNG treats it as all zero).
            if pass_index != self.active_pass:
                self.active_pass = pass_index
                self.prev[:row_bytes] = b"\x00" * row_bytes

            _unfilter(line, 1, row_bytes, ftype, self.prev, self.cur)
            self._extract_row(self.cur, desc)

            # Swap reconstruction buffers: cur becomes the previous row
            # for the next scanline; the old prev becomes the scratch out.
            self.cur, self.prev = self.prev, self.cur
            self.lines_done += 1
            self.plan_pos += 1

        if final and self.queue:
            raise AtlasRestoreError(
                "scanline_mismatch",
                "扫描行数量或长度不符：按 IHDR/Adam7 计划消费完 %d 条扫描行后，"
                "解压流仍有 %d 字节多余数据（扫描行数量或每行长度与声明不符）"
                % (len(self.plan), len(self.queue)))

    def _extract_row(self, rec: bytearray,
                      desc: Tuple[int, int, int, int, int, int]) -> None:
        _, y, x0, dx, npx, _line_len = desc
        assert self.canvases is not None
        for ei, entry in enumerate(self.entries):
            if y < entry.ry or y >= entry.ry + entry.rh:
                continue
            sy = y - entry.ry
            # Pass pixel indices i with global x = x0 + i*dx inside the
            # atlas rectangle [rx, rx+rw).
            i_lo = (entry.rx - x0 + dx - 1) // dx
            if i_lo < 0:
                i_lo = 0
            i_hi = (entry.rx + entry.rw - 1 - x0) // dx
            if i_hi > npx - 1:
                i_hi = npx - 1
            if i_lo > i_hi:
                continue
            canvas = self.canvases[ei]
            ow = entry.ow
            if not entry.rotated:
                # Cropped pixel (sx, sy) -> original canvas (cx+sx, cy+sy).
                dst_row_base = (entry.cy + sy) * ow * 8 + entry.cx * 8
                for i in range(i_lo, i_hi + 1):
                    sx = x0 + i * dx - entry.rx
                    src_off = i * 8
                    dst_off = dst_row_base + sx * 8
                    canvas[dst_off:dst_off + 8] = rec[src_off:src_off + 8]
            else:
                # Packed P was C rotated 90 CW: P local (sx, sy) recovers
                # C at (x=sy, y=rw-1-sx), placed at (cx+x, cy+y).
                col_off = (entry.cx + sy) * 8
                for i in range(i_lo, i_hi + 1):
                    sx = x0 + i * dx - entry.rx
                    y_dst = entry.cy + entry.rw - 1 - sx
                    dst_off = y_dst * ow * 8 + col_off
                    src_off = i * 8
                    canvas[dst_off:dst_off + 8] = rec[src_off:src_off + 8]


def _read_chunk_body(r: _Reader, length: int, ctype: bytes,
                    on_block: Optional[Any] = None) -> None:
    """Read a chunk's data and CRC, verifying the CRC.

    ``on_block(block: bytes)`` is called for each bounded data block (used
    to feed the IDAT zlib stream).  Raises AtlasRestoreError on truncation
    or CRC mismatch.
    """
    type_name = ctype.decode("ascii", "replace")
    crc = zlib.crc32(ctype, 0) & 0xFFFFFFFF
    remaining = length
    try:
        while remaining > 0:
            block = r.read_some(min(READ_BLOCK, remaining))
            if not block:
                raise _Truncated(length + 4, length - remaining)
            crc = zlib.crc32(block, crc) & 0xFFFFFFFF
            if on_block is not None:
                on_block(block)
            remaining -= len(block)
        crc_bytes = r.read_exact(4)
    except _Truncated as exc:
        raise AtlasRestoreError(
            "truncated",
            "块截断：块 %s 声明数据长度 %d 字节，但其数据或 CRC 未读完"
            "（%s）；PNG 流在块结构结束前终止"
            % (type_name, length,
               ("还缺约 %d 字节" % max(0, exc.expected - exc.got))
               if exc.expected == length + 4 else "读取中断"))
    expected_crc = struct.pack(">I", crc)
    if crc_bytes != expected_crc:
        recorded = struct.unpack(">I", crc_bytes)[0]
        raise AtlasRestoreError(
            "crc_mismatch",
            "CRC 不符：块 %s 的 CRC 记录为 0x%08X，按块类型与数据逐字节"
            "计算为 0x%08X；该块数据可能损坏" % (type_name, recorded, crc))


def _decode_atlas(stream: Any, entries: Sequence[_Entry]
                  ) -> List[bytearray]:
    r = _Reader(stream)

    # --- signature -------------------------------------------------------
    try:
        signature = r.read_exact(8)
    except _Truncated as exc:
        raise AtlasRestoreError(
            "truncated",
            "块截断：PNG 签名需要 8 字节（89 50 4E 47 0D 0A 1A 0A），"
            "流在签名结束前只提供 %d 字节" % exc.got)
    if signature != PNG_SIGNATURE:
        raise AtlasRestoreError(
            "signature",
            "PNG 签名不符：读到 %s；期望 89 50 4E 47 0D 0A 1A 0A"
            % signature.hex(" "))

    job = _DecodeJob(entries)
    decomp = zlib.decompressobj()
    first_chunk = True

    # --- chunk walk ------------------------------------------------------
    while True:
        try:
            head = r.read_exact(8)
        except _Truncated as exc:
            if exc.got == 0:
                raise AtlasRestoreError(
                    "missing_iend",
                    "缺少 IEND：最后一个完整块之后流即结束，没有 IEND 块；"
                    "PNG 数据流必须以 IEND 结束")
            raise AtlasRestoreError(
                "truncated",
                "块截断：读取下一个块头（4 字节长度 + 4 字节类型）时流"
                "中断，只得到 %d/8 字节" % exc.got)

        length, ctype = struct.unpack(">I4s", head)
        type_name = ctype.decode("ascii", "replace")

        if first_chunk and ctype != T_IHDR:
            raise AtlasRestoreError(
                "idat_order",
                "IDAT/块误序：PNG 签名后的第一个块必须是 IHDR，实际第一个"
                "块为 %s" % type_name)
        first_chunk = False

        if ctype == T_IHDR:
            body_parts: List[bytes] = []
            _read_chunk_body(r, length, ctype, body_parts.append)
            body = b"".join(body_parts)
            if job.ihdr_seen:
                raise AtlasRestoreError(
                    "idat_order",
                    "IDAT/块误序：IHDR 块出现不止一次；IHDR 必须是唯一的"
                    "第一个块")
            job.apply_ihdr(body)
            continue

        if ctype == T_IEND:
            _read_chunk_body(r, length, ctype, None)
            if length != 0:
                raise AtlasRestoreError(
                    "chunk_length",
                    "IEND 块的数据长度必须为 0，实际为 %d 字节" % length)
            tail = r.read_some(1)
            if tail:
                count = len(tail)
                while count <= 65536:
                    more = r.read_some(READ_BLOCK)
                    if not more:
                        break
                    count += len(more)
                raise AtlasRestoreError(
                    "trailing_bytes",
                    "IEND 后还有字节：IEND 块及其 CRC 之后的流中仍存在数据"
                    "（至少 %d 字节）；PNG 数据流必须在 IEND 处结束"
                    % count)
            job.iend_seen = True
            break

        if ctype == T_IDAT:
            if not job.ihdr_seen:
                raise AtlasRestoreError(
                    "idat_order", "IDAT 误序：IDAT 出现在 IHDR 之前")
            if job.idat_run_ended:
                raise AtlasRestoreError(
                    "idat_order",
                    "IDAT 误序：同一图像的所有 IDAT 块必须连续；IDAT 链"
                    "已被其他块打断后又出现 IDAT 块")
            job.idat_count += 1
            job.idat_run_open = True

            def feed(block: bytes, _decomp=decomp, _job=job) -> None:
                try:
                    out = _decomp.decompress(block, DECOMPRESS_CAP)
                except zlib.error as exc:
                    raise AtlasRestoreError(
                        "compressed_stream",
                        "压缩流未正常结束/解压失败：IDAT 的 zlib 数据在解压"
                        "时报告 zlib 错误（%s）；压缩流可能被截断或损坏"
                        % exc)
                _job.feed_decompressed(out)
                # Drain output capped by max_length; unconsumed tail is the
                # remaining compressed input.
                while getattr(_decomp, "unconsumed_tail", b""):
                    tail_in = _decomp.unconsumed_tail
                    try:
                        out = _decomp.decompress(tail_in, DECOMPRESS_CAP)
                    except zlib.error as exc:
                        raise AtlasRestoreError(
                            "compressed_stream",
                            "压缩流未正常结束/解压失败：IDAT 的 zlib 数据在"
                            "解压时报告 zlib 错误（%s）" % exc)
                    _job.feed_decompressed(out)

            _read_chunk_body(r, length, ctype, feed)
            continue

        # Any other chunk (PLTE/ancillary/unknown): frame and CRC-check it
        # exactly like every other chunk so faults in unselected regions
        # still reject the image.  A non-IDAT chunk closing the IDAT run
        # only becomes an ordering violation if another IDAT follows.
        _read_chunk_body(r, length, ctype, None)
        if job.idat_run_open:
            job.idat_run_open = False
            job.idat_run_ended = True

    # --- end of stream ---------------------------------------------------
    if not job.iend_seen:
        raise AtlasRestoreError(
            "missing_iend", "缺少 IEND：未遍历到 IEND 块")
    if job.idat_count == 0:
        raise AtlasRestoreError(
            "missing_idat",
            "图像数据缺失：整个 PNG 中没有任何 IDAT 块")

    try:
        rest = decomp.flush()
    except zlib.error as exc:
        raise AtlasRestoreError(
            "compressed_stream",
            "压缩流未正常结束：zlib 收尾失败（%s）；IDAT 拼接的压缩流"
            "可能被截断" % exc)
    if rest:
        job.queue.extend(rest)
    job.pump(final=False)

    if not decomp.eof:
        raise AtlasRestoreError(
            "compressed_stream",
            "压缩流未正常结束：全部 IDAT 数据馈入后 zlib 流仍未到达结束"
            "标记/Adler 校验，压缩流被截断或不是完整的 zlib 数据")
    if getattr(decomp, "unused_data", b""):
        raise AtlasRestoreError(
            "compressed_stream",
            "压缩流未正常结束：zlib 流已经结束，但 IDAT 拼接数据中还有 "
            "%d 字节多余数据" % len(decomp.unused_data))

    # Consume the remainder and enforce exact scanline count/length.
    job.pump(final=True)
    if job.plan_pos != len(job.plan):
        raise AtlasRestoreError(
            "scanline_mismatch",
            "扫描行数量或长度不符：计划 %d 条扫描行，实际消费 %d 条"
            % (len(job.plan), job.plan_pos))

    assert job.canvases is not None
    return job.canvases


# ---------------------------------------------------------------------------
# RGBA16 PNG output
# ---------------------------------------------------------------------------

def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype, 0) & 0xFFFFFFFF
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + \
        struct.pack(">I", crc)


def _write_entry_png(path: str, entry: _Entry, canvas: bytearray) -> None:
    """Write one non-interlaced RGBA16 PNG with filter-0 scanlines."""
    row_bytes = entry.ow * BYTES_PER_PIXEL_RGBA16
    expected = entry.ow * entry.oh * BYTES_PER_PIXEL_RGBA16
    if len(canvas) != expected:
        raise AtlasRestoreError(
            "output", "内部错误：%s 的画布长度 %d 与 %dx%d RGBA16 不符"
            % (entry.name, len(canvas), entry.ow, entry.oh))

    compressor = zlib.compressobj(6, zlib.DEFLATED, 15)
    with open(path, "wb") as f:
        f.write(PNG_SIGNATURE)
        f.write(_png_chunk(
            T_IHDR,
            struct.pack(">IIBBBBB", entry.ow, entry.oh, 16, 6, 0, 0, 0)))

        idat_buf = bytearray()

        def flush_idat() -> None:
            if idat_buf:
                f.write(_png_chunk(T_IDAT, bytes(idat_buf)))
                idat_buf.clear()

        for y in range(entry.oh):
            row = bytearray(1 + row_bytes)
            row[0] = 0  # filter type None
            start = y * row_bytes
            row[1:] = canvas[start:start + row_bytes]
            idat_buf.extend(compressor.compress(row))
            if len(idat_buf) >= STAGE_IDAT_FLUSH:
                flush_idat()
        idat_buf.extend(compressor.flush())
        flush_idat()
        f.write(_png_chunk(T_IEND, b""))


# ---------------------------------------------------------------------------
# Source normalization and public entry
# ---------------------------------------------------------------------------

def _open_source(source: Any) -> Tuple[Any, bool]:
    if hasattr(source, "read"):
        return source, False
    if isinstance(source, (bytes, bytearray, memoryview)):
        if io is None:  # pragma: no cover
            raise AtlasRestoreError("stream", "io 模块不可用")
        return io.BytesIO(bytes(source)), True
    if isinstance(source, (str, os.PathLike)):
        try:
            return open(os.fspath(source), "rb"), True
        except OSError as exc:
            raise AtlasRestoreError(
                "stream",
                "无法打开图集文件 %r：%s: %s"
                % (os.fspath(source), type(exc).__name__, exc))
    raise AtlasRestoreError(
        "stream",
        "第一个参数必须是具有 read(n) 的二进制流、bytes 或文件路径，"
        "实际为 %r" % type(source).__name__)


def restore_atlas(source: Any, entries: Any, target_dir: Optional[str] = None,
                  **kwargs: Any) -> List[str]:
    """Restore all manifest entries from one RGBA16 atlas stream.

    Parameters
    ----------
    source:
        Binary file-like object with ``read(n)`` (short reads allowed, never
        seeked), ``bytes``/``bytearray``, or a filesystem path.  Caller-owned
        streams are not closed.
    entries:
        List of entry mappings (see module docstring), a manifest mapping,
        JSON text, or a path to a JSON manifest.
    target_dir:
        Path to a directory that must not yet exist.  It is created
        atomically (staging directory in the same parent + rename) only
        after the atlas is fully validated and every output PNG is written.
        Keyword aliases ``out_dir`` / ``output_dir`` / ``out`` / ``target``
        are accepted as well.

    Returns
    -------
    list[str]
        Absolute paths of the published PNG files in entry order.

    Raises
    ------
    AtlasRestoreError
        With ``code`` and Chinese ``reason`` for every manifest or PNG
        validation failure.  No target directory or partial asset remains.
    """
    if target_dir is None:
        for alias in ("out_dir", "output_dir", "target", "out",
                      "destination_dir", "dest_dir"):
            if alias in kwargs and kwargs[alias] is not None:
                target_dir = kwargs[alias]
                break
    if target_dir is None:
        raise AtlasRestoreError(
            "manifest", "必须提供尚不存在的目标目录（第三个位置参数或 "
                        "target_dir/out_dir 关键字）")

    sprites = normalize_entries(entries)

    target = os.path.abspath(os.fspath(target_dir))
    if os.path.exists(target):
        raise AtlasRestoreError(
            "manifest",
            "目标目录已存在：%s；按契约目标目录必须尚不存在" % target)

    parent = os.path.dirname(target) or os.curdir
    stream, owned = _open_source(source)
    stage: Optional[str] = None
    try:
        canvases = _decode_atlas(stream, sprites)

        # Publication phase: stage next to the target so rename is atomic.
        os.makedirs(parent, exist_ok=True)
        import tempfile
        import shutil
        stage = tempfile.mkdtemp(
            prefix="." + os.path.basename(target) + ".stage-", dir=parent)
        try:
            os.chmod(stage, 0o755)
        except OSError:
            pass
        for entry, canvas in zip(sprites, canvases):
            _write_entry_png(os.path.join(stage, entry.name), entry, canvas)

        os.rename(stage, target)
        stage = None
        return [os.path.join(target, e.name) for e in sprites]
    except AtlasRestoreError:
        raise
    except MemoryError as exc:
        raise AtlasRestoreError(
            "memory", "恢复过程中内存不足：%s" % exc) from exc
    except OSError as exc:
        raise AtlasRestoreError(
            "output",
            "读取图集或发布恢复素材时发生 I/O 错误：%s: %s"
            % (type(exc).__name__, exc)) from exc
    finally:
        if stage is not None:
            import shutil
            shutil.rmtree(stage, ignore_errors=True)
        if owned:
            try:
                stream.close()
            except Exception:
                pass


# Descriptive aliases.
restore = restore_atlas
restore_assets = restore_atlas
restore_materials = restore_atlas
restore_sprites = restore_atlas
unpack_atlas = restore_atlas
unpack = restore_atlas
extract_atlas = restore_atlas
extract = restore_atlas
recover_atlas = restore_atlas
recover = restore_atlas
restore_atlas_assets = restore_atlas
atlas_to_sprites = restore_atlas
split_atlas = restore_atlas
atlas_restore = restore_atlas


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="atlas_restore",
        description="从打包后的 RGBA16 PNG 图集与清单恢复单图：校验整张图集"
                    "（含 Adam7、CRC、IDAT/zlib、扫描行与 IEND），按清单"
                    "还原旋转与透明留白并发布到尚不存在的目标目录。")
    parser.add_argument("atlas",
                        help="图集 PNG 文件路径（使用 - 表示标准输入）")
    parser.add_argument("manifest",
                        help="清单 JSON 路径：条目列表，或含 entries 列表的对象")
    parser.add_argument("outdir", help="尚不存在的目标目录")
    parser.add_argument("--json", action="store_true",
                        help="成功时在标准输出打印 JSON 摘要")
    args = parser.parse_args(argv)

    if args.atlas == "-":
        src: Any = sys.stdin.buffer
        owned = False
    else:
        try:
            src = open(args.atlas, "rb")
        except OSError as exc:
            print("入口错误：无法打开图集 %s：%s" % (args.atlas, exc),
                  file=sys.stderr)
            return 3
        owned = True

    try:
        try:
            with open(args.manifest, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except FileNotFoundError as exc:
            print("入口错误：找不到清单文件：%s" % exc.filename,
                  file=sys.stderr)
            return 3
        except json.JSONDecodeError as exc:
            print("清单 JSON 解析失败：%s" % exc, file=sys.stderr)
            return 3
        except OSError as exc:
            print("入口错误：读取清单失败：%s" % exc, file=sys.stderr)
            return 3

        try:
            paths = restore_atlas(src, manifest, args.outdir)
        except AtlasRestoreError as exc:
            print("图集恢复被拒绝（%s）：%s" % (exc.code, exc.reason),
                  file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001 - CLI top-level guard
            print("图集恢复发生未预期错误：%s: %s"
                  % (type(exc).__name__, exc), file=sys.stderr)
            return 4

        if args.json:
            print(json.dumps({
                "ok": True,
                "target": os.path.abspath(args.outdir),
                "count": len(paths),
                "files": [os.path.basename(p) for p in paths],
            }, ensure_ascii=False, indent=2))
        else:
            print("已恢复 %d 个素材到 %s" % (len(paths), args.outdir))
            for path in paths:
                print("  %s" % os.path.basename(path))
        return 0
    finally:
        if owned:
            try:
                src.close()
            except Exception:
                pass


if __name__ == "__main__":
    sys.exit(main())
