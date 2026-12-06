"""Resolve Maya textures for Cycles and cache only the images Moldavite generates."""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import stat
import struct
import subprocess
import tempfile
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

try:
    from maya import cmds
except ImportError:
    cmds = None

import cycles_texture_cache as filtered_cache
import silica_pipeline as pipeline

UDIM_RE = re.compile(r"(1[0-9]{3})(?=\.[^.]+$)")
TGA_SUFFIXES = {".tga", ".tpic"}
_PROCEDURAL_BAKE_RES = 512
# Baked image path -> its resolution, for the "baked, N px" warning.
_BAKE_SIZES: dict[str, int] = {}
_FILTERED_CACHE_LIMIT = 10 * 1024**3
_OVERSIZE_WARNED = set()
_TIFF_BASE_CHANNELS = {
    0: 1,  # WhiteIsZero (grey)
    1: 1,  # BlackIsZero (grey)
    2: 3,  # RGB
    3: 1,  # Palette
    5: 4,  # CMYK (Separated)
    6: 3,  # YCbCr
}
_ALPHA_MEMO_LIMIT = 20000
_ALPHA_MEMO_LOCK = threading.Lock()
_ALPHA_MEMO_PATH: Path | None = None
_ALPHA_MEMO_ENTRIES: dict[str, bool] | None = None


def cache_root() -> Path:
    """Directory for Cycles-generated textures, including queued frame assets."""
    override = os.environ.get("SILICA_TEXTURE_CACHE_DIR")
    return Path(override).expanduser().absolute() if override else Path.home() / "Library/Caches/Silica/textures"


def udim_template(raw: str, tiling_mode: int) -> str:
    """Use Maya's Mari tile numbering to turn a concrete tile path into a template."""
    if "<UDIM>" not in raw and tiling_mode == 3:
        return UDIM_RE.sub("<UDIM>", raw)
    return raw


def _resolve_source(file_node: str, raw: str) -> str | None:
    """A file node's own image or source UDIM template, if available."""
    if not raw:
        return None
    template = udim_template(raw, int(_get_float_attr(file_node, "uvTilingMode", 0)))
    if "<UDIM>" in template:
        pattern = glob.escape(template).replace("<UDIM>", "[0-9]" * 4)
        return template if any(Path(tile).is_file() for tile in glob.iglob(pattern)) else None
    return raw if Path(raw).is_file() else None


def _tiff_shorts(stream, tags):
    endian = {b"II": "<", b"MM": ">"}.get(stream.read(2))
    if endian is None:
        return {}
    magic, = struct.unpack(endian + "H", stream.read(2))
    if magic == 42:
        size, count_format, entry_format, min_ifd = 4, "H", "HHI4s", 8
    elif magic == 43 and struct.unpack(endian + "HH", stream.read(4)) == (8, 0):
        size, count_format, entry_format, min_ifd = 8, "Q", "HHQ8s", 16
    else:
        return {}
    offset_bytes = stream.read(size)
    if len(offset_bytes) != size:
        return {}
    ifd_offset = int.from_bytes(offset_bytes, "little" if endian == "<" else "big")
    if ifd_offset < min_ifd:
        return {}
    stream.seek(ifd_offset)
    entries, = struct.unpack(endian + count_format, stream.read(struct.calcsize(count_format)))
    entry = struct.Struct(endian + entry_format)
    found = {}
    for _ in range(entries):
        tag, kind, count, value = entry.unpack(stream.read(entry.size))
        if tag not in tags or kind != 3 or count > 65535:
            continue
        if count > size // 2:
            next_entry = stream.tell()
            stream.seek(int.from_bytes(value, "little" if endian == "<" else "big"))
            value = stream.read(count * 2)
            stream.seek(next_entry)
            if len(value) != count * 2:
                return {}
        found[tag] = tuple(sample for (sample,) in struct.iter_unpack(endian + "H", value[:count * 2]))
        if found.keys() == tags:
            break
    return found


def _parse_tga_header(data: bytes):
    return struct.unpack("<BBBHHBHHHHBB", data)


def _tga_footer(stream, file_size: int | None = None):
    """Return (has_footer, pixel_end, alpha_type) for a TGA stream."""
    pixel_end = stream.seek(0, os.SEEK_END) if file_size is None else file_size
    footer = pixel_end - 26
    if footer >= 18:
        stream.seek(footer)
        raw = stream.read(26)
        if len(raw) == 26:
            extension, developer, signature = struct.unpack("<II18s", raw)
            if signature == b"TRUEVISION-XFILE.\0":
                pixel_end = min([footer, *(offset for offset in (extension, developer) if 18 <= offset < footer)])
                alpha_type = None
                if 18 <= extension <= footer - 495:
                    stream.seek(extension + 494)
                    alpha_type = stream.read(1)
                return True, pixel_end, alpha_type
    return False, pixel_end, None


def _tga_alpha_mode(stream):
    id_size, _, image_type, _, cmap_size, cmap_bits, _, _, width, height, bits, _ = _parse_tga_header(stream.read(18))
    _, pixel_end, alpha_type = _tga_footer(stream)
    if alpha_type in (b"\x03", b"\x04"):
        return "associated" if alpha_type == b"\x04" else "straight"

    # Without meaningful alpha metadata, inspect BGRA or grayscale+alpha pixels.
    if (image_type, bits) not in ((2, 32), (10, 32), (3, 16), (11, 16)) or not (width and height):
        return "straight"
    stride = bits // 8
    stream.seek(18 + id_size + cmap_size * ((cmap_bits + 7) // 8))
    remaining = width * height
    rle = image_type in (10, 11)
    while remaining:
        if rle:
            packet, = struct.unpack("B", stream.read(1))
            count = (packet & 127) + 1
            stored = 1 if packet & 128 else count
        else:
            count = stored = min(remaining, 65536)
        size = stored * stride
        if count > remaining or stream.tell() + size > pixel_end:
            return "straight"
        if stream.read(size)[stride - 1::stride].strip(b"\0"):
            return "straight"
        remaining -= count
    return "ignore"


def _tga_alpha(path: str) -> str:
    try:
        return _read_tga_alpha(*_source_revision(path))
    except OSError:
        return "straight"


@lru_cache(maxsize=4096)
def _read_tga_alpha(path: str, mtime_ns: int, size: int) -> str:
    try:
        with open(path, "rb") as stream:
            return _tga_alpha_mode(stream)
    except (OSError, OverflowError, ValueError, struct.error):
        return "straight"


def _has_straight_alpha(path: str) -> bool:
    """Identify straight-alpha sources using their format and, where applicable, header tags."""
    suffix = Path(path).suffix.lower()
    # OIIO associates straight PSD alpha on read. PSD has not been measured against kick.
    if suffix in (".png", ".webp", ".psd"):
        return True
    if suffix not in {".tif", ".tiff", ".tx"} | TGA_SUFFIXES:
        return False
    if "<UDIM>" in path:
        pattern = glob.escape(path).replace("<UDIM>", "[0-9]" * 4)
        path = min(glob.iglob(pattern), default=path)
    if suffix in TGA_SUFFIXES:
        return _tga_alpha(path) == "straight"
    try:
        return _read_straight_alpha(*_source_revision(path))
    except OSError:
        return False


@lru_cache(maxsize=4096)
def _read_straight_alpha(path: str, mtime_ns: int, size: int) -> bool:
    try:
        with open(path, "rb") as stream:
            return 2 in _tiff_shorts(stream, {338}).get(338, ())
    except (OSError, OverflowError, ValueError, struct.error):
        return False


def _png_alpha_class(stream, head: bytes, size: int) -> str:
    if len(head) < 33:
        return "unknown"
    ihdr_len, ihdr_type, width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
        ">I4sIIBBBBB", head[8:29])
    if (ihdr_len != 13 or ihdr_type != b"IHDR" or width == 0 or height == 0
            or bit_depth not in (1, 2, 4, 8, 16) or color_type not in (0, 2, 3, 4, 6)
            or comp != 0 or filt != 0 or interlace not in (0, 1)):
        return "unknown"
    if color_type in (4, 6):
        return "alpha"
    pos = 33
    while pos + 12 <= size:
        stream.seek(pos)
        raw = stream.read(8)
        if len(raw) < 8:
            return "unknown"
        chunk_len, chunk_type = struct.unpack(">I4s", raw)
        next_pos = pos + 12 + chunk_len
        if next_pos > size:
            return "unknown"
        if chunk_type == b"tRNS":
            return "unknown"
        if chunk_type == b"IDAT":
            return "none"
        if chunk_type == b"IEND":
            return "unknown"
        pos = next_pos
    return "unknown"


def _tiff_alpha_class(stream) -> str:
    stream.seek(0)
    tags = _tiff_shorts(stream, {262, 277, 338})
    photo = tags.get(262)
    if not photo or len(photo) != 1 or photo[0] not in _TIFF_BASE_CHANNELS:
        return "unknown"
    base = _TIFF_BASE_CHANNELS[photo[0]]
    extra = tags.get(338, ())
    samples_tag = tags.get(277)
    if samples_tag is None:
        if base == 1 and not extra:
            samples = 1
        else:
            return "unknown"
    elif len(samples_tag) == 1:
        samples = samples_tag[0]
    else:
        return "unknown"
    if samples == base and not extra:
        return "none"
    if samples > base and any(v in (1, 2) for v in extra):
        return "alpha"
    return "unknown"


def _read_cstr(stream, limit: int = 256) -> bytes | None:
    buf = bytearray()
    while len(buf) <= limit:
        byte = stream.read(1)
        if not byte:
            return None
        if byte == b"\x00":
            return bytes(buf)
        buf.extend(byte)
    return None


def _exr_alpha_class(stream, head: bytes, size: int) -> str:
    if len(head) < 8:
        return "unknown"
    version_field, = struct.unpack("<I", head[4:8])
    version = version_field & 0xff
    flags = version_field & ~0xff
    # Allow single-part scanline/tiled (0x0200) and long names (0x0400); reject deep (0x0800), multipart (0x1000).
    if version != 2 or (flags & ~0x0600):
        return "unknown"
    stream.seek(8)
    for _ in range(4096):
        name = _read_cstr(stream)
        if not name:
            return "unknown"
        attr_type = _read_cstr(stream)
        if not attr_type:
            return "unknown"
        raw_size = stream.read(4)
        if len(raw_size) != 4:
            return "unknown"
        attr_size, = struct.unpack("<i", raw_size)
        if attr_size < 0 or stream.tell() + attr_size > size:
            return "unknown"
        if name == b"channels":
            if attr_type != b"chlist" or attr_size > 65536:
                return "unknown"
            data = stream.read(attr_size)
            if len(data) != attr_size:
                return "unknown"
            pos = 0
            channels: set[str] = set()
            while pos < len(data):
                nul = data.find(b"\x00", pos)
                if nul == -1:
                    return "unknown"
                if nul == pos:
                    if nul + 1 != len(data):
                        return "unknown"
                    break
                ch_name = data[pos:nul].decode("latin-1")
                pos = nul + 1
                if pos + 16 > len(data):
                    return "unknown"
                pixel_type, _, _, _, _, x_samp, y_samp = struct.unpack_from("<iBBBBii", data, pos)
                if pixel_type not in (0, 1, 2) or x_samp <= 0 or y_samp <= 0:
                    return "unknown"
                channels.add(ch_name)
                pos += 16
            else:
                return "unknown"
            if not channels:
                return "unknown"
            if "A" in channels:
                return "alpha"
            if any("." in ch or ch.lower() in ("a", "alpha") for ch in channels):
                return "unknown"
            if channels == {"R", "G", "B"} or channels == {"Y"} or channels == {"Y", "RY", "BY"}:
                return "none"
            return "unknown"
        stream.seek(attr_size, os.SEEK_CUR)
    return "unknown"


def _bmp_alpha_class(stream, head: bytes, size: int) -> str:
    if len(head) < 26:
        return "unknown"
    dib_size, = struct.unpack("<I", head[14:18])
    if dib_size == 12:
        if size < 26:
            return "unknown"
        width, height, planes, bpp = struct.unpack("<HHHH", head[18:26])
        if width == 0 or height == 0 or planes != 1:
            return "unknown"
        return "none" if bpp in (1, 4, 8, 24) else "unknown"
    if dib_size not in (40, 52, 56, 64, 108, 124) or size < 14 + dib_size:
        return "unknown"
    need = 70 if dib_size >= 56 else 34
    if len(head) < need:
        stream.seek(0)
        head = stream.read(need)
        if len(head) < need:
            return "unknown"
    width, height, planes, bpp, compression = struct.unpack("<iiHHI", head[18:34])
    if width <= 0 or height == 0 or planes != 1:
        return "unknown"
    if bpp == 32 or compression == 6:
        return "unknown"
    if bpp == 16 and compression == 3 and dib_size >= 56:
        alpha_mask, = struct.unpack("<I", head[66:70])
        if alpha_mask != 0:
            return "unknown"
    return "none" if bpp in (1, 2, 4, 8, 16, 24) else "unknown"


def _tga_alpha_class(stream, head: bytes, size: int, path: str) -> str:
    if len(head) < 18:
        return "unknown"
    has_footer, pixel_end, alpha_type = _tga_footer(stream, size)
    if not has_footer and Path(path).suffix.lower() not in TGA_SUFFIXES:
        return "unknown"
    id_size, cmap_type, image_type, _, cmap_size, cmap_bits, _, _, width, height, bits, descriptor = _parse_tga_header(
        head[:18])
    if cmap_type not in (0, 1) or width == 0 or height == 0 or bits not in (8, 15, 16, 24, 32):
        return "unknown"
    if cmap_type == 0 and (cmap_size != 0 or cmap_bits != 0):
        return "unknown"
    if cmap_type == 1 and cmap_bits not in (15, 16, 24, 32):
        return "unknown"
    pixel_start = 18 + id_size + (cmap_size * ((cmap_bits + 7) // 8) if cmap_type == 1 else 0)
    if pixel_start >= pixel_end:
        return "unknown"
    if (image_type in (2, 10) and bits == 24) or (image_type in (3, 11) and bits == 8):
        if descriptor & 0x0f:
            return "unknown"
        if alpha_type is not None and alpha_type != b"\x00":
            return "unknown"
        if image_type in (2, 3) and pixel_start + width * height * (bits // 8) > pixel_end:
            return "unknown"
        return "none"
    return "unknown"


@lru_cache(maxsize=4096)
def _read_image_alpha_class(path: str, mtime_ns: int, size: int) -> str:
    if size <= 0:
        return "unknown"
    try:
        with open(path, "rb") as stream:
            head = stream.read(70)
            if not head:
                return "unknown"
            if head.startswith(b"\x89PNG\r\n\x1a\n"):
                return _png_alpha_class(stream, head, size)
            if head.startswith(b"\xff\xd8\xff"):
                return "none"
            if head.startswith((b"#?RADIANCE", b"#?RGBE")):
                return "none"
            if head[:4] in (b"II\x2a\x00", b"MM\x00\x2a", b"II\x2b\x00", b"MM\x00\x2b"):
                return _tiff_alpha_class(stream)
            if head.startswith(b"\x76\x2f\x31\x01"):
                return _exr_alpha_class(stream, head, size)
            if head.startswith(b"BM"):
                return _bmp_alpha_class(stream, head, size)
            if (head.startswith((b"8BPS", b"GIF87a", b"GIF89a", b"FOR4", b"FORM", b"DDS "))
                    or (head.startswith(b"RIFF") and head[8:12] == b"WEBP")):
                return "unknown"
            return _tga_alpha_class(stream, head, size, path)
    except (OSError, OverflowError, ValueError, struct.error):
        return "unknown"


def _udim_existing_paths(path: str, tiles: tuple[int, ...] = ()) -> list[str]:
    if tiles:
        return list(dict.fromkeys(
            candidate for tile in tiles
            if (candidate := path.replace("<UDIM>", str(tile))) and Path(candidate).is_file()
        ))
    pattern = glob.escape(path).replace("<UDIM>", "[0-9]" * 4)
    return sorted(p for p in glob.iglob(pattern) if Path(p).is_file())


def _image_alpha_class_file(path: str) -> str:
    try:
        info = os.stat(path)
        if not stat.S_ISREG(info.st_mode):
            return "unknown"
        return _read_image_alpha_class(str(path), info.st_mtime_ns, info.st_size)
    except OSError:
        return "unknown"


def image_alpha_class(path: str | Path, tiles: tuple[int, ...] = ()) -> str:
    """Classify an image or UDIM set by magic bytes and header only: 'none', 'alpha', or 'unknown'."""
    if not path:
        return "unknown"
    text = str(path)
    if "<UDIM>" in text or tiles:
        tile_paths = _udim_existing_paths(text, tuple(tiles))
        if not tile_paths:
            return "unknown"
        classes = {_image_alpha_class_file(tp) for tp in tile_paths}
        if classes == {"none"}:
            return "none"
        if "alpha" in classes:
            return "alpha"
        return "unknown"
    return _image_alpha_class_file(text)


def _alpha_memo_path() -> Path:
    return cache_root() / "file_has_alpha.json"


def _reset_alpha_memo() -> None:
    global _ALPHA_MEMO_PATH, _ALPHA_MEMO_ENTRIES
    with _ALPHA_MEMO_LOCK:
        _ALPHA_MEMO_PATH = None
        _ALPHA_MEMO_ENTRIES = None


def _load_alpha_memo(memo_path: Path) -> dict[str, bool]:
    global _ALPHA_MEMO_PATH, _ALPHA_MEMO_ENTRIES
    if _ALPHA_MEMO_PATH == memo_path and _ALPHA_MEMO_ENTRIES is not None:
        return _ALPHA_MEMO_ENTRIES
    entries: dict[str, bool] = {}
    try:
        raw = json.loads(memo_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("version") == 1 and isinstance(raw.get("entries"), dict):
            for key, value in raw["entries"].items():
                if isinstance(key, str) and isinstance(value, bool):
                    entries[key] = value
            while len(entries) > _ALPHA_MEMO_LIMIT:
                entries.pop(next(iter(entries)))
    except (OSError, ValueError, TypeError):
        entries = {}
    _ALPHA_MEMO_PATH = memo_path
    _ALPHA_MEMO_ENTRIES = entries
    return entries


def _save_alpha_memo(memo_path: Path, entries: dict[str, bool]) -> None:
    try:
        memo_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=memo_path.parent,
            prefix=".file_has_alpha-", suffix=".tmp", delete=False,
        ) as stream:
            tmp_path = Path(stream.name)
            try:
                json.dump({"version": 1, "entries": entries}, stream, separators=(",", ":"), ensure_ascii=False)
                stream.flush()
                stream.close()
                os.replace(tmp_path, memo_path)
            finally:
                tmp_path.unlink(missing_ok=True)
    except OSError:
        pass


def _alpha_memo_get(key: str) -> bool | None:
    with _ALPHA_MEMO_LOCK:
        entries = _load_alpha_memo(_alpha_memo_path())
        if key not in entries:
            return None
        value = entries.pop(key)
        entries[key] = value
        return value


def _alpha_memo_set(key: str, value: bool) -> None:
    value = bool(value)
    with _ALPHA_MEMO_LOCK:
        memo_path = _alpha_memo_path()
        entries = _load_alpha_memo(memo_path)
        if key in entries and entries[key] is value:
            entries[key] = entries.pop(key)
            return
        entries.pop(key, None)
        entries[key] = value
        while len(entries) > _ALPHA_MEMO_LIMIT:
            entries.pop(next(iter(entries)))
        _save_alpha_memo(memo_path, entries)


def _maya_version(maya_cmds) -> str | None:
    about = getattr(maya_cmds, "about", None)
    if about is None:
        return None
    try:
        version = about(version=True)
    except Exception:
        return None
    return str(version) if version else None


def _alpha_memo_key(maya_cmds, path: str, tiles: tuple[int, ...] = ()) -> str | None:
    version = _maya_version(maya_cmds)
    if version is None or not path:
        return None
    try:
        if "<UDIM>" in path or tiles:
            tile_paths = _udim_existing_paths(path, tuple(tiles))
            if not tile_paths:
                return None
            revisions = []
            for tp in sorted({os.path.abspath(p) for p in tile_paths}):
                info = os.stat(tp)
                if not stat.S_ISREG(info.st_mode):
                    return None
                revisions.append([tp, info.st_mtime_ns, info.st_size])
            return json.dumps([version, os.path.abspath(path), revisions], separators=(",", ":"))
        abs_path = os.path.abspath(path)
        info = os.stat(abs_path)
        if not stat.S_ISREG(info.st_mode):
            return None
        return json.dumps([version, abs_path, info.st_mtime_ns, info.st_size], separators=(",", ":"))
    except OSError:
        return None


def _uses_frame_extension(maya_cmds, node: str) -> bool:
    try:
        return bool(
            maya_cmds.attributeQuery("useFrameExtension", node=node, exists=True)
            and maya_cmds.getAttr(f"{node}.useFrameExtension")
        )
    except Exception:
        return False


def _query_maya_file_has_alpha(maya_cmds, node: str) -> bool:
    try:
        return bool(maya_cmds.getAttr(f"{node}.fileHasAlpha"))
    except (KeyError, RuntimeError, TypeError):
        return False


def file_has_alpha(maya_cmds, node: str, path: str | Path | None, tiles: tuple[int, ...] = ()) -> bool:
    """Answer file.fileHasAlpha without forcing Maya to decode images proven to have no alpha."""
    if not maya_cmds.attributeQuery("fileHasAlpha", node=node, exists=True):
        return False
    if _uses_frame_extension(maya_cmds, node):
        return _query_maya_file_has_alpha(maya_cmds, node)
    text = str(path) if path else ""
    if not text:
        return _query_maya_file_has_alpha(maya_cmds, node)

    tile_tuple = tuple(tiles) if tiles else ()
    alpha_class = image_alpha_class(text, tiles=tile_tuple)
    shadow = os.environ.get("SILICA_ALPHA_CHECK") == "1"

    if alpha_class == "none":
        if not shadow:
            return False
        maya_val = _query_maya_file_has_alpha(maya_cmds, node)
        if maya_val:
            print(f"[Moldavite] alpha check mismatch: {node} {text} header={alpha_class} maya={maya_val}")
        return maya_val

    memo_key = _alpha_memo_key(maya_cmds, text, tile_tuple)
    memo_val = _alpha_memo_get(memo_key) if memo_key is not None else None
    if memo_val is not None:
        if not shadow:
            return memo_val
        maya_val = _query_maya_file_has_alpha(maya_cmds, node)
        if maya_val != memo_val:
            print(f"[Moldavite] alpha check mismatch: {node} {text} header={alpha_class} maya={maya_val}")
            _alpha_memo_set(memo_key, maya_val)
        return maya_val

    maya_val = _query_maya_file_has_alpha(maya_cmds, node)
    if memo_key is not None:
        _alpha_memo_set(memo_key, maya_val)
    return maya_val


def _prepare_gamma(path: str, tiles: tuple[int, ...], gamma: float, straight: bool | tuple[int, ...],
                   *, revisions=None) -> str | None:
    """Decode per texel before texture filtering."""
    return _prepare_filtered_image(path, tiles, straight, gamma=gamma, revisions=revisions)


def _prepare_associated(path: str, tiles: tuple[int, ...], straight: bool | tuple[int, ...],
                        *, revisions=None) -> str | None:
    """Associate RGB in the stored encoding before filtering."""
    return _prepare_filtered_image(path, tiles, straight, revisions=revisions)


def _source_revision(path):
    stat = os.stat(path)
    return str(path), stat.st_mtime_ns, stat.st_size


def _convert_filtered_copy(oiiotool, source, staged, associate, gamma):
    cmd = [oiiotool, "--no-autopremult", source,
           "--if", "{TOP.nchannels==2}", "--ch", "0,0,0,1", "--chnames", "R,G,B,A", "--endif"]
    if associate:
        cmd.append("--premult")
    if gamma is not None:
        # min(x, 0) + max(x, 0)^gamma passes negative RGB through. Alpha uses power 1.
        cmd.extend(["--dup", "--clamp:max=0", "--swap", "--clamp:min=0", "--powc",
                    f"{gamma},{gamma},{gamma},1", "--add", "-d", "half"])
    else:
        source_type = _image_data_type(oiiotool, source) or _fallback_data_type(source)
        cmd.extend(["-d", source_type, "--compression", "zip"])
    # The writers can fill in a missing DateTime with the current time.
    cmd.extend(["--nosoftwareattrib", "--eraseattrib", "oiio:UnassociatedAlpha",
                "--attrib", "DateTime", "1970:01:01 00:00:00", "-o", str(staged)])
    return subprocess.run(cmd, capture_output=True).returncode == 0 and pipeline.complete_file(staged)


def _filtered_jobs(path, tiles, straight, gamma, prefix, extension):
    jobs = []
    for tile in tiles or (None,):
        revision = _source_revision(path.replace("<UDIM>", str(tile)))
        associate = straight is True or isinstance(straight, tuple) and tile in straight
        digest = hashlib.sha256(repr(("v2", revision, gamma, associate)).encode()).hexdigest()
        jobs.append((tile, revision, associate, f"{prefix}_{digest}{extension}"))
    if not tiles:
        return jobs[0][3], jobs
    atlas = hashlib.sha256(repr([(tile, copy) for tile, _, _, copy in jobs]).encode()).hexdigest()
    return f"{prefix}_{atlas}.<UDIM>{extension}", jobs


def _filtered_entries(directory, name, jobs):
    copies = {}
    for tile, _, _, copy in jobs:
        if tile is not None:
            filtered_cache.copy_info(directory, name.replace("<UDIM>", str(tile)))
        info = filtered_cache.copy_info(directory, copy)
        if info is not None and info.st_size:
            copies[copy] = info
    return copies


def _publish_filtered_image(root, directory, name, jobs, key, staging=None):
    copies = _filtered_entries(directory, name, jobs)
    missing = {copy for _, _, _, copy in jobs} - copies.keys()
    staged = {copy: filtered_cache.copy_info(staging, copy) for copy in missing} if staging is not None else {}
    if missing != staged.keys() or any(info is None or not info.st_size for info in staged.values()):
        return None
    size = sum(info.st_size for info in (copies | staged).values())
    oversize = size > _FILTERED_CACHE_LIMIT
    if oversize and key not in _OVERSIZE_WARNED:
        _OVERSIZE_WARNED.add(key)
        warnings.warn(f"Moldavite filtered texture for {key[0]} exceeds the cache limit "
                      f"({size} bytes; limit {_FILTERED_CACHE_LIMIT} bytes)", RuntimeWarning, stacklevel=3)
    if oversize and not filtered_cache.has_scoped_lease():
        filtered_cache.maybe_prune(root, directory, _FILTERED_CACHE_LIMIT)
        return None
    for copy in staged:
        os.replace(copy, copy, src_dir_fd=staging, dst_dir_fd=directory)
    for tile, _, _, copy in jobs:
        fd = os.open(copy, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                return None
            os.utime(fd, ns=(time.time_ns(), info.st_mtime_ns))
        finally:
            os.close(fd)
        if tile is not None:
            alias = name.replace("<UDIM>", str(tile))
            info = filtered_cache.copy_info(directory, alias)
            if info is not None and not info.st_size:
                os.unlink(alias, dir_fd=directory)
            if info is None or not info.st_size:
                os.link(copy, alias, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
    filtered_cache.pin(root, directory, key, name, oversize=oversize)
    filtered_cache.maybe_prune(root, directory, _FILTERED_CACHE_LIMIT, sum(info.st_size for info in staged.values()))
    return str(root / name)


def _prepare_filtered_image(path, tiles, straight, *, gamma=None, revisions=None):
    """Cache each converted tile by revision and publish a complete UDIM template."""
    prefix, extension = ("associated", ".tif") if gamma is None else ("gamma", ".exr")
    staging_parent = staging_name = staging = None
    try:
        name, jobs = _filtered_jobs(path, tiles, straight, gamma, prefix, extension)
        if revisions is not None:
            # These stats key the exact files used by a hit or checked before publication.
            revisions[:] = [revision for _, revision, _, _ in jobs]
        root = cache_root() / "filtered"
        # Tile membership and per-tile association may change between revisions of the same atlas.
        key = path, gamma
        with filtered_cache.locked(root, create=True) as directory:
            identity = filtered_cache.directory_identity(directory)
            copies = _filtered_entries(directory, name, jobs)
            pending = [job for job in jobs if job[3] not in copies]
            if not pending:
                return _publish_filtered_image(root, directory, name, jobs, key)
            oiiotool = pipeline.find_tool("oiiotool")
            if not oiiotool:
                return None
            staging_parent = filtered_cache.reopen_directory(directory)
            staging_name, staging = filtered_cache.make_staging(directory, prefix)
            # Keep existing tiles available if another client prunes while conversion is underway.
            for copy in copies:
                os.link(copy, copy, src_dir_fd=directory, dst_dir_fd=staging, follow_symlinks=False)
        # OIIO takes a filename. Give it a private work directory so it never reopens
        # the cache through a path that could have been replaced during conversion.
        unique_pending = list({job[3]: job for job in pending}.values())
        with tempfile.TemporaryDirectory(prefix=f".silica-{prefix}-") as work:
            def convert_one(job):
                _, revision, associate, copy = job
                output = Path(work) / copy
                if not _convert_filtered_copy(oiiotool, revision[0], output, associate, gamma):
                    return False
                filtered_cache.link_or_copy(output, copy, dst_fd=staging)
                output.unlink()
                return True

            if len(unique_pending) == 1:
                if not convert_one(unique_pending[0]):
                    return None
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(unique_pending))) as pool:
                    results = list(pool.map(convert_one, unique_pending))
                if not all(results):
                    return None
        with filtered_cache.locked(root, expected=identity) as directory:
            if any(_source_revision(revision[0]) != revision for _, revision, _, _ in jobs):
                return None
            return _publish_filtered_image(root, directory, name, jobs, key, staging)
    except OSError:
        return None
    finally:
        try:
            if staging is not None:
                filtered_cache.finish_staging(staging_parent, staging_name, staging)
        finally:
            if staging is not None:
                os.close(staging)
            if staging_parent is not None:
                os.close(staging_parent)


def _image_data_type(oiiotool: str, source) -> str | None:
    """The stored channel type oiiotool reports for an image (uint8, uint16, half, float), or None."""
    try:
        info = subprocess.run([oiiotool, "--info", str(source)], capture_output=True, text=True).stdout
    except OSError:
        return None
    line = re.search(rf"^\s*{re.escape(str(source))}\s*:\s*\d+\s*x\s*\d+"
                     r"(?:\s*x\s*\d+)?\s*,\s*\d+\s+channels?\s*,\s*"
                     r"(uint8|uint16|half|float)(?=\s|$)", info, re.MULTILINE)
    return line[1] if line else None


def _fallback_data_type(source):
    suffix = Path(source).suffix.lower()
    if suffix in {".exr", ".hdr", ".pic", ".pfm"}:
        return "half"
    try:
        with open(source, "rb") as stream:
            if suffix in {".tif", ".tiff", ".tx"}:
                tags = _tiff_shorts(stream, {258, 339})  # BitsPerSample and SampleFormat
                if 3 in tags.get(339, ()):
                    return "half"
                return "uint16" if max(tags.get(258, (16,)), default=16) > 8 else "uint8"
            header = stream.read(26)
        if suffix == ".png" and header.startswith(b"\x89PNG\r\n\x1a\n") and len(header) > 24:
            return "uint16" if header[24] == 16 else "uint8"
        if suffix in {".psd", ".psb"} and header.startswith(b"8BPS") and len(header) >= 24:
            return {16: "uint16", 32: "half"}.get(int.from_bytes(header[22:24], "big"), "uint8")
    except (OSError, OverflowError, ValueError, struct.error):
        pass
    return "uint16" if suffix in {".tif", ".tiff", ".tx", ".dpx", ".cin"} else "uint8"


def _write_cached_png(path: Path, pixels: bytes, width: int, height: int) -> str:
    """Publish only a complete image, even when multiple exports share a cache."""
    return str(pipeline.write_png8(path, pixels, width, height))


def _connected_nodes(target, translator, kind=None):
    if translator is None:
        kwargs = {"type": kind} if kind else {}
        return cmds.listConnections(target, source=True, destination=False, **kwargs) or []
    sources = translator.sources(target, children=True) if "." in target else translator.incoming(target).values()
    names = (source.split(".", 1)[0] for source in sources)
    return list(dict.fromkeys(name for name in names if kind is None or translator.node_type(name) == kind))


def _read_place2d(file_node: str, *, diagnostics=None, translator=None) -> dict:
    info = {"repeat": (1.0, 1.0), "offset": (0.0, 0.0), "rotate": 0.0}
    p2ds = _connected_nodes(file_node, translator, "place2dTexture")
    if p2ds:
        p2d = p2ds[0]
        if diagnostics is not None:
            diagnostics["placement"] = p2d
        ru = _get_float_attr(p2d, "repeatU", 1.0)
        rv = _get_float_attr(p2d, "repeatV", 1.0)
        ou = _get_float_attr(p2d, "offsetU", 0.0)
        ov = _get_float_attr(p2d, "offsetV", 0.0)
        rot = _get_float_attr(p2d, "rotateUV", 0.0)
        info["repeat"] = (ru, rv)
        info["offset"] = (ou, ov)
        info["rotate"] = rot
    return info


def _bake_procedural_plug(src_plug: str, tag: str, res: int | None = None) -> str | None:
    """Sample a Maya procedural network into a cached RGB PNG of linear values.

    Rows run from v = 1 (top) to v = 0, columns from u = 0, one sample at each pixel centre.
    The values are stored as sampled (no transfer curve): read the image as linear or data.
    """
    try:
        res = max(64, min(4096, int(res or _PROCEDURAL_BAKE_RES)))
        src_node = src_plug.split(".")[0]

        is_alpha = src_plug.endswith(".outAlpha") or src_plug.endswith(".outValue") or src_plug.endswith(".outTransparency")
        output = "A" if is_alpha else "RGB"
        channels = 1 if is_alpha else 3
        # Maya ramps can return default white on the first call. Discard one UV sample before baking the grid.
        cmds.colorAtPoint(src_node, output=output, u=0.5, v=0.5)
        half = 0.5 / res
        vals = cmds.colorAtPoint(
            src_node,
            output=output,
            su=res, sv=res,
            minU=half, maxU=1.0 - half, minV=half, maxV=1.0 - half,
        )
        if not vals or len(vals) != res * res * channels:
            return None
        # colorAtPoint returns V fastest: sample (iu, iv) sits at iu * sv + iv. Reading it V-major
        # transposed U and V (a V ramp baked as a U gradient, kick comparison of 27 Nov 2026).
        try:
            import numpy as np
            grid = np.asarray(vals, dtype=np.float32).reshape(res, res, channels).transpose(1, 0, 2)[::-1]
            arr = np.clip(grid * 255.0 + 0.5, 0, 255).astype(np.uint8)
            raw_bytes = (np.repeat(arr, 3, axis=2) if is_alpha else arr).tobytes()
        except ImportError:
            rgb = bytearray(res * res * 3)
            for y in range(res):
                iv = res - 1 - y
                for x in range(res):
                    si = (x * res + iv) * channels
                    di = (y * res + x) * 3
                    for c in range(3):
                        value = vals[si if is_alpha else si + c]
                        rgb[di + c] = max(0, min(255, int(value * 255.0 + 0.5)))
            raw_bytes = bytes(rgb)

        # A queued frame must retain its sampled texture even after later frames are exported.
        # The content hash keys the file; "v2" separates it from the transposed, centre-less layout.
        digest = hashlib.sha256(f"bake-v2:{src_plug}:{tag}:{res}:".encode())
        digest.update(raw_bytes)
        out_png = cache_root() / f"bake_{digest.hexdigest()}_{res}.png"
        _BAKE_SIZES[str(out_png)] = res
        if pipeline.complete_file(out_png):
            return str(out_png)
        return _write_cached_png(out_png, raw_bytes, res, res)
    except Exception as exc:
        print(f"[Moldavite] Prosedurel doku firinlama uyarisi ({src_plug}): {exc}")
    return None


def _height_to_normal(height_path: str, strength: float = 2.0) -> str | None:
    """Convert an image's height samples to a tangent-space normal PNG using Sobel.

    A last resort. Height bumps are translated natively (cycles_graph_procedural._height_bump: a Cycles bump node in
    object space with distance = bumpDepth, matching kick), so this runs only when that translation declines the
    network (an upstream node the graph translator cannot express) and the plug can still be read as an image.
    The 8-bit gray Sobel at a fixed strength knows neither bumpDepth nor the object scale, which a normal map
    cannot carry (bump depth is a length): the contrast is right only for the depth and scale it was tuned on, and the
    material says so (the "Sobel" warning in cycles_materials._normal_warnings)."""
    try:
        import numpy as np

        src = Path(height_path)
        if not src.is_file():
            return None
        digest = hashlib.sha256(f"bump2nrm:{strength}:".encode())
        with src.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        out_png = cache_root() / f"bump2nrm_{digest.hexdigest()}.png"
        if pipeline.complete_file(out_png):
            return str(out_png)

        samples = pipeline.read_texture_gray(
            src, pipeline.find_tool("oiiotool"), lambda: pipeline.find_tool("ffmpeg"),
        )
        if samples is None:
            return None
        w, h_px, gray = samples
        hmap = np.frombuffer(gray, dtype=np.uint8).reshape(h_px, w).astype(np.float32) / 255.0

        tl = np.roll(np.roll(hmap, 1, axis=0), 1, axis=1)
        tc = np.roll(hmap, 1, axis=0)
        tr = np.roll(np.roll(hmap, 1, axis=0), -1, axis=1)
        ml = np.roll(hmap, 1, axis=1)
        mr = np.roll(hmap, -1, axis=1)
        bl = np.roll(np.roll(hmap, -1, axis=0), 1, axis=1)
        bc = np.roll(hmap, -1, axis=0)
        br = np.roll(np.roll(hmap, -1, axis=0), -1, axis=1)

        gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)
        gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)
        scale = max(0.25, float(strength)) * 2.0
        nx = -gx * scale
        ny = gy * scale
        nz = np.ones_like(hmap)
        inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
        nx *= inv_len
        ny *= inv_len
        nz *= inv_len

        rgb = np.empty((h_px, w, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.clip((nx * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgb[:, :, 1] = np.clip((ny * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        rgb[:, :, 2] = np.clip((nz * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)

        return _write_cached_png(out_png, rgb.tobytes(), w, h_px)
    except Exception as exc:
        print(f"[Moldavite] Bump->Normal donusum uyarisi ({height_path}): {exc}")
    return None


def _is_file_srgb(file_node: str, is_data: bool = False) -> bool:
    """Determine whether the file node samples its image as sRGB."""
    if is_data:
        return False
    try:
        if cmds.attributeQuery("colorSpace", node=file_node, exists=True):
            cs = (cmds.getAttr(f"{file_node}.colorSpace") or "").strip().lower()
            if any(k in cs for k in ("raw", "linear", "acescg", "data", "non-color", "xyz")):
                return False
            if "srgb" in cs or "rec709" in cs or "rec.709" in cs:
                return True
    except Exception:
        pass
    raw = (cmds.getAttr(f"{file_node}.fileTextureName") or "").strip().lower()
    return not raw.endswith((".exr", ".hdr"))


def _file_texture_failure(node, raw):
    if not raw:
        return f"{node}.fileTextureName is empty"
    return f"{node}.fileTextureName has no available image or UDIM tiles"


def _walk_upstream_file_with_cc(node: str, is_data: bool = False, *, diagnostics=None, translator=None) -> dict | None:
    """Read the source image and processor settings through a supported utility node."""
    ntype = translator.node_type(node) if translator else cmds.nodeType(node)
    if ntype not in ("colorCorrect", "aiColorCorrect", "remapHsv", "remapValue", "reverse", "gammaCorrect"):
        return None
    up_files = _connected_nodes(node, translator, "file")
    if not up_files:
        return None
    fnode = up_files[0]
    raw = (cmds.getAttr(f"{fnode}.fileTextureName") or "").strip()
    path = _resolve_source(fnode, raw)
    if not path:
        if diagnostics is not None:
            diagnostics["failure"] = _file_texture_failure(fnode, raw)
        return None
    if diagnostics is not None:
        diagnostics.update(file=fnode, processor=node)
    info = _read_place2d(fnode, diagnostics=diagnostics, translator=translator)
    info["path"] = path
    info["is_srgb"] = _is_file_srgb(fnode, is_data=is_data)
    if ntype in ("colorCorrect", "aiColorCorrect"):
        sat = _get_float_attr(node, "colSaturation", _get_float_attr(node, "saturation", 1.0))
        gain = _get_float_attr(node, "colGainR", _get_float_attr(node, "multiply", 1.0))
        off = _get_float_attr(node, "colOffsetR", _get_float_attr(node, "add", 0.0))
        gam = _get_float_attr(node, "colGammaX", _get_float_attr(node, "gamma", 1.0))
        if abs(sat - 1.0) > 1e-3:
            info["saturation"] = (sat, sat, sat)
        if abs(gain - 1.0) > 1e-3 or abs(off) > 1e-3:
            info["gain"] = (gain, gain, gain)
            info["cc_offset"] = (off, off, off)
        if abs(gam - 1.0) > 1e-3:
            info["gamma_adjust"] = (gam, gam, gam)
    elif ntype == "gammaCorrect":
        gx = _get_float_attr(node, "gammaX", 1.0)
        gy = _get_float_attr(node, "gammaY", gx)
        gz = _get_float_attr(node, "gammaZ", gx)
        if abs(gx - 1.0) > 1e-3 or abs(gy - 1.0) > 1e-3 or abs(gz - 1.0) > 1e-3:
            info["gamma_adjust"] = (gx, gy, gz)
    elif ntype == "reverse":
        info["gain"] = (-1.0, -1.0, -1.0)
        info["cc_offset"] = (1.0, 1.0, 1.0)
    return info


def _find_connected_tex_info(shader: str, attr: str, is_data: bool = False, *, diagnostics=None,
                             translator=None) -> dict | None:
    """Resolve a connected image or procedural bake and optionally record diagnostics."""
    plug = f"{shader}.{attr}"
    if not cmds.objExists(plug):
        return None
    conns = _connected_nodes(plug, translator, "file")
    if conns:
        fnode = conns[0]
        raw = (cmds.getAttr(f"{fnode}.fileTextureName") or "").strip()
        path = _resolve_source(fnode, raw)
        if path:
            if diagnostics is not None:
                diagnostics["file"] = fnode
            info = _read_place2d(fnode, diagnostics=diagnostics, translator=translator)
            info["path"] = path
            info["is_srgb"] = _is_file_srgb(fnode, is_data=is_data)
            return info
        if diagnostics is not None:
            diagnostics["failure"] = _file_texture_failure(fnode, raw)
    src_plugs = (translator.sources(plug, children=True) if translator else
                 cmds.listConnections(plug, source=True, destination=False, plugs=True) or [])
    if src_plugs:
        source = src_plugs[0]
        src_node = source.split(".")[0]
        node_type = translator.node_type if translator else cmds.nodeType
        if node_type(src_node) != "file":
            cc_info = _walk_upstream_file_with_cc(src_node, is_data=is_data, diagnostics=diagnostics,
                                                 translator=translator)
            if cc_info is not None:
                return cc_info
            path = _bake_procedural_plug(source, f"{shader}.{attr}")
            if path:
                if diagnostics is not None:
                    diagnostics.pop("failure", None)
                    diagnostics["baked"] = source
                # Bakes hold linear values (colorAtPoint samples the rendering space): no sRGB decode.
                return {"path": path, "repeat": (1.0, 1.0), "offset": (0.0, 0.0), "rotate": 0.0, "is_srgb": False,
                        "baked_px": _BAKE_SIZES.get(path, _PROCEDURAL_BAKE_RES)}
            if diagnostics is not None:
                failure = diagnostics.get("failure")
                diagnostics["failure"] = (f"{failure} and the network could not be baked" if failure
                                          else "the network has no usable file and could not be baked")
        elif diagnostics is not None:
            diagnostics.setdefault("failure", "the file connection did not resolve")
    return None


def _get_color_attr(shader: str, attr: str, default=(0.5, 0.5, 0.5)) -> tuple[float, float, float]:
    plug = f"{shader}.{attr}"
    if cmds.objExists(plug):
        val = cmds.getAttr(plug)
        if isinstance(val, list) and val and isinstance(val[0], tuple):
            return (float(val[0][0]), float(val[0][1]), float(val[0][2]))
    return default


def _texture_neutral_color(shader: str, attr: str, default, texture) -> tuple[float, float, float]:
    """Use a neutral color when Maya evaluates the attribute from a sampled texture."""
    if texture:
        return (1.0, 1.0, 1.0)
    return _get_color_attr(shader, attr, default)


def _texture_neutral_float(shader: str, attr: str, default: float, texture) -> float:
    """Scalar version of _texture_neutral_color (roughness, metalness, opacity)."""
    if texture:
        return 1.0
    return _get_float_attr(shader, attr, default)


def _get_float_attr(shader: str, attr: str, default: float = 0.0) -> float:
    plug = f"{shader}.{attr}"
    if cmds.objExists(plug):
        try:
            return float(cmds.getAttr(plug))
        except Exception:
            pass
    return default


def _find_connected_normal_info(shader: str, *, diagnostics=None, translator=None,
                                attr: str = "normalCamera") -> dict | None:
    """Resolve a file or baked normal input (normalCamera, or a coat normal), converting height maps as needed."""
    plug = f"{shader}.{attr}"
    if not cmds.objExists(plug):
        return None
    src_nodes = _connected_nodes(plug, translator)
    node_type = translator.node_type if translator else cmds.nodeType
    for n in src_nodes:
        ntype = node_type(n)
        strength = 1.0
        is_height_bump = False
        bump_mode = None
        if ntype == "bump2d":
            # Maya bump2d.bumpInterp: 0=height, 1=tangent, 2=object
            bump_mode = int(_get_float_attr(n, "bumpInterp", 0))
            strength = 1.0 if bump_mode == 1 else abs(_get_float_attr(n, "bumpDepth", 1.0))
            is_height_bump = bump_mode == 0
        elif ntype == "aiNormalMap":
            strength = abs(_get_float_attr(n, "strength", 1.0))

        if ntype == "file":
            raw = (cmds.getAttr(f"{n}.fileTextureName") or "").strip()
            path = _resolve_source(n, raw)
            if path:
                if diagnostics is not None:
                    diagnostics.update(file=n, normal_node=n)
                info = _read_place2d(n, diagnostics=diagnostics, translator=translator)
                info["path"] = path
                info["strength"] = strength
                return info

        up_files = _connected_nodes(n, translator, "file")
        for fn in up_files:
            raw = (cmds.getAttr(f"{fn}.fileTextureName") or "").strip()
            path = _resolve_source(fn, raw)
            if path:
                if diagnostics is not None:
                    diagnostics.update(file=fn, normal_node=n, bump_mode=bump_mode)
                info = _read_place2d(fn, diagnostics=diagnostics, translator=translator)
                if is_height_bump:
                    conv = _height_to_normal(raw if Path(raw).exists() else path, strength=1.5)
                    if not conv and diagnostics is not None:
                        diagnostics["height_failed"] = True
                    info["path"] = conv or path
                    info["is_bump"] = True
                else:
                    info["path"] = path
                info["strength"] = strength
                return info

        if ntype == "bump2d" and cmds.objExists(f"{n}.bumpValue"):
            b_plugs = (translator.sources(f"{n}.bumpValue") if translator else
                       cmds.listConnections(f"{n}.bumpValue", source=True, destination=False, plugs=True) or [])
            if b_plugs:
                baked = _bake_procedural_plug(b_plugs[0], f"{shader}.bump2d")
                if baked:
                    conv = _height_to_normal(baked, strength=1.5) if is_height_bump else baked
                    if diagnostics is not None:
                        diagnostics.update(baked=b_plugs[0], normal_node=n, bump_mode=bump_mode,
                                           height_failed=is_height_bump and not conv)
                    return {
                        "path": conv or baked,
                        "repeat": (1.0, 1.0),
                        "offset": (0.0, 0.0),
                        "rotate": 0.0,
                        "strength": strength,
                        "is_bump": is_height_bump,
                        "baked_px": _BAKE_SIZES.get(baked, _PROCEDURAL_BAKE_RES),
                    }
    return None


def _pbr_texture(shader, attr, diagnostics, *, is_data=False, normal=False):
    """Record texture lookup outcomes without changing the PBR dict."""
    trace = {} if diagnostics is not None else None
    info = (_find_connected_normal_info(shader, diagnostics=trace) if normal
            else _find_connected_tex_info(shader, attr, is_data=is_data, diagnostics=trace))
    if trace is not None:
        diagnostics.setdefault("textures", {})[attr] = (info, trace)
    return info


def _extract_child_pbr(shader: str, depth: int = 0, *, diagnostics=None, read_texture=_pbr_texture,
                       translator=None) -> dict:
    """Read the reduced PBR inputs of a layer or mix shader child."""
    res = {
        "albedo": (0.5, 0.5, 0.5),
        "metallic": 0.0,
        "roughness": 0.35,
        "specular": 1.0,
        "coat": 0.0,
        "coat_rough": 0.1,
        "transmission": 0.0,
        "emission": (0.0, 0.0, 0.0),
        "ior": 1.5,
        "presence": 1.0,
        "tex_albedo": None,
        "tex_rough": None,
        "tex_metal": None,
        "tex_normal": None,
    }
    exists = bool(shader and cmds.objExists(shader))
    if diagnostics is not None:
        diagnostics.update(shader=shader, limited=exists and depth > 3)
    if not exists or depth > 3:
        return res
    st = translator.node_type(shader) if translator else cmds.nodeType(shader)
    res["tex_normal"] = read_texture(shader, "normalCamera", diagnostics, normal=True)
    if st == "openPBRSurface":
        bw = _get_float_attr(shader, "baseWeight", 1.0)
        res["tex_albedo"] = read_texture(shader, "baseColor", diagnostics)
        bc = _texture_neutral_color(shader, "baseColor", (0.8, 0.8, 0.8), res["tex_albedo"])
        res["albedo"] = (bc[0] * bw, bc[1] * bw, bc[2] * bw)
        res["tex_metal"] = read_texture(shader, "baseMetalness", diagnostics, is_data=True)
        res["metallic"] = _texture_neutral_float(shader, "baseMetalness", 0.0, res["tex_metal"])
        res["tex_rough"] = read_texture(shader, "specularRoughness", diagnostics, is_data=True)
        res["roughness"] = _texture_neutral_float(shader, "specularRoughness", 0.3, res["tex_rough"])
        res["specular"] = _get_float_attr(shader, "specularWeight", 1.0)
        res["ior"] = _get_float_attr(shader, "specularIOR", 1.5)
        res["coat"] = _get_float_attr(shader, "coatWeight", 0.0)
        res["coat_rough"] = _get_float_attr(shader, "coatRoughness", 0.05)
        res["transmission"] = _get_float_attr(shader, "transmissionWeight", 0.0)
        em_lum = _get_float_attr(shader, "emissionLuminance", 0.0)
        em_c = _get_color_attr(shader, "emissionColor", (1.0, 1.0, 1.0))
        em_s = em_lum / 1000.0 if em_lum > 20.0 else em_lum
        res["emission"] = (em_c[0] * em_s, em_c[1] * em_s, em_c[2] * em_s)
        res["presence"] = max(0.0, min(1.0, _get_float_attr(shader, "geometryOpacity", 1.0)))
    elif st in ("standardSurface", "aiStandardSurface"):
        bw = _get_float_attr(shader, "base", 1.0)
        res["tex_albedo"] = read_texture(shader, "baseColor", diagnostics)
        bc = _texture_neutral_color(shader, "baseColor", (0.8, 0.8, 0.8), res["tex_albedo"])
        res["albedo"] = (bc[0] * bw, bc[1] * bw, bc[2] * bw)
        res["tex_metal"] = read_texture(shader, "metalness", diagnostics, is_data=True)
        res["metallic"] = _texture_neutral_float(shader, "metalness", 0.0, res["tex_metal"])
        res["tex_rough"] = read_texture(shader, "specularRoughness", diagnostics, is_data=True)
        res["roughness"] = _texture_neutral_float(shader, "specularRoughness", 0.2, res["tex_rough"])
        res["specular"] = _get_float_attr(shader, "specular", 1.0)
        res["ior"] = _get_float_attr(shader, "specularIOR", 1.5)
        res["coat"] = _get_float_attr(shader, "coat", 0.0)
        res["coat_rough"] = _get_float_attr(shader, "coatRoughness", 0.1)
        res["transmission"] = _get_float_attr(shader, "transmission", 0.0)
        em_w = _get_float_attr(shader, "emission", 0.0)
        em_c = _get_color_attr(shader, "emissionColor", (1.0, 1.0, 1.0))
        res["emission"] = (em_c[0] * em_w, em_c[1] * em_w, em_c[2] * em_w)
        op_c = _get_color_attr(shader, "opacity", (1.0, 1.0, 1.0))
        res["presence"] = max(0.0, min(1.0, (op_c[0] + op_c[1] + op_c[2]) / 3.0))
    elif st in ("aiMixShader", "layeredShader"):
        res = _blend_layered_or_mix_pbr(shader, depth + 1, diagnostics=diagnostics, read_texture=read_texture,
                                        translator=translator)
    else:
        res["tex_albedo"] = read_texture(shader, "color", diagnostics)
        res["albedo"] = _texture_neutral_color(shader, "color", (0.5, 0.5, 0.5), res["tex_albedo"])
        res["emission"] = _get_color_attr(shader, "incandescence", (0.0, 0.0, 0.0))
        tr_c = _get_color_attr(shader, "transparency", (0.0, 0.0, 0.0))
        res["presence"] = max(0.0, min(1.0, 1.0 - (tr_c[0] + tr_c[1] + tr_c[2]) / 3.0))
        if st == "lambert":
            res["specular"] = 0.0
            res["roughness"] = 0.8
        elif st == "blinn":
            res["roughness"] = max(0.05, min(0.95, _get_float_attr(shader, "eccentricity", 0.3)))
        elif st == "phong":
            cp = max(2.0, _get_float_attr(shader, "cosinePower", 20.0))
            res["roughness"] = max(0.05, min(0.95, math.sqrt(2.0 / (cp + 2.0))))
    return res


def _composite_channel(base_val, base_tex: dict | None, top_val, top_tex: dict | None, mask_w: float, mask_tex: dict | None, *, is_color: bool, invert_mask: bool = False) -> dict | None:
    """Bake a PNG when a layer or mask has an image input."""
    if not (base_tex or top_tex or mask_tex):
        return None
    oiiotool = pipeline.find_tool("oiiotool")
    b_src = base_tex["path"] if base_tex else base_val
    t_src = top_tex["path"] if top_tex else top_val
    m_src = mask_tex["path"] if mask_tex else mask_w
    try:
        out = pipeline.composite_masked_png(
            b_src, t_src, m_src, cache_root(),
            is_color=is_color, invert_mask=invert_mask, res=_PROCEDURAL_BAKE_RES,
            oiiotool=oiiotool,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if not out:
        return None
    return {"path": str(out), "repeat": (1.0, 1.0), "offset": (0.0, 0.0), "rotate": 0.0, "is_srgb": is_color}


def _lerp_pbr(base: dict, top: dict, w: float, mask_tex: dict | None = None, invert_mask: bool = False,
              *, diagnostics=None, live_channels=()) -> dict:
    w = max(0.0, min(1.0, float(w)))
    eff_w = (1.0 - w) if (invert_mask and mask_tex is None) else w
    eff_inv = 1.0 - eff_w
    def composite(channel, key):
        if channel in live_channels:
            return None
        return _composite_channel(base[channel], base[key], top[channel], top[key], w, mask_tex,
                                  is_color=channel == "albedo", invert_mask=invert_mask)

    comp_alb = composite("albedo", "tex_albedo")
    comp_rgh = composite("roughness", "tex_rough")
    comp_met = composite("metallic", "tex_metal")
    # A baked composite already holds both layers, including their constants.
    result = {
        "albedo": (1.0, 1.0, 1.0) if comp_alb else tuple(base["albedo"][i] * eff_inv + top["albedo"][i] * eff_w for i in range(3)),
        "metallic": 1.0 if comp_met else base["metallic"] * eff_inv + top["metallic"] * eff_w,
        "roughness": 1.0 if comp_rgh else base["roughness"] * eff_inv + top["roughness"] * eff_w,
        "specular": base["specular"] * eff_inv + top["specular"] * eff_w,
        "coat": base["coat"] * eff_inv + top["coat"] * eff_w,
        "coat_rough": base["coat_rough"] * eff_inv + top["coat_rough"] * eff_w,
        "transmission": base["transmission"] * eff_inv + top["transmission"] * eff_w,
        "emission": tuple(base["emission"][i] * eff_inv + top["emission"][i] * eff_w for i in range(3)),
        "ior": base["ior"] * eff_inv + top["ior"] * eff_w,
        "presence": base["presence"] * eff_inv + top["presence"] * eff_w,
        "tex_albedo": comp_alb or (top["tex_albedo"] if (eff_w >= 0.5 and top["tex_albedo"]) else (base["tex_albedo"] or top["tex_albedo"])),
        "tex_rough": comp_rgh or (top["tex_rough"] if (eff_w >= 0.5 and top["tex_rough"]) else (base["tex_rough"] or top["tex_rough"])),
        "tex_metal": comp_met or (top["tex_metal"] if (eff_w >= 0.5 and top["tex_metal"]) else (base["tex_metal"] or top["tex_metal"])),
        "tex_normal": top["tex_normal"] or base["tex_normal"],
    }
    if diagnostics is not None:
        diagnostics.update(base=base, top=top, result=result, weight=eff_w, mask=mask_tex,
                           composites={"albedo": comp_alb, "roughness": comp_rgh, "metallic": comp_met})
    return result


def _blend_layered_or_mix_pbr(shader: str, depth: int = 0, *, diagnostics=None, extract=None, lerp=None,
                              read_texture=_pbr_texture, translator=None) -> dict:
    """Blend the reduced PBR inputs of a Maya layeredShader or Arnold aiMixShader."""
    extract = _extract_child_pbr if extract is None else extract
    lerp = _lerp_pbr if lerp is None else lerp
    node_type = translator.node_type if translator else cmds.nodeType
    st = node_type(shader)

    def child(attr, connections):
        trace = {} if diagnostics is not None and connections else None
        if trace is not None:
            diagnostics.setdefault("children", {})[attr] = trace
        return extract(connections[0] if connections else "", depth + 1, diagnostics=trace)

    def blend(base, top, weight, mask, attr, *, invert=False):
        trace = {"mask_attr": attr} if diagnostics is not None else None
        if trace is not None:
            diagnostics.setdefault("blends", []).append(trace)
        return lerp(base, top, weight, mask_tex=mask, invert_mask=invert, diagnostics=trace)

    if st == "aiMixShader":
        mix_w = max(0.0, min(1.0, _get_float_attr(shader, "mix", 0.5)))
        mix_tex = read_texture(shader, "mix", diagnostics, is_data=True)
        s1_c = _connected_nodes(f"{shader}.shader1", translator)
        s2_c = _connected_nodes(f"{shader}.shader2", translator)
        p1 = child("shader1", s1_c)
        p2 = child("shader2", s2_c) if s2_c else p1
        return blend(p1, p2, mix_w, mix_tex, "mix")

    # Maya layeredShader: inputs[0] is the top layer, inputs[N-1] the base.
    indices = cmds.getAttr(f"{shader}.inputs", multiIndices=True) or [0]
    layers = []
    for idx in indices:
        color = f"inputs[{idx}].color"
        transparency = f"inputs[{idx}].transparency"
        c_plug = f"{shader}.{color}"
        conns = _connected_nodes(c_plug, translator)
        is_texture = conns and node_type(conns[0]) in ("file", "checker", "ramp", "noise", "fractal")
        if conns and not is_texture and translator:
            signals = translator.sources(c_plug, children=True)
            is_texture = bool(signals and translator.translate(signals[0]) is not None)
        if conns and not is_texture:
            pbr = child(color, conns)
        else:
            pbr = extract("", depth + 1)
            if conns:
                pbr["tex_albedo"] = read_texture(shader, color, diagnostics)
            pbr["albedo"] = _texture_neutral_color(shader, color, (0.5, 0.5, 0.5), pbr["tex_albedo"])
        tr = _get_color_attr(shader, transparency, (0.0, 0.0, 0.0))
        tr_tex = read_texture(shader, transparency, diagnostics, is_data=True)
        alpha = max(0.0, min(1.0, 1.0 - (tr[0] + tr[1] + tr[2]) / 3.0))
        layers.append((pbr, alpha, tr_tex, transparency))

    if not layers:
        return extract("", depth + 1)
    acc = layers[-1][0]
    if diagnostics is not None:
        diagnostics["bottom_mask"] = layers[-1][3]
    for pbr, alpha, tr_tex, transparency in reversed(layers[:-1]):
        acc = blend(acc, pbr, alpha, tr_tex, transparency, invert=bool(tr_tex))
    return acc
