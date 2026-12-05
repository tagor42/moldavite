"""Render ayarlarını Maya ve bağımsız kuyruk arasında eşler."""

from __future__ import annotations

import array
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


def find_tool(name: str, extra=()) -> str | None:
    found = shutil.which(name)
    candidates = [found, f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}", *extra]
    if name in {"oiiotool", "maketx"}:
        if __package__:
            from .cycles_render import cycles_root
        else:
            from cycles_render import cycles_root

        candidates.insert(0, str(cycles_root() / "install-maya" / "bin" / name))
        candidates.append(f"/Applications/Autodesk/Arnold/mtoa/2027/bin/{name}")
    for path in candidates:
        try:
            if path and Path(path).is_file() and os.access(path, os.X_OK):
                return str(path)
        except OSError:
            continue
    return None


DEFAULT_AOVS = ("albedo", "normal", "depth")


def aov_paths(directory, stem, names):
    return {name: directory / f"{stem}.{name}.exr" for name in names}


def complete_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except FileNotFoundError:
        return False


def multilayer_path(exr: Path, enabled: bool, aovs: dict[str, Path]) -> Path | None:
    if enabled and aovs:
        return exr.with_name(f"{exr.stem}.multilayer.exr")
    return None


def multilayer_passes(aovs: dict[str, Path], light_groups: dict[str, Path]) -> dict[str, Path]:
    return {**aovs, **{f"lg_{name}": path for name, path in light_groups.items()}}


def write_json(path, fields):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(fields, stream, indent=2, ensure_ascii=False)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


IMAGE_FORMAT_EXTS = {
    "png": ".png",
    "jpg": ".jpg",
    "jpeg": ".jpg",
    "webp": ".webp",
    "tiff": ".tif",
    "tif": ".tif",
    "exr": ".exr",
}


def image_ext(fmt: str) -> str:
    return IMAGE_FORMAT_EXTS.get((fmt or "png").lower(), ".png")


def preview_resolution(width: int, height: int) -> tuple[int, int]:
    """Fit the interactive preview within 960×540 without enlarging small renders."""
    scale = min(1.0, 960 / width, 540 / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def apply_hdr_postfx_np(
    x,
    bloom_intensity: float = 0.0,
    bloom_threshold: float = 1.0,
    bloom_radius: int = 4,
    glare_type: str = "fog_glow",
    vignette: float = 0.0,
    wb_kelvin: int = 6500,
    highlight_burn: float = 0.0,
    depth_arr=None,
    depth_fog_strength: float = 0.0,
    fog_color: tuple[float, float, float] = (0.72, 0.80, 0.90),
    fog_start: float = 50.0,
    fog_end: float = 1500.0,
):
    """Applies linear 32-bit HDR Post-FX: White Balance, Depth Fog, Highlight Burn, Fog/Anamorphic/Star Glare, and Vignette."""
    import numpy as np

    h, w, _ = x.shape
    out = x
    if int(wb_kelvin) != 6500:
        t_wb = (float(wb_kelvin) - 6500.0) / 3500.0
        r_mul = max(0.5, 1.0 - 0.35 * t_wb)
        b_mul = max(0.5, 1.0 + 0.35 * t_wb)
        out = out * np.array([r_mul, 1.0, b_mul], dtype=np.float32)

    fog_s = max(0.0, min(1.0, float(depth_fog_strength)))
    if fog_s > 0.001 and depth_arr is not None and depth_arr.shape[:2] == (h, w):
        span = max(1e-3, float(fog_end) - float(fog_start))
        valid = np.isfinite(depth_arr) & (depth_arr > 1e-4) & (depth_arr < 1e7)
        t_fog = np.where(valid, np.clip((depth_arr - float(fog_start)) / span, 0.0, 1.0), 0.0).astype(np.float32)
        factor = (1.0 - np.exp(-t_fog * (fog_s * 3.0))) * fog_s
        fc = np.array(fog_color[:3], dtype=np.float32).reshape(1, 1, 3)
        out = out * (1.0 - factor[:, :, None]) + fc * factor[:, :, None]

    hb = max(0.0, min(1.0, float(highlight_burn)))
    if hb > 0.001:
        out = out / (1.0 + hb * 0.65 * np.maximum(out, 0.0))

    b_int = max(0.0, float(bloom_intensity))
    if b_int > 0.001 and w >= 16 and h >= 16:
        thresh = max(0.05, float(bloom_threshold))
        rad = max(1, min(10, int(bloom_radius)))
        gtype = (glare_type or "fog_glow").lower()
        bright = np.maximum(out - thresh, 0.0)

        def _blur_2d(img, passes: int):
            cur = img
            for _ in range(passes):
                cur = (
                    cur
                    + np.roll(cur, 1, axis=0)
                    + np.roll(cur, -1, axis=0)
                    + np.roll(cur, 1, axis=1)
                    + np.roll(cur, -1, axis=1)
                ) * 0.2
            return cur

        def _upsample_nn(img, factor: int):
            return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)[:h, :w, :]

        if gtype in ("fog_glow", "fog_and_anamorphic", "fog_and_star"):
            p1 = _blur_2d(bright[::2, ::2, :].copy(), passes=max(2, rad))
            p2 = _blur_2d(bright[::4, ::4, :].copy(), passes=max(2, rad + 1))
            p3 = _blur_2d(bright[::8, ::8, :].copy(), passes=max(2, rad + 2)) if (w >= 32 and h >= 32) else None
            glow = _upsample_nn(p1, 2) * 0.30 + _upsample_nn(p2, 4) * 0.45
            if p3 is not None:
                glow = glow + _upsample_nn(p3, 8) * 0.55
            out = out + glow * (b_int * 0.55)

        if gtype in ("anamorphic", "fog_and_anamorphic"):
            ds_x = bright[::2, ::2, :].copy()
            s_passes = max(4, rad * 3)
            for _ in range(s_passes):
                ds_x = (ds_x + np.roll(ds_x, 1, axis=1) + np.roll(ds_x, -1, axis=1) + np.roll(ds_x, 2, axis=1) + np.roll(ds_x, -2, axis=1)) * 0.2
            tint = np.array([0.85, 0.95, 1.15], dtype=np.float32)
            out = out + _upsample_nn(ds_x, 2) * tint * (b_int * 0.85)

        if gtype in ("star", "fog_and_star"):
            ds_h = bright[::2, ::2, :].copy()
            ds_v = ds_h.copy()
            s_passes = max(4, rad * 3)
            for _ in range(s_passes):
                ds_h = (ds_h + np.roll(ds_h, 1, axis=1) + np.roll(ds_h, -1, axis=1) + np.roll(ds_h, 2, axis=1) + np.roll(ds_h, -2, axis=1)) * 0.2
                ds_v = (ds_v + np.roll(ds_v, 1, axis=0) + np.roll(ds_v, -1, axis=0) + np.roll(ds_v, 2, axis=0) + np.roll(ds_v, -2, axis=0)) * 0.2
            out = out + (_upsample_nn(ds_h, 2) + _upsample_nn(ds_v, 2)) * (b_int * 0.75)

    vig = max(0.0, min(1.0, float(vignette)))
    if vig > 0.001:
        yy, xx = np.ogrid[0:h, 0:w]
        ny = (yy - (h - 1) * 0.5) / max(1.0, h * 0.5)
        nx = (xx - (w - 1) * 0.5) / max(1.0, w * 0.5)
        r2 = nx * nx + ny * ny
        vig_mask = np.clip(1.0 - (vig * 0.55) * r2, 0.15, 1.0).astype(np.float32)
        out = out * vig_mask[:, :, None]

    return out


def apply_display_grading_np(
    srgb,
    contrast: float = 0.0,
    saturation: float = 1.0,
    sharpen: float = 0.0,
):
    """Applies display-space photographic grading: Contrast, Saturation, and 3x3 Unsharp Mask Sharpen."""
    import numpy as np

    out = srgb
    c = max(-1.0, min(1.0, float(contrast)))
    if abs(c) > 0.001:
        gain = 1.0 + c * 0.85
        out = np.clip((out - 0.5) * gain + 0.5, 0.0, 1.0)
    sat = max(0.0, min(2.0, float(saturation)))
    if abs(sat - 1.0) > 0.001:
        luma = (out[:, :, 0] * 0.2126 + out[:, :, 1] * 0.7152 + out[:, :, 2] * 0.0722)[:, :, None]
        out = np.clip(luma + (out - luma) * sat, 0.0, 1.0)
    sh = max(0.0, min(1.0, float(sharpen)))
    if sh > 0.001 and out.shape[0] >= 4 and out.shape[1] >= 4:
        blur = (
            out * 4.0
            + np.roll(out, 1, axis=0)
            + np.roll(out, -1, axis=0)
            + np.roll(out, 1, axis=1)
            + np.roll(out, -1, axis=1)
        ) * 0.125
        out = np.clip(out + (out - blur) * (sh * 1.25), 0.0, 1.0)
    return out


# ---------------------------------------------------------------------------
# Display transforms
# ---------------------------------------------------------------------------
# "aces" is the ACES 1.0 SDR-video output transform for an sRGB display, the same view Maya
# 2027 uses by default. Inside Maya (mayapy ships PyOpenColorIO) it is the exact OCIO
# transform from the built-in ACES 1.3 config. Without OCIO it falls back to Stephen Hill's
# fit of the RRT + sRGB ODT, which stays within a few percent of the exact transform.
# "filmic" is the Narkowicz curve the plugin used before (labelled "ACES" at the time).

ACES_OCIO_CONFIG = "cg-config-v2.1.0_aces-v1.3_ocio-v2.3"
ACES_OCIO_INPUT = "Linear Rec.709 (sRGB)"
ACES_OCIO_DISPLAY = "sRGB - Display"
ACES_OCIO_VIEW = "ACES 1.0 - SDR Video"
DEFAULT_EXPOSURE = 1.0
TONEMAP_KEYS = ("aces", "linear_srgb", "reinhard", "filmic", "maya_view")
_ACES_PROCESSOR: list = []
_ACES_SPACE_PROCESSORS: dict = {}
_MAYA_VIEW_PROCESSORS: dict = {}
_SCENE_TO_REC709_CACHE: dict = {}
_OCIO_CONFIG_MATRIX_CACHE: dict = {}
_ACES_FIT_IN = ((0.59719, 0.35458, 0.04823), (0.07600, 0.90834, 0.01566), (0.02840, 0.13383, 0.83777))
_ACES_FIT_OUT = ((1.60475, -0.53108, -0.07367), (-0.10208, 1.10813, -0.00605), (-0.00327, -0.07276, 1.07602))
_REC709_SPACE_NAMES = frozenset({
    "",
    "linear",
    "rec709",
    "rec.709",
    "scene-linear rec.709-srgb",
    "scene-linear rec 709/srgb",
    "lin_rec709_scene",
    "lin_rec709",
    "lin_srgb",
    "linear rec.709 (srgb)",
    "linear srgb",
    "linear rec.709",
})
_REC709_OCIO_CANDIDATES = (
    "lin_rec709_scene",
    "scene-linear Rec.709-sRGB",
    "Linear Rec.709 (sRGB)",
    "lin_rec709",
    "lin_srgb",
)
_SRGB_OCIO_CANDIDATES = (
    "srgb_rec709_scene",
    "srgb_texture",
    "sRGB Encoded Rec.709 (sRGB)",
    "sRGB - Texture",
)
_REC709_CHROMATICITIES = (0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290)


def is_rec709_space(name: str | None) -> bool:
    """Whether a scene-linear colour space name is Rec.709 / sRGB or unset."""
    return (name or "").strip().lower() in _REC709_SPACE_NAMES


def _chromaticities_are_rec709(chromaticities) -> bool:
    if not chromaticities or len(chromaticities) != 8:
        return True
    return all(abs(float(a) - b) < 1e-3 for a, b in zip(chromaticities, _REC709_CHROMATICITIES))


def _mat3_inv(m):
    (a, b, c), (d, e, f), (g, h, i) = m
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    if abs(det) < 1e-12:
        return None
    inv = 1.0 / det
    return (
        ((e * i - f * h) * inv, (c * h - b * i) * inv, (b * f - c * e) * inv),
        ((f * g - d * i) * inv, (a * i - c * g) * inv, (c * d - a * f) * inv),
        ((d * h - e * g) * inv, (b * g - a * h) * inv, (a * e - b * d) * inv),
    )


def _mat3_mul(a, b):
    return tuple(
        tuple(sum(a[r][k] * b[k][c] for k in range(3)) for c in range(3))
        for r in range(3)
    )


def _rgb_to_xyz_from_chromaticities(chrom):
    rx, ry, gx, gy, bx, by, wx, wy = (float(v) for v in chrom)
    if any(v <= 1e-6 for v in (ry, gy, by, wy)):
        return None
    prim = (
        (rx / ry, gx / gy, bx / by),
        (1.0, 1.0, 1.0),
        ((1.0 - rx - ry) / ry, (1.0 - gx - gy) / gy, (1.0 - bx - by) / by),
    )
    inv_prim = _mat3_inv(prim)
    if inv_prim is None:
        return None
    w_xyz = (wx / wy, 1.0, (1.0 - wx - wy) / wy)
    scales = tuple(sum(inv_prim[r][c] * w_xyz[c] for c in range(3)) for r in range(3))
    return tuple(tuple(prim[r][c] * scales[c] for c in range(3)) for r in range(3))


_IDENTITY_RGB = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
_MATRIX_TRANSFORM = r"!<MatrixTransform>(?:\s*\{([^{}]*)\}|[ \t]*\n(.+))"


def _ocio_rgb_matrix(transform):
    """Read a matrix or a group of matrices that acts linearly on RGB."""
    children = [transform]
    if transform.startswith("!<GroupTransform>"):
        group = re.fullmatch(r"!<GroupTransform>\s+children:\s*(.+)", transform, re.DOTALL)
        if not group:
            return None
        prefix, *children = re.split(r"^[ \t]*-[ \t]+", group[1], flags=re.MULTILINE)
        if prefix.strip() or not children:
            return None
    rgb = _IDENTITY_RGB
    for value in children:
        node = re.fullmatch(_MATRIX_TRANSFORM, value.strip(), re.DOTALL)
        if not node:
            return None
        child = node[1] if node[1] is not None else node[2]
        matrix = re.search(r"\bmatrix:\s*\[([^\]]*)\]", child)
        offset = re.search(r"\boffset:\s*\[([^\]]*)\]", child)
        try:
            values = [float(v) for v in matrix[1].split(",") if v.strip()] if matrix else []
            if offset and any(float(v) for v in offset[1].split(",") if v.strip()):
                return None
        except ValueError:
            return None
        if len(values) != 16 or not all(map(math.isfinite, values)):
            return None
        if any(values[i] for i in (3, 7, 11)):
            return None
        mat = tuple(tuple(values[i:i + 3]) for i in (0, 4, 8))
        if re.search(r"\bdirection:\s*inverse\b", child):
            if any(values[12:15]) or (mat := _mat3_inv(mat)) is None:
                return None
        rgb = _mat3_mul(mat, rgb)
    return rgb


def _parse_ocio_config_matrices(config_path: str) -> dict[str, tuple]:
    """Parse scene-linear to-reference 3x3 matrices from an .ocio config (pure-Python fallback)."""
    key = str(config_path)
    if key in _OCIO_CONFIG_MATRIX_CACHE:
        return _OCIO_CONFIG_MATRIX_CACHE[key]
    result: dict[str, tuple] = {}
    try:
        text = Path(config_path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        _OCIO_CONFIG_MATRIX_CACHE[key] = result
        return result
    text = re.sub(r"^[ \t]*#[^\n]*$", "", text, flags=re.MULTILINE)
    section = re.search(r"^colorspaces:[^\n]*\n(.*?)(?=^[\w-]+[ \t]*:|\Z)", text, re.MULTILINE | re.DOTALL)
    blocks = re.split(r"^[ \t]*-\s+!<ColorSpace>[ \t]*$", section[1], flags=re.MULTILINE) if section else []
    for block in blocks[1:]:
        name_m = re.search(r"^([ \t]+)name:", block, re.MULTILINE)
        if not name_m:
            continue
        parts = re.split(rf"^{name_m[1]}([\w-]+):[ \t]*", block, flags=re.MULTILINE)
        fields = {key: value.strip() for key, value in zip(parts[1::2], parts[2::2])}
        names = [fields["name"], *fields.get("aliases", "").strip("[]").split(",")]
        mat = None
        reference_keys = ("to_scene_reference", "to_reference", "from_scene_reference", "from_reference")
        for field in reference_keys:
            if field in fields and (mat := _ocio_rgb_matrix(fields[field])) is not None:
                if field.startswith("from_"):
                    mat = _mat3_inv(mat)
                if mat is not None:
                    break
        if not fields.keys() & set(reference_keys) and fields.get("encoding") == "scene-linear":
            mat = _IDENTITY_RGB
        if mat is not None:
            for n in names:
                n = n.strip().strip("\"'")
                if n:
                    result[n.lower()] = mat
    _OCIO_CONFIG_MATRIX_CACHE[key] = result
    return result


def _load_ocio_config(config_path: str = ""):
    try:
        import PyOpenColorIO as ocio
    except Exception:
        return None, None
    try:
        if config_path and Path(config_path).is_file():
            return ocio, ocio.Config.CreateFromFile(str(config_path))
        return ocio, ocio.Config.CreateFromBuiltinConfig(ACES_OCIO_CONFIG)
    except Exception:
        return ocio, None


def _find_ocio_space(config, candidates):
    for name in candidates:
        if not name:
            continue
        try:
            cs = config.getColorSpace(name)
            if cs is not None:
                return cs.getName()
        except Exception:
            continue
    return None


def scene_linear_to_rec709_matrix(
    rendering_space: str = "",
    ocio_config: str = "",
    chromaticities=None,
):
    """3x3 row-major matrix from a scene-linear rendering space to linear Rec.709, or None if no conversion is needed."""
    space = (rendering_space or "").strip()
    cfg = (ocio_config or "").strip()
    chrom_key = tuple(round(float(v), 6) for v in chromaticities) if chromaticities and len(chromaticities) == 8 else None
    if is_rec709_space(space):
        if space or chrom_key is None or _chromaticities_are_rec709(chrom_key):
            return None
    cache_key = (space.lower(), cfg, chrom_key)
    if cache_key in _SCENE_TO_REC709_CACHE:
        return _SCENE_TO_REC709_CACHE[cache_key]

    mat = None
    if space:
        ocio, config = _load_ocio_config(cfg)
        if config is not None:
            src_name = _find_ocio_space(config, (space, ocio.ROLE_SCENE_LINEAR if cfg else ""))
            dst_name = _find_ocio_space(config, _REC709_OCIO_CANDIDATES)
            if src_name and dst_name:
                try:
                    cpu = config.getProcessor(src_name, dst_name).getDefaultCPUProcessor()
                    cols = []
                    for basis in ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
                        rgb = list(basis)
                        converted = cpu.applyRGB(rgb)
                        cols.append(rgb if converted is None else converted)
                    mat = tuple(tuple(float(cols[c][r]) for c in range(3)) for r in range(3))
                except Exception:
                    mat = None
        if mat is None and cfg and Path(cfg).is_file():
            matrices = _parse_ocio_config_matrices(cfg)
            src_m = matrices.get(space.lower())
            dst_m = None
            for cand in _REC709_OCIO_CANDIDATES:
                dst_m = matrices.get(cand.lower())
                if dst_m is not None:
                    break
            if src_m is not None and dst_m is not None:
                inv_dst = _mat3_inv(dst_m)
                if inv_dst is not None:
                    mat = _mat3_mul(inv_dst, src_m)
    if mat is None and chrom_key is not None and not _chromaticities_are_rec709(chrom_key):
        src_xyz = _rgb_to_xyz_from_chromaticities(chrom_key)
        rec709_xyz = _rgb_to_xyz_from_chromaticities(_REC709_CHROMATICITIES)
        if src_xyz is not None and rec709_xyz is not None:
            inv_709 = _mat3_inv(rec709_xyz)
            if inv_709 is not None:
                mat = _mat3_mul(inv_709, src_xyz)
    _SCENE_TO_REC709_CACHE[cache_key] = mat
    return mat


def convert_scene_linear_to_rec709_np(
    x,
    rendering_space: str = "",
    ocio_config: str = "",
    chromaticities=None,
):
    """Convert (H, W, 3) scene-linear RGB to linear Rec.709; returns x unchanged for Rec.709."""
    mat = scene_linear_to_rec709_matrix(rendering_space, ocio_config, chromaticities)
    if mat is None:
        return x
    import numpy as np

    m = np.asarray(mat, dtype=np.float32)
    return np.asarray(x, dtype=np.float32) @ m.T


def rec709_to_scene_linear_matrix(
    rendering_space: str = "",
    ocio_config: str = "",
    chromaticities=None,
):
    """3x3 row-major matrix from linear Rec.709 to a scene-linear rendering space, or None if Rec.709."""
    space = (rendering_space or "").strip()
    if is_rec709_space(space):
        return None
    to_rec709 = scene_linear_to_rec709_matrix(space, ocio_config, chromaticities)
    if to_rec709 is not None:
        inv = _mat3_inv(to_rec709)
        if inv is not None:
            return inv
    import arnold_lights

    return arnold_lights._FROM_REC709.get(space.lower())


def _maya_view_ocio_processor(
    render_ocio_config: str = "",
    rendering_space: str = "",
    maya_display: str = "",
    maya_view: str = "",
):
    """Cached OCIO CPU processor for Maya's active display/view transform, or None without PyOpenColorIO."""
    key = ((render_ocio_config or "").strip(), (rendering_space or "").strip(),
           (maya_display or "").strip(), (maya_view or "").strip())
    if key in _MAYA_VIEW_PROCESSORS:
        return _MAYA_VIEW_PROCESSORS[key]
    ocio, config = _load_ocio_config(key[0])
    proc = None
    if config is not None:
        try:
            src = _find_ocio_space(config, (key[1], ocio.ROLE_SCENE_LINEAR))
            display = key[2] or config.getDefaultDisplay()
            view = key[3] or config.getDefaultView(display)
            if src and display and view:
                transform = ocio.DisplayViewTransform(src=src, display=display, view=view)
                proc = config.getProcessor(transform).getDefaultCPUProcessor()
        except Exception:
            proc = None
    _MAYA_VIEW_PROCESSORS[key] = proc
    return proc


def _aces_ocio_processor():
    """Cached OCIO CPU processor for the ACES output transform, or None without PyOpenColorIO."""
    if not _ACES_PROCESSOR:
        try:
            import PyOpenColorIO as ocio

            config = ocio.Config.CreateFromBuiltinConfig(ACES_OCIO_CONFIG)
            transform = ocio.DisplayViewTransform(src=ACES_OCIO_INPUT, display=ACES_OCIO_DISPLAY,
                                                  view=ACES_OCIO_VIEW)
            _ACES_PROCESSOR.append(config.getProcessor(transform).getDefaultCPUProcessor())
        except Exception:
            _ACES_PROCESSOR.append(None)
    return _ACES_PROCESSOR[0]


def _aces_space_ocio_processor(
    rendering_space: str = "",
    render_ocio_config: str = "",
    chromaticities=None,
):
    """Cached OCIO CPU processor mapping ``rendering_space`` directly to ``ACES 1.0 - SDR Video``.

    Eliminates a separate Python/NumPy ``scene_linear -> Rec.709`` matrix multiply when the scene's
    linear primaries match a space in ``ACES_OCIO_CONFIG`` (such as ``ACEScg``).
    """
    rec709_proc = _aces_ocio_processor()
    if rec709_proc is None:
        return None
    if chromaticities is not None:
        return None
    if is_rec709_space(rendering_space):
        return rec709_proc
    key = ((rendering_space or "").strip(), (render_ocio_config or "").strip())
    if key in _ACES_SPACE_PROCESSORS:
        return _ACES_SPACE_PROCESSORS[key]
    proc = None
    try:
        import PyOpenColorIO as ocio

        builtin = ocio.Config.CreateFromBuiltinConfig(ACES_OCIO_CONFIG)
        src = _find_ocio_space(builtin, (key[0],))
        if src:
            scene_mat = scene_linear_to_rec709_matrix(key[0], key[1], None)
            builtin_mat = _ocio_space_to_rec709_from_processor(ocio, builtin, src)
            if (
                scene_mat is not None
                and builtin_mat is not None
                and all(abs(scene_mat[r][c] - builtin_mat[r][c]) <= 1e-4 for r in range(3) for c in range(3))
            ):
                transform = ocio.DisplayViewTransform(src=src, display=ACES_OCIO_DISPLAY, view=ACES_OCIO_VIEW)
                proc = builtin.getProcessor(transform).getDefaultCPUProcessor()
    except Exception:
        proc = None
    _ACES_SPACE_PROCESSORS[key] = proc
    return proc


def aces_backend() -> str:
    """'ocio' when the exact transform is available, otherwise 'fit'."""
    return "ocio" if _aces_ocio_processor() is not None else "fit"


def aces_fit_scalar(x: float) -> float:
    """Per-channel RRT+ODT curve of Hill's fit, without the gamut matrices (no-numpy fallback)."""
    return (x * (x + 0.0245786) - 0.000090537) / (x * (0.983729 * x + 0.4329510) + 0.238081)


def narkowicz_scalar(x: float) -> float:
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)


def aces_fit_np(x):
    """Hill's ACES 1.0 RRT + sRGB ODT fit. Linear Rec.709 in, display-linear Rec.709 out."""
    import numpy as np

    v = np.asarray(x, dtype=np.float64) @ np.array(_ACES_FIT_IN).T
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081)
    return np.clip(v @ np.array(_ACES_FIT_OUT).T, 0.0, 1.0)


def srgb_encode_np(x):
    import numpy as np

    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-12), 1.0 / 2.4) - 0.055)


def tonemap_display_np(
    x,
    tonemap: str = "aces",
    gamma: float = 2.2,
    *,
    rendering_space: str = "",
    render_ocio_config: str = "",
    maya_display: str = "",
    maya_view: str = "",
    chromaticities=None,
    _owned: bool = False,
):
    """Map exposed scene-linear RGB (H x W x 3) to display-encoded values in 0..1."""
    import numpy as np

    tm = (tonemap or "aces").lower()
    gam = max(1.0, min(3.0, float(gamma)))
    use_srgb = abs(gam - 2.2) < 0.01
    if _owned:
        buf = x
    else:
        buf = np.array(x, dtype=np.float32, copy=True, order="C")
        np.maximum(buf, np.float32(0.0), out=buf)
    if tm == "maya_view":
        processor = _maya_view_ocio_processor(render_ocio_config, rendering_space, maya_display, maya_view)
        if processor is not None:
            processor.applyRGB(buf)
            np.clip(buf, 0.0, 1.0, out=buf)
            return buf
        # Fallback when PyOpenColorIO is unavailable: convert to linear Rec.709 and apply ACES fit.
        tm = "aces"
    if tm == "aces" and use_srgb:
        direct = _aces_space_ocio_processor(rendering_space, render_ocio_config, chromaticities)
        if direct is not None:
            direct.applyRGB(buf)
            np.clip(buf, 0.0, 1.0, out=buf)
            return buf
    # Convert non-Rec.709 scene-linear buffers to linear Rec.709 before Moldavite's tonemaps.
    # Keep negative out-of-gamut components intact for the OCIO ACES processor so AP1 gamut is preserved.
    x_709 = convert_scene_linear_to_rec709_np(buf, rendering_space, render_ocio_config, chromaticities)
    if tm == "aces":
        processor = _aces_ocio_processor() if use_srgb else None
        if processor is not None:
            out = buf if x_709 is buf else np.ascontiguousarray(x_709, dtype=np.float32)
            processor.applyRGB(out)
            np.clip(out, 0.0, 1.0, out=out)
            return out
        lin = aces_fit_np(np.maximum(x_709, 0.0))
    elif tm == "filmic":
        x_pos = np.maximum(x_709, 0.0)
        lin = (x_pos * (2.51 * x_pos + 0.03)) / (x_pos * (2.43 * x_pos + 0.59) + 0.14)
    elif tm == "reinhard":
        x_pos = np.maximum(x_709, 0.0)
        lin = x_pos / (1.0 + x_pos)
    else:
        lin = np.maximum(x_709, 0.0)
    lin = np.clip(lin, 0.0, 1.0)
    return srgb_encode_np(lin) if use_srgb else np.power(np.maximum(lin, 1e-12), 1.0 / gam)


def display_rgb8_np(
    arr,
    *,
    tonemap,
    exposure,
    gamma,
    postfx,
    rendering_space: str = "",
    render_ocio_config: str = "",
    maya_display: str = "",
    maya_view: str = "",
    chromaticities=None,
):
    """Convert top-down linear RGB pixels to the production display encoding."""
    import numpy as np

    tm = (tonemap or "aces").lower()
    exp = float(exposure) if tm != "linear_srgb" else 1.0
    gam = max(1.0, min(3.0, float(gamma)))

    x = np.array(arr, dtype=np.float32, copy=True, order="C")
    if exp != 1.0:
        x *= np.float32(exp)
    np.maximum(x, np.float32(0.0), out=x)
    owned = True
    if postfx and postfx.get("enabled", False):
        x = apply_hdr_postfx_np(
            x,
            bloom_intensity=float(postfx.get("bloom_intensity", 0.0)),
            bloom_threshold=float(postfx.get("bloom_threshold", 1.0)),
            bloom_radius=int(postfx.get("bloom_radius", 4)),
            glare_type=str(postfx.get("glare_type", "fog_glow")),
            vignette=float(postfx.get("vignette", 0.0)),
            wb_kelvin=int(postfx.get("wb_kelvin", 6500)),
            highlight_burn=float(postfx.get("highlight_burn", 0.0)),
            depth_arr=postfx.get("depth_arr"),
            depth_fog_strength=float(postfx.get("depth_fog_strength", 0.0)),
            fog_color=tuple(postfx.get("fog_color", (0.72, 0.80, 0.90))),
            fog_start=float(postfx.get("fog_start", 50.0)),
            fog_end=float(postfx.get("fog_end", 1500.0)),
        )
        owned = False
    srgb = tonemap_display_np(
        x,
        tm,
        gam,
        rendering_space=rendering_space,
        render_ocio_config=render_ocio_config,
        maya_display=maya_display,
        maya_view=maya_view,
        chromaticities=chromaticities,
        _owned=owned,
    )
    if postfx and postfx.get("enabled", False):
        srgb = apply_display_grading_np(
            srgb,
            contrast=float(postfx.get("contrast", 0.0)),
            saturation=float(postfx.get("saturation", 1.0)),
            sharpen=float(postfx.get("sharpen", 0.0)),
        )
        srgb = apply_cinematic_postfx_np(
            srgb,
            shadows=float(postfx.get("shadows", 0.0)),
            midtones=float(postfx.get("midtones", 0.0)),
            highlights=float(postfx.get("highlights", 0.0)),
            chroma_aberration=float(postfx.get("chroma_aberration", 0.0)),
            film_grain=float(postfx.get("film_grain", 0.0)),
        )
        u8 = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(u8)
    if srgb.dtype == np.float32 and srgb.flags.c_contiguous:
        srgb *= np.float32(255.0)
        srgb += np.float32(0.5)
        np.clip(srgb, 0.0, 255.0, out=srgb)
        return srgb.astype(np.uint8)
    u8 = np.clip(srgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    return np.ascontiguousarray(u8)


def write_png8(path: Path, pixels: bytes, width: int, height: int, *,
               alpha: bool = False, compression: int = 6) -> Path:
    """Write packed, top-down RGB(A) pixels to a deterministic PNG and publish it atomically."""
    stride = width * (4 if alpha else 3)
    if width <= 0 or height <= 0 or len(pixels) != stride * height:
        raise ValueError("PNG pixel data does not match the image dimensions")

    def chunk(stream, name, data):
        stream.write(struct.pack(">I", len(data)))
        stream.write(name)
        stream.write(data)
        stream.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(name))))

    # Each scanline starts with filter byte 0 (no filter).
    filtered = bytearray((stride + 1) * height)
    for row in range(height):
        start = row * (stride + 1) + 1
        filtered[start:start + stride] = pixels[row * stride:(row + 1) * stride]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".silica-png-", dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with staged.open("wb") as stream:
            stream.write(b"\x89PNG\r\n\x1a\n")
            chunk(stream, b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6 if alpha else 2, 0, 0, 0))
            chunk(stream, b"IDAT", zlib.compress(filtered, compression))
            chunk(stream, b"IEND", b"")
        staged.replace(path)
    return path


# PNG and TIFF stay untagged, as ffmpeg wrote them: OIIO would otherwise tag them sRGB (PNG sRGB,
# gAMA and cHRM chunks, TIFF Exif ColorSpace), which colour-managed viewers such as Preview on a
# wide-gamut display show differently from the untagged files. A colour space OIIO does not
# know leaves both untagged; the 8-bit sRGB-encoded values are the same either way.
_UNTAGGED = ("--attrib", "oiio:ColorSpace", "Unknown")
_ERASE_IMAGE_ATTRIBUTES = ("--eraseattrib", ".*")
_STRAIGHT_ALPHA = ("--attrib:type=int", "oiio:UnassociatedAlpha", "1")


def _still_options(fmt: str, quality: int) -> list[str]:
    if fmt in ("jpg", "jpeg"):
        # Map the previous MJPEG quantizer to libjpeg's quality scale and retain 4:4:4 sampling.
        quant_scale = 7 * round(1 + (100 - quality) * 0.30)
        jpeg_quality = round(100 - quant_scale / 2 if quant_scale <= 100 else 5000 / quant_scale)
        return ["--attrib", "jpeg:subsampling", "4:4:4", "--compression", f"jpeg:{jpeg_quality}"]
    if fmt == "webp":
        return ["--compression", f"webp:{quality}"]
    if fmt in ("tiff", "tif"):
        return ["--compression", "lzw", *_UNTAGGED]
    return ["--attrib", "png:compressionLevel", str(round((100 - quality) * 0.09)), *_UNTAGGED]


def write_image8(
    out_path: Path, pixels: bytes, width: int, height: int, *,
    oiiotool: str | None, ffmpeg: str | None = None, image_format: str = "png",
    image_quality: int = 90, alpha: bool = False,
) -> Path:
    """Encode already quantized display pixels."""
    fmt = image_format
    q = max(1, min(100, int(image_quality)))
    png_level = int(round((100 - q) * 0.09))
    qscale = int(round(1 + (100 - q) * 0.30))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if oiiotool:
        options = _still_options(fmt, q)
        if alpha:
            options = [*_STRAIGHT_ALPHA, *options]
        with TemporaryDirectory(prefix="silica-still-") as directory:
            source = Path(directory) / "pixels.png"
            write_png8(source, pixels, width, height, alpha=alpha, compression=0)
            # The pixels carry straight alpha and every writer gets them unchanged. With --autopremult
            # the read would premultiply the encoded values and OIIO's WebP writer would unpremultiply
            # in linear light, darkening semi-transparent pixels.
            try:
                subprocess.run(
                    [oiiotool, "--no-autopremult", str(source), "-d", "uint8", *options, "-o", str(out_path)],
                    check=True,
                )
                return out_path
            except (OSError, subprocess.CalledProcessError) as exc:
                if not ffmpeg:
                    raise
                # A found but broken oiiotool (missing libraries, wrong architecture) still gets the still out.
                reason = f"exit {exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else exc
                print(f"[Moldavite] oiiotool ({oiiotool}) could not write {out_path.name} ({reason}); "
                      "writing it with ffmpeg.")

    if not ffmpeg:
        raise RuntimeError("oiiotool or ffmpeg is required to write a display image.")
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo",
        "-pix_fmt", "rgba" if alpha else "rgb24", "-s", f"{width}x{height}", "-i", "pipe:0",
    ]
    if fmt in ("jpg", "jpeg"):
        cmd.extend(["-c:v", "mjpeg", "-qmin", "1", "-qmax", "31", "-q:v", str(qscale)])
    elif fmt == "webp":
        cmd.extend(["-c:v", "libwebp", "-quality", str(q)])
    elif fmt in ("tiff", "tif"):
        cmd.extend(["-c:v", "tiff", "-compression_algo", "lzw"])
    else:
        cmd.extend(["-c:v", "png", "-compression_level", str(png_level)])
    subprocess.run(cmd + [str(out_path)], input=pixels, check=True)
    return out_path


def pfm_to_image(
    pfm_path: Path,
    out_path: Path,
    ffmpeg: str | None = None,
    tonemap: str = "aces",
    exposure: float = DEFAULT_EXPOSURE,
    image_format: str = "png",
    image_quality: int = 90,
    gamma: float = 2.2,
    raw_pfm_path: Path | None = None,
    denoise_mix: int = 100,
    postfx: dict | None = None,
    alpha_pfm_path: Path | None = None,
    transparent_bg: bool = False,
    *,
    oiiotool: str | None = None,
) -> Path:
    """32-bit float PFM verisini ACES/Reinhard/Linear tonemap, denoise karisimi, HDR Post-FX ve istege bagli RGBA Alpha ile kaydeder."""
    w, h, data, _ = _read_pfm_file(pfm_path)
    raw_data = None
    if int(denoise_mix) < 100 and raw_pfm_path and raw_pfm_path.is_file() and raw_pfm_path != pfm_path:
        rw, rh, raw, rc = _read_pfm_file(raw_pfm_path)
        if (rw, rh, rc) == (w, h, 3):
            raw_data = raw
    alpha_data = None
    fmt = (image_format or "png").lower()
    if supports_alpha(fmt, transparent_bg) and alpha_pfm_path and alpha_pfm_path.is_file():
        aw, ah, alpha, ac = _read_pfm_file(alpha_pfm_path)
        if (aw, ah) == (w, h):
            alpha_data = alpha[::ac]
    oiiotool = oiiotool or find_tool("oiiotool")
    return _float_to_image(
        data, w, h, out_path, oiiotool=oiiotool, ffmpeg=ffmpeg or find_tool("ffmpeg"),
        tonemap=tonemap, exposure=exposure,
        fmt=fmt, image_quality=image_quality, gamma=gamma, raw_data=raw_data, denoise_mix=denoise_mix,
        postfx=postfx, alpha_data=alpha_data,
    )


def supports_alpha(fmt: str, transparent_bg: bool) -> bool:
    return transparent_bg and fmt in ("png", "tiff", "tif", "webp")


_MIN_VISIBLE_ALPHA = 0.5 / 255


def visible_alpha_np(alpha):
    """Pixels whose alpha is finite and at least 1 in 8 bits (>= 0.5/255); the rest count as alpha 0."""
    import numpy as np

    return np.isfinite(alpha) & (alpha >= _MIN_VISIBLE_ALPHA)


def straight_rgb_np(associated_rgb, alpha):
    """Unpremultiply covered pixels and return their mask at 8-bit alpha precision."""
    import numpy as np

    visible = visible_alpha_np(alpha)
    straight = np.divide(associated_rgb, alpha[..., None], out=np.zeros_like(associated_rgb),
                         where=visible[..., None])
    return straight, visible


def _float_to_image(data, w, h, out_path, *, ffmpeg, oiiotool, tonemap, exposure, fmt,
                    image_quality, gamma, raw_data, denoise_mix, postfx, alpha_data, associated_alpha=False,
                    rendering_space: str = "", render_ocio_config: str = "",
                    maya_display: str = "", maya_view: str = "", chromaticities=None):
    """Transform top-down float buffers and encode their display pixels."""
    alpha = max(0, min(100, int(denoise_mix))) / 100.0
    inv_alpha = 1.0 - alpha
    use_rgba = alpha_data is not None
    unpremultiply = use_rgba and associated_alpha
    tm = (tonemap or "aces").lower()
    exp = exposure if tm != "linear_srgb" else 1.0
    gam = max(1.0, min(3.0, float(gamma)))
    use_srgb = abs(gam - 2.2) < 0.01
    inv_gam = 1.0 / gam

    raw_bytes: bytes
    try:
        import numpy as np

        arr = np.asarray(data, dtype=np.float32).reshape(h, w, 3)
        if raw_data is not None:
            rarr = np.asarray(raw_data, dtype=np.float32).reshape(h, w, 3)
            arr = arr * alpha + rarr * inv_alpha
        if use_rgba:
            a_f = np.asarray(alpha_data, dtype=np.float32).reshape(h, w)
            if unpremultiply:
                arr, visible = straight_rgb_np(arr, a_f)
                a_f = np.where(visible, a_f, 0.0)
            else:
                a_f = np.where(np.isfinite(a_f), a_f, 0.0)
            a_f = np.clip(a_f, 0.0, 1.0)
        rgb_u8 = display_rgb8_np(
            arr, tonemap=tm, exposure=exposure, gamma=gam, postfx=postfx,
            rendering_space=rendering_space, render_ocio_config=render_ocio_config,
            maya_display=maya_display, maya_view=maya_view, chromaticities=chromaticities,
        )
        if unpremultiply:
            rgb_u8[~visible] = 0
        if use_rgba:
            rgba_u8 = np.empty((h, w, 4), dtype=np.uint8)
            rgba_u8[:, :, :3] = rgb_u8
            rgba_u8[:, :, 3] = (a_f * 255.0 + 0.5).astype(np.uint8)
            raw_bytes = np.ascontiguousarray(rgba_u8).tobytes()
        else:
            raw_bytes = rgb_u8.tobytes()
    except Exception:
        channels_out = 4 if use_rgba else 3
        rgb_out = bytearray(w * h * channels_out)
        row_floats = w * 3
        conv_mat = scene_linear_to_rec709_matrix(rendering_space, render_ocio_config, chromaticities)
        scalar_tm = "aces" if tm == "maya_view" else tm
        for y in range(h):
            src_row = y * row_floats
            dst_row = y * w * channels_out
            for px in range(w):
                av = alpha_data[y * w + px] if use_rgba else 1.0
                if not math.isfinite(av) or av < _MIN_VISIBLE_ALPHA:
                    av = 0.0
                rgb_px = [0.0, 0.0, 0.0]
                for c in range(3):
                    val = data[src_row + px * 3 + c]
                    if raw_data is not None:
                        val = val * alpha + raw_data[src_row + px * 3 + c] * inv_alpha
                    if unpremultiply and av > 0:
                        val /= av
                    rgb_px[c] = val * exp
                if conv_mat is not None:
                    r0, g0, b0 = max(rgb_px[0], 0.0), max(rgb_px[1], 0.0), max(rgb_px[2], 0.0)
                    rgb_px = [
                        conv_mat[0][0] * r0 + conv_mat[0][1] * g0 + conv_mat[0][2] * b0,
                        conv_mat[1][0] * r0 + conv_mat[1][1] * g0 + conv_mat[1][2] * b0,
                        conv_mat[2][0] * r0 + conv_mat[2][1] * g0 + conv_mat[2][2] * b0,
                    ]
                for c in range(3):
                    x_val = rgb_px[c]
                    if unpremultiply and av <= 0:
                        v = 0
                    elif x_val <= 0.0:
                        v = 0
                    else:
                        if scalar_tm == "aces":
                            x_val = aces_fit_scalar(x_val)
                        elif scalar_tm == "filmic":
                            x_val = narkowicz_scalar(x_val)
                        elif scalar_tm == "reinhard":
                            x_val = x_val / (1.0 + x_val)
                        if x_val >= 1.0:
                            v = 255
                        elif use_srgb:
                            if x_val <= 0.0031308:
                                v = int(x_val * 12.92 * 255.0 + 0.5)
                            else:
                                v = int((1.055 * (x_val ** (1.0 / 2.4)) - 0.055) * 255.0 + 0.5)
                        else:
                            v = int((x_val ** inv_gam) * 255.0 + 0.5)
                    rgb_out[dst_row + px * channels_out + c] = v
                if use_rgba:
                    rgb_out[dst_row + px * 4 + 3] = int(min(av, 1.0) * 255.0 + 0.5)
        raw_bytes = bytes(rgb_out)

    return write_image8(
        out_path, raw_bytes, w, h, oiiotool=oiiotool, ffmpeg=ffmpeg,
        image_format=fmt, image_quality=image_quality, alpha=use_rgba,
    )


def still_has_alpha(path) -> bool:
    """Whether a PNG, TIFF or WebP still stores an alpha channel, read from its header only."""
    import struct

    try:
        with open(path, "rb") as stream:
            head = stream.read(32)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                return head[25] in (4, 6)  # IHDR colour type: grey + alpha, RGBA
            if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
                if head[12:16] == b"VP8X":
                    return bool(head[20] & 0x10)
                if head[12:16] == b"VP8L":  # lossless: the alpha_is_used bit after width and height
                    return bool(int.from_bytes(head[21:25], "little") >> 28 & 1)
                return False
            if head[:4] in (b"II*\0", b"MM\0*"):
                order = "<" if head[:2] == b"II" else ">"
                stream.seek(struct.unpack(order + "I", head[4:8])[0])
                count, = struct.unpack(order + "H", stream.read(2))
                for _ in range(count):
                    tag, kind, _n, value = struct.unpack(order + "HHI4s", stream.read(12))
                    if tag == 338:  # ExtraSamples: Moldavite writes one, for alpha
                        return True
                    if tag == 277:  # SamplesPerPixel
                        samples = struct.unpack(order + ("H" if kind == 3 else "I"), value[:2 if kind == 3 else 4])[0]
                        if samples in (2, 4):
                            return True
    except (OSError, struct.error, IndexError):
        pass
    return False


def _composite_straight_still(image: Path, target: Path, ffmpeg: str) -> None:
    # Decode to RGBA first so WebP's YUVA is blended in display RGB too.
    result = subprocess.run([
        ffmpeg, "-y", "-loglevel", "error", "-i", str(image), "-frames:v", "1",
        "-vf", "format=rgba,scale=alphablend=uniform_color,format=rgb24", str(target),
    ], capture_output=True, text=True)
    if result.returncode or not complete_file(target):
        raise RuntimeError(f"Could not composite video frame {image.name}: {result.stderr.strip()}")


def encode_frames(frames, output, ffmpeg, fps, codec, crf: int = 18, preset: str = "medium", *,
                  exr_sources=None, display=None, find_tool=find_tool):
    """Encode ordered stills, with a list of EXR paths or None entries for transparent sequences."""
    if not frames:
        raise ValueError("At least one image frame is required for video encoding.")
    if exr_sources is not None and len(exr_sources) != len(frames):
        raise ValueError("Provide one EXR source (or None) per video frame.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staged_ext = ".png" if exr_sources is not None else Path(frames[0]).suffix.lower() or ".png"
    opaque_display = {**(display or {}), "image_format": "png", "transparent_bg": False}
    if (display or {}).get("transparent_bg"):
        # The transparent still never used a custom OCIO view (exr_to_image drops it with transparency),
        # nor did the video before e0a2b15. Keep the video frames on the still's display transform.
        opaque_display["ocio_config"] = ""
    with TemporaryDirectory(prefix=".silica-video-", dir=output.parent) as temp:
        stage = Path(temp)
        fallback_count = 0
        for index, frame in enumerate(frames):
            image = Path(frame).resolve(strict=True)
            if image.stat().st_size == 0:
                raise RuntimeError(f"Video frame is empty: {image}")
            target = stage / f"{index:06d}{staged_ext}"
            if exr_sources is None:
                target.symlink_to(image)
                continue
            source = exr_sources[index]
            if source is not None and complete_file(source := Path(source)):
                exr_to_image(source, target, find_tool, **opaque_display)
            else:
                _composite_straight_still(image, target, ffmpeg)
                fallback_count += still_has_alpha(image)  # an opaque still composites to itself
        if fallback_count:
            print(f"[Moldavite] Video used display-space compositing for {fallback_count} of {len(frames)} frames. "
                  "Semi-transparent edges and translucent objects are darker than the render. "
                  "Turn off Transparent Background or keep the EXRs to avoid this.")
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
            "-start_number", "0", "-i", str(stage / f"%06d{staged_ext}"),
            "-frames:v", str(len(frames)), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        ]
        crf_val = str(max(10, min(35, int(crf))))
        preset_val = preset if preset in ("fast", "medium", "slow") else "medium"
        if codec == "prores":
            cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
        elif codec == "h265":
            cmd += [
                "-c:v", "libx265", "-crf", crf_val, "-preset", preset_val,
                "-pix_fmt", "yuv420p", "-tag:v", "hvc1", "-movflags", "+faststart",
            ]
        else:
            cmd += [
                "-c:v", "libx264", "-crf", crf_val, "-preset", preset_val,
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ]
        rendered = stage / output.name
        result = subprocess.run(cmd + [str(rendered)], capture_output=True, text=True)
        if result.returncode or not rendered.is_file() or not rendered.stat().st_size:
            raise RuntimeError(f"Video encoding error: {result.stderr.strip()}")
        rendered.replace(output)
    return output


def pack_multilayer_exr(
    beauty_exr: Path,
    aov_paths: dict[str, Path],
    out_exr: Path,
    oiiotool: str | None,
) -> Path | None:
    """Beauty + AOV EXR dosyalarini tek bir Nuke/Fusion uyumlu Multilayer (multi-part) EXR icinde paketler."""
    if not oiiotool or not beauty_exr.is_file():
        return None
    if not aov_paths or not all(map(complete_file, aov_paths.values())):
        return None
    cmd = [oiiotool, str(beauty_exr), "--attrib", "name", "beauty"]
    for name, p in aov_paths.items():
        cmd.extend([str(p), "--attrib", "name", name])
    out_exr.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".silica-multilayer-", dir=out_exr.parent) as directory:
        staged = Path(directory) / out_exr.name
        res = subprocess.run([*cmd, "--siappendall", "-o", str(staged)], capture_output=True, text=True)
        if res.returncode or not complete_file(staged):
            return None
        staged.replace(out_exr)
    return out_exr


# ---------------------------------------------------------------------------
# Denoising and derived HDR outputs (shared by Maya, the Frame Buffer and the queue)
# ---------------------------------------------------------------------------

DENOISED_SUFFIX = ".denoised.exr"
LIGHT_GROUP_REST = "lightgroups_rest"


def denoised_exr_path(beauty_exr: Path) -> Path:
    """Path of the OIDN-denoised beauty written next to the raw beauty EXR."""
    return beauty_exr.with_name(beauty_exr.stem + DENOISED_SUFFIX)


DENOISE_SETTINGS = (
    "denoise", "final_denoiser", "oidn_device", "oidn_quality", "oidn_use_aovs", "oidn_clean_aux", "denoise_mix",
)


def wants_denoise(settings: dict) -> bool:
    return bool(settings.get("denoise")) and int(settings.get("denoise_mix", 100)) > 0


def cycles_denoised_exr(beauty: Path, settings: dict, find_tool, *, required: bool = False) -> Path | None:
    """Use the driver's denoised EXR and bake the mix once, before display or packing."""
    if not wants_denoise(settings):
        return None
    denoiser_label = "MetalFX" if str(settings.get("final_denoiser", "oidn")).lower() == "metalfx" else "OIDN"
    denoised = denoised_exr_path(beauty)
    if not complete_file(denoised):
        if required:
            raise RuntimeError(f"Denoised EXR was not written: {denoised.name}")
        print(f"[Moldavite] Cycles {denoiser_label} did not write {denoised.name}; using the raw render.")
        return None

    mix = min(100, int(settings.get("denoise_mix", 100)))
    if mix < 100:
        oiiotool = find_tool("oiiotool")
        if not oiiotool:
            raise RuntimeError("oiiotool is required to bake the Cycles denoise mix.")
        # Both inputs use the same windows. Append the raw alpha without doing arithmetic on it.
        with TemporaryDirectory(prefix=".silica-denoised-", dir=denoised.parent) as directory:
            staged = Path(directory) / denoised.name
            res = subprocess.run([
                oiiotool, str(denoised), "--ch", "R,G,B", "--mulc", str(mix / 100),
                str(beauty), "--ch", "R,G,B", "--mulc", str((100 - mix) / 100), "--add",
                str(beauty), "--ch", "A", "--chappend", "--chnames", "R,G,B,A",
                "--attrib:type=string", "silica:denoiser", denoiser_label,
                "--attrib:type=int", "silica:denoise_mix", str(mix),
                "-d", "float", "--compression", "zip", "-o", str(staged),
            ], capture_output=True, text=True)
            if res.returncode or not complete_file(staged):
                raise RuntimeError(f"Could not bake denoise mix for {denoised.name}: {res.stderr.strip()}")
            staged.replace(denoised)
    return denoised


def light_group_rest_path(directory: Path, stem: str) -> Path:
    return directory / f"{stem}.{LIGHT_GROUP_REST}.exr"


# OIIO can scramble PFM scanlines once the float payload reaches this size.
_PFM_LIMIT = 64 * 1024 * 1024


def _read_pfm_stream(stream):
    channels = {b"PF": 3, b"Pf": 1}.get(stream.readline().strip())
    width, height = map(int, stream.readline().split())
    scale = float(stream.readline())
    if channels is None or width <= 0 or height <= 0 or scale == 0:
        raise ValueError("Invalid PFM header")
    count = width * height * channels
    data = array.array("f")
    try:
        data.fromfile(stream, count)
    except EOFError as exc:
        raise ValueError("Incomplete PFM pixels") from exc
    if (scale < 0) != (sys.byteorder == "little"):
        data.byteswap()
    stride = width * channels
    for top in range(0, (height // 2) * stride, stride):
        bottom = count - stride - top
        data[top:top + stride], data[bottom:bottom + stride] = (
            data[bottom:bottom + stride], data[top:top + stride])
    return width, height, data, channels


def _read_pfm_file(path):
    with Path(path).open("rb") as stream:
        return _read_pfm_stream(stream)


def read_pfm(path: Path):
    """Top-down (H, W, 3) float32 pixels of a colour PFM written by the driver, or None."""
    try:
        import numpy as np

        with Path(path).open("rb") as stream:
            if stream.readline().strip() != b"PF":
                return None
            width, height = map(int, stream.readline().split())
            scale = float(stream.readline())
            if width <= 0 or height <= 0 or scale == 0:
                return None
            byte_count = width * height * 12
            raw = stream.read(byte_count)
        if len(raw) != byte_count:
            return None
        dtype = "<f4" if scale < 0 else ">f4"
        arr = np.frombuffer(raw, dtype=dtype).reshape(height, width, 3)
        return np.ascontiguousarray(arr[::-1], dtype=np.float32)
    except (ImportError, OSError, ValueError):
        pass
    return None


def _image_command(tool, *args):
    return subprocess.run([tool, "--evaloff", "--no-autopremult", *map(str, args)],
                          check=True, capture_output=True, text=True).stdout


def _image_spec(tool, path, *, attributes=False):
    info = "--info:format=xml:verbose=1" if attributes else "--info:format=xml"
    try:
        return ET.fromstring(_image_command(tool, info, path))
    except ET.ParseError as exc:
        raise ValueError(f"Invalid image metadata for {path}") from exc


def _channel_names(spec):
    return [channel.text for channel in spec.findall("channelnames/channelname")]


def parse_exr_color_space_xml(spec) -> tuple[str, tuple[float, ...] | None]:
    """Extract (oiio:ColorSpace, chromaticities) from an oiiotool --info:format=xml ImageSpec."""
    color_space = ""
    chromaticities = None
    if spec is None:
        return color_space, chromaticities
    for attrib in spec.findall("attrib"):
        name = (attrib.attrib.get("name") or "").strip()
        text = (attrib.text or "").strip()
        if not text:
            continue
        if name == "oiio:ColorSpace":
            if text.lower() not in ("unknown", "linear"):
                color_space = text
        elif name == "chromaticities":
            parts = [p for p in re.split(r"[\s,]+", text) if p]
            if len(parts) == 8:
                try:
                    chromaticities = tuple(float(p) for p in parts)
                except ValueError:
                    chromaticities = None
    return color_space, chromaticities


def read_exr_color_space(exr_path: Path, oiiotool: str | None) -> tuple[str, tuple[float, ...] | None]:
    """Read rendering-space metadata (oiio:ColorSpace, chromaticities) from an EXR via oiiotool."""
    if not oiiotool or not exr_path:
        return "", None
    try:
        spec = _image_spec(oiiotool, exr_path, attributes=True)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return "", None
    return parse_exr_color_space_xml(spec)


def _read_exr_strips(exr, oiiotool, channels, directory):
    spec = _image_spec(oiiotool, exr)
    w, h, x, y = (int(spec.findtext(key)) for key in ("width", "height", "x", "y"))
    if w < 1 or h < 1:
        raise ValueError(f"Invalid image dimensions for {exr.name}: {w}x{h}")
    names = _channel_names(spec)
    try:
        selected = []
        for channel in channels:
            if isinstance(channel, int) or (isinstance(channel, str) and channel.isdigit() and channel not in names):
                index = int(channel)
                if not 0 <= index < len(names):
                    raise IndexError(index)
            else:
                index = names.index(channel)
            selected.append(str(index))
    except (IndexError, ValueError) as exc:
        raise ValueError(f"Missing channels {channels} in {exr.name}") from exc

    # PFM stores either one or three floats per pixel. Use RGB blocks plus a grayscale tail.
    nch = len(selected)
    jobs = []
    command = [exr, "-d", "float"]
    for first in range(0, nch, 3):
        group = selected[first:first + 3]
        if len(group) == 2:
            group.append(group[-1])
        stored = len(group)
        row_bytes = w * stored * 4
        rows = (_PFM_LIMIT - 1) // row_bytes
        if rows < 1:
            raise ValueError(f"Unsupported PFM strip dimensions for {exr.name}: {w}x{h}")
        command += ["--dup", "--ch", ",".join(group), "--chnames", "Y" if stored == 1 else "R,G,B"]
        for row in range(0, h, rows):
            height = min(rows, h - row)
            strip = directory / f"c{first}-y{row}.pfm"
            command += ["--dup", "--cut", f"{w}x{height}{x:+d}{y + row:+d}", "-o", strip, "--pop"]
            jobs.append((first, row, height, stored, strip))
        command += ["--pop"]
    _image_command(oiiotool, *command)

    if len(jobs) == 1 and jobs[0][3] == nch:
        sw, sh, data, sc = _read_pfm_file(jobs[0][-1])
        if (sw, sh, sc) == (w, h, nch):
            return w, h, data
        raise ValueError(f"Invalid PFM strip for {exr.name}")
    data = array.array("f", [0.0]) * (w * h * nch)
    for first, row, height, stored, strip in jobs:
        sw, sh, pixels, sc = _read_pfm_file(strip)
        if (sw, sh, sc) != (w, height, stored):
            raise ValueError(f"Invalid PFM strip for {exr.name}")
        start, end = row * w * nch, (row + height) * w * nch
        if stored == nch:
            data[start:end] = pixels
        else:
            for offset in range(min(stored, nch - first)):
                data[start + first + offset:end:nch] = pixels[offset::stored]
    return w, h, data


def read_exr_pixels(exr, oiiotool, channels=("R", "G", "B"), *, ffmpeg=None, directory=None, as_array=False):
    """Read top-down float pixels in channel order as (H, W, C) or (width, height, flat array).

    Channel names and zero-based indices refer to the first subimage's data window.
    """
    exr = Path(exr)
    channels = tuple(channels)
    if not channels:
        raise ValueError("At least one EXR channel is required")
    if oiiotool:
        try:
            with TemporaryDirectory(prefix=".silica-pixels-", dir=directory) as tmp:
                w, h, data = _read_exr_strips(exr, oiiotool, channels, Path(tmp))
        except (OSError, subprocess.CalledProcessError):
            if not ffmpeg:
                raise
            oiiotool = None
    if not oiiotool:
        if not ffmpeg or channels not in (("R", "G", "B"), (0, 1, 2), (0,)):
            raise RuntimeError(f"oiiotool is required to read channels {channels} from {exr.name}")
        result = subprocess.run([ffmpeg, "-loglevel", "error", "-i", str(exr), "-pix_fmt", "gbrpf32le",
                                 "-f", "image2pipe", "-vcodec", "pfm", "pipe:1"],
                                check=True, capture_output=True)
        w, h, data, stored = _read_pfm_stream(io.BytesIO(result.stdout))
        if channels == (0,) and stored == 3:
            data = data[::3]
        elif stored != len(channels):
            raise ValueError(f"Unexpected number of channels in {exr.name}")
    if as_array:
        return w, h, data
    import numpy as np

    return np.frombuffer(data, dtype=np.float32).reshape(h, w, len(channels))


def _direct_display_transform(
    tonemap,
    exposure,
    gamma,
    *,
    rendering_space: str = "",
    render_ocio_config: str = "",
    maya_display: str = "",
    maya_view: str = "",
    chromaticities=None,
):
    tm = (tonemap or "aces").lower()
    gam = max(1.0, min(3.0, float(gamma)))
    use_srgb = abs(gam - 2.2) < 0.01
    space = (rendering_space or "").strip()
    needs_convert = not is_rec709_space(space)
    if not space and chromaticities and not _chromaticities_are_rec709(chromaticities):
        # Chromaticities-only EXRs fall back to the Python matrix path.
        return None
    ops = []
    if tm != "linear_srgb" and exposure != 1.0:
        ops += ["--mulc", str(float(exposure))]
    ops += ["--clamp:min=0:max=inf"]
    if tm == "maya_view":
        cfg = (render_ocio_config or "").strip()
        if not cfg or not Path(cfg).is_file():
            return None
        src = space or "scene_linear"
        return [*ops, "--ociodisplay:from=" + src, (maya_display or "").strip(),
                (maya_view or "").strip(), "--clamp"]
    if tm == "aces":
        # An OIIO build with the same OCIO config can run Maya's transform directly.
        # The Python fit uses double-precision gamut matrices and is kept for the other cases.
        if not use_srgb or _aces_ocio_processor() is None:
            return None
        src = ACES_OCIO_INPUT
        if needs_convert:
            # Resolve the rendering space in the built-in ACES config; fall back to Python if absent.
            _ocio, builtin = _load_ocio_config("")
            resolved = _find_ocio_space(builtin, (space,)) if builtin is not None else None
            if not resolved:
                return None
            src = resolved
        return [*ops, "--ociodisplay:from=" + src, ACES_OCIO_DISPLAY, ACES_OCIO_VIEW,
                "--clamp"]
    if needs_convert:
        # Convert rendering_space -> linear Rec.709 via OCIO before Moldavite's tonemap.
        cfg = (render_ocio_config or "").strip()
        if cfg and Path(cfg).is_file():
            ops += ["--colorconvert", space, "lin_rec709_scene", "--clamp:min=0:max=inf"]
        else:
            _ocio, builtin = _load_ocio_config("")
            resolved = _find_ocio_space(builtin, (space,)) if builtin is not None else None
            if not resolved:
                return None
            ops += ["--colorconvert", resolved, ACES_OCIO_INPUT, "--clamp:min=0:max=inf"]
    if tm == "reinhard":
        ops += ["--dup", "--addc", "1", "--div"]
    elif tm == "filmic":
        ops += ["--label", "silica_rgb", "--dup", "--mulc", "2.51", "--addc", "0.03", "--mul",
                "silica_rgb", "--dup", "--mulc", "2.43", "--addc", "0.59", "--mul", "--addc", "0.14", "--div"]
    ops += ["--clamp"]
    if use_srgb:
        if needs_convert:
            cfg = (render_ocio_config or "").strip()
            if cfg and Path(cfg).is_file():
                ops += ["--colorconvert", "lin_rec709_scene", "srgb_rec709_scene"]
            else:
                ops += ["--colorconvert", ACES_OCIO_INPUT, "sRGB - Texture"]
        else:
            ops += ["--colorconvert", "linear", "sRGB"]
    elif gam != 1.0:
        ops += ["--powc", str(1.0 / gam)]
    return ops


def _write_exr_display(
    exr,
    out,
    tool,
    *,
    tonemap,
    exposure,
    gamma,
    fmt,
    quality,
    alpha,
    rendering_space: str = "",
    render_ocio_config: str = "",
    maya_display: str = "",
    maya_view: str = "",
    chromaticities=None,
):
    tm = (tonemap or "aces").lower()
    transform = _direct_display_transform(
        tonemap, exposure, gamma,
        rendering_space=rendering_space, render_ocio_config=render_ocio_config,
        maya_display=maya_display, maya_view=maya_view, chromaticities=chromaticities,
    )
    if (transform is None and tm != "maya_view" and not is_rec709_space(rendering_space)
            and scene_linear_to_rec709_matrix(rendering_space, render_ocio_config, chromaticities) is None):
        # A tag by itself cannot supply a gamut conversion. Keep the original still path.
        rendering_space = ""
        transform = _direct_display_transform(tonemap, exposure, gamma)
    if transform is None:
        return False
    try:
        cmd = [tool, "--evaloff", "--no-autopremult", "--noautocrop"]
        env = os.environ.copy()
        env.pop("OCIO", None)
        needs_convert = not is_rec709_space(rendering_space)
        if tm == "maya_view":
            cmd += ["--colorconfig", str(render_ocio_config).strip()]
        elif tm == "aces":
            cmd += ["--colorconfig", f"ocio://{ACES_OCIO_CONFIG}"]
        elif needs_convert:
            cfg = (render_ocio_config or "").strip()
            if cfg and Path(cfg).is_file():
                cmd += ["--colorconfig", cfg]
            else:
                cmd += ["--colorconfig", f"ocio://{ACES_OCIO_CONFIG}"]
        cmd += [str(exr), *_ERASE_IMAGE_ATTRIBUTES]
        names = _channel_names(_image_spec(tool, exr)) if alpha else ()
        alpha_index = str(names.index("A")) if "A" in names else None
        if alpha_index is not None:
            # The float mask is 1 at the inclusive threshold and 0 at every lower float32 value.
            cmd += ["--label", "silica_exr", "--ch", "0,1,2",
                    "silica_exr", "--ch", alpha_index, "--fixnan", "black", "--label", "silica_finite_alpha",
                    "--subc", str(_MIN_VISIBLE_ALPHA), "--mulc", "1e38", "--addc", "1",
                    "--clamp:min=0:max=1", "--label", "silica_visible",
                    "silica_finite_alpha", "--mul", "--label", "silica_alpha",
                    "--chappend", "--chnames", "R,G,B,A", "--unpremult"]
        cmd += ["--ch", "0,1,2", "--chnames", "R,G,B", *transform]
        if alpha_index is not None:
            cmd += ["silica_visible", "--ch", "0,0,0", "--mul",
                    "silica_alpha", "--chappend", "--chnames", "R,G,B,A", *_STRAIGHT_ALPHA]
        options = _still_options(fmt, max(1, min(100, int(quality))))
        subprocess.run([*cmd, "-d", "uint8", *options, "-o", str(out)],
                       check=True, capture_output=True, env=env)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False
    return complete_file(out)


def exr_to_image(
    exr_path: Path,
    image_path: Path,
    find_tool,
    *,
    tonemap: str = "aces",
    exposure: float = DEFAULT_EXPOSURE,
    image_format: str = "png",
    image_quality: int = 90,
    gamma: float = 2.2,
    denoise_mix: int = 100,
    postfx: dict | None = None,
    ocio_config: str = "",
    ocio_display: str = "",
    ocio_view: str = "",
    transparent_bg: bool = False,
    denoise_rgb=None,
    rendering_space: str | None = None,
    render_ocio_config: str = "",
    maya_display: str = "",
    maya_view: str = "",
) -> Path:
    """Write a display image, optionally applying the Cycles IPR denoiser first."""
    ffmpeg = find_tool("ffmpeg")
    oiiotool = find_tool("oiiotool")
    if not (oiiotool or ffmpeg):
        raise RuntimeError("oiiotool or ffmpeg is required to write a display image.")
    fmt = (image_format or "png").lower()
    wants_alpha = supports_alpha(fmt, transparent_bg)
    use_denoiser = denoise_rgb is not None and int(denoise_mix) > 0
    enabled_postfx = postfx and postfx.get("enabled")
    custom_ocio = ocio_config and not transparent_bg and not enabled_postfx
    if ocio_config and not custom_ocio:
        settings = [name for name, enabled in (("Transparent Background", transparent_bg), ("Post-FX", enabled_postfx))
                    if enabled]
        print(f"[Moldavite] Custom OCIO view disabled by {' and '.join(settings)}.")
    eff_space = (rendering_space or "").strip()
    eff_chrom = None
    # An explicit empty rendering space marks a render made without OCIO.
    if rendering_space is None and oiiotool:
        eff_space, eff_chrom = read_exr_color_space(Path(exr_path), oiiotool)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".silica-display-", dir=image_path.parent) as directory:
        stage = Path(directory) / image_path.name
        if oiiotool and not (use_denoiser or enabled_postfx):
            if custom_ocio and apply_ocio_to_image(
                exr_path, stage, oiiotool, ocio_config, ocio_display, ocio_view, exposure=exposure,
                image_format=fmt, image_quality=image_quality, rendering_space=eff_space,
            ):
                stage.replace(image_path)
                return image_path
            if _write_exr_display(
                exr_path, stage, oiiotool, tonemap=tonemap, exposure=exposure,
                gamma=gamma, fmt=fmt, quality=image_quality, alpha=wants_alpha,
                rendering_space=eff_space, render_ocio_config=render_ocio_config,
                maya_display=maya_display, maya_view=maya_view, chromaticities=eff_chrom,
            ):
                stage.replace(image_path)
                return image_path

        try:
            w, h, raw = read_exr_pixels(exr_path, oiiotool, (0, 1, 2), ffmpeg=ffmpeg,
                                        directory=directory, as_array=True)
        except (OSError, subprocess.CalledProcessError, ValueError) as exc:
            raise RuntimeError(f"Could not read EXR pixels: {exr_path}") from exc
        data = raw
        if use_denoiser:
            try:
                import numpy as np
            except ImportError:
                pixels = denoise_rgb(None)
            else:
                pixels = denoise_rgb(np.frombuffer(raw, dtype=np.float32).reshape(h, w, 3))
            if pixels is not None:
                data = pixels.reshape(-1)
        if custom_ocio and use_denoiser and oiiotool:
            source = exr_path
            if data is not raw:
                # Only the denoised pixels require a file for oiiotool's custom OCIO processor.
                source = Path(directory) / "denoised.pfm"
                source.write_bytes(f"PF\n{w} {h}\n-1.0\n".encode("ascii") +
                                   pixels[::-1].astype("<f4", copy=False).tobytes())
            if apply_ocio_to_image(
                source, stage, oiiotool, ocio_config, ocio_display, ocio_view, exposure=exposure,
                image_format=fmt, image_quality=image_quality, rendering_space=eff_space,
            ):
                stage.replace(image_path)
                return image_path

        alpha_data = None
        if oiiotool and wants_alpha:
            try:
                aw, ah, alpha = read_exr_pixels(exr_path, oiiotool, ("A",), directory=directory, as_array=True)
                if (aw, ah) == (w, h):
                    alpha_data = alpha
            except (OSError, subprocess.CalledProcessError, ValueError):
                pass
        _float_to_image(
            data, w, h, stage, ffmpeg=ffmpeg, oiiotool=oiiotool, tonemap=tonemap,
            exposure=exposure, fmt=fmt, image_quality=image_quality, gamma=gamma,
            raw_data=raw if data is not raw and int(denoise_mix) < 100 else None,
            denoise_mix=denoise_mix, postfx=postfx, alpha_data=alpha_data, associated_alpha=True,
            rendering_space=eff_space, render_ocio_config=render_ocio_config,
            maya_display=maya_display, maya_view=maya_view, chromaticities=eff_chrom,
        )
        stage.replace(image_path)
    return image_path


def write_light_group_rest(beauty_exr: Path, group_exrs: dict[str, Path], out_exr: Path, oiiotool: str) -> Path:
    """Write beauty minus the sum of all light-group AOVs.

    Light groups only hold lights that carry a group label. The rest layer holds everything
    else (unlabelled lights, environment, emission), so groups + rest add back to beauty.
    """
    if not group_exrs:
        raise ValueError("write_light_group_rest needs at least one light group")
    cmd = [oiiotool, str(beauty_exr), "--ch", "R,G,B"]
    for path in group_exrs.values():
        cmd += [str(path), "--ch", "0,1,2", "--chnames", "R,G,B", "--sub"]
    out_exr.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".silica-lgrest-", dir=out_exr.parent) as directory:
        staged = Path(directory) / out_exr.name
        res = subprocess.run([*cmd, "-d", "float", "--compression", "zip", "-o", str(staged)],
                             capture_output=True, text=True)
        if res.returncode or not complete_file(staged):
            raise RuntimeError(f"Could not write light-group rest layer: {(res.stderr or res.stdout).strip()[-400:]}")
        staged.replace(out_exr)
    return out_exr


def mix_light_groups_np(beauty_rgb, groups: dict, gains: dict):
    """Re-light a beauty image: beauty + sum((gain - 1) * group).

    With every gain at 1 the result is exactly the beauty, including contributions that are in
    no light group. A gain of 0 removes that group's light.
    """
    import numpy as np

    result = np.array(beauty_rgb, dtype=np.float32, copy=True)
    for name, layer in groups.items():
        gain = float(gains.get(name, 1.0))
        if gain != 1.0:
            result += (gain - 1.0) * np.asarray(layer, dtype=np.float32)
    return result


def light_group_aov_paths(directory: Path, stem: str, groups: list[str]) -> dict[str, Path]:
    """Her isik grubu (LPE label) icin ayri EXR AOV dosya yollarini dondurur."""
    clean = []
    for g in groups:
        s = re.sub(r"[^A-Za-z0-9_]", "_", str(g).strip())
        if s and s not in clean:
            clean.append(s)
    return {g: directory / f"{stem}.lg_{g}.exr" for g in clean}


def apply_ocio_to_image(
    src_hdr: Path,
    out_path: Path,
    oiiotool: str | None,
    ocio_config: str = "",
    ocio_display: str = "",
    ocio_view: str = "",
    exposure: float = 1.0,
    *,
    image_format: str = "png",
    image_quality: int = 90,
    rendering_space: str = "",
) -> bool:
    """Ozel OpenColorIO (.ocio) konfigurasyonuyla HDR (EXR/PFM) goruntuyu secili hedef goruntuye donusturur."""
    cfg = (ocio_config or "").strip()
    if not cfg or not oiiotool or not Path(cfg).is_file() or not src_hdr.is_file():
        return False
    space = (rendering_space or "").strip()
    non_rec709 = not is_rec709_space(space)
    cmd = [oiiotool, "--evaloff", "--no-autopremult", "--noautocrop", "--colorconfig", cfg, str(src_hdr)]
    if src_hdr.suffix.lower() == ".exr":
        cmd.extend(["--ch", "0,1,2", "--chnames", "R,G,B"])
        if not non_rec709:
            # The PFM reader tagged the old RGB input as Rec709. Carry that source space forward.
            cmd.extend(["--attrib", "oiio:ColorSpace", "Rec709"])
    if abs(float(exposure) - 1.0) > 1e-4:
        cmd.extend(["--mulc", f"{float(exposure):.6g}"])
    display_op = f"--ociodisplay:from={space}" if non_rec709 else "--ociodisplay"
    cmd.extend([display_op, (ocio_display or "").strip(), (ocio_view or "").strip()])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    options = _still_options(image_format, max(1, min(100, int(image_quality))))
    # A display-referred still: 8-bit like the other still paths (a float TIFF was 32-bit before).
    cmd.extend([*_ERASE_IMAGE_ATTRIBUTES, "-d", "uint8", *options, "-o", str(out_path)])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True)
    except OSError:
        return False
    return res.returncode == 0 and complete_file(out_path)


def parse_mtlx_file(mtlx_path: str | Path) -> dict | None:
    """MaterialX (.mtlx) XML dosyasindan standard_surface / open_pbr_surface / UsdPreviewSurface PBR parametrelerini okur."""
    import xml.etree.ElementTree as ET

    p = Path(mtlx_path)
    if not p.is_file():
        return None
    try:
        root = ET.parse(p).getroot()
    except Exception:
        return None

    def _f3(txt: str) -> tuple[float, float, float] | None:
        parts = [x.strip() for x in txt.replace(";", ",").split(",") if x.strip()]
        if len(parts) >= 3:
            return (float(parts[0]), float(parts[1]), float(parts[2]))
        return None

    img_by_node: dict[str, str] = {}
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in ("image", "tiledimage"):
            nname = elem.attrib.get("name", "")
            for inp in elem:
                if inp.attrib.get("name") == "file" and inp.attrib.get("value"):
                    raw_f = inp.attrib["value"].strip()
                    cand = Path(raw_f)
                    if not cand.is_absolute():
                        cand = (p.parent / raw_f).resolve()
                    img_by_node[nname] = str(cand)

    surface = None
    for elem in root.iter():
        tag = elem.tag.split("}")[-1].lower()
        if tag in ("open_pbr_surface", "standard_surface", "usdpreviewsurface"):
            surface = elem
            break
    if surface is None:
        return None

    out: dict = {"shader_type": surface.tag.split("}")[-1]}
    for inp in surface:
        if inp.tag.split("}")[-1].lower() != "input":
            continue
        name = (inp.attrib.get("name") or "").lower()
        val = (inp.attrib.get("value") or "").strip()
        node_ref = (inp.attrib.get("nodename") or "").strip()
        if name in ("base_color", "diffusecolor"):
            if node_ref and node_ref in img_by_node:
                out["albedo_tex"] = img_by_node[node_ref]
            elif val:
                c = _f3(val)
                if c:
                    out["albedo"] = c
        elif name in ("metalness", "base_metalness", "metallic") and val:
            out["metallic"] = float(val)
        elif name in ("specular_roughness", "roughness") and val:
            out["roughness"] = float(val)
        elif name in ("coat", "coat_weight", "clearcoat") and val:
            out["coat"] = float(val)
        elif name in ("transmission", "transmission_weight") and val:
            out["transmission"] = float(val)
        elif name in ("emission_color", "emissivecolor") and val:
            c = _f3(val)
            if c:
                out["emission"] = c
        elif name in ("opacity", "geometry_opacity") and val:
            c = _f3(val)
            out["presence"] = sum(c) / 3.0 if c else float(val)
    return out


def _pnm_pixels(raw: bytes, magic: bytes, channels: int) -> tuple[int, int, bytes] | None:
    # Consume just the header delimiter after MAXVAL. The first pixel can itself be whitespace.
    header = re.match(rb"(P[56])\s+(?:#[^\n]*\n\s*)*(\d+)\s+(\d+)\s+255(?:\r\n|\s)", raw)
    if not header or header[1] != magic:
        return None
    width, height = int(header[2]), int(header[3])
    pixels = raw[header.end():]
    if width <= 0 or height <= 0 or len(pixels) != width * height * channels:
        return None
    return width, height, pixels


def _oiio_texture_pixels(src: Path, oiiotool: str, *, res: int | None = None,
                         grayscale: bool = False) -> tuple[int, int, bytes] | None:
    with TemporaryDirectory(prefix="silica-texture-") as directory:
        output = Path(directory) / ("pixels.pgm" if grayscale else "pixels.ppm")
        if grayscale:
            color = ["--chsum:weight=0.299,0.587,0.114,0"]
            gray = "0"
        else:
            color = ["--ch", "0,1,2"]
            gray = "0,0,0"
        cmd = [oiiotool, "--no-autopremult", str(src), "--if", "{TOP.nchannels>2}",
               *color, "--else", "--ch", gray, "--endif"]
        if res is not None:
            cmd.extend(["--resize:filter=triangle", f"{res}x{res}"])
        # OIIO's PNM writer emits scanlines bottom-up. Flip before writing so the buffer is top-down.
        probe = subprocess.run(cmd + ["--flip", "-d", "uint8", "-o", str(output)], capture_output=True)
        if probe.returncode == 0 and output.is_file():
            return _pnm_pixels(output.read_bytes(), b"P5" if grayscale else b"P6", 1 if grayscale else 3)
    return None


def read_texture_gray(src: Path, oiiotool: str | None, find_ffmpeg) -> tuple[int, int, bytes] | None:
    if oiiotool:
        result = _oiio_texture_pixels(src, oiiotool, grayscale=True)
        if result is not None:
            return result
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return None
    probe = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", str(src), "-frames:v", "1", "-pix_fmt", "gray",
         "-f", "image2pipe", "-vcodec", "pgm", "pipe:1"], capture_output=True,
    )
    return _pnm_pixels(probe.stdout, b"P5", 1) if probe.returncode == 0 else None


def _load_rgb_bytes(src: str | Path, res: int, ffmpeg: str | None, oiiotool: str | None = None,
                    *, use_tx_siblings: bool = True) -> bytes | None:
    """Reads an image/tx file into top-down RGB24 bytes of size res*res*3."""
    p = Path(src)
    if not p.is_file():
        return None
    read_path = p
    if use_tx_siblings and p.suffix.lower() == ".tx":
        for ext in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr"):
            cand = p.with_suffix(ext)
            if cand.is_file():
                read_path = cand
                break
    if oiiotool:
        result = _oiio_texture_pixels(read_path, oiiotool, res=res)
        if result is not None and result[:2] == (res, res):
            return result[2]
    ffmpeg = ffmpeg or shutil.which("ffmpeg") or shutil.which("/opt/homebrew/bin/ffmpeg")
    if not ffmpeg:
        return None
    probe = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", str(read_path), "-vf", f"scale={res}:{res}:flags=bilinear", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True,
    )
    if probe.returncode != 0 or len(probe.stdout) != res * res * 3:
        return None
    return probe.stdout


def composite_masked_png(
    base_val,
    top_val,
    mask_val,
    out_dir: Path,
    *,
    is_color: bool = True,
    invert_mask: bool = False,
    res: int = 512,
    ffmpeg: str | None = None,
    oiiotool: str | None = None,
    use_tx_siblings: bool = False,
) -> Path | None:
    """Composite two layers and a mask into a content-hashed, atomically written PNG."""
    import hashlib

    res = max(32, min(4096, int(res or 512)))

    def _to_rgb_bytes(val, color: bool) -> bytes | None:
        if isinstance(val, (str, Path)):
            return _load_rgb_bytes(val, res, ffmpeg, oiiotool=oiiotool, use_tx_siblings=use_tx_siblings)
        if color:
            rgb = val if isinstance(val, (tuple, list)) and len(val) >= 3 else (float(val), float(val), float(val))
            px = bytes(max(0, min(255, int(round(float(c) * 255.0)))) for c in rgb[:3])
        else:
            s = float(sum(val[:3]) / 3.0) if isinstance(val, (tuple, list)) else float(val)
            v = max(0, min(255, int(round(s * 255.0))))
            px = bytes((v, v, v))
        return px * (res * res)

    b_raw = _to_rgb_bytes(base_val, is_color)
    t_raw = _to_rgb_bytes(top_val, is_color)
    m_raw = _to_rgb_bytes(mask_val, False)
    if b_raw is None or t_raw is None or m_raw is None:
        return None

    try:
        import numpy as np

        b_arr = np.frombuffer(b_raw, dtype=np.uint8).reshape(res, res, 3).astype(np.float32) / 255.0
        t_arr = np.frombuffer(t_raw, dtype=np.uint8).reshape(res, res, 3).astype(np.float32) / 255.0
        m_arr = np.mean(np.frombuffer(m_raw, dtype=np.uint8).reshape(res, res, 3).astype(np.float32) / 255.0, axis=2, keepdims=True)
        if not is_color:
            b_arr = np.mean(b_arr, axis=2, keepdims=True)
            t_arr = np.mean(t_arr, axis=2, keepdims=True)
        alpha = np.clip(1.0 - m_arr if invert_mask else m_arr, 0.0, 1.0)
        comp = np.clip(b_arr * (1.0 - alpha) + t_arr * alpha, 0.0, 1.0)
        if not is_color:
            comp = np.repeat(comp, 3, axis=2)
        raw_bytes = np.clip(comp * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8).tobytes()
    except ImportError:
        out_buf = bytearray(res * res * 3)
        for i in range(0, res * res * 3, 3):
            a = (m_raw[i] + m_raw[i + 1] + m_raw[i + 2]) / 765.0
            if invert_mask:
                a = 1.0 - a
            inv = 1.0 - a
            if is_color:
                out_buf[i] = max(0, min(255, int(b_raw[i] * inv + t_raw[i] * a + 0.5)))
                out_buf[i + 1] = max(0, min(255, int(b_raw[i + 1] * inv + t_raw[i + 1] * a + 0.5)))
                out_buf[i + 2] = max(0, min(255, int(b_raw[i + 2] * inv + t_raw[i + 2] * a + 0.5)))
            else:
                bv = (b_raw[i] + b_raw[i + 1] + b_raw[i + 2]) / 3.0
                tv = (t_raw[i] + t_raw[i + 1] + t_raw[i + 2]) / 3.0
                v = max(0, min(255, int(bv * inv + tv * a + 0.5)))
                out_buf[i] = out_buf[i + 1] = out_buf[i + 2] = v
        raw_bytes = bytes(out_buf)

    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"layercomp:{res}:{int(is_color)}:".encode())
    digest.update(raw_bytes)
    out_png = out_dir / f"layercomp_{digest.hexdigest()[:24]}_{res}.png"
    if not complete_file(out_png):
        write_png8(out_png, raw_bytes, res, res)
    return out_png


def metalfx_upscale_path() -> Path:
    bin_dir = os.environ.get("SILICA_BIN_DIR") or Path(__file__).resolve().parents[1] / "bin"
    return Path(bin_dir).expanduser().resolve() / "silica-metalfx-upscale"


def metalfx_upscale_rgba8(
    rgba_bytes: bytes,
    in_size: tuple[int, int],
    out_size: tuple[int, int],
) -> bytes | None:
    """Upscale an RGBA8 buffer with the MetalFX Spatial Scaler."""
    in_w, in_h = int(in_size[0]), int(in_size[1])
    out_w, out_h = int(out_size[0]), int(out_size[1])
    if len(rgba_bytes) != in_w * in_h * 4 or out_w <= 0 or out_h <= 0:
        return None
    tool = metalfx_upscale_path()
    if not (tool.is_file() and os.access(tool, os.X_OK)):
        return None
    res = subprocess.run(
        [str(tool), str(in_w), str(in_h), str(out_w), str(out_h)],
        input=rgba_bytes,
        capture_output=True,
    )
    if res.returncode != 0 or len(res.stdout) != out_w * out_h * 4:
        return None
    return res.stdout


# CIE 1931 2-deg colour matching functions, ASTM E-490 extraterrestrial solar irradiance (W/m^2/nm),
# and Vigroux/Gueymard ozone absorption (cm^-1) from 380 nm to 720 nm in 20 nm steps.
_SKY_WAVELENGTHS_UM = (
    0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54,
    0.56, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72,
)
_SOLAR_IRRADIANCE_AM0 = (
    1.120, 1.479, 1.747, 1.839, 2.046, 2.052, 1.942, 1.833, 1.858,
    1.841, 1.815, 1.748, 1.658, 1.564, 1.486, 1.418, 1.344, 1.268,
)
_CIE_X_BAR = (
    0.0014, 0.0143, 0.1344, 0.3483, 0.2908, 0.0956, 0.0049, 0.0633, 0.2904,
    0.5945, 0.9163, 1.0622, 0.8544, 0.4479, 0.1649, 0.0468, 0.0114, 0.0029,
)
_CIE_Y_BAR = (
    0.0000, 0.0004, 0.0040, 0.0230, 0.0600, 0.1390, 0.3230, 0.7100, 0.9540,
    0.9950, 0.8700, 0.6310, 0.3810, 0.1750, 0.0610, 0.0170, 0.0041, 0.0010,
)
_CIE_Z_BAR = (
    0.0065, 0.0679, 0.6456, 1.7471, 1.6692, 0.8130, 0.2720, 0.0782, 0.0203,
    0.0039, 0.0017, 0.0008, 0.0002, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000,
)
_OZONE_CROSS_SECTION = (
    0.000, 0.000, 0.000, 0.003, 0.006, 0.014, 0.030, 0.048, 0.075,
    0.103, 0.118, 0.125, 0.105, 0.072, 0.048, 0.029, 0.018, 0.011,
)
_XYZ_TO_REC709 = (
    (3.2404542, -1.5371385, -0.4985314),
    (-0.9692660, 1.8760108, 0.0415560),
    (0.0556434, -0.2040259, 1.0572252),
)
# Radiometric normalization matching Arnold's Hosek-Wilkie physical_sky scale (calibrated against
# kick 7.5.4.0 at elevation=35 deg, turbidity=3.0, ground_albedo=0.1, intensity=1.0 in ACEScg).
_PHYSICAL_SKY_RADIOMETRIC_SCALE = 0.01168


def _normalize_vec3(vec, fallback=(0.0, 1.0, 0.0)) -> tuple[float, float, float]:
    x, y, z = (float(c) for c in vec)
    length = math.sqrt(x * x + y * y + z * z)
    if length <= 1e-12 or not math.isfinite(length):
        return fallback
    return (x / length, y / length, z / length)


def physical_sky_sun_direction(
    elevation: float = 45.0,
    azimuth: float = 90.0,
    *,
    use_degrees: bool = True,
    sun_direction=(0.0, 1.0, 0.0),
    x_axis=(1.0, 0.0, 0.0),
    y_axis=(0.0, 1.0, 0.0),
    z_axis=(0.0, 0.0, 1.0),
) -> tuple[float, float, float]:
    """Unit sun direction in dome space matching Arnold's physical_sky convention."""
    if use_degrees:
        elev = math.radians(float(elevation))
        azim = math.radians(float(azimuth))
        lx = math.cos(elev) * math.cos(azim)
        ly = math.sin(elev)
        lz = math.cos(elev) * math.sin(azim)
    else:
        lx, ly, lz = _normalize_vec3(sun_direction, (0.0, 1.0, 0.0))
    xx, xy, xz = (float(c) for c in x_axis)
    yx, yy, yz = (float(c) for c in y_axis)
    zx, zy, zz = (float(c) for c in z_axis)
    return _normalize_vec3((
        lx * xx + ly * yx + lz * zx,
        lx * xy + ly * yy + lz * zy,
        lx * xz + ly * yz + lz * zz,
    ))


def _kasten_air_mass(elevation_deg: float) -> float:
    elev = max(0.05, min(90.0, float(elevation_deg)))
    sin_a = math.sin(math.radians(elev))
    return 1.0 / (sin_a + 0.50572 * ((elev + 6.07995) ** -1.6364))


def physical_sky_sun_irradiance(
    elevation_deg: float = 45.0,
    turbidity: float = 3.0,
) -> tuple[float, float, float]:
    """Direct normal solar irradiance in linear Rec.709 (Arnold physical_sky scale, intensity=1)."""
    if float(elevation_deg) <= 0.0:
        return (0.0, 0.0, 0.0)
    turb = max(1.0, min(10.0, float(turbidity)))
    air_mass = _kasten_air_mass(elevation_deg)
    beta = max(0.0, 0.0425 * (turb - 1.0))
    xyz_x = xyz_y = xyz_z = 0.0
    for wl_um, e0, xb, yb, zb, ko in zip(
        _SKY_WAVELENGTHS_UM, _SOLAR_IRRADIANCE_AM0,
        _CIE_X_BAR, _CIE_Y_BAR, _CIE_Z_BAR, _OZONE_CROSS_SECTION,
    ):
        tau_r = 0.008735 * (wl_um ** -4.08)
        tau_o = 0.15 * ko
        tau_a = beta * (wl_um ** -1.3)
        transmitted = e0 * math.exp(-(tau_r + tau_o + tau_a) * air_mass) * 20.0
        xyz_x += transmitted * xb
        xyz_y += transmitted * yb
        xyz_z += transmitted * zb
    scale = _PHYSICAL_SKY_RADIOMETRIC_SCALE
    xyz = (xyz_x * scale, xyz_y * scale, xyz_z * scale)
    return tuple(
        max(0.0, row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2])
        for row in _XYZ_TO_REC709
    )


def _sky_horizontal_luminance(elevation_deg: float, turbidity: float) -> float:
    """Diffuse sky horizontal CIE-Y irradiance (black ground, intensity=1) in Arnold scale."""
    if float(elevation_deg) <= -2.0:
        return 0.0
    elev = max(0.2, min(90.0, float(elevation_deg)))
    turb = max(1.0, min(10.0, float(turbidity)))
    sin_a = math.sin(math.radians(elev))
    air_mass = _kasten_air_mass(elev)
    tau_s = 0.082 + 0.074 * (turb - 1.0)
    scattered = 1.0 - math.exp(-tau_s * air_mass)
    downward = 0.55 + 0.45 * sin_a
    escape = math.exp(-0.38 * tau_s - 0.045 * tau_s * air_mass)
    return 104.0 * _PHYSICAL_SKY_RADIOMETRIC_SCALE * sin_a * downward * scattered * escape


def _preetham_perez_coefficients(theta_sun: float, turbidity: float):
    """Preetham/Perez angular coefficients (Y, x, y) and zenith chromaticity (xz, yz)."""
    t = max(1.8, min(10.0, float(turbidity)))
    t2 = t * t
    ts = min(max(0.0, float(theta_sun)), 0.5 * math.pi - 1e-3)
    ts2 = ts * ts
    ts3 = ts2 * ts
    xz = (
        (0.00166 * ts3 - 0.00375 * ts2 + 0.00209 * ts) * t2
        + (-0.02903 * ts3 + 0.06377 * ts2 - 0.03202 * ts + 0.00394) * t
        + (0.11693 * ts3 - 0.21196 * ts2 + 0.06052 * ts + 0.25886)
    )
    yz = (
        (0.00275 * ts3 - 0.00610 * ts2 + 0.00317 * ts) * t2
        + (-0.04214 * ts3 + 0.08970 * ts2 - 0.04153 * ts + 0.00516) * t
        + (0.15346 * ts3 - 0.26756 * ts2 + 0.06670 * ts + 0.26688)
    )
    if turbidity < 1.8:
        clear = 1.8 - max(1.0, float(turbidity))
        xz -= 0.016 * clear
        yz -= 0.018 * clear
    cfg_y = (0.1787 * t - 1.4630, -0.3554 * t + 0.4275, -0.0227 * t + 5.3251, 0.1206 * t - 2.5771, -0.0670 * t + 0.3703)
    cfg_cx = (-0.0193 * t - 0.2592, -0.0665 * t + 0.0008, -0.0004 * t + 0.2125, -0.0641 * t - 0.8989, -0.0033 * t + 0.0452)
    cfg_cy = (-0.0167 * t - 0.2608, -0.0950 * t + 0.0092, -0.0079 * t + 0.2102, -0.0441 * t - 1.6537, -0.0109 * t + 0.0529)
    return xz, yz, cfg_y, cfg_cx, cfg_cy


def _perez_scalar(cfg, cos_theta: float, gamma: float, cos_gamma: float) -> float:
    return (1.0 + cfg[0] * math.exp(cfg[1] / max(cos_theta, 0.01))) * (
        1.0 + cfg[2] * math.exp(cfg[3] * gamma) + cfg[4] * cos_gamma * cos_gamma
    )


def evaluate_physical_sky_array(
    width: int = 1024,
    height: int = 512,
    *,
    elevation: float = 45.0,
    azimuth: float = 90.0,
    turbidity: float = 3.0,
    ground_albedo=(0.1, 0.1, 0.1),
    intensity: float = 1.0,
    sky_tint=(1.0, 1.0, 1.0),
    enable_sun: bool = True,
    sun_size: float = 0.51,
    sun_tint=(1.0, 1.0, 1.0),
    use_degrees: bool = True,
    sun_direction=(0.0, 1.0, 0.0),
    x_axis=(1.0, 0.0, 0.0),
    y_axis=(0.0, 1.0, 0.0),
    z_axis=(0.0, 0.0, 1.0),
    rendering_space: str = "",
    ocio_config: str = "",
):
    """Evaluate a (height, width, 3) float32 latlong physical sky + solar disc dome."""
    import numpy as np

    w = max(8, int(width))
    h = max(4, int(height))
    gain = max(0.0, float(intensity))
    if gain == 0.0:
        return np.zeros((h, w, 3), dtype=np.float32)

    turb = max(1.0, min(10.0, float(turbidity)))
    albedo = tuple(min(max(float(c), 0.0), 1.0) for c in ground_albedo)
    sky_mul = np.asarray([max(0.0, float(c)) for c in sky_tint], dtype=np.float64)
    sun_mul = np.asarray([max(0.0, float(c)) for c in sun_tint], dtype=np.float64)

    sx, sy, sz = physical_sky_sun_direction(
        elevation, azimuth,
        use_degrees=use_degrees, sun_direction=sun_direction,
        x_axis=x_axis, y_axis=y_axis, z_axis=z_axis,
    )
    ux, uy, uz = _normalize_vec3(y_axis, (0.0, 1.0, 0.0))
    sin_sun = max(-1.0, min(1.0, sx * ux + sy * uy + sz * uz))
    elev_deg = math.degrees(math.asin(sin_sun))
    theta_sun = 0.5 * math.pi - math.radians(max(0.0, elev_deg))

    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    lat = (0.5 - v) * math.pi
    lon = u * (2.0 * math.pi)
    cos_lat = np.cos(lat)[:, None]
    sin_lat = np.sin(lat)[:, None]
    dx = cos_lat * np.sin(lon)[None, :]
    dy = np.broadcast_to(sin_lat, (h, w))
    dz = -cos_lat * np.cos(lon)[None, :]

    lat_top = (0.5 - np.arange(h, dtype=np.float64) / h) * math.pi
    lat_bot = (0.5 - (np.arange(h, dtype=np.float64) + 1.0) / h) * math.pi
    d_omega_row = (2.0 * math.pi / w) * (np.sin(lat_top) - np.sin(lat_bot))

    cos_theta = dx * ux + dy * uy + dz * uz
    above = cos_theta >= 0.0
    cos_gamma = np.clip(dx * sx + dy * sy + dz * sz, -1.0, 1.0)
    gamma = np.arccos(cos_gamma)

    sky_rgb = np.zeros((h, w, 3), dtype=np.float64)
    sky_horiz_y = _sky_horizontal_luminance(elev_deg, turb)
    if sky_horiz_y > 0.0 and np.any(above):
        xz, yz, cfg_y, cfg_cx, cfg_cy = _preetham_perez_coefficients(theta_sun, turb)
        ct = np.clip(cos_theta, 0.01, 1.0)

        def perez_np(cfg):
            denom = max(_perez_scalar(cfg, 1.0, theta_sun, math.cos(theta_sun)), 1e-6)
            val = (1.0 + cfg[0] * np.exp(cfg[1] / ct)) * (
                1.0 + cfg[2] * np.exp(cfg[3] * gamma) + cfg[4] * (cos_gamma * cos_gamma)
            )
            return val / denom

        rel_y = np.where(above, np.maximum(perez_np(cfg_y), 0.0), 0.0)
        horiz_norm = float(np.sum(rel_y * np.maximum(cos_theta, 0.0) * d_omega_row[:, None]))
        lum_y = rel_y * (sky_horiz_y / horiz_norm) if horiz_norm > 1e-12 else np.zeros_like(rel_y)
        cx = np.clip(xz * perez_np(cfg_cx), 0.12, 0.65)
        cy = np.clip(yz * perez_np(cfg_cy), 0.12, 0.65)
        xyz_x = lum_y * (cx / cy)
        xyz_z = lum_y * np.maximum(1.0 - cx - cy, 0.0) / cy
        m_xyz = np.asarray(_XYZ_TO_REC709, dtype=np.float64)
        sky_xyz = np.stack((xyz_x, lum_y, xyz_z), axis=-1)
        sky_rgb = np.where(above[:, :, None], np.maximum(sky_xyz @ m_xyz.T, 0.0), 0.0)

    sun_irrad_709 = np.asarray(physical_sky_sun_irradiance(elev_deg, turb), dtype=np.float64)
    if any(a > 0.0 for a in albedo) and np.any(above):
        sky_horiz_709 = np.sum(sky_rgb * np.maximum(cos_theta, 0.0)[:, :, None] * d_omega_row[:, None, None], axis=(0, 1))
        total_horiz_709 = sky_horiz_709 + sun_irrad_709 * max(0.0, sin_sun)
        s_bar = min(0.45, 0.045 + 0.032 * (turb - 1.0))
        alb = np.asarray(albedo, dtype=np.float64)
        bounce = (alb * s_bar / np.maximum(1.0 - alb * s_bar, 1e-4)) * (total_horiz_709 / math.pi)
        w_horiz = (1.0 + 0.35 * (1.0 - np.clip(cos_theta, 0.0, 1.0))) / (1.0 + 0.35 / 3.0)
        sky_rgb = sky_rgb + np.where(above[:, :, None], w_horiz[:, :, None] * bounce[None, None, :], 0.0)

    sun_rgb = np.zeros((h, w, 3), dtype=np.float64)
    if enable_sun and elev_deg > 0.0 and float(sun_size) > 0.0 and np.any(sun_irrad_709 > 0.0):
        half_angle = 0.5 * math.radians(min(max(float(sun_size), 1e-4), 90.0))
        pixel_diag = math.hypot(math.pi / h, 2.0 * math.pi / w)
        cand_rows, cand_cols = np.nonzero(above & (gamma <= half_angle + pixel_diag))
        weights = None
        if cand_rows.size:
            sub_n = 16
            offsets = (np.arange(sub_n, dtype=np.float64) + 0.5) / sub_n
            sub_v = (cand_rows[:, None] + offsets[None, :]) / h  # (K, S)
            sub_u = (cand_cols[:, None] + offsets[None, :]) / w  # (K, S)
            sub_lat = (0.5 - sub_v) * math.pi
            sub_lon = sub_u * (2.0 * math.pi)
            c_lat = np.cos(sub_lat)[:, :, None]
            s_lat = np.sin(sub_lat)[:, :, None]
            sdx = c_lat * np.sin(sub_lon)[:, None, :]
            sdy = np.broadcast_to(s_lat, (cand_rows.size, sub_n, sub_n))
            sdz = -c_lat * np.cos(sub_lon)[:, None, :]
            sub_up = sdx * ux + sdy * uy + sdz * uz
            sub_cg = np.clip(sdx * sx + sdy * sy + sdz * sz, -1.0, 1.0)
            sub_g = np.arccos(sub_cg)
            inside = (sub_up >= 0.0) & (sub_g <= half_angle)
            mu2 = np.maximum(0.0, 1.0 - (sub_g / half_angle) ** 2)
            limb = np.where(inside, 1.0 - 0.6 * (1.0 - np.sqrt(mu2)), 0.0)
            weights = limb.mean(axis=(1, 2))
        if weights is None or float(weights.sum()) <= 0.0:
            sun_lat = math.asin(max(-1.0, min(1.0, sy)))
            sun_u = (math.atan2(sx, -sz) / (2.0 * math.pi)) % 1.0
            sun_v = 0.5 - sun_lat / math.pi
            r_idx = min(h - 1, max(0, int(sun_v * h)))
            c_idx = min(w - 1, max(0, int(sun_u * w)))
            cand_rows = np.asarray([r_idx], dtype=np.int64)
            cand_cols = np.asarray([c_idx], dtype=np.int64)
            weights = np.asarray([1.0], dtype=np.float64)
        omega_sum = float(np.sum(weights * d_omega_row[cand_rows]))
        if omega_sum > 0.0:
            radiance_scale = weights / omega_sum
            sun_rgb[cand_rows, cand_cols] = radiance_scale[:, None] * sun_irrad_709[None, :]

    to_scene = rec709_to_scene_linear_matrix(rendering_space, ocio_config)
    if to_scene is not None:
        m_scene = np.asarray(to_scene, dtype=np.float64)
        sky_rgb = np.maximum(sky_rgb @ m_scene.T, 0.0)
        sun_rgb = np.maximum(sun_rgb @ m_scene.T, 0.0)

    total = (sky_rgb * sky_mul[None, None, :] + sun_rgb * sun_mul[None, None, :]) * gain
    return total.astype(np.float32)


def generate_physical_sky_pfm(
    out_path: Path,
    elevation_deg: float = 32.0,
    azimuth_deg: float = 45.0,
    turbidity: float = 2.5,
    width: int = 1024,
    height: int = 512,
    oiiotool: str | None = None,
    *,
    ground_albedo=(0.1, 0.1, 0.1),
    intensity: float = 1.0,
    sky_tint=(1.0, 1.0, 1.0),
    enable_sun: bool = True,
    sun_size: float = 0.51,
    sun_tint=(1.0, 1.0, 1.0),
    use_degrees: bool = True,
    sun_direction=(0.0, 1.0, 0.0),
    x_axis=(1.0, 0.0, 0.0),
    y_axis=(0.0, 1.0, 0.0),
    z_axis=(0.0, 0.0, 1.0),
    rendering_space: str = "",
    ocio_config: str = "",
) -> Path:
    """Generate a 32-bit float HDR equirectangular Physical Sky & Sun dome (.exr via oiiotool or .pfm)."""
    w = max(64, int(width))
    h = max(32, int(height))
    img = evaluate_physical_sky_array(
        w, h,
        elevation=elevation_deg,
        azimuth=azimuth_deg,
        turbidity=turbidity,
        ground_albedo=ground_albedo,
        intensity=intensity,
        sky_tint=sky_tint,
        enable_sun=enable_sun,
        sun_size=sun_size,
        sun_tint=sun_tint,
        use_degrees=use_degrees,
        sun_direction=sun_direction,
        x_axis=x_axis,
        y_axis=y_axis,
        z_axis=z_axis,
        rendering_space=rendering_space,
        ocio_config=ocio_config,
    )
    pfm_bytes = img[::-1, :, :].tobytes()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"PF\n{w} {h}\n-1.0\n".encode("ascii")
    if out_path.suffix.lower() == ".exr" and oiiotool:
        env = {k: v for k, v in os.environ.items() if k != "OCIO"}
        with TemporaryDirectory(prefix=".silica-sky-", dir=out_path.parent) as tmpd:
            tmp_pfm = Path(tmpd) / "sky.pfm"
            staged_exr = Path(tmpd) / out_path.name
            tmp_pfm.write_bytes(header + pfm_bytes)
            r = subprocess.run(
                [oiiotool, str(tmp_pfm), "-d", "float", "-o", str(staged_exr)],
                env=env,
                capture_output=True,
            )
            if r.returncode == 0 and complete_file(staged_exr):
                staged_exr.replace(out_path)
                return out_path
        out_path = out_path.with_suffix(".pfm")
    with TemporaryDirectory(prefix=".silica-sky-", dir=out_path.parent) as tmpd:
        staged = Path(tmpd) / out_path.name
        staged.write_bytes(header + pfm_bytes)
        staged.replace(out_path)
    return out_path


def generate_studio_hdri_pfm(
    out_path: Path,
    preset: str = "softbox_studio",
    width: int = 512,
    height: int = 256,
    oiiotool: str | None = None,
) -> Path:
    """Generates a 32-bit HDR equirectangular Studio HDRI dome (softbox_studio, warm_rim_portrait, cyber_neon_studio)."""
    import math

    w = max(64, int(width))
    h = max(32, int(height))
    key = (preset or "softbox_studio").lower()

    if key == "warm_rim_portrait":
        bg_top, bg_bot = (0.04, 0.05, 0.08), (0.02, 0.02, 0.025)
        panels = [
            # (u_center, v_center, u_half, v_half, rgb_hdr)
            (0.28, 0.34, 0.08, 0.14, (14.0, 9.2, 5.4)),    # Warm amber key strip
            (0.76, 0.36, 0.06, 0.18, (4.8, 10.5, 16.0)),   # Crisp cyan rim strip
            (0.50, 0.14, 0.22, 0.06, (2.2, 2.4, 2.8)),     # Subtle overhead kicker
        ]
    elif key == "cyber_neon_studio":
        bg_top, bg_bot = (0.02, 0.025, 0.06), (0.015, 0.01, 0.03)
        panels = [
            (0.22, 0.42, 0.04, 0.24, (2.0, 18.0, 22.0)),   # Cyan neon pillar
            (0.78, 0.42, 0.04, 0.24, (22.0, 2.5, 14.0)),   # Magenta neon pillar
            (0.50, 0.18, 0.28, 0.05, (6.0, 8.0, 14.0)),    # Cool overhead bar
        ]
    else:  # softbox_studio
        bg_top, bg_bot = (0.14, 0.15, 0.17), (0.05, 0.05, 0.055)
        panels = [
            (0.50, 0.15, 0.24, 0.10, (10.5, 10.2, 9.8)),   # Large overhead softbox
            (0.25, 0.38, 0.10, 0.14, (8.0, 7.6, 7.0)),     # Warm-white key panel
            (0.75, 0.40, 0.12, 0.14, (4.5, 5.2, 6.2)),     # Cool fill panel
            (0.95, 0.32, 0.05, 0.14, (9.0, 9.4, 10.0)),    # Back rim strip
        ]

    try:
        import numpy as np

        u = (np.arange(w, dtype=np.float32) + 0.5) / w
        v = (np.arange(h, dtype=np.float32) + 0.5) / h
        uu = u[None, :]
        vv = v[:, None]
        grad = np.clip(vv * 1.4, 0.0, 1.0)[:, :, None]
        top_c = np.array(bg_top, dtype=np.float32).reshape(1, 1, 3)
        bot_c = np.array(bg_bot, dtype=np.float32).reshape(1, 1, 3)
        img = top_c * (1.0 - grad) + bot_c * grad
        for uc, vc, uh, vh, col in panels:
            du = np.minimum(np.abs(uu - uc), 1.0 - np.abs(uu - uc))
            dv = np.abs(vv - vc)
            soft_u = np.clip((uh * 1.15 - du) / max(1e-4, uh * 0.25), 0.0, 1.0)
            soft_v = np.clip((vh * 1.15 - dv) / max(1e-4, vh * 0.25), 0.0, 1.0)
            mask = (soft_u * soft_v)[:, :, None]
            img = img + mask * np.array(col, dtype=np.float32).reshape(1, 1, 3)
        pfm_bytes = img.astype(np.float32)[::-1, :, :].tobytes()
    except ImportError:
        import array
        buf = array.array("f")
        for row in range(h - 1, -1, -1):
            v_val = (row + 0.5) / h
            g = min(1.0, v_val * 1.4)
            br = bg_top[0] * (1.0 - g) + bg_bot[0] * g
            bg_c = bg_top[1] * (1.0 - g) + bg_bot[1] * g
            bb = bg_top[2] * (1.0 - g) + bg_bot[2] * g
            for col_i in range(w):
                u_val = (col_i + 0.5) / w
                r, gr, b = br, bg_c, bb
                for uc, vc, uh, vh, pcol in panels:
                    du = min(abs(u_val - uc), 1.0 - abs(u_val - uc))
                    dv = abs(v_val - vc)
                    if du < uh and dv < vh:
                        r += pcol[0]
                        gr += pcol[1]
                        b += pcol[2]
                buf.extend((r, gr, b))
        pfm_bytes = buf.tobytes()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = f"PF\n{w} {h}\n-1.0\n".encode("ascii")
    if out_path.suffix.lower() == ".exr" and oiiotool:
        with TemporaryDirectory(prefix=".silica-hdri-", dir=out_path.parent) as tmpd:
            tmp_pfm = Path(tmpd) / "hdri.pfm"
            staged_exr = Path(tmpd) / out_path.name
            tmp_pfm.write_bytes(header + pfm_bytes)
            r = subprocess.run([oiiotool, str(tmp_pfm), "-d", "half", "-o", str(staged_exr)], capture_output=True)
            if r.returncode == 0 and complete_file(staged_exr):
                staged_exr.replace(out_path)
                return out_path
        out_path = out_path.with_suffix(".pfm")
    with TemporaryDirectory(prefix=".silica-hdri-", dir=out_path.parent) as tmpd:
        staged = Path(tmpd) / out_path.name
        staged.write_bytes(header + pfm_bytes)
        staged.replace(out_path)
    return out_path


def load_cube_lut(cube_path: str | Path) -> dict | None:
    """Parses an Adobe/Iridas 3D .cube LUT file into a (size, size, size, 3) float32 NumPy table."""
    import numpy as np

    p = Path(cube_path)
    if not p.is_file():
        return None
    size = 0
    domain_min = [0.0, 0.0, 0.0]
    domain_max = [1.0, 1.0, 1.0]
    title = p.stem
    entries: list[tuple[float, float, float]] = []
    for raw_ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#"):
            continue
        upper = ln.upper()
        if upper.startswith("TITLE"):
            title = ln[5:].strip().strip('"') or title
        elif upper.startswith("LUT_3D_SIZE"):
            parts = ln.split()
            if len(parts) >= 2:
                size = int(parts[1])
        elif upper.startswith("DOMAIN_MIN"):
            parts = ln.split()
            if len(parts) >= 4:
                domain_min = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif upper.startswith("DOMAIN_MAX"):
            parts = ln.split()
            if len(parts) >= 4:
                domain_max = [float(parts[1]), float(parts[2]), float(parts[3])]
        elif upper.startswith("LUT_1D_SIZE"):
            return None
        else:
            parts = ln.split()
            if len(parts) >= 3:
                try:
                    entries.append((float(parts[0]), float(parts[1]), float(parts[2])))
                except ValueError:
                    continue
    if size < 2 or len(entries) != size * size * size:
        return None
    table = np.asarray(entries, dtype=np.float32).reshape(size, size, size, 3)
    return {
        "title": title,
        "size": size,
        "domain_min": np.asarray(domain_min, dtype=np.float32),
        "domain_max": np.asarray(domain_max, dtype=np.float32),
        "table": table,
    }


def apply_cube_lut_np(srgb, lut: dict | None, strength: float = 1.0):
    """Applies a parsed 3D .cube LUT with trilinear interpolation to a (H, W, 3) float32 sRGB image in [0, 1]."""
    import numpy as np

    if lut is None or strength <= 0.001:
        return srgb
    st = max(0.0, min(1.0, float(strength)))
    size = int(lut["size"])
    table = lut["table"]
    dmin = lut["domain_min"].reshape(1, 1, 3)
    dmax = lut["domain_max"].reshape(1, 1, 3)
    span = np.maximum(dmax - dmin, 1e-6)
    coords = np.clip((srgb - dmin) / span, 0.0, 1.0) * (size - 1)

    r0 = np.floor(coords[:, :, 0]).astype(np.int32)
    g0 = np.floor(coords[:, :, 1]).astype(np.int32)
    b0 = np.floor(coords[:, :, 2]).astype(np.int32)
    r1 = np.minimum(r0 + 1, size - 1)
    g1 = np.minimum(g0 + 1, size - 1)
    b1 = np.minimum(b0 + 1, size - 1)
    dr = (coords[:, :, 0] - r0)[:, :, None]
    dg = (coords[:, :, 1] - g0)[:, :, None]
    db = (coords[:, :, 2] - b0)[:, :, None]

    c000 = table[b0, g0, r0]
    c100 = table[b0, g0, r1]
    c010 = table[b0, g1, r0]
    c110 = table[b0, g1, r1]
    c001 = table[b1, g0, r0]
    c101 = table[b1, g0, r1]
    c011 = table[b1, g1, r0]
    c111 = table[b1, g1, r1]

    c00 = c000 * (1.0 - dr) + c100 * dr
    c10 = c010 * (1.0 - dr) + c110 * dr
    c01 = c001 * (1.0 - dr) + c101 * dr
    c11 = c011 * (1.0 - dr) + c111 * dr
    c0 = c00 * (1.0 - dg) + c10 * dg
    c1 = c01 * (1.0 - dg) + c11 * dg
    mapped = np.clip(c0 * (1.0 - db) + c1 * db, 0.0, 1.0)
    return np.clip(srgb * (1.0 - st) + mapped * st, 0.0, 1.0)


def engine_label(info: dict, short: bool = False) -> str:
    """The renderer a frame came from: "MoonRay XPU", "MoonRay Vector", "Cycles Metal" or
    "Cycles CPU" (short: MoonRay frames give only the execution mode, as stamps always did)."""
    mode = str(info.get("mode", "xpu")).lower()
    if str(info.get("engine", "moonray")).lower() == "cycles":
        return "Cycles CPU" if mode in {"cpu", "vector"} else "Cycles Metal"
    if short:
        return mode.upper()
    return "MoonRay Vector" if mode == "vector" else "MoonRay XPU"


def format_render_stamp(info: dict, custom_prefix: str = "Moldavite") -> str:
    """Formats a concise studio render stamp banner line from render metadata."""
    w = info.get("width", "?")
    h = info.get("height", "?")
    spp = info.get("spp", "?")
    sec = info.get("elapsed_sec", "?")
    mode = engine_label(info, short=True)
    cam = str(info.get("camera", "")).strip()
    parts = [custom_prefix.strip() or "Moldavite", f"{w}x{h}", f"{spp} spp ({mode})", f"{sec}s"]
    if cam:
        parts.append(f"Cam: {cam}")
    return "  |  ".join(parts)


VFB_LOOK_PRESETS: dict[str, dict] = {
    "clean_product": {
        "label": "Clean Product",
        "ev": 0.1, "contrast": 0.12, "saturation": 1.05, "highlight_burn": 0.15,
        "wb_kelvin": 6500, "sharpen": 0.20, "bloom": 0.10, "vignette": 0.08,
        "shadows": 0.05, "midtones": 0.0, "highlights": 0.0, "chroma_aberration": 0.0, "film_grain": 0.0,
    },
    "archviz_daylight": {
        "label": "ArchViz Daylight",
        "ev": 0.2, "contrast": 0.10, "saturation": 1.08, "highlight_burn": 0.35,
        "wb_kelvin": 6100, "sharpen": 0.18, "bloom": 0.18, "vignette": 0.10,
        "shadows": 0.12, "midtones": 0.04, "highlights": -0.08, "chroma_aberration": 0.0, "film_grain": 0.0,
    },
    "cinematic_teal_orange": {
        "label": "Cinematic Teal & Orange",
        "ev": 0.0, "contrast": 0.24, "saturation": 1.15, "highlight_burn": 0.25,
        "wb_kelvin": 5800, "sharpen": 0.15, "bloom": 0.28, "vignette": 0.28,
        "shadows": -0.10, "midtones": 0.05, "highlights": 0.08, "chroma_aberration": 0.22, "film_grain": 0.14,
    },
    "warm_film": {
        "label": "Warm 35mm Film",
        "ev": 0.0, "contrast": 0.16, "saturation": 0.94, "highlight_burn": 0.30,
        "wb_kelvin": 5500, "sharpen": 0.08, "bloom": 0.22, "vignette": 0.24,
        "shadows": 0.08, "midtones": 0.04, "highlights": -0.05, "chroma_aberration": 0.15, "film_grain": 0.22,
    },
    "noir_bw": {
        "label": "High-Contrast Noir B&W",
        "ev": -0.1, "contrast": 0.42, "saturation": 0.0, "highlight_burn": 0.20,
        "wb_kelvin": 6500, "sharpen": 0.25, "bloom": 0.15, "vignette": 0.42,
        "shadows": -0.18, "midtones": 0.0, "highlights": 0.12, "chroma_aberration": 0.0, "film_grain": 0.26,
    },
}


def apply_cinematic_postfx_np(
    srgb,
    *,
    shadows: float = 0.0,
    midtones: float = 0.0,
    highlights: float = 0.0,
    chroma_aberration: float = 0.0,
    film_grain: float = 0.0,
):
    """Applies 3-way tonal balance (Shadows/Midtones/Highlights), radial Chromatic Aberration, and organic 35mm Film Grain."""
    import numpy as np

    out = srgb
    sh = max(-1.0, min(1.0, float(shadows)))
    md = max(-1.0, min(1.0, float(midtones)))
    hi = max(-1.0, min(1.0, float(highlights)))
    if abs(sh) > 0.001 or abs(md) > 0.001 or abs(hi) > 0.001:
        luma = (out[:, :, 0] * 0.2126 + out[:, :, 1] * 0.7152 + out[:, :, 2] * 0.0722)[:, :, None]
        w_sh = np.clip(1.0 - luma * 2.0, 0.0, 1.0) ** 1.5
        w_hi = np.clip(luma * 2.0 - 1.0, 0.0, 1.0) ** 1.5
        w_md = np.clip(1.0 - w_sh - w_hi, 0.0, 1.0)
        delta = w_sh * (sh * 0.28) + w_md * (md * 0.24) + w_hi * (hi * 0.28)
        out = np.clip(out + delta, 0.0, 1.0)

    ca = max(0.0, min(1.0, float(chroma_aberration)))
    h, w, _ = out.shape
    if ca > 0.001 and w >= 16 and h >= 16:
        shift = max(1, int(round(ca * max(2.0, w * 0.004))))
        yy, xx = np.ogrid[0:h, 0:w]
        ny = (yy - (h - 1) * 0.5) / max(1.0, h * 0.5)
        nx = (xx - (w - 1) * 0.5) / max(1.0, w * 0.5)
        radial = np.clip(nx * nx + ny * ny, 0.0, 1.0).astype(np.float32)
        r_shift = np.roll(out[:, :, 0], shift, axis=1)
        b_shift = np.roll(out[:, :, 2], -shift, axis=1)
        res = out.copy()
        res[:, :, 0] = out[:, :, 0] * (1.0 - radial) + r_shift * radial
        res[:, :, 2] = out[:, :, 2] * (1.0 - radial) + b_shift * radial
        out = np.clip(res, 0.0, 1.0)

    fg = max(0.0, min(1.0, float(film_grain)))
    if fg > 0.001:
        rng = np.random.default_rng(1337)
        noise = rng.normal(0.0, fg * 0.045, size=(h, w, 1)).astype(np.float32)
        luma = (out[:, :, 0] * 0.2126 + out[:, :, 1] * 0.7152 + out[:, :, 2] * 0.0722)[:, :, None]
        weight = np.clip(4.0 * luma * (1.0 - luma) + 0.25, 0.0, 1.0)
        out = np.clip(out + noise * weight, 0.0, 1.0)

    return out


def compute_auto_exposure_wb_np(linear_rgb, base_exposure: float = 0.65) -> dict:
    """Computes smart Auto-Exposure EV delta (targeting 0.18 middle gray) and Gray-World Auto White Balance Kelvin."""
    import math
    import numpy as np

    arr = np.maximum(np.asarray(linear_rgb, dtype=np.float32), 0.0)
    luma = arr[:, :, 0] * 0.2126 + arr[:, :, 1] * 0.7152 + arr[:, :, 2] * 0.0722
    valid = luma[luma > 1e-4]
    if valid.size == 0:
        return {"ev_delta": 0.0, "wb_kelvin": 6500}
    med = float(np.percentile(valid, 50))
    target_gain = 0.18 / max(1e-4, med)
    ev_delta = math.log2(max(1e-3, target_gain / max(1e-3, float(base_exposure))))
    ev_delta = max(-4.0, min(4.0, round(ev_delta, 2)))

    p10 = float(np.percentile(valid, 10))
    p95 = float(np.percentile(valid, 95))
    mask = (luma >= p10) & (luma <= p95) & (luma > 1e-4)
    if np.count_nonzero(mask) < 16:
        mask = luma > 1e-4
    if np.count_nonzero(mask) > 0:
        mean_r = float(np.mean(arr[:, :, 0][mask]))
        mean_b = float(np.mean(arr[:, :, 2][mask]))
        ratio = mean_r / max(1e-4, mean_b)
        wb = int(round(6500.0 + max(-1.0, min(1.0, math.log2(max(0.25, min(4.0, ratio))))) * 2400.0))
        wb = max(3200, min(9800, (wb // 100) * 100))
    else:
        wb = 6500
    return {"ev_delta": ev_delta, "wb_kelvin": wb}


def generate_gobo_png(
    out_path: Path,
    pattern: str = "window_blinds",
    res: int = 512,
    ffmpeg: str | None = None,
    maketx: str | None = None,
) -> Path:
    """Generates a procedural SpotLight Gobo projection texture (window_blinds, forest_leaves, studio_slats, radial_grid).
    The PNG is written in Python (write_png8); ``ffmpeg`` is accepted for older callers and unused."""
    import math

    res = max(64, min(2048, int(res)))
    key = (pattern or "window_blinds").lower()

    try:
        import numpy as np

        y = np.linspace(-1.0, 1.0, res, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, res, dtype=np.float32)[None, :]
        r = np.sqrt(x * x + y * y)
        circle = np.clip((0.96 - r) / 0.08, 0.0, 1.0)
        if key == "forest_leaves":
            v = (
                np.sin(x * 11.0 + np.cos(y * 7.0)) * np.cos(y * 13.0 - np.sin(x * 5.0))
                + 0.55 * np.sin((x + y) * 19.0)
                + 0.35 * np.cos((x - y) * 23.0)
            )
            mask = np.clip((v + 0.15) * 1.8, 0.0, 1.0)
        elif key == "studio_slats":
            stripes = np.sin(x * math.pi * 6.0)
            mask = np.clip(stripes * 4.0 + 0.5, 0.0, 1.0)
        elif key == "radial_grid":
            ang = np.arctan2(y, x)
            spokes = np.clip(np.cos(ang * 8.0) * 3.0 + 0.6, 0.0, 1.0)
            rings = np.clip(np.cos(r * math.pi * 5.0) * 3.0 + 0.6, 0.0, 1.0)
            mask = np.minimum(spokes, rings)
        else:
            slats = np.sin(y * math.pi * 9.0)
            mullion = np.where((np.abs(x) < 0.045) | (np.abs(y) < 0.045), 0.0, 1.0)
            mask = np.clip(slats * 5.0 + 0.65, 0.0, 1.0) * mullion
        u8 = np.clip(mask * circle * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        raw_bytes = np.repeat(u8[:, :, None], 3, axis=2).tobytes()
    except ImportError:
        buf = bytearray(res * res * 3)
        for iy in range(res):
            ny = -1.0 + 2.0 * iy / max(1, res - 1)
            for ix in range(res):
                nx = -1.0 + 2.0 * ix / max(1, res - 1)
                rad = math.hypot(nx, ny)
                circ = max(0.0, min(1.0, (0.96 - rad) / 0.08))
                val = 1.0 if math.sin(ny * math.pi * 9.0) > -0.1 else 0.0
                if abs(nx) < 0.045 or abs(ny) < 0.045:
                    val = 0.0
                b = int(val * circ * 255.0 + 0.5)
                idx = (iy * res + ix) * 3
                buf[idx] = buf[idx + 1] = buf[idx + 2] = b
        raw_bytes = bytes(buf)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_png8(out_path, raw_bytes, res, res)
    if maketx and Path(maketx).is_file():
        tx = out_path.with_suffix(".tx")
        r_tx = subprocess.run([maketx, "--oiio", "-o", str(tx), str(out_path)], capture_output=True)
        if r_tx.returncode == 0 and complete_file(tx):
            return tx
    return out_path


def apply_tone_curve_np(srgb, control_points: list[tuple[float, float]] | None):
    """Applies a monotonic cubic Hermite spline tone curve via a 256-entry 1D LUT to sRGB float32 [0, 1]."""
    import numpy as np

    if not control_points or len(control_points) < 2:
        return srgb
    pts = sorted([(max(0.0, min(1.0, float(x))), max(0.0, min(1.0, float(y)))) for x, y in control_points], key=lambda p: p[0])
    # Identity fast-path check
    if all(abs(x - y) < 1e-4 for x, y in pts):
        return srgb

    # Deduplicate close x coordinates
    clean: list[tuple[float, float]] = [pts[0]]
    for x, y in pts[1:]:
        if x - clean[-1][0] > 1e-4:
            clean.append((x, y))
        else:
            clean[-1] = (clean[-1][0], y)
    if clean[0][0] > 0.0:
        clean.insert(0, (0.0, clean[0][1]))
    if clean[-1][0] < 1.0:
        clean.append((1.0, clean[-1][1]))

    n = len(clean)
    xs = [p[0] for p in clean]
    ys = [p[1] for p in clean]
    # Fritsch-Carlson monotonic cubic Hermite tangents
    d = [(ys[i + 1] - ys[i]) / max(1e-6, xs[i + 1] - xs[i]) for i in range(n - 1)]
    m = [0.0] * n
    m[0] = d[0]
    m[-1] = d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0.0:
            m[i] = 0.0
        else:
            m[i] = 0.5 * (d[i - 1] + d[i])
    for i in range(n - 1):
        if abs(d[i]) < 1e-6:
            m[i] = 0.0
            m[i + 1] = 0.0
        else:
            a = m[i] / d[i]
            b = m[i + 1] / d[i]
            h_norm = (a * a + b * b) ** 0.5
            if h_norm > 3.0:
                t = 3.0 / h_norm
                m[i] = t * a * d[i]
                m[i + 1] = t * b * d[i]

    lut = np.empty(256, dtype=np.float32)
    seg = 0
    for idx in range(256):
        u = idx / 255.0
        while seg < n - 2 and u > xs[seg + 1]:
            seg += 1
        dx = max(1e-6, xs[seg + 1] - xs[seg])
        t = max(0.0, min(1.0, (u - xs[seg]) / dx))
        t2 = t * t
        t3 = t2 * t
        h00 = 2.0 * t3 - 3.0 * t2 + 1.0
        h10 = t3 - 2.0 * t2 + t
        h01 = -2.0 * t3 + 3.0 * t2
        h11 = t3 - t2
        val = h00 * ys[seg] + h10 * dx * m[seg] + h01 * ys[seg + 1] + h11 * dx * m[seg + 1]
        lut[idx] = max(0.0, min(1.0, val))

    # Linear interpolation on the 256-entry LUT
    pos = np.clip(srgb, 0.0, 1.0) * 255.0
    i0 = np.floor(pos).astype(np.int32)
    i1 = np.minimum(i0 + 1, 255)
    frac = pos - i0
    return np.clip(lut[i0] * (1.0 - frac) + lut[i1] * frac, 0.0, 1.0)





