"""Final frames with Cycles: Maya -> USD -> silica-cycles-render.

render_cycles_exr() renders the current Maya frame and writes beauty, AOVs and light groups.
prepare_cycles_job() exports USD on the main thread and returns the command, environment and
frame metadata for the Frame Buffer (final frames and Auto-IPR). Sequences and the queue export
one stage per frame and render it with driver_command().

The stage the driver renders:
- geometry, camera and UsdPreviewSurface materials from MayaUSD (lights excluded);
- native Cycles material networks (cycles_materials);
- UsdLux lights with Arnold's meaning and light-group primvars (maya_usd_lights);
- the camera window Arnold renders (film_window: Film Fit against the image aspect, cameraScale,
  film offsets, the film back's pre/post scale and translate; the camera's overscan only widens
  Maya's viewport);
- a rigid camera transform with clipping distances, focus distance and lens dimensions scaled by
  the world length of camera-local Z (_fit_camera), with a warning for non-uniform scale or shear;
- a UsdRender.Settings prim with camera, resolution and samples.

The driver and hdCycles are found under $SILICA_CYCLES_DIR (default ~/silica-build/cycles): built by
spike/cycles/build-cycles-maya.zsh into install-maya/, with MayaUSD's USD libraries in
maya-usd-sdk/lib.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if __package__:
    from . import cycles_texture_cache
    from . import silica_pipeline as pipeline
else:
    import cycles_texture_cache
    import silica_pipeline as pipeline

if TYPE_CHECKING:
    from cycles_preview import CyclesPreviewSession

CYCLES_DIR_ENV = "SILICA_CYCLES_DIR"
LEGACY_CYCLES_DIR_ENV = "OMR_CYCLES_DIR"  # before the rename to Moldavite
# Cycles' Metal device writes a binary archive for each kernel it compiles fresh, and macOS leaves a
# gpuarchiver-* folder (0.5-6 MB) behind for every archive it creates, in the user's cache folder,
# for good (24 Nov 2026: one per new archive; 20,000 folders / 22 GB in four days of development).
# Without archives, Apple's own shader cache keeps compiled kernels: measured the same render and
# viewport times with warm caches. Set only when unset, so CYCLES_METAL_DISABLE_BINARY_ARCHIVES=0 in
# the environment turns them back on. userSetup.py sets the same default for the viewport (hdCycles
# runs inside Maya).
METAL_ENV_DEFAULTS = {"CYCLES_METAL_DISABLE_BINARY_ARCHIVES": "1"}
DRIVER = "silica-cycles-render"
LEGACY_DRIVER = "omr-cycles-render"  # a build made before the rename
MATERIALS_SCOPE_NAME = "Materials"
# Plugin AOV name -> silica-cycles-render output kind.
AOV_KINDS = {"albedo": "albedo", "normal": "normal", "depth": "depth", "cryptomatte": "cryptomatte",
             "motionvec": "motion", "position": "position",
             "cryptomatte_material": "cryptomatte_material", "cryptomatte_asset": "cryptomatte_asset"}
PIXEL_FILTER_TYPES = ("blackman_harris", "box", "gaussian")
DEFAULT_PIXEL_FILTER_WIDTH = 1.5
BVH_TYPES = ("static", "dynamic")
DENOISER_TYPES = ("oidn", "metalfx")
MOTIONVEC_BLUR_WARNING = (
    "motionvec is not rendered with motion blur on: Cycles computes motion vectors only on sharp frames. "
    "Render the vectors with Motion Blur off and add the blur in compositing."
)
# The Render Settings values driver_command reads (kept with a prepared job and in queue jobs).
DRIVER_SETTINGS = ("max_depth", "max_diffuse_depth", "max_glossy_depth", "max_mirror_depth", "max_volume_depth", "adaptive",
                   "adaptive_error", "sample_clamping", "sample_clamping_value", "transparent_background",
                   "shading_mode", "enable_gi", "enable_reflections", "enable_refractions",
                   "enable_motion_blur", "shutter", "shutter_position", "pixel_filter_type", "pixel_filter_width",
                   "sampling_seed", "lock_sampling_pattern", "render_time_limit_seconds",
                   "cycles_ocio_config", *pipeline.DENOISE_SETTINGS)

# Maya rendering space names that correspond to Cycles' built-in linear Rec.709 working space.
_REC709_RENDERING_SPACES = frozenset({
    "scene-linear rec.709-srgb",
    "scene-linear rec 709/srgb",
    "lin_rec709_scene",
    "lin_rec709",
    "lin_srgb",
    "linear rec.709 (srgb)",
    "linear srgb",
    "linear rec.709",
})
OCIO_CACHE_DIR_ENV = "SILICA_OCIO_CACHE_DIR"
# Clay Override uses a neutral principled BSDF.
CLAY = {"base_color": (0.45, 0.45, 0.45), "roughness": 0.65, "specular_ior_level": 0.125, "metallic": 0.0}
_STARTUP_CAMERAS = ("persp", "top", "front", "side")
# Constant bool primvars silica-cycles-render reads from geometry prims (absent = the default:
# visible to every ray, no shadow catcher, no holdout). Ray -> the Maya render stat that hides the
# object from it (reflections are diffuse and glossy
# reflection rays, refractions every transmission ray).
VISIBILITY_PRIMVAR = "cycles:visibility:{}"
RAY_STATS = {"camera": "primaryVisibility", "shadow": "castsShadows", "diffuse": "visibleInReflections",
             "glossy": "visibleInReflections", "transmission": "visibleInRefractions"}
SHADOW_CATCHER_PRIMVAR = "cycles:is_shadow_catcher"
HOLDOUT_PRIMVAR = "cycles:is_holdout"
# Constant int primvar hdCycles reads on a Catmull-Clark mesh: subdivide with 2^level segments on
# every edge (the stage has no viewer refine level). Absent = a polygon mesh.
SUBDIVISION_LEVEL_PRIMVAR = "cycles:subdivision:level"
# Constant int primvar hdCycles reads on a Catmull-Clark mesh: refine uniformly to the level's
# finite OpenSubdiv cage (Maya's smooth mesh preview, as MtoA exports it) instead of Cycles' limit
# patches. Absent or 0 = Cycles' limit patches (MtoA subdivision, displaced meshes).
SUBDIVISION_UNIFORM_PRIMVAR = "cycles:subdivision:uniform"
# Constant float primvars hdCycles reads on a UsdVol.Volume prim (absent = Cycles defaults:
# step_size 0 = auto from voxel size, step_scale 1, padding 0, velocity_scale 1).
VOLUME_STEP_SIZE_PRIMVAR = "cycles:volume:step_size"
VOLUME_STEP_SCALE_PRIMVAR = "cycles:volume:step_scale"
VOLUME_PADDING_PRIMVAR = "cycles:volume:padding"
VOLUME_VELOCITY_SCALE_PRIMVAR = "cycles:volume:velocity_scale"
VOLUME_VELOCITY_GRIDS_PRIMVAR = "cycles:volume:velocity_grids"
VOLUME_VELOCITY_FPS_PRIMVAR = "cycles:volume:velocity_fps"
MOTION_FPS_PRIMVAR = "cycles:motion:fps"
# Constant bool: false = density per world unit. hdCycles follows USD (object space: scaling the volume
# keeps its look); Arnold's density is per world unit, so a scaled aiVolume gets thinner or denser.
VOLUME_OBJECT_SPACE_PRIMVAR = "cycles:volume:object_space"


# Final-frame isolation (Track R design rule 2): environment variables only the Cycles viewport
# (hdCycles in MayaHydra) reads. A Maya session, a developer shell or a test may have them set, and
# a final-frame silica-cycles-render started from it must not see them. Anything a final render
# reads stays: SILICA_METALFX_FINAL_MODE and the other final-frame MetalFX variables
# (AUTO_EXPOSURE, NORMAL_SPACE, TONEMAP, ROUNDTRIP, PRE_EXPOSURE, JITTER_SCALE, DUMP_MOTION_DIR),
# SILICA_OCIO*, SILICA_CYCLES_DIR, SILICA_BIN_DIR and CYCLES_METAL_*.
VIEWPORT_ENV_PREFIXES = (
    "SILICA_RESTIR_",
    "SILICA_NRC_",
    "SILICA_WAVEFRONT_",
    "SILICA_METALFX_DEFORM_",
    "SILICA_METALFX_NAV_",
    "SILICA_VIEWPORT_",
)
VIEWPORT_ENV_KEYS = frozenset({
    "CYCLES_HYDRA_RESOLUTION_DIVIDER",
    "CYCLES_HYDRA_PIXEL_SIZE",
    "CYCLES_HYDRA_AUTO_TILE",
    "CYCLES_HYDRA_TIMING_LOG",
    "CYCLES_HYDRA_SNAPSHOT_DIR",
    "SILICA_CYCLES_OCIO_CONFIG",
    # Viewport memory (hdcycles-viewport.patch, cycles-final-driver.patch): the concurrent states cap,
    # the .tx texture cache (folder, and how many are generated at a time) and the mesh point
    # compaction switch, and Viewport 2.0's texture limit while the viewport is on
    # (silica_vp2_textures; the final-frame process never touches Maya). A final render keeps Cycles' own.
    "SILICA_VP_CONCURRENT_STATES_MAX",
    "SILICA_TX_CACHE",
    "SILICA_TX_JOBS",
    "SILICA_VP_MESH_COMPACT",
    "SILICA_VP_VP2_TEXTURE_MAX",
})


def sanitize_final_env(env) -> dict:
    """A copy of the mapping env without the viewport-only variables (VIEWPORT_ENV_PREFIXES,
    VIEWPORT_ENV_KEYS), for a final-frame subprocess."""
    return {key: value for key, value in env.items()
            if key not in VIEWPORT_ENV_KEYS and not key.startswith(VIEWPORT_ENV_PREFIXES)}


@dataclass
class CyclesInstall:
    root: Path
    driver: Path
    usd_lib: Path
    hydra_plugins: Path

    @classmethod
    def at(cls, root: str | Path) -> "CyclesInstall":
        """The install layout under root (build-cycles-maya.zsh's work directory), unchecked."""
        base = Path(root).expanduser()
        driver = base / "install-maya" / DRIVER
        if not driver.is_file() and (base / "install-maya" / LEGACY_DRIVER).is_file():
            driver = base / "install-maya" / LEGACY_DRIVER
        return cls(root=base, driver=driver, usd_lib=base / "maya-usd-sdk" / "lib",
                   hydra_plugins=base / "install-maya" / "hydra")

    def available(self) -> bool:
        return self.driver.is_file() and os.access(self.driver, os.X_OK) and self.hydra_plugins.is_dir()

    def env(self) -> dict:
        """The environment of a final-frame silica-cycles-render: the process environment without
        the viewport-only variables (sanitize_final_env)."""
        env = sanitize_final_env(os.environ)
        env["DYLD_LIBRARY_PATH"] = os.pathsep.join(
            p for p in (str(self.usd_lib), env.get("DYLD_LIBRARY_PATH", "")) if p)
        env["PXR_PLUGINPATH_NAME"] = os.pathsep.join(
            p for p in (str(self.hydra_plugins), env.get("PXR_PLUGINPATH_NAME", "")) if p)
        for name, value in METAL_ENV_DEFAULTS.items():
            env.setdefault(name, value)
        return env


def cycles_root(root: str | Path | None = None) -> Path:
    return Path(root or os.environ.get(CYCLES_DIR_ENV) or os.environ.get(LEGACY_CYCLES_DIR_ENV)
                or Path.home() / "silica-build/cycles").expanduser()


def find_install(root: str | Path | None = None) -> CyclesInstall | None:
    """The Cycles build to render with, or None when the driver is not built."""
    install = CyclesInstall.at(cycles_root(root))
    return install if install.available() else None


def require_install(install: CyclesInstall | None = None, *, root: str | Path | None = None) -> CyclesInstall:
    """The given install as it is (a caller that names one may only export a stage), else the build
    find_install finds, else a RuntimeError that says where Moldavite looked."""
    if install is not None:
        return install
    install = find_install(root)
    if install is None:
        driver = CyclesInstall.at(cycles_root(root)).driver
        raise RuntimeError(
            f"Moldavite cannot render: cycles_render.find_install did not find a usable Cycles build at {driver}. "
            f"Set ${CYCLES_DIR_ENV} to a Cycles build or build it with spike/cycles/build-cycles-maya.zsh."
        )
    return install


def device_for(exec_mode: str | None) -> str:
    """Map the saved render device or its legacy script value to Cycles."""
    return "CPU" if str(exec_mode).lower() in {"cpu", "vector"} else "METAL"


# ---------------------------------------------------------------------------
# OCIO colour management (pure decision & config-edit helpers)
# ---------------------------------------------------------------------------

def is_rec709_rendering_space(rendering_space: str | None) -> bool:
    """True when rendering_space names linear Rec.709 (Cycles' built-in default)."""
    return bool(rendering_space and rendering_space.strip().casefold() in _REC709_RENDERING_SPACES)


def ocio_cache_dir() -> Path:
    """Moldavite-owned folder for cached edited OCIO configs."""
    override = os.environ.get(OCIO_CACHE_DIR_ENV)
    return Path(override).expanduser().absolute() if override else Path.home() / "Library/Caches/Silica/ocio"


def _unquote_yaml_scalar(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    if " #" in text:
        text = text.split(" #", 1)[0].rstrip()
    return text


def _format_yaml_scalar(value: str) -> str:
    if not value or value != value.strip() or any(c in value for c in ':#{}[],&*?|<>=!%@`"\'\\'):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def ocio_scene_linear_role(config_text: str) -> str | None:
    """Read roles.scene_linear from an OCIO YAML config text, or None if absent."""
    in_roles = False
    for line in config_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not line[0].isspace():
            in_roles = bool(re.match(r"^roles\s*:(?:\s*#.*)?$", line))
            continue
        if in_roles:
            match = re.match(r"^\s+scene_linear\s*:(.*)$", line)
            if match:
                return _unquote_yaml_scalar(match.group(1))
    return None


def _resolve_search_paths(config_text: str, source_dir: Path) -> str:
    """Resolve relative search_path entries against source_dir so cached copies find LUTs/CTFs."""
    lines = config_text.splitlines(keepends=True)
    out = []
    in_search_list = False
    for line in lines:
        stripped = line.strip()
        if in_search_list:
            if stripped and not stripped.startswith("#") and not line[0].isspace():
                in_search_list = False
            else:
                item_match = re.match(r"^(\s*-\s*)(.+?)(\r?\n?)$", line)
                if item_match:
                    prefix, raw_val, eol = item_match.groups()
                    val = _unquote_yaml_scalar(raw_val)
                    if val and not os.path.isabs(val) and not val.startswith("$"):
                        resolved = str((source_dir / val).resolve())
                        out.append(f"{prefix}{_format_yaml_scalar(resolved)}{eol}")
                        continue
                out.append(line)
                continue
        match = re.match(r"^(search_path\s*:)(.*?)(\r?\n?)$", line)
        if match:
            key, rest, eol = match.groups()
            raw = rest.strip()
            if not raw or raw.startswith("#"):
                in_search_list = True
                out.append(line)
                continue
            val = _unquote_yaml_scalar(raw)
            if val:
                sep = ":" if ":" in val else None
                parts = val.split(sep) if sep else [val]
                resolved_parts = [
                    str((source_dir / p).resolve()) if (p and not os.path.isabs(p) and not p.startswith("$")) else p
                    for p in parts
                ]
                joined = (sep or "").join(resolved_parts)
                out.append(f"{key} {_format_yaml_scalar(joined)}{eol}")
                continue
        out.append(line)
    return "".join(out)


def rewrite_ocio_scene_linear(config_text: str, rendering_space: str, *,
                              source_dir: Path | None = None) -> tuple[str, bool]:
    """Return (config_text, changed) with roles.scene_linear set to rendering_space.

    When roles.scene_linear already equals rendering_space, returns the original text unchanged
    with changed=False. When an edit is needed and source_dir is given, relative search_path
    entries are resolved against source_dir so a cached copy still finds LUT/CTF files."""
    if ocio_scene_linear_role(config_text) == rendering_space:
        return config_text, False
    lines = config_text.splitlines(keepends=True)
    formatted = _format_yaml_scalar(rendering_space)
    out = []
    in_roles = False
    replaced = False
    roles_seen = False
    roles_indent = "  "
    for line in lines:
        stripped = line.strip()
        if in_roles and stripped and not stripped.startswith("#") and not line[0].isspace():
            if not replaced:
                out.append(f"{roles_indent}scene_linear: {formatted}\n")
                replaced = True
            in_roles = False
        if not in_roles and re.match(r"^roles\s*:(?:\s*#.*)?$", line):
            in_roles = True
            roles_seen = True
            out.append(line)
            continue
        if in_roles:
            if stripped and not stripped.startswith("#"):
                indent_match = re.match(r"^(\s+)", line)
                if indent_match:
                    roles_indent = indent_match.group(1)
            sl_match = re.match(r"^(\s+scene_linear\s*:).*?(\r?\n?)$", line)
            if sl_match:
                eol = sl_match.group(2) or "\n"
                out.append(f"{sl_match.group(1)} {formatted}{eol}")
                replaced = True
                continue
        out.append(line)
    if in_roles and not replaced:
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
        out.append(f"{roles_indent}scene_linear: {formatted}\n")
        replaced = True
    if not roles_seen:
        if out and not out[-1].endswith("\n"):
            out[-1] += "\n"
        out.append(f"\nroles:\n  scene_linear: {formatted}\n")
    edited = "".join(out)
    if source_dir is not None:
        edited = _resolve_search_paths(edited, source_dir)
    return edited, True


def expand_maya_path_tokens(path: str) -> str:
    """Maya's colorManagementPrefs returns its own config as "<MAYA_RESOURCES>/OCIO-configs/...". The token is
    Maya's Resources folder: /Resources on macOS (MAYA_LOCATION is .../Maya.app/Contents)."""
    if "<MAYA_RESOURCES>" not in path:
        return path
    location = os.environ.get("MAYA_LOCATION", "")
    if not location:
        return path
    return path.replace("<MAYA_RESOURCES>", str(Path(location) / "Resources"))


def read_maya_color_management(cmds) -> tuple[bool, str, str]:
    """Read (cmEnabled, configFilePath, renderingSpaceName) from Maya's colorManagementPrefs."""
    query = getattr(cmds, "colorManagementPrefs", None)
    if query is None:
        return False, "", ""
    try:
        enabled = query(query=True, cmEnabled=True)
        if not isinstance(enabled, (bool, int)) or not enabled:
            return False, "", ""
        config_path = str(query(query=True, configFilePath=True) or "").strip()
        rendering_space = str(query(query=True, renderingSpaceName=True) or "").strip()
    except (RuntimeError, TypeError, ValueError):
        return False, "", ""
    return bool(enabled), config_path, rendering_space


def read_maya_view_transform(cmds) -> tuple[str, str]:
    """Read (displayName, viewName) from Maya's colorManagementPrefs."""
    query = getattr(cmds, "colorManagementPrefs", None)
    if query is None:
        return "", ""
    display, view = "", ""
    try:
        display = str(query(query=True, displayName=True) or "").strip()
    except (RuntimeError, TypeError, ValueError):
        display = ""
    try:
        view = str(query(query=True, viewName=True) or "").strip()
    except (RuntimeError, TypeError, ValueError):
        view = ""
    if not view:
        try:
            view = str(query(query=True, viewTransformName=True) or "").strip()
        except (RuntimeError, TypeError, ValueError):
            view = ""
    return display, view


def resolve_maya_display_context(
    cmds,
    *,
    ocio_config: str | None = None,
    ocio_fallback_rec709: bool = False,
) -> dict[str, str]:
    """Return rendering-space and Maya display/view metadata for Moldavite's display transforms."""
    enabled, raw_config, rendering_space = read_maya_color_management(cmds)
    if os.environ.get("SILICA_OCIO", "1").strip() == "0" or not enabled:
        return {"rendering_space": "", "render_ocio_config": "", "maya_display": "", "maya_view": ""}
    maya_display, maya_view = read_maya_view_transform(cmds)
    expanded_config = ""
    if raw_config:
        expanded_config = str(Path(os.path.expandvars(expand_maya_path_tokens(raw_config))).expanduser())
    return {
        "rendering_space": "" if ocio_fallback_rec709 else rendering_space,
        "render_ocio_config": str(ocio_config or expanded_config),
        "maya_display": maya_display,
        "maya_view": maya_view,
    }


def effective_ocio_config(enabled: bool, config_path: str, rendering_space: str, *,
                          cache_dir: Path | None = None) -> tuple[str | None, str | None]:
    """Decide the OCIO config path for Cycles and materialize a cached copy only when needed.

    Returns (ocio_config_path_or_None, warning_or_None). When colour management is off or the
    rendering space is linear Rec.709, returns (None, None) so Cycles keeps its built-in Rec.709
    and command lines stay byte-identical."""
    if not enabled or not rendering_space or is_rec709_rendering_space(rendering_space):
        return None, None
    if not config_path:
        return None, (f"Maya colour management is enabled ({rendering_space}) with no OCIO config path; "
                      "Cycles will render in Rec.709")
    source = Path(os.path.expandvars(expand_maya_path_tokens(config_path))).expanduser()
    if not source.is_file():
        return None, f"Maya OCIO config file not found: {config_path}; Cycles will render in Rec.709"
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"Could not read Maya OCIO config {config_path} ({exc}); Cycles will render in Rec.709"
    edited, changed = rewrite_ocio_scene_linear(text, rendering_space, source_dir=source.resolve().parent)
    if not changed:
        return str(source), None
    digest = hashlib.sha256(edited.encode("utf-8")).hexdigest()
    target_dir = cache_dir if cache_dir is not None else ocio_cache_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"config_{digest}.ocio"
    if not target.is_file():
        tmp = target_dir / f".config_{digest}.{os.getpid()}.tmp"
        try:
            tmp.write_text(edited, encoding="utf-8")
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    return str(target), None


def resolve_maya_ocio_config(cmds, *, cache_dir: Path | None = None) -> tuple[str | None, str | None]:
    """Read Maya's colour management and return (effective_ocio_config_path_or_None, warning_or_None).

    Enabled by default; set SILICA_OCIO=0 to force the legacy Rec.709 no-OCIO path."""
    if os.environ.get("SILICA_OCIO", "1").strip() == "0":
        return None, None
    enabled, config_path, rendering_space = read_maya_color_management(cmds)
    return effective_ocio_config(enabled, config_path, rendering_space, cache_dir=cache_dir)


def supported_aovs(names, *, enable_motion_blur: bool = False) -> tuple[tuple[str, ...], list[str]]:
    """(the AOVs Cycles renders, warnings for the ones it does not). enable_motion_blur: the frame is
    blurred (motion_shutter(cfg) > 0), so motionvec cannot be rendered."""
    supported, dropped = [], []
    for name in names:
        if name == "motionvec" and enable_motion_blur:
            dropped.append(MOTIONVEC_BLUR_WARNING)
        elif name not in AOV_KINDS:
            dropped.append(f"{name} is not rendered by Cycles yet")
        else:
            supported.append(name)
    return tuple(supported), dropped


def object_primvars(stats: dict, *, enable_shadows: bool = True, catchers=(), holdout: bool = False,
                    clay: bool = False) -> tuple[dict[str, bool], str | None]:
    """The primvars a mesh prim gets for silica-cycles-render, from the shared Maya scene readers. Return values that differ from the defaults.

    - stats: the mesh's render stats (maya_scene.render_stats; below 0.5 is off). The Render
      Settings shadow switch off (enable_shadows False) hides the object from shadow rays.
    - catchers: for each shader on the object's faces, whether it is a shadow catcher. Cycles
      catches shadows per object: the object is a catcher when all its shaders are; a mix is not
      and gives a warning.
    - holdout wins over a shadow catcher and over Clay Override. Clay Override replaces shadow catcher materials.

    Returns (primvars, warning or None)."""
    primvars = {}
    for ray, attr in RAY_STATS.items():
        if float(stats.get(attr, 1.0)) < 0.5 or (ray == "shadow" and not enable_shadows):
            primvars[VISIBILITY_PRIMVAR.format(ray)] = False
    warning = None
    catchers = [bool(c) for c in catchers]
    if holdout:
        primvars[HOLDOUT_PRIMVAR] = True
    elif catchers and not clay:
        if all(catchers):
            primvars[SHADOW_CATCHER_PRIMVAR] = True
        elif any(catchers):
            warning = ("only some faces have a shadow catcher shader; Cycles catches shadows per object, "
                       "so it renders as an ordinary surface")
    return primvars, warning


def subdivision_level(display_smooth_mesh, smooth_level) -> int:
    """The subdivision level follows Maya's smooth mesh preview. Subdivide only when preview is on
    (displaySmoothMesh above 0.5), tessellated with 2**min(4, smoothLevel) segments per edge, at
    least 2. 0 = a polygon mesh, rendered with Maya's normals and so with its hard edges."""
    if float(display_smooth_mesh or 0.0) <= 0.5:
        return 0
    return min(4, max(1, int(2 if smooth_level is None else smooth_level)))


def displaced_level(level: int) -> int:
    """A displaced mesh gets at least level 2, with four segments per edge. A polygon mesh is
    subdivided bilinearly (its shape kept), a smooth-preview mesh stays Catmull-Clark."""
    return max(2, int(level or 0))


# MtoA's subdivision on a mesh shape: aiSubdivType none:catclark:linear (USD scheme names).
_ARNOLD_SUBDIV_SCHEMES = {1: "catmullClark", 2: "bilinear"}
_ARNOLD_UV_SMOOTHING = ("pin_corners", "pin_borders", "linear", "smooth")
# MtoA aiSubdivUvSmoothing -> USD faceVaryingLinearInterpolation token name.
_ARNOLD_FVAR_INTERPOLATION = {
    0: "cornersPlus1",  # pin_corners
    1: "boundaries",    # pin_borders
    2: "all",           # linear
    3: "none",          # smooth
}
# Maya mesh.osdVertBoundary -> USD interpolateBoundary token name.
_MAYA_VERT_BOUNDARY = {
    0: "none",
    1: "edgeAndCorner",
    2: "edgeOnly",
}
# Maya mesh.osdFvarBoundary -> USD faceVaryingLinearInterpolation token name. Maya 2027's enum:
# 0 None, 1 Preserve Edges and Corners, 2 Preserve Edges, 3 Maya Catmull-Clark (measured against kick on
# smooth-preview meshes in tests/verify_cycles_subdivision_rules.py).
_MAYA_FVAR_BOUNDARY = {
    0: "all",
    1: "cornersPlus1",
    2: "none",
    3: "boundaries",
}
# Per-mesh displacement values a shared material reads when its meshes differ (constant primvars).
DISP_HEIGHT_PRIMVAR, DISP_ZERO_PRIMVAR = "silica_disp_height", "silica_disp_zero"


def _ai(cmds, node: str, attr: str, default):
    if cmds.attributeQuery(attr, node=node, exists=True):
        return cmds.getAttr(f"{node}.{attr}")
    return default


def arnold_subdivision(cmds, shape: str) -> tuple[str, int] | None:
    """MtoA's subdivision on a mesh shape as Arnold renders it: (USD scheme name, level), the level
    being aiSubdivIterations (each splits every edge in two, as Moldavite's level). None when
    aiSubdivType is none or MtoA's attributes are missing, Moldavite's own rules apply."""
    scheme = _ARNOLD_SUBDIV_SCHEMES.get(int(_ai(cmds, shape, "aiSubdivType", 0) or 0))
    if scheme is None:
        return None
    return scheme, max(0, int(_ai(cmds, shape, "aiSubdivIterations", 1)))


def subdivision_boundary_rule(cmds, shape: str, *, arnold: bool = False) -> str:
    """USD interpolateBoundary token name for a Catmull-Clark mesh shape. Arnold's polymesh always
    uses edgeAndCorner; Maya's smooth preview follows osdVertBoundary (0 none, 1 edgeAndCorner,
    2 edgeOnly)."""
    if arnold:
        return "edgeAndCorner"
    raw = _ai(cmds, shape, "osdVertBoundary", 1)
    return _MAYA_VERT_BOUNDARY.get(1 if raw is None else int(raw), "edgeAndCorner")


def subdivision_fvar_rule(cmds, shape: str, *, arnold: bool = False) -> str:
    """USD faceVaryingLinearInterpolation token name for a Catmull-Clark mesh shape. Under MtoA's
    subdivision (arnold=True), maps aiSubdivUvSmoothing (pin_corners -> cornersPlus1, pin_borders ->
    boundaries, linear -> all, smooth -> none). Under Maya's smooth preview, maps osdFvarBoundary
    (and osdFvarPropagateCorners with Preserve Edges and Corners)."""
    if arnold:
        raw = _ai(cmds, shape, "aiSubdivUvSmoothing", 0)
        return _ARNOLD_FVAR_INTERPOLATION.get(0 if raw is None else int(raw), "cornersPlus1")
    raw = _ai(cmds, shape, "osdFvarBoundary", 1)
    mode = 1 if raw is None else int(raw)
    if mode == 1 and bool(_ai(cmds, shape, "osdFvarPropagateCorners", False)):
        return "cornersPlus2"
    return _MAYA_FVAR_BOUNDARY.get(mode, "cornersPlus1")


def arnold_subdivision_warnings(cmds, shape: str, level: int) -> list[str]:
    """MtoA subdivision settings Cycles does not follow: adaptive subdivision and any unknown UV smoothing."""
    out = []
    error = float(_ai(cmds, shape, "aiSubdivPixelError", 0.0) or 0.0)
    if error > 0.0:
        out.append(f"{shape}: Arnold's adaptive subdivision (aiSubdivPixelError {error:g}) is not reproduced; "
                   f"Cycles splits every edge into {2 ** level} (aiSubdivIterations {level})")
    raw = _ai(cmds, shape, "aiSubdivUvSmoothing", 0)
    smoothing = 0 if raw is None else int(raw)
    if smoothing not in _ARNOLD_FVAR_INTERPOLATION:
        out.append(f"{shape}: Arnold's UV smoothing '{smoothing}' is not carried over to Cycles' subdivision")
    return out


# Arnold polymesh, camera and render-options settings that Cycles does not reproduce.
# Each entry maps Maya attribute -> (MtoA default, warning message).
ARNOLD_SHAPE_UNSUPPORTED: dict[str, tuple[object, str]] = {
    "aiAutobumpVisibility": (1, "Cycles displacement auto-bump applies to all ray types (aiAutobumpVisibility ignored)"),
    "aiDispPadding": (0.0, "Cycles computes displacement bounds automatically and ignores aiDispPadding"),
    "aiSidedness": (255, "Cycles does not support per-ray-type sidedness (aiSidedness ignored)"),
    "aiSmoothing": (False, "Cycles uses exported mesh normals instead of Arnold's aiSmoothing flag"),
    "aiStepSize": (0.0, "Cycles ignores Arnold's polymesh volume step size (aiStepSize)"),
    "aiVolumePadding": (0.0, "Cycles ignores Arnold's polymesh volume padding (aiVolumePadding)"),
}
ARNOLD_CAMERA_UNSUPPORTED: dict[str, tuple[object, str]] = {
    "aiExposure": (0.0, "Cycles does not apply Arnold's camera exposure (aiExposure)"),
    "aiLensShift": ((0.0, 0.0), "Cycles uses Maya's film offset instead of Arnold's aiLensShift"),
    "aiLensTiltAngle": ((0.0, 0.0), "Cycles does not support Arnold's tilt-shift lens angle (aiLensTiltAngle)"),
    "aiRollingShutter": (0, "Cycles does not support Arnold's rolling shutter (aiRollingShutter)"),
    "aiRollingShutterDuration": (0.0, "Cycles does not support Arnold's rolling shutter duration (aiRollingShutterDuration)"),
    "aiShutterType": (0, "Cycles uses a box shutter curve instead of Arnold's aiShutterType"),
    "aiUvRemap": ((0.0, 0.0, 0.0), "Cycles does not support Arnold's camera UV remap shader (aiUvRemap)"),
}
ARNOLD_OPTIONS_UNSUPPORTED: dict[str, tuple[object, str]] = {
    "AASamples": (3, "Cycles uses Moldavite Render Settings samples instead of Arnold's AA_samples"),
    "GIDiffuseDepth": (1, "Cycles uses Moldavite Render Settings bounce depths instead of Arnold's GI_diffuse_depth"),
    "GISpecularDepth": (1, "Cycles uses Moldavite Render Settings bounce depths instead of Arnold's GI_specular_depth"),
    "GITotalDepth": (10, "Cycles uses Moldavite Render Settings bounce depths instead of Arnold's GI_total_depth"),
    "GITransmissionDepth": (8, "Cycles uses Moldavite Render Settings bounce depths instead of Arnold's GI_transmission_depth"),
    "GIVolumeDepth": (0, "Cycles uses Moldavite Render Settings bounce depths instead of Arnold's GI_volume_depth"),
    "GIDiffuseSamples": (2, "Cycles uses unified path-tracing samples instead of Arnold's GI_diffuse_samples"),
    "GISpecularSamples": (2, "Cycles uses unified path-tracing samples instead of Arnold's GI_specular_samples"),
    "GISssSamples": (2, "Cycles uses unified path-tracing samples instead of Arnold's GI_sss_samples"),
    "GITransmissionSamples": (2, "Cycles uses unified path-tracing samples instead of Arnold's GI_transmission_samples"),
    "GIVolumeSamples": (2, "Cycles uses unified path-tracing samples instead of Arnold's GI_volume_samples"),
    "autoTransparencyDepth": (10, "Cycles uses its own transparent bounce limit instead of Arnold's auto_transparency_depth"),
    "asset_searchpath": ("", "Cycles does not read Arnold's asset_searchpath"),
    "drivers": ("", "Cycles writes outputs via Moldavite instead of Arnold's output drivers"),
    "ignoreImagers": (False, "Cycles does not run Arnold post-processing imagers (ignore_imagers)"),
    "textureAutoGenerateTx": (False, "Cycles reads source images directly and ignores Arnold's texture_auto_generate_tx"),
    "textureAutomip": (True, "Cycles manages image mipmapping directly and ignores Arnold's texture_automip"),
    "textureAutotile": (0, "Cycles manages image tiling directly and ignores Arnold's texture_autotile"),
    "texturePerFileStats": (False, "Cycles ignores Arnold's texture_per_file_stats"),
    "textureUseExistingTx": (True, "Cycles reads source images directly and ignores Arnold's texture_use_existing_tx"),
}


def _arnold_unsupported_warnings(cmds, node: str, table: dict[str, tuple[object, str]]) -> list[str]:
    out: list[str] = []
    for attr, (default, message) in table.items():
        if not cmds.attributeQuery(attr, node=node, exists=True):
            continue
        plug = f"{node}.{attr}"
        try:
            connected = cmds.listConnections(plug, source=True, destination=False) or []
        except Exception:
            connected = []
        if connected:
            if attr == "drivers" and all(c in ("defaultArnoldDriver", "defaultArnoldDisplayDriver") for c in connected):
                continue
            out.append(f"{plug}: {message}")
            continue
        try:
            value = cmds.getAttr(plug)
        except Exception:
            continue
        if isinstance(value, list) and len(value) == 1 and isinstance(value[0], (tuple, list)):
            value = value[0]
        if isinstance(default, bool):
            differs = bool(value) != default
        elif isinstance(default, str):
            differs = str(value or "").strip() != default
        elif isinstance(default, tuple):
            if not isinstance(value, (tuple, list)):
                continue
            differs = any(abs(float(v) - float(d)) > 1e-6 for v, d in zip(value, default))
        elif isinstance(default, (int, float)):
            try:
                differs = abs(float(value) - float(default)) > 1e-6
            except (TypeError, ValueError):
                continue
        else:
            differs = value != default
        if differs:
            out.append(f"{plug}: {message}")
    return out


def arnold_shape_warnings(cmds, shape: str) -> list[str]:
    """Report non-default MtoA polymesh settings Cycles does not reproduce."""
    return _arnold_unsupported_warnings(cmds, shape, ARNOLD_SHAPE_UNSUPPORTED)


def arnold_camera_warnings(cmds, cam_shape: str) -> list[str]:
    """Report non-default MtoA camera settings Cycles does not reproduce."""
    return _arnold_unsupported_warnings(cmds, cam_shape, ARNOLD_CAMERA_UNSUPPORTED)


def arnold_options_warnings(cmds, node: str = "defaultArnoldRenderOptions") -> list[str]:
    """Report non-default MtoA defaultArnoldRenderOptions settings Cycles does not reproduce."""
    if not cmds.objExists(node):
        return []
    return _arnold_unsupported_warnings(cmds, node, ARNOLD_OPTIONS_UNSUPPORTED)


def arnold_shape_displacement(cmds, shape: str) -> tuple[float, float, bool]:
    """MtoA's displacement settings on a mesh shape: (aiDispHeight, aiDispZeroValue, aiDispAutobump).
    Arnold displaces a height map by ((map - shader zero) * scale - zero) * height; vector maps
    ignore height and zero (measured with kick, 23 Nov 2026). aiDispPadding only grows Arnold's
    bounds: Cycles computes them after displacing."""
    return (float(_ai(cmds, shape, "aiDispHeight", 1.0)), float(_ai(cmds, shape, "aiDispZeroValue", 0.0)),
            bool(_ai(cmds, shape, "aiDispAutobump", False)))


def _sg_mesh_shapes(cmds, sg: str) -> list[str]:
    """The mesh shapes a shading group is assigned to (whole or per face), one path per node."""
    # (cmds.ls with an empty list lists the whole scene: guard every list passed to it.)
    members = cmds.sets(sg, q=True) or []
    if not members:
        return []
    shapes, seen = [], set()
    for member in cmds.ls(members, long=True, objectsOnly=True) or []:
        if cmds.nodeType(member) == "mesh":
            found = [member]
        elif cmds.objectType(member, isAType="transform"):
            # (Maya lists the shapes when a material goes on a group; a transform member is rare.)
            # A child mesh with an assignment of its own belongs to that shading group instead.
            found = [child for child in (cmds.listRelatives(member, shapes=True, type="mesh", fullPath=True,
                                                            noIntermediate=True) or [])
                     if sg in (cmds.listConnections(child, type="shadingEngine") or [sg])]
        else:
            found = []  # a NURBS surface or another non-mesh shape
        for shape in found:
            uuid = (cmds.ls(shape, uuid=True) or [shape])[0]
            if uuid not in seen:
                seen.add(uuid)
                shapes.append(shape)
    return shapes


def _displaced_materials(cmds, materials: dict):
    """(shading group, material) for every displaced Cycles material."""
    import cycles_materials

    for sg in cmds.ls(type="shadingEngine") or []:
        material = materials.get(cycles_materials.material_name(cmds, sg))
        if material is not None and getattr(material, "displacement", None) is not None:
            yield sg, material


def displaced_shapes(cmds, materials: dict) -> set:
    """UUIDs of the mesh shapes a displaced Cycles material is assigned to (whole or per face)."""
    shapes = set()
    for sg, _material in _displaced_materials(cmds, materials):
        found = _sg_mesh_shapes(cmds, sg)
        if found:
            shapes.update(cmds.ls(found, uuid=True) or [])
    return shapes


def apply_arnold_shape_displacement(cmds, materials: dict) -> tuple[list, list[str]]:
    """Give each displaced material its meshes' MtoA displacement settings, as Arnold uses them.

    Height maps: one (height, zero) on all of a material's meshes is folded into the material;
    different values make the material read them per mesh (returned as (shape, height, zero) for
    constant primvars). Auto Bump: on when the shader's or any mesh's is on (MtoA: either); meshes
    that differ get a warning, Cycles' displacement method being per material."""
    per_mesh, warnings = [], []
    for sg, material in _displaced_materials(cmds, materials):
        disp = material.displacement
        values = {shape: arnold_shape_displacement(cmds, shape) for shape in _sg_mesh_shapes(cmds, sg)}
        if not values:
            continue
        bumps = {bump for _h, _z, bump in values.values()}
        if True in bumps and disp.method == "true":
            disp.method = "both"
            if False in bumps:
                warnings.append(f"{sg}: Arnold's Auto Bump is on for some of its meshes only; Cycles' displacement "
                                "method is per material, so all of them get true displacement plus bump")
        if disp.vector:
            continue  # Arnold's height and zero value do not change vector displacement
        pairs = {(h, z) for h, z, _bump in values.values()}
        if len(pairs) == 1:
            disp.shape_height, disp.shape_zero = next(iter(pairs))
        else:
            disp.per_shape = True
            per_mesh.extend((shape, h, z) for shape, (h, z, _bump) in values.items())
    return per_mesh, warnings


def _author_displacement_primvars(cmds, stage, per_mesh: list) -> None:
    """Constant primvars with each mesh's Arnold displacement height and zero value (every DAG path:
    MayaUSD writes one prim per instance). One-element arrays: hdCycles drops a constant primvar
    that is a single value (it reads attribute data as arrays; only texture coordinates are
    wrapped), so a float would never reach the shader's attribute node."""
    from pxr import Sdf, UsdGeom, Vt

    for shape, height, zero in per_mesh:
        # cmds.ls on a full path with allPaths lists every instance path of the node (checked in Maya).
        for path in cmds.ls(shape, long=True, allPaths=True) or [shape]:
            prim = stage.GetPrimAtPath(_usd_path_of(cmds, path))
            if not prim or not prim.IsA(UsdGeom.Mesh):
                continue
            api = UsdGeom.PrimvarsAPI(prim)
            for name, value in ((DISP_HEIGHT_PRIMVAR, height), (DISP_ZERO_PRIMVAR, zero)):
                api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set(
                    Vt.FloatArray([float(value)]))


MTOA_USER_DATA_PREFIX = "mtoa_constant_"


def _author_mtoa_user_data_primvars(cmds, stage) -> int:
    """Export MtoA per-object ``mtoa_constant_<name>`` user attributes on mesh shapes and transforms
    as one-element constant USD primvars so Cycles' ``cycles:attribute`` (aiUserDataColor/Float/Int)
    can read them. Shape attributes take precedence over transform attributes, matching MtoA.
    String attributes are skipped because Cycles shader attribute nodes have no string sockets.
    """
    from pxr import Gf, Sdf, UsdGeom, Vt

    authored = 0
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        transform = shape.rsplit("|", 1)[0]
        prim = stage.GetPrimAtPath(_usd_path_of(cmds, shape))
        if not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        collected: dict[str, object] = {}
        # Read transform first, then shape so shape overrides transform.
        for node in (transform, shape):
            if not node:
                continue
            try:
                user_attrs = cmds.listAttr(node, userDefined=True) or []
            except Exception:
                user_attrs = []
            compound_children: set[str] = set()
            for attr in user_attrs:
                if not attr.startswith(MTOA_USER_DATA_PREFIX) or attr in compound_children:
                    continue
                try:
                    children = cmds.attributeQuery(attr, node=node, listChildren=True) or []
                    compound_children.update(children)
                except Exception:
                    pass
                name = attr[len(MTOA_USER_DATA_PREFIX):]
                if not name:
                    continue
                try:
                    raw = cmds.getAttr(f"{node}.{attr}")
                except Exception:
                    continue
                if isinstance(raw, list) and len(raw) == 1:
                    raw = raw[0]
                if isinstance(raw, (str, bytes)) or raw is None:
                    continue
                collected[name] = raw
        if not collected:
            continue
        api = UsdGeom.PrimvarsAPI(prim)
        for name, value in collected.items():
            if isinstance(value, (tuple, list)) and len(value) == 3:
                rgb = tuple(float(c) for c in value)
                api.CreatePrimvar(name, Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.constant).Set(
                    Vt.Vec3fArray([Gf.Vec3f(*rgb)]))
                authored += 1
            elif isinstance(value, (int, float, bool)):
                api.CreatePrimvar(name, Sdf.ValueTypeNames.FloatArray, UsdGeom.Tokens.constant).Set(
                    Vt.FloatArray([float(value)]))
                authored += 1
    return authored


def motion_shutter(cfg: dict) -> float:
    """The motion blur shutter in frames (Render Settings: enableMotionBlur, motionBlurShutter), 0
    without motion blur."""
    if not cfg.get("enable_motion_blur"):
        return 0.0
    return min(max(float(cfg.get("shutter", 0.5)), 0.0), 1.0)


def motion_window(cfg: dict) -> tuple[float, float]:
    """Return the shutter's opening offset from the render frame and its length in frames."""
    shutter = motion_shutter(cfg)
    if not shutter:
        return 0.0, 0.0
    position = cfg.get("shutter_position", "center")
    if position == "start":
        return 0.0, shutter
    if position == "end":
        return -shutter, shutter
    return -shutter / 2, shutter


def shutter_sample_offsets(offset: float, shutter: float) -> tuple[float, float, float]:
    """Return the frame offsets at which MayaUSD samples the shutter."""
    return offset, offset + shutter / 2, offset + shutter


def range_motion_options(
    frames,
    *,
    by_frame: int = 1,
    shutter: float = 0.0,
    shutter_offset: float = 0.0,
    motion_pass: bool = False,
) -> tuple[dict, tuple[float, ...]]:
    """Return (mayaUSDExport motion kwargs, sorted sample times) for a frame-range chunk.

    Sharp chunks sample each frame in ``frames``; ``motion_pass`` adds ``T - 1`` and ``T + 1``
    for every frame (including ``first - 1`` and ``last + 1``); a positive ``shutter`` writes the
    shutter start, middle and end samples for every frame in the chunk.
    """
    chunk = tuple(int(f) if float(f).is_integer() else float(f) for f in frames)
    if not chunk:
        raise ValueError("frames must not be empty")
    step = max(1, int(by_frame))
    shutter = min(max(float(shutter), 0.0), 1.0)
    first, last = float(chunk[0]), float(chunk[-1])

    if shutter > 0.0:
        offsets = shutter_sample_offsets(shutter_offset, shutter)
        if len(chunk) > 1 and step == 1 and math.isclose(shutter, 1.0, rel_tol=0.0, abs_tol=1e-9):
            start_t = first + offsets[0]
            end_t = last + offsets[-1]
            count = int(round((end_t - start_t) * 2.0)) + 1
            sample_times = tuple(start_t + 0.5 * i for i in range(count))
            return {"frameRange": (start_t, end_t), "frameStride": 0.5}, sample_times
        motion: dict = {"frameRange": (first, last), "frameSample": list(offsets)}
        if len(chunk) > 1 and step > 1:
            motion["frameStride"] = float(step)
        elif len(chunk) == 1 and max(abs(o) for o in offsets) >= 1.0:
            motion["frameStride"] = 2.0
        sample_times = tuple(sorted({float(f) + o for f in chunk for o in offsets}))
        return motion, sample_times

    if motion_pass:
        if len(chunk) == 1 or step <= 2:
            lo = int(round(first)) - 1
            hi = int(round(last)) + 1
            sample_times = tuple(float(t) for t in range(lo, hi + 1))
            return {"frameRange": (float(lo), float(hi))}, sample_times
        sample_times = tuple(sorted({float(f) + d for f in chunk for d in (-1.0, 0.0, 1.0)}))
        return {
            "frameRange": (first, last),
            "frameStride": float(step),
            "frameSample": [-1.0, 0.0, 1.0],
        }, sample_times

    motion = {"frameRange": (first, last)}
    if len(chunk) > 1 and step > 1:
        motion["frameStride"] = float(step)
    sample_times = tuple(float(f) for f in chunk)
    return motion, sample_times


# Maya's light-linking editor uses its renderable shape types. Moldavite also exports
# geometry Maya's linker does not know about, such as bare NURBS curves and VDB locators.
_MAYA_LINKABLE_SHAPES = ("mesh", "nurbsSurface", "subdiv", "particle", "nParticle")
_MAYA_SURFACES = (*_MAYA_LINKABLE_SHAPES, "nurbsCurve", "xgmSplineDescription", "pfxHair")
_PROCEDURAL_TYPES = {
    "aiStandIn": ("dso",),
    "aiProcedural": (),
    "gpuCache": ("cacheFileName",),
    "VRayProxy": ("fileName",),
    "VRayScene": (),
    "RedshiftProxyMesh": (),
    "RenderManArchive": (),
    "PxrArchive": (),
    "pgYetiMaya": (),
}
_USD_GEOMETRY = frozenset(("Mesh", "BasisCurves", "Points", "Volume", "Sphere", "Cube",
                           "Cone", "Cylinder", "Capsule", "Plane"))
_HDCYCLES_LIGHT_TYPES = frozenset(("DiskLight", "DistantLight", "DomeLight", "RectLight", "SphereLight"))
_LIGHT_LINK_RECEIVER_LIMIT = 63  # The remaining 64-bit mask slot belongs to the empty combination.
# silicaGlobals settings Cycles does not use (MoonRay's), with their defaults. Their Render Settings controls went
# with MoonRay; the attributes stay on the node. Renders do not warn about them (the user has no control to change);
# silica_maya names the non-default ones once, when it moves a scene saved with MoonRay to Cycles.
IGNORED_SETTINGS = {
    "lightSamplesSqrt": 1, "adaptiveLightSampling": False, "lightSamplingQuality": 0.5, "bsdfSamplesSqrt": 1,
    "minAdaptiveSamples": 16, "maxVolumeDepth": 2, "maxPresenceDepth": 16, "proceduralBakeRes": 1,
    "convertUnlitUsdEmissive": False, "enableCheckpoint": False, "checkpointInterval": 5.0,
    "resumeSampleRender": False, "roughnessClamping": 0.0,
}


def _scene_attr(cmds, node: str, attr: str, default=None):
    return cmds.getAttr(f"{node}.{attr}") if cmds.attributeQuery(attr, node=node, exists=True) else default


def _scene_paths_with(cmds, attr: str) -> list[str]:
    nodes = cmds.ls(f"*.{attr}", objectsOnly=True, recursive=True) or []
    return sorted(set(cmds.ls(nodes, long=True, allPaths=True) or [])) if nodes else []


def _visible_scene_paths(paths) -> list[str]:
    if not paths:
        return []
    import maya.api.OpenMaya as om2

    import maya_scene

    members = maya_scene.get_active_render_layer_members()
    visible = []
    for path in sorted(set(paths)):
        selection = om2.MSelectionList()
        selection.add(path)
        if maya_scene.is_dag_visible(selection.getDagPath(0), members):
            visible.append(path)
    return visible


class _DagIndex:
    """Set, transform and shape membership for one ``scene_warnings`` call.

    One ``cmds.ls`` of the scene's shapes; each long path names its parents, so later lookups
    are dictionaries. Set listings are cached for the rest of the call.
    """

    def __init__(self, cmds):
        self.cmds = cmds
        self._ready = False
        self.shapes: list[str] = []
        self.paths: set[str] = set()
        self.by_leaf: dict[str, list[str]] = {}
        self._sets: dict[str, list | None] = {}
        self._desc: dict[int, tuple[set[str], dict[str, list[str]]]] = {}

    def _load(self) -> None:
        if self._ready:
            return
        self._ready = True
        listed = self.cmds.ls(dag=True, shapes=True, long=True, allPaths=True) or []
        seen = set()
        for path in listed:
            if not isinstance(path, str) or not path.startswith("|"):
                continue
            self.shapes.append(path)
            parts = path.split("|")
            for index in range(1, len(parts)):
                node = "|".join(parts[: index + 1])
                token = (parts[index], node)
                if token in seen:
                    continue
                seen.add(token)
                self.paths.add(node)
                self.by_leaf.setdefault(parts[index], []).append(node)

    def _descendants(self, candidates: set[str]) -> dict[str, list[str]]:
        key = id(candidates)
        cached = self._desc.get(key)
        if cached is not None:
            return cached[1]
        desc: dict[str, list[str]] = {}
        for path in candidates:
            if not isinstance(path, str) or not path.startswith("|"):
                continue
            parts = path.split("|")
            for index in range(1, len(parts) - 1):
                ancestor = "|".join(parts[: index + 1])
                desc.setdefault(ancestor, []).append(path)
        self._desc[key] = (candidates, desc)
        return desc

    def _paths_for(self, name: str) -> tuple:
        if name.startswith("|"):
            return (name,) if name in self.paths else ()
        # Maya returns shortest unique DAG paths, e.g. TreeInst1|TreeShape.
        leaf = name.rsplit("|", 1)[-1]
        paths = self.by_leaf.get(leaf, ())
        if leaf != name:
            return tuple(path for path in paths if path.endswith("|" + name))
        return tuple(paths)

    def _set_members(self, name: str):
        if name not in self._sets:
            try:
                is_set = self.cmds.objectType(name, isAType="objectSet")
            except (RuntimeError, ValueError):
                is_set = False
            if is_set:
                self._sets[name] = self.cmds.sets(name, query=True) or []
            else:
                self._sets[name] = None
        return self._sets[name]

    def members(self, names, candidates: set[str], *, components=None) -> set[str]:
        """Full paths in ``candidates`` reached by sets, transforms, shapes or components."""
        self._load()
        desc = self._descendants(candidates)
        resolved, seen = set(), set()
        pending = [names] if isinstance(names, str) else list(names)
        while pending:
            raw = pending.pop()
            if not raw:
                continue
            name, dot, component = raw.partition(".")
            if components is not None and dot and "[" in component:
                if name in candidates or any(path in candidates for path in self._paths_for(name)):
                    components.add(raw)
            if not name or name in seen:
                continue
            seen.add(name)
            if name in candidates:
                resolved.add(name)
                continue
            paths = self._paths_for(name)
            if paths:
                for path in paths:
                    if path in candidates:
                        resolved.add(path)
                    else:
                        resolved.update(desc.get(path, ()))
                continue
            children = self._set_members(name)
            if children:
                pending.extend(children)
        return resolved


def _maya_link_rules(cmds) -> dict:
    """Read complete pairs from the four sparse lightLinker arrays."""
    names = {"lnk": "link", "ign": "ignore", "slnk": "shadowLink", "sign": "shadowIgnore"}
    light_plugs = {"light", "lightIgnored", "shadowLight", "shadowLightIgnored", "llnk", "lign", "sllk", "slig"}
    rules = {name: [] for name in names.values()}
    for linker in cmds.ls(type="lightLinker") or []:
        connections = cmds.listConnections(linker, source=True, destination=False, plugs=True, fullNodeName=True,
                                           connections=True) or []
        pairs = {}
        for dest, source in zip(connections[::2], connections[1::2]):
            _, _, tail = dest.partition(".")
            element, _, child = tail.partition(".")
            attr = element.split("[", 1)[0]
            relation = names.get(attr, attr)
            if relation in rules:
                side = "light" if child in light_plugs else "object"
                node, _, plug = source.partition(".")
                if side == "object" and plug.startswith("f["):
                    node += "." + plug.split(".", 1)[0]
                pairs.setdefault((relation, element), {})[side] = node
        for (relation, _), endpoints in pairs.items():
            if "light" in endpoints and "object" in endpoints:
                rules[relation].append((endpoints["light"], endpoints["object"]))
    return rules


def _maya_link_modes(cmds) -> tuple[bool, int]:
    options = "defaultArnoldRenderOptions"
    if cmds.objExists(options) and cmds.pluginInfo("mtoa", query=True, loaded=True):
        return (_scene_attr(cmds, options, "lightLinking", 1) == 1,
                _scene_attr(cmds, options, "shadowLinking", 1))
    return True, 2


def _instancer_inputs(cmds, instancer: str) -> list[str]:
    """The instancer's input objects in index order (inputHierarchy, as MayaUSD orders the prototypes).
    `instancer -q -object` returned False for a particle instancer in Maya 2027 (26 Nov 2026)."""
    inputs = []
    for index in sorted(cmds.getAttr(f"{instancer}.inputHierarchy", multiIndices=True) or []):
        found = cmds.listConnections(f"{instancer}.inputHierarchy[{index}]", source=True, destination=False) or []
        if found:
            inputs.append((cmds.ls(found[0], long=True) or found)[0])
    return inputs


def _point_instancer_link_sources(cmds, instancer: str, prim, cache=None) -> dict[str, set[str]]:
    """The Maya source shape of each mesh MayaUSD writes under a Maya instancer's prototypes: prototype i is a
    copy of input object i (`inputHierarchy`), with MayaUSD's paths relative to the source root. In Maya 2027 /
    MtoA 5.6.4 (26 Nov 2026), breaking links on a source shape removed light and shadows from its instances. Each
    shape of a compound source keeps its own links, so the mapping is per mesh, not per prototype."""
    from pxr import Sdf, UsdGeom

    stage = prim.GetStage()
    prototypes = UsdGeom.PointInstancer(prim).GetPrototypesRel().GetTargets()
    if not prototypes:
        return {}
    # cache: source -> (shape, path relative to the source, is a mesh), shared by instancers of one export.
    cache = {} if cache is None else cache
    sources = {}
    for root, source in zip(prototypes, _instancer_inputs(cmds, instancer)):
        if source not in cache:
            source_path = Sdf.Path(_usd_path_of(cmds, source))
            cache[source] = tuple(
                (shape, Sdf.Path(_usd_path_of(cmds, shape)).MakeRelativePath(source_path),
                 cmds.nodeType(shape) == "mesh")
                for shape in cmds.ls(source, dag=True, shapes=True, long=True, noIntermediate=True) or [])
        for shape, relative, is_mesh in cache[source]:
            target = root if relative == Sdf.Path(".") else root.AppendPath(relative)
            exported = stage.GetPrimAtPath(target)
            if exported and (exported.IsA(UsdGeom.Mesh) or not is_mesh):
                sources.setdefault(str(target), set()).add(shape)
    return sources


def _bind_prototype_materials(cmds, stage, prototype_sources) -> list[str]:
    """Bind each Maya-instancer prototype mesh to its source shape's material. MayaUSD copies the source
    under the PointInstancer's Prototypes without material bindings, so Cycles shaded the instances with its
    default surface (26 Nov 2026: particle-instancer spheres 2.06x the ground in Cycles, 1.02x in Arnold,
    which renders them with the source's shader). The source's own exported binding is copied when there is
    one (per-face subsets included); otherwise a single shading group binds its material. A mesh under a
    prototype that maps to no source shape is reported."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    warnings, lookups = [], {}  # one source lookup for all prototypes that copy it
    scope = Sdf.Path("/" + (os.environ.get("MAYAUSD_MATERIALS_SCOPE_NAME") or MATERIALS_SCOPE_NAME))
    roots = set()
    for path, sources in prototype_sources.items():
        prim = stage.GetPrimAtPath(path)
        if not prim:
            continue
        for prefix in prim.GetPath().GetPrefixes():
            owner = stage.GetPrimAtPath(prefix.GetParentPath().GetParentPath()) if prefix.pathElementCount > 2 \
                else None
            if owner and owner.IsA(UsdGeom.PointInstancer):  # /<instancer>/Prototypes/<prototype>
                roots.add(prefix)
        binding = UsdShade.MaterialBindingAPI(prim)
        if not prim.IsA(UsdGeom.Mesh) or binding.GetDirectBindingRel().HasAuthoredTargets() \
                or binding.GetMaterialBindSubsets():
            continue
        warnings.extend(_bind_like_source(cmds, stage, scope, prim, sorted(sources)[0], lookups))
    for root in sorted(roots):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            if prim.IsA(UsdGeom.Mesh) and str(prim.GetPath()) not in prototype_sources:
                warnings.append(f"{prim.GetPath()}: no Maya source shape for this prototype mesh; "
                                "Cycles uses its default surface")
    return warnings


def _bind_like_source(cmds, stage, scope, prototype, source, lookups=None) -> list[str]:
    """Copy the source shape's exported binding (per-face subsets included) onto a prototype mesh, or bind
    its single shading group's material. lookups caches each source's exported prim and shading groups."""
    from pxr import UsdGeom, UsdShade

    import cycles_materials

    lookups = {} if lookups is None else lookups
    if source not in lookups:
        lookups[source] = [stage.GetPrimAtPath(_usd_path_of(cmds, source)), None]
    lookup = lookups[source]
    exported = lookup[0]
    if exported and exported.IsA(UsdGeom.Mesh):
        source_binding = UsdShade.MaterialBindingAPI(exported)
        subsets = source_binding.GetMaterialBindSubsets()
        if subsets:
            target = UsdShade.MaterialBindingAPI.Apply(prototype)
            for subset in subsets:
                material = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding().GetMaterial()
                copy = target.CreateMaterialBindSubset(subset.GetPrim().GetName(),
                                                       subset.GetIndicesAttr().Get(), UsdGeom.Tokens.face)
                if material:
                    UsdShade.MaterialBindingAPI.Apply(copy.GetPrim()).Bind(material)
            return []
        material = source_binding.GetDirectBinding().GetMaterial()
        if material:
            UsdShade.MaterialBindingAPI.Apply(prototype).Bind(material)
            return []
    if lookup[1] is None:
        lookup[1] = sorted(set(cmds.listConnections(f"{source}.instObjGroups", type="shadingEngine") or []))
    groups = lookup[1]
    material = UsdShade.Material(stage.GetPrimAtPath(scope.AppendChild(cycles_materials.material_name(cmds, groups[0])))) \
        if len(groups) == 1 else None
    if material:
        UsdShade.MaterialBindingAPI.Apply(prototype).Bind(material)
        return []
    return [f"{prototype.GetPath()}: could not bind the material of {source} "
            f"({', '.join(groups) or 'no shading group'}); Cycles uses its default surface"]


def _with_prototype_links(linked, shapes, prototype_sources) -> set[str]:
    """A prototype is linked if any of its source shapes is in the effective link set."""
    if not prototype_sources:
        return linked
    return (linked & shapes) | {path for path, sources in prototype_sources.items() if sources & linked}


def _default_rows_cover(rules, relations, lights, targets, index, emissive_meshes=frozenset(), *,
                        empty_covers=False) -> bool:
    """True when every row of these lightLinker relations links defaultLightSet (to any object set, as Maya
    adds a row for each new shading group), there are no ignore rows, every light other than a mesh light is
    in defaultLightSet, and the rows' sets hold every target without components. Every light then keeps every
    target, so the per-light walk is skipped; it gives the same sets. empty_covers: no rows at all also means
    every target (MtoA's shadow rule). Phase 2 had dropped phase 1's fast path: 5,000 meshes x 200 lights cost
    60 ms more per export (26 Nov 2026)."""
    include, ignore = relations
    if rules[ignore] or any(light != "defaultLightSet" for light, _ in rules[include]):
        return False
    if not lights - emissive_meshes <= index.members("defaultLightSet", lights):
        return False
    if not rules[include]:
        return empty_covers
    covered, components = set(), set()
    for group in {group for _, group in rules[include]}:
        covered |= index.members(group, targets, components=components)
    return not components and targets <= covered


def _maya_link_members(lights, targets, index, rules, relations, components):
    """Resolve one pair of lightLinker arrays to Maya DAG paths."""

    def objects_in(names):
        return index.members(names, targets, components=components)

    light_members = {"defaultLightSet": index.members("defaultLightSet", lights)}
    object_members = {}
    includes, ignores = ({light: set() for light in lights} for _ in relations)
    for relation, by_light in zip(relations, (includes, ignores)):
        for light_set, object_set in set(rules[relation]):
            if light_set not in light_members:
                light_members[light_set] = index.members(light_set, lights)
            linked_lights = light_members[light_set]
            if not linked_lights:
                continue
            if object_set not in object_members:
                object_members[object_set] = objects_in(object_set)
            for light in linked_lights:
                by_light[light].update(object_members[object_set])
    return includes, ignores, light_members["defaultLightSet"], objects_in


def _shadow_blockers(cmds, candidates) -> set[str]:
    """Candidates that cast shadows (castsShadows, on when absent). In Maya the plugs are read with OpenMaya:
    cmds took 0.2 s for 5,000 shapes (attributeQuery and getAttr each), and an export read them twice."""
    candidates = list(candidates)
    if getattr(cmds, "__name__", "") != "maya.cmds":
        return {shape for shape in candidates if _scene_attr(cmds, shape, "castsShadows", True)}
    import maya.api.OpenMaya as om2

    result = set()
    for shape in candidates:
        try:
            node = om2.MFnDependencyNode(om2.MSelectionList().add(shape).getDependNode(0))
        except RuntimeError:
            continue
        if not node.hasAttribute("castsShadows") or node.findPlug("castsShadows", False).asBool():
            result.add(shape)
    return result


def link_closure(cmds, lights, shapes, *, enable_shadows: bool = False,
                 emissive_meshes=frozenset(), prototype_sources=None, index=None,
                 warnings=None) -> dict[str, set[str] | frozenset[str]]:
    """Effective Maya receivers and USD prototype paths per light, with optional export diagnostics.

    The enable_shadows keyword is retained for callers of the phase 1 API.
    """
    lights, shapes = set(lights), set(shapes)
    prototype_sources = prototype_sources or {}
    render_targets = shapes | prototype_sources.keys()
    illumination, _ = _maya_link_modes(cmds)
    if not lights or not render_targets or not illumination:
        return dict.fromkeys(lights, frozenset(render_targets))

    candidates = shapes.union(*prototype_sources.values())
    linkable = {shape for shape in candidates if cmds.nodeType(shape) in _MAYA_LINKABLE_SHAPES}
    index = index or _DagIndex(cmds)
    rules = _maya_link_rules(cmds)
    if _default_rows_cover(rules, ("link", "ignore"), lights, linkable, index, emissive_meshes):
        return dict.fromkeys(lights, frozenset(_with_prototype_links(candidates, shapes, prototype_sources)))
    components = set()
    includes, ignores, default_lights, objects_in = _maya_link_members(
        lights, linkable, index, rules, ("link", "ignore"), components)

    closure = {}
    for light in sorted(lights):
        if light in emissive_meshes:
            closure[light] = frozenset(render_targets)
            continue
        linked = includes[light]
        if linked != linkable:
            # A query can only add receivers. Apply the ignore rows after it.
            try:
                queried = cmds.lightlink(query=True, light=light, sets=False, shapes=True,
                                         transforms=False, hierarchy=False) or []
                linked |= objects_in(queried)
            except (RuntimeError, ValueError):
                if not rules["link"] and light in default_lights:
                    linked |= linkable
        linked -= ignores[light]
        if light in default_lights:
            linked |= candidates - linkable
        closure[light] = _with_prototype_links(linked, shapes, prototype_sources)
    if components and warnings is not None:
        warnings.append(f"Component light links were widened to whole shapes ({', '.join(sorted(components))})")
    return closure


def shadow_link_closure(cmds, lights, shapes, *, enable_shadows=True, emissive_meshes=frozenset(),
                        prototype_sources=None, index=None, warnings=None,
                        casting=None, illumination=None) -> dict[str, set[str] | frozenset[str]]:
    """Effective Maya blockers and USD prototype paths per light. casting: the candidates that cast shadows,
    when the caller has read them already (_shadow_blockers). illumination: link_closure's result for the
    same lights, shapes and prototype sources, reused by mode 1 (Follows Light Linking) instead of a second
    walk of the light linker."""
    lights, shapes = set(lights), set(shapes)
    prototype_sources = prototype_sources or {}
    candidates = shapes.union(*prototype_sources.values())
    if not enable_shadows:
        blockers = set()
    else:
        blockers = set(casting) & candidates if casting is not None else _shadow_blockers(cmds, candidates)
    closure = dict.fromkeys(lights, frozenset(_with_prototype_links(blockers, shapes, prototype_sources)))
    _, mode = _maya_link_modes(cmds)
    if not lights or not blockers or mode == 0:
        return closure
    # Every light gets its restriction, whether it casts shadows now or not: the light's own cast-shadow
    # flag turns its shadows off, and the restriction then does not depend on the time (an animated
    # aiCastShadows left the viewport's shadow links stale).
    casting_lights = lights

    index = index or _DagIndex(cmds)
    # The reuse intersects prototype paths: with several sources per prototype (names that collide after
    # sanitizing) one source could be lit and another cast, so those take the walk.
    if mode == 1 and illumination is not None and all(len(s) == 1 for s in prototype_sources.values()):
        blocker_paths = _with_prototype_links(blockers, shapes, prototype_sources)
        shared = {}  # link_closure's fast path gives every light the same set
        result = {}
        for light in lights:
            key = id(illumination[light])
            if key not in shared:
                shared[key] = frozenset(illumination[light] & blocker_paths)
            result[light] = shared[key]
        return result
    if mode == 1:
        receivers = link_closure(cmds, casting_lights, candidates, emissive_meshes=emissive_meshes,
                                 index=index, warnings=warnings)
        for light, linked in receivers.items():
            closure[light] = _with_prototype_links(linked & blockers, shapes, prototype_sources)
        return closure

    linkable = {shape for shape in blockers if cmds.nodeType(shape) in _MAYA_LINKABLE_SHAPES}
    implicit_blockers = blockers - linkable
    # Maya documents the shadow flag for editing only. Read the shadow arrays directly.
    rules = _maya_link_rules(cmds)
    if _default_rows_cover(rules, ("shadowLink", "shadowIgnore"), lights, linkable, index, emissive_meshes,
                           empty_covers=True):
        return closure  # every light keeps every blocker
    components = set()
    includes, ignores, default_lights, _ = _maya_link_members(
        casting_lights, linkable, index, rules, ("shadowLink", "shadowIgnore"), components)
    for light in casting_lights:
        linked = includes[light]
        if light in emissive_meshes or (not rules["shadowLink"] and light in default_lights):
            linked |= linkable
        linked = linked - ignores[light]
        # Shapes Maya cannot link (bare curves) block the lights they are lit by: defaultLightSet's (and mesh
        # lights), as link_closure gives them illumination, so modes 1 and 2 agree for them.
        if light in default_lights or light in emissive_meshes:
            linked |= implicit_blockers
        closure[light] = _with_prototype_links(linked, shapes, prototype_sources)
    if components and warnings is not None:
        warnings.append(f"Component shadow links were widened to whole shapes ({', '.join(sorted(components))})")
    return closure


def _stage_shape_prim(cmds, stage, path: str):
    return stage.GetPrimAtPath(_usd_path_of(cmds, path)) if stage is not None else None


def _has_stage_volume(prim, frame) -> bool:
    if not prim or prim.GetTypeName() != "Volume":
        return False
    from pxr import Usd, UsdVol

    time = Usd.TimeCode.Default() if frame is None else frame
    for target in UsdVol.Volume(prim).GetFieldPaths().values():
        field = UsdVol.OpenVDBAsset(prim.GetStage().GetPrimAtPath(target))
        if field:
            asset = field.GetFilePathAttr().Get(time)
            if asset and asset.path and field.GetFieldNameAttr().Get(time):
                return True
    return False


def _has_stage_volume_shader(prim, group: str, cmds=None) -> bool:
    if not prim:
        return False
    from pxr import UsdShade

    import cycles_materials

    binding = UsdShade.MaterialBindingAPI(prim)
    group = group.lstrip(":")
    group_name = cycles_materials.material_name(cmds, group) if cmds else cycles_materials.usd_name(group)
    is_volume_prim = prim.GetTypeName() == "Volume"
    vol_prefix = f"{group_name}__volume"
    for target in [prim, *(subset.GetPrim() for subset in binding.GetMaterialBindSubsets())]:
        material, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
        if material:
            mat_name = material.GetPrim().GetName()
            matches_group = (
                mat_name == group_name
                or (is_volume_prim and (mat_name == vol_prefix or mat_name.startswith(f"{vol_prefix}_")))
            )
            if matches_group:
                for context in ("cycles", ""):
                    output = material.GetVolumeOutput(context)
                    if output and output.HasConnectedSource():
                        return True
    return False


def _has_stage_procedural(prim) -> bool:
    if not prim:
        return False
    if prim.GetTypeName() in _USD_GEOMETRY:
        return True
    if prim.HasAuthoredReferences() or prim.HasAuthoredPayloads():
        from pxr import Usd

        return any(child.GetTypeName() in _USD_GEOMETRY for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()))
    return False


def _collection_restricts_links(collection) -> bool:
    return bool(collection and (collection.GetIncludeRootAttr().Get() is False
                               or collection.GetIncludesRel().HasAuthoredTargets()
                               or collection.GetExcludesRel().HasAuthoredTargets()
                               or collection.GetMembershipExpressionAttr().HasAuthoredValueOpinion()))


def _stage_link_warnings(stage, enable_shadows: bool, frame) -> list[str]:
    from pxr import Usd, UsdLux

    volumes = []
    has_light_links = False
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        kind = prim.GetTypeName()
        if kind == "Volume":
            volumes.append(str(prim.GetPath()))
        elif not has_light_links:
            if kind in _HDCYCLES_LIGHT_TYPES:
                has_light_links = _collection_restricts_links(UsdLux.LightAPI(prim).GetLightLinkCollectionAPI())
            elif kind == "Mesh" and prim.HasAPI(Usd.CollectionAPI, "lightLink"):
                has_light_links = _collection_restricts_links(Usd.CollectionAPI.Get(prim, "lightLink"))
    if volumes and has_light_links:
        return ["Overlapping volumes use the bottom of the volume stack for Cycles light linking. "
                f"Affected volumes ({', '.join(sorted(volumes))})"]
    return []


def ignored_settings(cmds, node: str) -> list[str]:
    """``attr=value`` for each IGNORED_SETTINGS entry that differs from its default on node."""
    found = []
    for attr, default in IGNORED_SETTINGS.items():
        value = _scene_attr(cmds, node, attr, default)
        same = abs(float(value) - default) < 1e-6 if isinstance(default, float) else value == default
        if not same:
            # Maya float attributes are single precision: 0.2 reads back as 0.20000000298.
            found.append(f"{attr}={round(value, 6) if isinstance(value, float) else value!r}")
    return found


def _warning_mesh_lights(cmds, stage, registered: set[str], fallback_sky: bool) -> tuple[set[str], set[str]]:
    has_arnold = "aiMeshLight" in registered and cmds.ls(type="aiMeshLight")
    if stage is None or not (has_arnold or _scene_paths_with(cmds, "silicaMeshLight")):
        return set(), set()
    specs, _, _ = mesh_light_specs(cmds, fallback_sky)
    arnold, emissive = set(), set()
    for spec in specs:
        path = spec["shape"]
        if spec["kind"] == "emitter":
            arnold.add(path)
        else:
            prim = _stage_shape_prim(cmds, stage, path)
            if prim and prim.GetTypeName() == "Mesh":
                emissive.add(path)
    return arnold, emissive


def _visible_maya_scene_paths(cmds):
    registered = set(cmds.allNodeTypes() or [])
    kinds = [kind for kind in (*_MAYA_SURFACES, "aiVolume", "fluidShape", "instancer", *_PROCEDURAL_TYPES)
             if kind in registered]
    paths = (cmds.ls(type=kinds, dag=True, shapes=True, long=True, allPaths=True, noIntermediate=True) or []) if kinds else []
    locators = {
        path: cmds.listRelatives(path, shapes=True, type="locator", fullPath=True) or [path]
        for path in _scene_paths_with(cmds, "silicaVdbFile") if path.startswith("|")
    }
    visible = set(_visible_scene_paths([*paths, *(child for children in locators.values() for child in children)]))
    visible_locators = {path for path, children in locators.items() if visible.intersection(children)}
    return visible.intersection(paths) | visible_locators, visible_locators, registered


def scene_warnings(cmds, *, stage=None, lights=(), enable_shadows: bool = True, frame=None,
                   fallback_sky: bool = False, scene_paths=None, link_warnings=None,
                   index=None) -> list[str]:
    """Report active Maya features lost at export (aggregated per unsupported kind) and USD linking limitations."""
    import silica_scene_support as scene_support

    index = index if index is not None else _DagIndex(cmds)
    index._load()
    if scene_paths is not None:
        paths, visible_locators, registered = scene_paths
        visible_shapes = None
    else:
        registered = set(cmds.allNodeTypes() or [])
        vdb_locators = {
            path: cmds.listRelatives(path, shapes=True, type="locator", fullPath=True) or [path]
            for path in _scene_paths_with(cmds, "silicaVdbFile") if path.startswith("|")
        }
        vis_input = [*index.shapes, *(child for children in vdb_locators.values() for child in children)]
        visible_set = set(_visible_scene_paths(vis_input))
        visible_locators = {path for path, children in vdb_locators.items() if visible_set.intersection(children)}
        visible_shapes = sorted(visible_set.intersection(index.shapes))
        paths = set(visible_shapes) | visible_locators

    inventory = scene_support.scene_support_inventory(
        cmds,
        stage=stage,
        frame=frame,
        all_shapes=list(index.shapes),
        visible_shapes=visible_shapes,
        visible_locators=visible_locators,
        index=index,
        registered=registered,
    )
    warnings = list(inventory["warnings"])

    shapes = set()
    for path in paths:
        kind = cmds.nodeType(path)
        prim = _stage_shape_prim(cmds, stage, path)
        if (prim and prim.GetTypeName() in _USD_GEOMETRY) or (stage is None and kind in _MAYA_SURFACES):
            shapes.add(path)

    if link_warnings is None:
        link_warnings = []
        if shapes:
            arnold_mesh_lights, emissive_meshes = _warning_mesh_lights(cmds, stage, registered, fallback_sky)
            link_closure(cmds, set(lights) | arnold_mesh_lights | emissive_meshes, shapes,
                         emissive_meshes=emissive_meshes,
                         index=index, warnings=link_warnings)
    warnings.extend(link_warnings)
    if stage is not None:
        warnings.extend(_stage_link_warnings(stage, enable_shadows, frame))
    return sorted(set(warnings))


def _proxies_with_unsaved_edits(cmds) -> list[str]:
    """USD proxy shapes whose stage has a layer (root, sublayer, reference or payload) with edits
    not saved to disk, or an in-memory root layer. A proxy that cannot be queried is skipped:
    this only feeds a warning."""
    if not cmds.pluginInfo("mayaUsdPlugin", q=True, loaded=True):
        return []
    try:
        import mayaUsd.ufe
    except ImportError:
        return []
    found = []
    for proxy in cmds.ls(type="mayaUsdProxyShape", long=True) or []:
        try:
            stage = mayaUsd.ufe.getStage(proxy)
            if stage is None:
                continue
            session = stage.GetSessionLayer()
            layers = [layer for layer in stage.GetUsedLayers() if layer != session]
            if stage.GetRootLayer().anonymous or any(layer.dirty for layer in layers):
                found.append(proxy)
        except Exception:
            continue
    return found


_PRINTED: set = set()


def print_warnings(warnings: dict, once: bool = False) -> None:
    """Print warnings to the Script Editor; once: skip the ones this Maya session already printed
    (Auto-IPR prepares a job on every edit)."""
    for where, items in warnings.items():
        for item in items:
            if once and (where, item) in _PRINTED:
                continue
            _PRINTED.add((where, item))
            print(f"[Moldavite] Cycles: {where}: {item}")


# ---------------------------------------------------------------------------
# Stage export (needs maya.cmds and pxr)
# ---------------------------------------------------------------------------

def _mayausd_exports_child_type(type_name: str) -> bool:
    # MayaUSD 0.38's primless writer and Moldavite's excludeExportTypes=["Lights"].
    return type_name != "PxrMeshLight" and "Light" not in type_name


def _mayausd_merges_dag(om2, dag) -> bool:
    if dag.hasFn(om2.MFn.kTransform) or dag.length() < 2:
        return False
    parent = om2.MDagPath(dag)
    parent.pop()
    if not parent.hasFn(om2.MFn.kTransform):
        return False
    count = parent.childCount()
    if count == 1:
        return dag.hasFn(om2.MFn.kShape) and not om2.MFnDagNode(dag).isIntermediateObject
    if parent.numberOfShapesDirectlyBelow() != 1:
        return False

    children = [parent.child(i) for i in range(count)]
    children = [child for child in children if not om2.MFnDagNode(child).isIntermediateObject]
    if sum(child.hasFn(om2.MFn.kShape) for child in children) != 1:
        return False
    traversed = 0
    for child in children:
        node = om2.MFnDependencyNode(child)
        if node.isDefaultNode or not node.canBeWritten():
            continue
        child_dag = om2.MDagPath(parent)
        child_dag.push(child)
        try:
            child_dag.extendToShape()
        except (RuntimeError, TypeError):
            # A shape, an empty transform or a transform with several shapes keeps its path.
            pass
        if _mayausd_exports_child_type(om2.MFnDependencyNode(child_dag.node()).typeName):
            traversed += 1
            if traversed > 1:
                return False
    return True


def _mayausd_merges_cmds(cmds, node: str) -> bool:
    """Model the child queries for tests that use fake cmds without OpenMaya."""
    parent = node.rpartition("|")[0]
    if not parent or cmds.objectType(node, isAType="transform") or not cmds.objectType(parent, isAType="transform"):
        return False
    shapes = cmds.listRelatives(parent, shapes=True, noIntermediate=True, fullPath=True) or []
    if len(shapes) != 1:
        return False
    children = cmds.listRelatives(parent, children=True, fullPath=True) or []
    if len(children) == 1:
        return True
    default_nodes = set(cmds.ls(defaultNodes=True, long=True) or [])
    traversed = 0
    for child in children:
        if child in default_nodes or _scene_attr(cmds, child, "intermediateObject", False):
            continue
        shapes = cmds.listRelatives(child, shapes=True, noIntermediate=True, fullPath=True) or []
        if _mayausd_exports_child_type(cmds.nodeType(shapes[0] if len(shapes) == 1 else child)):
            traversed += 1
            if traversed > 1:
                return False
    return True


def _usd_path_of(cmds, node: str) -> str:
    """Merge a transform's sole non-intermediate shape if at most one child is traversable.

    MayaUSD 0.38 IsMergedTransform / isShape with Moldavite's export options, probed 26 Nov 2026.
    """
    long_name = node if node.startswith("|") else (cmds.ls(node, long=True) or [node])[0]
    if getattr(cmds, "__name__", "") == "maya.cmds":
        import maya.api.OpenMaya as om2

        try:
            dag = om2.MSelectionList().add(long_name).getDagPath(0)
        except (RuntimeError, TypeError):
            merged = False
        else:
            merged = _mayausd_merges_dag(om2, dag)
    else:
        merged = _mayausd_merges_cmds(cmds, long_name)
    if merged:
        long_name = long_name.rsplit("|", 1)[0]
    return "/" + long_name.lstrip("|").replace("|", "/").replace(":", "_")


def light_link_overflow_warning(by_light, receivers) -> str | None:
    """The receiver-overflow warning, or None. Objects no restricted light illuminates share set 0 with the
    overflow (the phase 1 limit kept on purpose), so they are named as relit too."""
    overflow = _light_link_overflow(by_light)
    if not overflow:
        return None
    lit = set().union(*by_light.values())
    relit = sorted(str(path) for path in receivers if path not in lit)
    text = (f"Cycles light linking exceeds {_LIGHT_LINK_RECEIVER_LIMIT} receiver sets. "
            f"All lights illuminate: {', '.join(overflow)}")
    if relit:
        text += f". Objects no restricted light illuminates are lit by every light too: {', '.join(relit)}"
    return text


def _light_link_overflow(targets_by_light, *, blockers=None) -> list[str]:
    """Rank combinations by USD path count and then by the first path in each group."""
    lights_by_target = {} if blockers is None else {path: set() for path in blockers}
    for light, targets in targets_by_light.items():
        for path in targets:
            lights_by_target.setdefault(path, set()).add(light)
    groups = {}
    for path, lights in lights_by_target.items():
        # Receiver set 0 is the empty combination. Shadow set 0 is the combination
        # kept by every light, including the overflow fallback.
        if blockers is not None and len(lights) == len(targets_by_light):
            continue
        groups.setdefault(frozenset(lights), []).append(str(path))
    ordered = sorted((sorted(paths) for paths in groups.values()), key=lambda paths: (-len(paths), paths[0]))
    return [path for paths in ordered[_LIGHT_LINK_RECEIVER_LIMIT:] for path in paths]


def _casts_shadow_now(prim) -> bool:
    """A UsdLux light with inputs:shadow:enable off casts no shadow in hdCycles; mesh emitters always do."""
    from pxr import UsdLux

    if prim and prim.HasAPI(UsdLux.ShadowAPI):
        value = UsdLux.ShadowAPI(prim).GetShadowEnableAttr().Get()
        return value is None or bool(value)
    return True


def author_light_collections(cmds, stage, closure, emitters, shapes, *, prototype_sources=None,
                             shadow_closure=None, warnings=None, casting=None) -> None:
    """Write restricted illumination and shadow collections on lights and emitter meshes. casting: the
    candidates that cast shadows, when the caller has read them already (_shadow_blockers)."""
    from pxr import Sdf, Usd, UsdLux

    prototype_sources = prototype_sources or {}
    candidates = shapes | prototype_sources.keys()
    blockers = set()
    if shadow_closure:
        sources = shapes.union(*prototype_sources.values())
        casting_shapes = set(casting) & sources if casting is not None else _shadow_blockers(cmds, sources)
        blockers = _with_prototype_links(casting_shapes, shapes, prototype_sources)
    light_restrictions = [light for light in emitters if closure[light] != candidates]
    shadow_restrictions = [light for light in emitters if shadow_closure and shadow_closure[light] != blockers]
    if not light_restrictions and not shadow_restrictions:
        return

    paths = {shape: Sdf.Path(_usd_path_of(cmds, shape)) for shape in shapes}
    paths.update((path, Sdf.Path(path)) for path in prototype_sources)
    geometry, instancers = set(), set()
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        kind = prim.GetTypeName()
        if kind in _USD_GEOMETRY:
            geometry.add(prim.GetPath())
        elif kind == "PointInstancer":
            instancers.add(prim.GetPath())
    # Maya instancers link by prototype. Other USD instancers keep their root as the target.
    prototypes = {paths[path] for path in prototype_sources}
    maya_instancers = {parent for path in prototypes for parent in path.GetPrefixes() if parent in instancers}
    mapped = set(paths.values())
    all_targets = (instancers - maya_instancers) | prototypes | {
        path for path in geometry if path in mapped or not any(p in instancers for p in path.GetPrefixes())
    }
    # A compound prototype can put its renderable geometry below an Xform.
    prototype_children = {}
    for path in geometry - all_targets:
        for prototype in prototypes.intersection(path.GetPrefixes()):
            prototype_children.setdefault(prototype, set()).add(path)
    blocker_paths = {paths[shape] for shape in blockers} & all_targets

    for name, restrictions, links in (("lightLink", light_restrictions, closure),
                                      ("shadowLink", shadow_restrictions, shadow_closure)):
        by_light = {}
        for light in restrictions:
            included = {paths[shape] for shape in links[light]} & all_targets
            if name == "shadowLink":
                # Maya shadow rows only exclude known blockers. Retain other USD geometry.
                included |= all_targets - blocker_paths
            excluded = all_targets - included
            if not excluded:
                continue
            # Root-based exclusions remove subtrees. Use explicit includes if a child must stay.
            # An excluded Maya-instancer prototype needs explicit includes: with a root-based collection the
            # instancer itself would be in it, and hdCycles adds the instancer's categories to every instance.
            use_excludes = (len(excluded) < len(included) and not excluded & prototypes
                            and not any(p in excluded for child in included for p in child.GetPrefixes()))
            path = emitters[light]
            prim = stage.GetPrimAtPath(path)
            if prim.GetTypeName() in _HDCYCLES_LIGHT_TYPES:
                api = UsdLux.LightAPI(prim)
                collection = (api.GetLightLinkCollectionAPI() if name == "lightLink"
                              else api.GetShadowLinkCollectionAPI())
            else:
                collection = Usd.CollectionAPI.Apply(prim, name)
            collection.CreateIncludeRootAttr(use_excludes)
            if use_excludes:
                collection.CreateExcludesRel().SetTargets(sorted(excluded))
            else:
                collection.CreateExpansionRuleAttr(Usd.Tokens.explicitOnly)
                targets = included.union(*(prototype_children[path] for path in included & prototype_children.keys()))
                collection.CreateIncludesRel().SetTargets(sorted(targets))
            by_light[path] = included if name == "lightLink" else included & blocker_paths

        if warnings is None or not by_light:
            continue
        if name == "lightLink":
            warning = light_link_overflow_warning(by_light, all_targets)
            if warning:
                warnings.append(warning)
        else:
            # hdCycles drops the shadow collection of a light that casts no shadow now (light.cpp castsShadow):
            # such a light forms no blocker set.
            casters = {path: paths for path, paths in by_light.items() if _casts_shadow_now(stage.GetPrimAtPath(path))}
            overflow = _light_link_overflow(casters, blockers=blocker_paths) if casters else []
            if overflow:
                warnings.append(f"Cycles shadow linking exceeds {_LIGHT_LINK_RECEIVER_LIMIT} blocker sets. "
                                f"Blockers cast shadows from all lights: {', '.join(overflow)}")


def _set_static(attr, value) -> None:
    """Author value for the whole frame: with motion blur MayaUSD writes time samples (a frame
    range), and a time sample wins over a default, so Moldavite's own values clear them first."""
    if attr.GetNumTimeSamples():
        attr.Clear()
    attr.Set(value)


def _hide_unrendered(cmds, stage) -> int:
    """Hide exported nodes outside
    the active render layer, templated and LOD-hidden nodes (maya_scene.is_dag_visible).
    Returns how many prims were hidden."""
    import maya.api.OpenMaya as om2
    from pxr import UsdGeom

    import maya_scene

    def _permanently_hidden(dag: om2.MDagPath) -> bool:
        cur = om2.MDagPath(dag)
        in_layer = members is None
        while cur.length() > 0:
            if not in_layer and cur.fullPathName() in members:
                in_layer = True
            fn = om2.MFnDagNode(cur.node())
            if fn.isIntermediateObject:
                return True
            if fn.hasAttribute("lodVisibility") and not fn.findPlug("lodVisibility", False).asBool():
                return True
            if fn.hasAttribute("template") and fn.findPlug("template", False).asBool():
                return True
            if maya_scene.hidden_by_draw_override(fn):
                return True
            cur.pop()
        return not in_layer

    members = maya_scene.get_active_render_layer_members()
    hidden = 0
    for shape in cmds.ls(type=("mesh", "nurbsCurve"), long=True, allPaths=True, noIntermediate=True) or []:
        prim = stage.GetPrimAtPath(_usd_path_of(cmds, shape))
        if not prim or not prim.IsA(UsdGeom.Imageable):
            continue
        selection = om2.MSelectionList()
        selection.add(shape)
        dag = selection.getDagPath(0)
        if not maya_scene.is_dag_visible(dag, members):
            imageable = UsdGeom.Imageable(prim)
            vis_attr = imageable.GetVisibilityAttr()
            ts = vis_attr.GetTimeSamples() if vis_attr else ()
            if len(ts) > 1 and len({vis_attr.Get(t) for t in ts}) > 1 and not _permanently_hidden(dag):
                continue
            _set_static(imageable.CreateVisibilityAttr(), UsdGeom.Tokens.invisible)
            hidden += 1
    return hidden


def _mesh_instance(shape: str):
    import maya.api.OpenMaya as om2

    selection = om2.MSelectionList()
    selection.add(shape)
    dag = selection.getDagPath(0)
    return om2.MFnMesh(dag), dag.instanceNumber()


def _face_shaders(shape: str) -> list[str]:
    """The shaders on a mesh instance's faces (lambert1 when
    the instance has no shading group)."""
    import maya_scene

    try:
        mesh, instance = _mesh_instance(shape)
        groups, _faces = mesh.getConnectedShaders(instance)
    except RuntimeError:
        groups = []
    return [maya_scene.sg_to_shader(group) for group in groups] or ["lambert1"]


def _polygon_keys(counts, indices):
    """Identify a polygon by its Maya vertex IDs independently of winding and corner order."""
    start = 0
    for count in counts:
        yield tuple(sorted(indices[start:start + count]))
        start += count


def _usd_face_assignments(mesh, maya_faces, maya_topology, usd_topology):
    """Return Maya shading group indices in USD face order, or None if the match is ambiguous."""
    if maya_topology == usd_topology:
        return maya_faces
    maya_counts, maya_indices = maya_topology
    usd_counts, usd_indices = usd_topology
    if sum(usd_counts) != len(usd_indices):
        return None

    by_polygon = {}
    for key, group in zip(_polygon_keys(maya_counts, maya_indices), maya_faces):
        if by_polygon.setdefault(key, group) != group:
            by_polygon[key] = None
    usd_keys = list(_polygon_keys(usd_counts, usd_indices))
    if any(len(key) == 3 and key not in by_polygon for key in usd_keys):
        # MayaUSD normally exports polygons. If an extractor split them before writing USD,
        # match only triangles Maya identifies with a source polygon.
        try:
            triangle_counts, triangle_indices = mesh.getTriangles()
        except RuntimeError:
            return None
        triangle_groups = (group for group, count in zip(maya_faces, triangle_counts) for _ in range(count))
        for key, group in zip(_polygon_keys([3] * sum(triangle_counts), list(triangle_indices)), triangle_groups):
            if by_polygon.setdefault(key, group) != group:
                by_polygon[key] = None
    result = [by_polygon.get(key) for key in usd_keys]
    return None if any(group is None for group in result) else result


def _velocity_vertex_values(values, interpolation: str, indices, count: int):
    """Flatten an exported velocity color set to one vector per mesh point, if unambiguous."""
    if interpolation == "constant":
        return [values[0]] * count if len(values) == 1 and count > 0 else None
    if interpolation in ("vertex", "varying"):
        return list(values) if len(values) == count else None
    if interpolation != "faceVarying" or len(values) != len(indices):
        return None
    result = [None] * count
    for index, value in zip(indices, values):
        if index < 0 or index >= count:
            return None
        if result[index] is not None and result[index] != value:
            return None
        result[index] = value
    return result if all(value is not None for value in result) else None


def _author_mesh_velocities(cmds, stage, fps: float, time=None) -> list[str]:
    """Copy MayaUSD's exported velocity color set to the PointBased velocities attribute."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    warnings = []
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        prim = _stage_shape_prim(cmds, stage, shape)
        if not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        authored = mesh.GetVelocitiesAttr()
        if authored and authored.HasAuthoredValue():
            continue
        api = UsdGeom.PrimvarsAPI(prim)
        for name in ("velocityPV", "v", "vel"):
            source = api.GetPrimvar(name)
            if not source:
                continue
            values = source.ComputeFlattened(time) if time is not None else source.ComputeFlattened()
            points = mesh.GetPointsAttr().Get(time) if time is not None else mesh.GetPointsAttr().Get()
            if not values or not points:
                continue
            indices = mesh.GetFaceVertexIndicesAttr().Get(time) if time is not None else mesh.GetFaceVertexIndicesAttr().Get()
            velocities = _velocity_vertex_values(values, str(source.GetInterpolation()),
                                                  indices or [], len(points))
            if velocities is None:
                warnings.append(f"{shape}: {name} is not one velocity per mesh point")
                continue
            mesh.CreateVelocitiesAttr().Set(Vt.Vec3fArray(
                [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in velocities]))
            api.CreatePrimvar(MOTION_FPS_PRIMVAR, Sdf.ValueTypeNames.Float,
                              UsdGeom.Tokens.constant).Set(fps)
            break
    return warnings


def _author_mesh_material_bindings(cmds, stage, materials: dict, time=None) -> list[str]:
    """Repair MayaUSD's per-face bindings and give sampled mesh topology a default value."""
    import maya.api.OpenMaya as om2
    from pxr import Sdf, Usd, UsdGeom, UsdShade

    import cycles_materials

    warnings = []
    scope = Sdf.Path("/" + (os.environ.get("MAYAUSD_MATERIALS_SCOPE_NAME") or MATERIALS_SCOPE_NAME))
    default = Usd.TimeCode.Default()
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        prim = stage.GetPrimAtPath(_usd_path_of(cmds, shape))
        if not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        topology = (mesh.GetFaceVertexCountsAttr(), mesh.GetFaceVertexIndicesAttr())
        for attr in (*topology, mesh.GetHoleIndicesAttr()):
            if attr.GetNumTimeSamples() and attr.GetResolveInfo(default).GetSource() != Usd.ResolveInfoSourceDefault:
                value = attr.Get(time if time is not None else Usd.TimeCode.EarliestTime())
                if value is not None:
                    attr.Set(value)
        try:
            fn, instance = _mesh_instance(shape)
            groups, faces = fn.getConnectedShaders(instance)
        except RuntimeError as exc:
            warnings.append(f"{shape}: could not read Maya's face materials ({exc})")
            continue
        if len(groups) <= 1:
            continue
        faces = list(faces)
        assigned = {index for index in faces if 0 <= index < len(groups)}
        if len(assigned) <= 1:
            continue

        # MayaUSD writes the evaluated shape for skinned meshes. Compare connectivity
        # before applying Maya polygon IDs to USD (which also indexes polygons).
        try:
            maya_topology = tuple(list(values) for values in fn.getVertices())
        except RuntimeError as exc:
            warnings.append(f"{shape}: could not read Maya's polygon topology ({exc})")
            continue
        times = [default, *(Usd.TimeCode(t) for t in sorted({t for attr in topology for t in attr.GetTimeSamples()}))]
        face_sets = []
        for sample in times:
            usd_topology = tuple(list(attr.Get(sample) or []) for attr in topology)
            assignments = (_usd_face_assignments(fn, faces, maya_topology, usd_topology)
                           if len(maya_topology[0]) == len(faces) and usd_topology[0] else None)
            if assignments is None:
                warnings.append(f"{shape}: could not match USD faces to Maya polygons at {sample}; "
                                "kept MayaUSD's material bindings")
                break
            at_sample = {index: [] for index in assigned}
            for face, index in enumerate(assignments):
                if index in at_sample:
                    at_sample[index].append(face)
            face_sets.append(at_sample)
        if len(face_sets) != len(times):
            continue

        binding = UsdShade.MaterialBindingAPI.Apply(prim)
        previous = binding.GetMaterialBindSubsets()
        targets = {}
        for index in sorted(assigned):
            group = om2.MFnDependencyNode(groups[index]).name()
            name = cycles_materials.material_name(cmds, group)
            path = scope.AppendChild(name)
            material = UsdShade.Material.Get(stage, path)
            if not material and name in materials and not stage.GetPrimAtPath(path):
                # MayaUSD can skip the material along with its component assignment.
                if not stage.GetPrimAtPath(scope):
                    UsdGeom.Scope.Define(stage, scope)
                material = UsdShade.Material.Define(stage, path)
            if not material:
                # MayaUSD sometimes names an existing Preview Surface after its shader.
                for subset in previous:
                    members = list(subset.GetIndicesAttr().Get() or [])
                    if members and members == face_sets[0][index]:
                        material = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding().GetMaterial()
                        if material:
                            break
            if material:
                targets[index] = material
            elif any(sample[index] for sample in face_sets):
                warnings.append(f"{shape}: {group} has no USD material for its faces")
        if not targets:
            continue
        for subset in previous:
            stage.RemovePrim(subset.GetPath())
        binding.UnbindDirectBinding()
        covered = len(targets) == len(assigned) and all(0 <= index < len(groups) for index in faces)
        binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition if covered else UsdGeom.Tokens.nonOverlapping)
        for index, material in targets.items():
            name = f"material_{index}"
            while prim.GetChild(name):
                name += "_"
            indices = [sample[index] for sample in face_sets]
            subset = binding.CreateMaterialBindSubset(name, indices[0])
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            if any(members != indices[0] for members in indices[1:]):
                for sample, members in zip(times[1:], indices[1:]):
                    subset.GetIndicesAttr().Set(members, sample)
    return warnings


def _set_primvars(prim, primvars: dict) -> bool:
    """Author constant bool primvars on a prim; returns whether there were any."""
    from pxr import Sdf, UsdGeom

    api = UsdGeom.PrimvarsAPI(prim)
    for name, value in primvars.items():
        api.CreatePrimvar(name, Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(bool(value))
    return bool(primvars)


def _author_object_flags(cmds, stage, *, enable_shadows: bool = True, clay: bool = False,
                         prototype_sources=None) -> tuple[int, list[str]]:
    """Ray visibility, shadow catcher and holdout as primvars silica-cycles-render applies to the
    Cycles objects (object_primvars): on every exported mesh prim (each DAG instance is its own
    prim, so instances follow their shape's render stats), and
    with the Render Settings shadow switch off a "no shadow rays" on every other geometry prim
    too (curves, USD proxy contents), so nothing casts a shadow. Point-instancer prototypes
    also get that flag when their source shapes have castsShadows off. Mesh lights are left alone: their
    emission material decides how rays see them, and Cycles no longer uses an object as a light
    once it is hidden from diffuse, glossy and transmission rays. Returns (how many prims got
    primvars, warnings)."""
    from pxr import UsdGeom

    import maya_scene

    count, warnings, handled = 0, [], set()
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        transform = shape.rsplit("|", 1)[0]
        path = _usd_path_of(cmds, shape)
        handled.add(path)
        if maya_scene.is_mesh_light(shape, transform):
            continue
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        shaders = _face_shaders(shape)
        catchers = [maya_scene.is_shadow_catcher_shader(shader) for shader in shaders]
        holdout_fn = getattr(maya_scene, "is_holdout_shader", None)
        shader_holdout = (bool(shaders) and holdout_fn is not None
                          and all(holdout_fn(shader) for shader in shaders))
        primvars, warning = object_primvars(maya_scene.render_stats(shape), enable_shadows=enable_shadows,
                                            catchers=catchers,
                                            holdout=maya_scene.is_holdout(shape, transform) or shader_holdout,
                                            clay=clay)
        if warning:
            warnings.append(f"{shape}: {warning}")
        count += _set_primvars(prim, primvars)
    if hasattr(cmds, "allNodeTypes"):
        vol_types = [t for t in ("aiVolume", "fluidShape") if t in set(cmds.allNodeTypes() or ())]
        for shape in (cmds.ls(type=vol_types, long=True, allPaths=True, noIntermediate=True) or []) if vol_types else ():
            transform = shape.rsplit("|", 1)[0]
            path = _usd_path_of(cmds, shape)
            prim = stage.GetPrimAtPath(path)
            if not prim or prim.GetTypeName() != "Volume":
                continue
            handled.add(path)
            primvars, warning = object_primvars(maya_scene.render_stats(shape), enable_shadows=enable_shadows,
                                                catchers=(), holdout=maya_scene.is_holdout(shape, transform),
                                                clay=clay)
            if warning:
                warnings.append(f"{shape}: {warning}")
            count += _set_primvars(prim, primvars)
    no_shadow = {VISIBILITY_PRIMVAR.format("shadow"): False}
    if not enable_shadows:
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Gprim) and prim.GetPath().pathString not in handled:
                count += _set_primvars(prim, no_shadow)
    elif prototype_sources:
        from pxr import Usd

        for path, sources in prototype_sources.items():
            prototype = stage.GetPrimAtPath(path)
            if prototype and not _shadow_blockers(cmds, sources):
                for prim in Usd.PrimRange(prototype):
                    if prim.IsA(UsdGeom.Gprim):
                        count += _set_primvars(prim, no_shadow)
    return count, warnings


def mesh_subdivision(cmds, shape: str, displaced: bool) -> tuple[str, int, str]:
    """(USD scheme name, level, what decided it) of a mesh shape by the final frame's rules: MtoA's
    subdivision (arnold_subdivision) as Arnold renders it; else a displaced mesh at displaced_level,
    bilinear unless the smooth mesh preview is on; else the smooth mesh preview (subdivision_level,
    Catmull-Clark). Level 0: a polygon mesh. (The Cycles viewport's displaced meshes follow it too.)"""
    level = subdivision_level(cmds.getAttr(f"{shape}.displaySmoothMesh"), cmds.getAttr(f"{shape}.smoothLevel"))
    arnold = arnold_subdivision(cmds, shape)
    if arnold:
        return arnold[0], arnold[1], "Arnold's subdivision"
    if displaced:
        if level:
            return "catmullClark", displaced_level(level), "the smooth mesh preview"
        return "bilinear", displaced_level(level), "displacement subdivision"
    return "catmullClark", level, "the smooth mesh preview"


def usd_creases(edge_pairs, edge_sharpnesses, vertex_ids, vertex_sharpnesses
                ) -> tuple[list[int], list[int], list[float], list[int], list[float]]:
    """Convert Maya edge/vertex crease pairs and OpenSubdiv sharpnesses into the five USD arrays:
    (creaseIndices, creaseLengths, creaseSharpnesses, cornerIndices, cornerSharpnesses).
    Entries with non-positive or NaN sharpness are dropped; positive values stay unchanged."""
    crease_indices: list[int] = []
    crease_lengths: list[int] = []
    crease_sharpnesses: list[float] = []
    for (v0, v1), sharpness in zip(edge_pairs, edge_sharpnesses):
        value = float(sharpness)
        if not (value > 0.0):
            continue
        crease_indices.extend((int(v0), int(v1)))
        crease_lengths.append(2)
        crease_sharpnesses.append(value)
    corner_indices: list[int] = []
    corner_sharpnesses: list[float] = []
    for vertex_id, sharpness in zip(vertex_ids, vertex_sharpnesses):
        value = float(sharpness)
        if not (value > 0.0):
            continue
        corner_indices.append(int(vertex_id))
        corner_sharpnesses.append(value)
    return crease_indices, crease_lengths, crease_sharpnesses, corner_indices, corner_sharpnesses


def mesh_creases(shape: str) -> tuple[list[int], list[int], list[float], list[int], list[float]]:
    """Read a Maya mesh shape's edge and vertex creases as USD OpenSubdiv crease arrays."""
    try:
        import maya.api.OpenMaya as om2
    except ImportError:
        return [], [], [], [], []
    selection = om2.MSelectionList()
    selection.add(shape)
    fn = om2.MFnMesh(selection.getDagPath(0))
    try:
        edge_ids, edge_values = fn.getCreaseEdges()
    except RuntimeError:
        edge_ids, edge_values = (), ()
    edge_pairs = [fn.getEdgeVertices(int(edge_id)) for edge_id in edge_ids]
    try:
        vertex_ids, vertex_values = fn.getCreaseVertices()
    except RuntimeError:
        vertex_ids, vertex_values = (), ()
    return usd_creases(edge_pairs, edge_values, vertex_ids, vertex_values)


# OpenSubdiv's infinite sharpness.
INFINITE_CREASE = 10.0


def uniform_level_sharpness(sharpnesses, level: int) -> list[float]:
    """Sharpness as Arnold renders it at a uniform subdivision level. A crease sharper than the level stays
    sharp through every refinement step, so Arnold renders it fully sharp, while Cycles' limit patches keep
    softening it. Measured with kick (verify_cycles_creases): sharpness 2 and 4 at level 1 and 4 at levels 2
    and 3 match Arnold only as infinitely sharp; sharpness equal to the level (1 at level 1, 2 at level 2)
    matches as it is."""
    return [INFINITE_CREASE if level and value > level else value for value in sharpnesses]


def author_creases(mesh, creases, *, clear_empty: bool = False, level: int = 0) -> None:
    """Author static OpenSubdiv edge and vertex crease attributes on a UsdGeom.Mesh. With level, sharpness above
    it is written infinite (uniform_level_sharpness)."""
    crease_indices, crease_lengths, crease_sharpnesses, corner_indices, corner_sharpnesses = creases
    crease_sharpnesses = uniform_level_sharpness(crease_sharpnesses, level)
    corner_sharpnesses = uniform_level_sharpness(corner_sharpnesses, level)
    if not crease_lengths and not corner_indices:
        if clear_empty:
            prim = mesh.GetPrim()
            for name in ("creaseIndices", "creaseLengths", "creaseSharpnesses",
                         "cornerIndices", "cornerSharpnesses"):
                prim.RemoveProperty(name)
        return
    from pxr import Vt

    if crease_lengths:
        _set_static(mesh.CreateCreaseIndicesAttr(), Vt.IntArray(crease_indices))
        _set_static(mesh.CreateCreaseLengthsAttr(), Vt.IntArray(crease_lengths))
        _set_static(mesh.CreateCreaseSharpnessesAttr(), Vt.FloatArray(crease_sharpnesses))
    elif clear_empty:
        prim = mesh.GetPrim()
        for name in ("creaseIndices", "creaseLengths", "creaseSharpnesses"):
            prim.RemoveProperty(name)
    if corner_indices:
        _set_static(mesh.CreateCornerIndicesAttr(), Vt.IntArray(corner_indices))
        _set_static(mesh.CreateCornerSharpnessesAttr(), Vt.FloatArray(corner_sharpnesses))
    elif clear_empty:
        prim = mesh.GetPrim()
        for name in ("cornerIndices", "cornerSharpnesses"):
            prim.RemoveProperty(name)


def _author_subdivision(cmds, stage, time=None, displaced=frozenset()) -> tuple[int, list[str]]:
    """MayaUSD writes every mesh as a polygon mesh with Maya's per face-vertex normals
    (defaultMeshScheme none), so hard edges stay hard. A mesh with the smooth mesh preview on
    (and no MtoA subdivision or displacement) becomes a Catmull-Clark mesh without normals,
    with cycles:subdivision:level = subdivision_level, cycles:subdivision:uniform = 1 (so
    hdCycles refines it uniformly to Maya's level-N OpenSubdiv cage, as MtoA exports it),
    Maya's boundary/UV interpolation rules (osdVertBoundary / osdFvarBoundary) and Maya's edge
    and vertex creases authored in OpenSubdiv sharpness. A mesh with a displaced material
    (displaced: shape UUIDs, displaced_shapes) is subdivided at displaced_level with Cycles'
    limit patches (no uniform primvar), bilinearly unless it has the smooth mesh preview on.
    MtoA's subdivision on a shape (aiSubdivType / aiSubdivIterations, arnold_subdivision)
    replaces these rules and uses Cycles' limit patches (no uniform primvar) with
    aiSubdivUvSmoothing mapped to faceVaryingLinearInterpolation, as Arnold renders it. Holes
    (polyHole / holeIndices) are preserved natively by Cycles and hdCycles subdivision.
    Returns (how many meshes are subdivided, warnings). time: the render frame on a sampled stage."""
    from pxr import Sdf, UsdGeom

    count, warnings, noted = 0, [], set()
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        arnold = arnold_subdivision(cmds, shape)
        uuid = (cmds.ls(shape, uuid=True) or [shape])[0] if (displaced or arnold) else None
        is_displaced = uuid in displaced
        scheme_name, level, _source = mesh_subdivision(cmds, shape, is_displaced)
        scheme = getattr(UsdGeom.Tokens, scheme_name)
        if arnold and uuid not in noted:
            noted.add(uuid)  # once per mesh node, not per instance path
            warnings.extend(arnold_subdivision_warnings(cmds, shape, level))
        if not level:
            continue
        prim = stage.GetPrimAtPath(_usd_path_of(cmds, shape))
        if not prim or not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        _set_static(mesh.CreateSubdivisionSchemeAttr(), scheme)
        for name in ("normals", "primvars:normals", "primvars:normals:indices"):
            prim.RemoveProperty(name)
        api = UsdGeom.PrimvarsAPI(prim)
        api.CreatePrimvar(SUBDIVISION_LEVEL_PRIMVAR, Sdf.ValueTypeNames.Int,
                          UsdGeom.Tokens.constant).Set(level)
        if not arnold and not is_displaced:
            api.CreatePrimvar(SUBDIVISION_UNIFORM_PRIMVAR, Sdf.ValueTypeNames.Int,
                              UsdGeom.Tokens.constant).Set(1)
        if scheme_name == "catmullClark":
            boundary = subdivision_boundary_rule(cmds, shape, arnold=bool(arnold))
            fvar = subdivision_fvar_rule(cmds, shape, arnold=bool(arnold))
            _set_static(mesh.CreateInterpolateBoundaryAttr(), getattr(UsdGeom.Tokens, boundary))
            _set_static(mesh.CreateFaceVaryingLinearInterpolationAttr(), getattr(UsdGeom.Tokens, fvar))
            author_creases(mesh, mesh_creases(shape), level=level)
        count += 1
    return count, warnings


def _camera_shape(cmds, camera: str) -> str:
    if cmds.objectType(camera, isAType="camera"):
        return (cmds.ls(camera, long=True) or [camera])[0]
    shapes = cmds.listRelatives(camera, shapes=True, type="camera", fullPath=True) or []
    if not shapes:
        raise RuntimeError(f"Cycles render: '{camera}' is not a camera")
    return shapes[0]


def film_window(cmds, cam_shape: str, width: int, height: int) -> tuple[float, float, float, float]:
    """The part of the image plane Arnold (MtoA) renders through a Maya camera at width x height:
    (left, right, bottom, top), for a perspective camera at unit distance (tangents of the view
    angles), for an orthographic one in Maya's internal unit (cm).

    Perspective: Maya's rendering frustum (MFnCamera.getRenderingFrustum) holds Film Fit (Fill,
    Horizontal, Vertical or Overscan against the image aspect), cameraScale (on the aperture and
    the film offsets), lens squeeze, film offsets, shake, Fit Offset and the render pan/zoom just
    as MtoA exports them. On top of it MtoA applies the film back's preScale, filmTranslate and
    postScale, which that frustum leaves out: filmTranslate moves the window by its half width
    over preScale, preScale and postScale shrink it around its centre. The camera's overscan only
    widens Maya's viewport; neither renders it. Orthographic: orthographicWidth is the fitted
    side; MtoA ignores cameraScale and the film offsets there. Measured against the cameras
    arnoldExportAss writes (tests/verify_cycles_film_fit.py).
    """
    import maya.api.OpenMaya as om2

    selection = om2.MSelectionList()
    selection.add(cam_shape)
    fn = om2.MFnCamera(selection.getDagPath(0))
    aspect = width / height
    if fn.isOrtho():
        fit = fn.filmFit
        wider_film = fn.aspectRatio() > aspect
        horizontal = (fit == om2.MFnCamera.kHorizontalFilmFit
                      or (fit == om2.MFnCamera.kFillFilmFit and not wider_film)
                      or (fit == om2.MFnCamera.kOverscanFilmFit and wider_film))
        half = fn.orthoWidth / 2
        half_w, half_h = (half, half / aspect) if horizontal else (half * aspect, half)
        return -half_w, half_w, -half_h, half_h
    near = fn.nearClippingPlane
    window = tuple(value / near for value in fn.getRenderingFrustum(aspect))
    return apply_film_back(window, cmds.getAttr(f"{cam_shape}.preScale"), cmds.getAttr(f"{cam_shape}.postScale"),
                           cmds.getAttr(f"{cam_shape}.filmTranslateH"), cmds.getAttr(f"{cam_shape}.filmTranslateV"))


def apply_film_back(window, pre_scale, post_scale, translate_h, translate_v,
                    translate_half_width: float | None = None) -> tuple[float, float, float, float]:
    """A camera window (left, right, bottom, top) with the film back's preScale, filmTranslate and
    postScale, which Maya's frustums leave out but MtoA and Maya's viewport apply: filmTranslate
    moves the window by its half width (or translate_half_width: Maya's viewport uses the window
    fitted to the panel) over preScale, preScale and postScale shrink it around its centre
    (film_window; the Cycles viewport's cameras, silica_viewport_overrides)."""
    left, right, bottom, top = (float(v) for v in window)
    pre = float(pre_scale) or 1.0
    post = float(post_scale) or 1.0
    half_w = (right - left) / 2
    shift = half_w if translate_half_width is None else float(translate_half_width)
    centre_x = (left + right) / 2 + float(translate_h) * shift / pre
    centre_y = (bottom + top) / 2 + float(translate_v) * shift / pre
    half_w, half_h = half_w / (pre * post), (top - bottom) / 2 / (pre * post)
    return centre_x - half_w, centre_x + half_w, centre_y - half_h, centre_y + half_h


def camera_transform_scale(axes) -> tuple[float, bool, str | None]:
    """Use the world length of camera-local Z for all distances and lens dimensions.

    A single scale preserves the film aspect and FOV. A non-uniform or sheared camera is
    approximated by a rigid transform and that one scale (including for orthographic width).
    """
    x, y, z = (math.hypot(*axis) for axis in axes)
    if not all(math.isfinite(v) and v > 0.0 for v in (x, y, z)):
        raise RuntimeError("Cycles camera has a zero or non-finite world axis")
    sheared = any(abs(sum(a * b for a, b in zip(axes[i], axes[j]))) > 1e-6 * lengths
                  for i, j, lengths in ((0, 1, x * y), (0, 2, x * z), (1, 2, y * z)))
    non_uniform = sheared or not all(math.isclose(v, z, rel_tol=1e-6) for v in (x, y))
    warning = ("non-uniform scale or shear on the camera transform; Cycles uses the world length "
               "of camera-local Z for clipping, focus and lens dimensions" if non_uniform else None)
    scaled = non_uniform or not math.isclose(z, 1.0, rel_tol=1e-6)
    return z if scaled else 1.0, scaled, warning


def _rigid_camera(stage, camera, time, motion_times):
    """Bake world transforms before resetting the camera's inherited transform stack."""
    from pxr import Usd, UsdGeom

    def transform(at):
        matrix = camera.ComputeLocalToWorldTransform(at)
        return matrix, camera_transform_scale([matrix.GetRow3(i) for i in range(3)])

    samples = [(at, *transform(at)) for at in (tuple(map(Usd.TimeCode, motion_times)) or (time,))]
    frame_info = next((info for at, _, info in samples if at == time), None)
    scale, bake, warning = frame_info if frame_info is not None else transform(time)[1]
    if not bake and not any(info[1] for _, _, info in samples):
        return camera, 1.0, None
    warning = warning or next((info[2] for _, _, info in samples if info[2]), None)
    if camera.GetPrim().GetChildren():
        # Keep descendants' inherited transforms by giving the rendered camera its own prim.
        path = camera.GetPath().AppendChild("SilicaRenderCamera")
        n = 1
        while stage.GetPrimAtPath(path):
            path = camera.GetPath().AppendChild(f"SilicaRenderCamera_{n}")
            n += 1
        source = camera.GetPrim()
        camera = UsdGeom.Camera.Define(stage, path)
        for name in UsdGeom.Camera.GetSchemaAttributeNames(False):
            attr = source.GetAttribute(name)
            if attr.HasAuthoredValueOpinion():
                camera.GetPrim().GetAttribute(name).Set(attr.Get(time))
    op = camera.MakeMatrixXform()
    op.GetAttr().Clear()
    camera.SetResetXformStack(True)
    for at, matrix, _ in samples:
        op.Set(matrix.GetOrthonormalized(False), at)
    return camera, scale, warning


def _fit_camera(cmds, stage, cam_shape: str, prim_path: str, width: int, height: int, enable_dof: bool,
                time=None, motion_times=()) -> tuple[str, str | None]:
    """Give the USD camera the window Arnold renders (film_window): apertures with the image's
    aspect, so hdCycles' conform policy leaves them alone, and the window's centre as aperture
    offsets. The perspective window is scaled by the focal length MayaUSD wrote, the orthographic
    one by the aperture MayaUSD wrote for orthographicWidth (its unit choice stays).

    Cycles consumes clipping, focus and lens dimensions with different transform semantics from
    Maya: perspective ray clipping uses world distances even with a scaled matrix. Give it a
    rigid matrix and multiply clipping distances, focus distance and lens dimensions (including
    orthographic width) by the world length of camera-local Z. For non-uniform scale or shear,
    warn and use the same Z length to preserve film aspect and field of view. For a sampled stage
    use the frame's lens for every motion step and normalize the transform at each sample.
    """
    import maya.api.OpenMaya as om2
    from pxr import Gf, Usd, UsdGeom

    time = Usd.TimeCode.Default() if time is None else time

    camera = UsdGeom.Camera(stage.GetPrimAtPath(prim_path))
    camera, world_scale, warning = _rigid_camera(stage, camera, time, motion_times)
    left, right, bottom, top = film_window(cmds, cam_shape, width, height)
    ortho = cmds.getAttr(f"{cam_shape}.orthographic")
    if ortho:
        selection = om2.MSelectionList()
        selection.add(cam_shape)
        scale = float(camera.GetHorizontalApertureAttr().Get(time)) / om2.MFnCamera(selection.getDagPath(0)).orthoWidth
    else:
        scale = float(camera.GetFocalLengthAttr().Get(time))
    scale *= world_scale
    _set_static(camera.CreateHorizontalApertureAttr(), (right - left) * scale)
    _set_static(camera.CreateVerticalApertureAttr(), (top - bottom) * scale)
    _set_static(camera.CreateHorizontalApertureOffsetAttr(), (left + right) / 2 * scale)
    _set_static(camera.CreateVerticalApertureOffsetAttr(), (bottom + top) / 2 * scale)
    if not enable_dof:
        _set_static(camera.CreateFStopAttr(), 0.0)
    if world_scale != 1.0:
        clip = camera.GetClippingRangeAttr().Get(time)
        _set_static(camera.CreateClippingRangeAttr(), Gf.Vec2f(*(v * world_scale for v in clip)))
        focus = camera.GetFocusDistanceAttr().Get(time)
        _set_static(camera.CreateFocusDistanceAttr(), focus * world_scale)
        if not ortho:
            # hdCycles calculates the aperture radius as focalLength / (2 * fStop).
            _set_static(camera.CreateFocalLengthAttr(), scale)
        elif enable_dof:
            # hdCycles uses a fixed numerator of 1 for orthographic depth of field.
            fstop = camera.GetFStopAttr().Get(time)
            _set_static(camera.CreateFStopAttr(), fstop / world_scale)
    return str(camera.GetPath()), warning


def _rendered_lights(cmds, lights=None) -> list[dict]:
    """Select Maya lights by render layer membership and DAG visibility."""
    import maya.api.OpenMaya as om2

    import maya_scene
    import maya_usd_lights

    members = maya_scene.get_active_render_layer_members()
    if lights is None:
        lights = maya_usd_lights.maya_lights(cmds)
    # Explicit layer membership can also name photometric and unsupported lights.
    if not members or not any(entry["shape"] in members or entry["transform"] in members for entry in lights):
        members = maya_scene.light_layer_members_for(members)
    camera_enabled = maya_usd_lights.lights_visible_in_camera(cmds)
    for entry in lights:
        selection = om2.MSelectionList()
        selection.add(entry["shape"])
        entry["visible"] = entry.get("visible", True) and maya_scene.is_dag_visible(selection.getDagPath(0), members)
        entry["camera_enabled"] = camera_enabled
    return lights


def _bind_everywhere(prim, material) -> None:
    """Bind material to a gprim and to each of its material-bind subsets (per-face assignments
    would otherwise win over the prim's binding)."""
    from pxr import UsdShade

    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(material)
    for subset in binding.GetMaterialBindSubsets():
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)


def _world_area(mesh, matrix=None, points=None) -> float:
    """Surface area of an om2.MFnMesh in world space (sum of its triangle areas). With a supplied transform, apply it to the object-space points."""
    import maya.api.OpenMaya as om2
    import numpy as np

    if matrix is None:
        points = np.array([(p.x, p.y, p.z) for p in mesh.getPoints(om2.MSpace.kWorld)], dtype=np.float64)
    else:
        local = points if points is not None else [(p.x, p.y, p.z) for p in mesh.getPoints(om2.MSpace.kObject)]
        local = np.array([(*p, 1.0) for p in local], dtype=np.float64)
        points = (local @ np.array([matrix[i] for i in range(16)], dtype=np.float64).reshape(4, 4))[:, :3]
    _, vertices = mesh.getTriangles()
    if not len(vertices):
        return 0.0
    tri = points[np.asarray(vertices, dtype=np.int64).reshape(-1, 3)]
    return float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum())


def _emission_material(stage, path: str, color, strength: float, visible_in_camera: bool):
    """A Cycles emission material with the meaning of an Arnold mesh light: emits from the front
    faces only and is transparent on the back faces, for shadow rays and, when hidden, for camera
    rays."""
    from pxr import Sdf, UsdShade

    import cycles_materials

    material = UsdShade.Material.Define(stage, path)
    net = cycles_materials._Network(stage, material.GetPrim())
    emission = net.node("Emission", "cycles:emission")
    net.set(emission, "color", tuple(float(c) for c in color))
    net.set(emission, "strength", float(strength))
    geometry = net.node("Geometry", "cycles:geometry")
    light_path = net.node("LightPath", "cycles:light_path")
    skip = net.node("Skip", "cycles:math")  # 1 where the surface lets the ray through
    net.set(skip, "math_type", "maximum")
    net.connect(skip, "value1", geometry, "backfacing")
    net.connect(skip, "value2", light_path, "is_shadow_ray")
    if not visible_in_camera:
        hidden = net.node("SkipCamera", "cycles:math")
        net.set(hidden, "math_type", "maximum")
        net.connect(hidden, "value1", skip, "value")
        net.connect(hidden, "value2", light_path, "is_camera_ray")
        skip = hidden
    mix = net.node("Mix", "cycles:mix_closure")
    net.connect(mix, "fac", skip, "value")
    net.connect(mix, "closure1", emission, "emission")
    net.connect(mix, "closure2", net.node("Transparent", "cycles:transparent_bsdf"), "BSDF")
    # hdCycles looks terminal outputs up by their UI name ("Closure"), connections by identifier.
    material.CreateSurfaceOutput("cycles").ConnectToSource(mix.CreateOutput("Closure", Sdf.ValueTypeNames.Token))
    return material


def _bind_emission(stage, prim, material, group: str) -> None:
    """Bind an emission material to a mesh prim (over any per-face assignment) with its light group
    as the "cycles:lightgroup" primvar."""
    from pxr import Sdf, UsdGeom, UsdShade

    _bind_everywhere(prim, material)  # per-face assignments would otherwise win over the light
    if group:
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar("cycles:lightgroup", Sdf.ValueTypeNames.String,
                                                UsdGeom.Tokens.constant).Set(group)


def _emitter_mesh(stage, path: str, record: dict, matrices: dict | None = None):
    """A Mesh prim with an aiMeshLight's emitter (maya_scene.ai_mesh_light_geometry): the source
    mesh's object-space points (moved off a shown source mesh, maya_scene.emitter_points) placed
    by the light's world matrix (Maya internal units, cm, like MayaUSD's geometry), not subdivided.
    matrices {time: 16 floats}: the world matrix at those frames (motion blur) instead."""
    from pxr import Gf, UsdGeom, Vt

    import maya_scene

    mesh = UsdGeom.Mesh.Define(stage, path)
    points = Vt.Vec3fArray([Gf.Vec3f(*p) for p in maya_scene.emitter_points(record)])
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(record["counts"]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(record["indices"]))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    op = mesh.AddTransformOp()
    if matrices:
        for time, m in sorted(matrices.items()):
            op.Set(Gf.Matrix4d(*[list(m[i:i + 4]) for i in range(0, 16, 4)]), time)
    else:
        m = [record["xform0"][i] for i in range(16)]
        op.Set(Gf.Matrix4d(*[m[i:i + 4] for i in range(0, 16, 4)]))
    return mesh.GetPrim()


def mesh_light_specs(cmds, fallback_sky: bool = False) -> tuple[list[dict], list[str], bool]:
    """The scene's mesh lights as Cycles emitters (see _author_mesh_lights for their meaning): one
    dict per light, {"kind": "mesh" (a silicaMeshLight mesh, its own prim emits) or "emitter" (an
    aiMeshLight: a new mesh with "record", maya_scene.ai_mesh_light_geometry), "shape",
    "transform", "name", "color", "strength", "visible_in_camera", "group"}. Also the warnings and
    whether they count as lights (no fallback sky). Shared by the final frame and the Cycles
    viewport (silica_viewport_overrides)."""
    import maya.api.OpenMaya as om2

    import arnold_lights
    import cycles_materials
    import maya_scene
    import maya_usd_lights

    specs, warnings = [], []
    members = maya_scene.get_active_render_layer_members()
    counts_as_light = False
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        transform = shape.rsplit("|", 1)[0]
        if not maya_scene.is_mesh_light(shape, transform):
            continue
        selection = om2.MSelectionList()
        selection.add(shape)
        dag = selection.getDagPath(0)
        if not maya_scene.is_dag_visible(dag, members):
            continue
        values = maya_scene.mesh_light_values(maya_scene.mesh_light_node(shape, transform))
        area = _world_area(om2.MFnMesh(dag))
        if area <= 0.0:
            warnings.append(f"{shape}: mesh light has no area; it does not emit")
            continue
        strength = arnold_lights.mesh_light_strength(values["intensity"], values["exposure"], values["normalize"], area)
        specs.append({"kind": "mesh", "shape": shape, "transform": transform, "name": cycles_materials.usd_name(transform),
                      "color": tuple(values["color"]), "strength": strength,
                      "visible_in_camera": values["visible_in_camera"],
                      "group": maya_usd_lights.light_group(cmds, shape, transform)})
        counts_as_light = counts_as_light or not fallback_sky

    ocio_path, _ocio_warning = resolve_maya_ocio_config(cmds)
    rendering_space = read_maya_color_management(cmds)[2] if ocio_path else None
    kinds = [k for k in arnold_lights.MESH_LIGHTS if k in (cmds.allNodeTypes() or [])]
    light_members = maya_scene.light_layer_members_for(members)
    for lshape in (cmds.ls(type=kinds, long=True) or []) if kinds else []:
        transform = lshape.rsplit("|", 1)[0]
        selection = om2.MSelectionList()
        selection.add(lshape)
        if not maya_scene.is_dag_visible(selection.getDagPath(0), light_members):
            continue
        record = maya_scene.ai_mesh_light_geometry(lshape, members)
        if record is None:
            warnings.append(f"{lshape}: aiMeshLight has no source mesh on inMesh; it does not emit")
            continue
        attrs = maya_scene.ai_mesh_light_attrs(lshape)
        try:  # Cycles has no light linking; arnold_light warns when the light is unlinked
            attrs["linked"] = bool(cmds.sets(transform, isMember="defaultLightSet"))
        except (RuntimeError, ValueError):
            pass
        light = arnold_lights.arnold_light(cmds.nodeType(lshape), attrs)
        p = light.params
        color = p["color"]
        if "color_temperature" in p:
            t = arnold_lights.temperature_color(p["color_temperature"], rendering_space)
            color = (color[0] * t[0], color[1] * t[1], color[2] * t[2])
        area = _world_area(om2.MFnMesh(record["dag"]), record["xform0"], maya_scene.emitter_points(record))
        if area <= 0.0:
            warnings.append(f"{lshape}: mesh light has no area; it does not emit")
            continue
        light_warnings = list(light.warnings) + maya_usd_lights._hdcycles_warnings(light)
        if not p.get("cast_shadows", True):
            light_warnings.append("cast shadows off is not supported for mesh lights in Cycles")
        warnings.extend(f"{lshape}: {w}" for w in light_warnings)
        strength = arnold_lights.mesh_light_strength(p["intensity"], p["exposure"], p["normalize"], area)
        specs.append({"kind": "emitter", "shape": lshape, "transform": transform,
                      "name": cycles_materials.usd_name(transform), "record": record, "color": tuple(color),
                      "strength": strength, "visible_in_camera": p["camera"] > 0.0,
                      "group": maya_usd_lights.light_group(cmds, lshape, transform)})
        counts_as_light = True
    return specs, warnings, counts_as_light


def _author_mesh_lights(cmds, stage, fallback_sky: bool = False,
                        motion_times: tuple[float, ...] = (), *, emitter_paths=None,
                        emissive_meshes=None) -> tuple[list[str], list[str]]:
    """Mesh lights as Cycles emission materials with Arnold's meaning: the plugin's silicaMeshLight
    attributes on a mesh, and MtoA's aiMeshLight nodes.

    Like Arnold's aiMeshLight, radiance = colour * intensity * 2^exposure,
    divided by the world surface area when normalized (arnold_lights.mesh_light_strength), emitted
    from the front of the faces only. Cycles' emission is two-sided and the mesh is real geometry,
    so the shader is transparent on the back faces, for shadow rays (a mesh light casts no shadow
    in Arnold) and, when the light is hidden from the camera, for camera rays
    (_emission_material). The emitter gets its light group as the "cycles:lightgroup" primvar.

    - silicaMeshLight: the mesh's own prim emits and loses its surface material.
    - aiMeshLight: MayaUSD writes the source mesh as it is in Maya, hidden unless showOriginalMesh
      is on (then it renders with its own material). The emitter is a new mesh prim with the source
      mesh's points and the light's world matrix, as MtoA hands it to Arnold.

    Stock hdCycles adds a grey sky to a scene without light prims. Moldavite's driver and patched viewport render such a scene black
    (hdcycles-viewport.patch). Mesh lights are lights, so a zero-intensity light prim keeps a stock
    hdCycles from adding that sky to the stage, unless fallback_sky (old scenes lit only by
    silicaMeshLights, see silica_maya._migrate_light_units; an aiMeshLight always counts). Returns
    (light groups, warnings).
    """
    from pxr import UsdGeom, UsdLux

    import maya_usd_lights

    specs, warnings, _counts = mesh_light_specs(cmds, fallback_sky)
    camera_enabled = maya_usd_lights.lights_visible_in_camera(cmds)
    groups = []
    root = None
    counts_as_light = False

    def unique(name: str) -> str:
        nonlocal root
        if root is None:
            root, n = "/SilicaMeshLights", 1
            while stage.GetPrimAtPath(root):
                root, n = f"/SilicaMeshLights_{n}", n + 1
            UsdGeom.Scope.Define(stage, root)
        while stage.GetPrimAtPath(f"{root}/{name}"):
            name += "_"
        return f"{root}/{name}"

    for spec in specs:
        camera_visible = camera_enabled and spec["visible_in_camera"]
        if spec["kind"] == "mesh":
            prim = stage.GetPrimAtPath(_usd_path_of(cmds, spec["shape"]))
            if not prim or not prim.IsA(UsdGeom.Mesh):
                warnings.append(f"{spec['shape']}: mesh light not found in the exported stage; it does not emit")
                continue
            material = _emission_material(stage, unique(spec["name"]), spec["color"], spec["strength"],
                                          camera_visible)
        else:
            attrs = maya_usd_lights.read_light_controls(cmds, spec["shape"])
            warnings.extend(f"{spec['shape']}: {warning}"
                            for warning in maya_usd_lights.light_control_warnings(attrs))
            matrices = None
            if motion_times:  # the emitter needs the light's world matrix at every motion step
                light = spec["record"]["xform_dag"].fullPathName()
                matrices = {t: cmds.getAttr(f"{light}.worldMatrix[0]", time=t) for t in motion_times}
            prim = _emitter_mesh(stage, unique(spec["name"]), spec["record"], matrices)
            material = _emission_material(stage, unique(f"{spec['name']}_Emission"), spec["color"], spec["strength"],
                                          camera_visible)
        _bind_emission(stage, prim, material, spec["group"])
        if spec["kind"] == "emitter" and emitter_paths is not None:
            emitter_paths[spec["shape"]] = prim.GetPath()
        elif spec["kind"] == "mesh" and emissive_meshes is not None:
            emissive_meshes.add(spec["shape"])
        if spec["group"]:
            groups.append(spec["group"])
        counts_as_light = counts_as_light or spec["kind"] == "emitter" or not fallback_sky

    if counts_as_light:
        UsdLux.DistantLight.Define(stage, f"{root}/NoFallbackSky").CreateIntensityAttr(0.0)
    return groups, warnings


# Keys per Bezier segment of a Maya curve handed to Cycles: hdCycles draws a curve smoothly through
# its keys, so a dense polyline sampled from the exact Bezier chain follows Maya's shape.
_CURVE_KEYS_PER_SEGMENT = 12


def curve_strand(shape: str, space=None):
    """A Maya NURBS curve shape (DAG path) as the final frame draws it: points sampled from the
    exact cubic Bezier form of the curve and widths from maya_scene.curve_radii_at. hdCycles
    interpolates through every key, so sample the curve instead of handing it the interior CVs. space: MSpace (default object space). Returns (points, widths), or
    None when the curve has no span to draw (fewer than 4 Bezier points). Also used by the Cycles
    viewport (silica_viewport_overrides)."""
    import maya.api.OpenMaya as om2

    import maya_scene
    import nurbs_curves

    selection = om2.MSelectionList()
    selection.add(shape)
    cfn = om2.MFnNurbsCurve(selection.getDagPath(0))
    bezier, fractions = maya_scene.curve_bezier_cvs(cfn, om2.MSpace.kObject if space is None else space)
    if len(bezier) < 4:
        return None
    points, fractions = nurbs_curves.sample_bezier(bezier, fractions, _CURVE_KEYS_PER_SEGMENT)
    transform = shape.rsplit("|", 1)[0]
    widths = [2.0 * r for r in maya_scene.curve_radii_at(shape, transform, fractions)]
    return points, widths


def author_basis_curves(prim, points, widths) -> None:
    """A linear BasisCurves prim with one strand (curve_strand's points and vertex widths)."""
    from pxr import Gf, UsdGeom, Vt

    prim.SetTypeName("BasisCurves")
    curves = UsdGeom.BasisCurves(prim)
    curves.CreateTypeAttr(UsdGeom.Tokens.linear)
    curves.CreateWrapAttr(UsdGeom.Tokens.nonperiodic)
    curves.CreateCurveVertexCountsAttr(Vt.IntArray([len(points)]))
    curves.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in points]))
    curves.CreateWidthsAttr(Vt.FloatArray(widths))
    curves.SetWidthsInterpolation(UsdGeom.Tokens.vertex)
    lo = Gf.Vec3f(*[min(p[i] for p in points) for i in range(3)])
    hi = Gf.Vec3f(*[max(p[i] for p in points) for i in range(3)])
    curves.CreateExtentAttr(Vt.Vec3fArray([lo, hi]))


def _define_hair_prim(stage, usd_path: str):
    """Define a BasisCurves prim at ``usd_path`` with world-space coordinates (resetting any
    inherited MayaUSD parent transforms so world-space strands are not double-transformed)."""
    from pxr import UsdGeom

    parts = [p for p in usd_path.split("/") if p]
    prefix = ""
    for part in parts[:-1]:
        prefix = f"{prefix}/{part}"
        if not stage.GetPrimAtPath(prefix):
            UsdGeom.Xform.Define(stage, prefix)
    curves = UsdGeom.BasisCurves.Define(stage, usd_path)
    prim = curves.GetPrim()
    UsdGeom.Xformable(prim).SetResetXformStack(True)
    return prim


def _ensure_hair_material_prim(cmds, stage, materials, material_warnings, stage_materials,
                               sg: str | None, override_shader: str | None,
                               *, display_color: bool = False):
    """Return a UsdShade.Material prim for a curve/hair shape, authoring a stub Material prim
    under /SilicaHairMaterials when MayaUSD did not export one, and reading override shaders."""
    from pxr import UsdGeom, UsdShade

    import cycles_hair
    import cycles_materials

    def _get_or_define(mat_name: str):
        existing = stage_materials.get(mat_name)
        if existing is not None:
            return existing
        if not stage.GetPrimAtPath("/SilicaHairMaterials"):
            UsdGeom.Scope.Define(stage, "/SilicaHairMaterials")
        mat_prim = UsdShade.Material.Define(stage, f"/SilicaHairMaterials/{mat_name}")
        stage_materials[mat_name] = mat_prim
        return mat_prim

    if override_shader:
        mat_name = f"silica_hair_{cycles_materials.usd_name(override_shader)}"
        if mat_name not in materials:
            mat = cycles_materials.read_material(cmds, override_shader)
            if mat is None:
                return None
            materials[mat_name] = mat
            if mat.warnings and material_warnings is not None:
                material_warnings[override_shader] = mat.warnings
        return _get_or_define(mat_name)

    if display_color:
        mat_name = "silica_pfx_display_color"
        if mat_name not in materials:
            materials[mat_name] = cycles_materials.CyclesMaterial(
                params=cycles_hair.display_color_hair_params(), hair=True,
            )
        return _get_or_define(mat_name)

    if sg:
        mat_name = cycles_materials.material_name(cmds, sg)
        if mat_name not in materials:
            sources = cmds.listConnections(f"{sg}.surfaceShader", source=True, destination=False) or []
            if sources:
                mat = cycles_materials.read_material(cmds, sources[0], shading_group=sg)
                if mat is not None:
                    materials[mat_name] = mat
                    if mat.warnings and material_warnings is not None:
                        material_warnings[sg] = mat.warnings
        if mat_name in materials or mat_name in stage_materials:
            return _get_or_define(mat_name)
    return None


def _author_curve_shapes(cmds, stage, *, materials=None, material_warnings=None,
                         clay: bool = False, frame=None) -> list[str]:
    """Author USD BasisCurves prims for Maya NURBS curves, XGen interactive grooms
    (``xgmSplineDescription``), and nHair (``pfxHair`` / ``hairSystem`` output curves).
    Returns warnings."""
    from pxr import UsdGeom, UsdShade

    import cycles_hair

    warnings = []
    stage_materials = {}
    if not clay and materials is not None:
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                stage_materials[prim.GetName()] = UsdShade.Material(prim)

    def _bind(prim, shape: str, *, allow_default_sg: bool = False, display_color: bool = False) -> None:
        if clay or materials is None:
            return
        sg, override_shader = cycles_hair.hair_shader_for_shape(cmds, shape)
        use_display = display_color and override_shader is None and sg in (None, "initialShadingGroup")
        if not override_shader and not use_display:
            if not sg or (not allow_default_sg and sg == "initialShadingGroup"):
                return
        mat_prim = _ensure_hair_material_prim(
            cmds, stage, materials, material_warnings, stage_materials,
            sg, override_shader, display_color=use_display,
        )
        if mat_prim is not None:
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_prim)

    # 1. Maya nurbsCurve shapes (standalone curves, MtoA aiRenderCurve, hairSystem output curves).
    for shape in cmds.ls(type="nurbsCurve", long=True, allPaths=True, noIntermediate=True) or []:
        prim = stage.GetPrimAtPath(_usd_path_of(cmds, shape))
        if not prim or not (prim.IsA(UsdGeom.NurbsCurves) or prim.IsA(UsdGeom.BasisCurves)):  # degree 1 exports as BasisCurves
            continue
        info = cycles_hair.nurbs_curve_follicle_info(cmds, shape)
        attrs = cycles_hair.nurbs_curve_attrs(cmds, shape)
        if not cycles_hair.nurbs_curve_should_render(attrs, role=info["role"],
                                                     has_visible_pfx=info["has_visible_pfx"]):
            _set_static(UsdGeom.Imageable(prim).CreateVisibilityAttr(), UsdGeom.Tokens.invisible)
            continue
        if info["role"] == "standalone" and not attrs.get("aiRenderCurve"):
            strand = curve_strand(shape)
            if strand is None:
                warnings.append(f"{shape}: no curve span to draw; left as exported")
                continue
            for name in ("order", "knots", "ranges", "pointWeights", "curveVertexCounts", "points", "widths", "extent"):
                if prim.HasAttribute(name):
                    prim.RemoveProperty(name)
            author_basis_curves(prim, *strand)
            _bind(prim, shape, allow_default_sg=False)
        else:
            data = cycles_hair.nurbs_curve_hair_data(cmds, shape, info=info)
            if data is None or not data.counts:
                warnings.append(f"{shape}: no curve span to draw; left as exported")
                continue
            for name in ("order", "knots", "ranges", "pointWeights", "curveVertexCounts", "points", "widths", "extent"):
                if prim.HasAttribute(name):
                    prim.RemoveProperty(name)
            cycles_hair.author_hair_prim(prim, data)
            _bind(prim, shape, allow_default_sg=False)

    registered = set(cmds.allNodeTypes() or [])

    # 2. XGen interactive grooms (xgmSplineDescription).
    if "xgmSplineDescription" in registered:
        xgm_shapes = _visible_scene_paths(
            cmds.ls(type="xgmSplineDescription", long=True, allPaths=True, noIntermediate=True) or []
        )
        for shape in xgm_shapes:
            data, xgm_warnings = cycles_hair.extract_xgm_spline(cmds, shape, frame=frame)
            warnings.extend(xgm_warnings)
            if data is None or not data.counts:
                continue
            prim = _define_hair_prim(stage, _usd_path_of(cmds, shape))
            cycles_hair.author_hair_prim(prim, data)
            _bind(prim, shape, allow_default_sg=True)

    # 3. Maya nHair Paint Effects hair (pfxHair).
    if "pfxHair" in registered:
        pfx_shapes = _visible_scene_paths(
            cmds.ls(type="pfxHair", long=True, allPaths=True, noIntermediate=True) or []
        )
        for shape in pfx_shapes:
            data, pfx_warnings = cycles_hair.extract_pfx_hair(cmds, shape)
            warnings.extend(pfx_warnings)
            if data is None or not data.counts:
                continue
            prim = _define_hair_prim(stage, _usd_path_of(cmds, shape))
            cycles_hair.author_hair_prim(prim, data)
            _bind(prim, shape, allow_default_sg=False, display_color=bool(data.colors))

    return warnings


# ---------------------------------------------------------------------------
# OpenVDB volumes (MtoA aiVolume -> UsdVol.Volume + UsdVol.OpenVDBAsset)
# ---------------------------------------------------------------------------

_FRAME_ANGLE_RE = re.compile(r"<(?:frame|f(\d*))>", re.IGNORECASE)
_FRAME_PRINTF_RE = re.compile(r"%(?:0(\d+))?d")
_FRAME_HASH_RE = re.compile(r"#+")
_TRAILING_DIGITS_VDB_RE = re.compile(r"^(.*?)([._-])(\d+)(\.vdb)$", re.IGNORECASE)


def _pad_frame_number(frame_number: int, width: int) -> str:
    if width <= 1:
        return str(frame_number)
    if frame_number < 0:
        return f"-{abs(frame_number):0{width}d}"
    return f"{frame_number:0{width}d}"


def has_volume_frame_tokens(raw_path: str) -> bool:
    """Whether a VDB filename carries an explicit sequence frame token (####, <f>, <f4>, %04d)."""
    text = str(raw_path or "")
    if not text:
        return False
    name = os.path.basename(text)
    return bool(_FRAME_ANGLE_RE.search(text) or _FRAME_PRINTF_RE.search(name) or _FRAME_HASH_RE.search(name))


def expand_volume_frame_tokens(raw_path: str, frame_number: int, *, use_frame_extension: bool = False) -> str:
    """Substitute MtoA/Maya frame tokens in a VDB path for ``frame_number``."""
    text = str(raw_path or "")
    if not text:
        return ""
    matched = False

    def _angle_sub(match: re.Match) -> str:
        nonlocal matched
        matched = True
        digits = match.group(1)
        width = int(digits) if digits else 1
        return _pad_frame_number(frame_number, width)

    text = _FRAME_ANGLE_RE.sub(_angle_sub, text)

    dirname, basename = os.path.split(text)

    def _hash_sub(match: re.Match) -> str:
        nonlocal matched
        matched = True
        return _pad_frame_number(frame_number, len(match.group(0)))

    def _printf_sub(match: re.Match) -> str:
        nonlocal matched
        matched = True
        digits = match.group(1)
        width = int(digits) if digits else 1
        return f"{frame_number:0{width}d}"

    basename = _FRAME_HASH_RE.sub(_hash_sub, basename)
    basename = _FRAME_PRINTF_RE.sub(_printf_sub, basename)

    if use_frame_extension and not matched:
        trailing = _TRAILING_DIGITS_VDB_RE.match(basename)
        if trailing:
            prefix, sep, old_digits, ext = trailing.groups()
            width = len(old_digits)
            basename = f"{prefix}{sep}{_pad_frame_number(frame_number, width)}{ext}"

    return os.path.join(dirname, basename) if dirname else basename


def _numeric_frame(cmds, frame) -> float:
    if frame is not None:
        if hasattr(frame, "IsDefault"):
            if not frame.IsDefault():
                return float(frame.GetValue())
        else:
            return float(frame)
    try:
        return float(cmds.currentTime(query=True))
    except Exception:
        return 1.0


def parse_ai_volume_grids(grids_value: str | None, fallback_channels: list[str] | None = None) -> list[str]:
    """Split an aiVolume.grids string into unique OpenVDB grid names, falling back to shader channels."""
    tokens = [tok for tok in re.split(r"[\s,]+", str(grids_value or "").strip()) if tok]
    unique: list[str] = []
    for tok in tokens:
        if tok not in unique:
            unique.append(tok)
    if unique:
        return unique
    if fallback_channels:
        return [c for c in fallback_channels if c]
    return ["density"]


def _candidate_volume_search_dirs(cmds) -> list[Path]:
    dirs: list[Path] = []

    def _add(raw: str | None) -> None:
        if not raw:
            return
        expanded = os.path.expanduser(os.path.expandvars(str(raw).strip()))
        if not expanded:
            return
        p = Path(expanded)
        if p not in dirs:
            dirs.append(p)

    try:
        scene_file = cmds.file(query=True, sceneName=True)
        if scene_file:
            _add(str(Path(scene_file).parent))
    except Exception:
        pass

    try:
        ws_root = cmds.workspace(query=True, rootDirectory=True)
        if ws_root:
            _add(ws_root)
            for rule in ("cache", "alembicCache", "fluidCache", "sourceImages", "data"):
                try:
                    sub = cmds.workspace(fileRuleEntry=rule)
                    if sub:
                        _add(str(Path(ws_root) / sub))
                except Exception:
                    pass
    except Exception:
        pass

    if cmds.objExists("defaultArnoldRenderOptions"):
        for attr in ("procedural_searchpath", "texture_searchpath"):
            raw_sp = _scene_attr(cmds, "defaultArnoldRenderOptions", attr, "") or ""
            for entry in re.split(r"[:;]", str(raw_sp)):
                _add(entry)

    return dirs


def _scene_attr_at(cmds, node: str, attr: str, default=None, *, frame=None):
    if not cmds.attributeQuery(attr, node=node, exists=True):
        return default
    plug = f"{node}.{attr}"
    if frame is not None:
        time_val = None
        if hasattr(frame, "IsDefault"):
            if not frame.IsDefault():
                time_val = float(frame.GetValue())
        else:
            time_val = float(frame)
        if time_val is not None:
            try:
                return cmds.getAttr(plug, time=time_val)
            except TypeError:
                pass
    return cmds.getAttr(plug)


def resolve_ai_volume_path(cmds, shape: str, *, frame=None) -> tuple[str, str | None]:
    """Expand frame/env tokens on ``shape.filename`` and resolve against workspace/search paths.

    Returns ``(expanded_filename, existing_file_path_or_None)``.
    """
    raw = str(_scene_attr(cmds, shape, "filename", "") or "").strip()
    if not raw:
        return "", None

    expanded = os.path.expanduser(os.path.expandvars(raw))
    try:
        ws_root = cmds.workspace(query=True, rootDirectory=True)
        if ws_root and ("<ws>" in expanded.lower() or "<project>" in expanded.lower()):
            ws_clean = str(ws_root).rstrip("/\\")
            expanded = re.sub(r"<(?:ws|project)>", ws_clean, expanded, flags=re.IGNORECASE)
    except Exception:
        pass

    use_ext = bool(_scene_attr(cmds, shape, "useFrameExtension", False))
    offset = int(round(float(_scene_attr_at(cmds, shape, "frameOffset", 0, frame=frame) or 0)))
    if use_ext:
        attr_frame = _scene_attr_at(cmds, shape, "frame", None, frame=frame)
        base_frame = float(attr_frame) if attr_frame is not None else _numeric_frame(cmds, frame)
        target_frame = int(round(base_frame)) + offset
        expanded = expand_volume_frame_tokens(expanded, target_frame, use_frame_extension=True)
    elif has_volume_frame_tokens(expanded):
        target_frame = int(round(_numeric_frame(cmds, frame))) + offset
        expanded = expand_volume_frame_tokens(expanded, target_frame, use_frame_extension=False)

    direct = Path(expanded)
    if direct.is_absolute():
        return expanded, (str(direct.resolve()) if direct.is_file() else None)

    if direct.is_file():
        return expanded, str(direct.resolve())

    try:
        ws_expanded = cmds.workspace(expandName=expanded)
        if ws_expanded and Path(ws_expanded).is_file():
            return expanded, str(Path(ws_expanded).resolve())
    except Exception:
        pass

    for base in _candidate_volume_search_dirs(cmds):
        candidate = base / expanded
        if candidate.is_file():
            return expanded, str(candidate.resolve())

    return expanded, None


def _shading_group_for_volume(cmds, shape: str) -> str | None:
    transform = shape.rpartition("|")[0]
    for target in (shape, transform):
        if not target:
            continue
        try:
            sets = cmds.listSets(type=1, object=target) or []
        except Exception:
            sets = []
        for sg in sets:
            if cmds.nodeType(sg) == "shadingEngine":
                return sg
        try:
            conns = cmds.listConnections(target, type="shadingEngine", source=False, destination=True) or []
        except Exception:
            conns = []
        if conns:
            return conns[0]
    for sg in cmds.ls(type="shadingEngine") or []:
        members = cmds.sets(sg, query=True) or []
        for member in members:
            long_members = cmds.ls(member, long=True) or [member]
            if shape in long_members or (transform and transform in long_members):
                return sg
    return None


def _visible_ai_volumes(cmds) -> list[str]:
    if not hasattr(cmds, "allNodeTypes"):
        return []
    registered = set(cmds.allNodeTypes() or [])
    if "aiVolume" not in registered:
        return []
    shapes = cmds.ls(type="aiVolume", long=True, allPaths=True, noIntermediate=True) or []
    if not shapes:
        return []
    if getattr(cmds, "__name__", "") == "maya.cmds":
        return _visible_scene_paths(shapes)
    visible = []
    for shape in sorted(set(shapes)):
        parts = shape.split("|")[1:]
        ancestors = ["|" + "|".join(parts[:i]) for i in range(1, len(parts) + 1)]
        if all(bool(_scene_attr(cmds, node, "visibility", True))
               and bool(_scene_attr(cmds, node, "lodVisibility", True))
               and not bool(_scene_attr(cmds, node, "intermediateObject", False))
               for node in ancestors):
            visible.append(shape)
    return visible


def _is_volume_material_prim(mat_prim) -> bool:
    return mat_prim is not None and str(mat_prim.GetPath()).startswith("/SilicaVolumeMaterials/")


def _define_volume_material_prim(stage, stage_materials: dict, mat_name: str):
    from pxr import UsdGeom, UsdShade

    existing = stage_materials.get(mat_name)
    if _is_volume_material_prim(existing):
        return existing
    if not stage.GetPrimAtPath("/SilicaVolumeMaterials"):
        UsdGeom.Scope.Define(stage, "/SilicaVolumeMaterials")
    mat_prim = UsdShade.Material.Define(stage, f"/SilicaVolumeMaterials/{mat_name}")
    stage_materials[mat_name] = mat_prim
    return mat_prim


def _ensure_volume_material_prim(cmds, stage, materials, material_warnings, stage_materials,
                                 sg: str | None, *, clay: bool = False):
    import cycles_materials

    if clay:
        mat_name = "silica_volume_clay"
        if mat_name not in materials:
            materials[mat_name] = cycles_materials.CyclesMaterial(
                params={}, volume=cycles_materials.clay_volume_input(), has_surface=False,
            )
        return _define_volume_material_prim(stage, stage_materials, mat_name), materials[mat_name].volume

    if sg:
        mat_name = cycles_materials.material_name(cmds, sg)
        mat = materials.get(mat_name)
        existing_prim = stage_materials.get(mat_name)
        # Reuse mat_name only if it is not already a surface material on the stage or in materials.
        reusable = (
            (existing_prim is None or _is_volume_material_prim(existing_prim))
            and (mat is None or not mat.has_surface)
        )
        if reusable and mat is not None and mat.volume is not None:
            return _define_volume_material_prim(stage, stage_materials, mat_name), mat.volume
        vol_warnings: list = []
        vol = cycles_materials.read_volume(cmds, sg, vol_warnings)
        if vol is not None:
            vol_mat_name = mat_name
            if not reusable:
                vol_mat_name = f"{mat_name}__volume"
                suffix = 1
                while ((vol_mat_name in stage_materials and not _is_volume_material_prim(stage_materials[vol_mat_name]))
                       or (vol_mat_name in materials and materials[vol_mat_name].has_surface)):
                    vol_mat_name = f"{mat_name}__volume_{suffix}"
                    suffix += 1
            existing_vol_mat = materials.get(vol_mat_name)
            if existing_vol_mat is not None and not existing_vol_mat.has_surface and existing_vol_mat.volume is not None:
                return _define_volume_material_prim(stage, stage_materials, vol_mat_name), existing_vol_mat.volume
            materials[vol_mat_name] = cycles_materials.CyclesMaterial(
                params={}, volume=vol, warnings=vol_warnings, has_surface=False,
            )
            if vol_warnings and material_warnings is not None:
                existing_w = material_warnings.setdefault(sg, [])
                existing_w.extend(w for w in vol_warnings if w not in existing_w)
            return _define_volume_material_prim(stage, stage_materials, vol_mat_name), vol

    mat_name = "silica_volume_default"
    if mat_name not in materials:
        materials[mat_name] = cycles_materials.CyclesMaterial(
            params={}, volume=cycles_materials.default_volume_input(), has_surface=False,
        )
    return _define_volume_material_prim(stage, stage_materials, mat_name), materials[mat_name].volume


def author_volume_shapes(cmds, stage, *, materials=None, material_warnings=None,
                         clay: bool = False, frame=None) -> list[str]:
    """Author UsdVol.Volume + UsdVol.OpenVDBAsset prims for visible MtoA aiVolume shapes."""
    from pxr import Sdf, UsdGeom, UsdShade, UsdVol

    import cycles_materials

    shapes = _visible_ai_volumes(cmds)
    if not shapes:
        return []

    warnings: list[str] = []
    stage_materials = {}
    if materials is not None:
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                stage_materials[prim.GetName()] = UsdShade.Material(prim)
    bound_volume_inputs: dict[str, object] = {}
    original_volume_inputs: dict[str, object] = {}

    for shape in shapes:
        _, resolved = resolve_ai_volume_path(cmds, shape, frame=frame)
        if not resolved:
            continue  # Missing or empty VDB file: scene_warnings reports omitted aiVolume shapes.

        usd_path = _usd_path_of(cmds, shape)
        vol_schema = UsdVol.Volume.Define(stage, usd_path)
        prim = vol_schema.GetPrim()

        sg = _shading_group_for_volume(cmds, shape)
        mat_prim = None
        vol_input = None
        if materials is not None:
            mat_prim, vol_input = _ensure_volume_material_prim(
                cmds, stage, materials, material_warnings, stage_materials, sg, clay=clay,
            )

        fallback_grids = cycles_materials.volume_shader_channels(vol_input)
        grids = parse_ai_volume_grids(_scene_attr(cmds, shape, "grids", ""), fallback_grids)

        fields_scope_path = f"{usd_path}/Fields"
        UsdGeom.Scope.Define(stage, fields_scope_path)
        # Reserve names that are already valid USD identifiers so e.g. `heat.x` never steals
        # `heat_x` from an actual `heat_x` grid on the same volume.
        reserved_exact = {g for g in grids if g == cycles_materials.usd_name(g)}
        used_field_names: set[str] = set()
        field_map: dict[str, str] = {}

        def _define_field(rel_name: str, vdb_grid_name: str) -> str:
            safe_rel = cycles_materials.usd_name(rel_name)
            unique_rel = safe_rel
            blocked = used_field_names | (reserved_exact if rel_name != safe_rel else set())
            suffix = 1
            while unique_rel in blocked:
                unique_rel = f"{safe_rel}_{suffix}"
                suffix += 1
            used_field_names.add(unique_rel)
            field_path = f"{fields_scope_path}/{unique_rel}"
            field = UsdVol.OpenVDBAsset.Define(stage, field_path)
            field.CreateFilePathAttr(Sdf.AssetPath(resolved))
            field.CreateFieldNameAttr(vdb_grid_name)
            vol_schema.CreateFieldRelationship(unique_rel, field.GetPrim().GetPath())
            return unique_rel

        for grid_name in grids:
            field_map[grid_name] = _define_field(grid_name, grid_name)

        vel_grids = [tok for tok in re.split(r"[\s,]+", str(_scene_attr(cmds, shape, "velocityGrids", "") or "").strip())
                     if tok]
        vel_scale = float(_scene_attr(cmds, shape, "velocityScale", 1.0) or 0.0)
        if vel_grids and abs(vel_scale) > 1e-6:
            if len(vel_grids) == 1 and "velocity" not in used_field_names:
                _define_field("velocity", vel_grids[0])
            elif len(vel_grids) == 3:
                for std_vel, v_grid in zip(("velocity_x", "velocity_y", "velocity_z"), vel_grids):
                    if std_vel not in used_field_names:
                        _define_field(std_vel, v_grid)

        if materials is not None and mat_prim is not None:
            mat_name = mat_prim.GetPrim().GetName()
            orig_vol = original_volume_inputs.setdefault(mat_name, vol_input)
            mapped_vol = (
                cycles_materials.remap_volume_channels(orig_vol, field_map)
                if orig_vol is not None else None
            )
            if mapped_vol is not None:
                prev_vol = bound_volume_inputs.get(mat_name)
                if prev_vol is None:
                    bound_volume_inputs[mat_name] = mapped_vol
                    materials[mat_name].volume = mapped_vol
                elif prev_vol != mapped_vol:
                    base = mat_name.split("__volume", 1)[0]
                    suffix = 1
                    alt_name = f"{base}__volume_{suffix}"
                    while alt_name in stage_materials or alt_name in materials:
                        suffix += 1
                        alt_name = f"{base}__volume_{suffix}"
                    materials[alt_name] = cycles_materials.CyclesMaterial(
                        params={}, volume=mapped_vol, has_surface=False,
                    )
                    mat_prim = _define_volume_material_prim(stage, stage_materials, alt_name)
                    bound_volume_inputs[alt_name] = mapped_vol
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat_prim)

        api = UsdGeom.PrimvarsAPI(prim)
        step_size = max(0.0, float(_scene_attr(cmds, shape, "stepSize", 0.0) or 0.0))
        if step_size > 0.0:
            api.CreatePrimvar(VOLUME_STEP_SIZE_PRIMVAR, Sdf.ValueTypeNames.Float,
                              UsdGeom.Tokens.constant).Set(step_size)

        step_scale = max(0.0, float(_scene_attr(cmds, shape, "stepScale", 1.0)
                                    if _scene_attr(cmds, shape, "stepScale", None) is not None else 1.0))
        if abs(step_scale - 1.0) > 1e-6:
            api.CreatePrimvar(VOLUME_STEP_SCALE_PRIMVAR, Sdf.ValueTypeNames.Float,
                              UsdGeom.Tokens.constant).Set(step_scale)

        padding = max(0.0, float(_scene_attr(cmds, shape, "volumePadding", 0.0) or 0.0))
        if padding > 0.0:
            api.CreatePrimvar(VOLUME_PADDING_PRIMVAR, Sdf.ValueTypeNames.Float,
                              UsdGeom.Tokens.constant).Set(padding)

        api.CreatePrimvar(VOLUME_OBJECT_SPACE_PRIMVAR, Sdf.ValueTypeNames.Bool,
                          UsdGeom.Tokens.constant).Set(False)

        if vel_grids:
            vel_fps = float(_scene_attr(cmds, shape, "velocityFps", 24.0) or 24.0)
            eff_vel_scale = vel_scale / vel_fps if vel_fps > 0.0 else vel_scale
            api.CreatePrimvar(VOLUME_VELOCITY_GRIDS_PRIMVAR, Sdf.ValueTypeNames.String,
                              UsdGeom.Tokens.constant).Set(" ".join(vel_grids))
            api.CreatePrimvar(VOLUME_VELOCITY_FPS_PRIMVAR, Sdf.ValueTypeNames.Float,
                              UsdGeom.Tokens.constant).Set(vel_fps)
            if abs(eff_vel_scale - 1.0) > 1e-6:
                api.CreatePrimvar(VOLUME_VELOCITY_SCALE_PRIMVAR, Sdf.ValueTypeNames.Float,
                                  UsdGeom.Tokens.constant).Set(eff_vel_scale)

    return warnings


def _stage_assets(stage):
    from pxr import Sdf

    for prim in stage.Traverse():
        for attr in prim.GetAttributes():
            if attr.GetTypeName() != Sdf.ValueTypeNames.Asset:
                continue
            value = attr.Get()
            if value is not None and value.path:
                yield attr, value


def _asset_file(value, usd_path):
    if value.resolvedPath:
        return value.resolvedPath
    if usd_path is not None and value.path.startswith(("./", "../")):
        return os.path.abspath(usd_path.parent / value.path)
    return value.path


def _asset_paths(stage, usd_path=None) -> list[str]:
    """Files stamped with a sequence frame, including unresolved local UDIM templates."""
    return sorted({_asset_file(value, usd_path) for _, value in _stage_assets(stage)})


def _keep_filtered_textures(stage, usd_path, lease):
    """Package and rewrite the stage's leased assets while the cache names are live."""
    from pxr import Sdf

    leased = lease.assets()
    if not leased:
        return []
    bindings = {}
    for attr, value in _stage_assets(stage):
        asset = _asset_file(value, usd_path)
        if asset in leased:
            bindings.setdefault(asset, []).append(attr)
    destination = usd_path.absolute().with_name(f"{usd_path.stem}_textures")
    warnings = []
    for asset, opinions in bindings.items():
        name = Path(asset).name
        tiles = set()
        if "<UDIM>" in name:
            for attr in opinions:
                tile_attr = attr.GetPrim().GetAttribute("inputs:tiles")
                if tile_attr:
                    tiles.update(tile_attr.Get() or ())
        try:
            lease.copy_asset(asset, destination, tiles)
        except OSError as exc:
            warnings.append(f"{asset}: could not preserve filtered texture ({exc}); "
                            "the kept USD still uses the texture cache path and breaks when the cache is cleared")
            continue
        value = Sdf.AssetPath(f"./{destination.name}/{name}")
        for attr in opinions:
            attr.Set(value)
    return warnings


def _author_render_settings(stage, camera_path: str, width: int, height: int, spp: int) -> str:
    from pxr import Gf, Sdf, UsdRender

    path, n = "/Render/SilicaCycles", 1
    while stage.GetPrimAtPath(path):
        path, n = f"/Render/SilicaCycles_{n}", n + 1
    settings = UsdRender.Settings.Define(stage, path)
    settings.CreateCameraRel().SetTargets([Sdf.Path(camera_path)])
    settings.CreateResolutionAttr(Gf.Vec2i(int(width), int(height)))
    settings.GetPrim().CreateAttribute("cycles:samples", Sdf.ValueTypeNames.Int, custom=True).Set(int(spp))
    stage.SetMetadata("renderSettingsPrimPath", path)
    return path


def _author_clay_override(stage) -> int:
    """Clay Override: every surface gets the clay material (mesh lights are bound to their
    emission afterwards). Returns how many prims were rebound."""
    from pxr import UsdGeom, UsdShade

    import cycles_materials

    root, n = "/SilicaClay", 1
    while stage.GetPrimAtPath(root):
        root, n = f"/SilicaClay_{n}", n + 1
    UsdGeom.Scope.Define(stage, root)
    material = UsdShade.Material.Define(stage, f"{root}/{root.lstrip('/')}")
    cycles_materials.author_networks(stage, {material.GetPrim().GetName(): dict(CLAY)})
    count = 0
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Gprim) and prim.GetTypeName() != "Volume":
            _bind_everywhere(prim, material)
            count += 1
    return count


# A proxy whose time does not follow Maya's frame (its time attribute not connected) shows one time code.
# Its reference gets this scale, so a shutter of up to one frame moves its file by under 1e-7 time codes.
CONSTANT_TIME_SCALE = 1e7


def proxy_layer_offset(code: float, codes_per_frame: float, frame: float, file_tcps: float,
                       root_tcps: float) -> tuple[float, float]:
    """(offset, scale) of the reference LayerOffset that makes a root layer read a proxy's file at
    code + codes_per_frame * (stage time - frame): MayaUSD shows the file at the proxy's time attribute, a
    linear function of Maya's frame (time1, an expression's offset or scale, or a constant when the
    attribute is not connected), and the root's time codes are Maya frames.

    USD maps file time l to stage time s = offset + scale * root_tcps / file_tcps * l (measured: the
    authored scale multiplies the tcps scaling). Solving s = frame + (l - code) / codes_per_frame:
    effective scale 1 / codes_per_frame, offset frame - code / codes_per_frame. A constant time
    (codes_per_frame 0) gets CONSTANT_TIME_SCALE."""
    effective = 1.0 / codes_per_frame if codes_per_frame > 0 else CONSTANT_TIME_SCALE
    return frame - code * effective, effective * file_tcps / root_tcps


_TIME_PROBES = 0  # > 0 while an export moves the scene's time


class _MovingTime:
    """While an export moves the scene's time and back: MayaUSD writing motion samples (three timeChanged per
    blurred frame, measured), or proxy_time_mapping's fallback when a DG-context read of a proxy's time
    disagrees with Maya's own evaluation (two)."""

    def __enter__(self):
        global _TIME_PROBES
        _TIME_PROBES += 1

    def __exit__(self, *_exc):
        global _TIME_PROBES
        _TIME_PROBES -= 1


@contextlib.contextmanager
def single_threaded(cmds):
    """Maya evaluates with one thread meanwhile, then with the thread count it had. Maya's multithreaded
    evaluation computes a skinned mesh's normals with float rounding that changes from one export to the next
    (character walk cycle, mayapy, 25 Nov 2026: 10% of the normal components differ by up to 6e-7, the points are
    identical), and a sequence frame's version hashes its exported stage: Skip Existing re-rendered every
    frame of a batch rerun and the first frames of a queue resume. With one thread three exports were
    byte-identical, at the same export time (0.16 s per blurred frame)."""
    try:
        threads = int(cmds.threadCount(query=True, numberOfThreads=True))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        threads = 0
    if threads <= 1:
        yield
        return
    cmds.threadCount(numberOfThreads=1)
    try:
        yield
    finally:
        cmds.threadCount(numberOfThreads=threads)


@contextlib.contextmanager
def without_cached_playback(cmds):
    """Maya's Cached Playback is off meanwhile, then on again if it was. With it on, GUI Maya keeps every frame
    a sequence export evaluates (character walk cycle, 25 Nov 2026: 21.7 MiB per frame, 4.1 GB after 186 frames, not
    released 30 s later); with it off the same export stayed flat (+7 MiB over 90 frames). Turning it back on
    starts an empty cache, which Maya fills again in the background. A batch Maya has no Cached Playback."""
    try:
        enabled = bool(cmds.evaluator(name="cache", query=True, enable=True))
    except (AttributeError, RuntimeError, TypeError):
        enabled = False
    if not enabled:
        yield
        return
    cmds.evaluator(name="cache", enable=False)
    try:
        yield
    finally:
        cmds.evaluator(name="cache", enable=True)


def probing_time() -> bool:
    """True while an export moves the scene's time and back (_MovingTime). Maya still sends timeChanged then,
    so Moldavite's listeners (Auto-IPR, the Cycles viewport) skip it: the frame they show has not changed."""
    return _TIME_PROBES > 0


def proxy_time_mapping(cmds, proxy: str, frame: float, motion_times=(), *, motion_pass=False) -> tuple[float, float]:
    """(time code at frame, time codes per frame) a mayaUsdProxyShape shows its file at: its outTime, MayaUSD's
    own evaluation of the time attribute, in Maya's time unit. Not connected: a constant; connected to
    time1.outTime: the frame. Anything else (an expression, a time warp) is read across the stage's motion
    window (motion_times) with DG-context reads (getAttr -time), which evaluate the time attribute at another
    time without moving the scene's time: no timeChanged. Measured 25 Nov 2026 (mayapy, film and ntsc,
    expressions frame + 5, frame * 0.5 + 5, time1.outTime + 5, unitConversion none): the context reads agree
    with MayaUSD at the frame and one frame later; currentTime -update false followed by getAttr returned the
    stale value (rate 0: the proxy froze under motion blur). The context read at the frame must equal outTime;
    if it does not, the scene's time moves to the window's endpoints with a full update and back (probing_time()
    is true meanwhile). The motion-vector fallback reads from the render frame to the next frame.
    A sharp frame (no motion_times), as every Auto-IPR export, reads the code alone."""
    plug = f"{proxy}.outTime"
    code = float(cmds.getAttr(plug))
    sources = cmds.listConnections(f"{proxy}.time", source=True, destination=False, plugs=True) or []
    if not sources:
        return code, 0.0
    times = sorted({float(t) for t in motion_times})
    if sources == ["time1.outTime"] or len(times) < 2:
        return code, 1.0
    first, last = times[0], times[-1]
    tolerance = 1e-6 * max(1.0, abs(code))
    if abs(float(cmds.getAttr(plug, time=frame)) - code) <= tolerance:
        return code, (float(cmds.getAttr(plug, time=last)) - float(cmds.getAttr(plug, time=first))) / (last - first)
    if motion_pass:
        first = frame
    endpoint_codes = {frame: code}
    with _MovingTime():
        try:
            for endpoint in (first, last):
                if endpoint != frame:
                    cmds.currentTime(endpoint, update=True)
                    endpoint_codes[endpoint] = float(cmds.getAttr(plug))
        finally:
            cmds.currentTime(frame, update=True)
    return code, (endpoint_codes[last] - endpoint_codes[first]) / (last - first)


def _retime_proxy_references(root, fps: float, frame: float, proxies) -> tuple[int, list[str]]:
    """Read every USD proxy's file at the time code it shows in Maya. MayaUSD exports a mayaUsdProxyShape as
    a prim that references (or payloads) its file; the proxy shows the file at time code = its time
    attribute in Maya's time unit, whatever the file's timeCodesPerSecond (measured: 24 and 30 fps scenes,
    a 30 tcps asset; time connected to time1 gives the frame number). A USD reference scales time by
    root tcps / file tcps instead (a 30 tcps file in a 24 tcps root was read at frame * 1.25). The root
    layer gets Maya's frame rate, so its time codes are Maya frames, and each proxy's references the
    LayerOffset of proxy_layer_offset.

    proxies: (prim path, time code at frame, time codes per frame) per proxy; only their prims are
    searched. Returns the number of references and payloads retimed and warnings."""
    from pxr import Sdf

    root.timeCodesPerSecond = root.framesPerSecond = fps
    count, warnings = 0, []

    def file_tcps(asset_path: str) -> float:
        layer = Sdf.Layer.FindOrOpen(Sdf.ComputeAssetPathRelativeToLayer(root, asset_path))
        if layer is None:
            return fps
        if layer.HasTimeCodesPerSecond():
            return layer.timeCodesPerSecond
        return layer.framesPerSecond if layer.HasFramesPerSecond() else 24.0

    for proxy_path, code, per_frame in proxies:
        path = Sdf.Path(proxy_path)
        if not root.GetPrimAtPath(path):
            continue
        if per_frame < 0:
            warnings.append(f"{proxy_path}: its time runs backwards; Cycles reads it at time code {code:g} "
                            "for the whole shutter")
            per_frame = 0.0
        specs = []
        root.Traverse(path, lambda p: specs.append(root.GetPrimAtPath(p)) if p.IsPrimPath() else None)
        for spec in specs:
            for list_name, kind in (("referenceList", Sdf.Reference), ("payloadList", Sdf.Payload)):
                items = getattr(spec, list_name)
                for op in ("explicitItems", "prependedItems", "appendedItems"):
                    current = list(getattr(items, op))
                    if not current or not any(item.assetPath for item in current):
                        continue
                    retimed = []
                    for item in current:
                        if item.assetPath:
                            offset = Sdf.LayerOffset(*proxy_layer_offset(code, per_frame, frame,
                                                                        file_tcps(item.assetPath), fps))
                            item = kind(item.assetPath, item.primPath, offset,
                                        *((item.customData,) if kind is Sdf.Reference else ()))
                            count += 1
                        retimed.append(item)
                    setattr(items, op, retimed)
    return count, warnings


def assigned_color_management_warning(stage, materials_by_path):
    """Report the rendering-space mismatch only for networks bound to exported geometry."""
    from pxr import Usd, UsdGeom, UsdShade

    import cycles_materials

    warnings = {path: warning for path, material in materials_by_path.items()
                if (warning := cycles_materials.color_management_warning((material,)))}
    if warnings:
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.GetTypeName() not in _USD_GEOMETRY or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible":
                continue
            binding = UsdShade.MaterialBindingAPI(prim)
            subsets = [subset for subset in binding.GetMaterialBindSubsets()
                       if subset.GetIndicesAttr().Get(Usd.TimeCode.EarliestTime())]
            bindings = [UsdShade.MaterialBindingAPI(subset.GetPrim()) for subset in subsets]
            mesh = UsdGeom.Mesh(prim)
            if not (mesh and subsets and binding.GetMaterialBindSubsetsFamilyType() == UsdGeom.Tokens.partition):
                bindings.append(binding)
            for api in bindings:
                material, _ = api.ComputeBoundMaterial(UsdShade.Tokens.full)
                if material and (warning := warnings.get(str(material.GetPath()))):
                    return warning
    return None


def _author_animated_light_transforms(cmds, stage, rendered_lights: list[dict], authored: list[dict],
                                      motion_times: tuple[float, ...]) -> None:
    """Author time-sampled transforms for Maya lights whose world matrix varies across a range export."""
    if len(motion_times) <= 1 or not authored:
        return
    from pxr import Usd, UsdGeom

    import maya_usd_lights

    by_shape = {entry["shape"]: entry for entry in rendered_lights}
    for item in authored:
        entry = by_shape.get(item["shape"])
        if entry is None:
            continue
        transform = entry.get("transform") or item["shape"]
        try:
            sampled = [list(cmds.getAttr(f"{transform}.worldMatrix[0]", time=t)) for t in motion_times]
        except Exception:
            continue
        if not sampled or all(m == sampled[0] for m in sampled[1:]):
            continue
        prim = stage.GetPrimAtPath(item["prim"])
        if not prim:
            continue
        light = maya_usd_lights.usdlux_for_maya_light(
            entry["kind"], entry.get("attrs") or {}, entry.get("camera_enabled", True)
        )
        if light is None:
            continue
        base_radius = float(light.inputs.get("radius", 0.0))
        xform = UsdGeom.Xformable(prim)
        ops = xform.GetOrderedXformOps()
        op = ops[0] if ops else xform.AddTransformOp()
        op.GetAttr().Clear()
        radius_attr = prim.GetAttribute("inputs:radius") if light.usd_type == "DiskLight" else None
        if radius_attr:
            radius_attr.Clear()
        for t, raw_m in zip(motion_times, sampled):
            tc = Usd.TimeCode(t)
            op.Set(maya_usd_lights._light_transform(light, entry["kind"], raw_m), tc)
            if radius_attr:
                radius_attr.Set(maya_usd_lights.disk_world_radius(base_radius, raw_m), tc)


@contextlib.contextmanager
def _bifrost_export_guard(cmds, enabled: bool):
    """Select the Bifrost writer mode that does not require exposed compound ports.

    The Autodesk writer reads this optionVar during mayaUSDExport. Restore its exact
    previous value (or absence) even when MayaUSD raises.
    """
    if not enabled:
        yield
        return
    name = "BifrostExportPluginOptionVar"
    existed = bool(cmds.optionVar(exists=name))
    previous = cmds.optionVar(query=name) if existed else None
    try:
        settings = json.loads(previous) if previous else {}
        if not isinstance(settings, dict):
            settings = {}
    except (TypeError, ValueError):
        settings = {}
    settings.update({"mode": ["Arnold Procedural", "Bifrost Dynamic Payload"],
                     "terminalsOnly": False, "verbosityLevel": ["ErrorsOnly"],
                     "exportTimelineInfo": False})
    cmds.optionVar(stringValue=(name, json.dumps(settings)))
    try:
        yield
    finally:
        if existed:
            cmds.optionVar(stringValue=(name, previous))
        else:
            cmds.optionVar(remove=name)


def export_stage(cmds, usd_path: Path, *, camera: str, width: int, height: int, spp: int,
                 enable_dof: bool = True, shading_mode: str = "full_pathtracing",
                 enable_shadows: bool = True, shutter: float = 0.0, shutter_offset: float = 0.0,
                 motion_pass: bool = False, keep_usd: bool = False,
                 frames=None, by_frame: int = 1) -> dict:
    """Write the stage silica-cycles-render reads. Returns a report with the camera prim, materials,
    lights and every warning about what Cycles does not reproduce. shading_mode "clay_override"
    binds the clay material to every surface. Render stats, shadow
    catchers, holdouts and enable_shadows (the Render Settings switch) become object primvars
    (_author_object_flags).

    USD proxies (mayaUsdProxyShape) stay references to their files, retimed so the driver reads them at
    Maya's frame (_retime_proxy_references); the report's time is then the frame (the driver's --time),
    as with motion samples. Without either it stays None: the stage holds the frame's values as defaults.

    For a positive shutter, motion blur spans [frame + shutter_offset, frame + shutter_offset + shutter].
    MayaUSD writes time samples at the window's start, middle and end for transforms, the camera
    and deforming meshes. aiMeshLight emitters use the light's matrix at the same times.
    The driver reads those steps with --time, --shutter and, when nonzero, --shutter-offset.
    For the sharp-frame motion pass, the three samples are the previous, current and next frame."""
    from pxr import Usd, UsdGeom

    import cycles_materials
    import maya_usd_lights

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    cam_shape = _camera_shape(cmds, camera)
    cam_transform = (cmds.listRelatives(cam_shape, parent=True) or [cam_shape])[0]
    usd_path = Path(usd_path)
    usd_path.parent.mkdir(parents=True, exist_ok=True)
    shutter = min(max(float(shutter), 0.0), 1.0)
    frame, motion, motion_times = None, {}, ()
    if frames is not None:
        chunk_frames = tuple(frames)
        if not chunk_frames:
            raise ValueError("frames must not be empty")
        frame = float(chunk_frames[0])
        motion, motion_times = range_motion_options(
            chunk_frames, by_frame=by_frame, shutter=shutter,
            shutter_offset=shutter_offset, motion_pass=motion_pass,
        )
    elif shutter > 0 or motion_pass:
        frame = float(cmds.currentTime(query=True))
        offsets = shutter_sample_offsets(shutter_offset, shutter) if shutter > 0 else (-1.0, 0.0, 1.0)
        motion = {"frameRange": (frame, frame), "frameSample": list(offsets)}
        if max(abs(offset) for offset in offsets) >= 1.0:
            # Anchor the offsets at the render frame, even at subframes. MayaUSD warns if an offset reaches the
            # stride (it still writes the sample): the vector pass's +-1 and a 1-frame shutter's Start or End.
            motion["frameStride"] = 2.0
        motion_times = tuple(frame + offset for offset in offsets)
    import cycles_bifrost

    bifrost_shapes = cycles_bifrost.list_bifrost_shapes(cmds)
    with _bifrost_export_guard(cmds, bool(bifrost_shapes)), \
            (_MovingTime() if motion else contextlib.nullcontext()):  # MayaUSD moves the time
        if frames is not None and float(cmds.currentTime(query=True)) != frame:
            cmds.currentTime(frame, edit=True)
        cmds.mayaUSDExport(
            file=str(usd_path), excludeExportTypes=["Lights"], shadingMode="useRegistry",
            convertMaterialsTo=["UsdPreviewSurface"], exportUVs=True, mergeTransformAndShape=True,
            exportDisplayColor=True, defaultCameras=cam_transform.split("|")[-1] in _STARTUP_CAMERAS,
            # This multi-root render stage is read by explicit prim path. With the legacy
            # scope rules or a default prim, MayaUSD can put materials below a scene object.
            legacyMaterialScope=False, materialsScopeName=MATERIALS_SCOPE_NAME, defaultPrim="None",
            writeDefaults=True,
            # Moldavite authors lights, curves and volumes in Maya's internal unit (cm). MayaUSD would otherwise
            # write the stage in the scene's UI unit (metersPerUnit 1 in a metre scene: lights 100x too far).
            unit="cm",
            # Each DAG instance becomes its own prim. MayaUSD cannot bind
            # materials on instance prototypes, and every instance gets its own Cryptomatte name.
            exportInstances=False,
            # Stay in the active render layer (MayaUSD's default switches to the master layer); its
            # membership is applied below by _hide_unrendered.
            renderLayerMode="currentLayer",
            # Polygon meshes with Maya's per face-vertex normals: MayaUSD writes normals only for
            # this scheme. Its default (catmullClark, left unauthored) gave no normals, and hdCycles
            # smoothed every hard edge. Smooth-preview meshes are switched back by _author_subdivision.
            defaultMeshScheme="none",
            **motion,
        )
        if frames is not None and float(cmds.currentTime(query=True)) != frame:
            cmds.currentTime(frame, edit=True)
    stage = Usd.Stage.Open(str(usd_path))
    if motion_times:
        import maya.api.OpenMaya as om2
        fps = om2.MTime(1.0, om2.MTime.kSeconds).asUnits(om2.MTime.uiUnit())
        stage.GetRootLayer().timeCodesPerSecond = stage.GetRootLayer().framesPerSecond = fps
    proxies = cmds.ls(type="mayaUsdProxyShape", long=True) or []
    proxy_warnings = []
    if proxies:  # a stage without proxies stays as MayaUSD wrote it
        import maya.api.OpenMaya as om2

        fps = om2.MTime(1.0, om2.MTime.kSeconds).asUnits(om2.MTime.uiUnit())
        current = float(cmds.currentTime(query=True))
        mapping = [(_usd_path_of(cmds, proxy),
                    *proxy_time_mapping(cmds, proxy, current, motion_times, motion_pass=motion_pass and shutter == 0))
                   for proxy in proxies]
        retimed, proxy_warnings = _retime_proxy_references(stage.GetRootLayer(), fps, current, mapping)
        if retimed and frame is None:
            frame = current
    time = Usd.TimeCode(frame) if motion_times else None
    if motion_times:
        from pxr import Sdf
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Points):
                UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    MOTION_FPS_PRIMVAR, Sdf.ValueTypeNames.Float, UsdGeom.Tokens.constant).Set(fps)
    camera_path = _usd_path_of(cmds, cam_shape)
    camera_prim = stage.GetPrimAtPath(camera_path)
    if not camera_prim:
        raise RuntimeError(f"Cycles render: MayaUSD did not export camera {cam_shape} (expected {camera_path})")
    if not camera_prim.IsA(UsdGeom.Camera):
        raise RuntimeError(f"Cycles render: expected a UsdGeom.Camera for {cam_shape} at {camera_path}, "
                           f"found {camera_prim.GetTypeName() or 'an untyped prim'}")
    camera_path, camera_warning = _fit_camera(cmds, stage, cam_shape, camera_path, width, height,
                                             enable_dof, time, motion_times)
    hidden = _hide_unrendered(cmds, stage)
    clay = str(shading_mode).lower() == "clay_override"
    materials, material_warnings = cycles_materials.scene_materials(cmds, motion_blur=shutter > 0)
    binding_warnings = _author_mesh_material_bindings(cmds, stage, materials, time)
    if motion_times:
        binding_warnings += _author_mesh_velocities(cmds, stage, fps, time)
    # The clay override replaces the materials and their displacement.
    displaced = set() if clay else displaced_shapes(cmds, materials)
    per_mesh, displacement_warnings = ([], []) if clay else apply_arnold_shape_displacement(cmds, materials)
    subdivided, mesh_warnings = _author_subdivision(cmds, stage, time, displaced)
    shape_warn_seen: set = set()
    shape_unsupported_warnings: list[str] = []
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        uuid = (cmds.ls(shape, uuid=True) or [shape])[0]
        if uuid not in shape_warn_seen:
            shape_warn_seen.add(uuid)
            shape_unsupported_warnings.extend(arnold_shape_warnings(cmds, shape))
    mesh_warnings = [*binding_warnings, *mesh_warnings, *displacement_warnings, *shape_unsupported_warnings]
    _author_displacement_primvars(cmds, stage, per_mesh)
    _author_mtoa_user_data_primvars(cmds, stage)
    curve_warnings = _author_curve_shapes(
        cmds, stage, materials=materials, material_warnings=material_warnings, clay=clay, frame=time,
    )
    import cycles_fluid

    volume_warnings = author_volume_shapes(
        cmds, stage, materials=materials, material_warnings=material_warnings, clay=clay,
        frame=frame if frame is not None else time,
    )
    bifrost_warnings: list[str] = []
    if bifrost_shapes:
        import cycles_bifrost

        bifrost_warnings = cycles_bifrost.author_bifrost_shapes(
            cmds, stage, usd_path=usd_path, materials=materials, material_warnings=material_warnings,
            clay=clay, frame=frame if frame is not None else time, motion_times=motion_times,
        )
    import cycles_particles

    particle_warnings = cycles_particles.author_particle_shapes(cmds, stage, camera_path=camera_path)
    volume_warnings.extend(cycles_fluid.author_fluid_shapes(
        cmds, stage, materials=materials, material_warnings=material_warnings, clay=clay,
        frame=frame if frame is not None else time,
    ))
    networks = cycles_materials.author_networks(stage, materials)
    if clay:
        _author_clay_override(stage)
    scene_paths = _visible_maya_scene_paths(cmds)
    receivers, prototype_sources, source_cache = set(), {}, {}
    for path in scene_paths[0]:
        prim = _stage_shape_prim(cmds, stage, path)
        if prim:
            kind = prim.GetTypeName()
            if kind in _USD_GEOMETRY:
                receivers.add(path)
            elif kind == "PointInstancer":
                prototype_sources.update(_point_instancer_link_sources(cmds, path, prim, source_cache))
    mesh_warnings += _bind_prototype_materials(cmds, stage, prototype_sources)
    flagged, object_warnings = _author_object_flags(cmds, stage, enable_shadows=enable_shadows, clay=clay,
                                                  prototype_sources=prototype_sources)
    globals_node = "silicaGlobals"  # silica_maya.GLOBALS_NODE
    fallback_sky = (cmds.objExists(globals_node)
                    and cmds.attributeQuery("fallbackIgnoresMeshLights", node=globals_node, exists=True)
                    and bool(cmds.getAttr(f"{globals_node}.fallbackIgnoresMeshLights")))
    emitters, emissive_meshes = {}, set()
    mesh_light_groups, mesh_light_warnings = _author_mesh_lights(
        cmds, stage, fallback_sky=fallback_sky, motion_times=motion_times,
        emitter_paths=emitters, emissive_meshes=emissive_meshes)
    rendered_lights = _rendered_lights(cmds)
    lights = maya_usd_lights.author_lights(stage, rendered_lights)
    if frames is not None:
        _author_animated_light_transforms(cmds, stage, rendered_lights, lights["authored"], motion_times)
    emitters.update((entry["shape"], entry["prim"]) for entry in lights["authored"]
                    if entry["type"] in _HDCYCLES_LIGHT_TYPES)
    link_warnings = []
    link_index = _DagIndex(cmds)
    link_lights = emitters.keys() | emissive_meshes
    closure = link_closure(cmds, link_lights, receivers, emissive_meshes=emissive_meshes,
                           prototype_sources=prototype_sources, index=link_index, warnings=link_warnings)
    # Read castsShadows once for both: the closure and the collections.
    casting = (_shadow_blockers(cmds, receivers.union(*prototype_sources.values())) if enable_shadows else None)
    shadows = (shadow_link_closure(cmds, link_lights, receivers, emissive_meshes=emissive_meshes,
                                   prototype_sources=prototype_sources, index=link_index, warnings=link_warnings,
                                   casting=casting, illumination=closure)
               if enable_shadows else None)
    author_light_collections(cmds, stage, closure, emitters, receivers, prototype_sources=prototype_sources,
                             casting=casting,
                             shadow_closure=shadows, warnings=link_warnings)
    settings = _author_render_settings(stage, camera_path, width, height, spp)
    lease = cycles_texture_cache.current_lease()
    texture_warnings = _keep_filtered_textures(stage, usd_path, lease) if keep_usd and lease is not None else []
    stage.GetRootLayer().Save()
    warnings = {**{f"material {k}": v for k, v in material_warnings.items()},
                **{f"light {k}": v for k, v in lights["warnings"].items()}}
    if texture_warnings:
        warnings["kept textures"] = texture_warnings
    if not clay and getattr(materials, "shader_motion_warning", None):
        warnings["shader motion blur"] = [materials.shader_motion_warning]
    if not clay:
        authored = {path.rsplit("/", 1)[0]: materials[name] for name, path in networks.items()}
        if warning := assigned_color_management_warning(stage, authored):
            warnings["color management"] = [warning]
    cam_warnings = ([camera_warning] if camera_warning else []) + arnold_camera_warnings(cmds, cam_shape)
    if cam_warnings:
        warnings[f"camera {cam_shape}"] = cam_warnings
    options_warnings = arnold_options_warnings(cmds)
    if options_warnings:
        warnings["arnold options"] = options_warnings
    if curve_warnings:
        warnings["curves"] = curve_warnings
    if volume_warnings:
        warnings["volumes"] = volume_warnings
    if particle_warnings:
        warnings["particles"] = particle_warnings
    if proxy_warnings:
        warnings["usd proxies"] = proxy_warnings
    if bifrost_warnings:
        warnings["bifrost"] = bifrost_warnings
    if mesh_light_warnings:
        warnings["mesh lights"] = mesh_light_warnings
    if object_warnings:
        warnings["objects"] = object_warnings
    if mesh_warnings:
        warnings["meshes"] = mesh_warnings
    # The shared light writers still supply their old defaultLightSet-only diagnostic.
    old_link_warning = "light linking is not translated: the light illuminates every object"
    for key, messages in list(warnings.items()):
        if key.startswith("light ") or key == "mesh lights":
            messages = [msg for msg in messages
                        if msg != old_link_warning and not msg.endswith(f": {old_link_warning}")]
            if messages:
                warnings[key] = messages
            else:
                del warnings[key]
    try:
        unsupported = scene_warnings(cmds, stage=stage, enable_shadows=enable_shadows, frame=time,
                                     scene_paths=scene_paths, link_warnings=link_warnings, index=link_index)
    except Exception as exc:  # a warning helper never fails a render
        unsupported = [*link_warnings, f"/: Cycles scene warning checks could not finish ({exc}). "
                       "Cycles renders the exported stage"]
    if unsupported:
        warnings["scene"] = unsupported
    light_groups = sorted({e["light_group"] for e in lights["authored"] if e.get("light_group")}
                          | set(mesh_light_groups))
    return {"usd": str(usd_path), "camera": camera_path, "settings": settings, "materials": networks,
            "time": frame, "shutter": shutter,
            "hidden_prims": hidden, "flagged_prims": flagged, "subdivided_meshes": subdivided,
            "light_groups": light_groups, "assets": _asset_paths(stage, usd_path),
            "lights": lights["authored"], "skipped_lights": lights["skipped"], "warnings": warnings}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def driver_outputs(meta: dict, *, denoise: bool = False) -> list[str]:
    """--output KIND=PATH arguments for the paths in a single_frame_meta."""
    outputs = [f"beauty={meta['exr']}"]
    for name, path in meta["aov_paths"].items():
        outputs.append(f"{AOV_KINDS[name]}={path}")
    for group, path in meta["light_group_paths"].items():
        outputs.append(f"lg:{group}={path}")
    if denoise:
        outputs.append(f"denoised={pipeline.denoised_exr_path(Path(meta['exr']))}")
    return outputs


def integrator_settings(cfg: dict) -> dict:
    """Render Settings as Cycles integrator values, the one rule the final-frame driver
    (driver_command) and the Cycles viewport (silica_viewport) share:
    diffuse / glossy depth -> diffuse / glossy bounces; the larger of (reflection-gated) glossy
    and mirror depth -> transmission bounces; volume depth (from Arnold's GIVolumeDepth, default 0
    = single scattering) -> max_volume_bounce 1:1 (Cycles sets kintegrator->max_volume_bounce =
    max_volume_bounce + 1, so 0 is single scattering); total bounces is the largest of the
    individual limits and max depth. Turning off GI, reflections or refractions zeros their
    respective diffuse, glossy or transmission limits. Direct Lighting Only zeros all bounce limits.
    Adaptive error sets the noise threshold (0 = off). Sample clamping
    -> direct and indirect clamp (0 = off).

    Returns max_bounce, max_diffuse_bounce, max_glossy_bounce, max_transmission_bounce,
    max_volume_bounce, adaptive_threshold and clamp (Cycles integrator socket names, clamp for both
    sample_clamp_*)."""
    direct_only = str(cfg.get("shading_mode", "full_pathtracing")).lower() == "direct_only"
    gi = bool(cfg.get("enable_gi", True)) and not direct_only
    reflections = bool(cfg.get("enable_reflections", True)) and not direct_only
    refractions = bool(cfg.get("enable_refractions", True)) and not direct_only
    diffuse = int(cfg["max_diffuse_depth"]) if gi else 0
    glossy = int(cfg["max_glossy_depth"]) if reflections else 0
    transmission = max(glossy, int(cfg["max_mirror_depth"])) if refractions else 0
    volume = max(0, int(cfg.get("max_volume_depth", 0))) if gi else 0
    total = max(int(cfg["max_depth"]), diffuse, glossy, transmission, volume) if (gi or reflections or refractions) else 0
    clamp = float(cfg["sample_clamping_value"]) if cfg["sample_clamping"] else 0.0
    return {"max_bounce": total, "max_diffuse_bounce": diffuse, "max_glossy_bounce": glossy,
            "max_transmission_bounce": transmission, "max_volume_bounce": volume,
            "adaptive_threshold": float(cfg["adaptive_error"]) if cfg["adaptive"] else 0.0,
            "clamp": max(0.0, clamp)}


def driver_command(install: CyclesInstall, usd: Path, meta: dict, cfg: dict, camera_path: str,
                   stats: Path | None = None, device: str = "METAL", *,
                   sequence_frame: int | None = None, ipr: bool = False,
                   ocio_config: str | None = None,
                   bvh: str | None = None,
                   motion_pass: bool = False,
                   denoiser: str | None = None,
                   upscale: float | None = None) -> list[str]:
    """The silica-cycles-render command for a frame; Render Settings map to Cycles with
    integrator_settings. meta["region"] (x0, y0, x1, y1 in image pixels, top-left origin, as the
    Frame Buffer gives it) renders only that window. On a sampled stage meta["time"] is the
    render frame export_stage wrote (report["time"]). sequence_frame is the integer frame number
    used for seeding final stills and sequences, including sharp frames. bvh, when set ("static"
    or "dynamic"), appends --bvh TYPE for the driver. denoiser="metalfx" writes only the denoised
    output (required when upscale > 1)."""
    if bvh is not None and bvh not in BVH_TYPES:
        raise ValueError(f"unknown bvh type {bvh!r}; expected one of {BVH_TYPES}")
    if denoiser is not None and denoiser not in DENOISER_TYPES:
        raise ValueError(f"unknown denoiser {denoiser!r}; expected one of {DENOISER_TYPES}")
    if upscale is not None:
        upscale_val = float(upscale)
        if not (1.0 <= upscale_val <= 3.0):
            raise ValueError(f"upscale must be between 1 and 3, got {upscale!r}")
        if upscale_val > 1.0 and denoiser != "metalfx":
            raise ValueError("upscale > 1 requires denoiser='metalfx'")
    if motion_pass and meta.get("time") is None:
        raise ValueError("motion_pass requires meta['time']")
    rule = integrator_settings(cfg)
    cmd = [str(install.driver), "--quiet", "--input", str(usd), "--camera", camera_path,
           "--width", str(meta["width"]), "--height", str(meta["height"]), "--samples", str(meta["spp"]),
           "--max-bounces", str(rule["max_bounce"]), "--diffuse-bounces", str(rule["max_diffuse_bounce"]),
           "--glossy-bounces", str(rule["max_glossy_bounce"]),
           "--transmission-bounces", str(rule["max_transmission_bounce"]),
           "--volume-bounces", str(rule["max_volume_bounce"]),
           "--adaptive-threshold", str(rule["adaptive_threshold"]),
           "--device", device]
    effective_ocio = ocio_config if ocio_config is not None else cfg.get("cycles_ocio_config")
    if effective_ocio:
        cmd += ["--ocio-config", str(effective_ocio)]
    if bvh is not None:
        cmd += ["--bvh", bvh]
    if rule["clamp"] > 0:
        clamp = str(rule["clamp"])
        cmd += ["--clamp-direct", clamp, "--clamp-indirect", clamp]
    if cfg["transparent_background"]:
        cmd.append("--transparent")
    filter_type = cfg.get("pixel_filter_type", PIXEL_FILTER_TYPES[0])
    if filter_type != PIXEL_FILTER_TYPES[0]:
        cmd += ["--filter-type", filter_type]
    filter_width = float(cfg.get("pixel_filter_width", DEFAULT_PIXEL_FILTER_WIDTH))
    if filter_width != DEFAULT_PIXEL_FILTER_WIDTH:
        cmd += ["--filter-width", str(filter_width)]
    seed = int(cfg.get("sampling_seed", 0))
    # Queue payloads without a sampling_seed predate the per-frame sampling pattern.
    if sequence_frame is not None and "sampling_seed" in cfg and not cfg.get("lock_sampling_pattern", False):
        # An odd multiplier spreads nearby frame numbers across the signed 31-bit seed range.
        seed = (seed + sequence_frame * 0x9E3779B1) & 0x7FFFFFFF
    if seed:
        cmd += ["--seed", str(seed)]
    time_limit = float(cfg.get("render_time_limit_seconds", 0))
    if time_limit > 0 and not ipr:
        cmd += ["--time-limit", str(time_limit)]
    if meta.get("region"):
        cmd += ["--region", *(str(int(v)) for v in meta["region"])]
    shutter_offset, shutter = motion_window(cfg)
    use_motion_pass = bool(motion_pass) or ("motionvec" in meta["aov_paths"])
    # A stage with motion samples or USD proxies (export_stage's report["time"]) is read at the frame;
    # otherwise the driver reads its default values.
    if meta.get("time") is not None:
        cmd += ["--time", f"{float(meta['time']):.9g}"]
        if shutter > 0 and not use_motion_pass:
            cmd += ["--shutter", f"{shutter:g}"]
            if shutter_offset:
                cmd += ["--shutter-offset", f"{shutter_offset:g}"]
    if use_motion_pass:
        cmd.append("--motion-pass")
    if stats is not None:
        cmd += ["--stats", str(stats)]
    if denoiser == "metalfx":
        cmd += ["--denoiser", "metalfx"]
        if upscale is not None:
            cmd += ["--upscale", f"{float(upscale):g}"]
        cmd += ["--output", f"denoised={meta['exr']}"]
        return cmd
    if denoiser == "oidn":
        cmd += ["--denoiser", "oidn"]
        if upscale is not None:
            cmd += ["--upscale", f"{float(upscale):g}"]
    denoise = (denoiser == "oidn") or (not ipr and pipeline.wants_denoise(cfg))
    use_final_metalfx = (
        denoise
        and denoiser is None
        and str(cfg.get("final_denoiser", "oidn")).lower() == "metalfx"
    )
    if denoise:
        if use_final_metalfx:
            cmd += ["--denoiser", "metalfx"]
        else:
            cmd += ["--denoise-quality", cfg.get("oidn_quality", "high"),
                    "--denoise-device", cfg.get("oidn_device", "auto"),
                    "--denoise-prefilter", "accurate" if cfg.get("oidn_clean_aux", True) else "fast",
                    "--denoise-guides", "albedo-normal" if denoise_guided(cfg, meta["aov_paths"]) else "none"]
    for output in driver_outputs(meta, denoise=denoise):
        cmd += ["--output", output]
    return cmd


def denoise_guided(cfg: dict, aov_names) -> bool:
    """Whether OIDN gets albedo and normal guides: "Use AOVs" is on and both AOVs are exported, as
    before the driver denoised. Measured on a character scene and a golden scene (25 Nov 2026): the guides,
    which Cycles prefilters, cost about 0.45 s more per 1280x720 frame than colour only and gain at
    most a few percent of error against a 1024 spp reference, so they stay opt-in."""
    if str(cfg.get("final_denoiser", "oidn")).lower() == "metalfx":
        return False
    return bool(cfg.get("oidn_use_aovs", True)) and {"albedo", "normal"} <= set(aov_names)


def raw_retry_command(command: list[str], returncode: int) -> list[str] | None:
    """Retry a still without denoising if the driver did not finish writing the raw passes."""
    if returncode not in (4, 5) and returncode >= 0:
        return None
    skipped = set()
    for i, arg in enumerate(command[:-1]):
        if (
            arg == "--denoiser"
            or arg.startswith("--denoise-")
            or (arg == "--output" and command[i + 1].startswith("denoised="))
        ):
            skipped.update((i, i + 1))
    return [arg for i, arg in enumerate(command) if i not in skipped] if skipped else None


def prepare_cycles_job(
    output_exr: str | None = None,
    width: int | None = None,
    height: int | None = None,
    spp: int | None = None,
    camera: str | None = None,
    denoise_png: bool | None = None,
    export_aovs: bool | None = None,
    export_light_groups: bool | None = None,
    tonemap: str | None = None,
    exposure: float | None = None,
    exec_mode: str | None = None,
    panel: str | None = None,
    keep_usd: bool = False,
    region: tuple[int, int, int, int] | None = None,
    image_format: str | None = None,
    image_quality: int | None = None,
    keep_exr: bool | None = None,
    adaptive: bool | None = None,
    usd_path: str | Path | None = None,
    install: CyclesInstall | None = None,
    warn_once: bool = False,
    enable_motion_blur: bool | None = None,
    motion_pass: bool = False,
    preview_session: CyclesPreviewSession | None = None,
    frames=None,
    by_frame: int = 1,
) -> tuple[list[str], dict, dict]:
    """Export the current frame's stage (main thread) and return (driver command, environment,
    meta).

    meta includes the stage path ("usd", removed by the caller
    unless keep_usd) and meta["cycles"]: what command_for needs to render the frame again with
    other outputs, size or samples (the Frame Buffer's staged outputs and IPR previews), the files
    the stage points at, plus the warnings about what Cycles does not reproduce. The stage goes to usd_path, by default
    ``<stem>.cycles.usd`` next to the EXR. warn_once prints only warnings not printed before in
    this session (Auto-IPR). Final jobs seed from the current frame rounded to an integer. A
    preview_session fixes the seed for its requests and disables the final-frame time limit.
    """
    from maya import cmds

    import silica_maya as silica

    t0 = time.time()
    install = require_install(install)
    cfg, meta = silica.single_frame_meta(
        output_exr=output_exr, width=width, height=height, spp=spp, camera=camera, denoise_png=denoise_png,
        export_aovs=export_aovs, tonemap=tonemap, exposure=exposure, exec_mode=exec_mode, panel=panel,
        region=region, image_format=image_format, image_quality=image_quality,
        keep_exr=keep_exr, export_light_groups=export_light_groups,
    )
    cfg = {**cfg, "denoise": meta["denoise"]}
    if adaptive is not None:
        cfg = {**cfg, "adaptive": bool(adaptive)}
    if enable_motion_blur is not None:  # IPR renders sharp frames
        cfg = {**cfg, "enable_motion_blur": bool(enable_motion_blur)}
    sequence_frame = None
    if preview_session is None:
        sequence_frame = round(cmds.currentTime(q=True))
    else:
        cfg = {**cfg, "sampling_seed": preview_session.sampling_seed(cfg.get("sampling_seed", 0))}
    warnings: dict = {}
    # Only a real shutter blurs: Motion Blur on with a 0 shutter renders sharp frames, the way Arnold
    # users get vectors, so motionvec stays.
    shutter_offset, shutter = motion_window(cfg)
    names, dropped = supported_aovs(meta["aov_paths"], enable_motion_blur=shutter > 0)
    if dropped:
        warnings["aovs"] = dropped
        meta["aov_paths"] = {k: v for k, v in meta["aov_paths"].items() if k in names}
    for path in (*meta["aov_paths"].values(), *meta["light_group_paths"].values()):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    output_path = Path(meta["exr"])
    usd = Path(usd_path) if usd_path else output_path.with_suffix(".cycles.usd")
    sharp_motion_pass = bool(motion_pass) and shutter == 0
    texture_lease = cycles_texture_cache.TextureLease()
    try:
        with texture_lease.collect():
            report = export_stage(cmds, usd, camera=meta["camera"], width=meta["width"], height=meta["height"],
                                  spp=meta["spp"], enable_dof=cfg["enable_dof"], shading_mode=cfg["shading_mode"],
                                  enable_shadows=cfg.get("enable_shadows", True), shutter=shutter,
                                  shutter_offset=shutter_offset,
                                  motion_pass=sharp_motion_pass or ("motionvec" in names), keep_usd=keep_usd,
                                  frames=frames, by_frame=by_frame)
        texture_lease.update_assets(report["assets"])
        meta["time"] = report["time"]
        warnings.update(report["warnings"])
        ocio_path, ocio_warning = resolve_maya_ocio_config(cmds)
        if ocio_warning:
            warnings.setdefault("color management", []).append(ocio_warning)
        if ocio_path:
            cfg = {**cfg, "cycles_ocio_config": ocio_path}
        display_ctx = resolve_maya_display_context(
            cmds, ocio_config=ocio_path, ocio_fallback_rec709=bool(ocio_warning),
        )
        empty = sorted(set(meta["light_group_paths"]) - set(report["light_groups"]))
        if empty:
            warnings["light groups"] = [f"no light Cycles renders is in group '{g}'; its layer is black"
                                        for g in empty]
        device = device_for(meta["mode"])
        stats = output_path.with_suffix(".cycles.json")
        cmd = driver_command(install, usd, meta, cfg, report["camera"], stats=stats, device=device,
                             sequence_frame=sequence_frame, ipr=preview_session is not None,
                             motion_pass=sharp_motion_pass)
    except BaseException:
        texture_lease.close()
        if not keep_usd:
            usd.unlink(missing_ok=True)
        raise
    meta.update(engine="cycles", usd=str(usd), keep_usd=bool(keep_usd), **display_ctx)
    meta["cycles"] = {
        "root": str(install.root), "usd": str(usd), "camera": report["camera"], "device": device,
        "settings": {key: cfg[key] for key in DRIVER_SETTINGS if key in cfg}, "stats": str(stats),
        "ipr": preview_session is not None,
        "warnings": warnings, "export_sec": round(time.time() - t0, 2),
        "assets": report["assets"],  # what a kept IPR driver stamps (cycles_preview)
    }
    if texture_lease.fds():
        meta["texture_lease"] = texture_lease
    if sequence_frame is not None:
        meta["cycles"]["sequence_frame"] = sequence_frame
    print_warnings(warnings, once=warn_once)
    return cmd, install.env(), meta


def command_for(meta: dict, *, exr: str | Path, aov_paths: dict | None = None,
                light_group_paths: dict | None = None, size: tuple[int, int] | None = None,
                spp: int | None = None, adaptive: bool | None = None, ipr: bool = False,
                time: float | None = None, bvh: str | None = None,
                motion_pass: bool = False, denoiser: str | None = None,
                upscale: float | None = None) -> list[str]:
    """The driver command for a prepared job (prepare_cycles_job's meta) writing to other paths,
    at another size or sample count: the Frame Buffer stages outputs in a temporary directory and
    renders IPR previews small and with few samples. ipr skips the final-frame time limit. time
    and bvh override the stage's --time and --bvh options when given."""
    job = meta["cycles"]
    settings = dict(job["settings"])
    if adaptive is not None:
        settings["adaptive"] = bool(adaptive)
    frame = {
        "exr": str(exr),
        "aov_paths": {k: str(v) for k, v in (aov_paths or {}).items()},
        "light_group_paths": {k: str(v) for k, v in (light_group_paths or {}).items()},
        "width": size[0] if size else meta["width"], "height": size[1] if size else meta["height"],
        "spp": spp or meta["spp"], "region": meta.get("region"),
        "time": meta.get("time") if time is None else time,
    }
    # The progressive beauty preview reads a stage sampled for vectors (or holding proxies) at its frame too.
    return driver_command(CyclesInstall.at(job["root"]), Path(job["usd"]), frame, settings, job["camera"],
                          device=job["device"],
                          sequence_frame=job.get("sequence_frame"), ipr=ipr or job.get("ipr", False),
                          bvh=bvh, motion_pass=motion_pass, denoiser=denoiser, upscale=upscale)


def render_cycles_exr(
    output_exr: str | None = None,
    width: int | None = None,
    height: int | None = None,
    spp: int | None = None,
    camera: str | None = None,
    denoise_png: bool | None = None,
    export_aovs: bool | None = None,
    export_light_groups: bool | None = None,
    tonemap: str | None = None,
    exposure: float | None = None,
    exec_mode: str | None = None,
    panel: str | None = None,
    keep_usd: bool = False,
    open_render_view: bool = False,
    region: tuple[int, int, int, int] | None = None,
    write_preview: bool = False,
    image_format: str | None = None,
    image_quality: int | None = None,
    keep_exr: bool | None = None,
    write_aov_previews: bool = True,
    adaptive: bool | None = None,
    install: CyclesInstall | None = None,
) -> Path:
    """Render the current frame with Cycles.

    Returns the beauty EXR (or the image when the EXR is not kept). The USD stage is written next
    to the EXR as ``<stem>.cycles.usd`` and removed unless keep_usd. Warnings about what Cycles
    does not reproduce are printed and kept in _LAST_RENDER_STATE["cycles"]. The device follows
    the execution mode (device_for).
    """
    import silica_maya as silica

    t0 = time.time()
    cmd, env, meta = prepare_cycles_job(
        output_exr=output_exr, width=width, height=height, spp=spp, camera=camera, denoise_png=denoise_png,
        export_aovs=export_aovs, export_light_groups=export_light_groups, tonemap=tonemap, exposure=exposure,
        exec_mode=exec_mode, panel=panel, keep_usd=keep_usd, region=region, image_format=image_format,
        image_quality=image_quality, keep_exr=keep_exr, adaptive=adaptive, install=install,
    )
    output_path = Path(meta["exr"])
    stats_path = Path(meta["cycles"]["stats"])
    denoised_path = pipeline.denoised_exr_path(output_path)
    texture_lease = meta.pop("texture_lease", None)
    texture_fds = texture_lease.fds() if texture_lease else ()
    try:
        # Only the current driver invocation can supply a denoised result for this frame.
        denoised_path.unlink(missing_ok=True)
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, pass_fds=texture_fds)
        retry = raw_retry_command(cmd, res.returncode)
        if retry is not None:
            denoised_path.unlink(missing_ok=True)
            res = subprocess.run(retry, env=env, capture_output=True, text=True, pass_fds=texture_fds)
        if res.returncode != 0 or not (output_path.is_file() and output_path.stat().st_size > 0):
            detail = (res.stderr.strip() or res.stdout.strip())[-1500:]
            raise RuntimeError(f"Cycles render failed (exit code {res.returncode}): {detail}")
        stats = json.loads(stats_path.read_text()) if stats_path.is_file() else {}
    finally:
        if texture_lease is not None:
            texture_lease.close()
        stats_path.unlink(missing_ok=True)
        if not keep_usd:
            Path(meta["usd"]).unlink(missing_ok=True)
    primary = silica.finish_single_frame(
        meta, t0=t0, output_exr=output_exr, image_format=image_format, open_render_view=open_render_view,
        write_preview=write_preview, write_aov_previews=write_aov_previews,
    )
    job = meta["cycles"]
    silica._LAST_RENDER_STATE["cycles"] = {
        "usd": job["usd"] if keep_usd else "", "camera": job["camera"], "device": job["device"],
        "export_sec": job["export_sec"], "stats": stats, "warnings": job["warnings"],
    }
    return primary
