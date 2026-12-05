"""Moldavite Maya 2027.3 — Tam Entegre Render Motoru Eklentisi:
- Maya Render Settings kaydi ("silica") + sekmeli ayarlar (Common, Moldavite, Color & Denoise, AOVs & Video)
- Ayri Moldavite Render View (Frame Buffer) penceresi — calisma viewport'unu bozmadan tek kare onizleme
- Moldavite Shelf (Raf) + Ust Menu + Hizli Studio Paneli
- Cycles Metal GPU / CPU, OIDN, ACES 1.0 SDR output transform (OCIO), Coklu AOV + Cryptomatte, MP4/ProRes Video & Resume
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from uuid import uuid4

from maya import cmds, mel

import arnold_lights
import cycles_texture_cache
import silica_pipeline as pipeline
import silica_compat
import silica_sequence as sequence
from cycles_render import DEFAULT_PIXEL_FILTER_WIDTH, PIXEL_FILTER_TYPES

CYCLES_OVERRIDE = "mayaHydraRenderOverride_HdCyclesPlugin"  # silica_viewport.CYCLES_OVERRIDE
STORM_OVERRIDE = "mayaHydraRenderOverride_HdStormRendererPlugin"

RENDERER_NAME = "silica"
GLOBALS_NODE = "silicaGlobals"
MENU_NAME = "SilicaMenu"
SHELF_NAME = "Moldavite"
WINDOW_NAME = "SilicaControlWindow"
RENDER_VIEW_WIN = "SilicaRenderViewWindow"

PROJECT_DIR = Path(__file__).resolve().parent.parent
QUEUE_SCRIPT = PROJECT_DIR / "silica-render-queue.py"

SPP_TO_SQRT = {1: 1, 4: 2, 9: 3, 16: 4, 36: 6, 64: 8, 100: 10, 144: 12}
QUALITY_PROFILES = [
    ("Express (4 spp)", 4, 3),
    ("Balanced (9 spp)", 9, 4),
    ("High Quality (16 spp)", 16, 6),
    ("Cinema Final (36 spp)", 36, 6),
    ("Ultra (64 spp)", 64, 8),
]
SUPPORTED_TEX_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tga"}

_LAST_RENDER_STATE: dict = {}


# ---------------------------------------------------------------------------
# Yardimcilar & Ayar Dugumu (silicaGlobals — sahne ile kaydedilir)
# ---------------------------------------------------------------------------

def _find_tool(name: str, extra: list[str] | None = None) -> str | None:
    return pipeline.find_tool(name, extra or ())


def _python3() -> str:
    return _find_tool("python3", ["/usr/bin/python3"]) or "python3"


def _queue_python() -> str:
    """Interpreter for the background queue worker.

    Maya's own mayapy ships numpy and PyOpenColorIO, so queued frames get the same exact ACES
    transform as frames rendered inside Maya. It does not start Maya or take a licence unless
    maya.standalone is initialised, which the worker never does.
    """
    mayapy = Path(os.environ.get("MAYA_LOCATION", "")) / "bin" / "mayapy"
    if mayapy.is_file() and os.access(mayapy, os.X_OK):
        return str(mayapy)
    return _python3()


def ensure_plugins() -> None:
    for plugin in ("mayaUsdPlugin", "mayaHydra"):
        if not cmds.pluginInfo(plugin, q=True, loaded=True):
            cmds.loadPlugin(plugin, quiet=True)


_MIGRATION_STARTED = False


def ensure_globals_node() -> str:
    """Sahneyle birlikte kaydedilen silicaGlobals ayar dugumunu olusturur/dogrular.

    A scene saved before the rename to Moldavite (openMoonRayGlobals) is moved to the new names first
    (silica_compat.migrate_scene). All scenes render with Cycles."""
    import silica_compat

    global _MIGRATION_STARTED
    if not _MIGRATION_STARTED or (cmds.objExists(silica_compat.LEGACY_NODE) and not cmds.objExists(GLOBALS_NODE)):
        # Once per Maya session for the open scene (batch, mayapy, a GUI scene opened before the plugin
        # loaded), then the scene callbacks take over; and again for an old scene opened since.
        _MIGRATION_STARTED = True
        _install_scene_migration()
        silica_compat.migrate_scene(cmds)
    created = not cmds.objExists(GLOBALS_NODE)
    if created:
        cmds.createNode("script", name=GLOBALS_NODE)

    def _add_int(attr, default, mn=None, mx=None):
        if not cmds.attributeQuery(attr, node=GLOBALS_NODE, exists=True):
            kw = dict(longName=attr, attributeType="long", defaultValue=default)
            if mn is not None:
                kw["minValue"] = mn
            if mx is not None:
                kw["maxValue"] = mx
            cmds.addAttr(GLOBALS_NODE, **kw)

    def _add_float(attr, default, mn=None, mx=None):
        if not cmds.attributeQuery(attr, node=GLOBALS_NODE, exists=True):
            kw = dict(longName=attr, attributeType="double", defaultValue=default)
            if mn is not None:
                kw["minValue"] = mn
            if mx is not None:
                kw["maxValue"] = mx
            cmds.addAttr(GLOBALS_NODE, **kw)

    def _add_bool(attr, default):
        if not cmds.attributeQuery(attr, node=GLOBALS_NODE, exists=True):
            cmds.addAttr(GLOBALS_NODE, longName=attr, attributeType="bool", defaultValue=default)

    def _add_enum(attr, enum_str, default=0):
        if not cmds.attributeQuery(attr, node=GLOBALS_NODE, exists=True):
            cmds.addAttr(GLOBALS_NODE, longName=attr, attributeType="enum", enumName=enum_str, defaultValue=default)

    def _add_str(attr, default=""):
        if not cmds.attributeQuery(attr, node=GLOBALS_NODE, exists=True):
            cmds.addAttr(GLOBALS_NODE, longName=attr, dataType="string")
            cmds.setAttr(f"{GLOBALS_NODE}.{attr}", default, type="string")

    # Sampling & Speed
    _add_enum("qualityPreset", "Express (4 spp):Balanced (9 spp):High Quality (16 spp):Cinema Final (36 spp):Ultra (64 spp)", 1)
    _add_int("pixelSamplesSqrt", 3, 1, 12)
    _add_int("lightSamplesSqrt", 1, 1, 4)
    _add_bool("adaptiveLightSampling", False)
    _add_float("lightSamplingQuality", 0.5, 0.0, 1.0)
    _add_int("bsdfSamplesSqrt", 1, 1, 4)
    _add_int("maxDepth", 6, 1, 16)
    _add_int("maxDiffuseDepth", 3, 0, 12)
    _add_int("maxGlossyDepth", 4, 0, 12)
    _add_int("maxMirrorDepth", 6, 0, 16)
    _add_int("maxVolumeDepth", 2, 0, 8)
    _add_int("maxPresenceDepth", 16, 1, 32)
    _add_bool("adaptiveSampling", True)
    _add_int("minAdaptiveSamples", 16, 4, 64)
    _add_float("adaptiveError", 0.03, 0.001, 0.5)
    _add_enum("pixelFilterType", "Blackman-Harris:Box:Gaussian")
    _add_float("pixelFilterWidth", DEFAULT_PIXEL_FILTER_WIDTH, 0.0)
    _add_int("samplingSeed", 0)
    _add_bool("lockSamplingPattern", False)
    _add_float("renderTimeLimitSeconds", 0.0, 0.0)
    _add_bool("enableSampleClamping", False)
    _add_float("sampleClampingValue", 10.0, 1.0, 100.0)
    _add_float("roughnessClamping", 0.0, 0.0, 1.0)
    _add_bool("lightsVisibleInCamera", True)
    _add_bool("transparentBackground", False)
    _add_enum("shadingMode", "Full Path Tracing:Direct Lighting Only (No GI):Clay Override (Studio Gray)", 0)
    _add_bool("enableGI", True)
    _add_bool("enableReflections", True)
    _add_bool("enableRefractions", True)
    _add_bool("enableShadows", True)
    _add_enum("proceduralBakeRes", "256 px (Fast):512 px (Balanced):1024 px (High):2048 px (Ultra)", 1)
    _add_bool("convertUnlitUsdEmissive", False)
    _add_enum("executionMode", _DEVICE_ENUM)
    device_attr = f"{GLOBALS_NODE}.executionMode"
    if cmds.addAttr(device_attr, q=True, enumName=True) != _DEVICE_ENUM:
        cmds.addAttr(device_attr, edit=True, enumName=_DEVICE_ENUM)
    # Preserve index 0 so a saved scene or script can still write the old value.
    _add_enum("renderEngine", "MoonRay:Cycles", 1)
    _migrate_render_engine(GLOBALS_NODE)
    _add_bool("enableCheckpoint", False)
    _add_float("checkpointInterval", 5.0, 0.5, 60.0)
    _add_bool("resumeSampleRender", False)

    # Color, Denoise (OIDN / MetalFX) & Camera
    _add_bool("enableDenoise", True)
    _add_enum("finalDenoiser", _FINAL_DENOISER_ENUM, 0)
    if cmds.addAttr(f"{GLOBALS_NODE}.finalDenoiser", q=True, enumName=True) != _FINAL_DENOISER_ENUM:
        cmds.addAttr(f"{GLOBALS_NODE}.finalDenoiser", edit=True, enumName=_FINAL_DENOISER_ENUM)
    _add_enum("oidnDevice", _OIDN_DEVICE_ENUM, 0)
    if cmds.addAttr(f"{GLOBALS_NODE}.oidnDevice", q=True, enumName=True) != _OIDN_DEVICE_ENUM:
        cmds.addAttr(f"{GLOBALS_NODE}.oidnDevice", edit=True, enumName=_OIDN_DEVICE_ENUM)
    _add_enum("oidnQuality", "High Quality (high):Balanced / Fast (balanced)", 0)
    _add_bool("oidnUseAovs", True)
    _add_bool("oidnCleanAux", True)
    _add_int("denoiseMix", 100, 0, 100)
    _add_enum("viewportDenoiser", "OIDN (Default):MetalFX Temporal (Experimental)", 0)
    _add_float("viewportUpscale", 1.0, 1.0, 3.0)
    _add_bool("viewportMetalPresent", False)
    _add_enum("tonemapMode", _TONEMAP_ENUM, 0)
    if cmds.addAttr(f"{GLOBALS_NODE}.tonemapMode", q=True, enumName=True) != _TONEMAP_ENUM:
        cmds.addAttr(f"{GLOBALS_NODE}.tonemapMode", edit=True, enumName=_TONEMAP_ENUM)
    _add_float("exposure", pipeline.DEFAULT_EXPOSURE, 0.05, 5.0)
    _add_float("gamma", 2.2, 1.0, 3.0)
    _add_str("ocioConfigPath", "")
    _add_str("ocioDisplay", "")
    _add_str("ocioView", "")
    _add_bool("enableMotionBlur", False)
    _add_float("motionBlurShutter", 0.5, 0.05, 1.0)
    _add_enum("motionBlurPosition", "Start On Frame:Center On Frame:End On Frame", 1)
    _add_bool("enableDof", True)

    # Glow / Glare & HDR Post-FX
    _add_bool("enablePostFx", False)
    _add_enum("glareType", "Fog Glow:Anamorphic Streak:Star 4-Way:Fog Glow + Anamorphic:Fog Glow + Star", 0)
    _add_float("bloomIntensity", 0.35, 0.0, 2.0)
    _add_float("bloomThreshold", 1.0, 0.1, 10.0)
    _add_int("bloomRadius", 4, 1, 10)
    _add_float("vignetteIntensity", 0.0, 0.0, 1.0)
    _add_int("whiteBalanceKelvin", 6500, 3000, 10000)
    _add_float("contrast", 0.0, -1.0, 1.0)
    _add_float("saturation", 1.0, 0.0, 2.0)
    _add_float("highlightBurn", 0.0, 0.0, 1.0)
    _add_float("sharpen", 0.0, 0.0, 1.0)

    # Image Output & Compression
    _add_enum("imageFormat", "PNG (Lossless):JPEG (Compressed):TIFF (LZW):EXR Only (32-bit HDR)", 0)
    _add_int("imageQuality", 90, 1, 100)
    _add_bool("keepExr", True)

    # AOVs & Video
    _add_bool("exportAovs", False)
    _add_bool("aovAlbedo", True)
    _add_bool("aovNormal", True)
    _add_bool("aovDepth", True)
    _add_bool("aovMotionvec", False)
    _add_bool("aovCryptomatte", False)
    _add_bool("aovPosition", False)
    _add_bool("aovCryptomatteMaterial", False)
    _add_bool("aovCryptomatteAsset", False)
    _add_bool("multilayerExr", False)
    _add_bool("exportLightGroups", False)
    _add_enum("videoFormat", "MP4 (H.264):MOV (ProRes 422 HQ):Image Sequence Only:MP4 (H.265 / HEVC)", 0)
    _add_int("videoCrf", 18, 10, 35)
    _add_enum("videoPreset", "Fast (fast):Balanced (medium):High Compression (slow)", 1)
    _add_int("videoFps", 24, 1, 120)
    _add_bool("resumeSkipExisting", True)
    _add_str("outputDir", "")
    _add_str("outputName", "silica_render")
    _migrate_color_pipeline(GLOBALS_NODE)
    _migrate_light_units(GLOBALS_NODE, created)

    return GLOBALS_NODE


_TONEMAP_ENUM = "ACES 1.0 SDR:Linear sRGB:Reinhard:Filmic (Narkowicz):Maya View Transform"
_COLOR_PIPELINE_VERSION = 2
_OLD_DEFAULT_EXPOSURE = 0.65


def _migrate_color_pipeline(node: str) -> None:
    """One-time update of scenes saved before the real ACES transform.

    The old default exposure gain 0.65 was tuned for the brighter Narkowicz curve. Real ACES
    expects 1.0, so an untouched 0.65 with the ACES mode is moved to 1.0. Values the user
    changed are kept.
    """
    if cmds.attributeQuery("colorPipelineVersion", node=node, exists=True):
        return
    if (int(cmds.getAttr(f"{node}.tonemapMode")) == 0
            and abs(float(cmds.getAttr(f"{node}.exposure")) - _OLD_DEFAULT_EXPOSURE) < 1e-6):
        cmds.setAttr(f"{node}.exposure", pipeline.DEFAULT_EXPOSURE)
    cmds.addAttr(node, longName="colorPipelineVersion", attributeType="long", defaultValue=_COLOR_PIPELINE_VERSION)
    cmds.setAttr(f"{node}.colorPipelineVersion", _COLOR_PIPELINE_VERSION)


_LIGHT_UNITS_VERSION = 3  # 2: Maya lights follow Arnold; 3: mesh lights follow Arnold's aiMeshLight


def _legacy_light_key(shape: str, kind: str) -> str | None:
    """LEGACY_EXPOSURE key for a light as the old exporter wrote it, or None when
    its brightness did not change (dome, ambient, portal)."""
    if kind == "areaLight":
        if cmds.attributeQuery("silicaLightShape", node=shape, exists=True):
            if (cmds.getAttr(f"{shape}.silicaLightShape") or "").strip().lower() == "portal":
                return None
        return "areaLight_quadratic" if int(_get_attr_or(shape, "decayRate", 0)) >= 2 else "areaLight"
    if kind == "pointLight" and cmds.attributeQuery("silicaIesProfile", node=shape, exists=True):
        ies = (cmds.getAttr(f"{shape}.silicaIesProfile") or "").strip()
        if ies and Path(ies).exists():
            return "spotLight"  # IES point lights were exported as a 1-unit-lens SpotLight
    return kind if kind in ("aiAreaLight", "pointLight", "spotLight", "directionalLight") else None


def _get_attr_or(node: str, attr: str, default):
    return cmds.getAttr(f"{node}.{attr}") if cmds.attributeQuery(attr, node=node, exists=True) else default


def ensure_light_units_current() -> None:
    """Run an older scene's pending light units migration now. It otherwise runs at the first
    access to the settings node (render, settings window); mesh light attributes added before it
    (Attribute Editor, make_selected_mesh_light) would get the new defaults and then be migrated
    again. Scenes without a settings node are new and need no migration."""
    import silica_compat

    if cmds.objExists(GLOBALS_NODE) or cmds.objExists(silica_compat.LEGACY_NODE):
        ensure_globals_node()


def _mesh_light_nodes() -> tuple[list[str], bool]:
    """The nodes that hold mesh light settings (maya_scene.mesh_light_node of every mesh whose
    shape or transform has silicaMeshLight, on or off), each once, and whether any light is on."""
    import maya_scene

    nodes, seen, any_on = [], set(), False
    for shape in cmds.ls(type="mesh", long=True, allPaths=True, noIntermediate=True) or []:
        parent = shape.rsplit("|", 1)[0]
        if not any(n and cmds.attributeQuery("silicaMeshLight", node=n, exists=True) for n in (shape, parent)):
            continue
        any_on = any_on or maya_scene.is_mesh_light(shape, parent)
        node = maya_scene.mesh_light_node(shape, parent)
        key = (cmds.ls(node, uuid=True) or [node])[0]
        if key not in seen:
            seen.add(key)
            nodes.append(node)
    return nodes, any_on


def _migrate_light_units(node: str, created: bool) -> list[str]:
    """One-time update of scenes saved before lights got Arnold's meaning.

    The old export was the new one times a constant per light type, so adding
    LEGACY_EXPOSURE stops to each light keeps an old scene looking exactly as it
    was rendered. Version 2 did this for Maya lights; version 3 for mesh lights
    (silicaLightExposure), and it keeps the exporter's fallback sky in old scenes lit only by mesh
    lights (the old exporter did not count them as lights). New scenes (no settings node yet) are
    not touched. Returns the lights it could not update (referenced, locked or connected exposure).
    """
    if cmds.attributeQuery("lightUnitsVersion", node=node, exists=True):
        version = int(cmds.getAttr(f"{node}.lightUnitsVersion"))
    else:
        version = _LIGHT_UNITS_VERSION if created else 1
    if version >= _LIGHT_UNITS_VERSION:
        if not cmds.attributeQuery("lightUnitsVersion", node=node, exists=True):
            cmds.addAttr(node, longName="lightUnitsVersion", attributeType="long", defaultValue=_LIGHT_UNITS_VERSION)
            cmds.setAttr(f"{node}.lightUnitsVersion", _LIGHT_UNITS_VERSION)
        return []
    skipped: list[str] = []
    updated = 0
    if version < 2:
        kinds = [k for k in ("areaLight", "aiAreaLight", "pointLight", "spotLight", "directionalLight")
                 if k in set(cmds.allNodeTypes())]
        for shape in cmds.ls(type=kinds, long=True) or []:
            key = _legacy_light_key(shape, cmds.nodeType(shape))
            if key is None:
                continue
            attr = "aiExposure" if cmds.attributeQuery("aiExposure", node=shape, exists=True) else "exposure"
            current = float(_get_attr_or(shape, attr, 0.0))
            try:
                arnold_lights.set_light_exposure(cmds, shape, current + arnold_lights.LEGACY_EXPOSURE[key])
                updated += 1
            except RuntimeError:
                skipped.append(shape)
    if version < 3:
        mesh_nodes, any_on = _mesh_light_nodes()
        for mesh_node in mesh_nodes:
            try:
                if not cmds.attributeQuery("silicaLightExposure", node=mesh_node, exists=True):
                    cmds.addAttr(mesh_node, longName="silicaLightExposure", attributeType="double", defaultValue=0.0)
                current = float(cmds.getAttr(f"{mesh_node}.silicaLightExposure"))
                cmds.setAttr(silica_compat.writable_plug(cmds, mesh_node, "silicaLightExposure"),
                             current + arnold_lights.LEGACY_EXPOSURE["meshLight"])
                updated += 1
            except RuntimeError:
                skipped.append(mesh_node)
        if any_on and not cmds.attributeQuery("fallbackIgnoresMeshLights", node=node, exists=True):
            cmds.addAttr(node, longName="fallbackIgnoresMeshLights", attributeType="bool", defaultValue=True)
    if updated or skipped:
        print(f"[Moldavite] Light units now follow Arnold: {updated} light(s) of this older scene got "
              f"exposure to keep their look" + (f"; not updated (locked/referenced): {skipped}" if skipped else ""))
    if not cmds.attributeQuery("lightUnitsVersion", node=node, exists=True):
        cmds.addAttr(node, longName="lightUnitsVersion", attributeType="long", defaultValue=_LIGHT_UNITS_VERSION)
    cmds.setAttr(f"{node}.lightUnitsVersion", _LIGHT_UNITS_VERSION)
    return skipped


_DEVICE_ENUM = "Metal GPU:CPU"
_IMAGE_FMT_BY_IDX = {0: "png", 1: "jpg", 2: "tiff", 3: "exr"}
_VIDEO_PRESET_BY_IDX = {0: "fast", 1: "medium", 2: "slow"}
_OIDN_DEVICE_BY_IDX = {0: "auto", 1: "metal", 2: "cpu"}
# Index 1 was "Metal GPU Only". Cycles denoises on the CPU when GPU OIDN is unavailable or the render
# device is the CPU (a denoised frame rather than the raw one), so the label says so.
_FINAL_DENOISER_ENUM = "OIDN (Default - High Quality):MetalFX (Experimental - Lower Quality)"
_FINAL_DENOISER_BY_IDX = {0: "oidn", 1: "metalfx"}
_OIDN_DEVICE_ENUM = "Auto (Metal GPU -> CPU):Metal GPU (CPU fallback):CPU Only"
_OIDN_QUALITY_BY_IDX = {0: "high", 1: "balanced"}
_VIEWPORT_DENOISER_BY_IDX = {0: "oidn", 1: "metalfx"}
_TONEMAP_BY_IDX = {0: "aces", 1: "linear_srgb", 2: "reinhard", 3: "filmic", 4: "maya_view"}
_BAKE_RES_BY_IDX = {0: 256, 1: 512, 2: 1024, 3: 2048}
_GLARE_TYPE_BY_IDX = {0: "fog_glow", 1: "anamorphic", 2: "star", 3: "fog_and_anamorphic", 4: "fog_and_star"}
_SHADING_MODE_BY_IDX = {0: "full_pathtracing", 1: "direct_only", 2: "clay_override"}
_PIXEL_FILTER_BY_IDX = dict(enumerate(PIXEL_FILTER_TYPES))
_SHUTTER_POSITION_BY_IDX = {0: "start", 1: "center", 2: "end"}
_CYCLES_AOV_ATTRS = {
    "albedo": "aovAlbedo",
    "normal": "aovNormal",
    "depth": "aovDepth",
    "motionvec": "aovMotionvec",
    "cryptomatte": "aovCryptomatte",
    "position": "aovPosition",
    "cryptomatte_material": "aovCryptomatteMaterial",
    "cryptomatte_asset": "aovCryptomatteAsset",
}


def read_render_settings() -> dict:
    """Maya Render Settings (Common + silicaGlobals) degerlerini okur."""
    g = ensure_globals_node()
    w = int(cmds.getAttr("defaultResolution.width") or 1280)
    h = int(cmds.getAttr("defaultResolution.height") or 720)
    sf = int(cmds.getAttr("defaultRenderGlobals.startFrame"))
    ef = int(cmds.getAttr("defaultRenderGlobals.endFrame"))
    by = max(1, int(cmds.getAttr("defaultRenderGlobals.byFrameStep") or 1))

    sqrt_val = int(cmds.getAttr(f"{g}.pixelSamplesSqrt"))
    spp = sqrt_val * sqrt_val
    proj_root = Path(cmds.workspace(q=True, rootDirectory=True) or "/tmp")
    out_dir = (cmds.getAttr(f"{g}.outputDir") or "").strip() or str(proj_root / "images" / "silica")
    out_name = (cmds.getAttr(f"{g}.outputName") or "").strip() or "silica_render"

    img_idx = int(cmds.getAttr(f"{g}.imageFormat"))
    image_format = _IMAGE_FMT_BY_IDX.get(img_idx, "png")
    image_quality = int(cmds.getAttr(f"{g}.imageQuality"))
    keep_exr = bool(cmds.getAttr(f"{g}.keepExr")) or (image_format == "exr")

    vid_idx = int(cmds.getAttr(f"{g}.videoFormat"))
    make_video = vid_idx != 2
    codec = "prores" if vid_idx == 1 else ("h265" if vid_idx == 3 else "h264")
    video_crf = int(cmds.getAttr(f"{g}.videoCrf"))
    video_preset = _VIDEO_PRESET_BY_IDX.get(int(cmds.getAttr(f"{g}.videoPreset")), "medium")
    exec_mode = "cpu" if int(cmds.getAttr(f"{g}.executionMode")) == 1 else "metal"
    tonemap = _TONEMAP_BY_IDX.get(int(cmds.getAttr(f"{g}.tonemapMode")), "aces")
    final_denoiser = _FINAL_DENOISER_BY_IDX.get(int(cmds.getAttr(f"{g}.finalDenoiser")), "oidn")
    oidn_device = _OIDN_DEVICE_BY_IDX.get(int(cmds.getAttr(f"{g}.oidnDevice")), "auto")
    oidn_quality = _OIDN_QUALITY_BY_IDX.get(int(cmds.getAttr(f"{g}.oidnQuality")), "high")
    viewport_denoiser = _VIEWPORT_DENOISER_BY_IDX.get(int(cmds.getAttr(f"{g}.viewportDenoiser")), "oidn")
    viewport_upscale = max(1.0, min(3.0, float(cmds.getAttr(f"{g}.viewportUpscale"))))
    viewport_metal_present = bool(cmds.getAttr(f"{g}.viewportMetalPresent"))

    return {
        "width": w,
        "height": h,
        "start_frame": sf,
        "end_frame": ef,
        "by_frame": by,
        "pixel_samples_sqrt": sqrt_val,
        "spp": spp,
        "light_samples": int(cmds.getAttr(f"{g}.lightSamplesSqrt")),
        "adaptive_light_sampling": bool(cmds.getAttr(f"{g}.adaptiveLightSampling")),
        "light_sampling_quality": float(cmds.getAttr(f"{g}.lightSamplingQuality")),
        "bsdf_samples": int(cmds.getAttr(f"{g}.bsdfSamplesSqrt")),
        "max_depth": int(cmds.getAttr(f"{g}.maxDepth")),
        "max_diffuse_depth": int(cmds.getAttr(f"{g}.maxDiffuseDepth")),
        "max_glossy_depth": int(cmds.getAttr(f"{g}.maxGlossyDepth")),
        "max_mirror_depth": int(cmds.getAttr(f"{g}.maxMirrorDepth")),
        "max_volume_depth": (
            int(cmds.getAttr("defaultArnoldRenderOptions.GIVolumeDepth"))
            if cmds.objExists("defaultArnoldRenderOptions")
            and cmds.attributeQuery("GIVolumeDepth", node="defaultArnoldRenderOptions", exists=True)
            else 0
        ),
        "max_presence_depth": int(cmds.getAttr(f"{g}.maxPresenceDepth")),
        "adaptive": bool(cmds.getAttr(f"{g}.adaptiveSampling")),
        "min_adaptive_samples": int(cmds.getAttr(f"{g}.minAdaptiveSamples")),
        "adaptive_error": float(cmds.getAttr(f"{g}.adaptiveError")),
        "pixel_filter_type": _PIXEL_FILTER_BY_IDX.get(int(cmds.getAttr(f"{g}.pixelFilterType")), PIXEL_FILTER_TYPES[0]),
        "pixel_filter_width": float(cmds.getAttr(f"{g}.pixelFilterWidth")),
        "sampling_seed": int(cmds.getAttr(f"{g}.samplingSeed")),
        "lock_sampling_pattern": bool(cmds.getAttr(f"{g}.lockSamplingPattern")),
        "render_time_limit_seconds": float(cmds.getAttr(f"{g}.renderTimeLimitSeconds")),
        "sample_clamping": bool(cmds.getAttr(f"{g}.enableSampleClamping")),
        "sample_clamping_value": float(cmds.getAttr(f"{g}.sampleClampingValue")),
        "roughness_clamping": float(cmds.getAttr(f"{g}.roughnessClamping")),
        "lights_visible_in_camera": bool(cmds.getAttr(f"{g}.lightsVisibleInCamera")),
        "transparent_background": bool(cmds.getAttr(f"{g}.transparentBackground")),
        "shading_mode": _SHADING_MODE_BY_IDX.get(int(cmds.getAttr(f"{g}.shadingMode")), "full_pathtracing"),
        "enable_gi": bool(cmds.getAttr(f"{g}.enableGI")),
        "enable_reflections": bool(cmds.getAttr(f"{g}.enableReflections")),
        "enable_refractions": bool(cmds.getAttr(f"{g}.enableRefractions")),
        "enable_shadows": bool(cmds.getAttr(f"{g}.enableShadows")),
        "procedural_bake_res": _BAKE_RES_BY_IDX.get(int(cmds.getAttr(f"{g}.proceduralBakeRes")), 512),
        "convert_unlit_usd_emissive": bool(cmds.getAttr(f"{g}.convertUnlitUsdEmissive")),
        "exec_mode": exec_mode,
        "engine": "cycles",
        "checkpoint_enabled": bool(cmds.getAttr(f"{g}.enableCheckpoint")),
        "checkpoint_interval": float(cmds.getAttr(f"{g}.checkpointInterval")),
        "resume_render": bool(cmds.getAttr(f"{g}.resumeSampleRender")),
        "denoise": bool(cmds.getAttr(f"{g}.enableDenoise")),
        "final_denoiser": final_denoiser,
        "oidn_device": oidn_device,
        "oidn_quality": oidn_quality,
        "oidn_use_aovs": bool(cmds.getAttr(f"{g}.oidnUseAovs")),
        "oidn_clean_aux": bool(cmds.getAttr(f"{g}.oidnCleanAux")),
        "denoise_mix": int(cmds.getAttr(f"{g}.denoiseMix")),
        "viewport_denoiser": viewport_denoiser,
        "viewport_upscale": viewport_upscale,
        "viewport_metal_present": viewport_metal_present,
        "tonemap": tonemap,
        "exposure": float(cmds.getAttr(f"{g}.exposure")),
        "gamma": float(cmds.getAttr(f"{g}.gamma")),
        "ocio_config": (cmds.getAttr(f"{g}.ocioConfigPath") or "").strip(),
        "ocio_display": (cmds.getAttr(f"{g}.ocioDisplay") or "").strip(),
        "ocio_view": (cmds.getAttr(f"{g}.ocioView") or "").strip(),
        "enable_motion_blur": bool(cmds.getAttr(f"{g}.enableMotionBlur")),
        "shutter": float(cmds.getAttr(f"{g}.motionBlurShutter")),
        "shutter_position": _SHUTTER_POSITION_BY_IDX.get(int(cmds.getAttr(f"{g}.motionBlurPosition")), "center"),
        "enable_dof": bool(cmds.getAttr(f"{g}.enableDof")),
        "postfx": {
            "enabled": bool(cmds.getAttr(f"{g}.enablePostFx")),
            "glare_type": _GLARE_TYPE_BY_IDX.get(int(cmds.getAttr(f"{g}.glareType")), "fog_glow"),
            "bloom_intensity": float(cmds.getAttr(f"{g}.bloomIntensity")),
            "bloom_threshold": float(cmds.getAttr(f"{g}.bloomThreshold")),
            "bloom_radius": int(cmds.getAttr(f"{g}.bloomRadius")),
            "vignette": float(cmds.getAttr(f"{g}.vignetteIntensity")),
            "wb_kelvin": int(cmds.getAttr(f"{g}.whiteBalanceKelvin")),
            "contrast": float(cmds.getAttr(f"{g}.contrast")),
            "saturation": float(cmds.getAttr(f"{g}.saturation")),
            "highlight_burn": float(cmds.getAttr(f"{g}.highlightBurn")),
            "sharpen": float(cmds.getAttr(f"{g}.sharpen")),
        },
        "image_format": image_format,
        "image_quality": image_quality,
        "keep_exr": keep_exr,
        "export_aovs": bool(cmds.getAttr(f"{g}.exportAovs")),
        "multilayer_exr": bool(cmds.getAttr(f"{g}.multilayerExr")),
        "export_light_groups": bool(cmds.getAttr(f"{g}.exportLightGroups")),
        "video_codec": codec,
        "video_crf": video_crf,
        "video_preset": video_preset,
        "make_video": make_video,
        "fps": int(cmds.getAttr(f"{g}.videoFps")),
        "skip_existing": bool(cmds.getAttr(f"{g}.resumeSkipExisting")),
        "output_dir": out_dir,
        "output_name": out_name,
    }


def _migrate_render_engine(node: str) -> None:
    attr = f"{node}.renderEngine"
    previous = cmds.getAttr(attr)
    if previous != 1:
        cmds.setAttr(attr, 1)
        if previous == 0:
            print("[Moldavite] This scene was saved with MoonRay and now renders with Cycles.")
            import cycles_render

            ignored = cycles_render.ignored_settings(cmds, node)
            if ignored:
                print("[Moldavite] Cycles does not use these settings saved with the scene (they stay on "
                      f"{node}, without a Render Settings control): {', '.join(ignored)}.")


def render_engine(ensure: bool = True) -> str:
    """Return Cycles, ensuring the compatibility setting by default."""
    if ensure:
        ensure_globals_node()
    return "cycles"


def _validate_engine(engine: str) -> None:
    if str(engine).lower() != "cycles":
        raise ValueError("MoonRay was removed. Moldavite renders with Cycles.")


def resolve_render_camera(camera: str | None = None, panel: str | None = None) -> str:
    """The camera a frame renders through: the given one, else the panel's, else the first
    renderable camera, else persp.
    Batch and mayapy sessions have no panel, so the renderable camera wins there."""
    if camera:
        return str(camera)
    if panel:
        try:
            found = cmds.modelEditor(panel, q=True, camera=True)
        except RuntimeError:
            found = None
        if found and cmds.objExists(found):
            return str(found)
    for shape in cmds.ls(type="camera", long=True) or []:
        if cmds.getAttr(f"{shape}.renderable"):
            return (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
    return "persp"


def set_render_engine(engine: str) -> str:
    """Set the saved compatibility attribute to Cycles."""
    _validate_engine(engine)
    return render_engine()


def apply_quality_preset(index: int) -> None:
    g = ensure_globals_node()
    if 0 <= index < len(QUALITY_PROFILES):
        _, spp, depth = QUALITY_PROFILES[index]
        sqrt_val = SPP_TO_SQRT.get(spp, 3)
        cmds.setAttr(f"{g}.qualityPreset", index)
        cmds.setAttr(f"{g}.pixelSamplesSqrt", sqrt_val)
        cmds.setAttr(f"{g}.maxDepth", depth)


# ---------------------------------------------------------------------------
# Viewport & Doku Hazirlama
# ---------------------------------------------------------------------------

def get_active_model_panel() -> str | None:
    panel = cmds.getPanel(withFocus=True)
    if panel and cmds.getPanel(typeOf=panel) == "modelPanel":
        return panel
    vis = cmds.getPanel(visiblePanels=True) or []
    for p in vis:
        if cmds.getPanel(typeOf=p) == "modelPanel":
            return p
    all_mp = cmds.getPanel(type="modelPanel") or []
    return all_mp[0] if all_mp else None


def activate_viewport(override: str | None = None, panel: str | None = None) -> str:
    """Show Cycles by default, or the given override. An empty override selects Viewport 2.0."""
    import silica_viewport

    if override is None:
        return silica_viewport.activate(panel=panel)
    return silica_viewport.set_panel_override(override, panel)


def toggle_viewport_ipr(*_args) -> str:
    """Toggle the Cycles viewport in the active model panel."""
    import silica_viewport

    return silica_viewport.toggle()


def set_spp(spp: int) -> int:
    if spp not in SPP_TO_SQRT:
        raise ValueError(f"Desteklenmeyen spp: {spp}. Secenekler: {sorted(SPP_TO_SQRT)}")
    sqrt_val = SPP_TO_SQRT[spp]
    g = ensure_globals_node()
    cmds.setAttr(f"{g}.pixelSamplesSqrt", sqrt_val)
    cmds.refresh(force=True)
    print(f"[Moldavite] Ornekleme guncellendi: {spp} spp (pixel_samples={sqrt_val})")
    return sqrt_val


def prepare_maya_file_textures(force: bool = False) -> list[str]:
    maketx = _find_tool("maketx", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/maketx"])
    if not maketx:
        raise RuntimeError("maketx bulunamadi (OpenImageIO veya Arnold mtoa/bin gerekli).")

    file_nodes = cmds.ls(type="file") or []
    converted: list[str] = []
    for node in file_nodes:
        raw = (cmds.getAttr(f"{node}.fileTextureName") or "").strip()
        if not raw:
            continue
        src = Path(raw)
        if not src.exists() or src.suffix.lower() not in SUPPORTED_TEX_EXTS:
            continue
        dst = src.with_suffix(".tx")
        if force or not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
            res = subprocess.run([maketx, "--oiio", "-o", str(dst), str(src)], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"maketx hatasi ({src.name}): {res.stderr.strip()}")
        if not cmds.attributeQuery("silicaOrigTexture", node=node, exists=True):
            cmds.addAttr(node, longName="silicaOrigTexture", dataType="string")
            cmds.setAttr(silica_compat.writable_plug(cmds, node, "silicaOrigTexture"), str(src), type="string")
        cmds.setAttr(f"{node}.fileTextureName", str(dst), type="string")
        converted.append(str(dst))
    if converted:
        cmds.refresh(force=True)
    return converted


def denoise_exr_to_png(exr_path: Path, png_path: Path, use_oidn: bool = True, *, denoise_rgb=None, **settings) -> Path:
    """Write the display image with optional Cycles IPR denoising."""
    return pipeline.exr_to_image(Path(exr_path), Path(png_path), _find_tool,
                                 denoise_rgb=denoise_rgb if use_oidn else None, **settings)


def aov_exr_to_png(exr_path: Path, png_path: Path, aov_name: str = "albedo") -> Path | None:
    """Make an AOV preview PNG with oiiotool. Depth is normalized to the scene."""
    if aov_name in {"cryptomatte", "cryptomatte_material", "cryptomatte_asset"}:
        return None
    oiiotool = _find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    if not exr_path.exists() or (not oiiotool and aov_name != "depth"):
        return None
    if aov_name == "normal":
        cmd = [oiiotool, str(exr_path), "--ch", "0,1,2", "--mulc", "0.5", "--addc", "0.5", "-d", "uint8", "-o", str(png_path)]
    elif aov_name == "motionvec":
        # A fixed ±32-pixel range keeps the forward-vector previews comparable across frames.
        scale = 0.5 / 32
        cmd = [oiiotool, str(exr_path), "--ch", "R=forward.u,G=forward.v,B=0", "--mulc", f"{scale},{scale},1",
               "--addc", "0.5", "-d", "uint8", "-o", str(png_path)]
    elif aov_name == "depth":
        # Paket 10: Sahne olcegine gore otomatik Z-Depth normalizasyonu (sonlu piksel min/max yuzdelikleriyle)
        try:
            import numpy as np
            ffmpeg = None if oiiotool else _find_tool("ffmpeg")
            arr = pipeline.read_exr_pixels(exr_path, oiiotool, (0,), ffmpeg=ffmpeg)[:, :, 0]
            h, w = arr.shape
            finite = np.isfinite(arr) & (arr > 1e-4) & (arr < 1e7)
            valid = arr[finite]
            if valid.size > 0:
                z_min = float(np.percentile(valid, 2))
                z_max = float(np.percentile(valid, 98))
                span = max(1e-4, z_max - z_min)
                norm = np.where(finite, 1.0 - np.clip((arr - z_min) / span, 0.0, 1.0), 0.0)
                u8 = np.clip(norm * 255.0 + 0.5, 0, 255).astype(np.uint8)
                rgb = np.repeat(u8[:, :, None], 3, axis=2)
                pipeline.write_image8(png_path, rgb.tobytes(), w, h, oiiotool=oiiotool, ffmpeg=ffmpeg)
                if pipeline.complete_file(png_path):
                    return png_path
        except Exception:
            pass
        if not oiiotool:
            return None
        cmd = [oiiotool, str(exr_path), "--ch", "0,0,0", "--mulc", "0.06", "-d", "uint8", "-o", str(png_path)]
    else:
        cmd = [oiiotool, str(exr_path), "--ch", "0,1,2", "--powc", "0.4545", "-d", "uint8", "-o", str(png_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and png_path.exists() and png_path.stat().st_size > 0:
        return png_path
    return None


def encode_video(frame_pattern: str, start_number: int, output_video: Path, fps: int = 24, codec: str = "h264") -> Path:
    ffmpeg = _find_tool("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg bulunamadi.")
    output_video.parent.mkdir(parents=True, exist_ok=True)
    if codec == "prores":
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
            "-start_number", str(start_number), "-i", frame_pattern,
            "-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", str(output_video),
        ]
    else:
        cmd = [
            ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
            "-start_number", str(start_number), "-i", frame_pattern,
            "-c:v", "libx264", "-crf", "18", "-preset", "medium",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output_video),
        ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not output_video.exists():
        raise RuntimeError(f"ffmpeg video kodlama hatasi: {res.stderr.strip()}")
    return output_video


# ---------------------------------------------------------------------------
# Tek Kare Render + Ayri Moldavite Render View (Frame Buffer) Penceresi
# ---------------------------------------------------------------------------

def _selected_aovs() -> tuple[str, ...]:
    node = ensure_globals_node()
    return tuple(
        name for name, attr in _CYCLES_AOV_ATTRS.items()
        if cmds.attributeQuery(attr, node=node, exists=True) and cmds.getAttr(f"{node}.{attr}")
    )


def _selected_light_groups(enabled: bool) -> tuple[str, ...]:
    if not enabled:
        return ()
    from maya_scene import collect_light_groups

    return tuple(sorted(collect_light_groups()))


def single_frame_meta(
    output_exr: str | None = None,
    width: int | None = None,
    height: int | None = None,
    spp: int | None = None,
    camera: str | None = None,
    denoise_png: bool | None = None,
    export_aovs: bool | None = None,
    tonemap: str | None = None,
    exposure: float | None = None,
    exec_mode: str | None = None,
    panel: str | None = None,
    region: tuple[int, int, int, int] | None = None,
    image_format: str | None = None,
    image_quality: int | None = None,
    keep_exr: bool | None = None,
    export_light_groups: bool | None = None,
) -> tuple[dict, dict]:
    """Render settings and output paths of a single frame.

    Returns (cfg, meta): the Render Settings values and the frame's description (resolution,
    samples, beauty/LDR paths, AOV and light-group paths, display settings) that
    finish_single_frame and the Frame Buffer read.
    """
    cfg = read_render_settings()
    w = width or cfg["width"]
    h = height or cfg["height"]
    spp_val = spp or cfg["spp"]
    use_den = cfg["denoise"] if denoise_png is None else denoise_png
    aovs_val = cfg["export_aovs"] if export_aovs is None else export_aovs
    aov_names = _selected_aovs() if aovs_val else ()
    tm_val = cfg["tonemap"] if tonemap is None else tonemap
    exp_val = cfg["exposure"] if exposure is None else exposure
    mode_val = cfg["exec_mode"] if exec_mode is None else exec_mode
    img_fmt = (cfg["image_format"] if image_format is None else image_format).lower()
    img_q = int(cfg["image_quality"] if image_quality is None else image_quality)
    keep_exr_val = img_fmt == "exr" or (cfg["keep_exr"] if keep_exr is None else bool(keep_exr))
    ldr_fmt = "png" if img_fmt == "exr" else img_fmt
    ldr_ext = pipeline.image_ext(ldr_fmt)

    cur_frame = int(cmds.currentTime(q=True))
    if not output_exr:
        out_dir = Path(cfg["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = out_dir / f"{cfg['output_name']}.{cur_frame:04d}.exr"
    else:
        output_path = Path(output_exr)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    target_panel = panel or get_active_model_panel()
    aov_paths = pipeline.aov_paths(output_path.parent / "aovs", output_path.stem, aov_names)
    light_groups = _selected_light_groups(
        cfg["export_light_groups"] if export_light_groups is None else export_light_groups,
    )
    lg_paths = pipeline.light_group_aov_paths(output_path.parent / "aovs", output_path.stem, light_groups)
    active_cam = resolve_render_camera(camera, target_panel)
    meta = {
        "exr": str(output_path),
        "png": str(output_path.with_suffix(ldr_ext)),
        "image_format": ldr_fmt,
        "ldr_enabled": img_fmt != "exr",
        "image_quality": img_q,
        "keep_exr": keep_exr_val,
        "transparent_background": cfg["transparent_background"],
        "shading_mode": cfg["shading_mode"],
        "camera": str(active_cam),
        "panel": target_panel,
        "width": w,
        "height": h,
        "spp": spp_val,
        "denoise": use_den,
        "final_denoiser": cfg["final_denoiser"],
        "oidn_device": cfg["oidn_device"],
        "oidn_quality": cfg["oidn_quality"],
        "oidn_use_aovs": cfg["oidn_use_aovs"],
        "oidn_clean_aux": cfg["oidn_clean_aux"],
        "denoise_mix": cfg["denoise_mix"],
        "tonemap": tm_val,
        "exposure": exp_val,
        "gamma": cfg["gamma"],
        "ocio_config": cfg["ocio_config"],
        "ocio_display": cfg["ocio_display"],
        "ocio_view": cfg["ocio_view"],
        "postfx": cfg["postfx"],
        "mode": mode_val,
        "engine": "cycles",
        "aov_paths": {k: str(v) for k, v in aov_paths.items()},
        "light_group_paths": {k: str(v) for k, v in lg_paths.items()},
        "multilayer_exr": cfg["multilayer_exr"],
        "region": region,
    }
    return cfg, meta


def render_frame(
    output_exr: str | None = None,
    width: int | None = None,
    height: int | None = None,
    spp: int | None = None,
    camera: str | None = None,
    denoise_png: bool | None = None,
    export_aovs: bool | None = None,
    tonemap: str | None = None,
    exposure: float | None = None,
    exec_mode: str | None = None,
    panel: str | None = None,
    keep_scene: bool = False,
    open_render_view: bool = False,
    region: tuple[int, int, int, int] | None = None,
    write_preview: bool = False,
    image_format: str | None = None,
    image_quality: int | None = None,
    keep_exr: bool | None = None,
    write_aov_previews: bool = True,
    engine: str | None = None,
    export_light_groups: bool | None = None,
    adaptive: bool | None = None,
    scene_check: bool | None = None,
) -> Path:
    """Render the current frame. keep_scene keeps the exported USD stage."""
    import cycles_render
    import silica_scene_support

    if engine is not None:
        _validate_engine(engine)
    if silica_scene_support.should_run_gate(cmds, scene_check):
        silica_scene_support.gate_before_render(
            cmds, camera=camera, output_path=output_exr, mode="final",
        )
    return cycles_render.render_cycles_exr(
        output_exr=output_exr, width=width, height=height, spp=spp, camera=camera, denoise_png=denoise_png,
        export_aovs=export_aovs, tonemap=tonemap, exposure=exposure, exec_mode=exec_mode, panel=panel,
        open_render_view=open_render_view, region=region, write_preview=write_preview, image_format=image_format,
        image_quality=image_quality, keep_exr=keep_exr, write_aov_previews=write_aov_previews,
        export_light_groups=export_light_groups, keep_usd=keep_scene, adaptive=adaptive,
    )


def finish_single_frame(
    meta: dict,
    *,
    t0: float,
    output_exr: str | None = None,
    image_format: str | None = None,
    open_render_view: bool = False,
    write_preview: bool = False,
    write_aov_previews: bool = True,
) -> Path:
    """Everything after the renderer wrote its EXRs: light-group rest layer, denoise and display
    image, multilayer EXR, AOV previews, _LAST_RENDER_STATE and the Frame Buffer.

    ``meta`` comes from single_frame_meta; the beauty EXR and every
    AOV / light-group EXR in it must exist. Returns the beauty EXR, or the image when the EXR is
    not kept.
    """
    output_path = Path(meta["exr"])
    png_path = Path(meta["png"])
    aov_exrs = {k: Path(v) for k, v in meta["aov_paths"].items()}
    group_exrs = {k: Path(v) for k, v in meta["light_group_paths"].items()}
    passes = pipeline.multilayer_passes(aov_exrs, group_exrs)
    for path in passes.values():
        if not pipeline.complete_file(path):
            raise RuntimeError(f"Cycles did not produce {path.name}")
    rest_path = None
    if group_exrs:
        oiiotool = _find_tool("oiiotool")
        if not oiiotool:
            raise RuntimeError("oiiotool is required to write the light-group rest layer.")
        rest_dir = next(iter(group_exrs.values())).parent
        rest_path = pipeline.write_light_group_rest(
            output_path, group_exrs, pipeline.light_group_rest_path(rest_dir, output_path.stem), oiiotool)
        passes[pipeline.LIGHT_GROUP_REST] = rest_path
    wrote_ldr = open_render_view or write_preview or (
        meta["ldr_enabled"] and (meta["denoise"] or not meta["keep_exr"] or image_format is not None or not output_exr)
    )
    retain_exr = not wrote_ldr or meta["keep_exr"] or open_render_view
    display = dict(tonemap=meta["tonemap"], exposure=meta["exposure"], gamma=meta["gamma"],
                   image_format=meta["image_format"], image_quality=meta["image_quality"],
                   postfx=meta.get("postfx"), ocio_config=meta.get("ocio_config", ""),
                   ocio_display=meta.get("ocio_display", ""), ocio_view=meta.get("ocio_view", ""),
                   transparent_bg=bool(meta.get("transparent_background", False)),
                   rendering_space=str(meta.get("rendering_space", "")),
                   render_ocio_config=str(meta.get("render_ocio_config", "")),
                   maya_display=str(meta.get("maya_display", "")),
                   maya_view=str(meta.get("maya_view", "")))
    denoised_path = pipeline.cycles_denoised_exr(output_path, meta, _find_tool)
    if wrote_ldr:
        pipeline.exr_to_image(denoised_path or output_path, png_path, _find_tool, **display)
    if denoised_path is not None and not retain_exr:
        denoised_path.unlink()
        denoised_path = None
    if wrote_ldr and not pipeline.complete_file(png_path):
        raise RuntimeError(f"Could not write image: {png_path.name}")

    multilayer = pipeline.multilayer_path(output_path, meta.get("multilayer_exr", False), passes)
    if multilayer:
        oiiotool = _find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
        packed = {"denoised": denoised_path, **passes} if denoised_path is not None else passes
        if not pipeline.pack_multilayer_exr(output_path, packed, multilayer, oiiotool):
            raise RuntimeError(f"Could not write multilayer EXR: {multilayer.name}")

    aov_pngs: dict[str, str] = {}
    if write_aov_previews:
        for k, aov_exr in aov_exrs.items():
            aov_png = aov_exr.with_suffix(".png")
            if pipeline.complete_file(aov_exr) and aov_exr_to_png(aov_exr, aov_png, aov_name=k):
                aov_pngs[k] = str(aov_png)

    if not retain_exr:
        output_path.unlink(missing_ok=True)
    primary_path = output_path if retain_exr else png_path

    elapsed = round(time.time() - t0, 2)
    _LAST_RENDER_STATE.clear()
    _LAST_RENDER_STATE.update({
        "exr": str(output_path) if retain_exr else "",
        "png": str(png_path) if wrote_ldr else "",
        "width": meta["width"],
        "height": meta["height"],
        "spp": meta["spp"],
        "elapsed_sec": elapsed,
        "denoise": meta["denoise"],
        "tonemap": meta["tonemap"],
        "mode": meta["mode"],
        "engine": "cycles",
        "aovs": list(aov_pngs.keys()),
        "aov_pngs": aov_pngs,
        "aov_exr_paths": meta["aov_paths"],
        "light_group_paths": meta["light_group_paths"],
        "light_group_rest": str(rest_path) if rest_path else "",
        "denoised_exr": str(denoised_path) if denoised_path else "",
        "region": meta.get("region"),
        "rendering_space": str(meta.get("rendering_space", "")),
        "render_ocio_config": str(meta.get("render_ocio_config", "")),
        "maya_display": str(meta.get("maya_display", "")),
        "maya_view": str(meta.get("maya_view", "")),
    })
    print(f"[Moldavite] Tek kare tamamlandi (Cycles, {meta['width']}x{meta['height']}, {meta['spp']} spp, "
          f"{elapsed} sn): {primary_path}")

    if open_render_view and not cmds.about(batch=True):
        show_render_view(png_path, _LAST_RENDER_STATE)
    return primary_path


def show_render_view(png_path: Path | str | None = None, info: dict | None = None) -> str:
    """Tam islevsel PySide6 Moldavite Render View (Frame Buffer Pro) penceresini acar."""
    st = info or _LAST_RENDER_STATE
    img_path = str(png_path or st.get("png", ""))
    import silica_render_view
    fb = silica_render_view.show_frame_buffer(img_path if img_path else None, st)
    return fb.objectName()


def _reveal_last_render() -> None:
    output = _LAST_RENDER_STATE.get("exr") or _LAST_RENDER_STATE.get("png")
    if output and Path(output).exists():
        subprocess.Popen(["open", "-R", output])


def render_current_frame_ui(*_args) -> Path | None:
    """Render butonuna basildiginda Frame Buffer Pro'yu acip arka planda (non-blocking) render baslatir."""
    try:
        if not cmds.about(batch=True):
            import silica_render_view
            fb = silica_render_view.show_frame_buffer()
            fb.start_async_render()
            return None
        return render_frame(open_render_view=False)
    except Exception as exc:
        msg = f"Moldavite render hatasi:\n{exc}"
        print(f"[Moldavite] HATA: {exc}")
        if not cmds.about(batch=True):
            cmds.confirmDialog(title="Moldavite Render Hatasi", message=msg[:600], button=["Tamam"])
        raise


# ---------------------------------------------------------------------------
# Animasyon Sekansi & Arka Plan Kuyrugu
# ---------------------------------------------------------------------------

class SequenceExportCancelled(RuntimeError):
    def __init__(self, frames_exported: int, frames_total: int):
        self.frames_exported = frames_exported
        self.frames_total = frames_total
        super().__init__(f"Sequence export cancelled ({frames_exported} of {frames_total} frames exported, removed)")


def _resolve_sequence_camera(camera: str | None, panel: str | None) -> str:
    if camera is not None:
        return str(camera)
    cameras = []
    for shape in cmds.ls(type="camera", long=True) or []:
        transform = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
        renderable = bool(cmds.getAttr(f"{shape}.renderable"))
        startup = bool(cmds.camera(shape, query=True, startupCamera=True))
        cameras.append((transform, renderable, startup))
    panel_camera = None
    if panel:
        try:
            found = cmds.modelEditor(panel, q=True, camera=True)
        except RuntimeError:
            found = None
        if found and cmds.objExists(found):
            panel_camera = str(found)
    chosen, warning = sequence.select_sequence_camera(cameras, panel_camera, bool(cmds.about(batch=True)))
    if warning:
        cmds.warning(warning)
        print(f"[Moldavite] {warning}")
    return chosen


def _sequence_settings(cfg: dict, *, name: str, output_dir: str, image_format: str | None,
                       image_quality: int | None, keep_exr: bool | None, video_crf: int | None,
                       video_preset: str | None, exec_mode: str | None, tonemap: str | None,
                       exposure: float | None, export_aovs: bool | None, engine: str | None = None,
                       **settings) -> dict:
    fmt = (cfg["image_format"] if image_format is None else image_format).lower()
    use_aovs = cfg["export_aovs"] if export_aovs is None else export_aovs
    import cycles_render

    if engine is not None:
        _validate_engine(engine)
    install = cycles_render.require_install()
    job = {
        "shutter_position": "center", **cfg, **settings,
        "name": name, "output_dir": str(Path(output_dir).expanduser().resolve()),
        "pixel_samples_sqrt": SPP_TO_SQRT.get(settings["spp"], cfg["pixel_samples_sqrt"]),
        "engine": "cycles", "export_aovs": use_aovs, "aov_names": _selected_aovs() if use_aovs else (),
        "light_groups": _selected_light_groups(cfg["export_light_groups"]),
        "exec_mode": cfg["exec_mode"] if exec_mode is None else exec_mode,
        "tonemap": cfg["tonemap"] if tonemap is None else tonemap,
        "exposure": cfg["exposure"] if exposure is None else exposure,
        "image_format": "png" if fmt == "exr" else fmt,
        "image_quality": int(cfg["image_quality"] if image_quality is None else image_quality),
        "keep_exr": fmt == "exr" or (cfg["keep_exr"] if keep_exr is None else bool(keep_exr)),
        "write_preview": settings["make_video"] or fmt != "exr",
        "video_crf": int(cfg["video_crf"] if video_crf is None else video_crf),
        "video_preset": str(cfg["video_preset"] if video_preset is None else video_preset),
    }
    ocio_path, ocio_warning = cycles_render.resolve_maya_ocio_config(cmds)
    if ocio_warning:
        cycles_render.print_warnings({"color management": [ocio_warning]})
    if ocio_path:
        job["cycles_ocio_config"] = ocio_path
    display_ctx = cycles_render.resolve_maya_display_context(
        cmds, ocio_config=ocio_path, ocio_fallback_rec709=bool(ocio_warning),
    )
    # Only a real shutter blurs (Motion Blur on with a 0 shutter keeps motionvec).
    names, dropped = cycles_render.supported_aovs(job["aov_names"],
                                                  enable_motion_blur=cycles_render.motion_shutter(job) > 0)
    job.update(aov_names=names, cycles_root=str(install.root),
               cycles_device=cycles_render.device_for(job["exec_mode"]), **display_ctx)
    if dropped:
        cycles_render.print_warnings({"aovs": dropped})
    return job


def _cycles_frame_warnings(job: dict, report: dict) -> dict:
    warnings = dict(report["warnings"])
    empty = sorted(set(job.get("light_groups", ())) - set(report["light_groups"]))
    if empty:
        warnings["light groups"] = [f"no light Cycles renders is in group '{g}'; its layer is black" for g in empty]
    return warnings


def _print_new_warnings(item: dict, seen: set) -> None:
    """Print a sequence frame's Cycles warnings that earlier frames did not already print."""
    import cycles_render

    fresh = {}
    for where, items in (item.get("warnings") or {}).items():
        for text in items:
            if (where, text) not in seen:
                seen.add((where, text))
                fresh.setdefault(where, []).append(text)
    if fresh:
        cycles_render.print_warnings(fresh)


def _export_sequence_frame(job: dict, frame: int, panel: str | None, camera: str | None) -> dict:
    import cycles_render

    shutter_offset, shutter = cycles_render.motion_window(job)
    out_root = Path(job["output_dir"])
    exr = out_root / f"{job['name']}.{frame:04d}.exr"
    image = exr.with_suffix(pipeline.image_ext(job["image_format"]))
    usd = exr.with_suffix(".cycles.usd")
    # One thread from the frame's evaluation (the GUI's refresh computes the normals the export reads) to the
    # export: the same frame exports a byte-identical stage, so Skip Existing can reuse it. A frame already
    # current was evaluated before, maybe with every thread: it is evaluated again (character walk cycle, GUI, no motion
    # blur: frame 0, the scene's time at submission, re-rendered on every resume).
    with cycles_render.single_threaded(cmds):
        if cmds.currentTime(q=True) == frame:
            cmds.currentTime(frame + 1, edit=True)
        cmds.currentTime(frame, edit=True)
        if not cmds.about(batch=True):
            cmds.refresh(force=True)
        try:
            report = cycles_render.export_stage(
                cmds, usd, camera=resolve_render_camera(camera, panel), width=job["width"], height=job["height"],
                spp=job["spp"], enable_dof=job["enable_dof"],
                shading_mode=job.get("shading_mode", "full_pathtracing"),
                enable_shadows=job.get("enable_shadows", True), shutter=shutter, shutter_offset=shutter_offset,
                motion_pass="motionvec" in job.get("aov_names", ()), keep_usd=job.get("keep_usd", False))
        except Exception as exc:
            usd.unlink(missing_ok=True)
            raise RuntimeError(f"Frame {frame} scene export failed: {exc}") from exc
    return {"frame": frame, "usd": str(usd), "camera_prim": report["camera"], "time": report["time"],
            "assets": report["assets"], "warnings": _cycles_frame_warnings(job, report),
            "exr": str(exr), "png": str(image), "image": str(image)}

def render_sequence(
    output_dir: str,
    name: str = "silica_anim",
    start_frame: int = 1,
    end_frame: int = 24,
    by_frame: int = 1,
    width: int = 1280,
    height: int = 720,
    spp: int = 9,
    fps: int = 24,
    denoise: bool = True,
    adaptive: bool = True,
    adaptive_error: float = 0.03,
    max_depth: int = 4,
    light_samples: int = 1,
    bsdf_samples: int = 1,
    enable_motion_blur: bool = False,
    skip_existing: bool = True,
    make_video: bool = True,
    video_codec: str = "h264",
    camera: str | None = None,
    panel: str | None = None,
    show_progress: bool = True,
    export_aovs: bool | None = None,
    exec_mode: str | None = None,
    tonemap: str | None = None,
    exposure: float | None = None,
    image_format: str | None = None,
    image_quality: int | None = None,
    keep_exr: bool | None = None,
    video_crf: int | None = None,
    video_preset: str | None = None,
    engine: str | None = None,
    keep_usd: bool = False,
    scene_check: bool | None = None,
) -> dict:
    # keep_usd: keep every frame's exported .cycles.usd stage (debugging), as render_frame's keep_scene.
    import cycles_render

    cfg = read_render_settings()
    job = _sequence_settings(
        cfg, name=name, output_dir=output_dir, image_format=image_format, image_quality=image_quality, keep_exr=keep_exr,
        video_crf=video_crf, video_preset=video_preset, exec_mode=exec_mode, tonemap=tonemap, exposure=exposure,
        export_aovs=export_aovs, width=width, height=height, spp=spp, fps=fps, denoise=denoise, adaptive=adaptive,
        adaptive_error=adaptive_error, max_depth=max_depth, light_samples=light_samples, bsdf_samples=bsdf_samples,
        enable_motion_blur=enable_motion_blur, skip_existing=skip_existing, make_video=make_video, video_codec=video_codec,
        start_frame=int(start_frame), end_frame=int(end_frame), by_frame=max(1, int(by_frame)), engine=engine,
        keep_usd=bool(keep_usd),
    )
    out_root = Path(job["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    frames = list(range(int(start_frame), int(end_frame) + 1, max(1, int(by_frame))))
    if not frames:
        raise ValueError("Render için başlangıç karesi bitiş karesinden büyük olamaz.")
    seen_warnings: set = set()
    with (sequence.queue_lock(out_root, name), cycles_render.without_cached_playback(cmds),
          sequence.retain_video_exrs(job)):
        is_batch = cmds.about(batch=True)
        target_panel = None if is_batch else panel or get_active_model_panel()
        target_camera = _resolve_sequence_camera(camera, target_panel)
        preflight = sequence.preflight_sequence_checks(
            out_root, name, frames, int(width), int(height),
            aov_count=len(job.get("aov_names", ())) + len(job.get("light_groups", ())),
            keep_exr=bool(job.get("keep_exr", True)),
            write_preview=bool(job.get("write_preview", True)),
            skip_existing=bool(skip_existing),
            camera=target_camera,
            camera_exists=bool(cmds.objExists(target_camera)),
        )
        for warn in preflight["warnings"]:
            cmds.warning(warn)
            print(f"[Moldavite] {warn}")
        if not preflight["ok"]:
            raise RuntimeError("; ".join(preflight["errors"]))
        import silica_scene_support

        if silica_scene_support.should_run_gate(cmds, scene_check):
            silica_scene_support.gate_before_render(
                cmds, camera=target_camera, output_path=out_root, mode="batch",
            )
        names = job["aov_names"]
        total = len(frames)
        original_time = cmds.currentTime(q=True)
        frame_items = []
        skipped = rendered_now = 0
        t_start = time.time()
        cancelled = False

        import silica_progress as _prog

        tracker = _prog.ProgressTracker(total)
        use_prog = show_progress and not is_batch
        if use_prog:
            use_prog = cmds.progressWindow(title="Moldavite | Animasyon Render", progress=0, maxValue=total,
                                           status=tracker.status_line_text(current_frame=frames[0]), isInterruptable=True)

        try:
            for idx, frame in enumerate(frames, start=1):
                if use_prog and cmds.progressWindow(q=True, isCancelled=True):
                    cancelled = True
                    break
                t_frame = time.monotonic()
                with cycles_texture_cache.TextureLease() as texture_lease, texture_lease.collect():
                    item = _export_sequence_frame(job, frame, target_panel, target_camera)
                    _print_new_warnings(item, seen_warnings)
                    try:
                        changed, _ = sequence.run_frame(item, job, names, _find_tool)
                    except BaseException:
                        sequence.remove_scenes([item], job)
                        raise
                tracker.record_frame(time.monotonic() - t_frame, skipped=not changed)
                if changed:
                    rendered_now += 1
                    frame_exr = Path(item["exr"])
                    frame_denoised = pipeline.denoised_exr_path(frame_exr)
                    frame_rest = pipeline.light_group_rest_path(out_root / "aovs", frame_exr.stem)
                    _LAST_RENDER_STATE.clear()
                    _LAST_RENDER_STATE.update({
                        "denoised_exr": str(frame_denoised) if pipeline.complete_file(frame_denoised) else "",
                        "light_group_rest": str(frame_rest) if pipeline.complete_file(frame_rest) else "",
                    })
                    _LAST_RENDER_STATE.update({
                        "exr": item["exr"] if job["keep_exr"] or not job["write_preview"] else "",
                        "png": item["image"] if job["write_preview"] else "",
                        "width": width, "height": height, "spp": spp, "denoise": denoise,
                        "tonemap": job["tonemap"], "mode": job["exec_mode"], "engine": job["engine"],
                        "rendering_space": str(job.get("rendering_space", "")),
                        "render_ocio_config": str(job.get("render_ocio_config", "")),
                        "maya_display": str(job.get("maya_display", "")),
                        "maya_view": str(job.get("maya_view", "")),
                        "light_group_paths": {
                            group: str(path) for group, path in pipeline.light_group_aov_paths(
                                out_root / "aovs", Path(item["exr"]).stem, job["light_groups"],
                            ).items()
                        },
                    })
                else:
                    skipped += 1
                if job["write_preview"]:
                    frame_items.append(item)
                if use_prog:
                    cmds.progressWindow(e=True, progress=idx, status=tracker.status_line_text(current_frame=frame))
        finally:
            try:
                cmds.currentTime(original_time, edit=True)
            finally:
                if use_prog:
                    cmds.progressWindow(endProgress=True)

        video_path = None
        if make_video and not cancelled and frame_items:
            ext = "mov" if video_codec == "prores" else "mp4"
            vid_out = out_root / f"{name}.{ext}"
            ffmpeg = _find_tool("ffmpeg")
            if not ffmpeg:
                raise RuntimeError("ffmpeg bulunamadı.")
            sequence.encode_video(frame_items, job, vid_out, ffmpeg, _find_tool)
            video_path = str(vid_out)

        elapsed = round(time.time() - t_start, 2)
        return {
            "cancelled": cancelled,
            "frames_total": rendered_now + skipped,
            "frames_rendered_now": rendered_now,
            "frames_skipped_resume": skipped,
            "elapsed_sec": elapsed,
            "video_path": video_path,
            "image_format": job["image_format"],
            "image_quality": job["image_quality"],
            "engine": job["engine"],
        }


def submit_background_sequence(
    output_dir: str,
    name: str = "silica_anim",
    start_frame: int = 1,
    end_frame: int = 24,
    by_frame: int = 1,
    width: int = 1280,
    height: int = 720,
    spp: int = 9,
    fps: int = 24,
    denoise: bool = True,
    export_aovs: bool = True,
    adaptive: bool = True,
    adaptive_error: float = 0.03,
    max_depth: int = 4,
    light_samples: int = 1,
    bsdf_samples: int = 1,
    enable_motion_blur: bool = False,
    skip_existing: bool = True,
    make_video: bool = True,
    video_codec: str = "h264",
    tonemap: str = "aces",
    panel: str | None = None,
    camera: str | None = None,
    exec_mode: str | None = None,
    exposure: float | None = None,
    image_format: str | None = None,
    image_quality: int | None = None,
    keep_exr: bool | None = None,
    video_crf: int | None = None,
    video_preset: str | None = None,
    engine: str | None = None,
    keep_usd: bool = False,
    scene_check: bool | None = None,
) -> dict:
    # keep_usd: keep every frame's exported .cycles.usd stage (debugging), as render_frame's keep_scene.
    import cycles_render

    cfg = read_render_settings()
    job = _sequence_settings(
        cfg, name=name, output_dir=output_dir, image_format=image_format, image_quality=image_quality, keep_exr=keep_exr,
        video_crf=video_crf, video_preset=video_preset, exec_mode=exec_mode, tonemap=tonemap, exposure=exposure,
        export_aovs=export_aovs, width=width, height=height, spp=spp, fps=fps, denoise=denoise, adaptive=adaptive,
        adaptive_error=adaptive_error, max_depth=max_depth, light_samples=light_samples, bsdf_samples=bsdf_samples,
        enable_motion_blur=enable_motion_blur, skip_existing=skip_existing, make_video=make_video, video_codec=video_codec,
        start_frame=int(start_frame), end_frame=int(end_frame), by_frame=max(1, int(by_frame)), engine=engine,
        keep_usd=bool(keep_usd),
    )
    out_root = Path(job["output_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    frames = list(range(int(start_frame), int(end_frame) + 1, max(1, int(by_frame))))
    if not frames:
        raise ValueError("Render için başlangıç karesi bitiş karesinden büyük olamaz.")
    with sequence.queue_lock(out_root, name) as lock, cycles_texture_cache.TextureLease() as texture_lease:
        is_batch = cmds.about(batch=True)
        target_panel = None if is_batch else panel or get_active_model_panel()
        target_camera = _resolve_sequence_camera(camera, target_panel)
        preflight = sequence.preflight_sequence_checks(
            out_root, name, frames, int(width), int(height),
            aov_count=len(job.get("aov_names", ())) + len(job.get("light_groups", ())),
            keep_exr=bool(job.get("keep_exr", True)),
            write_preview=bool(job.get("write_preview", True)),
            skip_existing=bool(skip_existing),
            camera=target_camera,
            camera_exists=bool(cmds.objExists(target_camera)),
        )
        for warn in preflight["warnings"]:
            cmds.warning(warn)
            print(f"[Moldavite] {warn}")
        if not preflight["ok"]:
            raise RuntimeError("; ".join(preflight["errors"]))
        import silica_scene_support

        if silica_scene_support.should_run_gate(cmds, scene_check):
            silica_scene_support.gate_before_render(
                cmds, camera=target_camera, output_path=out_root, mode="batch",
            )
        original_time = cmds.currentTime(q=True)
        total = len(frames)
        frame_items = []
        use_prog = False
        try:
            with cycles_render.without_cached_playback(cmds), texture_lease.collect():
                if not is_batch:
                    use_prog = cmds.progressWindow(title="Moldavite | Exporting sequence", progress=0, maxValue=total,
                                                   status="Preparing export...", isInterruptable=True)
                for idx, frame in enumerate(frames, start=1):
                    if use_prog:
                        if cmds.progressWindow(q=True, isCancelled=True):
                            raise SequenceExportCancelled(len(frame_items), total)
                        cmds.progressWindow(e=True, progress=idx, status=f"Frame {frame} ({idx}/{total})")
                    frame_items.append(_export_sequence_frame(job, frame, target_panel, target_camera))
                if use_prog and cmds.progressWindow(q=True, isCancelled=True):
                    raise SequenceExportCancelled(len(frame_items), total)
        except BaseException as exc:
            # Cancel always discards the exported stages, including debug exports.
            cleanup_job = {**job, "keep_usd": False} if isinstance(exc, SequenceExportCancelled) else job
            sequence.remove_scenes(frame_items, cleanup_job)
            raise
        finally:
            try:
                if cmds.currentTime(q=True) != original_time:
                    cmds.currentTime(original_time, edit=True)
            finally:
                if use_prog:
                    cmds.progressWindow(endProgress=True)
        seen_warnings: set = set()
        for item in frame_items:
            _print_new_warnings(item, seen_warnings)
        frames_exported = len(frame_items)
        job["frames"] = frame_items
        job["job_id"] = uuid4().hex
        texture_lease.update_assets(path for item in frame_items for path in item.get("assets", ()))
        job["oversize_textures"] = texture_lease.oversize()

        job_path = out_root / f"{name}.render_job.json"
        status_path = out_root / f"{name}.queue_status.json"
        log_path = out_root / f"{name}.queue.log"
        env = os.environ.copy()
        env["SILICA_QUEUE_LOCK_FD"] = str(lock.fileno())
        texture_fds = texture_lease.fds()
        env["SILICA_TEXTURE_LEASE_FDS"] = ",".join(map(str, texture_fds))
        try:
            pipeline.write_json(job_path, job)
            pipeline.write_json(status_path, {"state": "queued", "completed": 0, "total": len(frame_items),
                                              "job_id": job["job_id"]})
            with log_path.open("w") as logf:
                proc = subprocess.Popen(
                    [_queue_python(), str(QUEUE_SCRIPT), str(job_path)],
                    env=env, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True,
                    pass_fds=(lock.fileno(), *texture_fds),
                )
        except BaseException as exc:
            sequence.remove_scenes(frame_items, job)  # no worker will render (and remove) them
            try:
                pipeline.write_json(status_path, {"state": "error", "phase": "launch", "stderr": str(exc)})
            except OSError:
                pass
            raise
        return {
            "pid": proc.pid,
            "job_path": str(job_path),
            "log_path": str(log_path),
            "status_path": str(status_path),
            "frames_queued": len(frame_items),
            "frames_exported": frames_exported,
            "engine": job["engine"],
        }


def render_sequence_from_settings(background: bool = True) -> dict:
    cfg = read_render_settings()
    if background:
        try:
            info = submit_background_sequence(
                output_dir=cfg["output_dir"], name=cfg["output_name"],
                start_frame=cfg["start_frame"], end_frame=cfg["end_frame"], by_frame=cfg["by_frame"],
                width=cfg["width"], height=cfg["height"], spp=cfg["spp"], fps=cfg["fps"],
                denoise=cfg["denoise"], export_aovs=cfg["export_aovs"], adaptive=cfg["adaptive"],
                adaptive_error=cfg["adaptive_error"], max_depth=cfg["max_depth"],
                light_samples=cfg["light_samples"], bsdf_samples=cfg["bsdf_samples"],
                enable_motion_blur=cfg["enable_motion_blur"], skip_existing=cfg["skip_existing"],
                make_video=cfg["make_video"], video_codec=cfg["video_codec"], tonemap=cfg["tonemap"],
                exec_mode=cfg["exec_mode"], exposure=cfg["exposure"],
                image_format=cfg["image_format"], image_quality=cfg["image_quality"], keep_exr=cfg["keep_exr"],
                video_crf=cfg["video_crf"], video_preset=cfg["video_preset"],
            )
        except SequenceExportCancelled as exc:
            if not cmds.about(batch=True):
                cmds.inViewMessage(amg=str(exc), pos="midCenter", fade=True)
            return {"cancelled": True, "frames_exported": exc.frames_exported, "frames_total": exc.frames_total}
        if not cmds.about(batch=True):
            cmds.inViewMessage(amg=f"Moldavite arka plan kuyrugu baslatildi (Cycles, PID {info['pid']}): <hl>{info['frames_queued']} kare</hl>", pos="midCenter", fade=True)
        return info
    return render_sequence(
        output_dir=cfg["output_dir"], name=cfg["output_name"],
        start_frame=cfg["start_frame"], end_frame=cfg["end_frame"], by_frame=cfg["by_frame"],
        width=cfg["width"], height=cfg["height"], spp=cfg["spp"], fps=cfg["fps"],
        denoise=cfg["denoise"], adaptive=cfg["adaptive"], adaptive_error=cfg["adaptive_error"],
        max_depth=cfg["max_depth"], light_samples=cfg["light_samples"], bsdf_samples=cfg["bsdf_samples"],
        enable_motion_blur=cfg["enable_motion_blur"], skip_existing=cfg["skip_existing"],
        make_video=cfg["make_video"], video_codec=cfg["video_codec"],
        export_aovs=cfg["export_aovs"], exec_mode=cfg["exec_mode"], tonemap=cfg["tonemap"], exposure=cfg["exposure"],
        image_format=cfg["image_format"], image_quality=cfg["image_quality"], keep_exr=cfg["keep_exr"],
        video_crf=cfg["video_crf"], video_preset=cfg["video_preset"],
    )


# ---------------------------------------------------------------------------
# Maya'nin Kendi Render Settings Penceresine Sekme Sekme Kayit ("silica")
# ---------------------------------------------------------------------------

def _push_ae_ui_template() -> None:
    cmds.setUITemplate("attributeEditorTemplate", pushTemplate=True)


def _pop_ae_ui_template() -> None:
    cmds.setUITemplate(popTemplate=True)


def _make_tab_scroll() -> str:
    """Render Settings sekmesi icinde tam genislikte scrollLayout olusturur (formLayout ise 4 kenara sabitler)."""
    parent = cmds.setParent(q=True)
    sc = cmds.scrollLayout(horizontalScrollBarThickness=0, childResizable=True, parent=parent)
    if parent and cmds.formLayout(parent, exists=True):
        cmds.formLayout(
            parent, e=True,
            attachForm=[(sc, "top", 0), (sc, "bottom", 0), (sc, "left", 0), (sc, "right", 0)],
        )
    cmds.columnLayout(adjustableColumn=True, rowSpacing=6, columnAttach=("both", 12), parent=sc)
    cmds.separator(height=6, style="none")
    return sc


def _button_row(specs: list[dict]) -> str:
    """Equal-width button row with Maya's default font-derived button height (no fixed small heights)."""
    form = cmds.formLayout(numberOfDivisions=100)
    buttons = [cmds.button(**spec) for spec in specs]
    n = len(buttons)
    attach_form = []
    attach_pos = []
    for idx, btn in enumerate(buttons):
        attach_form.extend([(btn, "top", 2), (btn, "bottom", 2)])
        left_pct = int(round(idx * 100 / n))
        right_pct = int(round((idx + 1) * 100 / n))
        left_pad = 0 if idx == 0 else 3
        right_pad = 0 if idx == n - 1 else 3
        attach_pos.extend([(btn, "left", left_pad, left_pct), (btn, "right", right_pad, right_pct)])
    cmds.formLayout(form, e=True, attachForm=attach_form, attachPosition=attach_pos)
    cmds.setParent("..")
    return form


def _cycles_status_text() -> str:
    import cycles_render

    install = cycles_render.find_install()
    if install is None:
        return (f"   Cycles not built: Moldavite cannot render (build it with spike/cycles/build-cycles-maya.zsh, "
                f"or set ${cycles_render.CYCLES_DIR_ENV}).")
    return f"   Cycles: {install.root}"


def _build_tab_sampling() -> None:
    g = ensure_globals_node()
    _push_ae_ui_template()
    try:
        _make_tab_scroll()

        cmds.frameLayout(label="Quality Presets & Execution", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        from silica_render_settings_ui import SETTING_TOOLTIPS as _TIPS
        preset_menu = cmds.optionMenuGrp(label="Quality Profile", annotation=_TIPS["quality_preset"])
        for label, *_ in QUALITY_PROFILES:
            cmds.menuItem(label=label)
        cur_preset = int(cmds.getAttr(f"{g}.qualityPreset"))
        cmds.optionMenuGrp(preset_menu, e=True, select=min(len(QUALITY_PROFILES), max(1, cur_preset + 1)))
        cmds.optionMenuGrp(
            preset_menu, e=True,
            changeCommand=lambda *_: apply_quality_preset(cmds.optionMenuGrp(preset_menu, q=True, select=True) - 1),
        )
        # One read-only row: a wrapped text grows past the height Maya gave the frame and cuts off the
        # next row (Render Device).
        status = _cycles_status_text().strip()
        cmds.textFieldGrp(label="Cycles", text=status.removeprefix("Cycles: "), editable=False, annotation=status)
        cmds.attrEnumOptionMenuGrp(label="Render Device", attribute=f"{g}.executionMode", annotation=_TIPS["execution_mode"])
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Sampling", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrFieldSliderGrp(label="Pixel Samples (sqrt)", attribute=f"{g}.pixelSamplesSqrt", min=1, max=12, annotation=_TIPS["pixel_samples_sqrt"])
        cmds.attrControlGrp(label="Adaptive Sampling", attribute=f"{g}.adaptiveSampling", annotation=_TIPS["adaptive_sampling"])
        cmds.attrFieldSliderGrp(label="Adaptive Error Threshold", attribute=f"{g}.adaptiveError", min=0.005, max=0.2, annotation=_TIPS["adaptive_error"])
        cmds.attrEnumOptionMenuGrp(label="Cycles Pixel Filter", attribute=f"{g}.pixelFilterType")
        cmds.attrControlGrp(label="Cycles Filter Width (px)", attribute=f"{g}.pixelFilterWidth",
                            annotation="Width must be greater than 0.")
        cmds.attrControlGrp(label="Cycles Sampling Seed", attribute=f"{g}.samplingSeed")
        cmds.attrControlGrp(label="Lock Cycles Sampling Pattern", attribute=f"{g}.lockSamplingPattern",
                            annotation="Use the same seed for every frame in a sequence.")
        cmds.attrControlGrp(label="Cycles Time Limit", attribute=f"{g}.renderTimeLimitSeconds",
                            annotation="Seconds per final frame. Set to 0 for unlimited rendering.")
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Raytracing & Shading Mode", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrEnumOptionMenuGrp(label="Shading Mode", attribute=f"{g}.shadingMode")
        cmds.attrControlGrp(label="Enable Global Illumination (GI)", attribute=f"{g}.enableGI")
        cmds.attrControlGrp(label="Enable Glossy Reflections", attribute=f"{g}.enableReflections")
        cmds.attrControlGrp(label="Enable Mirror / Glass Refractions", attribute=f"{g}.enableRefractions")
        cmds.attrControlGrp(label="Enable Raytraced Shadows", attribute=f"{g}.enableShadows")
        cmds.separator(height=4, style="in")
        cmds.attrFieldSliderGrp(label="Max Ray Depth (Total)", attribute=f"{g}.maxDepth", min=1, max=16)
        cmds.attrFieldSliderGrp(label="Diffuse Depth", attribute=f"{g}.maxDiffuseDepth", min=0, max=12)
        cmds.attrFieldSliderGrp(label="Glossy Depth", attribute=f"{g}.maxGlossyDepth", min=0, max=12)
        cmds.attrFieldSliderGrp(label="Mirror / Glass Depth", attribute=f"{g}.maxMirrorDepth", min=0, max=16)
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Clamping & Visibility", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrControlGrp(label="Firefly Sample Clamping", attribute=f"{g}.enableSampleClamping")
        cmds.attrFieldSliderGrp(label="Sample Clamping Value", attribute=f"{g}.sampleClampingValue", min=1.0, max=100.0)
        cmds.attrControlGrp(label="Lights Visible in Camera", attribute=f"{g}.lightsVisibleInCamera")
        cmds.attrControlGrp(label="Transparent Background (RGBA Alpha)", attribute=f"{g}.transparentBackground")
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Environment & Sun", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        _button_row([
            # Qt takes a single "&" in button and menu texts as a mnemonic and does not draw it.
            {"label": "Environment && Sun Controls...", "command": lambda *_: show_environment_controls()},
            {"label": "Create Physical Sky && Sun", "command": lambda *_: create_physical_sky_sun()},
        ])
        cmds.setParent("..")
        cmds.setParent("..")
    finally:
        _pop_ae_ui_template()


def _build_tab_color_denoise() -> None:
    from silica_render_settings_ui import SETTING_TOOLTIPS

    g = ensure_globals_node()
    _push_ae_ui_template()
    try:
        _make_tab_scroll()

        cmds.frameLayout(label="Final & Viewport Denoiser (OIDN / MetalFX)", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrControlGrp(label="Enable HDR Denoise", attribute=f"{g}.enableDenoise")
        cmds.attrEnumOptionMenuGrp(
            label="Final / Sequence Denoiser",
            attribute=f"{g}.finalDenoiser",
            annotation="OIDN is the default for final frames. MetalFX on final frames is experimental: on stills it is currently slower than OIDN and further from a converged render than the undenoised image (Metal GPU; falls back to OIDN with shutter motion blur or a shadow catcher).",
        )
        cmds.attrEnumOptionMenuGrp(label="OIDN Device", attribute=f"{g}.oidnDevice")
        cmds.attrEnumOptionMenuGrp(label="OIDN Quality", attribute=f"{g}.oidnQuality")
        cmds.attrControlGrp(label="Use Auxiliary AOVs (Albedo + Normal)", attribute=f"{g}.oidnUseAovs")
        cmds.attrControlGrp(label="Clean Aux (Pre-filter AOVs)", attribute=f"{g}.oidnCleanAux")
        cmds.attrFieldSliderGrp(label="Denoise Mix (%)", attribute=f"{g}.denoiseMix", min=0, max=100)
        cmds.separator(height=4, style="in")
        cmds.attrEnumOptionMenuGrp(label="Viewport Denoiser", attribute=f"{g}.viewportDenoiser")
        cmds.attrFieldSliderGrp(label="Viewport Upscale (MetalFX)", attribute=f"{g}.viewportUpscale", min=1.0, max=3.0)
        cmds.attrControlGrp(label="Viewport Metal Present (Experimental)", attribute=f"{g}.viewportMetalPresent",
                            annotation="Hand the Cycles viewport image to Maya as a Metal texture instead of copying "
                                       "pixels on the CPU. Applies when the Cycles viewport restarts.")
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Color Management, OCIO & Tonemap", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrEnumOptionMenuGrp(label="Tonemap Mode", attribute=f"{g}.tonemapMode")
        cmds.attrFieldSliderGrp(label="Exposure", attribute=f"{g}.exposure", min=0.05, max=5.0)
        cmds.attrFieldSliderGrp(label="Gamma (2.2 = sRGB)", attribute=f"{g}.gamma", min=1.0, max=3.0)
        cmds.attrControlGrp(label="OCIO Config (.ocio)", attribute=f"{g}.ocioConfigPath")
        cmds.button(label="Browse OCIO Config (.ocio)...", command=browse_ocio_config)
        cmds.attrControlGrp(label="OCIO Display", attribute=f"{g}.ocioDisplay",
                            annotation="Leave blank for the OCIO config's default display.")
        cmds.attrControlGrp(label="OCIO View", attribute=f"{g}.ocioView",
                            annotation="Leave blank for the display's default view.")
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Glow / Glare & HDR Post-FX", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrControlGrp(label="Enable HDR Glow / Post-FX", attribute=f"{g}.enablePostFx")
        cmds.attrEnumOptionMenuGrp(label="Glare Mode", attribute=f"{g}.glareType")
        cmds.attrFieldSliderGrp(label="Glow / Bloom Intensity", attribute=f"{g}.bloomIntensity", min=0.0, max=2.0)
        cmds.attrFieldSliderGrp(label="Highlight Threshold", attribute=f"{g}.bloomThreshold", min=0.1, max=10.0)
        cmds.attrFieldSliderGrp(label="Spread Radius (Size)", attribute=f"{g}.bloomRadius", min=1, max=10)
        cmds.attrFieldSliderGrp(label="Vignette", attribute=f"{g}.vignetteIntensity", min=0.0, max=1.0)
        cmds.attrFieldSliderGrp(label="White Balance (Kelvin)", attribute=f"{g}.whiteBalanceKelvin", min=3000, max=10000)
        cmds.attrFieldSliderGrp(label="Contrast", attribute=f"{g}.contrast", min=-1.0, max=1.0)
        cmds.attrFieldSliderGrp(label="Saturation", attribute=f"{g}.saturation", min=0.0, max=2.0)
        cmds.attrFieldSliderGrp(label="Highlight Burn (Rolloff)", attribute=f"{g}.highlightBurn", min=0.0, max=1.0)
        cmds.attrFieldSliderGrp(label="Sharpen (Unsharp Mask)", attribute=f"{g}.sharpen", min=0.0, max=1.0)
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Camera, Motion Blur & Depth of Field", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrControlGrp(label="Enable Motion Blur (2-Step)", attribute=f"{g}.enableMotionBlur")
        cmds.attrFieldSliderGrp(label="Shutter Length", attribute=f"{g}.motionBlurShutter", min=0.05, max=1.0,
                                annotation=SETTING_TOOLTIPS["motion_blur_shutter"])
        cmds.attrEnumOptionMenuGrp(label="Shutter Position", attribute=f"{g}.motionBlurPosition")
        cmds.attrControlGrp(label="Enable Camera DOF", attribute=f"{g}.enableDof")
        cmds.setParent("..")
        cmds.setParent("..")
    finally:
        _pop_ae_ui_template()


def apply_output_preset(preset: str) -> None:
    """Applies one-click image output and compression presets."""
    g = ensure_globals_node()
    if preset == "jpeg80":
        cmds.setAttr(f"{g}.imageFormat", 1)   # JPEG
        cmds.setAttr(f"{g}.imageQuality", 80)
        cmds.setAttr(f"{g}.keepExr", False)
        cmds.setAttr(f"{g}.videoFormat", 2)   # Image Sequence Only
    elif preset == "png":
        cmds.setAttr(f"{g}.imageFormat", 0)   # PNG
        cmds.setAttr(f"{g}.imageQuality", 85)
        cmds.setAttr(f"{g}.keepExr", True)
    elif preset == "exr":
        cmds.setAttr(f"{g}.imageFormat", 3)   # EXR Only
        cmds.setAttr(f"{g}.keepExr", True)
        cmds.setAttr(f"{g}.exportAovs", True)


def browse_output_dir(*_args) -> None:
    g = ensure_globals_node()
    picked = cmds.fileDialog2(caption="Select Output Directory", fileMode=3)
    if picked:
        cmds.setAttr(f"{g}.outputDir", str(picked[0]), type="string")


def encode_existing_sequence_from_settings(*_args) -> Path | None:
    """Encodes an existing JPEG/PNG/WebP/TIFF sequence in the output directory to video."""
    import cycles_render

    cfg = read_render_settings()
    out_dir = Path(cfg["output_dir"])
    name = cfg["output_name"]
    ocio_path, ocio_warning = cycles_render.resolve_maya_ocio_config(cmds)
    display_ctx = cycles_render.resolve_maya_display_context(
        cmds, ocio_config=ocio_path, ocio_fallback_rec709=bool(ocio_warning),
    )
    job = {**cfg, **display_ctx, "image_format": "png" if cfg["image_format"] == "exr" else cfg["image_format"]}
    ext = pipeline.image_ext(job["image_format"])
    frames = sorted(out_dir.glob(f"{name}.[0-9][0-9][0-9][0-9]{ext}"))
    if not frames:
        for alt in (".jpg", ".png", ".webp", ".tif"):
            frames = sorted(out_dir.glob(f"{name}.[0-9][0-9][0-9][0-9]{alt}"))
            if frames:
                break
    if not frames:
        msg = f"No sequence matching '{name}.####{ext}' found in: {out_dir}"
        if not cmds.about(batch=True):
            cmds.confirmDialog(title="Moldavite Video Encoding", message=msg, button=["OK"])
        raise FileNotFoundError(msg)
    ffmpeg = _find_tool("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found.")
    codec = cfg["video_codec"]
    v_ext = "mov" if codec == "prores" else "mp4"
    vid_out = out_dir / f"{name}.{v_ext}"
    items = [{"image": frame, "exr": frame.with_suffix(".exr")} for frame in frames]
    sequence.encode_video(items, job, vid_out, ffmpeg, _find_tool, check_records=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite video ready (<hl>{len(frames)} frames</hl>): {vid_out.name}", pos="midCenterTop", fade=True)
    return vid_out


def _build_tab_aovs_video() -> None:
    g = ensure_globals_node()
    _push_ae_ui_template()
    try:
        _make_tab_scroll()

        cmds.frameLayout(label="Image Output & Compression", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrEnumOptionMenuGrp(label="Image Format", attribute=f"{g}.imageFormat")
        cmds.attrFieldSliderGrp(label="Quality / Compression (%)", attribute=f"{g}.imageQuality", min=1, max=100)
        cmds.attrControlGrp(label="Keep 32-bit HDR EXR", attribute=f"{g}.keepExr")
        cmds.attrControlGrp(label="Transparent Background (RGBA PNG/TIFF)", attribute=f"{g}.transparentBackground")
        _button_row([
            {"label": "JPEG 80% (Sequence)", "command": lambda *_: apply_output_preset("jpeg80")},
            {"label": "PNG Lossless", "command": lambda *_: apply_output_preset("png")},
            {"label": "EXR 32-bit + AOVs", "command": lambda *_: apply_output_preset("exr")},
        ])
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Video Encoding & Output Path (FFmpeg)", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)
        cmds.attrEnumOptionMenuGrp(label="Video Format", attribute=f"{g}.videoFormat")
        cmds.attrFieldSliderGrp(label="Video CRF", attribute=f"{g}.videoCrf", min=10, max=35,
                                annotation="Constant rate factor: lower is higher quality and larger files "
                                           "(10 = high quality, 28 = small files).")
        cmds.attrEnumOptionMenuGrp(label="Encoding Preset", attribute=f"{g}.videoPreset")
        cmds.attrFieldSliderGrp(label="Video FPS", attribute=f"{g}.videoFps", min=1, max=120)
        cmds.attrControlGrp(label="Skip Existing Frames (Resume)", attribute=f"{g}.resumeSkipExisting")
        cmds.attrControlGrp(label="Output Directory", attribute=f"{g}.outputDir")
        _button_row([
            {"label": "Browse Directory...", "command": browse_output_dir},
            {"label": "Encode Existing Sequence", "backgroundColor": (0.35, 0.42, 0.56),
             "command": encode_existing_sequence_from_settings},
        ])
        cmds.attrControlGrp(label="File Prefix", attribute=f"{g}.outputName")
        cmds.separator(height=6, style="in")
        _button_row([
            {"label": "Render Current Frame (VFB)", "backgroundColor": (0.18, 0.48, 0.65),
             "command": lambda *_: render_current_frame_ui()},
            {"label": "Submit Sequence to Queue", "backgroundColor": (0.22, 0.52, 0.34),
             "command": lambda *_: render_sequence_from_settings(background=True)},
        ])
        cmds.setParent("..")
        cmds.setParent("..")

        cmds.frameLayout(label="Multi-AOV Output (EXR)", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=4)
        cmds.attrControlGrp(label="Export AOVs", attribute=f"{g}.exportAovs")
        cmds.attrControlGrp(label="Albedo AOV", attribute=f"{g}.aovAlbedo")
        cmds.attrControlGrp(label="Normal (N) AOV", attribute=f"{g}.aovNormal")
        cmds.attrControlGrp(label="Z-Depth AOV", attribute=f"{g}.aovDepth")
        cmds.attrControlGrp(label="Motion Vectors (motionvec) AOV", attribute=f"{g}.aovMotionvec",
                            annotation="Cycles writes pixel vectors to the next and previous frames. Turn Motion Blur off.")
        cmds.attrControlGrp(label="Object Cryptomatte AOV", attribute=f"{g}.aovCryptomatte")
        cmds.attrControlGrp(label="Cycles World Position AOV", attribute=f"{g}.aovPosition")
        cmds.attrControlGrp(label="Cycles Material Cryptomatte AOV", attribute=f"{g}.aovCryptomatteMaterial")
        cmds.attrControlGrp(label="Cycles Asset Cryptomatte AOV", attribute=f"{g}.aovCryptomatteAsset",
                            annotation="Groups objects by their top-level USD prim.")
        cmds.attrControlGrp(label="Single-File Multilayer EXR", attribute=f"{g}.multilayerExr")
        cmds.attrControlGrp(label="Light Group AOVs (Mixer)", attribute=f"{g}.exportLightGroups")
        cmds.setParent("..")
        cmds.setParent("..")
    finally:
        _pop_ae_ui_template()


def _define_mel_callbacks() -> None:
    """Maya Render Settings penceresi icin gerekli global MEL callback prosedurlerini tanimlar."""
    mel.eval(
        '''
        global proc silicaCreateSamplingTab() {
            python("import silica_maya; silica_maya._build_tab_sampling()");
        }
        global proc silicaUpdateSamplingTab() {}

        global proc silicaCreateColorDenoiseTab() {
            python("import silica_maya; silica_maya._build_tab_color_denoise()");
        }
        global proc silicaUpdateColorDenoiseTab() {}

        global proc silicaCreateAovsVideoTab() {
            python("import silica_maya; silica_maya._build_tab_aovs_video()");
        }
        global proc silicaUpdateAovsVideoTab() {}

        global proc silicaRenderProc(int $w, int $h, int $doShadows, int $doGlowPass, string $camera, string $option) {
            python("import silica_maya; silica_maya.render_frame(width=" + $w + ", height=" + $h + ", open_render_view=True)");
        }
        global proc silicaBatchRenderProc(string $option) {
            python("import silica_maya; silica_maya.render_sequence_from_settings(background=True)");
        }
        '''
    )


def _on_add_tab_create_proc(create_proc: str) -> None:
    """Maya'nin rendererAddOneTabToGlobalsWindowCreateProc kancasi (Arnold ile ayni mekanizma)."""
    if create_proc in (
        "silicaCreateSamplingTab",
        "silicaCreateColorDenoiseTab",
        "silicaCreateAovsVideoTab",
    ):
        mel.eval(create_proc)


def register_maya_renderer() -> None:
    """Moldavite'i Maya'nin kendi Render Settings 'Render Using' listesine sekmeli olarak kaydeder."""
    ensure_globals_node()
    _define_mel_callbacks()
    # Callback kancasini kaydet (sekme iceriginin Maya tarafindan cagrilmasi icin)
    try:
        cmds.callbacks(clearCallbacks=True, owner=RENDERER_NAME)
    except Exception:
        pass
    cmds.callbacks(
        addCallback=_on_add_tab_create_proc,
        hook="rendererAddOneTabToGlobalsWindowCreateProc",
        owner=RENDERER_NAME,
    )

    if not cmds.renderer(RENDERER_NAME, q=True, exists=True):
        cmds.renderer(
            RENDERER_NAME,
            rendererUIName="Moldavite",
            renderProcedure="silicaRenderProc",
            batchRenderProcedure="silicaBatchRenderProc",
        )
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsNode="defaultRenderGlobals")
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsNode="defaultResolution")
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsNode=GLOBALS_NODE)
        # Sekme isimleri MEL UI kontrol adina donustugu icin sadece harf/rakam/bosluk kullanilir (& yasak!)
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsTab=("Common", "createMayaSoftwareCommonGlobalsTab", "updateMayaSoftwareCommonGlobalsTab"))
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsTab=("Moldavite", "silicaCreateSamplingTab", "silicaUpdateSamplingTab"))
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsTab=("Color Denoise", "silicaCreateColorDenoiseTab", "silicaUpdateColorDenoiseTab"))
        cmds.renderer(RENDERER_NAME, e=True, addGlobalsTab=("AOVs Video", "silicaCreateAovsVideoTab", "silicaUpdateAovsVideoTab"))
        print("[Moldavite] Maya Render Settings kaydi tamamlandi: Moldavite")


def open_render_settings(*_args) -> None:
    """Maya'nin kendi Render Settings penceresini Moldavite secili ve 4 sekmesi dolu olarak acar."""
    register_maya_renderer()
    cmds.setAttr("defaultRenderGlobals.currentRenderer", RENDERER_NAME, type="string")
    try:
        mel.eval(f'setCurrentRenderer("{RENDERER_NAME}");')
    except Exception:
        pass

    mel.eval("RenderGlobalsWindow;")
    for mel_cmd in (
        f'setCurrentRenderer("{RENDERER_NAME}");',
        f'addRendererTabsToGlobalsWindow("{RENDERER_NAME}");',
        "updateCurrentRendererTabs;",
        "fillSelectedTabForCurrentRenderer;",
    ):
        try:
            mel.eval(mel_cmd)
        except Exception as exc:
            print(f"[Moldavite] Render Settings MEL notice ({mel_cmd}): {exc}")


def select_shelf() -> None:
    """Moldavite Shelf sekmesini aktif raf olarak secer."""
    if cmds.about(batch=True):
        return
    shelf_top = mel.eval("$tmpVar=$gShelfTopLevel")
    if shelf_top and cmds.tabLayout(shelf_top, exists=True) and cmds.shelfLayout(SHELF_NAME, exists=True):
        cmds.tabLayout(shelf_top, e=True, selectTab=SHELF_NAME)


# ---------------------------------------------------------------------------
# Moldavite Shelf (Raf) & Ust Menu & Hizli Panel
# ---------------------------------------------------------------------------

def create_hdri_skydome(hdri_path: str | None = None) -> str | None:
    """Sahneye Moldavite HDRI Skydome (EnvLight) ekler; dosya verilmezse secim penceresi acar."""
    path = hdri_path
    if not path and not cmds.about(batch=True):
        picked = cmds.fileDialog2(
            caption="Select HDRI / EXR Environment Map (.exr, .hdr, .tx)",
            fileFilter="HDRI Images (*.exr *.hdr *.tx *.png *.jpg);;All Files (*.*)",
            fileMode=1,
        )
        if not picked:
            return None
        path = picked[0]

    light_shape = cmds.ambientLight(name="Silica_HDRI_SkyDome", intensity=1.0)
    tr = cmds.listRelatives(light_shape, parent=True)[0]
    if not cmds.attributeQuery("exposure", node=light_shape, exists=True):
        cmds.addAttr(light_shape, longName="exposure", attributeType="double", defaultValue=0.0)
    if not cmds.attributeQuery("cameraVisibility", node=light_shape, exists=True):
        cmds.addAttr(light_shape, longName="cameraVisibility", attributeType="bool", defaultValue=True)
    if path:
        fnode = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name="Silica_HDRI_File")
        cmds.setAttr(f"{fnode}.fileTextureName", str(path), type="string")
        cmds.connectAttr(f"{fnode}.outColor", f"{light_shape}.color", force=True)
    cmds.select(tr, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg="Moldavite <hl>HDRI Skydome</hl> created (rotate Y to orient environment).", pos="midCenterTop", fade=True)
    return tr


def create_physical_sky_sun(
    elevation: float = 32.0,
    azimuth: float = 45.0,
    turbidity: float = 2.5,
    sun_intensity: float = 1.0,
    sky_intensity: float = 1.0,
) -> dict:
    """Creates a procedural 32-bit HDR Physical Sky dome (EnvLight) paired with a calibrated Directional Sun."""
    import tempfile

    import arnold_lights
    import maya_usd_lights

    ocio_active, rendering_space = maya_usd_lights._maya_color_context(cmds)
    ocio_config = maya_usd_lights._maya_ocio_config_path(cmds) if ocio_active else ""
    space = rendering_space if ocio_active else ""

    proj_root = Path(cmds.workspace(q=True, rootDirectory=True) or tempfile.gettempdir())
    sky_dir = proj_root / "sourceimages" / "silica_sky"
    try:
        sky_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        sky_dir = Path(tempfile.gettempdir()) / "silica_sky"
        sky_dir.mkdir(parents=True, exist_ok=True)
    oiiotool = _find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    ext = ".exr" if oiiotool else ".pfm"
    sky_file = sky_dir / f"physical_sky_e{int(round(elevation))}_a{int(round(azimuth))}_t{int(round(turbidity * 10))}{ext}"
    sky_path = pipeline.generate_physical_sky_pfm(
        sky_file,
        elevation_deg=elevation,
        azimuth_deg=azimuth,
        turbidity=turbidity,
        width=1024,
        height=512,
        oiiotool=oiiotool,
        enable_sun=False,
        rendering_space=space,
        ocio_config=ocio_config,
    )

    def created_light(kind: str, create) -> tuple[str, str]:
        """Long names of the light a command made. Its short shape name repeats in a scene that
        already has a rig (the command names the shape after the transform's base name)."""
        before = set(cmds.ls(type=kind, long=True) or [])
        create()
        shape = next(s for s in cmds.ls(type=kind, long=True) or [] if s not in before)
        return shape, cmds.listRelatives(shape, parent=True, fullPath=True)[0]

    sky_shape, sky_tr = created_light(
        "ambientLight", lambda: cmds.ambientLight(name="Silica_PhysicalSky_Dome", intensity=float(sky_intensity)))
    for attr, typ, val in (("exposure", "double", 0.0), ("cameraVisibility", "bool", True)):
        if not cmds.attributeQuery(attr, node=sky_shape, exists=True):
            cmds.addAttr(sky_shape, longName=attr, attributeType=typ, defaultValue=val)
    fnode = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name="Silica_PhysicalSky_File")
    cmds.setAttr(f"{fnode}.fileTextureName", str(sky_path), type="string")
    if ocio_active:
        try:
            cmds.setAttr(f"{fnode}.ignoreColorSpaceFileRules", True)
            cmds.setAttr(f"{fnode}.colorSpace", "Raw", type="string")
        except RuntimeError:
            pass
    cmds.connectAttr(f"{fnode}.outColor", f"{sky_shape}.color", force=True)

    sun_irrad = pipeline.physical_sky_sun_irradiance(elevation, turbidity)
    to_scene = pipeline.rec709_to_scene_linear_matrix(space, ocio_config) if space else None
    if to_scene is not None:
        sun_irrad = tuple(
            max(0.0, row[0] * sun_irrad[0] + row[1] * sun_irrad[1] + row[2] * sun_irrad[2])
            for row in to_scene
        )
    elif space:
        sun_irrad = tuple(max(0.0, c) for c in arnold_lights.rec709_to_rendering_space(sun_irrad, space))
    peak = max(sun_irrad)
    sun_col = tuple(c / peak for c in sun_irrad) if peak > 0.0 else (1.0, 1.0, 1.0)
    sun_strength = float(sun_intensity) * peak

    sun_shape, sun_tr = created_light(
        "directionalLight", lambda: cmds.directionalLight(name="Silica_PhysicalSun", intensity=sun_strength))
    cmds.setAttr(f"{sun_shape}.color", *sun_col, type="double3")
    cmds.setAttr(f"{sun_shape}.useRayTraceShadows", True)
    for angle_attr in ("lightAngle", "aiAngle"):  # Maya's and Arnold's sun size (degrees)
        if cmds.attributeQuery(angle_attr, node=sun_shape, exists=True):
            cmds.setAttr(f"{sun_shape}.{angle_attr}", 0.51)
    arnold_lights.set_light_exposure(cmds, sun_shape, 0.0)
    cmds.setAttr(f"{sun_tr}.rotateX", -float(elevation))
    cmds.setAttr(f"{sun_tr}.rotateY", 90.0 - float(azimuth))

    rig = cmds.ls(cmds.group([sky_tr, sun_tr], name="Silica_PhysicalSky_Rig"), long=True)[0]
    sky_tr, sun_tr = (f"{rig}|{path.rsplit('|', 1)[-1]}" for path in (sky_tr, sun_tr))
    cmds.select(rig, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(
            amg=f"Moldavite <hl>Physical Sky &amp; Sun</hl> created (Elev {elevation:.0f} deg, Azim {azimuth:.0f} deg).",
            pos="midCenterTop", fade=True,
        )
    return {"rig": rig, "sky": sky_tr, "sun": sun_tr, "sky_map": str(sky_path)}


def install_shelf() -> str | None:
    """Maya ust raf cubuguna Moldavite Shelf sekmesini kurar."""
    if cmds.about(batch=True):
        return None
    shelf_top = mel.eval("$tmpVar=$gShelfTopLevel")
    if not shelf_top or not cmds.tabLayout(shelf_top, exists=True):
        return None

    if cmds.shelfLayout(SHELF_NAME, exists=True):
        children = cmds.shelfLayout(SHELF_NAME, q=True, childArray=True) or []
        for ch in children:
            cmds.deleteUI(ch)
        shelf = SHELF_NAME
    else:
        shelf = cmds.shelfLayout(SHELF_NAME, parent=shelf_top)

    icons_dir = PROJECT_DIR / "icons"
    def _icon(custom_name: str, fallback: str) -> str:
        cand = icons_dir / custom_name
        return str(cand) if cand.is_file() else fallback

    buttons = [
        ("Rendr", "Render Current Frame in Frame Buffer Pro", _icon("silica_render.png", "render.png"),
         "import silica_maya; silica_maya.render_current_frame_ui()"),
        ("IPR", "Toggle the Cycles Live Viewport", _icon("silica_ipr.png", "IPR.png"),
         "import silica_maya; silica_maya.toggle_viewport_ipr()"),
        ("Setng", "Open Maya Render Settings (Moldavite)", _icon("silica_settings.png", "renderGlobals.png"),
         "import silica_maya; silica_maya.open_render_settings()"),
        ("HDRI", "Create HDRI Skydome (EnvLight)", _icon("silica_hdri.png", "ambientlight.svg"),
         "import silica_maya; silica_maya.create_hdri_skydome()"),
        ("Sky", "Create Physical Sky & Sun Rig", _icon("silica_sky.png", "directionallight.svg"),
         "import silica_maya; silica_maya.create_physical_sky_sun()"),
        ("Lib", "Open Studio Material & Light Library", _icon("silica_library.png", "hypershade.png"),
         "import silica_maya; silica_maya.show_studio_library()"),
        ("PBR", "Convert Selected Legacy Materials to Standard Surface", "hypershade.png",
         "import silica_materials_convert; silica_materials_convert.convert_legacy_materials()"),
        ("Anim", "Submit Animation & Video to Background Queue", _icon("silica_anim.png", "playblast.png"),
         "import silica_maya; silica_maya.render_sequence_from_settings(background=True)"),
        ("TX", "Convert Maya File Textures to .tx", _icon("silica_tx.png", "fileTexture.png"),
         "import silica_maya; silica_maya.prepare_maya_file_textures()"),
        ("View", "Open Frame Buffer Pro Window", _icon("silica_view.png", "renderView.png"),
         "import silica_maya; silica_maya.show_render_view()"),
    ]
    for label, tip, icon, cmd_str in buttons:
        cmds.shelfButton(
            parent=shelf,
            image=icon,
            imageOverlayLabel=label,
            overlayLabelColor=(0.95, 0.95, 0.95),
            overlayLabelBackColor=(0.12, 0.28, 0.40, 0.78),
            annotation=tip,
            command=cmd_str,
            sourceType="python",
            width=36,
            height=36,
        )
    print(f"[Moldavite] Shelf kuruldu: {SHELF_NAME}")
    return shelf


def show_window(*_args) -> str:
    """Hizli erisim isteyenler icin kompakt panel — tum detayli ayarlar Maya Render Settings icindedir."""
    open_render_settings()
    return "unifiedRenderGlobalsWindow"


def create_vdb_volume(vdb_path: str | None = None) -> str | None:
    """Sahneye Moldavite OpenVDB Hacim (duman/bulut/ates) dugumu ekler."""
    path = vdb_path
    if not path and not cmds.about(batch=True):
        picked = cmds.fileDialog2(
            caption="Select OpenVDB Volume File (.vdb)",
            fileFilter="OpenVDB (*.vdb);;All Files (*.*)",
            fileMode=1,
        )
        if not picked:
            return None
        path = picked[0]
    loc = cmds.spaceLocator(name="Silica_VDB_Volume")[0]
    cmds.addAttr(loc, longName="silicaVdbFile", dataType="string")
    cmds.setAttr(f"{loc}.silicaVdbFile", str(path or ""), type="string")
    cmds.addAttr(loc, longName="silicaVdbDensityGrid", dataType="string")
    cmds.setAttr(f"{loc}.silicaVdbDensityGrid", "density", type="string")
    cmds.addAttr(loc, longName="silicaVdbDensity", attributeType="double", defaultValue=1.0)
    cmds.addAttr(loc, longName="silicaVdbColor", attributeType="float3", usedAsColor=True)
    cmds.addAttr(loc, longName="silicaVdbColorR", attributeType="float", parent="silicaVdbColor", defaultValue=0.88)
    cmds.addAttr(loc, longName="silicaVdbColorG", attributeType="float", parent="silicaVdbColor", defaultValue=0.90)
    cmds.addAttr(loc, longName="silicaVdbColorB", attributeType="float", parent="silicaVdbColor", defaultValue=0.94)
    cmds.select(loc, replace=True)
    return loc


def create_shadow_catcher() -> str:
    """Creates an Moldavite Shadow Catcher ground plane (or assigns Shadow Catcher to selected meshes)."""
    sel = cmds.ls(selection=True, long=True) or []
    meshes = []
    for n in sel:
        if cmds.nodeType(n) == "mesh":
            meshes.append(n)
        else:
            meshes.extend(cmds.listRelatives(n, shapes=True, type="mesh", fullPath=True, noIntermediate=True) or [])
    sh = cmds.shadingNode("openPBRSurface", asShader=True, name="Silica_ShadowCatcher_Mat")
    cmds.addAttr(sh, longName="silicaShadowCatcher", attributeType="bool", defaultValue=True)
    cmds.setAttr(f"{sh}.baseColor", 0.25, 0.25, 0.25, type="double3")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="Silica_ShadowCatcher_SG")
    cmds.connectAttr(f"{sh}.outColor", f"{sg}.surfaceShader", force=True)
    if meshes:
        cmds.sets(meshes, edit=True, forceElement=sg)
        target = sel[0]
    else:
        target = cmds.polyPlane(name="Silica_ShadowCatcher", width=30, height=30, sx=1, sy=1)[0]
        cmds.sets(target, edit=True, forceElement=sg)
        cmds.select(target, replace=True)
    return target


def render_all_cameras_batch(output_dir: str | None = None, cameras: list[str] | None = None) -> dict:
    """Renders all renderable (non-orthographic) cameras in the scene sequentially into per-camera files."""
    import re

    cfg = read_render_settings()
    base_dir = Path(output_dir or cfg["output_dir"]) / "multi_camera"
    base_dir.mkdir(parents=True, exist_ok=True)
    cur_f = int(cmds.currentTime(q=True))

    cam_list = list(cameras) if cameras else []
    if not cam_list:
        for cshape in cmds.ls(type="camera", long=True) or []:
            if cmds.getAttr(f"{cshape}.orthographic"):
                continue
            if not cmds.getAttr(f"{cshape}.renderable"):
                continue
            tr = (cmds.listRelatives(cshape, parent=True, fullPath=True) or [cshape])[0]
            cam_list.append(tr)
        if not cam_list:
            cam_list = ["persp"]

    results: dict[str, str] = {}
    for cam in cam_list:
        short = cam.split("|")[-1]
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", short).strip("_") or "cam"
        out_exr = base_dir / safe / f"{cfg['output_name']}_{safe}.{cur_f:04d}.exr"
        out = render_frame(output_exr=str(out_exr), camera=cam, open_render_view=False)
        results[short] = str(out)
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite: <hl>{len(results)} cameras</hl> rendered to {base_dir.name}.", pos="midCenterTop", fade=True)
    return results


def pack_scene_archive(target_dir: str | None = None) -> dict:
    """Collects the current scene file plus all referenced Maya file textures, .tx maps, HDRIs, IES, VDBs, and USD stages into one portable archive folder."""
    import json
    import shutil
    import time as _time

    dest = target_dir
    if not dest and not cmds.about(batch=True):
        picked = cmds.fileDialog2(caption="Select Destination Folder for Scene Archive", fileMode=3)
        if not picked:
            return {}
        dest = picked[0]
    if not dest:
        cfg = read_render_settings()
        dest = str(Path(cfg["output_dir"]) / f"scene_archive_{int(_time.time())}")

    root = Path(dest).expanduser().resolve()
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    missing: list[str] = []
    seen: set[Path] = set()

    def _collect(raw_path: str) -> None:
        raw = (raw_path or "").strip()
        if not raw:
            return
        p = Path(raw).expanduser()
        if not p.is_file():
            missing.append(raw)
            return
        rp = p.resolve()
        if rp in seen:
            return
        seen.add(rp)
        dst = assets_dir / rp.name
        if dst.exists() and dst.resolve() != rp:
            dst = assets_dir / f"{rp.stem}_{len(seen)}{rp.suffix}"
        shutil.copy2(rp, dst)
        copied.append(str(dst))
        tx_pair = rp.with_suffix(".tx")
        if tx_pair.is_file() and tx_pair.resolve() not in seen:
            seen.add(tx_pair.resolve())
            shutil.copy2(tx_pair, assets_dir / tx_pair.name)
            copied.append(str(assets_dir / tx_pair.name))

    scene_file = cmds.file(q=True, sceneName=True) or ""
    if scene_file and Path(scene_file).is_file():
        shutil.copy2(scene_file, root / Path(scene_file).name)

    for fnode in cmds.ls(type="file") or []:
        _collect(cmds.getAttr(f"{fnode}.fileTextureName") or "")
    for node in cmds.ls(long=True) or []:
        for attr in ("silicaHdriTexture", "silicaIesProfile", "silicaMtlxFile", "silicaVdbFile"):
            if cmds.attributeQuery(attr, node=node, exists=True):
                _collect(cmds.getAttr(f"{node}.{attr}") or "")
    if cmds.pluginInfo("mayaUsdPlugin", q=True, loaded=True):
        for proxy in cmds.ls(type="mayaUsdProxyShape", long=True) or []:
            _collect(cmds.getAttr(f"{proxy}.filePath") or "")

    manifest = {
        "scene": Path(scene_file).name if scene_file else "unsaved",
        "archive_root": str(root),
        "assets_copied": len(copied),
        "missing_assets": missing,
        "files": [Path(c).name for c in copied],
    }
    (root / "archive_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite <hl>Pack Scene</hl> complete: {len(copied)} assets archived.", pos="midCenterTop", fade=True)
    return manifest


def render_all_render_layers(output_dir: str | None = None) -> dict:
    """Sahnedeki tum aktif (renderable) Maya Render Setup veya Legacy Render Layer katmanlarini ayri klasorlere render alir."""
    cfg = read_render_settings()
    base_dir = Path(output_dir or cfg["output_dir"])
    cur_f = int(cmds.currentTime(q=True))
    results = {}

    if cmds.mayaHasRenderSetup():
        from maya.app.renderSetup.model import renderSetup as rs_mod

        rs = rs_mod.instance()
        original_layer = rs.getVisibleRenderLayer() or rs.getDefaultRenderLayer()
        layers = [rs.getDefaultRenderLayer(), *(rs.getRenderLayers() or [])]
        try:
            for layer in layers:
                if not layer.isRenderable():
                    continue
                name = layer.name()
                try:
                    rs.switchToLayer(layer)
                    cmds.refresh(force=True)
                    exr = base_dir / name / f"{cfg['output_name']}_{name}.{cur_f:04d}.exr"
                    results[name] = str(render_frame(output_exr=str(exr), open_render_view=False))
                except Exception as exc:
                    raise RuntimeError(f"Render Setup katmanı '{name}': {exc}") from exc
        finally:
            rs.switchToLayer(original_layer)
    else:
        cur_layer = cmds.editRenderLayerGlobals(q=True, currentRenderLayer=True)
        layers = [
            ly for ly in (cmds.ls(type="renderLayer") or [])
            if not cmds.referenceQuery(ly, isNodeReferenced=True)
            and cmds.getAttr(f"{ly}.renderable")
        ]
        if not layers:
            layers = [cur_layer]
        try:
            for ly in layers:
                cmds.editRenderLayerGlobals(currentRenderLayer=ly)
                cmds.refresh(force=True)
                layer_dir = base_dir / ly
                layer_dir.mkdir(parents=True, exist_ok=True)
                exr_p = layer_dir / f"{cfg['output_name']}_{ly}.{cur_f:04d}.exr"
                out = render_frame(output_exr=str(exr_p), open_render_view=False)
                results[ly] = str(out)
        finally:
            if cur_layer and cmds.objExists(cur_layer):
                cmds.editRenderLayerGlobals(currentRenderLayer=cur_layer)

    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite: <hl>{len(results)} Render Layer</hl> tamamlandi.", pos="midCenterTop", fade=True)
    return results


def make_selected_mesh_light(intensity: float = 2.0, exposure: float | None = None, color=(1.0, 1.0, 1.0),
                             normalize: bool = True) -> list[str]:
    """Secili poligon nesneleri Moldavite MeshLight olarak isaretler.

    The attributes mean what they mean on Arnold's aiMeshLight. Without an exposure the light keeps
    the brightness this command gave before mesh lights followed Arnold, as the light presets do.
    """
    if exposure is None:
        exposure = arnold_lights.LEGACY_EXPOSURE["meshLight"]
    ensure_light_units_current()
    sel = cmds.ls(selection=True, long=True) or []
    done: list[str] = []
    for node in sel:
        if not cmds.attributeQuery("silicaMeshLight", node=node, exists=True):
            cmds.addAttr(node, longName="silicaMeshLight", attributeType="bool", defaultValue=True)
        cmds.setAttr(silica_compat.writable_plug(cmds, node, "silicaMeshLight"), True)
        if not cmds.attributeQuery("silicaLightIntensity", node=node, exists=True):
            cmds.addAttr(node, longName="silicaLightIntensity", attributeType="double", defaultValue=float(intensity))
        if not cmds.attributeQuery("silicaLightExposure", node=node, exists=True):
            cmds.addAttr(node, longName="silicaLightExposure", attributeType="double", defaultValue=float(exposure))
        if not cmds.attributeQuery("silicaLightNormalize", node=node, exists=True):
            cmds.addAttr(node, longName="silicaLightNormalize", attributeType="bool", defaultValue=bool(normalize))
        if not cmds.attributeQuery("silicaLightVisibleInCamera", node=node, exists=True):
            cmds.addAttr(node, longName="silicaLightVisibleInCamera", attributeType="bool", defaultValue=True)
        if not cmds.attributeQuery("silicaLightColor", node=node, exists=True):
            cmds.addAttr(node, longName="silicaLightColor", attributeType="float3", usedAsColor=True)
            cmds.addAttr(node, longName="silicaLightColorR", attributeType="float", parent="silicaLightColor", defaultValue=float(color[0]))
            cmds.addAttr(node, longName="silicaLightColorG", attributeType="float", parent="silicaLightColor", defaultValue=float(color[1]))
            cmds.addAttr(node, longName="silicaLightColorB", attributeType="float", parent="silicaLightColor", defaultValue=float(color[2]))
        done.append(node)
    if done and not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite <hl>MeshLight</hl> assigned ({len(done)} objects).", pos="midCenterTop", fade=True)
    return done


def assign_ies_profile(ies_path: str | None = None) -> list[str]:
    """Assigns an IESNA (.ies) photometric profile to selected SpotLight or PointLight nodes."""
    path = ies_path
    if not path and not cmds.about(batch=True):
        picked = cmds.fileDialog2(caption="Select IES Light Profile (.ies)", fileFilter="IES Profiles (*.ies);;All Files (*.*)", fileMode=1)
        if not picked:
            return []
        path = picked[0]
    if not path:
        return []
    sel = cmds.ls(selection=True, long=True) or []
    done: list[str] = []
    for node in sel:
        shapes = cmds.listRelatives(node, shapes=True, fullPath=True) or [node]
        for sh in shapes:
            if cmds.nodeType(sh) in ("spotLight", "pointLight"):
                if not cmds.attributeQuery("silicaIesProfile", node=sh, exists=True):
                    cmds.addAttr(sh, longName="silicaIesProfile", dataType="string")
                cmds.setAttr(silica_compat.writable_plug(cmds, sh, "silicaIesProfile"), str(path), type="string")
                done.append(sh)
    if done and not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite <hl>IES Profile</hl> assigned: {Path(path).name}", pos="midCenterTop", fade=True)
    return done


def show_queue_monitor(*_args):
    """PySide6 Arka Plan Render Kuyrugu Izleyici penceresini acar."""
    import silica_render_view
    return silica_render_view.show_queue_monitor()


STUDIO_PRESETS: dict[str, dict] = {
    "urun_studyosu": {
        "pixelSamplesSqrt": 4, "lightSamplesSqrt": 1, "bsdfSamplesSqrt": 1,
        "maxDepth": 8, "maxDiffuseDepth": 3, "maxGlossyDepth": 5, "maxMirrorDepth": 8,
        "adaptiveSampling": True, "adaptiveError": 0.02, "enableDenoise": True, "denoiseMix": 100,
        "tonemapMode": 0, "exposure": 1.08, "enablePostFx": True, "glareType": 0, "bloomIntensity": 0.25,
    },
    "mimari_ic_mekan": {
        "pixelSamplesSqrt": 6, "lightSamplesSqrt": 2, "bsdfSamplesSqrt": 1,
        "maxDepth": 10, "maxDiffuseDepth": 5, "maxGlossyDepth": 5, "maxMirrorDepth": 8,
        "adaptiveSampling": True, "adaptiveError": 0.015, "enableSampleClamping": True, "sampleClampingValue": 12.0,
        "enableDenoise": True, "oidnQuality": 0, "tonemapMode": 0, "exposure": 1.23,
    },
    "hizli_animasyon": {
        "pixelSamplesSqrt": 2, "lightSamplesSqrt": 1, "bsdfSamplesSqrt": 1,
        "maxDepth": 4, "maxDiffuseDepth": 2, "maxGlossyDepth": 3, "maxMirrorDepth": 4,
        "adaptiveSampling": False, "enableDenoise": True, "oidnQuality": 1,
        "imageFormat": 1, "imageQuality": 80, "keepExr": False, "videoFormat": 0,
    },
}


def apply_studio_preset(key: str) -> dict:
    """Hazir studyo presetlerinden birini (urun_studyosu, mimari_ic_mekan, hizli_animasyon) uygular."""
    g = ensure_globals_node()
    preset = STUDIO_PRESETS.get(key)
    if not preset:
        raise ValueError(f"Bilinmeyen preset: {key}")
    for attr, val in preset.items():
        if cmds.attributeQuery(attr, node=g, exists=True):
            if isinstance(val, str):
                cmds.setAttr(f"{g}.{attr}", val, type="string")
            else:
                cmds.setAttr(f"{g}.{attr}", val)
    return read_render_settings()


def save_settings_preset(path: str | None = None) -> Path | None:
    """silicaGlobals ayarlarini JSON preset dosyasi olarak kaydeder."""
    import json
    g = ensure_globals_node()
    target = path
    if not target and not cmds.about(batch=True):
        picked = cmds.fileDialog2(caption="Save Moldavite Preset (.json)", fileFilter="JSON Preset (*.json)", fileMode=0)
        if not picked:
            return None
        target = picked[0]
    if not target:
        return None
    attrs = cmds.listAttr(g, userDefined=True) or []
    data = {}
    for a in attrs:
        try:
            data[a] = cmds.getAttr(f"{g}.{a}")
        except Exception:
            pass
    out = Path(target)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_settings_preset(path: str | None = None) -> dict | None:
    """Loads silicaGlobals settings from a JSON preset file."""
    import json
    g = ensure_globals_node()
    target = path
    if not target and not cmds.about(batch=True):
        picked = cmds.fileDialog2(caption="Load Moldavite Preset (.json)", fileFilter="JSON Preset (*.json)", fileMode=1)
        if not picked:
            return None
        target = picked[0]
    if not target or not Path(target).is_file():
        return None
    data = json.loads(Path(target).read_text(encoding="utf-8"))
    for attr, val in data.items():
        if cmds.attributeQuery(attr, node=g, exists=True):
            try:
                if isinstance(val, str):
                    cmds.setAttr(f"{g}.{attr}", val, type="string")
                else:
                    cmds.setAttr(f"{g}.{attr}", val)
            except Exception:
                pass
    return read_render_settings()


def clear_baked_cache() -> dict:
    """Clears temporary baked texture/bump/IES cache under /tmp/silica_baked_tex."""
    import tempfile
    cache_dir = Path(tempfile.gettempdir()) / "silica_baked_tex"
    removed = 0
    freed_bytes = 0
    if cache_dir.exists():
        for f in cache_dir.iterdir():
            if f.is_file():
                freed_bytes += f.stat().st_size
                f.unlink(missing_ok=True)
                removed += 1
    return {"files_removed": removed, "freed_mb": round(freed_bytes / (1024 * 1024), 2)}


def assign_light_group(group_name: str | None = None) -> list[str]:
    """Assigns an LPE Light Group label (silicaLightGroup) to selected lights."""
    name = group_name
    if not name and not cmds.about(batch=True):
        res = cmds.promptDialog(title="Assign Light Group", message="Light Group Name (e.g. key, fill, rim, env):", button=["OK", "Cancel"], defaultButton="OK")
        if res != "OK":
            return []
        name = (cmds.promptDialog(q=True, text=True) or "").strip()
    if not name:
        return []
    done: list[str] = []
    for node in cmds.ls(selection=True, long=True) or []:
        shapes = cmds.listRelatives(node, shapes=True, fullPath=True) or [node]
        target = shapes[0]
        if not cmds.attributeQuery("silicaLightGroup", node=target, exists=True):
            cmds.addAttr(target, longName="silicaLightGroup", dataType="string")
        cmds.setAttr(silica_compat.writable_plug(cmds, target, "silicaLightGroup"), name, type="string")
        done.append(target)
    return done


def browse_ocio_config(*_args) -> None:
    g = ensure_globals_node()
    picked = cmds.fileDialog2(caption="Select OpenColorIO Config (.ocio)", fileFilter="OCIO Config (*.ocio);;All Files (*.*)", fileMode=1)
    if picked:
        cmds.setAttr(f"{g}.ocioConfigPath", str(picked[0]), type="string")


def assign_mtlx_file(mtlx_path: str | None = None) -> list[str]:
    """Binds a MaterialX (.mtlx) file to selected shader nodes."""
    path = mtlx_path
    if not path and not cmds.about(batch=True):
        picked = cmds.fileDialog2(caption="Select MaterialX File (.mtlx)", fileFilter="MaterialX (*.mtlx);;All Files (*.*)", fileMode=1)
        if not picked:
            return []
        path = picked[0]
    if not path:
        return []
    done: list[str] = []
    for node in cmds.ls(selection=True) or []:
        if not cmds.attributeQuery("silicaMtlxFile", node=node, exists=True):
            cmds.addAttr(node, longName="silicaMtlxFile", dataType="string")
        cmds.setAttr(f"{node}.silicaMtlxFile", str(path), type="string")
        done.append(node)
    return done


def run_system_diagnostics() -> list[dict]:
    """Check the Cycles build, image tools and cache."""
    import tempfile
    checks = []
    def _add(name: str, ok: bool, detail: str):
        checks.append({"name": name, "ok": bool(ok), "detail": detail})

    import cycles_render

    install = cycles_render.find_install()
    _add("Cycles Renderer", install is not None, str(install.root) if install else _cycles_status_text().strip())
    metalfx_bin = pipeline.metalfx_upscale_path()
    _add("MetalFX Spatial Upscaler (GPU)", metalfx_bin.is_file(), str(metalfx_bin))
    from silica_oidn import library_for

    oidn = library_for()
    _add("Cycles OIDN Library", bool(oidn), str(oidn or "Not found in the Cycles install"))
    oiio = _find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    _add("oiiotool (HDR / Multilayer)", bool(oiio), str(oiio or "Not found (build the Cycles install)"))
    mk = _find_tool("maketx", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/maketx"])
    _add("maketx (.tx Converter)", bool(mk), str(mk or "Not found"))
    ff = _find_tool("ffmpeg")
    _add("FFmpeg (Video / Image Fallback)", bool(ff), str(ff or "Not found"))
    xml_desc = PROJECT_DIR / "rendererDesc" / "silicaRenderer.xml"
    _add("Batch CLI Renderer XML", xml_desc.is_file(), str(xml_desc))
    maya_app_dir = os.environ.get("MAYA_APP_DIR")
    mod_file = (
        Path(maya_app_dir) / "2027/modules/Moldavite.mod"
        if maya_app_dir
        else Path.home() / "Library/Preferences/Autodesk/maya/2027/modules/Moldavite.mod"
    )
    try:
        mod_ok = mod_file.is_file()
    except OSError:
        mod_ok = False
    _add("Maya 2027 Auto-Load Module", mod_ok, str(mod_file))
    try:
        import numpy as np
        _add("NumPy (60fps HDR VFB)", True, f"v{np.__version__}")
    except Exception:
        _add("NumPy (60fps HDR VFB)", False, "Missing")
    cache_dir = Path(tempfile.gettempdir()) / "silica_baked_tex"
    c_size = sum(f.stat().st_size for f in cache_dir.iterdir() if f.is_file()) if cache_dir.exists() else 0
    _add("Baked Texture Cache", True, f"{c_size / (1024 * 1024):.1f} MB ({cache_dir})")
    return checks


def show_diagnostics(*_args):
    import silica_render_view
    return silica_render_view.show_diagnostics_dialog()


def collect_diagnostics(*_args):
    import silica_diagnostics
    return silica_diagnostics.collect_diagnostics_ui()


def show_light_mixer(*_args):
    import silica_render_view
    return silica_render_view.show_light_mixer_dialog()


def show_studio_library(*_args):
    import silica_library
    return silica_library.show_library_dialog()


def import_usdz_asset(usdz_path: str | None = None, target_height: float = 180.0) -> str | None:
    """Unpacks a .usdz asset, converts color textures to sRGB->Linear .tx, creates a mayaUsdProxyShape,
    normalizes its height to target_height (cm), and grounds it cleanly at Y=0.
    """
    import re
    import tempfile
    import zipfile

    path = usdz_path
    if not path and not cmds.about(batch=True):
        picked = cmds.fileDialog2(
            caption="Import USDZ Asset (.usdz)",
            fileFilter="USDZ Packages (*.usdz);;All Files (*.*)",
            fileMode=1,
        )
        if not picked:
            return None
        path = picked[0]
    if not path:
        return None
    src = Path(path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"USDZ file not found: {src}")

    ensure_plugins()
    proj_root = Path(cmds.workspace(q=True, rootDirectory=True) or tempfile.gettempdir())
    safe_name = re.sub(r"[^A-Za-z0-9_]+", "_", src.stem).strip("_") or "USDZ_Asset"
    unpack_root = proj_root / "assets" / "silica_usdz" / safe_name
    try:
        unpack_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        unpack_root = Path(tempfile.gettempdir()) / "silica_usdz" / safe_name
        unpack_root.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(src, "r") as zf:
        zf.extractall(unpack_root)

    stage_file = None
    for ext in (".usdc", ".usda", ".usd"):
        cands = sorted(unpack_root.glob(f"*{ext}"))
        if cands:
            stage_file = cands[0]
            break
    if stage_file is None:
        for ext in (".usdc", ".usda", ".usd"):
            cands = sorted(unpack_root.rglob(f"*{ext}"))
            if cands:
                stage_file = cands[0]
                break
    if stage_file is None:
        raise RuntimeError(f"No USD stage (.usdc/.usda/.usd) found inside {src.name}")

    tr = cmds.createNode("transform", name=safe_name)
    shape = cmds.createNode("mayaUsdProxyShape", name=f"{safe_name}Shape", parent=tr)
    cmds.setAttr(f"{shape}.filePath", str(stage_file), type="string")

    try:
        from pxr import Usd, UsdGeom
        stage = Usd.Stage.Open(str(stage_file))
        if stage:
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy])
            rng = cache.ComputeWorldBound(stage.GetPseudoRoot()).ComputeAlignedRange()
            if not rng.IsEmpty():
                mn, mx = rng.GetMin(), rng.GetMax()
                height = float(mx[1] - mn[1])
                scale = (float(target_height) / height) if (target_height > 0 and height > 1e-4) else 1.0
                cx = (float(mn[0]) + float(mx[0])) * 0.5
                cz = (float(mn[2]) + float(mx[2])) * 0.5
                cmds.setAttr(f"{tr}.scale", scale, scale, scale, type="double3")
                cmds.setAttr(f"{tr}.translate", -cx * scale, -float(mn[1]) * scale, -cz * scale, type="double3")
    except Exception:
        pass

    cmds.select(tr, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite imported USDZ: <hl>{safe_name}</hl>", pos="midCenterTop", fade=True)
    return tr


def create_turntable_setup(frames: int = 72, add_light_rig: bool = True) -> dict:
    """Creates a calibrated 360-degree lookdev turntable camera orbiting the selected object(s) or scene."""
    import math

    frames = max(12, int(frames))
    sel = cmds.ls(selection=True, long=True) or []
    if not sel:
        meshes = cmds.ls(type="mesh", long=True, noIntermediate=True) or []
        proxies = cmds.ls(type="mayaUsdProxyShape", long=True) or [] if cmds.pluginInfo("mayaUsdPlugin", q=True, loaded=True) else []
        sel = list({(cmds.listRelatives(n, parent=True, fullPath=True) or [n])[0] for n in (*meshes, *proxies)})
    if sel:
        bb = cmds.exactWorldBoundingBox(*sel)
        cx, cy, cz = (bb[0] + bb[3]) * 0.5, (bb[1] + bb[4]) * 0.5, (bb[2] + bb[5]) * 0.5
        radius = max(10.0, math.hypot(bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]) * 0.5)
    else:
        cx, cy, cz, radius = 0.0, 90.0, 0.0, 100.0

    pivot = cmds.spaceLocator(name="Silica_Turntable_Pivot")[0]
    cmds.setAttr(f"{pivot}.translate", cx, cy, cz, type="double3")
    cmds.setAttr(f"{pivot}.visibility", False)

    cam_tr, cam_shape = cmds.camera(name="Silica_Turntable_Cam")
    cmds.setAttr(f"{cam_shape}.focalLength", 50.0)
    cmds.setAttr(f"{cam_shape}.nearClipPlane", max(0.1, radius * 0.01))
    cmds.setAttr(f"{cam_shape}.farClipPlane", max(10000.0, radius * 40.0))
    cam_tr = cmds.parent(cam_tr, pivot)[0]
    cmds.setAttr(f"{cam_tr}.translate", 0.0, radius * 0.32, radius * 2.75, type="double3")
    cmds.setAttr(f"{cam_tr}.rotate", -7.0, 0.0, 0.0, type="double3")

    cmds.setKeyframe(pivot, attribute="rotateY", time=1, value=0.0)
    cmds.setKeyframe(pivot, attribute="rotateY", time=frames + 1, value=360.0)
    cmds.keyTangent(pivot, attribute="rotateY", inTangentType="linear", outTangentType="linear")
    cmds.playbackOptions(minTime=1, maxTime=frames, animationStartTime=1, animationEndTime=frames)
    cmds.setAttr("defaultRenderGlobals.startFrame", 1)
    cmds.setAttr("defaultRenderGlobals.endFrame", frames)

    rig_created = None
    if add_light_rig and not (cmds.ls(lights=True) or []):
        import silica_library
        rig_created = silica_library.create_light_rig("softbox_hdri_dome")

    panel = get_active_model_panel()
    if panel and not cmds.about(batch=True):
        try:
            cmds.lookThru(panel, cam_tr)
        except Exception:
            pass
        cmds.inViewMessage(
            amg=f"Moldavite <hl>360° Turntable</hl> ready ({frames} frames, linear orbit).",
            pos="midCenterTop",
            fade=True,
        )
    return {"pivot": pivot, "camera": cam_tr, "frames": frames, "light_rig": rig_created}


def _create_area_light(name: str) -> tuple[str, str]:
    """A Maya areaLight named ``name`` (transform) and its shape; the light library and the scene
    converter build their area lights with it."""
    light = cmds.shadingNode("areaLight", asLight=True, name=f"{name}Shape")
    transform = cmds.listRelatives(light, parent=True, fullPath=True)[0] if cmds.nodeType(light) == "areaLight" else light
    transform = cmds.rename(transform, name)
    return transform, cmds.listRelatives(transform, shapes=True, type="areaLight", fullPath=True)[0]


def _preset_exposure(shape: str, kind: str) -> None:
    """Keep a preset light as bright as it was designed before light units were made to match
    Arnold. Sets aiExposure, or a custom exposure without MtoA."""
    arnold_lights.set_light_exposure(cmds, shape, arnold_lights.LEGACY_EXPOSURE[kind])


def create_gobo_spotlight(pattern: str = "window_blinds") -> str:
    """Creates a SpotLight with a procedural Gobo projection map (window_blinds, forest_leaves, studio_slats, radial_grid)."""
    import tempfile

    proj_root = Path(cmds.workspace(q=True, rootDirectory=True) or tempfile.gettempdir())
    gobo_dir = proj_root / "sourceimages" / "silica_gobo"
    try:
        gobo_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        gobo_dir = Path(tempfile.gettempdir()) / "silica_gobo"
        gobo_dir.mkdir(parents=True, exist_ok=True)
    maketx = _find_tool("maketx", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/maketx"])
    gobo_path = pipeline.generate_gobo_png(gobo_dir / f"gobo_{pattern}.png", pattern=pattern, res=512, maketx=maketx)

    lshape = cmds.spotLight(name=f"Silica_Gobo_{pattern}", intensity=15.0, coneAngle=48.0)
    cmds.setAttr(f"{lshape}.penumbraAngle", 6.0)
    _preset_exposure(lshape, "spotLight")
    tr = cmds.listRelatives(lshape, parent=True, fullPath=True)[0]
    cmds.setAttr(f"{tr}.translate", 6.0, 7.0, 6.0, type="double3")
    cmds.setAttr(f"{tr}.rotate", -42.0, 45.0, 0.0, type="double3")
    fnode = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"Silica_GoboFile_{pattern}")
    cmds.setAttr(f"{fnode}.fileTextureName", str(gobo_path), type="string")
    cmds.connectAttr(f"{fnode}.outColor", f"{lshape}.color", force=True)
    cmds.select(tr, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite <hl>Gobo Spotlight ({pattern})</hl> created.", pos="midCenterTop", fade=True)
    return tr


def create_lookdev_studio() -> dict:
    """Creates a calibrated Lookdev Studio: infinite cyclorama sweep, Chrome + 18% Gray spheres, and 24-patch ColorChecker."""
    created: list[str] = []

    def _make_pbr(name: str, color: tuple[float, float, float], metal: float = 0.0, rough: float = 0.5) -> str:
        sh = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{name}_Mat")
        cmds.setAttr(f"{sh}.baseColor", color[0], color[1], color[2], type="double3")
        cmds.setAttr(f"{sh}.baseMetalness", metal)
        cmds.setAttr(f"{sh}.specularRoughness", rough)
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}_SG")
        cmds.connectAttr(f"{sh}.outColor", f"{sg}.surfaceShader", force=True)
        return sg

    # 1. Curved infinite cyclorama backdrop
    cyc = cmds.polyPlane(name="Lookdev_Cyclorama", width=26, height=26, sx=1, sy=12)[0]
    for row in range(7, 13):
        t = (row - 6) / 6.0
        y_up = (t * t) * 10.0
        z_back = -13.0 + (1.0 - t) * 4.0
        for col in range(2):
            vtx = row * 2 + col
            pos = cmds.pointPosition(f"{cyc}.vtx[{vtx}]", world=True)
            cmds.xform(f"{cyc}.vtx[{vtx}]", worldSpace=True, translation=(pos[0], y_up, z_back))
    cmds.setAttr(f"{cyc}.displaySmoothMesh", 2)
    cmds.sets(cyc, edit=True, forceElement=_make_pbr("Lookdev_Cyclorama", (0.36, 0.37, 0.39), 0.0, 0.72))
    created.append(cyc)

    # 2. Calibrated Chrome & 18% Middle-Gray reference spheres
    chrome = cmds.polySphere(name="Lookdev_Chrome_Ball", radius=0.9, sx=36, sy=24)[0]
    cmds.setAttr(f"{chrome}.translate", -1.4, 0.9, -2.5, type="double3")
    cmds.sets(chrome, edit=True, forceElement=_make_pbr("Lookdev_Chrome", (0.96, 0.96, 0.97), 1.0, 0.015))
    created.append(chrome)

    gray = cmds.polySphere(name="Lookdev_Gray18_Ball", radius=0.9, sx=36, sy=24)[0]
    cmds.setAttr(f"{gray}.translate", 1.4, 0.9, -2.5, type="double3")
    cmds.sets(gray, edit=True, forceElement=_make_pbr("Lookdev_Gray18", (0.18, 0.18, 0.18), 0.0, 0.75))
    created.append(gray)

    # 3. 24-patch Macbeth ColorChecker chart (linearized sRGB values)
    macbeth = [
        (0.17, 0.08, 0.05), (0.56, 0.31, 0.22), (0.12, 0.20, 0.34), (0.11, 0.15, 0.06), (0.24, 0.21, 0.45), (0.13, 0.50, 0.40),
        (0.68, 0.20, 0.03), (0.08, 0.10, 0.38), (0.54, 0.09, 0.12), (0.11, 0.04, 0.15), (0.35, 0.50, 0.06), (0.76, 0.37, 0.03),
        (0.03, 0.05, 0.31), (0.07, 0.31, 0.08), (0.45, 0.04, 0.04), (0.83, 0.58, 0.02), (0.50, 0.09, 0.31), (0.01, 0.24, 0.39),
        (0.90, 0.90, 0.89), (0.59, 0.59, 0.59), (0.36, 0.36, 0.36), (0.18, 0.18, 0.18), (0.09, 0.09, 0.09), (0.03, 0.03, 0.03),
    ]
    board = cmds.polyCube(name="Lookdev_ColorChecker_Frame", width=2.8, height=1.9, depth=0.06)[0]
    cmds.setAttr(f"{board}.translate", 0.0, 1.0, -4.2, type="double3")
    cmds.sets(board, edit=True, forceElement=_make_pbr("Lookdev_ChartFrame", (0.025, 0.025, 0.025), 0.0, 0.65))
    chart_parts = [board]
    for idx, rgb in enumerate(macbeth):
        r_i, c_i = divmod(idx, 6)
        patch = cmds.polyPlane(name=f"Lookdev_CC_{idx + 1:02d}", width=0.38, height=0.38, sx=1, sy=1)[0]
        cmds.setAttr(f"{patch}.rotateX", 90.0)
        cmds.setAttr(f"{patch}.translate", -1.08 + c_i * 0.432, 1.65 - r_i * 0.432, -4.16, type="double3")
        cmds.sets(patch, edit=True, forceElement=_make_pbr(f"Lookdev_CC_{idx + 1:02d}", rgb, 0.0, 0.82))
        chart_parts.append(patch)
    chart_grp = cmds.group(chart_parts, name="Lookdev_ColorChecker_Grp")
    created.append(chart_grp)

    studio_grp = cmds.group(created, name="Silica_Lookdev_Studio")
    light_rig = None
    if not (cmds.ls(lights=True) or []):
        import silica_library
        light_rig = silica_library.create_light_rig("softbox_hdri_dome")
    cmds.select(studio_grp, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg="Moldavite <hl>Lookdev Studio</hl> created (Cyclorama + Chrome/Gray18 + ColorChecker).", pos="midCenterTop", fade=True)
    return {"group": studio_grp, "light_rig": light_rig}


def convert_scene_to_silica() -> dict:
    """Converts V-Ray and Arnold materials/lights in the active scene to OpenPBR + Moldavite lights."""
    import silica_converter
    return silica_converter.convert_scene_to_silica()


def show_legacy_materials_converter(*_args):
    from silica_materials_convert import show_options

    return show_options()


def show_openpbr_converter(*_args):
    from silica_materials_convert import show_options

    return show_options(default_target="openPBRSurface")


def clean_up_silica_tx(*_args):
    from silica_texture_cleanup import show_cleanup

    return show_cleanup(cmds)


convert_scene_to_openmoonray = convert_scene_to_silica  # old name (shelves and scripts saved before the rename)


def set_dof_focus_to_selected(f_stop: float | None = None) -> dict:
    """Sets the active camera's DOF focusDistance to the world-space center of the selected object(s) and enables DOF."""
    import math

    sel = cmds.ls(selection=True, long=True) or []
    if not sel:
        raise RuntimeError("Select an object to focus the camera on.")
    bb = cmds.exactWorldBoundingBox(*sel)
    tx, ty, tz = (bb[0] + bb[3]) * 0.5, (bb[1] + bb[4]) * 0.5, (bb[2] + bb[5]) * 0.5

    panel = get_active_model_panel()
    cam = cmds.modelEditor(panel, q=True, camera=True) if panel else "persp"
    cam_shapes = cmds.listRelatives(cam, shapes=True, type="camera", fullPath=True) or ([cam] if cmds.nodeType(cam) == "camera" else [])
    if not cam_shapes:
        cam_shapes = ["perspShape"]
    cam_shape = cam_shapes[0]
    cam_tr = (cmds.listRelatives(cam_shape, parent=True, fullPath=True) or [cam])[0]
    cx, cy, cz = cmds.xform(cam_tr, q=True, worldSpace=True, translation=True)
    dist = max(0.05, math.hypot(tx - cx, ty - cy, tz - cz))

    cmds.setAttr(f"{cam_shape}.depthOfField", True)
    cmds.setAttr(f"{cam_shape}.focusDistance", dist)
    if f_stop is not None:
        cmds.setAttr(f"{cam_shape}.fStop", max(0.7, float(f_stop)))
    g = ensure_globals_node()
    cmds.setAttr(f"{g}.enableDof", True)

    if not cmds.about(batch=True):
        cmds.inViewMessage(
            amg=f"Moldavite <hl>DOF Focus</hl>: {dist:.2f} cm on {cam_tr.split('|')[-1]}",
            pos="midCenterTop", fade=True,
        )
    return {"camera": cam_tr, "focus_distance": round(dist, 3), "target": (round(tx, 3), round(ty, 3), round(tz, 3))}


def run_scene_doctor(auto_fix: bool = False) -> list[dict]:
    """Audits active scene textures, lights, ray depth, OIDN, and camera clipping; optionally applies safe auto-fixes."""
    findings: list[dict] = []
    g = ensure_globals_node()

    # 1. Missing or unconverted file textures
    missing_tex: list[str] = []
    unconverted_tex: list[str] = []
    for fnode in cmds.ls(type="file") or []:
        raw = (cmds.getAttr(f"{fnode}.fileTextureName") or "").strip()
        if not raw:
            continue
        p = Path(raw).expanduser()
        if not p.is_file():
            missing_tex.append(f"{fnode} ({raw})")
        elif p.suffix.lower() in SUPPORTED_TEX_EXTS and not p.with_suffix(".tx").is_file():
            unconverted_tex.append(p.name)
    if missing_tex:
        findings.append({"check": "File Textures", "severity": "ERROR", "detail": f"{len(missing_tex)} missing file(s): {', '.join(missing_tex[:3])}"})
    elif unconverted_tex:
        if auto_fix:
            try:
                converted = prepare_maya_file_textures(force=False)
                findings.append({"check": "Texture .tx Mipmaps", "severity": "OK", "detail": f"Auto-converted {len(converted)} texture(s) to .tx."})
            except Exception as exc:
                findings.append({"check": "Texture .tx Mipmaps", "severity": "WARN", "detail": f"{len(unconverted_tex)} non-.tx textures (auto-fix failed: {exc})"})
        else:
            findings.append({"check": "Texture .tx Mipmaps", "severity": "WARN", "detail": f"{len(unconverted_tex)} PNG/JPG/TIF textures without .tx mipmaps."})
    else:
        findings.append({"check": "File Textures", "severity": "OK", "detail": "All referenced textures exist and are .tx-ready."})

    # 2. Scene Lighting check
    lights = cmds.ls(lights=True) or []
    mesh_lights = [n for n in (cmds.ls(long=True) or []) if cmds.attributeQuery("silicaMeshLight", node=n, exists=True) and cmds.getAttr(f"{n}.silicaMeshLight")]
    # MtoA's aiMeshLight is a locator, not a Maya light type (cmds.ls(lights=True) misses it).
    if "aiMeshLight" in set(cmds.allNodeTypes()):
        mesh_lights += cmds.ls(type="aiMeshLight", long=True) or []
    if not lights and not mesh_lights:
        findings.append({"check": "Scene Lighting", "severity": "WARN", "detail": "No lights found. Use Studio Material & Light Library or Physical Sky."})
    else:
        findings.append({"check": "Scene Lighting", "severity": "OK", "detail": f"{len(lights)} light(s) + {len(mesh_lights)} MeshLight(s) active."})

    # 3. Ray Depth / Performance check
    max_d = int(cmds.getAttr(f"{g}.maxDepth"))
    if max_d > 10:
        if auto_fix:
            cmds.setAttr(f"{g}.maxDepth", 6)
            findings.append({"check": "Max Ray Depth", "severity": "OK", "detail": f"Auto-clamped Max Depth from {max_d} -> 6 for Metal GPU speed."})
        else:
            findings.append({"check": "Max Ray Depth", "severity": "WARN", "detail": f"Max Depth is {max_d} (>10 slows Metal GPU; 6 is recommended)."})
    else:
        findings.append({"check": "Max Ray Depth", "severity": "OK", "detail": f"Max Depth = {max_d} (optimal)."})

    # 4. Metal OIDN Denoiser check
    denoise_on = bool(cmds.getAttr(f"{g}.enableDenoise"))
    if not denoise_on:
        if auto_fix:
            cmds.setAttr(f"{g}.enableDenoise", True)
            findings.append({"check": "Metal OIDN Denoiser", "severity": "OK", "detail": "Auto-enabled Apple Metal OIDN HDR Denoiser."})
        else:
            findings.append({"check": "Metal OIDN Denoiser", "severity": "WARN", "detail": "OIDN Denoiser is disabled (renders will require higher spp)."})
    else:
        findings.append({"check": "Metal OIDN Denoiser", "severity": "OK", "detail": "Enabled."})

    # 5. Legacy V-Ray / Arnold shaders
    legacy = []
    reg = set(cmds.allNodeTypes())
    for nt in ("VRayMtl", "aiStandardSurface", "VRayLightRectShape", "aiAreaLight"):
        if nt in reg:
            legacy.extend(cmds.ls(type=nt) or [])
    if legacy:
        findings.append({"check": "Third-Party Shaders/Lights", "severity": "WARN", "detail": f"{len(legacy)} V-Ray/Arnold node(s) detected. Use 'Convert V-Ray / Arnold Scene'."})
    else:
        findings.append({"check": "Material Compatibility", "severity": "OK", "detail": "All materials are native Maya / OpenPBR / MaterialX."})

    return findings


def show_environment_controls(*_args):
    import silica_environment
    return silica_environment.show_environment_window()


def show_light_manager(*_args):
    import silica_light_manager
    return silica_light_manager.show_light_manager()


def show_scene_doctor(*_args):
    import silica_light_manager
    return silica_light_manager.show_scene_doctor()


def show_render_settings_panel(*_args):
    import silica_render_settings_ui
    return silica_render_settings_ui.show_render_settings_panel()


def _migrate_after_scene_change(*_args) -> None:
    import silica_compat

    try:
        silica_compat.migrate_scene(cmds)
        if cmds.objExists(GLOBALS_NODE) and cmds.attributeQuery("renderEngine", node=GLOBALS_NODE, exists=True):
            _migrate_render_engine(GLOBALS_NODE)
    except Exception as exc:  # never break opening a scene
        print(f"[Moldavite] Could not move the scene from the OpenMoonRay names: {exc}")


_SCENE_CALLBACKS: list = []


def _install_scene_migration() -> None:
    """Move every opened, imported or referenced scene from the OpenMoonRay names (silica_compat)."""
    from maya.api import OpenMaya

    if _SCENE_CALLBACKS:
        return
    for message in (OpenMaya.MSceneMessage.kAfterOpen, OpenMaya.MSceneMessage.kAfterImport,
                    OpenMaya.MSceneMessage.kAfterCreateReference, OpenMaya.MSceneMessage.kAfterLoadReference):
        _SCENE_CALLBACKS.append(OpenMaya.MSceneMessage.addCallback(message, _migrate_after_scene_change))


def playblast_ui(*_args):
    import silica_playblast

    return silica_playblast.playblast_from_options()


def show_playblast_options(*_args):
    import silica_playblast

    return silica_playblast.show_options()


def install_menu() -> str | None:
    if cmds.about(batch=True):
        return None
    import silica_compat

    _install_scene_migration()
    _migrate_after_scene_change()
    try:
        silica_compat.retire_legacy_shelf(cmds, mel)
    except Exception as exc:
        print(f"[Moldavite] Old OpenMoonRay shelf left in place: {exc}")
    register_maya_renderer()
    try:
        import silica_ae
        silica_ae.register_ae_templates()
    except Exception as exc:
        print(f"[Moldavite] AE template notice: {exc}")
    install_shelf()
    main_window = mel.eval("$tmpVar=$gMainWindow")
    if cmds.menu(MENU_NAME, exists=True):
        cmds.deleteUI(MENU_NAME)
    menu = cmds.menu(MENU_NAME, label="Moldavite", parent=main_window, tearOff=True)
    cmds.menuItem(label="Render Current Frame (Frame Buffer Pro)...", parent=menu, command=lambda *_: render_current_frame_ui())
    cmds.menuItem(label="Playblast (Moldavite)...", parent=menu, command=playblast_ui)
    cmds.menuItem(parent=menu, optionBox=True, command=show_playblast_options)
    cmds.menuItem(label="Open Frame Buffer Pro", parent=menu, command=lambda *_: show_render_view())
    cmds.menuItem(label="Environment && Sun...", parent=menu, command=lambda *_: show_environment_controls())
    cmds.menuItem(label="Studio Light Manager...", parent=menu, command=lambda *_: show_light_manager())
    cmds.menuItem(label="Live Light Mixer...", parent=menu, command=lambda *_: show_light_mixer())
    cmds.menuItem(label="Studio Material && Light Library...", parent=menu, command=lambda *_: show_studio_library())
    cmds.menuItem(label="Quick Render Settings (Moldavite)...", parent=menu, command=lambda *_: show_render_settings_panel())
    cmds.menuItem(label="Render Settings (Maya Tabs)...", parent=menu, command=lambda *_: open_render_settings())
    cmds.menuItem(divider=True, parent=menu)
    cmds.menuItem(label="Create Physical Sky && Sun Rig", parent=menu, command=lambda *_: create_physical_sky_sun())
    cmds.menuItem(label="Create HDRI Skydome (EnvLight)...", parent=menu, command=lambda *_: create_hdri_skydome())
    cmds.menuItem(label="Create Gobo Spotlight (Window Blinds)", parent=menu, command=lambda *_: create_gobo_spotlight("window_blinds"))
    cmds.menuItem(label="Create Gobo Spotlight (Forest Leaves)", parent=menu, command=lambda *_: create_gobo_spotlight("forest_leaves"))
    cmds.menuItem(label="Create Lookdev Studio (Cyclorama + ColorChecker)", parent=menu, command=lambda *_: create_lookdev_studio())
    cmds.menuItem(label="Create 360° Turntable Setup (72 Frames)", parent=menu, command=lambda *_: create_turntable_setup())
    cmds.menuItem(label="Set Camera DOF Focus to Selected", parent=menu, command=lambda *_: set_dof_focus_to_selected())
    cmds.menuItem(label="Import USDZ Asset...", parent=menu, command=lambda *_: import_usdz_asset())
    cmds.menuItem(label="Convert V-Ray / Arnold Scene to Moldavite", parent=menu, command=lambda *_: convert_scene_to_silica())
    materials_menu = cmds.menuItem(label="Materials", parent=menu, subMenu=True)
    cmds.menuItem(label="Convert Legacy Materials...", parent=materials_menu, command=show_legacy_materials_converter)
    cmds.menuItem(parent=materials_menu, optionBox=True, command=show_legacy_materials_converter)
    cmds.menuItem(label="Clean Up Moldavite .tx Files...", parent=materials_menu, command=clean_up_silica_tx)
    cmds.menuItem(label="Convert Selected Mesh to MeshLight", parent=menu, command=lambda *_: make_selected_mesh_light())
    cmds.menuItem(label="Assign IES Profile to Selected Light...", parent=menu, command=lambda *_: assign_ies_profile())
    cmds.menuItem(label="Assign Light Group (LPE) to Selected Light...", parent=menu, command=lambda *_: assign_light_group())
    cmds.menuItem(label="Bind MaterialX (.mtlx) to Selected Shader...", parent=menu, command=lambda *_: assign_mtlx_file())
    cmds.menuItem(label="Create OpenVDB Volume...", parent=menu, command=lambda *_: create_vdb_volume())
    cmds.menuItem(label="Create Shadow Catcher Ground", parent=menu, command=lambda *_: create_shadow_catcher())
    cmds.menuItem(divider=True, parent=menu)
    cmds.menuItem(label="Scene Doctor && Optimizer...", parent=menu, command=lambda *_: show_scene_doctor())
    cmds.menuItem(label="Save Render Preset (.json)...", parent=menu, command=lambda *_: save_settings_preset())
    cmds.menuItem(label="Load Render Preset (.json)...", parent=menu, command=lambda *_: load_settings_preset())
    cmds.menuItem(label="Clear Baked Texture Cache", parent=menu, command=lambda *_: clear_baked_cache())
    cmds.menuItem(label="Collect Diagnostics...", parent=menu, command=lambda *_: collect_diagnostics())
    cmds.menuItem(label="System Diagnostics...", parent=menu, command=lambda *_: show_diagnostics())
    cmds.menuItem(divider=True, parent=menu)
    cmds.menuItem(label="Live Viewport -> Cycles", parent=menu, command=lambda *_: activate_viewport(CYCLES_OVERRIDE))
    cmds.menuItem(label="Live Viewport -> Viewport 2.0", parent=menu, command=lambda *_: activate_viewport(""))
    cmds.menuItem(divider=True, parent=menu)
    cmds.menuItem(label="Convert Maya File Textures to .tx", parent=menu, command=lambda *_: prepare_maya_file_textures())
    cmds.menuItem(label="Submit Animation && Video to Background Queue", parent=menu, command=lambda *_: render_sequence_from_settings(background=True))
    cmds.menuItem(label="Background Render Queue Monitor...", parent=menu, command=lambda *_: show_queue_monitor())
    cmds.menuItem(label="Render All Render Layers", parent=menu, command=lambda *_: render_all_render_layers())
    cmds.menuItem(label="Batch Render All Cameras", parent=menu, command=lambda *_: render_all_cameras_batch())
    cmds.menuItem(label="Pack Scene Archive (Collect Assets)...", parent=menu, command=lambda *_: pack_scene_archive())
    print("[Moldavite] Top menu, Shelf, and Maya Render Settings registered.")
    return menu
