"""Moldavite's Cycles viewport in a Maya model panel.

- The shelf IPR button toggles Cycles and restores the previous renderer when toggled off.
- Render Settings reach the delegate as MayaHydra render settings: samples, bounces,
  adaptive sampling, clamping (cycles_render.integrator_settings, the final-frame driver's rule)
  and OIDN denoising. They are pushed when the viewport starts and again when silicaGlobals
  changes. MayaHydra stores a pushed value on defaultRenderGlobals and as an optionVar (its own
  user default), so the last values also carry over to a scene without Moldavite settings.
- MayaHydra translates materials and lights itself (UsdPreviewSurface, its own light adapters), not
  with Moldavite's Arnold-calibrated export, so the viewport can look different from the Frame Buffer
  and the final frame: VIEWPORT_NOTES. Viewport V2 lays Moldavite's own values over MayaHydra's
  through a Hydra scene index (hydra/silica_scene_index.cpp, silica_viewport_overrides): lights,
  materials, cameras, object flags, mesh lights and Moldavite's own curve and emitter prims
  (VIEWPORT_NOTES_V2); the scene notes leave out what it fixes.
- A panel showing Moldavite's viewport gets PANEL_FLAGS and its own values back when it leaves:
  - light icons off (Show > Lights): MayaHydra 0.8.3 (Maya 2027.3) crashes Maya when a panel
    switches to any Hydra delegate (Storm too, without Moldavite) while it draws light icons, a
    segfault in MayaHydraRenderItemAdapter::UpdateFromDelta. The lights still light the scene;
    select them in the Outliner meanwhile.
  - joints off (Show > Joints): the same crash on a skinned character's joint render items, also in
    Storm without Moldavite (measured 24 Nov 2026 on a production character: Storm and Cycles crashed
    with joints shown, ran clean with them hidden). Animate in a Viewport 2.0 panel meanwhile.
  - textures on (Shading > Textured): MayaHydra leaves file textures out of a panel that does not
    display textures, and a Moldavite viewport should show them.
- Viewport 2.0's texture limit (Render Settings > Viewport 2.0 > Texture Max Resolution) is Custom
  at 128 px while a panel shows the Cycles viewport (silica_vp2_textures; SILICA_VP_VP2_TEXTURE_MAX
  sets the size, 0 leaves Maya's setting alone). The Textured display above makes Viewport 2.0 load
  every file texture at full size (81 textures of 4096 px = 6.9 GB in a city scene) although the
  Hydra override never draws them; Cycles reads the files itself, so the image does not change.
  Other Viewport 2.0 panels show low-resolution textures meanwhile. The scene's own three values
  are remembered and put back when the last Moldavite panel leaves the viewport, before every save
  (applied again after it) and over File > New / Open (applied again, to the new scene's own
  values, when the viewport is back). The change never marks the scene modified and never enters
  the undo queue.
- UVs after File > New / Open: with a Hydra override on through the scene change, Maya gives the
  new scene's materials their untextured viewport shader, so MayaHydra 0.8.3 gets no UVs (textures
  show one colour). Turning the panel's Textured display off and on once after the change makes
  Maya build textured items with UVs, also for everything made later in that scene (measured with
  spike/mayahydra/gui_uvs.py's cases). So a File > Open, and a File > New without MtoA, keep the
  viewport on and toggle Textured afterwards. A File > New with MtoA loaded happens in Viewport 2.0
  instead (the panel switched just before, the viewport back afterwards): MtoA switches the panel
  to Viewport 2.0 after it anyway, and a scene a script builds right after File > New would
  otherwise live through that off-and-on, which crashes MayaHydra 0.8.3 on a later attribute
  change (the project notes). SILICA_VIEWPORT_VP2_ROUND_TRIP=1 uses Viewport 2.0 for every scene change.
  A viewport turned on while MtoA's reset is still queued is turned on again after it (_guard).

MayaHydra finds hdCycles through MAYA_PXR_PLUGINPATH_NAME and the mayaUsdPlugInfo.json in the
Cycles install's hydra folder (install-maya-module.zsh writes both); CYCLES_DEVICE=METAL makes it
render on the GPU (hdCycles uses the CPU otherwise).
"""

from __future__ import annotations

import os

from maya import cmds, mel

import silica_vp2_textures as vp2_textures

CYCLES_PLUGIN = "HdCyclesPlugin"
CYCLES_OVERRIDE = "mayaHydraRenderOverride_" + CYCLES_PLUGIN
# The viewport's silica_dP deform AOV (MetalFX motion on deforming meshes) is the hdCycles render
# setting DEFORM_AOV_TOKEN, a session setting like the others: never an environment variable (a
# variable set in Maya would leak into final frames; cycles_render.sanitize_final_env strips them,
# and the final-frame driver's session never has the AOV). The C++ side still reads
# SILICA_METALFX_DEFORM_AOV, only as a developer override ("0" forces the AOV off).
DEFORM_AOV_TOKEN = "cycles:viewport_deform_aov"
# Zero-copy present (Track R2): the viewport image reaches MayaHydra as an HgiMetal texture instead of
# being copied into the CPU render buffer. Off by default, a render setting only (never an environment
# variable). hdCycles reads it when it creates its display driver, so a change applies on the next
# viewport (re)start: push_cycles_settings restarts the open Cycles panels when it flips.
METAL_PRESENT_TOKEN = "cycles:viewport_metal_present"

# silicaGlobals attributes the Cycles viewport settings are made from (cycles_viewport_settings).
SETTINGS_ATTRS = frozenset({
    "pixelSamplesSqrt", "maxDepth", "maxDiffuseDepth", "maxGlossyDepth", "maxMirrorDepth",
    "adaptiveSampling", "adaptiveError", "enableSampleClamping", "sampleClampingValue", "shadingMode",
    "enableGI", "enableReflections", "enableRefractions", "enableDenoise", "oidnDevice", "oidnQuality",
    "viewportDenoiser", "viewportUpscale", "viewportMetalPresent",
})
# Model panel display flags a Moldavite viewport panel gets (see the module docstring).
PANEL_FLAGS = {"lights": False, "joints": False, "displayTextures": True}
# PANEL_FLAGS that hide render items MayaHydra 0.8.3 crashes on; a scene change can turn them back on.
CRASH_FLAGS = ("lights", "joints")
# Cycles' DenoiserType / DenoiserQuality / DenoiserPrefilter (src/device/denoise.h).
OIDN = 4
METALFX = 16
DENOISER_QUALITY_FAST = 3
DENOISER_PREFILTER_FAST = 2

VIEWPORT_NOTES = (
    "Cycles viewport: MayaHydra translates materials and lights itself, not with Moldavite's export, "
    "so it can differ from the Frame Buffer and the final frame (materials through "
    "UsdPreviewSurface: no transmission, SSS, coat or sheen; no mesh lights; render stats, holdouts "
    "and shadow catchers are not applied). Use the Frame Buffer for the final look. Other Viewport "
    "2.0 panels show low-resolution textures while it is on (Viewport 2.0 texture limit, "
    "SILICA_VP_VP2_TEXTURE_MAX; 0 turns this off)."
)
# With Moldavite's scene index (viewport V2): what the viewport does not follow yet.
VIEWPORT_NOTES_V2 = (
    "Cycles viewport: lights, materials, cameras, curves, mesh lights, render stats, holdouts and "
    "shadow catchers follow the final frame (Moldavite's values over MayaHydra's). The scene notes "
    "below name what still differs. Other Viewport 2.0 panels show low-resolution textures while "
    "it is on (Viewport 2.0 texture limit, SILICA_VP_VP2_TEXTURE_MAX; 0 turns this off)."
)
# Material lobes MayaHydra's UsdPreviewSurface translation drops, per shader type.
LOST_LOBES = {
    "openPBRSurface": {"transmission": "transmissionWeight", "subsurface": "subsurfaceWeight", "coat": "coatWeight"},
    "standardSurface": {"transmission": "transmission", "subsurface": "subsurface", "coat": "coat"},
    "aiStandardSurface": {"transmission": "transmission", "subsurface": "subsurface", "coat": "coat"},
}
# Other light types MayaHydra has no adapter for.
UNSHOWN_LIGHTS = ("volumeLight", "aiPhotometricLight", "aiMeshLight", "aiLightPortal")
# scene_facts checks at most this many meshes (~10 Maya commands each) so a huge scene stays quick.
NOTE_MESH_LIMIT = 5000

# panel -> the renderer override it showed before Moldavite's viewport took it ("" = Viewport 2.0).
_PREVIOUS: dict[str, str] = {}
# panel -> its own values of PANEL_FLAGS from before Moldavite's viewport set them.
_SHOWN: dict[str, dict[str, bool]] = {}
_STATE: dict = {"scene_callbacks": [], "node_callback": None, "node": None, "pending": set(),
                "notes_shown": False, "override_callbacks": {}}


# --------------------------------------------------------------------------- settings (pure)

def setting_attr(token: str, plugin: str = CYCLES_PLUGIN) -> str:
    """MayaHydra's defaultRenderGlobals attribute for a delegate render setting
    ("cycles:integrator:max_bounce" -> "HdCyclesPlugin__cycles_mtohns_integrator_mtohns_max_bounce")."""
    return f"{plugin}__" + token.replace(":", "_mtohns_")


def cycles_viewport_settings(cfg: dict, *, ocio_config: str = "") -> dict:
    """The hdCycles render settings for Render Settings cfg (silica_maya.read_render_settings):
    the final frame's sample count and integrator (cycles_render.integrator_settings: bounces,
    adaptive threshold, clamp; seed 0 as the driver), OIDN denoising when Render Settings
    denoise, and cycles:ocio_config when an OCIO config is active. The viewport denoises for
    interaction, not for the final look: fast quality and prefilter, from half the samples on,
    so the first images after an edit stay raw and quick (OIDN on every image at Retina size
    held the first image back ~1 s)."""
    import cycles_render

    rule = cycles_render.integrator_settings(cfg)
    use_metalfx = str(cfg.get("viewport_denoiser", "oidn")).strip().lower() == "metalfx"
    upscale = max(1.0, min(3.0, float(cfg.get("viewport_upscale", 1.0)))) if use_metalfx else 1.0
    # The deform AOV feeds MetalFX's motion vectors on deforming meshes: on with MetalFX, unless cfg
    # opts out with viewport_deform_aov = False. It is never needed for OIDN.
    deform_aov = use_metalfx and bool(cfg.get("viewport_deform_aov", True))
    integrator = {
        "max_bounce": int(rule["max_bounce"]),
        "max_diffuse_bounce": int(rule["max_diffuse_bounce"]),
        "max_glossy_bounce": int(rule["max_glossy_bounce"]),
        "max_transmission_bounce": int(rule["max_transmission_bounce"]),
        "max_volume_bounce": int(rule["max_volume_bounce"]),
        "use_adaptive_sampling": False if use_metalfx else (rule["adaptive_threshold"] > 0),
        "adaptive_threshold": float(rule["adaptive_threshold"]),
        "sample_clamp_direct": float(rule["clamp"]),
        "sample_clamp_indirect": float(rule["clamp"]),
        "seed": 0,
        "use_denoise": bool(cfg.get("denoise", False)),
        "denoiser_type": METALFX if use_metalfx else OIDN,
        "denoiser_upscale_factor": upscale,
        "denoise_use_gpu": True if use_metalfx else (str(cfg.get("oidn_device", "auto")) != "cpu"),
        "denoiser_quality": DENOISER_QUALITY_FAST,
        "denoiser_prefilter": DENOISER_PREFILTER_FAST,
        "denoise_start_sample": 1 if use_metalfx else max(1, int(cfg.get("spp", 16)) // 2),
    }
    settings = {
        "cycles:samples": max(1, int(cfg.get("spp", 16))),
        "cycles:viewport_denoiser": 1 if use_metalfx else 0,
        "cycles:upscale": upscale,
        DEFORM_AOV_TOKEN: deform_aov,
        METAL_PRESENT_TOKEN: bool(cfg.get("viewport_metal_present", False)),
    }
    if ocio_config:
        # Only with an OCIO config (SILICA_OCIO): hdCycles otherwise keeps its built-in Rec.709 and the render
        # globals need no attribute for it.
        settings["cycles:ocio_config"] = str(ocio_config)
    settings.update({f"cycles:integrator:{name}": value for name, value in integrator.items()})
    return settings


def _names(items, limit=5) -> str:
    items = list(items)
    text = ", ".join(str(i) for i in items[:limit])
    return text + (f" and {len(items) - limit} more" if len(items) > limit else "")


def notes_for(facts: dict) -> list[str]:
    """What the Cycles viewport shows differently from the final frame for this scene, from
    scene_facts (measured in tests/gui_cycles_viewport.py; spike/cycles/SONUCLAR.md)."""
    notes = []
    if facts.get("ignored_exposure"):
        stops = _names(f"{name} {value:+g}" for name, value in facts["ignored_exposure"])
        notes.append(f"Moldavite's light exposure attribute is ignored (MayaHydra reads Arnold's aiExposure only), "
                     f"so these lights are 2^exposure off (darker for a positive exposure): {stops}")
    if facts.get("spot"):
        notes.append(f"spot light cone and falloff differ (about 0.3x as bright in the test scene): {_names(facts['spot'])}")
    if facts.get("temperature"):
        notes.append(f"colour temperature is ignored: {_names(facts['temperature'])}")
    if facts.get("unshown_lights"):
        notes.append(f"these lights are not shown: {_names(facts['unshown_lights'])}")
    if facts.get("mesh_lights"):
        notes.append(f"mesh lights do not light the scene: {_names(facts['mesh_lights'])}")
    if facts.get("light_camera_visibility"):
        notes.append(f"the final frame applies light camera visibility "
                     f"({_names(facts['light_camera_visibility'])})")
    if facts.get("lobes"):
        notes.append("transmission is not shown (glass disappears), subsurface and coat only roughly "
                     "(UsdPreviewSurface): " + _names(f"{shader} ({', '.join(lobes)})" for shader, lobes in facts["lobes"]))
    if facts.get("textures"):
        notes.append(f"file textures lose place2dTexture repeat/offset and look lighter (colour space): "
                     f"{_names(facts['textures'])}")
    if facts.get("dof_camera"):
        notes.append(f"depth of field is far too strong in the viewport; turn it off on the camera while "
                     f"working: {_names(facts['dof_camera'])}")
    if facts.get("object_flags"):
        notes.append(f"render stats, holdouts and shadow catchers are not applied: {_names(facts['object_flags'])}")
    notes.extend(facts.get("light_link_notes", ()))
    if facts.get("joints"):
        notes.append("joints are hidden in the Cycles viewport (MayaHydra crash); animate in a Viewport 2.0 panel")
    if facts.get("motion_blur"):
        notes.append("motion blur is not shown in the viewport; the final frame renders it")
    if notes and facts.get("meshes_unchecked"):
        notes.append(f"(only the first {NOTE_MESH_LIMIT} meshes were checked; {facts['meshes_unchecked']} were not)")
    return notes


# --------------------------------------------------------------------------- Maya

def _silica():
    import silica_maya

    return silica_maya


def available_renderers() -> list[str]:
    _silica().ensure_plugins()
    return list(cmds.mayaHydra(listRenderers=True) or [])


def require_renderer() -> None:
    """Check that MayaHydra can use the Cycles delegate."""
    import cycles_render

    install = cycles_render.require_install()
    if not (install.hydra_plugins / "hdCycles.dylib").is_file():
        raise RuntimeError("Cycles viewport: hdCycles is not built; build it with "
                           "spike/cycles/build-cycles-maya.zsh, then run install-maya-module.zsh "
                           "and restart Maya")
    if CYCLES_PLUGIN not in available_renderers():
        raise RuntimeError(f"Cycles viewport: MayaHydra does not list {CYCLES_PLUGIN}; run "
                           "install-maya-module.zsh and restart Maya")


def panel_override(panel: str) -> str:
    return cmds.modelEditor(panel, q=True, rendererOverrideName=True) or ""


def silica_panels() -> list[str]:
    """Model panels showing a Moldavite delegate."""
    return [p for p in (cmds.getPanel(type="modelPanel") or []) if panel_override(p) == CYCLES_OVERRIDE]


def _target(panel: str | None) -> str:
    target = panel or _silica().get_active_model_panel()
    if not target:
        raise RuntimeError("No Maya model panel to show the viewport in")
    return target


def _set_panel_flags(panel: str) -> None:
    """Set PANEL_FLAGS on panel, remembering the panel's own values."""
    if panel not in _SHOWN:
        _SHOWN[panel] = {flag: bool(cmds.modelEditor(panel, q=True, **{flag: True})) for flag in PANEL_FLAGS}
    cmds.modelEditor(panel, e=True, **PANEL_FLAGS)


def _restore_panel_flags(panel: str) -> None:
    shown = _SHOWN.pop(panel, None)
    if shown:
        cmds.modelEditor(panel, e=True, **shown)


def _set_override(panel: str, override: str, refresh: bool = True) -> str:
    if override:
        cmds.mayaHydraSetVisibleFramePasses(reset=True)
    cmds.modelEditor(panel, e=True, rendererOverrideName=override)
    if refresh:
        cmds.refresh(force=True)
    return panel_override(panel)


def _resync_materials_for_deform_aov() -> None:
    """Force a material re-sync on open Cycles viewports so ShaderGraphs gain or drop the
    silica_dP AOV chain after the cycles:viewport_deform_aov setting changes."""
    panels = silica_panels()
    if not panels:
        return
    overrides = _overrides()
    if overrides._STATE.get("active"):
        try:
            overrides.resync_materials_for_deform_aov()
            return
        except Exception as exc:  # fall back to panel refresh below
            print(f"[Moldavite] Cycles viewport material re-sync failed ({exc}); refreshing panel")
    for p in panels:
        _set_override(p, "")
        _set_override(p, CYCLES_OVERRIDE)


def restart_panels() -> None:
    """Show Viewport 2.0 and then the Cycles viewport again in every Moldavite panel, so hdCycles
    creates its render pass anew (settings it reads only then, such as METAL_PRESENT_TOKEN)."""
    for panel in silica_panels():
        _set_override(panel, "")
        _set_override(panel, CYCLES_OVERRIDE)


# The deform AOV setting last pushed to the viewport (hdCycles starts with it off).
_deform_aov_pushed = False
# The Metal present setting last pushed to the viewport (off until pushed).
_metal_present_pushed = False


def push_cycles_settings(cfg: dict | None = None) -> dict:
    """Set the Cycles viewport settings for Render Settings cfg (default: the scene's) on
    defaultRenderGlobals and hand the changed ones to MayaHydra. Returns {attribute: value} for
    the values that changed. Outside the undo queue."""
    import cycles_render

    cfg = cfg if cfg is not None else _silica().read_render_settings()
    ocio_path, ocio_warning = cycles_render.resolve_maya_ocio_config(cmds)
    # MayaHydra creates no render-globals attribute for the cycles:ocio_config string setting, so hdCycles also
    # reads the config from this variable when its delegate is created (before the viewport's Cycles scene).
    os.environ["SILICA_CYCLES_OCIO_CONFIG"] = ocio_path or ""
    if ocio_warning:
        cycles_render.print_warnings({"color management": [ocio_warning]}, once=True)
    settings = cycles_viewport_settings(cfg, ocio_config=ocio_path or "")
    wanted = {setting_attr(token): value for token, value in settings.items()}
    # The deform AOV chain lives in the viewport's material graphs: when the setting flips, they are
    # rebuilt (below, once the setting has reached hdCycles).
    global _deform_aov_pushed
    deform_aov = bool(settings.get(DEFORM_AOV_TOKEN, False))
    deform_aov_changed = deform_aov != _deform_aov_pushed
    _deform_aov_pushed = deform_aov
    global _metal_present_pushed
    metal_present = bool(settings.get(METAL_PRESENT_TOKEN, False))
    metal_present_changed = metal_present != _metal_present_pushed
    _metal_present_pushed = metal_present
    undo = cmds.undoInfo(q=True, stateWithoutFlush=True)
    changed = {}
    try:
        cmds.undoInfo(stateWithoutFlush=False)
        if not all(cmds.attributeQuery(a, node="defaultRenderGlobals", exists=True) for a in wanted):
            mel.eval(f'mayaHydra -createRenderGlobals -r "{CYCLES_PLUGIN}";')
        for attr, value in wanted.items():
            if not cmds.attributeQuery(attr, node="defaultRenderGlobals", exists=True):
                continue
            plug = f"defaultRenderGlobals.{attr}"
            current = cmds.getAttr(plug)
            if isinstance(value, float) and abs(float(current) - value) <= 1e-7 * max(1.0, abs(value)):
                continue
            if isinstance(value, str) and (current or "") == value:
                continue
            if not isinstance(value, (float, str)) and current == value:
                continue
            if isinstance(value, str):
                cmds.setAttr(plug, value, type="string")
            else:
                cmds.setAttr(plug, value)
            changed[attr] = value
        for attr in changed:
            mel.eval(f'mayaHydra -r "{CYCLES_PLUGIN}" -updateRenderGlobals "{attr}";')
    finally:
        cmds.undoInfo(stateWithoutFlush=undo)
    if deform_aov_changed and silica_panels():
        _resync_materials_for_deform_aov()
    if metal_present_changed and silica_panels():
        # hdCycles picks its display driver when a render pass is created: restart the open panels.
        try:
            restart_panels()
        except Exception as exc:  # the setting then applies the next time the viewport starts
            print(f"[Moldavite] Cycles viewport restart for the Metal present setting failed ({exc})")
    return changed


def _number(node: str, attr: str, default: float = 0.0) -> float:
    try:
        if cmds.attributeQuery(attr, node=node, exists=True):
            return float(cmds.getAttr(f"{node}.{attr}"))
    except (RuntimeError, TypeError, ValueError):
        pass
    return default


def scene_facts(panels=()) -> dict:
    """The scene's lights, materials and objects the Cycles viewport shows differently (notes_for).
    panels: model panels whose camera counts besides those already showing the Cycles viewport."""
    import maya_scene
    import maya_usd_lights

    facts = {key: [] for key in ("ignored_exposure", "spot", "temperature", "unshown_lights", "mesh_lights",
                                 "lobes", "textures", "dof_camera", "object_flags", "light_camera_visibility")}
    override_module = _overrides()
    overrides = override_module._STATE
    if overrides["active"]:
        facts["unshown_lights"].extend(overrides["extra_domes"])
        facts["light_link_notes"] = override_module.light_link_notes()
    facts["joints"] = bool(cmds.ls(type="joint"))
    camera_enabled = maya_usd_lights.lights_visible_in_camera(cmds)
    light_kinds = sorted(set(cmds.allNodeTypes() or []) & {"aiAreaLight", "aiSkyDomeLight", "aiMeshLight"})
    lights = set(cmds.ls(lights=True, visible=True, long=True) or [])
    if light_kinds:
        lights.update(cmds.ls(type=light_kinds, visible=True, long=True) or [])
    for light in sorted(lights):
        kind = cmds.nodeType(light)
        if kind == "ambientLight":
            if not overrides["active"] and maya_usd_lights.is_silica_dome(
                    kind, maya_usd_lights.read_maya_light(cmds, light, kind)):
                facts["unshown_lights"].append(light)
            continue
        if kind == "aiMeshLight":
            differs = not camera_enabled and _number(light, "lightVisible") > 0.0
        elif kind == "aiSkyDomeLight":
            differs = not overrides["active"] and (not camera_enabled or _number(light, "camera", 1.0) <= 0.0)
        elif kind in maya_usd_lights.SUPPORTED:
            is_area = kind == "areaLight" or (kind == "aiAreaLight" and cmds.getAttr(f"{light}.aiTranslator") != "cylinder")
            has_extent = (is_area
                          or _number(light, "aiRadius", _number(light, "lightRadius")) > 0.0
                          or _number(light, "aiAngle", _number(light, "lightAngle")) > 0.0)
            differs = has_extent and camera_enabled and _number(light, "aiCamera") > 0.0
        else:
            differs = False
        if differs:
            facts["light_camera_visibility"].append(light)
    for light in cmds.ls(lights=True) or []:
        kind = cmds.nodeType(light)
        if kind == "ambientLight":
            continue
        if kind in UNSHOWN_LIGHTS:
            facts["unshown_lights"].append(light)
            continue
        # Moldavite's own exposure (arnold_lights.set_light_exposure without MtoA, or next to aiExposure);
        # on aiAreaLight "exposure" is an alias of aiExposure, which MayaHydra reads.
        if kind != "aiAreaLight" and abs(_number(light, "exposure")) > 1e-6:
            facts["ignored_exposure"].append((light, round(_number(light, "exposure"), 2)))
        if kind == "spotLight":
            facts["spot"].append(light)
        if _number(light, "aiUseColorTemperature") > 0.5:
            facts["temperature"].append(light)
    for kind in UNSHOWN_LIGHTS:
        if kind not in ("volumeLight",):
            try:
                facts["unshown_lights"] += [n for n in cmds.ls(type=kind) or [] if n not in facts["unshown_lights"]]
            except RuntimeError:  # the plugin is not loaded
                pass
    meshes = cmds.ls(type="mesh", noIntermediate=True) or []
    facts["meshes_unchecked"] = max(0, len(meshes) - NOTE_MESH_LIMIT)
    for shape in meshes[:NOTE_MESH_LIMIT]:
        parent = (cmds.listRelatives(shape, parent=True) or [""])[0]
        if maya_scene.is_mesh_light(shape, parent):
            facts["mesh_lights"].append(parent or shape)
            if not camera_enabled:
                node = maya_scene.mesh_light_node(shape, parent)
                if _number(node, "silicaLightVisibleInCamera", 1.0) > 0.5:
                    facts["light_camera_visibility"].append(node)
        elif maya_scene.is_holdout(shape, parent) or any(
                float(v) < 0.5 for v in maya_scene.render_stats(shape).values()):
            facts["object_flags"].append(parent or shape)
    for kind, lobes in LOST_LOBES.items():
        try:
            shaders = cmds.ls(type=kind) or []
        except RuntimeError:
            shaders = []
        for shader in shaders:
            if not cmds.listConnections(f"{shader}.outColor", type="shadingEngine"):
                continue
            used = [lobe for lobe, attr in lobes.items() if _number(shader, attr) > 0.0]
            if used:
                facts["lobes"].append((shader, used))
    for shader in cmds.ls(materials=True) or []:
        if maya_scene.is_shadow_catcher_shader(shader) and cmds.listConnections(f"{shader}.outColor", type="shadingEngine"):
            facts["object_flags"].append(shader)
    for node in cmds.ls(type="file") or []:
        place = cmds.listConnections(f"{node}.uvCoord", type="place2dTexture") or []
        if place and any(abs(_number(place[0], a, d) - d) > 1e-6 for a, d in
                         (("repeatU", 1.0), ("repeatV", 1.0), ("offsetU", 0.0), ("offsetV", 0.0), ("rotateUV", 0.0))):
            facts["textures"].append(node)
    for panel in dict.fromkeys([*silica_panels(), *panels]):
        camera = cmds.modelEditor(panel, q=True, camera=True)
        shape = (cmds.listRelatives(camera, shapes=True) or [camera])[0] if camera else None
        if shape and _number(shape, "depthOfField") > 0.5 and shape not in facts["dof_camera"]:
            facts["dof_camera"].append(shape)
    # Motion blur (Render Settings) is the final frame's: the viewport shows the frame without it
    # (the project notes, Cycles motion blur: MayaHydra 0.8.3's motion samples are not sound enough).
    facts["motion_blur"] = _number("silicaGlobals", "enableMotionBlur") > 0.5
    return facts


# Scene facts Moldavite's overrides (silica_viewport_overrides) take care of: lights, materials,
# cameras, mesh lights and object flags (aiMeshLight is drawn too: see print_scene_notes).
OVERRIDDEN_FACTS = ("ignored_exposure", "spot", "temperature", "lobes", "textures", "dof_camera", "mesh_lights",
                    "object_flags")


def _overrides():
    import silica_viewport_overrides

    return silica_viewport_overrides


def print_scene_notes(panels=()) -> list[str]:
    """Print what this scene's Cycles viewport shows differently from the final frame."""
    try:
        facts = scene_facts(panels)
        if _overrides()._STATE.get("active"):
            facts = {k: v for k, v in facts.items() if k not in OVERRIDDEN_FACTS}
            facts["unshown_lights"] = [n for n in facts.get("unshown_lights", [])
                                       if not cmds.objExists(n) or cmds.nodeType(n) != "aiMeshLight"]
        notes = notes_for(facts)
    except Exception as exc:  # notes never stop the viewport
        notes = [f"(could not read the scene: {exc})"]
    if notes:
        print("[Moldavite] Cycles viewport differs from the final frame in this scene:\n  - " + "\n  - ".join(notes))
    return notes


def _prepare() -> None:
    require_renderer()
    push_cycles_settings()
    if not _STATE["notes_shown"]:
        _STATE["notes_shown"] = True
        print(f"[Moldavite] {VIEWPORT_NOTES_V2 if _overrides().available() else VIEWPORT_NOTES}")


def activate(engine: str | None = None, panel: str | None = None, notes: bool = True, again: bool = False) -> str:
    """Show Cycles in a model panel. On a deferred restore, keep its previous renderer."""
    if engine is not None:
        _silica()._validate_engine(engine)
    target = _target(panel)
    current = panel_override(target)
    _prepare()
    if current != CYCLES_OVERRIDE and not (again and target in _PREVIOUS):
        _PREVIOUS[target] = current
    _set_panel_flags(target)
    # Moldavite's values go to Hydra before the panel's first Cycles frame: drawn first, hdCycles
    # compiled MayaHydra's own materials and loaded their textures in another colour space (a
    # second .tx of every texture in the cache) before Moldavite's materials replaced them.
    result = _set_override(target, CYCLES_OVERRIDE, refresh=False)
    _install_watchers()
    _start_overrides()
    cmds.refresh(force=True)
    _apply_vp2_limit()
    _watch_override(target)
    if notes and not again:
        print_scene_notes([target])
    if not again:
        cmds.evalDeferred(lambda: _guard(target), lowestPriority=True)
    return result


def _guard(panel: str) -> None:
    """Recover the Cycles viewport if MtoA's deferred File > New reset hid it."""
    try:
        if cmds.modelPanel(panel, exists=True) and not panel_override(panel) and panel in _SHOWN:
            print("[Moldavite] MtoA switched the panel to Viewport 2.0 after File > New; "
                  "the Moldavite viewport is on again")
            activate(panel=panel, again=True)
    except Exception as exc:  # a deferred command must not raise into Maya
        print(f"[Moldavite] viewport check failed: {exc}")


def deactivate(panel: str | None = None, restore: bool = True) -> str:
    """Leave Moldavite's viewport in panel: back to the renderer it showed before (restore) or to
    Viewport 2.0."""
    target = _target(panel)
    previous = _PREVIOUS.pop(target, "") if restore else ""
    _PREVIOUS.pop(target, None)
    if previous == CYCLES_OVERRIDE:
        previous = ""
    try:
        result = _set_override(target, previous)
    except RuntimeError:
        result = _set_override(target, "")
    _restore_panel_flags(target)
    _stop_overrides_if_unused()
    _release_vp2_limit_if_unused()
    return result


def set_panel_override(override: str, panel: str | None = None) -> str:
    """Any renderer override ("" = Viewport 2.0) in panel; a Moldavite one goes through activate."""
    if override == CYCLES_OVERRIDE:
        return activate(panel=panel)
    if not override:
        return deactivate(panel, restore=False)
    target = _target(panel)
    _PREVIOUS.pop(target, None)
    _silica().ensure_plugins()
    result = _set_override(target, override)
    _restore_panel_flags(target)
    _stop_overrides_if_unused()
    _release_vp2_limit_if_unused()
    return result


def _start_overrides() -> None:
    """Moldavite's light values over MayaHydra's (viewport V2); V1 behaviour when the scene index
    library is not built."""
    try:
        if not _overrides().start() and not _STATE.get("overrides_note"):
            _STATE["overrides_note"] = True
            print(f"[Moldavite] Cycles viewport without Moldavite's light values: {_overrides()._STATE['lib_error']}")
    except Exception as exc:  # the viewport works without them
        print(f"[Moldavite] Cycles viewport light values failed: {exc}")


def _stop_overrides_if_unused() -> None:
    if not silica_panels():
        try:
            _overrides().stop()
        except Exception as exc:
            print(f"[Moldavite] Cycles viewport light values could not stop: {exc}")


def _apply_vp2_limit() -> None:
    """Viewport 2.0's texture limit while a panel shows the Cycles viewport (silica_vp2_textures)."""
    try:
        vp2_textures.apply(bool(silica_panels()))
    except Exception as exc:  # the viewport works without it
        print(f"[Moldavite] Viewport 2.0 texture limit could not be set: {exc}")


def _release_vp2_limit_if_unused() -> None:
    """The scene's own texture limit back once no panel shows the Cycles viewport."""
    try:
        if not silica_panels():
            vp2_textures.release()
            _unwatch_overrides()
    except Exception as exc:
        print(f"[Moldavite] Viewport 2.0 texture limit could not be put back: {exc}")


def _watch_override(panel: str) -> None:
    """A panel left through its own Renderer menu (not Moldavite's toggle) also puts the texture limit
    back: Maya's render-override-changed message for the panel checks again at the next idle."""
    callbacks = _STATE["override_callbacks"]
    if panel in callbacks:
        return
    try:
        import maya.api.OpenMayaUI as omui

        callbacks[panel] = omui.MUiMessage.add3dViewRenderOverrideChangedCallback(panel, _on_override_changed)
    except Exception as exc:  # the viewport works without it
        print(f"[Moldavite] renderer change watch for {panel} failed: {exc}")


def _on_override_changed(*_args) -> None:
    # Deferred: the callback runs inside the switch; the panel's new override is read afterwards.
    try:
        cmds.evalDeferred(_release_vp2_limit_if_unused)
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] renderer change check failed: {exc}")


def _unwatch_overrides() -> None:
    if not _STATE["override_callbacks"]:
        return
    import maya.api.OpenMaya as om

    for callback in _STATE["override_callbacks"].values():
        try:
            om.MMessage.removeCallback(callback)
        except RuntimeError:
            pass
    _STATE["override_callbacks"] = {}


def toggle(panel: str | None = None) -> str:
    """Toggle the Cycles viewport in the active panel."""
    target = _target(panel)
    if panel_override(target) == CYCLES_OVERRIDE:
        return deactivate(target)
    return activate(panel=target)


def follow_settings() -> dict:
    """Push the Cycles viewport settings again when a panel shows the Cycles delegate."""
    if silica_panels():
        return push_cycles_settings()
    return {}


# --------------------------------------------------------------------------- callbacks

def _flush() -> None:
    kinds, _STATE["pending"] = _STATE["pending"], set()
    try:
        if not silica_panels():
            return
        if "settings" in kinds:
            follow_settings()
        if "scene" in kinds:
            print_scene_notes()
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] viewport update failed: {exc}")
    finally:
        _bind_globals()


def _schedule(kind: str) -> None:
    if not _STATE["pending"]:
        import maya.utils

        maya.utils.executeDeferred(_flush)
    _STATE["pending"].add(kind)


def _on_attribute(message, plug, _other, _client) -> None:
    import maya.api.OpenMaya as om

    if not message & om.MNodeMessage.kAttributeSet:
        return
    name = plug.partialName(useLongNames=True).split(".")[-1].split("[")[0]
    if name in SETTINGS_ATTRS:
        _schedule("settings")


def _mtoa_loaded() -> bool:
    try:
        return bool(cmds.pluginInfo("mtoa", q=True, loaded=True))
    except RuntimeError:
        return False


def _on_before_new(*_args) -> None:
    _before_scene_change(new=True)


def _on_before_open(*_args) -> None:
    _before_scene_change(new=False)


def _before_scene_change(new: bool) -> None:
    """Before File > New / Open (module docstring, "UVs after File > New / Open"): the panels
    showing Moldavite's viewport keep it and get Textured toggled afterwards, or, for a File > New
    with MtoA loaded (or SILICA_VIEWPORT_VP2_ROUND_TRIP=1), go to Viewport 2.0 for the change."""
    import os

    try:
        vp2_textures.forget()  # the new scene has its own limit; _restore_after_new applies Moldavite's again
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] Viewport 2.0 texture limit could not be put back: {exc}")
    panels = silica_panels()
    round_trip = os.environ.get("SILICA_VIEWPORT_VP2_ROUND_TRIP") == "1" or (new and _mtoa_loaded())
    if _STATE.get("restore_pending"):
        # A second scene change before the first one's restore ran (a script's File > New then
        # File > Open): keep the panels of both and the Viewport 2.0 round trip if either had it.
        _STATE["kept"] = list(dict.fromkeys([*(_STATE.get("kept") or []), *panels]))
        _STATE["round_trip"] = bool(_STATE.get("round_trip")) or round_trip
    else:
        _STATE["kept"], _STATE["round_trip"] = panels, round_trip
    if round_trip:
        for panel in panels:
            try:
                cmds.modelEditor(panel, e=True, rendererOverrideName="")
            except RuntimeError:
                pass
    if _STATE["kept"] and not _STATE.get("restore_pending"):
        # Once the scene change is over, whether it worked or not (a failed File > Open sends no
        # kAfterOpen), and after MtoA's own deferred reset (normal priority runs first).
        _STATE["restore_pending"] = True
        cmds.evalDeferred(_restore_after_new, lowestPriority=True)


def _restore_after_new() -> None:
    """After File > New / Open: Moldavite's viewport again in the panels that showed it (after the
    Viewport 2.0 round trip, or MtoA's reset), and Textured off and on once in those that kept it,
    so the new scene's materials get textured items with UVs."""
    import time

    _STATE["restore_pending"] = False
    kept, _STATE["kept"] = _STATE.get("kept") or [], []
    round_trip = _STATE.pop("round_trip", True)
    for panel in kept:
        try:
            if not cmds.modelPanel(panel, exists=True):
                continue
            if not panel_override(panel):
                activate(panel=panel, again=True)
            if not round_trip and panel_override(panel):
                # File > New / Open without MtoA keeps the Hydra override but turns Show > Lights
                # back on (measured: lights=True after File > New). Light icons and joints crash
                # MayaHydra 0.8.3 (UpdateFromDelta maps an item's index buffer unchecked), so
                # CRASH_FLAGS go back on before anything redraws. activate() does this on the MtoA
                # round trip.
                _hide_crash_items(panel)
                # Off and on, whatever the panel says now: a Moldavite panel displays textures
                # (PANEL_FLAGS), and after File > New it can report Textured off.
                cmds.modelEditor(panel, e=True, displayTextures=False)
                cmds.modelEditor(panel, e=True, displayTextures=PANEL_FLAGS["displayTextures"])
        except Exception as exc:  # a callback must not raise into Maya
            print(f"[Moldavite] viewport could not come back after the scene change: {exc}")
    _apply_vp2_limit()
    _STATE["restored_at"] = time.time()  # the GUI check times a scene change's render from here


def _on_before_save(*_args) -> None:
    """The scene file gets the scene's own texture limit, never Moldavite's."""
    try:
        vp2_textures.before_save()
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] Viewport 2.0 texture limit could not be put back: {exc}")


def _on_after_save(*_args) -> None:
    try:
        vp2_textures.after_save(bool(silica_panels()))
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] Viewport 2.0 texture limit could not be applied after the save: {exc}")


def _hide_crash_items(panel: str) -> None:
    cmds.modelEditor(panel, e=True, **{flag: PANEL_FLAGS[flag] for flag in CRASH_FLAGS})


def _hide_light_icons_after_scene_change() -> None:
    # File > New / Open can turn Show > Lights (and Joints) back on. Lights were still on at the
    # first normal idle after File > Open, and drawing the icons or a character's joints can crash
    # MayaHydra 0.8.3 before the restore.
    for panel in _STATE.get("kept") or []:
        try:
            if cmds.modelPanel(panel, exists=True) and panel_override(panel) == CYCLES_OVERRIDE:
                _hide_crash_items(panel)
        except Exception as exc:  # a callback must not raise into Maya
            print(f"[Moldavite] viewport could not set Show > Lights / Joints on {panel} after the scene change: {exc}")


def _on_after_new(*_args) -> None:
    _hide_light_icons_after_scene_change()
    _on_scene()


def _on_scene(*_args) -> None:
    _STATE["node"] = None
    _schedule("settings")
    _schedule("scene")


def _bind_globals() -> None:
    """Watch the scene's silicaGlobals (again after a scene change)."""
    import maya.api.OpenMaya as om

    node = _silica().GLOBALS_NODE
    if not cmds.objExists(node):
        return
    selection = om.MSelectionList()
    selection.add(node)
    obj = selection.getDependNode(0)
    handle = om.MObjectHandle(obj)
    if _STATE["node"] is not None and _STATE["node"] == handle.hashCode() and _STATE["node_callback"]:
        return
    if _STATE["node_callback"]:
        try:
            om.MMessage.removeCallback(_STATE["node_callback"])
        except RuntimeError:
            pass
    _STATE["node_callback"] = om.MNodeMessage.addAttributeChangedCallback(obj, _on_attribute)
    _STATE["node"] = handle.hashCode()


def _install_watchers() -> None:
    import maya.api.OpenMaya as om

    if not _STATE["scene_callbacks"]:
        for message, callback in ((om.MSceneMessage.kBeforeOpen, _on_before_open), (om.MSceneMessage.kAfterOpen, _on_after_new),
                                  (om.MSceneMessage.kBeforeNew, _on_before_new),
                                  (om.MSceneMessage.kAfterNew, _on_after_new),
                                  (om.MSceneMessage.kBeforeSave, _on_before_save),
                                  (om.MSceneMessage.kAfterSave, _on_after_save)):
            _STATE["scene_callbacks"].append(om.MSceneMessage.addCallback(message, callback))
    _bind_globals()


def remove_watchers() -> None:
    import maya.api.OpenMaya as om

    for callback in [*_STATE["scene_callbacks"], _STATE["node_callback"]]:
        if callback:
            try:
                om.MMessage.removeCallback(callback)
            except RuntimeError:
                pass
    _STATE.update(scene_callbacks=[], node_callback=None, node=None, pending=set())
    _unwatch_overrides()
    try:
        vp2_textures.release()  # the plugin unloads: the scene keeps its own texture limit
    except Exception as exc:
        print(f"[Moldavite] Viewport 2.0 texture limit could not be put back: {exc}")
