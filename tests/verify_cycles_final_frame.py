"""Cycles final frame (mayapy): Maya -> USD -> silica-cycles-render -> the plugin's output files.

Builds a scene with a hero openPBR sphere in the image centre, a standardSurface sphere, a lambert
backdrop with a repeated checker texture, an area key light (group "key"), a sun (group "sun") and
an ungrouped point light, then renders it with cycles_render.render_cycles_exr and checks:

- every file render_exr writes is there: beauty, png, albedo/normal/depth/Cryptomatte/motionvec AOVs,
  light groups, the light-group rest layer and the denoised EXR;
- AOV values: hero albedo = its base colour, normal faces the camera, depth = 7 units;
  the backdrop albedo shows both checker colours (texture, sRGB decoding and repeat);
- Cryptomatte: the manifest names the scene's prims and the centre pixel's ID is the hero's;
- light groups: the rest layer (beauty minus groups) holds only the ungrouped light, so it is
  not negative, and the sun group matches a render with only the sun on;
- _LAST_RENDER_STATE has the paths the Frame Buffer, Light Mixer and Cryptomatte picker read.

An orthographic card scene also checks float XYZ world positions, material and asset Cryptomatte
IDs and packed metadata, the Box filter at a silhouette, and outputs from a time-limited render.


Skips (exit 0) when the Cycles driver is not built.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
W, H, SPP = 320, 180, 64
HERO = (0.8, 0.25, 0.1)
STANDARD = (0.1, 0.5, 0.2)


def read(oiiotool: str, exr: Path, channels: str) -> np.ndarray:
    from silica_pipeline import read_exr_pixels

    names = channels.split(",")
    data = read_exr_pixels(exr, oiiotool, names).astype(np.float64)
    return data[:, :, 0] if len(names) == 1 else data


def manifest(oiiotool: str, exr: Path) -> dict:
    info = subprocess.run([oiiotool, "--info", "-v", str(exr)], capture_output=True, text=True).stdout
    for line in info.splitlines():
        if "manifest" in line and "{" in line:
            return json.loads(line[line.find("{"):line.rfind("}") + 1].replace('\\"', '"'))
    return {}


def exr_header(exr: Path) -> dict[str, tuple[str, bytes]]:
    """The first OpenEXR header, read without converting its channel types or windows."""
    def string(stream):
        value = bytearray()
        while (char := stream.read(1)) != b"\0":
            if not char:
                raise ValueError(f"Truncated OpenEXR header in {exr}")
            value.extend(char)
        return value.decode("ascii")

    header = {}
    with exr.open("rb") as stream:
        assert stream.read(4) == b"\x76\x2f\x31\x01", exr
        stream.read(4)  # version and flags
        while name := string(stream):
            kind = string(stream)
            size, = struct.unpack("<I", stream.read(4))
            header[name] = kind, stream.read(size)
    return header


def check_denoised_exr(oiiotool, beauty, denoised, mix):
    raw_header, denoised_header = exr_header(beauty), exr_header(denoised)
    for name in ("dataWindow", "displayWindow", "channels", "compression"):
        assert raw_header[name] == denoised_header[name], (name, raw_header[name], denoised_header[name])
    assert denoised_header["silica:denoiser"] == ("string", b"OIDN"), denoised_header
    assert denoised_header["silica:denoise_mix"] == ("int", struct.pack("<i", mix)), denoised_header
    np.testing.assert_array_equal(read(oiiotool, denoised, "A"), read(oiiotool, beauty, "A"))


def verify_denoise_controls(root, oiiotool, cam, globals_node):
    from maya import cmds
    import cycles_render
    from cycles_preview import CyclesPreviewSession
    from silica_pipeline import denoised_exr_path

    options = dict(width=128, height=80, spp=16, camera=cam, region=(9, 7, 111, 67),
                   image_format="exr", keep_exr=True, export_light_groups=False, adaptive=False)
    # Keep albedo requested while testing both disabling the denoiser and removing its guides.
    cmds.setAttr(f"{globals_node}.multilayerExr", False)
    for attr in ("aovNormal", "aovDepth", "aovCryptomatte", "aovMotionvec"):
        cmds.setAttr(f"{globals_node}.{attr}", False)
    for attr, value in (("samplingSeed", 19), ("lockSamplingPattern", True), ("oidnDevice", 2),
                        ("oidnUseAovs", True), ("oidnCleanAux", True), ("oidnQuality", 0)):
        cmds.setAttr(f"{globals_node}.{attr}", value)
    full = root / "full.exr"
    mixed = root / "mixed.exr"
    raw = root / "raw.exr"
    cycles_render.render_cycles_exr(str(full), denoise_png=True, **options)
    cmds.setAttr(f"{globals_node}.denoiseMix", 50)
    cycles_render.render_cycles_exr(str(mixed), denoise_png=True, **options)
    full_denoised, mixed_denoised = map(denoised_exr_path, (full, mixed))
    check_denoised_exr(oiiotool, full, full_denoised, 100)
    check_denoised_exr(oiiotool, mixed, mixed_denoised, 50)
    rgb = lambda path: read(oiiotool, path, "R,G,B")
    np.testing.assert_allclose(rgb(mixed_denoised), 0.5 * rgb(full_denoised) + 0.5 * rgb(mixed),
                               rtol=2e-5, atol=2e-6)
    assert np.count_nonzero(read(oiiotool, full, "A")[:7]) == 0, "region padding must be transparent"

    cmds.setAttr(f"{globals_node}.denoiseMix", 100)
    on_cmd, env, meta = cycles_render.prepare_cycles_job(str(raw), denoise_png=True, keep_usd=True, **options)
    session = CyclesPreviewSession()
    try:
        for name, settings in (
            ("guided", meta["cycles"]["settings"]),
            ("colour_only", {**meta["cycles"]["settings"], "oidn_use_aovs": False,
                             "oidn_clean_aux": False, "oidn_quality": "balanced"}),
            ("off", {**meta["cycles"]["settings"], "denoise": False}),
        ):
            output = root / f"{name}.exr"
            job = {**meta, "cycles": {**meta["cycles"], "settings": settings}}
            aovs = {"albedo": output.with_suffix(".albedo.exr")}
            if name == "guided":  # OIDN guides need both AOVs exported (cycles_render.denoise_guided)
                aovs["normal"] = output.with_suffix(".normal.exr")
            cmd = cycles_render.command_for(job, exr=output, aov_paths=aovs)
            if settings["denoise"]:
                guides = cmd[cmd.index("--denoise-guides") + 1]
                assert guides == ("albedo-normal" if name == "guided" else "none"), (name, cmd)
            reply = session.render(cmd, env, threading.Event())
            assert reply is not None and reply.status == "ok", (reply, session.log_tail())
            assert reply.updated == (name != "guided"), (name, reply)
            denoised = denoised_exr_path(output)
            if settings["denoise"]:
                check_denoised_exr(oiiotool, output, denoised, 100)
                if name == "colour_only":
                    single = root / "colour_only_single.exr"
                    single_cmd = cycles_render.command_for(job, exr=single, aov_paths=aovs)
                    subprocess.run(single_cmd, env=env, check=True, capture_output=True)
                    np.testing.assert_allclose(rgb(denoised), rgb(denoised_exr_path(single)),
                                               rtol=2e-5, atol=2e-6)
                    assert not np.allclose(rgb(denoised), rgb(root / "guided.denoised.exr")), name
            else:
                assert not any(arg.startswith(("--denoise-", "denoised=")) for arg in cmd), cmd
                assert not denoised.exists(), denoised
                assert np.any(rgb(aovs["albedo"]) > 0), "albedo needs a valid AOV without denoising"
        assert on_cmd[on_cmd.index("--denoise-device") + 1] == "cpu", on_cmd
    finally:
        session.close()


def _crypto_metadata(oiiotool: str, exr: Path) -> dict:
    info = subprocess.check_output([oiiotool, "--info", "-v", "-a", str(exr)], text=True)
    return dict(re.findall(r"^\s*(cryptomatte/[0-9a-f]+/\w+):\s*(.+)$", info, re.MULTILINE))


def _matte_pixel_matches(pixel, manifest_id: str) -> bool:
    bits = int(manifest_id, 16)
    # Cycles clamps the IEEE 754 exponent to [1, 254] when encoding a manifest hash as a float.
    exponent = min(254, max(1, (bits >> 23) & 0xff))
    encoded = (bits & 0x807fffff) | (exponent << 23)
    return struct.unpack("<I", struct.pack("<f", pixel))[0] == encoded


def _openpbr(cmds, name, color, rough=0.5):
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{shader}.baseColor", *color, type="double3")
    cmds.setAttr(f"{shader}.specularRoughness", rough)
    return shader, sg


def build_scene(cmds, silica, root: Path) -> str:
    floor = cmds.polyPlane(name="Ground", width=30, height=30)[0]
    cmds.move(0, -1, 0, floor)
    cmds.sets(floor, edit=True, forceElement=_openpbr(cmds, "GroundMtl", (0.5, 0.5, 0.5), rough=0.8)[1])
    hero = cmds.polySphere(name="Hero", radius=1.0, sx=48, sy=32)[0]
    cmds.sets(hero, edit=True, forceElement=_openpbr(cmds, "HeroMtl", HERO)[1])
    std = cmds.polySphere(name="Standard", radius=0.6, sx=32, sy=24)[0]
    cmds.move(2.6, -0.4, 0.5, std)
    std_shader = cmds.shadingNode("standardSurface", asShader=True, name="StdMtl")
    std_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="StdMtlSG")
    cmds.connectAttr(f"{std_shader}.outColor", f"{std_sg}.surfaceShader")
    cmds.setAttr(f"{std_shader}.baseColor", *STANDARD, type="double3")
    cmds.setAttr(f"{std_shader}.specularRoughness", 0.5)
    cmds.sets(std, edit=True, forceElement=std_sg)
    rough = root / "rough.png"  # RGB without alpha, wired through outAlpha (Maya's scalar output)
    subprocess.run([silica._find_tool("oiiotool"), "--pattern", "constant:color=0.3,0.3,0.3", "64x64", "3", "-d", "uint8",
                    "-o", str(rough)], check=True, capture_output=True)
    rough_file = cmds.shadingNode("file", asTexture=True, name="RoughMap")
    cmds.setAttr(f"{rough_file}.fileTextureName", str(rough), type="string")
    cmds.connectAttr(f"{rough_file}.outAlpha", f"{std_shader}.specularRoughness", force=True)

    tex = root / "checker.png"
    oiiotool = silica._find_tool("oiiotool")
    subprocess.run([oiiotool, "--pattern", "checker:width=32:height=32:color1=0.9,0.85,0.2:color2=0.1,0.2,0.6",
                    "256x256", "3", "-d", "uint8", "-o", str(tex)], check=True, capture_output=True)
    wall = cmds.polyPlane(name="Backdrop", width=24, height=12)[0]
    cmds.rotate(90, 0, 0, wall)
    cmds.move(0, 4, -4, wall)
    lam = cmds.shadingNode("lambert", asShader=True, name="WallMtl")
    lam_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="WallMtlSG")
    cmds.connectAttr(f"{lam}.outColor", f"{lam_sg}.surfaceShader")
    file_node = cmds.shadingNode("file", asTexture=True, name="Checker")
    place = cmds.shadingNode("place2dTexture", asUtility=True, name="CheckerPlace")
    cmds.connectAttr(f"{place}.outUV", f"{file_node}.uvCoord")
    cmds.setAttr(f"{place}.repeatU", 3.0)
    cmds.setAttr(f"{place}.repeatV", 2.0)
    cmds.setAttr(f"{file_node}.fileTextureName", str(tex), type="string")
    cmds.connectAttr(f"{file_node}.outColor", f"{lam}.color", force=True)
    cmds.sets(wall, edit=True, forceElement=lam_sg)

    key = cmds.shadingNode("areaLight", asLight=True, name="Key")
    key_tr = cmds.listRelatives(key, parent=True)[0] if cmds.nodeType(key) == "areaLight" else key
    cmds.setAttr(f"{key_tr}.intensity", 6.0)
    cmds.move(3.0, 4.0, 4.0, key_tr)
    cmds.rotate(-40, 35, 0, key_tr)
    cmds.scale(1.5, 1.5, 1.5, key_tr)
    cmds.select(key_tr, replace=True)
    silica.assign_light_group("key")
    sun = cmds.directionalLight(name="Sun", intensity=1.0)
    sun_tr = cmds.listRelatives(sun, parent=True)[0]
    cmds.rotate(-50, -30, 0, sun_tr)
    cmds.select(sun_tr, replace=True)
    silica.assign_light_group("sun")
    panel = cmds.polyPlane(name="Panel", width=1.5, height=0.8)[0]  # mesh light, group "panel"
    cmds.rotate(90, 60, 0, panel)  # faces the scene and the camera: mesh lights emit from the front only
    cmds.move(-5.5, 1.0, -1.0, panel)
    # Arnold's aiMeshLight meaning: radiance 32 / 1.2 (area), as bright as intensity 0.01 was in
    # the old lighting units (0.01 / (pi * 1.2 * 0.01^2)).
    for attr, value in (("silicaMeshLight", 1.0), ("silicaLightIntensity", 32.0)):
        cmds.addAttr(panel, longName=attr, attributeType="double")
        cmds.setAttr(f"{panel}.{attr}", value)
    cmds.select(panel, replace=True)
    silica.assign_light_group("panel")
    fill = cmds.pointLight(name="Fill", intensity=40.0)  # no group: ends up in the rest layer
    cmds.move(-4.0, 2.0, 5.0, cmds.listRelatives(fill, parent=True)[0])
    cmds.select(clear=True)

    cam, _ = cmds.camera(name="HeroCam", focalLength=35.0)
    cmds.move(0, 0, 8, cam)
    return cam


def _pixel(image, x, y):
    return image[y, x]


def verify_driver_controls(root: Path, oiiotool: str, install) -> dict:
    from maya import cmds
    from pxr import Usd, UsdShade
    import cycles_render
    import silica_maya as silica

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    size, camera_width, z = 128, 8.0, 1.25
    cam, shape = cmds.camera(name="MatteCam", orthographic=True, orthographicWidth=camera_width)
    cmds.setAttr(f"{shape}.filmFit", 1)  # horizontal
    cmds.move(0, 0, 8, cam)
    shared_sg = _openpbr(cmds, "SharedCardMtl", (0.8, 0.2, 0.1))[1]
    other_sg = _openpbr(cmds, "OtherCardMtl", (0.1, 0.2, 0.8))[1]
    centres = ((-1.6, 0.9), (1.6, 0.9), (0.0, -1.5))
    cards = []
    for name, (x, y), sg in zip(("LeftCard", "RightCard", "OtherCard"), centres,
                                (shared_sg, shared_sg, other_sg)):
        card = cmds.polyPlane(name=name, width=1.55, height=1.55, axis=(0, 0, 1), constructionHistory=False)[0]
        cmds.move(x, y, z, card)
        cmds.sets(card, edit=True, forceElement=sg)
        cards.append(card)
    cmds.group(*cards[:2], name="MatteAsset")
    cmds.directionalLight(name="CardKey", intensity=1.0)
    g = silica.ensure_globals_node()
    for attr, value in (("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False),
                        ("aovPosition", True), ("aovCryptomatte", True), ("aovCryptomatteMaterial", True),
                        ("aovCryptomatteAsset", True), ("multilayerExr", True), ("enableMotionBlur", False),
                        ("transparentBackground", True), ("adaptiveSampling", False), ("enableDof", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    options = dict(width=size, height=size, camera=cam, export_light_groups=False, denoise_png=False,
                   image_format="exr", install=install)
    default = root / "default.exr"
    cycles_render.render_cycles_exr(str(default), spp=64, export_aovs=True, keep_usd=True, **options)
    state = dict(silica._LAST_RENDER_STATE)
    aovs = {kind: Path(path) for kind, path in state["aov_exr_paths"].items()}
    crypto_layers = {"cryptomatte": "Cryptomatte", "cryptomatte_material": "CryptoMaterial",
                     "cryptomatte_asset": "CryptoAsset"}
    assert set(aovs) == {"position", *crypto_layers}, aovs
    assert all(path.stat().st_size > 0 for path in aovs.values()), aovs
    assert not set(crypto_layers).intersection(state["aov_pngs"]), state["aov_pngs"]
    assert not any(aovs[kind].with_suffix(".png").exists() for kind in crypto_layers), aovs

    position_info = subprocess.check_output([oiiotool, "--info", "-v", str(aovs["position"])], text=True)
    channels = re.search(r"channel list:\s*([^\n]+)", position_info)
    assert channels and {name.strip() for name in channels[1].split(",")} == {"X", "Y", "Z"}, position_info
    assert re.search(r"\bfloat\b", position_info), position_info
    # With this camera, each sample in an interior pixel must hit within the filter's support
    # around the world-space pixel centre. Every point on the face has the same world Z.
    units_per_pixel = camera_width / size
    pixels = [(int(size / 2 + x / units_per_pixel), int(size / 2 - y / units_per_pixel)) for x, y in centres]
    position = read(oiiotool, aovs["position"], "X,Y,Z")
    for px, py in pixels:
        rs, cs = np.mgrid[py - 2:py + 3, px - 2:px + 3]
        expected_x = (cs + 0.5 - size / 2) * units_per_pixel
        expected_y = (size / 2 - rs - 0.5) * units_per_pixel
        interior = position[rs, cs]
        assert np.allclose(interior[:, :, 0], expected_x, atol=2 * units_per_pixel), interior
        assert np.allclose(interior[:, :, 1], expected_y, atol=2 * units_per_pixel), interior
        assert np.allclose(interior[:, :, 2], z, atol=1e-4), interior

    stage = Usd.Stage.Open(state["cycles"]["usd"])
    objects = ("/MatteAsset/LeftCard", "/MatteAsset/RightCard", "/OtherCard")
    materials = [UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).ComputeBoundMaterial()[0].GetPath().pathString
                 for path in objects]
    assert materials[0] == materials[1] and materials[0] != materials[2], materials
    expected_names = {"cryptomatte": objects, "cryptomatte_material": materials,
                      "cryptomatte_asset": ("/MatteAsset", "/MatteAsset", "/OtherCard")}
    metadata = {}
    for kind, layer in crypto_layers.items():
        source_metadata = _crypto_metadata(oiiotool, aovs[kind])
        assert {key.rsplit("/", 1)[1] for key in source_metadata} == {"name", "hash", "conversion", "manifest"}
        assert next(value for key, value in source_metadata.items() if key.endswith("/name")).strip('"') == layer
        metadata.update(source_metadata)
        names = manifest(oiiotool, aovs[kind])
        rank = read(oiiotool, aovs[kind], f"{layer}00.R,{layer}00.G,{layer}00.B")
        for name, (px, py) in zip(expected_names[kind], pixels):
            matte_id, coverage = rank[py, px, :2]
            assert name in names and _matte_pixel_matches(matte_id, names[name]), (kind, name, matte_id, names)
            assert coverage > 0.95, (kind, name, coverage)
    packed = default.with_name(f"{default.stem}.multilayer.exr")
    assert _crypto_metadata(oiiotool, packed) == metadata, "multilayer EXR lost Cryptomatte metadata"

    cmds.setAttr(f"{g}.pixelFilterType", 1)  # Box
    box = root / "box.exr"
    cycles_render.render_cycles_exr(str(box), spp=64, export_aovs=True, write_aov_previews=False, **options)
    default_alpha = read(oiiotool, default, "A")
    box_alpha = read(oiiotool, box, "A")
    edge = ((default_alpha > 0.02) & (default_alpha < 0.98)) | ((box_alpha > 0.02) & (box_alpha < 0.98))
    assert edge.any(), "no partially covered edge pixels"
    edge_difference = float(np.abs(default_alpha[edge] - box_alpha[edge]).max())
    assert edge_difference > 0.02, f"Box and Blackman-Harris edge alpha differ by only {edge_difference}"

    for attr in ("aovCryptomatte", "aovCryptomatteMaterial", "aovCryptomatteAsset"):
        cmds.setAttr(f"{g}.{attr}", False)
    cmds.setAttr(f"{g}.renderTimeLimitSeconds", 0.5)
    limited = root / "limited.exr"
    command, env, meta = cycles_render.prepare_cycles_job(str(limited), spp=65536, export_aovs=True, **options)
    assert command[command.index("--time-limit") + 1] == "0.5", command
    subprocess.run(command, env=env, check=True, capture_output=True, timeout=120)
    assert limited.stat().st_size > 0 and Path(meta["aov_paths"]["position"]).stat().st_size > 0
    stats = json.loads(Path(meta["cycles"]["stats"]).read_text())
    assert stats["outputs_written"] == stats["outputs_requested"] == 2, stats
    return {"box_edge_alpha_difference": round(edge_difference, 4), "limited_outputs": stats["outputs_written"]}


def verify(root: Path) -> None:
    from maya import cmds
    import cycles_render
    import silica_maya as silica
    import silica_pipeline as pipeline

    install = cycles_render.find_install()
    if install is None:
        print("SKIP Cycles final frame: silica-cycles-render is not built")
        return
    oiiotool = silica._find_tool("oiiotool")
    assert oiiotool, "oiiotool not found"
    cam = build_scene(cmds, silica, root)
    g = silica.ensure_globals_node()
    for attr, value in (("exportAovs", True), ("aovAlbedo", True), ("aovNormal", True), ("aovDepth", True),
                        ("aovCryptomatte", True), ("aovMotionvec", True), ("exportLightGroups", True),
                        ("enableDenoise", True), ("denoiseMix", 100), ("adaptiveSampling", False),
                        ("multilayerExr", True),
                        ("enableMotionBlur", False)):
        cmds.setAttr(f"{g}.{attr}", value)

    out = root / "cycles" / "shot.0001.exr"
    t = time.perf_counter()
    cycles_render.render_cycles_exr(str(out), width=W, height=H, spp=SPP, camera=cam, keep_exr=True, keep_usd=True)
    cycles_sec = time.perf_counter() - t
    state = dict(silica._LAST_RENDER_STATE)

    # Files and render state
    aovs = {k: Path(v) for k, v in state["aov_exr_paths"].items()}
    groups = {k: Path(v) for k, v in state["light_group_paths"].items()}
    assert state["engine"] == "cycles" and state["mode"] in ("metal", "cpu"), state
    assert Path(state["exr"]) == out and out.is_file(), state["exr"]
    assert state["png"] and Path(state["png"]).is_file(), state["png"]
    assert set(aovs) == {"albedo", "normal", "depth", "cryptomatte", "motionvec"}, aovs
    assert set(groups) == {"key", "sun", "panel"}, groups
    for path in (*aovs.values(), *groups.values(), Path(state["light_group_rest"])):
        assert path.is_file() and path.parent == out.parent / "aovs" and path.name.startswith("shot.0001."), path
    assert set(state["aovs"]) == {"albedo", "normal", "depth", "motionvec"}, state["aovs"]  # no Cryptomatte png
    assert Path(state["aov_pngs"]["motionvec"]).is_file(), state["aov_pngs"]
    denoised = pipeline.denoised_exr_path(out)
    assert state["denoised_exr"] == str(denoised) and denoised.is_file(), state
    check_denoised_exr(oiiotool, out, denoised, 100)
    packed = pipeline.multilayer_path(out, True, aovs)
    packed_info = subprocess.check_output([oiiotool, "--info", "-v", "-a", str(packed)], text=True)
    assert re.search(r'(?:oiio:subimagename|name):\s*"denoised"', packed_info), packed_info
    assert state["width"] == W and state["height"] == H and state["spp"] == SPP
    usd = Path(state["cycles"]["usd"])
    assert usd.is_file(), usd
    warnings = state["cycles"]["warnings"]
    assert "light groups" not in warnings, warnings  # every requested group has a light

    # Arnold returns image alpha 1.0 for RGB-only files when alphaIsLuminance is off.
    from pxr import Usd, UsdShade

    stage = Usd.Stage.Open(str(usd))
    principled = UsdShade.Shader(next(p for p in stage.Traverse()
                                      if p.GetName() == "CyclesPrincipled" and p.GetParent().GetName() == "StdMtlSG"))
    source, output, _ = principled.GetInput("roughness").GetConnectedSource()
    assert UsdShade.Shader(source.GetPrim()).GetIdAttr().Get() == "cycles:image_texture"
    assert output == "alpha", (source.GetPath(), output)

    # AOV values at the image centre (hero sphere facing the camera, 7 units away)
    cx, cy = W // 2, H // 2
    albedo = read(oiiotool, aovs["albedo"], "R,G,B")
    normal = read(oiiotool, aovs["normal"], "R,G,B")
    depth = read(oiiotool, aovs["depth"], "Z")
    hero_albedo = albedo[cy - 2:cy + 3, cx - 2:cx + 3].reshape(-1, 3).mean(axis=0)
    assert np.allclose(hero_albedo, HERO, atol=0.06), f"hero albedo {hero_albedo} != {HERO}"
    assert normal[cy, cx, 2] > 0.95, f"hero normal {normal[cy, cx]} does not face the camera"
    assert abs(depth[cy, cx] - 7.0) < 0.1, f"hero depth {depth[cy, cx]} != 7"
    top = albedo[: H // 6].reshape(-1, 3)  # backdrop
    # Yellow (0.9, 0.85, 0.2) sRGB * lambert diffuse 0.8: R ~0.63 in Rec.709, ~0.576 in ACEScg.
    yellow = (top[:, 0] > 0.5) & (top[:, 2] < 0.12)
    blue = (top[:, 2] > 0.2) & (top[:, 0] < 0.08)
    assert yellow.mean() > 0.2 and blue.mean() > 0.2, f"checker not visible: {yellow.mean():.2f} / {blue.mean():.2f}"

    # Cryptomatte: manifest names and the centre pixel's ID
    names = manifest(oiiotool, aovs["cryptomatte"])
    for prim in ("/Hero", "/Standard", "/Ground", "/Backdrop"):
        assert prim in names, f"{prim} missing from the Cryptomatte manifest {sorted(names)}"
    rank0 = read(oiiotool, aovs["cryptomatte"], "Cryptomatte00.R,Cryptomatte00.G,Cryptomatte00.B")
    centre_id = f"{struct.unpack('<I', struct.pack('<f', float(np.float32(rank0[cy, cx, 0]))))[0]:08x}"
    assert names["/Hero"] == centre_id, f"centre ID {centre_id} is not the hero's {names['/Hero']}"
    assert rank0[cy, cx, 1] > 0.95, f"centre coverage {rank0[cy, cx, 1]}"

    # Light groups: rest = ungrouped light only (never negative), sun group = a sun-only render
    beauty = read(oiiotool, out, "R,G,B")
    rest = read(oiiotool, Path(state["light_group_rest"]), "R,G,B")
    key = read(oiiotool, groups["key"], "R,G,B")
    sun = read(oiiotool, groups["sun"], "R,G,B")
    panel = read(oiiotool, groups["panel"], "R,G,B")
    assert rest.min() > -1e-3 * max(1.0, beauty.max()), f"rest layer negative: {rest.min()}"
    for name, layer in (("rest", rest), ("key", key), ("sun", sun), ("panel", panel)):
        assert layer.mean() > 0.02 * beauty.mean(), f"light group {name} is (nearly) black: {layer.mean()}"
    assert np.allclose(key + sun + panel + rest, beauty, atol=1e-4 * max(1.0, beauty.max()))
    for light in ("Key", "Fill", "Panel"):
        cmds.setAttr(f"{light}.visibility", False)
    only_sun = root / "cycles_sun" / "sun.exr"
    cycles_render.render_cycles_exr(str(only_sun), width=W, height=H, spp=SPP, camera=cam, keep_exr=True,
                                    export_aovs=False, export_light_groups=False, denoise_png=False,
                                    image_format="exr")
    sun_ref = read(oiiotool, only_sun, "R,G,B")
    ratio = sun.mean() / sun_ref.mean()
    assert abs(ratio - 1.0) < 0.03, f"sun group / sun-only render = {ratio:.4f}"
    for light in ("Key", "Fill", "Panel"):
        cmds.setAttr(f"{light}.visibility", True)

    # A hidden display layer hides lights and meshes, as MtoA leaves them out of the ASS
    # (a character scene's hidden floor_GEO lit the scene, 30 Nov 2026).
    cmds.select(["Key", "Fill", "Panel"], replace=True)
    hidden_lights = cmds.createDisplayLayer(name="HiddenLights", noRecurse=True)
    cmds.setAttr(f"{hidden_lights}.visibility", False)
    layer_sun = root / "cycles_display_layer" / "lights.exr"
    cycles_render.render_cycles_exr(str(layer_sun), width=W, height=H, spp=SPP, camera=cam, keep_exr=True,
                                    export_aovs=False, export_light_groups=False, denoise_png=False,
                                    image_format="exr")
    layer_ratio = read(oiiotool, layer_sun, "R,G,B").mean() / sun_ref.mean()
    assert abs(layer_ratio - 1.0) < 0.03, f"display-layer-hidden lights still light the scene: {layer_ratio:.4f}"
    cmds.delete(hidden_lights)
    cmds.select("Standard", replace=True)
    hidden_mesh = cmds.createDisplayLayer(name="HiddenMesh", noRecurse=True)
    cmds.setAttr(f"{hidden_mesh}.visibility", False)
    layer_mesh = root / "cycles_display_layer" / "mesh.exr"
    try:
        cycles_render.render_cycles_exr(str(layer_mesh), width=W, height=H, spp=4, camera=cam, keep_exr=True,
                                        export_aovs=True, export_light_groups=False, denoise_png=False,
                                        image_format="exr")
        mesh_state = dict(silica._LAST_RENDER_STATE)
    finally:
        cmds.delete(hidden_mesh)
    mesh_ids = read(oiiotool, Path(mesh_state["aov_exr_paths"]["cryptomatte"]),
                    "Cryptomatte00.R,Cryptomatte00.G,Cryptomatte00.B")
    mesh_seen = {f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}"
                 for v in np.unique(mesh_ids[:, :, 0].astype(np.float32))}
    assert names["/Standard"] not in mesh_seen and names["/Hero"] in mesh_seen, "display-layer-hidden mesh rendered"

    # Render layer: only the active layer's members render
    from maya.app.renderSetup.model import renderSetup

    setup = renderSetup.instance()
    layer = setup.createRenderLayer("withoutStandard")
    members = layer.createCollection("members")
    members.getSelector().staticSelection.set(["Hero", "Ground", "Backdrop", "Panel"])
    setup.switchToLayer(layer)
    layered = root / "cycles_layer" / "layer.exr"
    try:
        cycles_render.render_cycles_exr(str(layered), width=W, height=H, spp=4, camera=cam, keep_exr=True,
                                        export_aovs=True, export_light_groups=False, denoise_png=False,
                                        image_format="exr")
        layer_state = dict(silica._LAST_RENDER_STATE)
    finally:
        setup.switchToLayer(setup.getDefaultRenderLayer())
    layer_ids = read(oiiotool, Path(layer_state["aov_exr_paths"]["cryptomatte"]), "Cryptomatte00.R,Cryptomatte00.G,Cryptomatte00.B")
    seen = {f"{struct.unpack('<I', struct.pack('<f', float(v)))[0]:08x}" for v in np.unique(layer_ids[:, :, 0].astype(np.float32))}
    assert names["/Standard"] not in seen and names["/Hero"] in seen, "render layer membership not applied"
    assert read(oiiotool, layered, "R,G,B").mean() > 0.2 * beauty.mean(), "lights missing in the render layer"

    result = {"cycles_sec": round(cycles_sec, 2), "driver_stats": state["cycles"]["stats"],
              "sun_group_ratio": round(float(ratio), 4), "warnings": warnings}
    verify_denoise_controls(root / "denoise_controls", oiiotool, cam, g)
    result["driver_controls"] = verify_driver_controls(root / "driver_controls", oiiotool, install)
    print("PASS Cycles final frame " + json.dumps(result, default=str))


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-frame-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
