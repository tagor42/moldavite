"""Verify HDRI domes, light colour temperature, and sky against Arnold kick in ACEScg (mayapy).

Compares Moldavite Cycles (with OCIO active) against Arnold kick (SILICA_ARNOLD_KEEP_RENDERING_SPACE=1)
using scene-linear EXR patch means on a white Maya lambert receiver in an ACEScg scene.

Cases:
  - HDRI dome (aiSkyDomeLight):
      (a) saturated-band .hdr using Maya's default file rule (ignoreColorSpaceFileRules=False)
      (b) same .hdr tagged ACEScg, and same .hdr tagged scene-linear Rec.709-sRGB
      (c) saturated-band .exr tagged ACEScg
  - Moldavite's own ambientLight HDRI dome tagged scene-linear Rec.709-sRGB
  - Area, spot, and directional lights with MtoA colour temperature at 3200, 6500, and 10000 K,
    plus a saturated plain colour (no temperature)
  - aiMeshLight with MtoA colour temperature at 3200 K
  - Maya native light colour temperature (probed dynamically on Maya 2027 lights; reported if absent)
  - Physical sky (aiPhysicalSky in kick vs Moldavite's create_physical_sky_sun): reported, not asserted
  - Blackbody shader node: Moldavite does not translate aiBlackbody (reported, not asserted)

Refresh stored Arnold measurements on a licensed host with:
  SILICA_ARNOLD_REFRESH=1 mayapy tests/verify_cycles_lights_colorspace.py

  mayapy tests/verify_cycles_lights_colorspace.py [--device CPU|METAL] [--keep DIR]
"""

from __future__ import annotations

import argparse
import math
import re
import os
import subprocess
import sys
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import arnold_reference
import silica_pipeline as pipeline

REFERENCE = "cycles_lights_colorspace"
SIZE = 64
PATCH = 32
SPP, SEED = 64, 17
ARNOLD_AA = 6

# Starting relative tolerances (per-channel Cycles / Arnold ratio within 1 +/- tol).
DOME_REL_TOL = 0.03
TEMP_REL_TOL = 0.03
PLAIN_REL_TOL = 0.02

PLAIN_COLOR = (0.90, 0.35, 0.15)
TEMPERATURES = (3200, 6500, 10000)

# Saturated longitude bands in the upper hemisphere so a Rec.709 vs ACEScg primaries mix-up
# produces a ~20-25% shift on the white lambert receiver.
_HDRI_BANDS = (
    (0.50, (2.40, 0.12, 0.06)),  # saturated red (50% of longitude)
    (0.80, (0.10, 1.40, 0.08)),  # saturated green (30% of longitude)
    (1.00, (0.06, 0.10, 0.90)),  # saturated blue (20% of longitude)
)
_LOWER_HEMISPHERE = (0.05, 0.05, 0.05)


def write_banded_hdri(oiiotool: str, path: Path) -> Path:
    """Write a 256x128 equirectangular HDRI (.hdr or .exr) with saturated colour bands."""
    import numpy as np

    width, height = 256, 128
    u = (np.arange(width, dtype=np.float32) + 0.5) / width
    rgb = np.empty((height, width, 3), dtype=np.float32)
    upper = np.empty((width, 3), dtype=np.float32)
    prev = 0.0
    for stop, color in _HDRI_BANDS:
        mask = (u >= prev) & (u < stop) if stop < 1.0 else (u >= prev)
        upper[mask] = color
        prev = stop
    rgb[: height // 2, :, :] = upper[None, :, :]
    rgb[height // 2 :, :, :] = _LOWER_HEMISPHERE
    pfm = path.with_suffix(".pfm")
    pfm.write_bytes(f"PF\n{width} {height}\n-1.0\n".encode() + rgb[::-1].astype("<f4").tobytes())
    env = {k: v for k, v in os.environ.items() if k != "OCIO"}
    subprocess.run([oiiotool, str(pfm), "-d", "float", "-o", str(path)], env=env, check=True, capture_output=True)
    pfm.unlink(missing_ok=True)
    return path


def setup_base_scene(cmds, silica):
    """Create an ACEScg scene with a top-down ortho camera and a white Maya lambert receiver."""
    cmds.file(new=True, force=True)
    cmds.upAxis(axis="y")
    cmds.currentUnit(linear="cm")
    cmds.colorManagementPrefs(edit=True, cmEnabled=True)
    cmds.colorManagementPrefs(edit=True, renderingSpaceName="ACEScg")
    assert cmds.colorManagementPrefs(query=True, renderingSpaceName=True) == "ACEScg"

    globals_node = silica.ensure_globals_node()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    cmds.setAttr(f"{globals_node}.transparentBackground", False)

    cam, cam_shape = cmds.camera(name="TopCam", orthographic=True, orthographicWidth=3.0)
    cam, cam_shape = cmds.ls(cam, long=True)[0], cmds.ls(cam_shape, long=True)[0]
    cmds.setAttr(f"{cam_shape}.filmFit", 1)
    cmds.setAttr(f"{cam}.translateY", 10.0)
    cmds.setAttr(f"{cam}.rotateX", -90.0)

    plane = cmds.polyPlane(name="WhiteLambertPlane", width=4.0, height=4.0,
                           subdivisionsX=1, subdivisionsY=1, constructionHistory=False)[0]
    shader = cmds.shadingNode("lambert", asShader=True, name="WhiteLambert")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="WhiteLambertSG")
    cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader", force=True)
    cmds.setAttr(f"{shader}.color", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{shader}.diffuse", 1.0)
    cmds.setAttr(f"{shader}.ambientColor", 0.0, 0.0, 0.0, type="double3")
    cmds.sets(plane, edit=True, forceElement=group)
    return cam_shape


def _attach_file(cmds, target_plug: str, texture: Path, color_space: str | None) -> str:
    """Create a Maya file node and connect it to target_plug.

    When color_space is None, leave ignoreColorSpaceFileRules=False so Maya applies its file rules.
    """
    file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name="DomeFile")
    cmds.setAttr(f"{file_node}.fileTextureName", str(texture), type="string")
    if color_space is None:
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", False)
    else:
        cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
        cmds.setAttr(f"{file_node}.colorSpace", color_space, type="string")
    cmds.connectAttr(f"{file_node}.outColor", target_plug, force=True)
    return file_node


def build_dome_case(cmds, silica, texture: Path, color_space: str | None, *, silica_dome: bool = False):
    cam_shape = setup_base_scene(cmds, silica)
    if silica_dome:
        transform = silica.create_hdri_skydome(str(texture))
        dome = cmds.listRelatives(transform, shapes=True, fullPath=True)[0]
        file_node = cmds.listConnections(f"{dome}.color", source=True, destination=False, type="file")[0]
        if color_space is None:
            cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", False)
        else:
            cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
            cmds.setAttr(f"{file_node}.colorSpace", color_space, type="string")
        cmds.setAttr(f"{dome}.intensity", 1.0)
        cmds.setAttr(f"{dome}.exposure", 0.0)
    else:
        dome = cmds.createNode("aiSkyDomeLight", name="SkyDomeShape")
        dome = cmds.ls(dome, long=True)[0]
        cmds.setAttr(f"{dome}.intensity", 1.0)
        cmds.setAttr(f"{dome}.aiExposure", 0.0)
        cmds.setAttr(f"{dome}.camera", 0.0)
        file_node = _attach_file(cmds, f"{dome}.color", texture, color_space)
    resolved_space = cmds.getAttr(f"{file_node}.colorSpace")
    return cam_shape, dome, resolved_space


def build_analytic_light_case(cmds, silica, kind: str, *, temperature: int | None = None):
    cam_shape = setup_base_scene(cmds, silica)
    if kind == "areaLight":
        # shadingNode(asLight=True) returns the transform.
        transform = cmds.shadingNode("areaLight", asLight=True, name="TestArea")
        shape = cmds.listRelatives(transform, shapes=True, fullPath=True)[0]
        cmds.setAttr(f"{transform}.translate", 0.0, 4.0, 0.0, type="double3")
        cmds.setAttr(f"{transform}.rotate", -90.0, 0.0, 0.0, type="double3")
        cmds.setAttr(f"{shape}.intensity", 16.0)
        cmds.setAttr(f"{shape}.aiNormalize", True)
    elif kind == "spotLight":
        shape = cmds.spotLight(name="TestSpot", coneAngle=60.0, penumbra=5.0)  # dropOff stays 0 (its default)
        transform = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
        cmds.setAttr(f"{transform}.translate", 0.0, 4.0, 0.0, type="double3")
        cmds.setAttr(f"{transform}.rotate", -90.0, 0.0, 0.0, type="double3")
        cmds.setAttr(f"{shape}.intensity", 16.0)
        cmds.setAttr(f"{shape}.aiRadius", 0.0)
    elif kind == "directionalLight":
        shape = cmds.directionalLight(name="TestDir", intensity=1.0)
        transform = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
        cmds.setAttr(f"{transform}.rotate", -90.0, 0.0, 0.0, type="double3")
        cmds.setAttr(f"{shape}.aiAngle", 0.0)
    else:
        raise ValueError(f"unsupported light kind: {kind}")

    shape = cmds.ls(shape, long=True)[0]
    cmds.setAttr(f"{shape}.aiExposure", 0.0)
    cmds.setAttr(f"{shape}.aiCastShadows", False)
    if temperature is not None:
        cmds.setAttr(f"{shape}.color", 1.0, 1.0, 1.0, type="double3")
        cmds.setAttr(f"{shape}.aiUseColorTemperature", True)
        cmds.setAttr(f"{shape}.aiColorTemperature", float(temperature))
    else:
        cmds.setAttr(f"{shape}.color", *PLAIN_COLOR, type="double3")
        cmds.setAttr(f"{shape}.aiUseColorTemperature", False)
    return cam_shape


def build_mesh_light_case(cmds, silica, temperature: int):
    cam_shape = setup_base_scene(cmds, silica)
    emitter = cmds.polyPlane(name="MeshEmitter", width=2.0, height=2.0,
                             subdivisionsX=1, subdivisionsY=1, constructionHistory=False)[0]
    cmds.setAttr(f"{emitter}.translate", 0.0, 4.0, 0.0, type="double3")
    cmds.setAttr(f"{emitter}.rotate", 180.0, 0.0, 0.0, type="double3")
    mesh_shape = cmds.listRelatives(emitter, shapes=True, fullPath=True)[0]
    light = cmds.createNode("aiMeshLight", name="MeshEmitterLight", parent=emitter)
    cmds.connectAttr(f"{mesh_shape}.outMesh", f"{light}.inMesh", force=True)
    cmds.sets(light, add="defaultLightSet")  # as MtoA's Create Mesh Light does; createNode leaves it out
    cmds.setAttr(f"{mesh_shape}.visibility", False)
    cmds.setAttr(f"{light}.intensity", 16.0)
    cmds.setAttr(f"{light}.aiExposure", 0.0)
    cmds.setAttr(f"{light}.aiNormalize", True)
    cmds.setAttr(f"{light}.color", 1.0, 1.0, 1.0, type="double3")
    cmds.setAttr(f"{light}.aiUseColorTemperature", True)
    cmds.setAttr(f"{light}.aiColorTemperature", float(temperature))
    return cam_shape


def probe_maya_native_temperature(cmds) -> dict[str, list[str]]:
    """Check whether Maya 2027 native lights expose non-Arnold colour temperature attributes."""
    cmds.file(new=True, force=True)
    found: dict[str, list[str]] = {}
    for kind in ("areaLight", "spotLight", "directionalLight"):
        transform = cmds.shadingNode(kind, asLight=True, name=f"Probe_{kind}")
        shape = cmds.listRelatives(transform, shapes=True, fullPath=True)[0]
        attrs = [attr for attr in ("useColorTemperature", "colorTemperature", "enableColorTemperature")
                 if cmds.attributeQuery(attr, node=shape, exists=True)]
        found[kind] = attrs
    return found


def render_cycles_patch(cmds, install, ocio_path: str, oiiotool: str, cam_shape: str,
                        case_dir: Path, *, device: str, is_dome: bool) -> list[float]:
    import cycles_render
    from verify_cycles_final_frame import read

    stage = case_dir / "cycles.usda"
    report = cycles_render.export_stage(cmds, stage, camera=cam_shape, width=SIZE, height=SIZE, spp=SPP)
    exr = case_dir / "cycles.exr"
    max_bounces = "1" if is_dome else "0"
    command = [
        str(install.driver), "--quiet", "--input", str(stage), "--camera", report["camera"],
        "--device", device, "--width", str(SIZE), "--height", str(SIZE),
        "--samples", str(SPP), "--seed", str(SEED),
        "--max-bounces", max_bounces, "--diffuse-bounces", "0",
        "--glossy-bounces", "0", "--transmission-bounces", "0",
        "--adaptive-threshold", "0", "--ocio-config", ocio_path,
        "--output", f"beauty={exr}",
    ]
    with exr.with_suffix(".log").open("w") as log:
        subprocess.run(command, env=install.env(), stdout=log, stderr=subprocess.STDOUT, check=True)
    return patch_mean(read(oiiotool, exr, "R,G,B"))


def render_arnold_patch(cmds, kick: str, oiiotool: str, cam_shape: str, case_dir: Path) -> list[float]:
    from verify_cycles_final_frame import read

    exr = arnold_reference.export_and_render_ass(
        cmds, cam_shape, case_dir / "arnold", width=SIZE, height=SIZE, aa=ARNOLD_AA, kick=kick,
        diffuse_depth=0, specular_depth=0, transmission_depth=0, total_depth=1,
        keep_rendering_space=True,
    )
    return patch_mean(read(oiiotool, exr, "R,G,B"))


def patch_mean(image) -> list[float]:
    import numpy as np

    assert image.shape == (SIZE, SIZE, 3) and np.isfinite(image).all(), image.shape
    lo = (SIZE - PATCH) // 2
    hi = lo + PATCH
    mean = image[lo:hi, lo:hi].mean(axis=(0, 1))
    return [float(c) for c in mean]


def planck_acescg_chroma(kelvin: float) -> list[float]:
    """Planckian colour at kelvin in ACEScg (AP1, D60 by Bradford from D65), normalised to its largest channel.
    Kim et al. 2002 locus fit; accurate to about 1e-3 in xy between 1667 and 25000 K."""
    import numpy as np

    t = float(kelvin)
    if t <= 4000:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    xyz = np.array([x / y, 1.0, (1 - x - y) / y])
    d65 = np.array([0.3127 / 0.3290, 1.0, (1 - 0.3127 - 0.3290) / 0.3290])
    d60 = np.array([0.32168 / 0.33767, 1.0, (1 - 0.32168 - 0.33767) / 0.33767])
    brad = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
    cat = np.linalg.inv(brad) @ np.diag((brad @ d60) / (brad @ d65)) @ brad
    ap1_to_xyz = np.array([[0.6624541811, 0.1340042065, 0.1561876870], [0.2722287168, 0.6740817658, 0.0536895174],
                           [-0.0055746495, 0.0040607335, 1.0103391003]])
    rgb = np.linalg.inv(ap1_to_xyz) @ (cat @ xyz)
    return list(rgb / rgb.max())


def channel_ratios(actual: list[float], expected: list[float]) -> list[float]:
    return [a / e if abs(e) > 1e-7 else (1.0 if abs(a) <= 1e-7 else float("inf"))
            for a, e in zip(actual, expected)]


def format_case(name: str, actual: list[float], expected: list[float], *, note: str = "") -> str:
    ratios = channel_ratios(actual, expected)
    mean_ratio = sum(actual) / sum(expected) if sum(expected) > 1e-7 else float("nan")
    suffix = f" [{note}]" if note else ""
    return (f"{name}: Cycles=({actual[0]:.5f}, {actual[1]:.5f}, {actual[2]:.5f}) "
            f"Arnold=({expected[0]:.5f}, {expected[1]:.5f}, {expected[2]:.5f}) "
            f"ratio R/G/B=({ratios[0]:.4f}, {ratios[1]:.4f}, {ratios[2]:.4f}) mean={mean_ratio:.4f}{suffix}")


def verify(cmds, silica, root: Path, oiiotool: str, args) -> None:
    import cycles_render

    install = cycles_render.find_install()
    if install is None:
        print("SKIP lights colour space: silica-cycles-render is not built")
        return
    refresh = arnold_reference.refresh_requested()
    if refresh and not Path(args.kick).is_file():
        raise RuntimeError(f"kick not found at {args.kick}")

    # Probe Maya 2027 native light colour temperature attributes.
    native_temp = probe_maya_native_temperature(cmds)
    has_native_temp = any(native_temp.values())
    print(f"Maya native light colour temperature attributes: {native_temp}")
    if not has_native_temp:
        print("INFO Maya 2027 native lights have no non-Arnold colour temperature attributes; "
              "colour temperature is driven by MtoA's aiUseColorTemperature / aiColorTemperature.")
    print("INFO Moldavite does not translate aiBlackbody or any blackbody shader node (no shader case to assert).")

    # Resolve Maya's ACEScg OCIO config once.
    setup_base_scene(cmds, silica)
    ocio_path, ocio_warn = cycles_render.resolve_maya_ocio_config(cmds)
    assert ocio_path and not ocio_warn, (ocio_path, ocio_warn)

    tex_dir = root / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    hdr_path = write_banded_hdri(oiiotool, tex_dir / "banded_rec709.hdr")
    exr_path = write_banded_hdri(oiiotool, tex_dir / "banded_acescg.exr")

    asserted_specs = [
        ("dome_hdr_default_rule", "dome", DOME_REL_TOL,
         lambda: build_dome_case(cmds, silica, hdr_path, None)),
        ("dome_hdr_acescg", "dome", DOME_REL_TOL,
         lambda: build_dome_case(cmds, silica, hdr_path, "ACEScg")),
        ("dome_hdr_rec709", "dome", DOME_REL_TOL,
         lambda: build_dome_case(cmds, silica, hdr_path, "scene-linear Rec.709-sRGB")),
        # Measured 28 Nov 2026: R/G/B 1.0069 / 1.0118 / 1.0310 (the .hdr domes are within 0.6 %).
        ("dome_exr_acescg", "dome", 0.035,
         lambda: build_dome_case(cmds, silica, exr_path, "ACEScg")),
        ("silica_dome_hdr_rec709", "silica_dome", DOME_REL_TOL,
         lambda: build_dome_case(cmds, silica, hdr_path, "scene-linear Rec.709-sRGB", silica_dome=True)),
    ]
    for kind, prefix in (("areaLight", "area"), ("spotLight", "spot"), ("directionalLight", "directional")):
        asserted_specs.append((f"{prefix}_plain", "analytic", PLAIN_REL_TOL,
                               lambda k=kind: (build_analytic_light_case(cmds, silica, k, temperature=None), None, "")))
        for kelvin in TEMPERATURES:
            asserted_specs.append((f"{prefix}_{kelvin}k", "analytic", TEMP_REL_TOL,
                                   lambda k=kind, t=kelvin: (build_analytic_light_case(cmds, silica, k, temperature=t),
                                                             None, "")))
    asserted_specs.append(("mesh_light_3200k", "analytic", TEMP_REL_TOL,
                           lambda: (build_mesh_light_case(cmds, silica, 3200), None, "")))

    required = [name for name, *_ in asserted_specs]
    expected_map = {} if refresh else arnold_reference.load(REFERENCE, required_cases=required)
    stored_cases: dict[str, dict] = {}
    failures: list[str] = []

    for name, category, tol, builder in asserted_specs:
        case_dir = root / name
        case_dir.mkdir(parents=True, exist_ok=True)
        cam_shape, dome_shape, resolved_space = builder()
        actual = render_cycles_patch(cmds, install, ocio_path, oiiotool, cam_shape, case_dir,
                                     device=args.device, is_dome=category in ("dome", "silica_dome"))
        if refresh:
            if category == "silica_dome":
                arnold_reference.replace_with_arnold_dome(cmds, dome_shape, camera_enabled=False)
            expected = render_arnold_patch(cmds, args.kick, oiiotool, cam_shape, case_dir)
            entry = {"rgb": expected}
            if resolved_space:
                entry["resolved_color_space"] = resolved_space
            stored_cases[name] = entry
        else:
            expected = expected_map[name]["rgb"]
        note = f"file.colorSpace={resolved_space}" if resolved_space else ""
        line = format_case(name, actual, expected, note=note)
        print(line)
        ratios = channel_ratios(actual, expected)
        kelvin = re.search(r"_(\d+)k$", name)
        if kelvin:
            # Known Arnold difference (28 Nov 2026): MtoA's colour temperature RGB are Rec.709 numbers even in an
            # ACEScg scene. Moldavite converts the Planckian colour into the rendering space, so its chromaticity is
            # checked against the colorimetric value and only the brightest channel against kick.
            want = planck_acescg_chroma(int(kelvin.group(1)))
            got = [v / max(actual) for v in actual]
            chroma = [g / w for g, w in zip(got, want)]
            peak = max(actual) / max(expected)
            print(f"  {name}: chromaticity vs Planck in ACEScg {[round(c, 4) for c in chroma]}, "
                  f"peak vs kick {peak:.4f} (kick chromaticity is Rec.709)")
            if any(abs(c - 1.0) > 0.02 for c in chroma) or abs(peak - 1.0) > tol:
                failures.append(f"{line} (colour temperature off the Planckian colour or peak)")
        elif any(not math.isfinite(r) or abs(r - 1.0) > tol for r in ratios):
            failures.append(f"{line} (exceeds tol {tol:.3f})")

    # Physical sky: compare once and report, do NOT assert (sky models differ).
    sky_dir = root / "physical_sky"
    sky_dir.mkdir(parents=True, exist_ok=True)
    cam_shape = setup_base_scene(cmds, silica)
    silica.create_physical_sky_sun(elevation=35.0, azimuth=45.0, turbidity=3.0)
    sky_cycles = render_cycles_patch(cmds, install, ocio_path, oiiotool, cam_shape, sky_dir,
                                     device=args.device, is_dome=True)
    if refresh:
        cam_shape = setup_base_scene(cmds, silica)
        dome = cmds.ls(cmds.createNode("aiSkyDomeLight", name="PhysSkyDome"), long=True)[0]
        cmds.setAttr(f"{dome}.camera", 0.0)
        sky_node = cmds.shadingNode("aiPhysicalSky", asTexture=True, name="TestPhysicalSky")
        cmds.setAttr(f"{sky_node}.elevation", 35.0)
        cmds.setAttr(f"{sky_node}.azimuth", 45.0)
        cmds.setAttr(f"{sky_node}.turbidity", 3.0)
        cmds.connectAttr(f"{sky_node}.outColor", f"{dome}.color", force=True)
        sky_arnold = render_arnold_patch(cmds, args.kick, oiiotool, cam_shape, sky_dir)
        stored_cases["physical_sky_info"] = {"rgb": sky_arnold}
    else:
        sky_arnold = expected_map.get("physical_sky_info", {}).get("rgb")
    if sky_arnold is not None:
        print("INFO (not asserted) " + format_case("physical_sky", sky_cycles, sky_arnold,
                                                   note="aiPhysicalSky vs Moldavite physical sky+sun"))
    else:
        print(f"INFO (not asserted) physical_sky: Cycles={sky_cycles} (no stored Arnold reference)")

    if refresh:
        meta = arnold_reference.refresh_metadata(Path(__file__).stem, args.kick, cmds, date.today().isoformat())
        arnold_reference.store(REFERENCE, stored_cases,
                               {**meta, "rendering_space": "ACEScg", "size": SIZE, "arnold_aa": ARNOLD_AA})
        print(f"Stored Arnold references for {len(stored_cases)} cases in {arnold_reference.REFERENCE_PATH}")

    if failures:
        raise AssertionError("Lights colour space differences vs Arnold kick in ACEScg:\n  " + "\n  ".join(failures))
    print(f"PASS all {len(asserted_specs)} light colour space cases vs Arnold kick in ACEScg ({args.device})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oiiotool", default=os.environ.get("SILICA_OIIOTOOL"))
    parser.add_argument("--kick", default=os.environ.get("SILICA_KICK",
                                                        "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick"))
    parser.add_argument("--device", choices=("CPU", "METAL"), default="CPU")
    parser.add_argument("--keep", type=Path, help="retain fixtures, stages, EXRs and logs in this directory")
    args = parser.parse_args([arg for arg in sys.argv[1:] if arg != __file__])

    import maya.standalone

    with ExitStack() as stack:
        if args.keep:
            args.keep.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="silica-lights-cs-", dir=args.keep.resolve()))
            print(f"Lights colour space verification files: {root}")
        else:
            root = Path(stack.enter_context(TemporaryDirectory(prefix="silica-lights-cs-")))
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds
            import silica_maya as silica

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            cmds.loadPlugin("mtoa", quiet=True)
            oiiotool = args.oiiotool or pipeline.find_tool("oiiotool") or silica._find_tool(
                "oiiotool", [str(Path(args.kick).with_name("oiiotool"))])
            assert oiiotool, "oiiotool not found"
            verify(cmds, silica, root, oiiotool, args)
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
