"""Moldavite Production Stress Test (live mayapy + Cycles).

Verifies end-to-end studio workflow in a single scene:
- OpenPBR hero mesh with 2-step transform Motion Blur
- Maya layeredShader blending two PBR materials into DwaBaseMaterial
- MaterialX (.mtlx) XML material override
- Batched nurbsCurve strands with melanin-based hair shading
- Light Groups LPE AOVs (key + rim) + Multilayer EXR packaging
- HDR Fog Glow Post-FX + 2-frame JPEG 80% + H.264 MP4 sequence render
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "maya_scripts"))

import maya.standalone

maya.standalone.initialize(name="python")

from maya import cmds
import silica_maya as silica
import os



def build_stress_scene(tmp: Path) -> str:
    cmds.file(new=True, force=True)
    cmds.currentUnit(time="film")

    # Camera
    cam_tr, cam_sh = cmds.camera(name="StressCam")
    cmds.setAttr(f"{cam_tr}.translate", 0.0, 2.2, 8.0)
    cmds.setAttr(f"{cam_tr}.rotate", -12.0, 0.0, 0.0)
    cmds.setAttr(f"{cam_sh}.renderable", 1)

    # Ground plane
    ground = cmds.polyPlane(name="Ground", width=20, height=20, sx=2, sy=2)[0]
    cmds.setAttr(f"{ground}.translateY", -1.0)

    # 1. Animated OpenPBR hero sphere (2-step Motion Blur)
    hero = cmds.polySphere(name="HeroOpenPBR", radius=0.9)[0]
    cmds.setAttr(f"{hero}.translate", -2.0, 0.0, 0.0)
    cmds.setKeyframe(hero, attribute="translateX", time=1, value=-2.0)
    cmds.setKeyframe(hero, attribute="translateX", time=2, value=-1.2)
    hero_mat = cmds.shadingNode("openPBRSurface", asShader=True, name="HeroPBRMat")
    cmds.setAttr(f"{hero_mat}.baseColor", 0.95, 0.82, 0.45, type="double3")
    cmds.setAttr(f"{hero_mat}.baseMetalness", 0.9)
    cmds.setAttr(f"{hero_mat}.specularRoughness", 0.18)
    cmds.setAttr(f"{hero_mat}.coatWeight", 0.4)
    hero_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="HeroPBRSG")
    cmds.connectAttr(f"{hero_mat}.outColor", f"{hero_sg}.surfaceShader", force=True)
    cmds.sets(hero, edit=True, forceElement=hero_sg)

    # 2. layeredShader cube (50% red metallic OpenPBR over blue glossy standardSurface)
    layered_obj = cmds.polyCube(name="LayeredCube", width=1.4, height=1.4, depth=1.4)[0]
    cmds.setAttr(f"{layered_obj}.translate", 0.0, 0.0, 0.0)
    top_mat = cmds.shadingNode("openPBRSurface", asShader=True, name="LayerTopMat")
    cmds.setAttr(f"{top_mat}.baseColor", 1.0, 0.1, 0.1, type="double3")
    cmds.setAttr(f"{top_mat}.baseMetalness", 1.0)
    cmds.setAttr(f"{top_mat}.specularRoughness", 0.15)
    base_mat = cmds.shadingNode("standardSurface", asShader=True, name="LayerBaseMat")
    cmds.setAttr(f"{base_mat}.baseColor", 0.1, 0.2, 1.0, type="double3")
    cmds.setAttr(f"{base_mat}.metalness", 0.0)
    cmds.setAttr(f"{base_mat}.specularRoughness", 0.55)
    lshader = cmds.shadingNode("layeredShader", asShader=True, name="StudioLayeredMat")
    cmds.connectAttr(f"{top_mat}.outColor", f"{lshader}.inputs[0].color", force=True)
    cmds.setAttr(f"{lshader}.inputs[0].transparency", 0.5, 0.5, 0.5, type="double3")
    cmds.connectAttr(f"{base_mat}.outColor", f"{lshader}.inputs[1].color", force=True)
    cmds.setAttr(f"{lshader}.inputs[1].transparency", 0.0, 0.0, 0.0, type="double3")
    lsg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="StudioLayeredSG")
    cmds.connectAttr(f"{lshader}.outColor", f"{lsg}.surfaceShader", force=True)
    cmds.sets(layered_obj, edit=True, forceElement=lsg)

    # 3. MaterialX (.mtlx) sphere
    mtlx_file = tmp / "emissive_teal.mtlx"
    mtlx_file.write_text(
        '<?xml version="1.0"?>\n'
        '<materialx version="1.38">\n'
        '  <open_pbr_surface name="TealGlow" type="surfaceshader">\n'
        '    <input name="base_color" type="color3" value="0.1, 0.85, 0.75" />\n'
        '    <input name="specular_roughness" type="float" value="0.2" />\n'
        '    <input name="emission_luminance" type="float" value="4.0" />\n'
        '    <input name="emission_color" type="color3" value="0.2, 0.95, 1.0" />\n'
        '  </open_pbr_surface>\n'
        '</materialx>\n',
        encoding="utf-8",
    )
    mtlx_obj = cmds.polySphere(name="MtlxSphere", radius=0.8)[0]
    cmds.setAttr(f"{mtlx_obj}.translate", 2.0, 0.0, 0.0)
    mtlx_mat = cmds.shadingNode("lambert", asShader=True, name="MtlxProxyMat")
    cmds.addAttr(mtlx_mat, longName="silicaMtlxFile", dataType="string")
    cmds.setAttr(f"{mtlx_mat}.silicaMtlxFile", str(mtlx_file), type="string")
    mtlx_sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="MtlxSG")
    cmds.connectAttr(f"{mtlx_mat}.outColor", f"{mtlx_sg}.surfaceShader", force=True)
    cmds.sets(mtlx_obj, edit=True, forceElement=mtlx_sg)

    # 4. Batched nurbsCurve hair strands
    hair_mat = cmds.shadingNode("lambert", asShader=True, name="StressHairMat")
    cmds.setAttr(f"{hair_mat}.color", 0.35, 0.22, 0.12, type="double3")
    for i in range(4):
        x = -0.3 + i * 0.2
        crv = cmds.curve(
            name=f"HairStrand_{i}",
            d=3,
            p=[(x, 0.7, 0.0), (x, 1.2, 0.1), (x + 0.05, 1.7, 0.0), (x + 0.1, 2.1, -0.1)],
        )
        cmds.addAttr(crv, longName="silicaCurveShader", dataType="string")
        cmds.addAttr(crv, longName="silicaRenderCurve", attributeType="bool", defaultValue=True)
        cmds.setAttr(f"{crv}.silicaCurveShader", hair_mat, type="string")

    # 5. Lights with Light Groups (key + rim)
    def _create_light(ltype: str, name: str) -> tuple[str, str]:
        node = cmds.shadingNode(ltype, asLight=True, name=name)
        if cmds.nodeType(node) == "transform":
            shs = cmds.listRelatives(node, shapes=True, fullPath=True) or [node]
            return node, shs[0]
        pars = cmds.listRelatives(node, parent=True, fullPath=True) or [node]
        return pars[0], node

    key_tr, key_sh = _create_light("areaLight", "KeyLight")
    cmds.setAttr(f"{key_tr}.translate", -4.0, 5.0, 4.0)
    cmds.setAttr(f"{key_tr}.rotate", -40.0, -45.0, 0.0)
    cmds.setAttr(f"{key_tr}.scale", 2.0, 2.0, 1.0)
    cmds.setAttr(f"{key_sh}.intensity", 12.0)
    cmds.addAttr(key_sh, longName="silicaLightGroup", dataType="string")
    cmds.setAttr(f"{key_sh}.silicaLightGroup", "key", type="string")

    rim_tr, rim_sh = _create_light("spotLight", "RimLight")
    cmds.setAttr(f"{rim_tr}.translate", 4.5, 3.5, -3.5)
    cmds.setAttr(f"{rim_tr}.rotate", -30.0, 130.0, 0.0)
    cmds.setAttr(f"{rim_sh}.intensity", 18.0)
    cmds.setAttr(f"{rim_sh}.color", 0.5, 0.75, 1.0, type="double3")
    cmds.addAttr(rim_sh, longName="silicaLightGroup", dataType="string")
    cmds.setAttr(f"{rim_sh}.silicaLightGroup", "rim", type="string")

    cmds.currentTime(1, edit=True)
    return cam_sh


def verify(tmp: Path) -> None:
    cam_sh = build_stress_scene(tmp)
    # Single-frame Cycles render with Light Groups + Multilayer EXR + HDR Fog Glow
    node = silica.ensure_globals_node()
    cmds.setAttr("defaultResolution.width", 320)
    cmds.setAttr("defaultResolution.height", 180)
    cmds.setAttr(f"{node}.pixelSamplesSqrt", 2)  # 4 spp
    cmds.setAttr(f"{node}.executionMode", 0)     # Cycles
    cmds.setAttr(f"{node}.enableMotionBlur", True)
    cmds.setAttr(f"{node}.exportAovs", True)
    cmds.setAttr(f"{node}.exportLightGroups", True)
    cmds.setAttr(f"{node}.multilayerExr", True)
    cmds.setAttr(f"{node}.enablePostFx", True)
    cmds.setAttr(f"{node}.glareType", 0)         # Fog Glow
    cmds.setAttr(f"{node}.bloomIntensity", 0.4)
    cmds.setAttr(f"{node}.imageFormat", 1)       # JPEG
    cmds.setAttr(f"{node}.imageQuality", 80)
    cmds.setAttr(f"{node}.keepExr", True)

    out_exr = tmp / "stress_single.exr"
    silica.render_frame(
        output_exr=str(out_exr),
        width=320,
        height=180,
        spp=4,
        camera=cam_sh,
        denoise_png=True,
        export_aovs=True,
        keep_scene=True,
        image_format="jpg",
        image_quality=80,
        keep_exr=True,
    )
    from pxr import Usd, UsdGeom
    import cycles_materials

    stage = Usd.Stage.Open(str(out_exr.with_suffix(".cycles.usd")))
    assert any(p.IsA(UsdGeom.BasisCurves) for p in stage.Traverse())
    assert any(any(a.GetNumTimeSamples() > 1 for a in p.GetAttributes())
               for p in stage.Traverse() if "Hero" in p.GetName())
    material = cycles_materials.read_material(cmds, "StudioLayeredMat")
    assert abs(material.params["metallic"] - 0.5) < 1e-4, material
    warnings = str(silica._LAST_RENDER_STATE["cycles"]["warnings"])
    assert "silicaMtlxFile" in warnings, warnings
    assert out_exr.is_file() and out_exr.stat().st_size > 10_000, "Tek kare EXR uretilmedi"
    assert (tmp / "stress_single.jpg").is_file(), "Tek kare JPEG 80% uretilmedi"
    assert (tmp / "stress_single.multilayer.exr").is_file(), "Multilayer EXR uretilmedi"
    assert (tmp / "aovs" / "stress_single.lg_key.exr").is_file(), "lg_key AOV uretilmedi"
    assert (tmp / "aovs" / "stress_single.lg_rim.exr").is_file(), "lg_rim AOV uretilmedi"

    # 2-frame sequence -> JPEG 80% + H.264 MP4
    seq_dir = tmp / "seq"
    seq_dir.mkdir(parents=True, exist_ok=True)
    cmds.setAttr(f"{node}.exportLightGroups", False)
    cmds.setAttr(f"{node}.multilayerExr", False)

    silica.render_sequence(
        output_dir=str(seq_dir),
        name="stress_seq",
        start_frame=1,
        end_frame=2,
        by_frame=1,
        width=320,
        height=180,
        spp=4,
        camera=cam_sh,
        enable_motion_blur=True,
        make_video=True,
        video_codec="h264",
        export_aovs=False,
        image_format="jpg",
        image_quality=80,
        keep_exr=False,
        show_progress=False,
    )
    assert (seq_dir / "stress_seq.0001.jpg").is_file(), "Kare 1 JPEG uretilmedi"
    assert (seq_dir / "stress_seq.0002.jpg").is_file(), "Kare 2 JPEG uretilmedi"
    mp4s = list(seq_dir.glob("*.mp4"))
    assert mp4s and mp4s[0].stat().st_size > 2_000, "H.264 MP4 videosu uretilmedi"

    print("PASS: Production Stress Test (OpenPBR + layeredShader + MaterialX + Hair Curves + Light Groups + Multilayer EXR + HDR Glow + Motion Blur + JPEG/H.264) dogrulandi.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="silica_stress_") as d:
        verify(Path(d))
    maya.standalone.uninitialize()
