"""MtoA's aiMeshLight translated to Cycles (mayapy).

MtoA's createMeshLight puts an aiMeshLight under the mesh's transform, feeds it the mesh's outMesh
and hides the mesh (showOriginalMesh drives its visibility). Arnold then renders a mesh_light with
the light's world matrix around the mesh's object-space points. The brightness is calibrated
against Arnold renders in tests/calibrate_cycles_lights.py ("aimesh" cases); this test checks the
scene translation quickly, without Arnold:

- Cycles: an emitter mesh prim with the light's world matrix and an emission material of strength
  intensity * 2^exposure / world area, the light group primvar and no grey fallback sky.
- The Light Manager lists the light.

  mayapy tests/verify_ai_mesh_light.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]


def _scene(cmds):
    import mtoa.utils

    cmds.file(new=True, force=True)
    cmds.polyPlane(name="Ground", width=20, height=20, subdivisionsX=1, subdivisionsY=1)
    panel = cmds.polyPlane(name="Panel", width=2, height=2, subdivisionsX=1, subdivisionsY=1)[0]
    cmds.select(panel)
    mtoa.utils.createMeshLight()
    shape = cmds.ls(type="aiMeshLight", long=True)[0]
    light = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
    # The mesh's transform places both; the light transform under it is moved on its own.
    cmds.move(0, 3, 0, panel)
    cmds.rotate(180, 0, 0, panel)
    cmds.scale(2, 1, 1, panel)
    cmds.setAttr(f"{light}.translate", 0.5, 0, 0)
    cmds.setAttr(f"{light}.scale", 1, 1, 1.5)
    cmds.setAttr(f"{shape}.intensity", 6.0)
    cmds.setAttr(f"{shape}.aiExposure", 1.0)
    cmds.setAttr(f"{shape}.color", 1.0, 0.5, 0.25, type="double3")
    cmds.setAttr(f"{shape}.aiAov", "panel", type="string")
    cam = cmds.camera(name="Cam")[0]
    cmds.move(0, 12, 0, cam)
    cmds.rotate(-90, 0, 0, cam)
    return shape, light, cam


def check_cycles(cmds, root: Path) -> None:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade

    import cycles_render
    import silica_light_manager
    import silica_maya as silica

    shape, light, cam = _scene(cmds)
    usd = root / "aimesh.usda"
    report = cycles_render.export_stage(cmds, usd, camera=cam, width=32, height=32, spp=4)
    stage = Usd.Stage.Open(str(usd))
    emitter = stage.GetPrimAtPath("/SilicaMeshLights/light_Panel")
    assert emitter and emitter.IsA(UsdGeom.Mesh), [str(p.GetPath()) for p in stage.Traverse()]
    mesh = UsdGeom.Mesh(emitter)
    assert len(mesh.GetPointsAttr().Get()) == 4 and mesh.GetSubdivisionSchemeAttr().Get() == "none"
    import maya.api.OpenMaya as om2

    selection = om2.MSelectionList()
    selection.add(shape)
    world = selection.getDagPath(0).inclusiveMatrix()
    got = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    assert Gf.IsClose(got, Gf.Matrix4d(*[[world[4 * r + c] for c in range(4)] for r in range(4)]), 1e-5), got
    # World area: 2x2 plane, x2 by the mesh's transform, x1.5 by the light's: 12.
    material = UsdShade.MaterialBindingAPI(emitter).ComputeBoundMaterial()[0]
    strength = stage.GetPrimAtPath(f"{material.GetPath()}/Emission").GetAttribute("inputs:strength").Get()
    color = stage.GetPrimAtPath(f"{material.GetPath()}/Emission").GetAttribute("inputs:color").Get()
    assert abs(strength - 6.0 * 2.0 / 12.0) < 1e-5, strength
    assert Gf.IsClose(color, Gf.Vec3f(1.0, 0.5, 0.25), 1e-6), color
    group = UsdGeom.PrimvarsAPI(emitter).GetPrimvar("cycles:lightgroup").Get()
    assert group == "panel" and "panel" in report["light_groups"], (group, report["light_groups"])
    assert stage.GetPrimAtPath("/SilicaMeshLights/NoFallbackSky"), "no grey hdCycles sky with an aiMeshLight"
    source = UsdGeom.Imageable(stage.GetPrimAtPath("/Panel"))
    assert source.ComputeVisibility() == UsdGeom.Tokens.invisible, "the hidden source mesh stays hidden"
    print("PASS cycles: emitter prim at the light's world matrix, strength I * 2^E / 12, aiAov group, no grey sky")

    cmds.setAttr(f"{shape}.showOriginalMesh", True)
    cycles_render.export_stage(cmds, usd, camera=cam, width=32, height=32, spp=4)
    stage = Usd.Stage.Open(str(usd))
    assert UsdGeom.Imageable(stage.GetPrimAtPath("/Panel")).ComputeVisibility() == UsdGeom.Tokens.inherited
    assert stage.GetPrimAtPath("/SilicaMeshLights/light_Panel"), "the light emits when the mesh is shown"
    print("PASS cycles: showOriginalMesh renders the source mesh as well")

    # The duplicate emitter follows the light's own transform and visibility.
    cmds.setKeyframe(light, attribute="translateX", time=0, value=-0.5)
    cmds.setKeyframe(light, attribute="translateX", time=2, value=1.5)
    cmds.keyTangent(light, attribute="translateX", inTangentType="linear", outTangentType="linear")
    cmds.currentTime(1, edit=True)
    offset, shutter = cycles_render.motion_window({**silica.read_render_settings(), "enable_motion_blur": True})
    cycles_render.export_stage(cmds, usd, camera=cam, width=32, height=32, spp=4,
                               shutter=shutter, shutter_offset=offset)
    stage = Usd.Stage.Open(str(usd))
    animated = UsdGeom.Mesh(stage.GetPrimAtPath("/SilicaMeshLights/light_Panel"))
    start, end = 1 + offset, 1 + offset + shutter
    assert animated.ComputeLocalToWorldTransform(start) != animated.ComputeLocalToWorldTransform(end)
    cmds.setAttr(f"{light}.visibility", False)
    cycles_render.export_stage(cmds, usd, camera=cam, width=32, height=32, spp=4)
    stage = Usd.Stage.Open(str(usd))
    assert not stage.GetPrimAtPath("/SilicaMeshLights/light_Panel")
    assert not stage.GetPrimAtPath("/SilicaMeshLights/NoFallbackSky")
    cmds.setAttr(f"{light}.visibility", True)

    cmds.shadingNode("areaLight", asLight=True, name="Fill")
    cmds.lightlink(b=True, light=light, object="Ground")
    report = cycles_render.export_stage(cmds, usd, camera=cam, width=32, height=32, spp=4)
    stage = Usd.Stage.Open(str(usd))
    emitter = stage.GetPrimAtPath("/SilicaMeshLights/light_Panel")
    ground = Sdf.Path("/Ground")
    links = Usd.CollectionAPI.Get(emitter, "lightLink")
    assert links and not links.ComputeMembershipQuery().IsPathIncluded(ground)
    fill = next(entry for entry in report["lights"] if "Fill" in entry["shape"])
    assert UsdLux.LightAPI(stage.GetPrimAtPath(fill["prim"])).GetLightLinkCollectionAPI().ComputeMembershipQuery().IsPathIncluded(ground)

    items = [i for i in silica_light_manager._discover_scene_lights() if i["shape"] == shape]
    assert items and items[0]["kind"] == "MeshLight (aiMeshLight)" and items[0]["light_group"] == "panel", items
    assert abs(items[0]["exposure"] - 1.0) < 1e-6, items
    print("PASS light manager: lists the aiMeshLight with its exposure and group")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-aimesh-") as tmp:
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mtoa", quiet=True)
            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            check_cycles(cmds, Path(tmp))
        finally:
            maya.standalone.uninitialize()
