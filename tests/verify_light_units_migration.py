"""Light units migration (mayapy): scenes saved before lights got Arnold's meaning keep their look.

The old exporter wrote MoonRay lights with apply_scene_scale (scene_scale 0.01 and pi) and extra
factors; the new one follows Arnold. silica_maya._migrate_light_units adds
arnold_lights.LEGACY_EXPOSURE once to the lights of a scene whose settings node predates the
change, so the exported radiance equals the old one. Checked here without and with MtoA (custom
"exposure" attribute vs aiExposure), for new scenes (untouched) and for repeated calls.

Version 3 does the same for mesh lights (silicaLightExposure, on the transform or the shape,
added when missing) in scenes saved before it, including version-2 scenes whose Maya lights are
already migrated. It also keeps the fallback sky in old scenes lit only by mesh lights: the old
exporter added it because it did not count mesh lights as lights; new scenes do not get it.

  mayapy tests/verify_light_units_migration.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]


def _shape(cmds, node):
    return node if cmds.objectType(node, isAType="light") else (cmds.listRelatives(node, shapes=True) or [node])[0]


def _exposure(cmds, shape):
    total = 0.0
    for attr in ("aiExposure", "exposure"):
        if cmds.attributeQuery(attr, node=shape, exists=True):
            total += float(cmds.getAttr(f"{shape}.{attr}"))
    return total


IES = """IESNA:LM-63-2002
TILT=NONE
1 1000 1 3 1 1 2 0.1 0.1 0.0
1.0 1.0 100
0 45 90
0
1000 800 0
"""


def _old_scene_lights(cmds, root: Path):
    ies = root / "profile.ies"
    ies.write_text(IES)
    lights = {
        "area": _shape(cmds, cmds.shadingNode("areaLight", asLight=True, name="OldArea")),
        "area_quad": _shape(cmds, cmds.shadingNode("areaLight", asLight=True, name="OldAreaQuad")),
        "point": _shape(cmds, cmds.pointLight(name="OldPoint", intensity=2.0)),
        "point_ies": _shape(cmds, cmds.pointLight(name="OldPointIes", intensity=2.0)),
        "point_ies_missing": _shape(cmds, cmds.pointLight(name="OldPointIesMissing", intensity=2.0)),
        "spot": _shape(cmds, cmds.spotLight(name="OldSpot", intensity=3.0)),
        "sun": _shape(cmds, cmds.directionalLight(name="OldSun", intensity=1.5)),
        "portal": _shape(cmds, cmds.shadingNode("areaLight", asLight=True, name="OldPortal")),
        "ambient": _shape(cmds, cmds.ambientLight(name="OldAmbient", intensity=0.5)),
    }
    cmds.setAttr(f"{lights['area']}.intensity", 5.0)
    cmds.setAttr(f"{lights['area_quad']}.decayRate", 2)
    for key, path in (("point_ies", str(ies)), ("point_ies_missing", str(root / "missing.ies"))):
        cmds.addAttr(lights[key], longName="silicaIesProfile", dataType="string")
        cmds.setAttr(f"{lights[key]}.silicaIesProfile", path, type="string")
    cmds.addAttr(lights["portal"], longName="silicaLightShape", dataType="string")
    cmds.setAttr(f"{lights['portal']}.silicaLightShape", "portal", type="string")
    return lights


def _old_mesh_lights(cmds):
    """Mesh lights as the plugin wrote them before version 3 (no silicaLightNormalize)."""
    def plane(name):
        node = cmds.polyPlane(name=name, width=2, height=2, subdivisionsX=1, subdivisionsY=1)[0]
        cmds.rotate(180, 0, 0, node)
        cmds.move(0, 3, 0, node)
        return node, cmds.listRelatives(node, shapes=True, fullPath=True)[0]

    def add(node, **values):
        for attr, value in values.items():
            cmds.addAttr(node, longName=attr, attributeType="bool" if isinstance(value, bool) else "double")
            cmds.setAttr(f"{node}.{attr}", value)

    on_transform, _ = plane("OldMeshTr")  # make_selected_mesh_light: attributes on the transform
    add(on_transform, silicaMeshLight=True, silicaLightIntensity=2.0, silicaLightExposure=0.5)
    _, on_shape = plane("OldMeshShape")  # no exposure attribute yet
    add(on_shape, silicaMeshLight=True, silicaLightIntensity=0.01)
    _, off = plane("OldMeshOff")  # the Attribute Editor adds these to every mesh it shows
    add(off, silicaMeshLight=False, silicaLightIntensity=2.0, silicaLightExposure=0.0)
    return {"mesh_tr": on_transform, "mesh_shape": on_shape, "mesh_off": off}


def check_mesh_lights(cmds, silica, root: Path, label: str) -> None:
    from arnold_lights import LEGACY_EXPOSURE
    import cycles_render
    from pxr import Usd, UsdShade

    legacy = LEGACY_EXPOSURE["meshLight"]
    cam = None

    def export(name):
        nonlocal cam
        cam = cam if cam and cmds.objExists(cam) else cmds.camera(name="Cam")[0]
        usd = root / f"{label}-{name}.usda"
        cycles_render.export_stage(cmds, usd, width=32, height=32, spp=1, camera=cam)
        return Usd.Stage.Open(str(usd))

    def strength(stage, name):
        mesh = stage.GetPrimAtPath(f"/{name}")
        material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
        return stage.GetPrimAtPath(f"{material.GetPath()}/Emission").GetAttribute("inputs:strength").Get()

    # A version-2 scene: its Maya lights are migrated already, only the mesh lights change.
    cmds.file(new=True, force=True)
    node = cmds.createNode("script", name=silica.GLOBALS_NODE)
    cmds.addAttr(node, longName="lightUnitsVersion", attributeType="long", defaultValue=2)
    area = _shape(cmds, cmds.shadingNode("areaLight", asLight=True, name="MigratedArea"))
    meshes = _old_mesh_lights(cmds)
    silica.ensure_globals_node()
    assert cmds.getAttr(f"{silica.GLOBALS_NODE}.lightUnitsVersion") == 3
    assert _exposure(cmds, area) == 0.0, f"{label}: a version-2 scene's area light was changed again"
    expected = {"mesh_tr": 0.5 + legacy, "mesh_shape": legacy, "mesh_off": legacy}
    for key, stops in expected.items():
        got = cmds.getAttr(f"{meshes[key]}.silicaLightExposure")
        assert abs(got - stops) < 1e-9, f"{label}: {key} exposure {got} != {stops}"
    silica.ensure_globals_node()  # a second call must not add again
    assert abs(cmds.getAttr(f"{meshes['mesh_tr']}.silicaLightExposure") - expected["mesh_tr"]) < 1e-9

    # The exported mesh light carries the old radiance: old = I * 2^E / (pi * A * 0.01^2), A = 4.
    new_radiance = strength(export("v2"), "OldMeshTr")
    old_radiance = 2.0 * 2.0 ** 0.5 / (math.pi * 4.0 * 0.01 ** 2)
    assert abs(new_radiance / old_radiance - 1.0) < 1e-4, f"{label}: mesh radiance {new_radiance} != old {old_radiance}"

    # Fallback sky: an old scene lit only by mesh lights keeps it, a new one does not get it, a
    # scene without any light still does.
    cmds.file(new=True, force=True)
    cmds.createNode("script", name=silica.GLOBALS_NODE)
    meshes = _old_mesh_lights(cmds)
    # A mesh light converted in an old scene before anything touched the settings node: the
    # migration runs first, so the new light is not migrated on top of its new default.
    added = cmds.polyPlane(name="AddedPanel")[0]
    cmds.select(added)
    silica.make_selected_mesh_light()
    assert abs(cmds.getAttr(f"{added}.silicaLightExposure") - legacy) < 1e-9, f"{label}: new mesh light migrated"
    assert abs(cmds.getAttr(f"{meshes['mesh_shape']}.silicaLightExposure") - legacy) < 1e-9
    cmds.delete(added)
    silica.ensure_globals_node()
    assert cmds.getAttr(f"{silica.GLOBALS_NODE}.fallbackIgnoresMeshLights"), f"{label}: fallback flag not set"
    assert not export("old-mesh-only").GetPrimAtPath("/SilicaMeshLights/NoFallbackSky")
    cmds.file(new=True, force=True)
    silica.ensure_globals_node()
    assert not export("no-lights").GetPrimAtPath("/SilicaMeshLights/NoFallbackSky")
    panel = cmds.polyPlane(name="NewPanel", width=2, height=2)[0]
    cmds.select(panel)
    silica.make_selected_mesh_light(intensity=3.0, exposure=1.0, normalize=False)
    stage = export("new-mesh-only")
    assert stage.GetPrimAtPath("/SilicaMeshLights/NoFallbackSky")
    assert not cmds.attributeQuery("fallbackIgnoresMeshLights", node=silica.GLOBALS_NODE, exists=True)
    assert abs(strength(stage, "NewPanel") - 6.0) < 1e-6

    print(f"PASS {label}: mesh lights {', '.join(f'{k}={v:.3f}' for k, v in expected.items())}, "
          f"old radiance kept, fallback sky only in old mesh-lit scenes")


def check(cmds, silica, root: Path, label: str) -> None:
    import arnold_lights

    legacy = arnold_lights.LEGACY_EXPOSURE
    # A new scene: lights created after the settings node are not touched.
    cmds.file(new=True, force=True)
    silica.ensure_globals_node()
    fresh = _shape(cmds, cmds.shadingNode("areaLight", asLight=True, name="NewArea"))
    silica.ensure_globals_node()
    assert _exposure(cmds, fresh) == 0.0, f"{label}: a new scene's light was changed"
    assert cmds.getAttr(f"{silica.GLOBALS_NODE}.lightUnitsVersion") == 3

    # An old scene: settings node without lightUnitsVersion, lights authored for the old exporter.
    cmds.file(new=True, force=True)
    cmds.createNode("script", name=silica.GLOBALS_NODE)
    lights = _old_scene_lights(cmds, root)
    meshes = _old_mesh_lights(cmds)
    silica.ensure_globals_node()
    expected = {"area": legacy["areaLight"], "area_quad": legacy["areaLight_quadratic"],
                "point": legacy["pointLight"], "point_ies": legacy["spotLight"],
                "point_ies_missing": legacy["pointLight"],  # exported as a sphere when the IES file is missing
                "spot": legacy["spotLight"],
                "sun": legacy["directionalLight"], "portal": 0.0, "ambient": 0.0}
    for key, stops in expected.items():
        got = _exposure(cmds, lights[key])
        assert abs(got - stops) < 1e-5, f"{label}: {key} exposure {got} != {stops}"  # aiExposure is float32
    for key, stops in {"mesh_tr": 0.5 + legacy["meshLight"], "mesh_shape": legacy["meshLight"],
                       "mesh_off": legacy["meshLight"]}.items():
        got = cmds.getAttr(f"{meshes[key]}.silicaLightExposure")
        assert abs(got - stops) < 1e-9, f"{label}: {key} exposure {got} != {stops}"
    silica.ensure_globals_node()  # a second call must not add again
    assert abs(_exposure(cmds, lights["area"]) - legacy["areaLight"]) < 1e-5, f"{label}: applied twice"
    assert abs(cmds.getAttr(f"{meshes['mesh_shape']}.silicaLightExposure") - legacy["meshLight"]) < 1e-9

    # The exported area light now carries exactly the old radiance: old = 0.25 * I * 1e4 / (pi * A).
    cam = cmds.camera(name="Cam")[0]
    import cycles_render
    from pxr import Usd, UsdLux

    usd = root / f"{label}.usda"
    report = cycles_render.export_stage(cmds, usd, width=32, height=32, spp=1, camera=cam)
    stage = Usd.Stage.Open(str(usd))
    entry = next(light for light in report["lights"] if light["shape"] == lights["area"]
                 or light["shape"].endswith("|" + lights["area"]))
    light = UsdLux.LightAPI(stage.GetPrimAtPath(entry["prim"]))
    assert light.GetNormalizeAttr().Get()
    new_flux = light.GetIntensityAttr().Get() * 2.0 ** light.GetExposureAttr().Get()
    old_flux = 0.25 * 5.0 * 1e4 / math.pi
    assert abs(new_flux / old_flux - 1.0) < 1e-4, f"{label}: area radiance {new_flux} != old {old_flux}"
    print(f"PASS {label}: new scene untouched, old scene exposures {', '.join(f'{k}={v:.3f}' for k, v in expected.items())}")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-light-units-") as tmp:
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds
            import silica_maya as silica

            check(cmds, silica, Path(tmp), "without MtoA")
            check_mesh_lights(cmds, silica, Path(tmp), "without MtoA")
            cmds.loadPlugin("mtoa", quiet=True)
            check(cmds, silica, Path(tmp), "with MtoA")
            check_mesh_lights(cmds, silica, Path(tmp), "with MtoA")
        finally:
            maya.standalone.uninitialize()
