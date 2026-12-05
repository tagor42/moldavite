"""The Cycles live viewport's wiring in mayapy, without a GUI (run-all-tests.zsh).

- install-maya-module.zsh into a temporary MAYA_APP_DIR: a mayapy started with it (and no other
  Hydra path) lists HdCyclesPlugin in MayaHydra, with CYCLES_DEVICE=METAL;
- silica_viewport.push_cycles_settings puts the Render Settings on MayaHydra's render globals with
  the final-frame driver's rule (cycles_viewport_settings);
- the mayaUsdPlugInfo.json version check: a copy declaring another USD version is not loaded;
- silica_viewport.scene_facts / notes_for name what this scene's viewport shows differently
  (Moldavite's own light exposure, spots, glass, mesh lights, render stats, holdouts);
- the scene index library (hydra/silica_scene_index.cpp, viewport V2) loads and takes light and
  material overrides through its C functions (silica_viewport_overrides); a material whose values
  change is updated in place, one whose network changes is authored again; a displaced copy's
  primvars have the types hdCycles reads.

The GUI part (the toggle in a panel, the viewport against the final frame, edit latency) is
tests/run-cycles-viewport-gui.zsh. Skips (exit 0) when the Cycles build has no hdCycles.

  mayapy tests/verify_cycles_viewport_registration.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))

CHILD = r'''
import json, os, sys
import maya.standalone
maya.standalone.initialize()
from maya import cmds
sys.path.insert(0, os.environ["SILICA_PROJECT"] + "/maya_scripts")
out = {"env": {k: os.environ.get(k) for k in ("CYCLES_DEVICE", "SILICA_CYCLES_DIR")}}
try:
    for p in ("mayaUsdPlugin", "mayaHydra"):
        if not cmds.pluginInfo(p, q=True, loaded=True):
            cmds.loadPlugin(p, quiet=True)
    out["renderers"] = list(cmds.mayaHydra(listRenderers=True) or [])
    if os.environ.get("SILICA_CHILD_PUSH") == "1" and "HdCyclesPlugin" in out["renderers"]:
        import silica_maya as silica
        import silica_viewport as vp
        g = silica.ensure_globals_node()
        cmds.setAttr(g + ".pixelSamplesSqrt", 5)
        cmds.setAttr(g + ".maxDiffuseDepth", 3)
        cmds.setAttr(g + ".enableReflections", False)
        cfg = silica.read_render_settings()
        out["expected"] = {vp.setting_attr(k): v for k, v in vp.cycles_viewport_settings(cfg).items()}
        out["changed"] = vp.push_cycles_settings(cfg)
        out["values"] = {a: cmds.getAttr("defaultRenderGlobals." + a) for a in out["expected"]}
        out["again"] = vp.push_cycles_settings(cfg)
        out["undo_queue"] = cmds.undoInfo(q=True, printQueue=True)
    if os.environ.get("SILICA_CHILD_NOTES") == "1":
        import arnold_lights
        import silica_viewport as vp
        cmds.file(new=True, force=True)
        area = cmds.shadingNode("areaLight", asLight=True, name="KeyLight")
        area = (cmds.listRelatives(area, shapes=True) or [area])[0] if cmds.nodeType(area) == "transform" else area
        out["exposure_attr"] = arnold_lights.set_light_exposure(cmds, area, 2.5)
        spot = cmds.spotLight(name="SpotA")
        glass = cmds.shadingNode("openPBRSurface", asShader=True, name="GlassMtl")
        cmds.setAttr(glass + ".transmissionWeight", 1.0)
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="GlassSG")
        cmds.connectAttr(glass + ".outColor", sg + ".surfaceShader")
        ball = cmds.polySphere(name="GlassBall")[0]
        cmds.sets(ball, e=True, forceElement=sg)
        lamp = cmds.polyCube(name="LampBox")[0]
        cmds.addAttr(lamp, longName="silicaMeshLight", attributeType="bool", defaultValue=True)
        hidden = cmds.polyCube(name="HiddenBox")[0]
        cmds.setAttr(cmds.listRelatives(hidden, shapes=True)[0] + ".primaryVisibility", False)
        out["facts"] = vp.scene_facts()
        out["notes"] = vp.notes_for(out["facts"])
    if os.environ.get("SILICA_CHILD_LIBRARY") == "1":
        # The scene index library's C functions as silica_viewport_overrides uses them.
        import cycles_materials
        import silica_viewport_overrides as ov
        lib = ov.library()
        assert lib is not None, ov._STATE["lib_error"]
        assert lib.silica_hd_api_version() == ov.API_VERSION
        spot = "/MayaHydraViewportRenderer/sprims/Spot/SpotShape"
        override = ov.light_override("spotLight", {"intensity": 5.0, "coneAngle": 40, "penumbraAngle": 5, "exposure": 2.0})
        assert ov.push({spot: override})["set"] == [spot]
        assert lib.silica_hd_count(0) == 1
        assert lib.silica_hd_set_light(b"/x", b"{not json") == -1
        assert lib.silica_hd_set_light(b"", b"{}") == -1
        assert ov.push({})["removed"] == [spot] and lib.silica_hd_count(0) == 0
        cam = "/MayaHydraViewportRenderer/sprims/cam1/camShape1"
        lens = ov.camera_override(35.0, (-0.5, 0.5, -0.3, 0.3), 1.4, 8.0, True)
        assert ov.push({cam: lens}, kind="camera")["set"] == [cam]
        assert lib.silica_hd_count(3) == 1 and lib.silica_hd_count(0) == 0
        assert lib.silica_hd_set_camera(b"/x", b"[1]") == -1
        assert ov.push({}, kind="camera")["removed"] == [cam] and lib.silica_hd_count(3) == 0
        assert lib.silica_hd_describe(b"/", 0, None, 0) == -1 and ov.describe("/") == ""  # no live viewport
        # The redraw on each new Cycles image: the switch and the counters (no image is rendered
        # here; the hook state depends on whether hdCycles and OpenMayaUI are loaded).
        stats = ov.redraw_stats()
        assert set(stats) == {"images", "refreshes", "state", "enabled"} and stats["images"] == 0, stats
        got = lib.silica_hd_set_redraw(0)
        assert got in (0, -1, -2) and ov.redraw_stats()["enabled"] == 0, (got, ov.redraw_stats())
        assert lib.silica_hd_set_redraw(1) == got and ov.redraw_stats()["enabled"] == 1
        # Maya's refresh as the redraw calls it (MStatus by value through the right declaration; a
        # void one crashed Maya with SIGBUS): batch Maya has no view, any status but no crash.
        refreshed = lib.silica_hd_redraw_now()
        assert refreshed == -1 or 0 <= refreshed <= 8, refreshed
        out["redraw"] = {**ov.redraw_stats(), "redraw_now": refreshed}
        # Moldavite's own prims (curves) on the shared stage: the library counts the /SilicaViewport
        # subtree once the stage scene index has read the changes.
        from pxr import UsdGeom
        import cycles_render
        stage = ov._material_stage()
        UsdGeom.Scope.Define(stage, ov.SILICA_ROOT)
        UsdGeom.Scope.Define(stage, f"{ov.SILICA_ROOT}/curves")
        strand = stage.DefinePrim(ov.curve_prim_path("|Strand0|curveShape1"), "BasisCurves")
        cycles_render.author_basis_curves(strand, [(0, 0, 0), (0, 1, 0), (0, 2, 0.1)], [0.08, 0.05, 0.02])
        assert lib.silica_hd_apply_stage() == 0 and lib.silica_hd_count(4) == 3, lib.silica_hd_count(4)
        stage.RemovePrim(ov.SILICA_ROOT)
        assert lib.silica_hd_apply_stage() == 0 and lib.silica_hd_count(4) == 0
        # Objects: Moldavite's flags (and a mesh light's material) over a shape's render items.
        probe = ov.hydra_rprim_path("|Probe|ProbeShape")
        flags = {"primvars": {"cycles:visibility:camera": False, "cycles:is_holdout": True}, "material": ""}
        assert ov.push({probe: flags}, kind="object")["set"] == [probe] and lib.silica_hd_count(5) == 1
        assert lib.silica_hd_set_object(b"/x", b"[]") == -1 and lib.silica_hd_set_object(b"", b"{}") == -1
        assert ov.push({}, kind="object")["removed"] == [probe] and lib.silica_hd_count(5) == 0
        # A mesh light's parents are watched (hidden through a group, it stops lighting).
        from maya import cmds
        import silica_maya
        lamp = cmds.polyPlane(name="Lamp")[0]
        cmds.select(lamp)
        silica_maya.make_selected_mesh_light(intensity=2.0, exposure=0.0)
        cmds.select(clear=True)
        cmds.group(lamp, name="LampGroup")
        specs, _warnings, _counts = cycles_render.mesh_light_specs(cmds)
        ov._watch_objects(specs)
        parents = [k for k in ov._STATE["object_callbacks"] if str(k).startswith("parent:")]
        assert len(parents) >= 2, parents  # LampGroup and Lamp
        ov.stop()
        assert not ov._STATE["object_callbacks"]
        glass = cycles_materials.CyclesMaterial(params={"base_color": (1.0, 1.0, 1.0), "transmission_weight": 1.0})
        path = ov.hydra_material_path("GlassMtlSG")
        assert ov.push_materials({path: glass}, full=True)["set"] == [path]
        assert lib.silica_hd_count(2) == 1
        from pxr import UsdShade
        stage = ov._material_stage()
        names = [c.GetName() for c in stage.GetPrimAtPath(path).GetChildren()]
        assert "CyclesPrincipled" in names, names
        assert UsdShade.Material(stage.GetPrimAtPath(path)).GetSurfaceOutput("cycles").HasConnectedSource()
        assert ov.push_materials({path: glass}, full=True) == {"set": [], "removed": []}
        # A value change is set in place (the prim is not authored again: a held spec stays valid);
        # a new node (a texture) changes the network's structure: authored again.
        spec = stage.GetRootLayer().GetPrimAtPath(path + "/CyclesPrincipled")
        tinted = cycles_materials.CyclesMaterial(params={"base_color": (0.2, 0.9, 0.3), "transmission_weight": 1.0})
        assert ov.update_material_in_place(stage, path, tinted)
        assert ov.push_materials({path: tinted}, full=True)["set"] == [path]
        assert not spec.expired
        value = UsdShade.Shader(stage.GetPrimAtPath(path + "/CyclesPrincipled")).GetInput("base_color").Get()
        assert tuple(round(v, 3) for v in value) == (0.2, 0.9, 0.3), value
        textured = cycles_materials.CyclesMaterial(params={"transmission_weight": 1.0}, textures={
            "base_color": cycles_materials.TextureInput("/tmp/silica-missing.png")})
        assert not ov.update_material_in_place(stage, path, textured)  # structure: left as it was
        assert UsdShade.Shader(stage.GetPrimAtPath(path + "/CyclesPrincipled")).GetInput("base_color").Get() is not None
        assert ov.push_materials({path: textured}, full=True)["set"] == [path]
        assert stage.GetPrimAtPath(path + "/Tex_base_color")
        # A displaced copy's primvars: flags as bools, per-mesh values as one-element float arrays.
        from pxr import UsdGeom
        copy = UsdGeom.Mesh.Define(stage, "/SilicaViewport/displaced/meshes/Probe").GetPrim()
        ov._set_copy_primvars(copy, {"cycles:visibility:shadow": False, cycles_render.DISP_HEIGHT_PRIMVAR: 2.5})
        api = UsdGeom.PrimvarsAPI(copy)
        assert api.GetPrimvar("cycles:visibility:shadow").Get() is False
        assert list(api.GetPrimvar(cycles_render.DISP_HEIGHT_PRIMVAR).Get()) == [2.5]
        ov._set_copy_primvars(copy, {})
        assert not api.GetPrimvar("cycles:visibility:shadow") and not api.GetPrimvar(cycles_render.DISP_HEIGHT_PRIMVAR)
        stage.RemovePrim("/SilicaViewport")
        assert lib.silica_hd_update_materials(b"[1]", b"[]") == -1
        assert lib.silica_hd_set_material_stage(987654321) == -1
        assert lib.silica_hd_set_material_stage(ov._STATE["stage_id"]) == 0
        assert ov.push_materials({}, full=True)["removed"] == [path]
        assert lib.silica_hd_count(2) == 0 and not stage.GetPrimAtPath(path)
        out["library"] = {"scene_indices": lib.silica_hd_count(1), "shaders": names}
except Exception as exc:
    import traceback
    out["error"] = traceback.format_exc()
open(os.environ["SILICA_CHILD_OUT"], "w").write(json.dumps(out, default=str))
os._exit(0)
'''


def run_child(tmp: Path, name: str, env: dict) -> dict:
    script = tmp / "child.py"
    script.write_text(CHILD)
    out = tmp / f"{name}.json"
    full = {k: v for k, v in os.environ.items() if k not in ("PXR_PLUGINPATH_NAME", "MAYA_PXR_PLUGINPATH_NAME",
                                                               "CYCLES_DEVICE", "SILICA_CYCLES_DIR")}
    full.update(env, SILICA_CHILD_OUT=str(out), SILICA_PROJECT=str(PROJECT))
    binary = "/Applications/Autodesk/maya2027/Maya.app/Contents/bin/mayapy"
    subprocess.run([binary, str(script)], env=full, capture_output=True, timeout=600)
    if not out.is_file():
        raise AssertionError(f"{name}: mayapy wrote no result")
    result = json.loads(out.read_text())
    if "error" in result:
        raise AssertionError(f"{name}: {result['error']}")
    return result


def verify() -> dict:
    import cycles_render

    install = cycles_render.find_install()
    if install is None or not (install.hydra_plugins / "hdCycles.dylib").is_file():
        print("SKIP Cycles viewport registration: no hdCycles build")
        return {}
    report = {}
    with tempfile.TemporaryDirectory(prefix="silica-viewport-") as tmp:
        tmp = Path(tmp)
        prefs = tmp / "prefs"
        subprocess.run(["zsh", str(PROJECT / "install-maya-module.zsh")], check=True, capture_output=True,
                       env={**os.environ, "MAYA_APP_DIR": str(prefs), "SILICA_CYCLES_DIR": str(install.root)})
        module = (prefs / "2027" / "modules" / "Moldavite.mod").read_text()
        assert f"MAYA_PXR_PLUGINPATH_NAME += {install.hydra_plugins.resolve()}" in module, module

        # 1. The module alone makes MayaHydra list hdCycles, on the GPU, and settings reach it.
        result = run_child(tmp, "module", {"MAYA_APP_DIR": str(prefs), "SILICA_CHILD_PUSH": "1"})
        assert "HdCyclesPlugin" in result["renderers"], result["renderers"]
        assert all("moonray" not in name.lower() for name in result["renderers"]), result["renderers"]

        assert result["env"]["CYCLES_DEVICE"] == "METAL", result["env"]
        expected = result["expected"]
        for attr, value in expected.items():  # float attributes are stored as float32
            got = result["values"][attr]
            ok = abs(float(got) - value) <= 1e-6 * max(1.0, abs(value)) if isinstance(value, float) else got == value
            assert ok, (attr, got, value)
        samples = "HdCyclesPlugin__cycles_mtohns_samples"
        assert expected[samples] == 25 and result["changed"][samples] == 25, result["changed"]
        glossy = "HdCyclesPlugin__cycles_mtohns_integrator_mtohns_max_glossy_bounce"
        assert expected[glossy] == 0, expected  # reflections off, as the final-frame driver
        assert result["again"] == {}, result["again"]  # nothing changed, nothing pushed
        report["module"] = {"renderers": result["renderers"], "pushed": len(result["changed"])}

        # 2. The version check: the same hydra folder declared for another USD is not loaded.
        guard = tmp / "guard"
        guard.mkdir()
        (guard / "mayaUsdPlugInfo.json").write_text(json.dumps({"MayaUsdIncludes": [{
            "PlugPath": str(install.hydra_plugins), "VersionCheck": {"Python": "3", "USD": "0.99.0"}}]}))
        result = run_child(tmp, "guard", {"MAYA_APP_DIR": str(tmp / "empty-prefs"),
                                           "MAYA_PXR_PLUGINPATH_NAME": str(guard)})
        assert "HdCyclesPlugin" not in result["renderers"], result["renderers"]
        report["version_guard"] = {"renderers": result["renderers"]}

        # 3. The scene index library (viewport V2): light and material overrides through its C functions.
        if (install.hydra_plugins / "silicaSceneIndex.dylib").is_file():
            result = run_child(tmp, "library", {"MAYA_APP_DIR": str(prefs), "SILICA_CHILD_LIBRARY": "1"})
            report["scene_index"] = result["library"]
        else:
            print("SKIP scene index library: not built (hydra/build-silica-hydra.zsh)")

        # 4. Scene notes: what this scene's viewport shows differently, by name.
        result = run_child(tmp, "notes", {"MAYA_APP_DIR": str(prefs), "SILICA_CHILD_NOTES": "1"})
        notes = "\n".join(result["notes"])
        assert result["exposure_attr"] == "exposure", result["exposure_attr"]  # no MtoA: Moldavite's own attribute
        for name in ("KeyLight", "+2.5", "SpotA", "GlassMtl (transmission)", "LampBox", "HiddenBox"):
            assert name in notes, (name, result["notes"])
        report["notes"] = result["notes"]
    return report


if __name__ == "__main__":
    found = verify()
    if found:
        print("PASS Cycles viewport registration", json.dumps(found))
