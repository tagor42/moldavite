"""Verify Cycles per-face materials on static, skinned, blurred, instanced and FBX-imported meshes.

An emissive three-face plane has one red and two green faces. Check the kept
USD against Maya's assignments, then count red and green pixels on each plane.

  mayapy tests/verify_cycles_perface_materials.py [--keep DIR]
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

# run-all-tests.zsh invokes this script through runpy.run_path.
TESTS = Path(__file__).resolve().parent
sys.path[:0] = [str(TESTS), str(TESTS.parent / "maya_scripts")]

from verify_cycles_final_frame import _openpbr, read  # noqa: E402

WIDTH, HEIGHT, SPP = 96, 64, 16
FRAME, SHUTTER = 2, 0.5
MIN_PIXELS = 40
MATERIALS = (("PerFaceRed", (1, 0, 0), "0", 1), ("PerFaceGreen", (0, 1, 0), "1:2", 2))


def fbx_round_trip(cmds, plane: str, joint: str, path: Path) -> str:
    from maya import mel

    cmds.loadPlugin("fbxmaya", quiet=True)
    filename = json.dumps(str(path), ensure_ascii=False)
    mel.eval("FBXResetExport;")
    mel.eval('FBXProperty "Export|IncludeGrp|Animation" -v true;')
    mel.eval("FBXExportSkins -v true;")
    mel.eval("FBXExportEmbeddedTextures -v false;")
    mel.eval("FBXExportTriangulate -v false;")
    cmds.select(plane, joint, replace=True)
    mel.eval(f"FBXExport -f {filename} -s;")
    assert path.is_file(), f"fbx_skinned: FBX export missing at {path}"

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    mel.eval("FBXResetImport;")
    mel.eval("FBXImportSkins -v true;")
    mel.eval(f"FBXImport -f {filename};")
    shapes = cmds.ls(type="mesh", noIntermediate=True, long=True) or []
    assert len(shapes) == 1, f"fbx_skinned: expected one imported mesh, found {shapes}"
    skin = cmds.ls(cmds.listHistory(shapes[0]) or [], type="skinCluster") or []
    assert len(skin) == 1 and cmds.skinCluster(skin[0], query=True, influence=True), (
        f"fbx_skinned {shapes[0]}: expected an imported skinCluster with a joint influence, found {skin}"
    )
    return cmds.listRelatives(shapes[0], parent=True, fullPath=True)[0]


def describe_membership(cmds, shape: str, instance: int) -> str:
    plug = f"{shape}.instObjGroups[{instance}].objectGroups"
    object_groups = {}
    for index in cmds.getAttr(plug, multiIndices=True) or []:
        element = f"{plug}[{index}]"
        object_groups[index] = {
            "shadingEngines": cmds.listConnections(
                element, source=False, destination=True, type="shadingEngine"
            ) or [],
            "groupId": cmds.listConnections(
                f"{element}.objectGroupId", source=True, destination=False, type="groupId"
            ) or [],
        }
    group_ids = cmds.listConnections(shape, source=True, destination=False, type="groupId") or []
    return f"objectGroups={object_groups}, groupId nodes={sorted(set(group_ids))}"


def fbx_materials(cmds, counts: Counter[str], label: str) -> dict[str, int]:
    expected_by_color = {color: count for _, color, _, count in MATERIALS}
    expected = {}
    for group in counts:
        shaders = cmds.listConnections(f"{group}.surfaceShader", source=True, destination=False) or []
        assert len(shaders) == 1, f"{label}: expected one imported shader for {group}, found {shaders}"
        shader = shaders[0]
        diffuse = cmds.getAttr(f"{shader}.color")[0]
        color = tuple(round(channel) for channel in diffuse)
        assert color in expected_by_color, f"{label}: unexpected diffuse color {diffuse} on {shader}"
        expected[group] = expected_by_color[color]
        # The unlit image check needs an emitting surface on each imported shading group. Moldavite renders
        # lambert like Arnold (MtoA's lambert has no emission, so incandescence is dropped), so swap in an
        # emissive openPBRSurface on the imported group: its face sets are what this case checks.
        # Same values as the other cases' emissive panels (_openpbr + emission).
        emitter = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{shader}_emitter")
        cmds.setAttr(f"{emitter}.baseColor", *color, type="double3")
        cmds.setAttr(f"{emitter}.specularRoughness", 0.5)
        cmds.setAttr(f"{emitter}.emissionColor", *color, type="double3")
        cmds.setAttr(f"{emitter}.emissionLuminance", 1.0)
        cmds.connectAttr(f"{emitter}.outColor", f"{group}.surfaceShader", force=True)
    return expected


def scene(cmds, case: str, root: Path):
    from maya.api import OpenMaya as om

    from cycles_materials import usd_name

    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    plane = cmds.polyPlane(name="PerFacePanel", width=3, height=2, sx=3, sy=1,
                           axis=(0, 0, 1), constructionHistory=False)[0]
    panels = [plane]
    if case == "instanced":
        instance = cmds.instance(plane, name="PerFacePanelInstance")[0]
        cmds.setAttr(f"{plane}.translateX", -2.3)
        cmds.setAttr(f"{instance}.translateX", 2.3)
        panels.append(instance)

    expected = {}
    for name, color, faces, count in MATERIALS:
        if case == "fbx_skinned":
            # Lambert diffuse colors are supported by the FBX material translator.
            shader = cmds.shadingNode("lambert", asShader=True, name=name)
            group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
            cmds.connectAttr(f"{shader}.outColor", f"{group}.surfaceShader")
            cmds.setAttr(f"{shader}.color", *color, type="double3")
        else:
            shader, group = _openpbr(cmds, name, color)
            cmds.setAttr(f"{shader}.emissionColor", *color, type="double3")
            cmds.setAttr(f"{shader}.emissionLuminance", 1.0)
        for panel in panels:
            shape = cmds.listRelatives(panel, shapes=True, fullPath=True)[0]
            cmds.sets(f"{shape}.f[{faces}]", edit=True, forceElement=group)
        expected[group] = count

    if case in ("skinned", "motion_blur", "fbx_skinned"):
        cmds.select(clear=True)
        joint = cmds.joint(name="PerFaceJoint")
        cmds.skinCluster(joint, plane, toSelectedBones=True)
        if case == "motion_blur":
            for frame, angle in ((1, 0), (2, 12), (3, 24)):
                cmds.setKeyframe(joint, attribute="rotateZ", time=frame, value=angle)
            cmds.keyTangent(joint, attribute="rotateZ", inTangentType="linear", outTangentType="linear")
        else:
            cmds.setAttr(f"{joint}.rotateZ", 12)
    cmds.currentTime(FRAME, edit=True)
    if case == "fbx_skinned":
        panels = [fbx_round_trip(cmds, plane, joint, root / "fbx_skinned.fbx")]
        cmds.currentTime(FRAME, edit=True)

    assignments = {}
    membership = ""
    for panel in panels:
        shape = cmds.listRelatives(panel, shapes=True, noIntermediate=True, fullPath=True)[0]
        selection = om.MSelectionList()
        selection.add(shape)
        dag = selection.getDagPath(0)
        groups, faces = om.MFnMesh(dag).getConnectedShaders(dag.instanceNumber())
        names = [om.MFnDependencyNode(group).name() for group in groups]
        counts = Counter(names[index] if index >= 0 else "unassigned" for index in faces)
        label = f"{case} {shape}"
        if case == "fbx_skinned":
            membership = f", imported membership {describe_membership(cmds, shape, dag.instanceNumber())}"
            label += membership
            assert len(counts) == len(MATERIALS) and "unassigned" not in counts, (
                f"{label}: Maya per-face assignments {dict(counts)}, expected two assigned materials"
            )
            expected = fbx_materials(cmds, counts, label)
        assert counts == expected, f"{label}: Maya per-face counts {dict(counts)}, expected {expected}"
        path = "/" + "/".join(usd_name(part) for part in panel.strip("|").split("|"))
        assignments[path] = {usd_name(name): count for name, count in counts.items()}

    camera, shape = cmds.camera(name="PerFaceCam", orthographic=True, orthographicWidth=10)
    cmds.setAttr(f"{shape}.filmFit", 1)  # Horizontal, with one instance in each image half.
    cmds.setAttr(f"{camera}.translateZ", 10)
    return camera, assignments, membership


def check_stage(usd: Path, case: str, assignments: dict, shutter_times: list[float]) -> list[str]:
    from pxr import Usd, UsdGeom, UsdShade

    assert usd.is_file(), f"{case}: kept USD missing at {usd}"
    stage = Usd.Stage.Open(str(usd))
    scope_errors = []
    for path, expected in assignments.items():
        label = f"{case} {path}"
        mesh = UsdGeom.Mesh.Get(stage, path)
        assert mesh, f"{label}: expected a mesh in {usd}"
        prim = mesh.GetPrim()
        binding = UsdShade.MaterialBindingAPI(prim)
        for purpose in ("", "full", "preview"):
            rel = binding.GetDirectBindingRel(purpose)
            targets = rel.GetTargets() if rel else []
            assert not targets, f"{label}: expected per-face bindings, found whole-mesh direct binding to {targets}"

        subsets = [UsdGeom.Subset(child) for child in prim.GetChildren() if child.IsA(UsdGeom.Subset)]
        assert len(subsets) == 2, f"{label}: expected 2 per-face GeomSubsets, found {len(subsets)}"
        # Moldavite authors the subsets itself (cycles_render: material_N, a partition when every face is
        # covered). MayaUSD's own subsets were right for these small meshes but collapsed to one whole-mesh
        # binding on a user's FBX character (24 Nov 2026), so the test checks that Moldavite's pass ran.
        names = sorted(str(s.GetPrim().GetName()) for s in subsets)
        assert all(n.startswith("material_") for n in names), f"{label}: subsets not authored by Moldavite: {names}"
        family_type = UsdGeom.Subset.GetFamilyType(mesh, "materialBind")
        assert family_type == UsdGeom.Tokens.partition, f"{label}: materialBind family type {family_type}, expected partition"

        counts, covered, misplaced = {}, [], []
        for subset in subsets:
            family = subset.GetFamilyNameAttr().Get()
            element = subset.GetElementTypeAttr().Get()
            assert (family, element) == ("materialBind", "face"), (
                f"{label} {subset.GetPath()}: invalid per-face subset with {family=}, {element=}"
            )
            material = UsdShade.MaterialBindingAPI(subset.GetPrim()).GetDirectBinding().GetMaterial()
            assert material, f"{label} {subset.GetPath()}: missing per-face material binding"
            material_path = material.GetPath()
            if str(material_path.GetParentPath()) != "/Materials":
                misplaced.append(str(material_path))
            indices = list(subset.GetIndicesAttr().Get() or [])
            counts[material_path.name] = len(indices)
            covered.extend(indices)
        assert counts == expected, f"{label}: USD per-face material counts {counts}, Maya {expected}"
        face_count = len(mesh.GetFaceVertexCountsAttr().Get() or [])
        assert sorted(covered) == list(range(face_count)), (
            f"{label}: per-face subset indices {covered} for {face_count} faces"
        )
        if misplaced:
            scope_errors.append(f"{label}: expected material scope /Materials, found bindings to {misplaced}")

        if case == "motion_blur":
            points = mesh.GetPointsAttr()
            times = points.GetTimeSamples()
            start, _, end = shutter_times
            assert times == shutter_times, f"{label}: point samples {times}, expected {shutter_times}"
            start_points = points.Get(Usd.TimeCode(start))
            end_points = points.Get(Usd.TimeCode(end))
            assert start_points != end_points, f"{label}: mesh points did not move from {start} to {end}"
    return scope_errors


def check_image(oiiotool: str, exr: Path, case: str, paths) -> dict:
    image = read(oiiotool, exr, "R,G,B")
    assert image.shape == (HEIGHT, WIDTH, 3), f"{case}: EXR shape {image.shape}, expected {(HEIGHT, WIDTH, 3)}"
    regions = (image[:, :WIDTH // 2], image[:, WIDTH // 2:]) if case == "instanced" else (image,)
    pixels = {}
    for path, region in zip(paths, regions):
        red, green, blue = region.transpose(2, 0, 1)
        red_count = int(((red > 0.2) & (red > 2 * green) & (red > 2 * blue)).sum())
        green_count = int(((green > 0.2) & (green > 2 * red) & (green > 2 * blue)).sum())
        assert min(red_count, green_count) >= MIN_PIXELS, (
            f"{case} {path}: red={red_count}, green={green_count} pixels, expected at least {MIN_PIXELS} each"
        )
        pixels[path] = (red_count, green_count)
    return pixels


def verify(root: Path) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    failures = []
    for case in ("static", "skinned", "motion_blur", "instanced", "fbx_skinned"):
        camera, assignments, membership = scene(cmds, case, root)
        globals_node = silica.ensure_globals_node()
        cmds.setAttr(f"{globals_node}.enableMotionBlur", case == "motion_blur")
        cmds.setAttr(f"{globals_node}.motionBlurShutter", SHUTTER)
        offset, shutter = cycles_render.motion_window(silica.read_render_settings())
        shutter_times = [FRAME + sample for sample in cycles_render.shutter_sample_offsets(offset, shutter)]
        out = cycles_render.render_cycles_exr(
            str(root / f"{case}.exr"), width=WIDTH, height=HEIGHT, spp=SPP, camera=camera,
            exec_mode="vector", keep_exr=True, keep_usd=True, adaptive=False, denoise_png=False,
            export_aovs=False, export_light_groups=False, write_aov_previews=False,
        )
        try:
            scope_errors = check_stage(out.with_suffix(".cycles.usd"), case, assignments, shutter_times)
            failures.extend(error + membership for error in scope_errors)
            pixels = check_image(oiiotool, out, case, assignments)
        except AssertionError as error:
            failures.append(str(error) + membership)
            continue
        if not scope_errors:
            print(f"PASS Cycles per-face materials {case}: faces {assignments}, red/green pixels {pixels}{membership}")
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    with TemporaryDirectory(prefix="silica-cycles-perface-") as tmp:
        root = Path(tmp)
        if keep is not None:
            keep.mkdir(parents=True, exist_ok=True)
            root = Path(mkdtemp(prefix="silica-cycles-perface-", dir=keep))
            print(f"Keeping Cycles per-face materials outputs in {root}")
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")

        import maya.standalone

        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
