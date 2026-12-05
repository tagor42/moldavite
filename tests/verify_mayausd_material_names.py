"""MayaUSD's material names for shading groups, through Moldavite's real export (mayapy).

MayaUSD exports a shading group with Maya's default name (<node type><N>SG) under its surface shader's
name (<shader>SG), unless the shader's own name is a default one too; then the group keeps its name.
Moldavite predicts this name (cycles_materials.material_name) to author its Cycles network on the
material MayaUSD wrote. A wrong prediction leaves the mesh on MayaUSD's UsdPreviewSurface: a character's head
(30 Nov 2026) and a character's phongE9SG with shader phong2 (1 Dec 2026, found by the corpus parity check).

For every case: cycles_render.export_stage, then the cube's bound material must be the predicted
prim and carry a connected outputs:cycles:surface. A MayaUSD upgrade that changes the rule fails here.

  mayapy tests/verify_mayausd_material_names.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]

# (shading group, shader type, shader name, MayaUSD's material prim name), measured with mayaUSDExport.
CASES = (
    ("blinn14SG", "blinn", "bodyDisLayer", "bodyDisLayerSG"),
    ("lambert3SG", "blinn", "otherShader", "otherShaderSG"),
    ("blinn5SG", "phongE", "bp", "bpSG"),
    ("lambert9SG", "lambert", "skin", "skinSG"),
    ("rampShader2SG", "phong", "rp", "rpSG"),
    ("standardSurface4SG", "standardSurface", "sx", "sxSG"),
    ("blinn9SG", "lambert", "Lambert2", "Lambert2SG"),
    ("lambert7SG", "phong", "foo12", "foo12SG"),
    ("phong30SG", "phong", "phong30a", "phong30aSG"),
    ("blinn10SG", "blinn", "blinn_2", "blinn_2SG"),
    ("blinn12SG", "phong", "ns:phong2", "ns_phong2SG"),
    # The shader's own name is a default one: the group keeps its name.
    ("phongE9SG", "phong", "phong2", "phongE9SG"),
    ("blinn15SG", "phong", "phong3", "blinn15SG"),
    ("blinn8SG", "phong", "phongE4", "blinn8SG"),
    ("lambert5SG", "phong", "phong", "lambert5SG"),
    ("blinn11SG", "phong", "rampShader5", "blinn11SG"),
    ("lambert4SG", "lambert", "lambert40", "lambert4SG"),
    # Not a default group name at all.
    ("my_group5SG", "blinn", "mg", "my_group5SG"),
    ("bodySG", "blinn", "bodyShader", "bodySG"),
)


def build(cmds) -> list[tuple[str, str, str]]:
    cmds.file(new=True, force=True)
    made = []
    for i, (group, shader_type, shader_name, expected) in enumerate(CASES):
        if ":" in shader_name and not cmds.namespace(exists=shader_name.split(":")[0]):
            cmds.namespace(add=shader_name.split(":")[0])
        shader = cmds.shadingNode(shader_type, asShader=True, name=shader_name)
        sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=group)
        cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
        cube = cmds.polyCube(name=f"NameCase{i}")[0]
        cmds.move(i * 3, 0, 0, cube)
        cmds.sets(cube, edit=True, forceElement=sg)
        assert sg == group and shader == shader_name, (group, sg, shader_name, shader)
        made.append((cube, sg, expected))
    cam = cmds.camera(name="NameCam")[0]
    cmds.move(28, 6, 60, cam)
    return made, cam


def check(cmds, root: Path) -> None:
    from pxr import Usd, UsdShade

    import cycles_materials
    import cycles_render

    made, cam = build(cmds)
    usd = root / "names.usda"
    cycles_render.export_stage(cmds, usd, camera=cam, width=32, height=32, spp=4)
    stage = Usd.Stage.Open(str(usd))
    failures = []
    for cube, sg, expected in made:
        predicted = cycles_materials.material_name(cmds, sg)
        prim = stage.GetPrimAtPath(f"/{cube}")
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        bound = material.GetPrim().GetName() if material else None
        surface = material.GetSurfaceOutput("cycles") if material else None
        has_cycles = bool(surface and surface.HasConnectedSource())
        if not (bound == expected == predicted and has_cycles):
            failures.append(f"{sg}: MayaUSD {bound}, measured {expected}, Moldavite predicts {predicted}, "
                            f"Cycles surface {has_cycles}")
    assert not failures, "\n".join(failures)
    print(f"PASS MayaUSD material names: {len(made)} shading groups bound to Moldavite's Cycles networks")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-mayausd-names-") as tmp:
        maya.standalone.initialize(name="python")
        try:
            from maya import cmds

            cmds.loadPlugin("mayaUsdPlugin", quiet=True)
            check(cmds, Path(tmp))
        finally:
            maya.standalone.uninitialize()
