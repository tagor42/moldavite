"""Apply every Moldavite library preset in Maya and check the saved attributes. Run with mayapy."""

import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))


def components(value):
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], tuple):
        value = value[0]
    return tuple(value) if isinstance(value, (tuple, list)) else (value,)


def equivalent(first, second):
    actual, expected = components(first), components(second)
    if len(actual) == 1 and len(expected) == 3:
        actual *= 3
    if len(expected) == 1 and len(actual) == 3:
        expected *= 3
    return len(actual) == len(expected) and all(
        math.isclose(a, e, rel_tol=1e-6, abs_tol=1e-7) for a, e in zip(actual, expected))


def verify_materials(cmds, library):
    for key, preset in library.MATERIAL_PRESETS.items():
        sphere = cmds.polySphere(name=f"{key}_Sphere")[0]
        cmds.select(sphere, replace=True)
        shader, group = library.create_material_preset(key)
        shape = cmds.listRelatives(sphere, shapes=True, fullPath=True)[0]
        assert group in (cmds.listConnections(f"{shape}.instObjGroups", type="shadingEngine") or []), (key, group)
        for attr, expected in preset["attrs"].items():
            resolved = library.resolve_shader_attr(cmds, shader, attr)
            assert resolved is not None, (key, cmds.nodeType(shader), attr)
            actual = cmds.getAttr(f"{shader}.{resolved}")
            assert equivalent(actual, expected), (key, resolved, actual, expected)
        print(f"PASS material preset {key} ({cmds.nodeType(shader)})")


def verify_rigs(cmds, library):
    previous = cmds.workspace(query=True, rootDirectory=True)
    with TemporaryDirectory(prefix="silica-library-") as folder:
        (Path(folder) / "workspace.mel").write_text('workspace -fr "sourceImages" "sourceimages";\n')
        cmds.workspace(folder, openWorkspace=True)
        try:
            for key in library.LIGHT_RIG_PRESETS:
                cmds.file(new=True, force=True)
                rig = library.create_light_rig(key)
                assert rig and cmds.objExists(rig), (key, rig)
                assert cmds.ls(lights=True), key
                print(f"PASS light rig {key}")
        finally:
            cmds.workspace(previous, openWorkspace=True)


def main():
    import maya.standalone

    maya.standalone.initialize(name="python")
    try:
        from maya import cmds

        import silica_library as library

        cmds.file(new=True, force=True)
        verify_materials(cmds, library)
        verify_rigs(cmds, library)
    finally:
        maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
