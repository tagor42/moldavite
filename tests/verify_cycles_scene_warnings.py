"""Export-only check of Cycles warnings in the stage, still report and sequence payload."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parents[1]


def verify(root: Path) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    try:
        cmds.loadPlugin("mtoa", quiet=True)
        has_mtoa = True
    except RuntimeError:
        has_mtoa = False
        print("SKIP aiVolume, aiStandIn and Arnold linking modes (MtoA unavailable)")

    cmds.file(new=True, force=True)
    if has_mtoa:
        import mtoa.core

        mtoa.core.createOptions()
        options = "defaultArnoldRenderOptions"
        shadow_default = cmds.getAttr(f"{options}.shadowLinking")
        assert shadow_default in (0, 1, 2), shadow_default
        print(f"MtoA default shadowLinking={shadow_default}")

    globals_node = silica.ensure_globals_node()
    camera = cmds.camera(name="WarningCamera")[0]
    receiver = cmds.polyCube(name="Receiver")[0]
    light = cmds.directionalLight(name="Key")
    light = cmds.ls(light, long=True)[0]
    assert cmds.nodeType(light) == "directionalLight", light
    receiver_shape = cmds.listRelatives(receiver, shapes=True, fullPath=True)[0]

    def export(name):
        return cycles_render.export_stage(cmds, root / f"{name}.usda", camera=camera, width=64, height=64, spp=1)

    clean = export("default")
    assert clean["warnings"] == {}, clean["warnings"]
    assert [entry["shape"] for entry in clean["lights"]] == [light], clean["lights"]
    print("PASS fresh lit cube has no export warnings")

    blocker = cmds.polyCube(name="Blocker")[0]
    group = cmds.sets(name="VolumeSG", renderable=True, noSurfaceShader=True, empty=True)
    shader = cmds.createNode("volumeShader", name="VolumeSmoke")
    cmds.connectAttr("lambert1.outColor", f"{group}.surfaceShader")
    cmds.connectAttr(f"{shader}.outColor", f"{group}.volumeShader")
    cmds.sets(receiver, edit=True, forceElement=group)
    receiver_group = cmds.group(receiver, blocker, name="Geometry")
    receiver_shape = cmds.ls(receiver_shape.rsplit("|", 1)[-1], long=True)[0]
    assert receiver_group == "Geometry"

    vdb_file = "silica-warning-smoke.vdb"
    standin_file = "silica-warning-tree.ass"
    vdb = cmds.ls(silica.create_vdb_volume(vdb_file), long=True)[0]
    fluid = cmds.createNode("fluidShape", name="FluidShape",
                            parent=cmds.createNode("transform", name="Fluid"))
    fluid = cmds.ls(fluid, long=True)[0]
    overlap_warning = ("Overlapping volumes use the bottom of the volume stack for Cycles light linking. "
                       f"Affected volumes (/{fluid.split('|')[1]})")
    expected = [
        "silicaVdbFile (1 shape, not rendered): Moldavite OpenVDB locator (silicaVdbFile) has no USD OpenVDB volume "
        "on stage; Cycles omits it. Workaround: Load the OpenVDB (.vdb) file with an Arnold aiVolume node instead. "
        f"Examples: {vdb} ({vdb_file})",
        # The fluidShape now renders (cycles_fluid exports it as an OpenVDB volume), so it is no longer
        # reported as dropped. As a rendered volume in a scene with light links it gets the volume
        # stack caveat instead.
        overlap_warning,
        "volumeShader (1 shape, not rendered): Maya shadingEngine.volumeShader is connected on rendered "
        "non-volume geometry; Cycles renders the exported surface without the volume shader. "
        "Workaround: Assign aiStandardVolume to an aiVolume shape for volumetric rendering. "
        f"Examples: {receiver_shape} (VolumeSG.volumeShader -> VolumeSmoke.outColor)",
    ]
    if has_mtoa:
        volume = cmds.createNode("aiVolume", name="ArnoldVolumeShape",
                                 parent=cmds.createNode("transform", name="ArnoldVolume"))
        volume = cmds.ls(volume, long=True)[0]
        cmds.setAttr(f"{volume}.filename", vdb_file, type="string")
        cmds.setAttr(f"{volume}.grids", "density", type="string")
        standin = cmds.createNode("aiStandIn", name="StandInShape",
                                  parent=cmds.createNode("transform", name="StandIn"))
        standin = cmds.ls(standin, long=True)[0]
        cmds.setAttr(f"{standin}.dso", standin_file, type="string")
        expected.extend([
            "aiVolume (1 shape, not rendered): aiVolume has no resolved USD OpenVDB volume; Cycles omits it. "
            "Workaround: Fix aiVolume.filename (and frame token/offset) so it points to an existing .vdb file. "
            f"Examples: {volume} ({vdb_file})",
            "aiStandIn (1 shape, not rendered): Arnold aiStandIn procedural has no renderable USD representation "
            "in MayaUSD or Moldavite; Cycles omits it. Workaround: Convert .ass / .abc assets to USD and load them with "
            f"mayaUsdProxyShape, or import geometry into Maya. Examples: {standin} ({standin_file})",
        ])
        cmds.setAttr(f"{options}.lightLinking", 1)
        cmds.setAttr(f"{options}.shadowLinking", 2)

    # The default light still illuminates Blocker. Receiver stays shadow-linked to Key
    # even when its illumination link is broken. The blocker exclusion is shadow-only.
    cmds.lightlink(b=True, light=light, object=receiver_shape)
    # Maya records a shadow-only break for the object itself, not for a set holding it (with a set
    # no shadowIgnore row appears and the shadow query still lists the blocker; measured in mayapy).
    cmds.lightlink(b=True, shadow=True, light=light, object=blocker)

    # A setting Cycles ignores and Render Settings no longer shows: no per-render warning (stage 5).
    cmds.setAttr(f"{globals_node}.lightSamplesSqrt", 2)
    # The pre-existing camera visibility warning belongs to the light export task. Remove its
    # input from the populated fixture so the exact still and sequence maps can be compared.
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", False)
    wanted = {"scene": sorted(expected)}
    report = export("dropped")
    assert report["warnings"] == wanted, (wanted, report["warnings"])

    # prepare_cycles_job only constructs the driver command. An explicit unchecked install
    # layout lets this test exercise real still metadata without having the driver installed.
    _, _, meta = cycles_render.prepare_cycles_job(
        str(root / "still.exr"), camera=camera, width=64, height=64, spp=1, keep_usd=True,
        install=cycles_render.CyclesInstall.at(root / "unused-driver"), export_aovs=False, export_light_groups=False,
    )
    assert meta["cycles"]["warnings"] == wanted, (wanted, meta["cycles"]["warnings"])
    job = {"engine": "cycles", "output_dir": str(root), "name": "sequence", "image_format": "exr",
           "width": 64, "height": 64, "spp": 1, "enable_dof": True}
    frame = silica._export_sequence_frame(job, 1, None, camera)
    assert frame["warnings"] == wanted, (wanted, frame["warnings"])

    if has_mtoa:
        cmds.setAttr(f"{options}.lightLinking", 0)
        cmds.setAttr(f"{options}.shadowLinking", 0)
        none = export("arnold-none")
        # Without light links the volume stack caveat does not apply.
        assert none["warnings"] == {"scene": sorted(m for m in expected if m != overlap_warning)}, none["warnings"]
    print(f"PASS Cycles scene warnings ({len(wanted['scene'])} exact messages in export, still and sequence)")


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-warnings-") as tmp:
        root = Path(tmp)
        os.environ.setdefault("MAYA_APP_DIR", str(root / "prefs"))
        import maya.standalone

        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
