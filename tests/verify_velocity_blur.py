"""Velocity blur comparison with licensed kick (mayapy; build the VDB fixture first).

  mayapy tests/verify_velocity_blur.py --vdb-dir /tmp/silica_test_vdb [--keep DIR]

The mesh and point USD fixtures use 96 cm/s (four cm/frame at 24 fps), the same
motion as the Arnold animated-plane reference. The VDB fixture uses 24 cm/s.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path[:0] = [str(Path(__file__).resolve().parent),
                str(Path(__file__).resolve().parents[1] / "maya_scripts")]

import verify_cycles_motion_blur as mb  # noqa: E402
import verify_cycles_volume as voltest  # noqa: E402
import verify_native_motion_blur as reference  # noqa: E402

WIDTH, HEIGHT = mb.WIDTH, mb.HEIGHT


def _render_cycles(cycles_render, usd: Path, camera: str, output: Path,
                   *, blur: bool) -> None:
    install = cycles_render.require_install()
    command = [str(install.driver), "--quiet", "--input", str(usd), "--camera", camera,
               "--device", "METAL", "--width", str(WIDTH), "--height", str(HEIGHT),
               "--samples", "64", "--adaptive-threshold", "0", "--time", "1",
               "--transparent",
               "--output", f"beauty={output}"]
    if blur:
        command += ["--shutter", "0.5", "--shutter-offset", "-0.25"]
    result = subprocess.run(command, env=install.env(), capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-3000:]


def _extent(oiiotool: str, image: Path) -> float:
    return float(reference.coverage_stats(reference.read_alpha(oiiotool, image))["extent_any"])


def _case(cmds, cycles_render, oiiotool, root: Path, name: str,
          cam: str, *, modify=None) -> tuple[float, float]:
    from pxr import Usd

    usd = root / f"{name}.usda"
    report = cycles_render.export_stage(cmds, usd, camera=cam, width=WIDTH,
                                        height=HEIGHT, spp=64, shutter=0.5,
                                        shutter_offset=-0.25)
    stage = Usd.Stage.Open(str(usd))
    if modify:
        modify(stage)
    stage.GetRootLayer().Save()
    images = [root / f"{name}-still.exr", root / f"{name}-blur.exr"]
    for image, blur in zip(images, (False, True)):
        _render_cycles(cycles_render, usd, report["camera"], image, blur=blur)
    return _extent(oiiotool, images[0]), _extent(oiiotool, images[1])


def verify(root: Path, vdb_dir: Path, *, no_kick: bool = False) -> None:
    from maya import cmds
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    import cycles_render
    import silica_maya as silica

    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    cmds.loadPlugin("mtoa", quiet=True)
    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    assert (vdb_dir / "velocity_fog.vdb").is_file(), "build tests/tools/make_test_vdb.cpp first"

    cam = mb.scene(cmds, "transform")
    if no_kick:
        cycles_xform = _case(cmds, cycles_render, oiiotool, root, "transform-ref", cam)
        arnold = None
        ref_extent = cycles_xform[1]
        ref_label = "Cycles-transform"
    else:
        arnold = mb.render_arnold(cmds, root, cam)
        assert arnold is not None, "licensed kick is required"
        ref_extent = _extent(oiiotool, arnold)
        ref_label = "kick"
    # Same stationary plane and camera; only the USD velocity is changed.
    cam = mb.scene(cmds, "still")
    still_plane = _case(cmds, cycles_render, oiiotool, root, "mesh-still", cam)

    def mesh_velocity(stage):
        mesh = next(UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh))
        points = mesh.GetPointsAttr().Get(Usd.TimeCode(1.0))
        mesh.GetPointsAttr().Clear()
        mesh.GetPointsAttr().Set(points)
        mesh.CreateVelocitiesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(96, 0, 0)] * len(points)))

    mesh = _case(cmds, cycles_render, oiiotool, root, "mesh", cam, modify=mesh_velocity)

    def points_velocity(stage):
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                UsdGeom.Imageable(prim).MakeInvisible()
        points = UsdGeom.Points.Define(stage, "/VelocityPoints")
        points.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(-2, 0, 0)]))
        points.CreateWidthsAttr(Vt.FloatArray([1.0]))
        points.CreateVelocitiesAttr(Vt.Vec3fArray([Gf.Vec3f(96, 0, 0)]))
        UsdGeom.PrimvarsAPI(points.GetPrim()).CreatePrimvar(
            cycles_render.MOTION_FPS_PRIMVAR, Sdf.ValueTypeNames.Float,
            UsdGeom.Tokens.constant).Set(24.0)

    # A still point is the control for the blur-length measurement.
    def points_still(stage):
        points_velocity(stage)
        UsdGeom.Points(stage.GetPrimAtPath("/VelocityPoints")).CreateVelocitiesAttr().Set(
            Vt.Vec3fArray([Gf.Vec3f(0, 0, 0)]))

    point_control = _case(cmds, cycles_render, oiiotool, root, "points-still", cam, modify=points_still)
    points = _case(cmds, cycles_render, oiiotool, root, "points", cam, modify=points_velocity)

    # MtoA's aiVolume velocity settings are left on the Maya shape for kick.
    cam, _ = voltest._build_volume_scene(
        cmds, silica, vdb_file=vdb_dir / "velocity_fog.vdb", grids="density",
        shader_params={"density": 2.0},
        volume_attrs={"velocityScale": 1.0, "velocityFps": 24.0})
    # The helper sets numeric attributes; velocityGrids is a string and needs an explicit set.
    vol_shape = (cmds.ls(type="aiVolume", long=True) or [])[0]
    cmds.setAttr(f"{vol_shape}.velocityGrids", "vel", type="string")
    volume = _case(cmds, cycles_render, oiiotool, root, "volume", cam)
    volume_arnold = None
    if not no_kick:
        volume_kick = root / "volume-kick"
        volume_kick.mkdir(parents=True, exist_ok=True)
        volume_arnold = mb.render_arnold(cmds, volume_kick, cam)
        assert volume_arnold is not None

    for name, measured, control in (("mesh", mesh, still_plane),
                                    ("points", points, point_control)):
        spread = measured[1] - control[0]
        ref_spread = ref_extent - still_plane[0] if name == "mesh" else ref_extent - control[0]
        if no_kick and name == "points":
            # Transform ref is a plane of width still_plane[0]; compare extra blur length directly.
            ref_spread = ref_extent - still_plane[0]
        ratio = spread / max(ref_spread, 1.0)
        print(f"{name}: still={control[0]:.2f}px blur={measured[1]:.2f}px extra={spread:.2f}px "
              f"ref_extra={ref_spread:.2f}px Cycles/{ref_label} ratio={ratio:.3f}")
        assert 0.7 <= ratio <= 1.3, f"{name}: Cycles/{ref_label} blur ratio {ratio:.3f}"
    if volume_arnold is not None:
        volume_ratio = volume[1] / max(_extent(oiiotool, volume_arnold), 1.0)
        assert 0.7 <= volume_ratio <= 1.3, f"volume: Cycles/kick extent ratio {volume_ratio:.3f}"
        print(f"volume: still={volume[0]:.2f}px blur={volume[1]:.2f}px Cycles/kick ratio={volume_ratio:.3f}")
    else:
        assert volume[1] > volume[0] + 5.0, f"volume did not blur: still={volume[0]:.2f}px blur={volume[1]:.2f}px"
        print(f"volume: still={volume[0]:.2f}px blur={volume[1]:.2f}px extra={volume[1] - volume[0]:.2f}px (no-kick)")
    cmds.setAttr(f"{vol_shape}.velocityGrids", "vel.x vel.y vel.z", type="string")
    volume_xyz = _case(cmds, cycles_render, oiiotool, root, "volume-xyz", cam)
    print(f"volume xyz: still={volume_xyz[0]:.2f}px blur={volume_xyz[1]:.2f}px (vector {volume[1]:.2f}px)")
    assert abs(volume_xyz[1] - volume[1]) <= 3.0, (volume, volume_xyz)


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    vdb_dir = Path(args[args.index("--vdb-dir") + 1]) if "--vdb-dir" in args else Path("/tmp/silica_test_vdb")
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    no_kick = "--no-kick" in args
    with TemporaryDirectory(prefix="silica-velocity-blur-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(root, vdb_dir, no_kick=no_kick)
        finally:
            maya.standalone.uninitialize()
