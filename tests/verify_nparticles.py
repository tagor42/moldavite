"""Verify all Maya nParticle & classic particle render types + particleInstancer in Moldavite Cycles.

Usage (via mayapy):
    mayapy tests/verify_nparticles.py [--out-dir DIR] [--kick] [--width W] [--spp N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "maya_scripts"
for p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_OUT_DIR = Path(tempfile.gettempdir()) / "silica-nparticles-verify"

RENDER_CASES = [
    (0, "multiPoint", "nParticle"),
    (1, "multiStreak", "nParticle"),
    (3, "points", "nParticle"),
    (4, "spheres", "nParticle"),
    (5, "sprites", "nParticle"),
    (6, "streak", "nParticle"),
    (7, "blobbySurface", "nParticle"),
    (8, "cloud", "nParticle"),
    (9, "tube", "nParticle"),
    (4, "classic_spheres", "particle"),
    (3, "classic_points", "particle"),
]


def _setup_scene(cmds):
    cmds.file(new=True, force=True)
    lt = cmds.directionalLight(intensity=3.0)
    lt_xf = cmds.listRelatives(lt, parent=True)[0]
    cmds.setAttr(f"{lt_xf}.rotate", -35.0, 25.0, 0.0, type="double3")
    cam, cam_shape = cmds.camera(name="partCam")
    cmds.setAttr(f"{cam}.translate", 1.5, 1.0, 6.5, type="double3")
    cmds.setAttr(f"{cam}.rotate", -5.0, 0.0, 0.0, type="double3")
    cmds.setAttr(f"{cam_shape}.renderable", 1)
    if cmds.objExists("perspShape"):
        cmds.setAttr("perspShape.renderable", 0)
    return cam, cam_shape


def _make_particle_shader(cmds):
    psi = cmds.shadingNode("particleSamplerInfo", asUtility=True, name="pSampler")
    mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="pMat")
    cmds.connectAttr(f"{psi}.outColor", f"{mat}.baseColor", force=True)
    cmds.setAttr(f"{mat}.specular", 0.2)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="pSG")
    cmds.connectAttr(f"{mat}.outColor", f"{sg}.surfaceShader", force=True)
    return sg


def run_particle_case(cmds, rt_idx: int, label: str, kind: str, out_dir: Path, *,
                      width: int, height: int, spp: int, run_kick: bool) -> dict:
    import cycles_render
    import production_scene_check as psc
    import silica_pipeline as pipeline
    from pxr import Usd, UsdGeom

    case_dir = out_dir / label
    case_dir.mkdir(parents=True, exist_ok=True)
    cam, cam_shape = _setup_scene(cmds)

    pts = [(0.0, 0.5, 0.0), (1.5, 0.8, 0.0), (3.0, 1.1, 0.0)]
    xf, sh = cmds.nParticle(p=pts) if kind == "nParticle" else cmds.particle(p=pts)
    cmds.setAttr(f"{sh}.particleRenderType", rt_idx)

    for attr, dt in (("radiusPP", "doubleArray"), ("rgbPP", "vectorArray"), ("opacityPP", "doubleArray")):
        if not cmds.attributeQuery(attr, node=sh, exists=True):
            cmds.addAttr(sh, ln=attr, dt=dt)
    cmds.particle(sh, e=True, at="velocity", id=0, vv=(10.0, 4.0, 0.0))
    cmds.particle(sh, e=True, at="velocity", id=1, vv=(6.0, 12.0, 0.0))
    cmds.particle(sh, e=True, at="velocity", id=2, vv=(-8.0, 8.0, 0.0))
    cmds.particle(sh, e=True, at="radiusPP", id=0, fv=0.22)
    cmds.particle(sh, e=True, at="radiusPP", id=1, fv=0.32)
    cmds.particle(sh, e=True, at="radiusPP", id=2, fv=0.42)
    cmds.particle(sh, e=True, at="rgbPP", id=0, vv=(0.95, 0.15, 0.12))
    cmds.particle(sh, e=True, at="rgbPP", id=1, vv=(0.15, 0.90, 0.18))
    cmds.particle(sh, e=True, at="rgbPP", id=2, vv=(0.15, 0.25, 0.95))
    cmds.particle(sh, e=True, at="opacityPP", id=0, fv=1.0)
    cmds.particle(sh, e=True, at="opacityPP", id=1, fv=0.75)
    cmds.particle(sh, e=True, at="opacityPP", id=2, fv=0.5)

    if rt_idx in (0, 1):
        for attr, val in (("multiCount", 4), ("multiRadius", 0.35)):
            if not cmds.attributeQuery(attr, node=sh, exists=True):
                cmds.addAttr(sh, ln=attr, at="long" if attr == "multiCount" else "double")
            cmds.setAttr(f"{sh}.{attr}", val)

    sg = _make_particle_shader(cmds)
    cmds.sets(sh, edit=True, forceElement=sg)

    exr = case_dir / f"{label}.exr"
    cycles_render.render_cycles_exr(
        output_exr=str(exr), width=width, height=height, spp=spp,
        camera=cam, denoise_png=False, keep_usd=True, keep_exr=True,
        write_preview=False, write_aov_previews=False,
    )
    usd = exr.with_suffix(".cycles.usd")
    st = Usd.Stage.Open(str(usd))
    prim = st.GetPrimAtPath(cycles_render._usd_path_of(cmds, sh))
    prim_type = prim.GetTypeName() if prim else None
    primvars = sorted(pv.GetName() for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars()) if prim else []

    oiiotool = pipeline.find_tool("oiiotool")
    rgb = psc.read_rgb(oiiotool, exr, case_dir)
    nonzero_frac = float((rgb.sum(axis=2) > 1e-4).mean())
    mean_rgb = [round(float(v), 5) for v in rgb.mean(axis=(0, 1))]

    # MtoA ASS export
    ass = case_dir / f"{label}.ass"
    import mtoa.core
    mtoa.core.createOptions()
    cmds.setAttr("defaultResolution.width", width)
    cmds.setAttr("defaultResolution.height", height)
    cmds.arnoldExportAss(f=str(ass), cam=cam_shape, asciiAss=True)
    mtoa_inv = psc.parse_ass_file(ass)
    mtoa_types = [s["type"] for s in mtoa_inv["shapes"] if s["visible"]]

    kick_cmp = None
    if run_kick and mtoa_types:
        import arnold_reference
        kick_exr = case_dir / f"{label}_kick.exr"
        kick_bin = os.environ.get("KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
        arnold_reference.render_ass(kick_bin, ass, kick_exr, width, height, arnold_reference.aa_samples(spp))
        ar_rgb = psc.read_rgb(oiiotool, kick_exr, case_dir)
        kick_cmp = psc.compare_rgb(rgb, ar_rgb)

    passed = (
        prim_type in ("Points", "BasisCurves", "Mesh")
        and "primvars:rgbPP" in primvars
        and "primvars:opacityPP" in primvars
        and nonzero_frac > 0.005
    )
    return {
        "case": label,
        "kind": kind,
        "render_type_id": rt_idx,
        "usd_prim_type": prim_type,
        "mtoa_ass_types": mtoa_types,
        "has_rgbPP": "primvars:rgbPP" in primvars,
        "has_opacityPP": "primvars:opacityPP" in primvars,
        "cycles_mean_rgb": mean_rgb,
        "cycles_nonzero_frac": round(nonzero_frac, 4),
        "kick_comparison": kick_cmp,
        "passed": passed,
    }


def run_particle_instancer_case(cmds, out_dir: Path, *, width: int, height: int, spp: int, run_kick: bool) -> dict:
    import cycles_render
    import production_scene_check as psc
    import silica_pipeline as pipeline
    from pxr import Usd, UsdGeom

    case_dir = out_dir / "particle_instancer"
    case_dir.mkdir(parents=True, exist_ok=True)
    cam, cam_shape = _setup_scene(cmds)

    cube = cmds.polyCube(name="instCube", w=0.65, h=0.65, d=0.65)[0]
    sh_mat = cmds.shadingNode("aiStandardSurface", asShader=True, name="cubeMat")
    cmds.setAttr(f"{sh_mat}.baseColor", 0.9, 0.2, 0.15, type="double3")
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="cubeSG")
    cmds.connectAttr(f"{sh_mat}.outColor", f"{sg}.surfaceShader", force=True)
    cmds.sets(cube, edit=True, forceElement=sg)
    cmds.setAttr(f"{cube}.visibility", 0)

    xf, sh = cmds.nParticle(p=[(0.0, 0.6, 0.0), (1.5, 0.9, 0.0), (3.0, 1.2, 0.0)])
    cmds.setAttr(f"{sh}.visibility", 0)
    inst = cmds.particleInstancer(sh, addObject=True, object=cube, position="worldPosition")

    exr = case_dir / "particle_instancer.exr"
    cycles_render.render_cycles_exr(
        output_exr=str(exr), width=width, height=height, spp=spp,
        camera=cam, denoise_png=False, keep_usd=True, keep_exr=True,
        write_preview=False, write_aov_previews=False,
    )
    usd = exr.with_suffix(".cycles.usd")
    st = Usd.Stage.Open(str(usd))
    pi_prim = st.GetPrimAtPath(f"/{inst}")
    pi_count = len(UsdGeom.PointInstancer(pi_prim).GetPositionsAttr().Get() or []) if pi_prim else 0

    oiiotool = pipeline.find_tool("oiiotool")
    rgb = psc.read_rgb(oiiotool, exr, case_dir)
    nonzero_frac = float((rgb.sum(axis=2) > 1e-4).mean())
    mean_rgb = [round(float(v), 5) for v in rgb.mean(axis=(0, 1))]

    ass = case_dir / "particle_instancer.ass"
    import mtoa.core
    mtoa.core.createOptions()
    cmds.setAttr("defaultResolution.width", width)
    cmds.setAttr("defaultResolution.height", height)
    cmds.arnoldExportAss(f=str(ass), cam=cam_shape, asciiAss=True)
    has_ass_inst = "instancer\n{" in ass.read_text()

    kick_cmp = None
    if run_kick:
        import arnold_reference
        kick_exr = case_dir / "particle_instancer_kick.exr"
        kick_bin = os.environ.get("KICK", "/Applications/Autodesk/Arnold/mtoa/2027/bin/kick")
        arnold_reference.render_ass(kick_bin, ass, kick_exr, width, height, arnold_reference.aa_samples(spp))
        ar_rgb = psc.read_rgb(oiiotool, kick_exr, case_dir)
        kick_cmp = psc.compare_rgb(rgb, ar_rgb)

    passed = pi_count == 3 and has_ass_inst and nonzero_frac > 0.005
    return {
        "case": "particle_instancer",
        "kind": "instancer",
        "usd_prim_type": "PointInstancer",
        "instance_count": pi_count,
        "mtoa_ass_has_instancer": has_ass_inst,
        "cycles_mean_rgb": mean_rgb,
        "cycles_nonzero_frac": round(nonzero_frac, 4),
        "kick_comparison": kick_cmp,
        "passed": passed,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--width", type=int, default=240)
    parser.add_argument("--height", type=int, default=135)
    parser.add_argument("--spp", type=int, default=16)
    parser.add_argument("--kick", action="store_true", help="Also run kick comparison (outside sandbox)")
    args = parser.parse_args(argv)

    import maya.standalone
    maya.standalone.initialize(name="python")
    import maya.cmds as cmds
    for plugin in ("mtoa", "mayaUsdPlugin"):
        cmds.loadPlugin(plugin, quiet=True)

    results = []
    for rt_idx, label, kind in RENDER_CASES:
        res = run_particle_case(
            cmds, rt_idx, label, kind, args.out_dir,
            width=args.width, height=args.height, spp=args.spp, run_kick=args.kick,
        )
        results.append(res)
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {label:16s}: USD={res['usd_prim_type']:12s} MtoA={res['mtoa_ass_types']} "
              f"rgb={res['cycles_mean_rgb']} cov={res['cycles_nonzero_frac']}")

    inst_res = run_particle_instancer_case(
        cmds, args.out_dir, width=args.width, height=args.height, spp=args.spp, run_kick=args.kick,
    )
    results.append(inst_res)
    print(f"[{'PASS' if inst_res['passed'] else 'FAIL'}] {'particle_instancer':16s}: "
          f"USD=PointInstancer(n={inst_res['instance_count']}) MtoA_inst={inst_res['mtoa_ass_has_instancer']} "
          f"rgb={inst_res['cycles_mean_rgb']} cov={inst_res['cycles_nonzero_frac']}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
