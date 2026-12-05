"""Cycles sharp-frame motion vectors (mayapy + the motion-pass build of silica-cycles-render).

An orthographic camera gives 20 pixels per world unit. A centred card moves (24, 14) pixels
per frame through object translation, camera translation, or point deformation. Its interior
has those forward vectors and the opposite backward vectors. A still card and bare background
have zero vectors. The exported USD and the motion-blur and regular render paths are checked too,
and the driver alone on point instancers (one whose instance count changes gets no instance motion).

  mayapy tests/verify_cycles_motion_vectors.py [--keep DIR]
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "tests"))
from verify_cycles_final_frame import read  # noqa: E402

WIDTH, HEIGHT = 320, 180
ORTHO_WIDTH = 16.0
FRAME = 12.0
VECTOR_TIMES = [FRAME - 1.0, FRAME, FRAME + 1.0]
SHUTTER = 0.5
STEP = np.array([1.2, 0.7])
CHANNELS = ("forward.u", "forward.v", "backward.u", "backward.v")
BLUR_ADVICE = (
    "motionvec is not rendered with motion blur on: Cycles computes motion vectors only on sharp frames. "
    "Render the vectors with Motion Blur off and add the blur in compositing."
)


def scene(cmds, case: str) -> str:
    cmds.file(new=True, force=True)
    cmds.currentUnit(linear="cm")
    card = cmds.polyPlane(name="MVCard", width=4.0, height=3.0, sx=1, sy=1, axis=(0, 0, 1))[0]
    cam, cam_shape = cmds.camera(name="MVCam", orthographic=True, orthographicWidth=ORTHO_WIDTH)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # horizontal fit makes WIDTH / ORTHO_WIDTH pixels per unit
    cmds.setAttr(f"{cam}.translateZ", 20.0)
    cmds.directionalLight(name="MVKey", intensity=1.0)

    def animate(node, step):
        for attr, delta in zip(("translateX", "translateY"), step):
            for time in VECTOR_TIMES:
                cmds.setKeyframe(node, attribute=attr, time=time, value=float((time - FRAME) * delta),
                                 inTangentType="linear", outTangentType="linear")

    if case == "transform":
        animate(card, STEP)
    elif case == "camera":
        animate(cam, -STEP)  # Move the camera left and down so the image moves right and up.
    elif case == "deform":
        animate(cmds.cluster(f"{card}.vtx[*]")[1], STEP)
    cmds.currentTime(FRAME, edit=True)
    return cam


def render(cmds, root: Path, name: str, cam: str, *, motionvec: bool = True, blur: bool = False) -> dict:
    import cycles_render
    import silica_maya as silica

    g = silica.ensure_globals_node()
    for attr, value in (("aovMotionvec", motionvec), ("aovAlbedo", False), ("aovNormal", False), ("aovDepth", False),
                        ("enableMotionBlur", blur), ("motionBlurShutter", SHUTTER), ("enableDenoise", False),
                        ("enableDof", False), ("adaptiveSampling", False), ("transparentBackground", True)):
        cmds.setAttr(f"{g}.{attr}", value)
    exr = root / f"{name}.exr"
    cycles_render.render_cycles_exr(output_exr=str(exr), width=WIDTH, height=HEIGHT, spp=16, camera=cam,
                                   export_aovs=True, export_light_groups=False, keep_exr=True, keep_usd=True)
    return dict(silica._LAST_RENDER_STATE)


def stage_times(stage) -> list[float]:
    return sorted({t for prim in stage.Traverse() for attr in prim.GetAuthoredAttributes()
                   for t in attr.GetTimeSamples()})


def check_stage(stage, case: str, cam: str) -> None:
    from pxr import Usd, UsdGeom

    card = UsdGeom.Mesh.Get(stage, "/MVCard")
    camera = UsdGeom.Camera.Get(stage, f"/{cam}")  # Maya names the camera's transform MVCam1
    assert card and camera, ("card or camera missing in the stage", cam,
                             [str(p.GetPath()) for p in stage.GetPseudoRoot().GetChildren()])
    if case == "still":
        return
    assert stage_times(stage) == VECTOR_TIMES, (case, stage_times(stage))
    if case == "deform":
        points = card.GetPointsAttr()
        assert points.GetTimeSamples() == VECTOR_TIMES, points.GetTimeSamples()
        np.testing.assert_allclose(card.ComputeLocalToWorldTransform(Usd.TimeCode(VECTOR_TIMES[0])),
                                   card.ComputeLocalToWorldTransform(Usd.TimeCode(VECTOR_TIMES[2])))
        xy = [np.asarray(points.Get(Usd.TimeCode(t)))[:, :2] for t in VECTOR_TIMES]
        steps = np.diff(xy, axis=0)
        expected = STEP
    else:
        xform = camera if case == "camera" else card
        times = sorted({t for op in xform.GetOrderedXformOps() for t in op.GetAttr().GetTimeSamples()})
        assert times == VECTOR_TIMES, (case, times)
        xy = [list(xform.ComputeLocalToWorldTransform(Usd.TimeCode(t)).ExtractTranslation())[:2]
              for t in VECTOR_TIMES]
        steps = np.diff(xy, axis=0)
        expected = -STEP if case == "camera" else STEP
    np.testing.assert_allclose(steps, np.broadcast_to(expected, steps.shape), atol=1e-5, err_msg=case)


def check_vectors(oiiotool: str, state: dict, case: str) -> list[float]:
    exr = Path(state["aov_exr_paths"]["motionvec"])
    assert exr == Path(state["exr"]).parent / "aovs" / f"{case}.motionvec.exr", exr
    info = subprocess.run([oiiotool, "--info", "-v", str(exr)], capture_output=True, text=True, check=True).stdout
    assert re.search(r"\b4 channel,\s+float\b", info), info
    channel_list = next(line.split(":", 1)[1] for line in info.splitlines() if "channel list:" in line)
    assert set(re.split(r",\s*", channel_list.strip())) == set(CHANNELS), info
    forward = read(oiiotool, exr, ",".join(CHANNELS[:2]))[:, :, :2]
    backward = read(oiiotool, exr, ",".join(CHANNELS[2:]))[:, :, :2]
    vectors = np.concatenate((forward, backward), axis=-1)
    assert vectors.shape == (HEIGHT, WIDTH, 4), vectors.shape

    # Use pixels well inside the card and far outside it. Edge samples mix with the background.
    interior = (slice(HEIGHT // 2 - 8, HEIGHT // 2 + 8), slice(WIDTH // 2 - 8, WIDTH // 2 + 8))
    background = (slice(8, 24), slice(8, 24))
    alpha = read(oiiotool, Path(state["exr"]), "A")
    assert np.min(alpha[interior]) > 0.99 and np.max(alpha[background]) < 1e-4, case
    delta = STEP * WIDTH / ORTHO_WIDTH if case != "still" else np.zeros(2)
    expected = np.concatenate((delta, -delta))
    np.testing.assert_allclose(vectors[interior], np.broadcast_to(expected, vectors[interior].shape),
                               rtol=0.025, atol=0.02, err_msg=case)
    np.testing.assert_allclose(vectors[background], 0.0, atol=1e-5, err_msg=f"{case} background")

    preview = read(oiiotool, Path(state["aov_pngs"]["motionvec"]), "R,G,B")
    expected_rgb = np.array([0.5 + delta[0] / 64, 0.5 + delta[1] / 64, 0.5])
    np.testing.assert_allclose(preview[interior], np.broadcast_to(expected_rgb, preview[interior].shape),
                               atol=2 / 255, err_msg=f"{case} preview")
    np.testing.assert_allclose(preview[background], 0.5, atol=1 / 255, err_msg=f"{case} preview background")
    return vectors[interior].mean(axis=(0, 1)).round(3).tolist()


INSTANCER_STAGE = """#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 0.01
    upAxis = "Y"
    timeCodesPerSecond = 24
)
def Xform "World"
{
    def Camera "Cam"
    {
        token projection = "orthographic"
        float horizontalAperture = 100
        float verticalAperture = 50
        float2 clippingRange = (0.1, 100)
        double3 xformOp:translate = (0, 0, 10)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def PointInstancer "Born"
    {
        rel prototypes = [</World/Born/Protos/Card>]
        int[] protoIndices.timeSamples = { 4: [0, 0], 5: [0, 0, 0], 6: [0, 0] }
        point3f[] positions.timeSamples = { 4: [(-3.1, 0, 0), (-0.1, 0, 0)], 5: [(-3, 0, 0), (0, 0, 0), (3, 0, 0)], 6: [(-2.9, 0, 0), (0.1, 0, 0)] }
        def Scope "Protos"
        {
            def Mesh "Card"
            {
                int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
                point3f[] points = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
            }
        }
    }
    def PointInstancer "Stable"
    {
        rel prototypes = [</World/Stable/Protos/Card>]
        int[] protoIndices = [0, 0]
        point3f[] positions.timeSamples = { 4: [(-1.6, -1.5, 0), (1.4, -1.5, 0)], 5: [(-1.5, -1.5, 0), (1.5, -1.5, 0)], 6: [(-1.4, -1.5, 0), (1.6, -1.5, 0)] }
        def Scope "Protos"
        {
            def Mesh "Card"
            {
                int[] faceVertexCounts = [4]
                int[] faceVertexIndices = [0, 1, 2, 3]
                point3f[] points = [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, 0.5, 0), (-0.5, 0.5, 0)]
            }
        }
    }
}
"""


def check_instancer(oiiotool: str, root: Path) -> dict:
    """The driver alone, on a hand-written stage (orthographic, 20 px per unit, 200x100): a point
    instancer whose third instance is born at frame 5 gets no instance motion (0, not a jump from
    the instancer's origin), a stable one moves +2 px per frame."""
    import cycles_render

    install = cycles_render.require_install()
    usda = root / "instancer.usda"
    usda.write_text(INSTANCER_STAGE)
    exr = root / "instancer.motion.exr"
    subprocess.run([str(install.driver), "--quiet", "--input", str(usda), "--time", "5", "--motion-pass",
                    "--width", "200", "--height", "100", "--samples", "4", "--output", f"motion={exr}"],
                   env=install.env(), check=True, capture_output=True)
    forward = read(oiiotool, exr, ",".join(CHANNELS[:2]))[:, :, :2]
    backward = read(oiiotool, exr, ",".join(CHANNELS[2:]))[:, :, :2]
    born = {col: (forward[45:55, col - 5:col + 5].mean((0, 1)), backward[45:55, col - 5:col + 5].mean((0, 1)))
            for col in (40, 100, 160)}
    stable = {col: (forward[75:85, col - 5:col + 5].mean((0, 1)), backward[75:85, col - 5:col + 5].mean((0, 1)))
              for col in (70, 130)}
    for col, (f, b) in born.items():
        np.testing.assert_allclose(np.concatenate((f, b)), 0.0, atol=1e-4, err_msg=f"born instancer, column {col}")
    for col, (f, b) in stable.items():
        np.testing.assert_allclose(np.concatenate((f, b)), [2.0, 0.0, -2.0, 0.0], atol=0.02,
                                   err_msg=f"stable instancer, column {col}")
    return {"born": 0.0, "stable": [2.0, 0.0, -2.0, 0.0]}


def verify(root: Path) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica

    cycles_render.require_install()
    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    from pxr import Usd

    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"
    results = {}
    for case in ("transform", "camera", "deform", "still"):
        cam = scene(cmds, case)
        state = render(cmds, root, case, cam)
        assert "aovs" not in state["cycles"]["warnings"], state["cycles"]["warnings"]
        check_stage(Usd.Stage.Open(state["cycles"]["usd"]), case, cam)
        results[case] = check_vectors(oiiotool, state, case)

    cam = scene(cmds, "transform")
    blurred = render(cmds, root, "blurred", cam, blur=True)
    assert blurred["cycles"]["warnings"]["aovs"] == [BLUR_ADVICE], blurred["cycles"]["warnings"]
    assert "motionvec" not in blurred["aov_exr_paths"] and not (root / "aovs/blurred.motionvec.exr").exists()
    samples = stage_times(Usd.Stage.Open(blurred["cycles"]["usd"]))
    offset, shutter = cycles_render.motion_window(silica.read_render_settings())  # the blurred render's settings
    expected = [FRAME + sample for sample in cycles_render.shutter_sample_offsets(offset, shutter)]
    assert samples == expected, (samples, expected)

    plain = render(cmds, root, "plain", cam, motionvec=False)
    assert "motionvec" not in plain["aov_exr_paths"] and not (root / "aovs/plain.motionvec.exr").exists()
    samples = stage_times(Usd.Stage.Open(plain["cycles"]["usd"]))
    assert not samples, samples
    results["instancers"] = check_instancer(oiiotool, root)
    print(f"PASS Cycles motion vectors {results}")


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-mv-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
