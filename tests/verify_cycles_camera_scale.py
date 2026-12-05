"""Render equivalent unit-scale and MayaUSD-style scaled cameras (mayapy).

Compare scale 100 and 0.01 against unit scale for perspective depth of field and orthographic
framing in RGB and alpha. Check clipping, focus, the USD lens and the perspective values the
viewport sends to Hydra. Exercise the non-uniform scale warning and animated camera motion blur.

  mayapy tests/verify_cycles_camera_scale.py [--keep DIR]
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))  # the suite uses runpy.run_path
from verify_cycles_final_frame import _openpbr, read  # noqa: E402

WIDTH, HEIGHT, SPP = 96, 64, 64
NEAR, FAR, FOCUS = 2.0, 125.0, 40.0
FSTOP = 1.4
POSITION = (3.0, -2.0, 12.0)
SHUTTER = 0.5
NON_UNIFORM_WARNING = ("non-uniform scale or shear on the camera transform; Cycles uses the world length "
                       "of camera-local Z for clipping, focus and lens dimensions")
# Pixel boxes around the projected perspective cards, padded for defocus and isolated from each other.
IN_FOCUS_BOX = np.s_[18:46, 23:50]
DEFOCUSED_BOX = np.s_[24:48, 51:75]


def make_camera(cmds, name: str, scale: float, ortho: bool, *, parent_scale=None) -> tuple[str, str, str]:
    cam, _shape = cmds.camera(name=name, orthographic=ortho, fStop=FSTOP, depthOfField=not ortho)
    # MayaUSD writes USD's lens values as they are (0.35 mm focal under a x100 root, below the camera
    # command's limits): set the plugs directly.
    import maya.api.OpenMaya as om
    node = om.MFnDependencyNode(om.MSelectionList().add(_shape).getDependNode(0))
    # A 70 mm lens on a doubled film back (the field of view of 35 mm on 1.417 in): at scale 100 the
    # focal length stays above Maya's 0.5 mm minimum, which clamps even direct plug writes.
    for attr, value in (("focalLength", 70.0 / scale), ("horizontalFilmAperture", 2.834 / scale),
                        ("verticalFilmAperture", 1.89 / scale), ("orthographicWidth", 42.0 / scale),
                        ("nearClipPlane", NEAR / scale), ("farClipPlane", FAR / scale),
                        ("focusDistance", FOCUS / scale)):
        node.findPlug(attr, False).setDouble(value)
    pose = cam
    if scale != 1.0 or parent_scale is not None:
        pose = cmds.createNode("transform", name=f"{name}ImportRoot")
        cmds.setAttr(f"{pose}.scale", *(parent_scale or (scale, scale, scale)), type="double3")
        cam = cmds.parent(cam, pose, relative=True)[0]
    cmds.setAttr(f"{pose}.translate", *POSITION, type="double3")
    cmds.setAttr(f"{pose}.rotateZ", 90.0)
    cam = cmds.ls(cam, long=True)[0]
    shape = cmds.listRelatives(cam, shapes=True, fullPath=True)[0]
    cmds.setAttr(f"{shape}.filmFit", 1)
    return cam, shape, pose


def build_cards(cmds) -> None:
    x, y, z = POSITION
    shader, group = _openpbr(cmds, "CardMaterial", (0.0, 0.0, 0.0))
    cmds.setAttr(f"{shader}.baseWeight", 0.0)
    cmds.setAttr(f"{shader}.specularWeight", 0.0)
    cmds.setAttr(f"{shader}.emissionColor", 1.0, 0.6, 0.2, type="double3")
    cmds.setAttr(f"{shader}.emissionLuminance", 2.0)
    for name, dx, dy, distance, size in (("InFocus", 0, -5, FOCUS, 8), ("Defocused", 3, 10, 75, 12),
                                          ("TooNear", 0, 0, 1.5, 0.7), ("TooFar", 0, 0, 150, 20)):
        card = cmds.polyPlane(name=name, width=size, height=size, axis=(0, 0, 1), sx=1, sy=1)[0]
        cmds.move(x + dx, y + dy, z - distance, card)
        cmds.sets(card, edit=True, forceElement=group)


def assert_match(reference, scaled, label: str) -> float:
    for image in (reference, scaled):
        assert np.isfinite(image).all() and image.mean() > 1e-3, (label, float(image.mean()))
    ratio = float(scaled.mean() / reference.mean())
    assert 0.995 < ratio < 1.005, (label, ratio)
    # Allow floating-point rounding in MayaUSD's camera attributes and the antialiased edges.
    np.testing.assert_allclose(scaled, reference, rtol=0.01, atol=0.03, err_msg=label)
    assert np.abs(scaled - reference).mean() < 1e-3, label
    return ratio


def edge_sharpness(alpha, box) -> float:
    """RMS of the one-pixel coverage gradients in a card's box."""
    patch = alpha[box]
    return float(np.sqrt(np.mean(np.diff(patch, axis=0) ** 2) + np.mean(np.diff(patch, axis=1) ** 2)))


def camera_warnings(state) -> dict:
    return {key: messages for key, messages in state["warnings"].items() if key.startswith("camera ")}


def verify_motion(cmds, render, globals_node) -> None:
    from pxr import Usd
    import cycles_render
    import silica_maya as silica

    cmds.setAttr(f"{globals_node}.enableDof", False)
    cmds.setAttr(f"{globals_node}.motionBlurShutter", SHUTTER)
    cameras = {}
    for scale in (1, 100):
        cam, _shape, parent = make_camera(cmds, f"MotionCamera{scale}", scale, False,
                                          parent_scale=(scale, scale, scale))
        for node, attr, values in ((parent, "translateY", (POSITION[1] - 6, POSITION[1], POSITION[1] + 6, POSITION[1] + 1)),
                                   (cam, "rotateX", (-4, 0, 4, -3))):
            for frame, value in enumerate(values):
                cmds.setKeyframe(node, attribute=attr, time=frame, value=value)
            cmds.keyTangent(node, attribute=attr, inTangentType="linear", outTangentType="linear")
        cameras[scale] = cam

    for frame in (1, 2):
        cmds.currentTime(frame, edit=True)
        cmds.setAttr(f"{globals_node}.enableMotionBlur", False)
        (_, sharp_alpha), _, _, _ = render(f"motion-{frame}-off", cameras[1])
        cmds.setAttr(f"{globals_node}.enableMotionBlur", True)
        reference, reference_camera, _reference_stage, _ = render(f"motion-{frame}-1", cameras[1])
        scaled, scaled_camera, _scaled_stage, state = render(f"motion-{frame}-100", cameras[100])
        assert not camera_warnings(state), state["warnings"]
        blurred_alpha = reference[1]
        sharp_edges = np.count_nonzero((0.1 < sharp_alpha) & (sharp_alpha < 0.9))
        blurred_edges = np.count_nonzero((0.1 < blurred_alpha) & (blurred_alpha < 0.9))
        assert blurred_edges > 1.25 * sharp_edges, (frame, "motion blur did not soften edges",
                                                    sharp_edges, blurred_edges)
        ratios = [assert_match(first, second, f"motion frame {frame} {channel}")
                  for channel, first, second in zip(("RGB", "alpha"), reference, scaled)]

        times = sorted({t for op in scaled_camera.GetOrderedXformOps() for t in op.GetAttr().GetTimeSamples()})
        offset, shutter = cycles_render.motion_window(silica.read_render_settings())
        expected = [frame + sample for sample in cycles_render.shutter_sample_offsets(offset, shutter)]
        assert times == expected, (frame, times, expected)
        assert scaled_camera.GetResetXformStack(), scaled_camera.GetPath()
        matrices = []
        for sample in times:
            at = Usd.TimeCode(sample)
            transform = scaled_camera.ComputeLocalToWorldTransform(at)
            matrix = np.array([tuple(transform.GetRow(i)) for i in range(4)])
            basis = matrix[:3, :3]
            np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-6, err_msg=f"sample {sample}")
            np.testing.assert_allclose(np.linalg.det(basis), 1.0, atol=1e-6, err_msg=f"sample {sample}")
            np.testing.assert_allclose(matrix, reference_camera.ComputeLocalToWorldTransform(at), atol=1e-6,
                                       err_msg=f"sample {sample} vs unit camera")
            matrices.append(matrix)
        assert not np.allclose(matrices[0][3, :3], matrices[-1][3, :3]), (frame, "translation did not change")
        assert not np.allclose(matrices[0][:3, :3], matrices[-1][:3, :3]), (frame, "rotation did not change")
        print(f"PASS Cycles camera motion frame {frame}, samples {times}, RGB/alpha mean ratios {ratios}, "
              f"partial-coverage pixels {blurred_edges}/{sharp_edges} (motion blur on/off)")


def verify(root: Path) -> None:
    from maya import cmds

    import cycles_render
    import silica_maya as silica
    import silica_viewport_overrides as viewport

    install = cycles_render.require_install()
    cmds.loadPlugin("mayaUsdPlugin", quiet=True)
    from pxr import Usd, UsdGeom

    oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
    assert oiiotool, "oiiotool not found"

    def render(label, cam):
        exr = root / f"{label}.exr"
        cycles_render.render_cycles_exr(
            str(exr), width=WIDTH, height=HEIGHT, spp=SPP, camera=cam, exec_mode="vector", adaptive=False,
            denoise_png=False, export_aovs=False, export_light_groups=False, keep_exr=True, keep_usd=True,
            write_aov_previews=False, image_format="exr", install=install,
        )
        state = silica._LAST_RENDER_STATE["cycles"]
        stage = Usd.Stage.Open(state["usd"])
        camera = UsdGeom.Camera.Get(stage, state["camera"])
        assert camera, state["camera"]
        # The caller holds the stage alive while inspecting the camera prim.
        return (read(oiiotool, exr, "R,G,B"), read(oiiotool, exr, "A")), camera, stage, state

    for ortho in (False, True):
        mode = "orthographic" if ortho else "perspective"
        cmds.file(new=True, force=True)
        cmds.currentUnit(linear="cm")
        build_cards(cmds)
        g = silica.ensure_globals_node()
        for attr, value in (("enableDof", not ortho), ("enableMotionBlur", False), ("enableDenoise", False),
                            ("transparentBackground", True), ("lockSamplingPattern", True)):
            cmds.setAttr(f"{g}.{attr}", value)
        cases = [("1", 1, None), ("100", 100, None), ("0.01", 0.01, None)]
        if not ortho:
            cases.append(("non-uniform", 50, (100, 100, 50)))  # the world camera-local Z has length 50
        for label, scale, parent_scale in cases:
            name = label.replace(".", "_").replace("-", "_")
            cam, shape, _pose = make_camera(cmds, f"Camera{name}", scale, ortho, parent_scale=parent_scale)
            case = f"{mode}-{label}"
            images, camera, _stage, state = render(case, cam)
            expected = {f"camera {shape}": [NON_UNIFORM_WARNING]} if parent_scale is not None else {}
            assert camera_warnings(state) == expected, (case, state["warnings"])
            spec = camera.GetCamera(Usd.TimeCode.Default())
            np.testing.assert_allclose((spec.clippingRange.min, spec.clippingRange.max), (NEAR, FAR), rtol=1e-6)
            np.testing.assert_allclose(spec.transform.ExtractTranslation(), POSITION, atol=1e-6)
            if not ortho:
                np.testing.assert_allclose((spec.focusDistance, spec.fStop), (FOCUS, FSTOP), rtol=1e-6)
                override = viewport.camera_lens(shape)
                assert override.get("strip_scale", False) == (scale != 1), override
                params = override["params"]
                if scale != 1:
                    np.testing.assert_allclose(params.pop("clippingRange"), (NEAR, FAR), rtol=1e-6)
                in_focus = edge_sharpness(images[1], IN_FOCUS_BOX)
                defocused = edge_sharpness(images[1], DEFOCUSED_BOX)
                if scale == 1:
                    cmds.setAttr(f"{g}.enableDof", False)
                    (_, sharp_alpha), sharp_camera, _sharp_stage, _ = render("perspective-dof-off", cam)
                    cmds.setAttr(f"{g}.enableDof", True)
                    assert sharp_camera.GetFStopAttr().Get() == 0.0
                    sharp_in_focus = edge_sharpness(sharp_alpha, IN_FOCUS_BOX)
                    sharp_defocused = edge_sharpness(sharp_alpha, DEFOCUSED_BOX)
                    assert sharp_in_focus > 0 and sharp_defocused > 0, "missing cards in the DOF-off reference"
                    assert 0.9 <= in_focus / sharp_in_focus <= 1.1, (case, in_focus, sharp_in_focus)
                else:
                    assert 0.9 <= in_focus / reference_in_focus <= 1.1, (case, in_focus, reference_in_focus)
                assert 0 < defocused < 0.9 * sharp_defocused, (case, defocused, sharp_defocused)
                print(f"PASS {case} edge sharpness, InFocus {in_focus:.4f}/{sharp_in_focus:.4f}, "
                      f"Defocused {defocused:.4f}/{sharp_defocused:.4f} (DOF on/off)")
            if scale == 1:
                reference_spec, reference_images = spec, images
                if not ortho:
                    reference_params, reference_in_focus = params, in_focus
                continue
            np.testing.assert_allclose(spec.transform, reference_spec.transform, atol=1e-6)
            np.testing.assert_allclose((spec.horizontalAperture, spec.verticalAperture),
                                       (reference_spec.horizontalAperture, reference_spec.verticalAperture), rtol=1e-6)
            if not ortho:
                np.testing.assert_allclose(spec.focalLength, reference_spec.focalLength, rtol=1e-6)
                for key, value in reference_params.items():
                    np.testing.assert_allclose(params[key], value, rtol=1e-6, atol=1e-7, err_msg=key)
            ratios = [assert_match(first, second, f"{case} {channel}")
                      for channel, first, second in zip(("RGB", "alpha"), reference_images, images)]
            print(f"PASS Cycles camera scale {case}, RGB/alpha mean ratios {ratios}")

    verify_motion(cmds, render, g)


if __name__ == "__main__":
    import maya.standalone

    args = sys.argv[1:]
    keep = Path(args[args.index("--keep") + 1]).resolve() if "--keep" in args else None
    sys.path.insert(0, str(PROJECT / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-cycles-camera-scale-") as tmp:
        root = keep or Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MAYA_APP_DIR", str(Path(tmp) / "prefs"))
        maya.standalone.initialize(name="python")
        try:
            verify(root)
        finally:
            maya.standalone.uninitialize()
