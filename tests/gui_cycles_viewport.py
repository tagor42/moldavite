"""Cycles viewport V1 check, run inside a GUI Maya by tests/run-cycles-viewport-gui.zsh.

What it does (steps chosen by SILICA_VP_STEPS, comma separated; see STEPS for the default):
  wiring   MayaHydra lists HdCyclesPlugin through Moldavite.mod alone; the IPR toggle shows the
           Render Settings engine's delegate and restores the panel's previous renderer;
           changing the engine switches the panel; Render Settings samples reach the delegate.
  rslayout Render Settings with Moldavite: in every Moldavite tab each label fits its column and no row
           reaches past the bottom of its frame (5 Dec 2026: long labels were cut on the left, a
           wrapped text hid Render Device). The same for MayaHydra's Maya to Hydra Settings window
           of Hydra Cycles (its labels were the settings' keys). Pictures go to rslayout/.
  look     golden scenes (tests/golden_scenes.py) in the Cycles viewport against the
           final-frame Cycles render of the same camera at the viewport's pixel size; a scene
           without lights is black in both (no grey fallback sky), lit by a light added while the
           viewport shows it and black again once the light is deleted.
  lights   one light attribute at a time (exposure, normalize, colour temperature, types): the
           viewport / final-frame brightness ratio says whether MayaHydra applies it.
  links    opt-in with MtoA: red, green and unlinked blue lights on three spheres, with a red
           shadow that disappears after a live shadow-link break. Compares sphere regions to
           the final frame before and after. Use SILICA_VP_PASSES=links:links:1 with the runner.
  proxylinks  opt-in: a USD proxy's red mesh emitter switches from sphere A to B after an
           unsaved lightLink edit. Viewport only. Use SILICA_VP_PASSES=proxylinks:proxylinks:0.
  dome     a shelf HDRI lighting the scene by itself, then exposure and parent rotation edits.
  curves   NURBS curves (Moldavite's own strands) against the final frame after a move, a CV edit, a
           radius change and a hidden curve while the viewport shows them.
  objects  per-object flags (camera visibility, cast shadows, the Render Settings shadow switch,
           holdout, shadow catcher) and mesh lights (silicaMeshLight; aiMeshLight with MtoA)
           against the final frame, changed while the viewport shows them.
  open     File > Open with the viewport on (Textured toggled afterwards for the UVs, or the Viewport
           2.0 round trip with SILICA_VIEWPORT_VP2_ROUND_TRIP=1): the golden texture scene saved and
           opened again against the final frame, and the heavy scene's time from the open to its
           first and its finished Cycles image.
  skystress  Diagnosis only (3 Dec city scene crash): crashiso on SILICA_VP_SCENE, then denoiser,
           ambient light, sun, selection and Physical Sky & Sun edits while the viewport renders.
  scene    Opt-in. Open a copy of SILICA_VP_SCENE, compare the active frame with the final render,
           observe ten idle seconds, then time ten frame steps and a quick five-frame scrub.
           With the runner, set SILICA_VP_PASSES=character:scene:0.
  icons    opt-in Show > Lights survival check: fresh scene, after File > New, after File > Open,
           two opens each of layouts saved from Viewport 2.0 and Cycles with lights enabled in the
           file, the golden_lights scene built while icons are on after File > New (the flow that
           crashed before 32c4a64), and a direct switch from Viewport 2.0 with icons on.
           SILICA_VP_ICON_CASES selects from fresh,after_new,after_open,open_saved_vp2,
           open_saved_cycles,build_with_icons,after_final_render (the same after the look step's
           golden_materials view and final render),maya_reset (the same with the icons left on by
           Maya's File > New reset, as before 32c4a64; test process only),raw_switch (default all
           nine, in that order);
           SILICA_VP_ICON_EXTRA_LIGHTS adds light kinds (e.g. areaLight,directionalLight) to the
           spot and point light of the other cases.
  motion   Render Settings motion blur is the final frame's only (tests/verify_cycles_motion_blur.py
           checks it): with it on and a keyed ball, the viewport still converges and matches the
           final frame rendered without it (MayaHydra 0.8.3's motion samples did not make a sound
           viewport blur, the project notes).
  texrefresh  opt-in, not in the default steps: a keyed file colorGain follows the time slider; the
           idle check (about once a second) picks up an external edit of a straight-alpha PNG Moldavite
           copies, and a UDIM tile added on disk. SILICA_VP_STEPS=texrefresh.
  vp2limit  opt-in: Viewport 2.0's texture limit while the Cycles viewport is on
           (silica_vp2_textures): set and put back, saved files and File > Open keep the scene's
           own values, no modified flag or undo entry, 0 leaves Maya alone.
           SILICA_VP_PASSES=vp2limit:vp2limit:0.
  metalfx  opt-in, not in the default steps: switches the Moldavite viewport denoiser from OIDN to
           MetalFX at 1x then 2x, measures first-image and converged timings after a camera move
           and a frame step, verifies depth AOV overlays (selection highlight + grid) without
           errors, then switches back to OIDN and verifies the converged image matches pre-switch
           OIDN. Use SILICA_VP_PASSES=metalfx:metalfx:0 (or metalfx:metalfx:1) with the runner.
  metalfxdeform  opt-in, not in the default steps: opens a copy of SILICA_VP_DEFORM_SCENE (skips
           if unset), steps ~20 frames under MetalFX 1.5x with SILICA_METALFX_DEFORM_AOV off and
           on, compares steady-state frames via MAE against high-sample final renders, and orbits
           the camera after stopping playback to exercise the stale-delta gate.
           Use SILICA_VP_PASSES=metalfxdeform:metalfxdeform:0 with SILICA_VP_DEFORM_SCENE=PATH.
  camera   Film Fit, film offset, camera scale, scaled camera parent and film back against the final
           frame (the viewport frames as Maya's viewport, which the final frame equals at the panel's aspect
           without overscan or 2D pan/zoom); depth of field turned off live and in Render
           Settings; and, without images, Maya's viewport window against the window hdCycles
           conforms from Moldavite's camera values for overscan, 2D pan/zoom and film back cases.
  latency  camera, material, light and transform edits on the golden materials scene and on a
           heavy scene (400 objects, ~3.8 M triangles): time to the first Cycles image, to full
           resolution and to the converged image after each edit (from the timing log), the wait
           from each image to Maya's next redraw, and Maya's CPU while Cycles renders and once
           it has converged (the runner samples it).

The viewport image is not read back from the screen (Maya's colour-buffer readback did not see
the Hydra image, spike/cycles/SONUCLAR.md): the patched hdCycles writes every finished image to
CYCLES_HYDRA_SNAPSHOT_DIR and logs every image it hands to Hydra in CYCLES_HYDRA_TIMING_LOG.

Environment (set by the runner): SILICA_VP_OUT (output folder), SILICA_VP_STEPS, SILICA_VP_MTOA
(1 = load MtoA first, so lights carry aiExposure / aiNormalize / aiUseColorTemperature),
SILICA_VP_SPP (viewport and final samples, default 64), SILICA_VP_KEEP (1: keep both images of
each comparison as float16 .npy in sheets/, ~30 MB each), CYCLES_HYDRA_SNAPSHOT_DIR,
CYCLES_HYDRA_TIMING_LOG. Results: $SILICA_VP_OUT/results.json, sheets/*.png, events.jsonl.
Diagnosis only (the project notes, 24 Nov 2026, light icons): SILICA_VP_PREFIX_ICONS=1 leaves Show > Lights
after File > New / Open as Maya set it (Moldavite before 32c4a64), SILICA_VP_NO_LOCK=1 skips the
locked sampling pattern (the harness before 32c4a64); SILICA_VP_ICON_CASES and
SILICA_VP_ICON_EXTRA_LIGHTS for the icons step.
"""

from __future__ import annotations

import json
import math
import re
import os
import shutil
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import mkdtemp

from maya import cmds, mel
import maya.api.OpenMaya as om
import maya.OpenMayaUI as omui
from PySide6 import QtCore

PROJECT = Path(os.environ["SILICA_VP_PROJECT"])
sys.path[:0] = [str(PROJECT / "tests"), str(PROJECT / "maya_scripts")]

import numpy as np  # noqa: E402

OUT = Path(os.environ["SILICA_VP_OUT"])
SNAP_DIR = Path(os.environ["CYCLES_HYDRA_SNAPSHOT_DIR"])
TIMING = Path(os.environ["CYCLES_HYDRA_TIMING_LOG"])
STEPS = [s for s in os.environ.get("SILICA_VP_STEPS", "wiring,rslayout,look,lights,dome,camera,curves,objects,motion,open,displaced,latency").split(",") if s]
SPP_SQRT = int(round(math.sqrt(int(os.environ.get("SILICA_VP_SPP", "64")))))
EDIT_WINDOW = float(os.environ.get("SILICA_VP_EDIT_WINDOW", "6"))
CONVERGE_TIMEOUT = float(os.environ.get("SILICA_VP_TIMEOUT", "90"))
RESULTS: dict = {"steps": STEPS, "spp": SPP_SQRT * SPP_SQRT, "errors": []}
STATE: dict = {"post": [], "callbacks": []}

(OUT / "sheets").mkdir(parents=True, exist_ok=True)


class _Tee:
    """Maya's Python output (the Script Editor) also into OUT/python.log."""

    def __init__(self, stream, path):
        self.stream, self.file = stream, open(path, "a", buffering=1)

    def write(self, text):
        self.file.write(text)
        return self.stream.write(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


sys.stdout = _Tee(sys.stdout, OUT / "python.log")
sys.stderr = _Tee(sys.stderr, OUT / "python.log")


def log(event, **fields):
    fields.update(event=event, wall=round(time.time(), 4))
    with (OUT / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(fields, default=str) + "\n")


def save():
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=1, default=str))


# --------------------------------------------------------------------------- logs

def timing_lines(after: float) -> list[dict]:
    """The images hdCycles handed to Hydra after a time (the log's "draw" lines, the draws that read
    them, are left to analyze_cycles_viewport.py)."""
    if not TIMING.is_file():
        return []
    rows = []
    for line in TIMING.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row["wall"] > after and row.get("kind") != "draw":
            rows.append(row)
    return rows


def draw_timing_lines(after: float) -> list[dict]:
    """The per-redraw HdCyclesRenderPass::_Execute lines emitted after `after`."""
    if not TIMING.is_file():
        return []
    rows = []
    for line in TIMING.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row["wall"] > after and row.get("kind") == "draw":
            rows.append(row)
    return rows


def snapshots(after: float) -> list[dict]:
    index = SNAP_DIR / "snapshots.jsonl"
    if not index.is_file():
        return []
    rows = []
    for line in index.read_text().splitlines():
        try:  # hdCycles may be appending the last line
            rows.append(json.loads(line))
        except ValueError:
            pass
    return [r for r in rows if r["wall"] > after]


def converged_after(t_edit: float, requested: int | None = None, *, min_samples: int | None = None):
    """The first snapshot written at exactly the requested sample count after t_edit (min_samples, or
    requested, or the test's samples): a render cut short by a reset also writes a 'final' line."""
    rows = timing_lines(t_edit)
    expected = min_samples if min_samples is not None else requested if requested is not None else SPP_SQRT * SPP_SQRT
    final = next((r for r in rows if r["kind"] == "final" and r["sample"] == expected), None)
    if final is None:
        return None
    # The snapshot is written right after its 'final' line (an earlier image's snapshot is older).
    snap = next((s for s in snapshots(final["wall"] - 1e-4) if s["sample"] == expected), None)
    return (final, snap) if snap else None


def read_pfm(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        kind = stream.readline().strip()
        w, h = map(int, stream.readline().split())
        scale = float(stream.readline())
        channels = 3 if kind == b"PF" else 1
        data = np.frombuffer(stream.read(), dtype="<f4" if scale < 0 else ">f4").reshape(h, w, channels)
    return np.ascontiguousarray(data[::-1]).astype(np.float64)  # top row first


def read_exr(path: Path) -> np.ndarray:
    """The EXR's RGB, converted in horizontal strips below 64 MiB each: OpenImageIO's PFM writer
    (oiiotool 2.6.3 and 3.1.16) rolls the rows of a larger float RGB image (a 3918x2008 final by 536
    rows; checked against a pure-Python EXR decode, 28 Nov 2026), which made open_textures fail."""
    import silica_maya as silica

    return silica.pipeline.read_exr_pixels(path, silica._find_tool("oiiotool")).astype(np.float64)


def luminance(rgb: np.ndarray) -> np.ndarray:
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def compare(view: np.ndarray, final: np.ndarray) -> dict:
    """Brightness and structure of the viewport image against the final frame."""
    lv, lf = luminance(view), luminance(final)
    out = {"view_mean_rgb": [round(float(v), 5) for v in view.reshape(-1, 3).mean(0)],
           "final_mean_rgb": [round(float(v), 5) for v in final.reshape(-1, 3).mean(0)],
           "mean_ratio": round(float(lv.mean() / max(lf.mean(), 1e-9)), 4)}
    h, w = lv.shape
    ratios = []
    for ty in range(8):
        for tx in range(8):
            sv = lv[ty * h // 8:(ty + 1) * h // 8, tx * w // 8:(tx + 1) * w // 8].mean()
            sf = lf[ty * h // 8:(ty + 1) * h // 8, tx * w // 8:(tx + 1) * w // 8].mean()
            if sf > 1e-3:
                ratios.append(sv / sf)
    out["tile_ratio_median"] = round(float(np.median(ratios)), 4) if ratios else None
    out["tile_ratio_p10_p90"] = ([round(float(np.percentile(ratios, 10)), 4), round(float(np.percentile(ratios, 90)), 4)]
                                 if ratios else None)
    a, b = np.log1p(lv * 50).ravel(), np.log1p(lf * 50).ravel()
    out["structure_corr"] = round(float(np.corrcoef(a, b)[0, 1]), 4) if a.std() > 0 and b.std() > 0 else None
    lit = lf > 1e-3
    out["pixels_within_10pct"] = round(float((np.abs(lv[lit] / lf[lit] - 1.0) < 0.1).mean()), 4) if lit.any() else None
    # The same after a 3x3 box filter: per-pixel sampling noise (fine bump detail at the viewport's
    # sample count) averages out, a real mismatch (missing displacement, wrong texture) does not.
    bv, bf = _box3(lv), _box3(lf)
    lit = bf > 1e-3
    out["pixels_within_10pct_box3"] = (round(float((np.abs(bv[lit] / bf[lit] - 1.0) < 0.1).mean()), 4)
                                       if lit.any() else None)
    return out


def _box3(img: np.ndarray) -> np.ndarray:
    """3x3 box filter of a 2-D image (edges repeated)."""
    padded = np.pad(img, 1, mode="edge")
    h, w = img.shape
    return sum(padded[y:y + h, x:x + w] for y in range(3) for x in range(3)) / 9.0


def write_sheet(name: str, left_image: np.ndarray, right_image: np.ndarray) -> None:
    """Two images side by side, downsampled for simple sRGB display."""
    import silica_maya as silica

    def small(img):
        step = max(1, img.shape[1] // 640)
        return img[::step, ::step]

    left, right = small(left_image), small(right_image)
    h = min(left.shape[0], right.shape[0])
    sheet = np.concatenate([left[:h], np.zeros((h, 8, 3)), right[:h]], axis=1)
    display = np.clip(sheet, 0, 1) ** (1 / 2.2)
    ppm = OUT / "sheets" / f"{name}.ppm"
    with ppm.open("wb") as stream:
        stream.write(f"P6\n{display.shape[1]} {display.shape[0]}\n255\n".encode())
        stream.write((display * 255 + 0.5).astype(np.uint8).tobytes())
    oiiotool = silica._find_tool("oiiotool")
    subprocess.run([oiiotool, str(ppm), "-o", str(ppm.with_suffix(".png"))], check=False, capture_output=True)
    ppm.unlink(missing_ok=True)


# --------------------------------------------------------------------------- scheduler

def run(generator):
    def step(value=None):
        try:
            request = generator.send(value)
        except StopIteration:
            finish()
            return
        except Exception:
            RESULTS["errors"].append(traceback.format_exc())
            log("error", text=traceback.format_exc())
            finish()
            return
        kind = request[0]
        if kind == "sleep":
            QtCore.QTimer.singleShot(int(request[1] * 1000), step)
        elif kind == "until":
            predicate, timeout = request[1], request[2]
            started = time.time()

            def poll():
                try:
                    result = predicate()
                except Exception:
                    result = None
                    RESULTS["errors"].append(traceback.format_exc())
                if result or time.time() - started > timeout:
                    step(result)
                else:
                    QtCore.QTimer.singleShot(50, poll)

            poll()

    step()


def finish():
    import maya.OpenMaya as om1

    for callback in STATE["callbacks"]:  # MUiMessage (API 1) ids
        try:
            om1.MMessage.removeCallback(callback)
        except Exception:
            pass
    for pfm in SNAP_DIR.glob("*.pfm"):
        pfm.unlink(missing_ok=True)
    RESULTS["redraws"] = len(STATE["post"])
    (OUT / "redraws.json").write_text(json.dumps({"post": STATE["post"]}))
    save()
    log("done")
    os._exit(0)


# --------------------------------------------------------------------------- scene helpers

def panel():
    return STATE["panel"]


def new_scene():
    import silica_maya as silica

    cmds.file(new=True, force=True)
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.renderEngine", 1)  # Cycles
    cmds.setAttr(f"{g}.pixelSamplesSqrt", SPP_SQRT)
    # Convergence checks require the full sample count; SILICA_VP_ADAPTIVE=1 keeps Moldavite's default
    # (adaptive on) for latency comparisons with runs before 3c5b696.
    cmds.setAttr(f"{g}.adaptiveSampling", os.environ.get("SILICA_VP_ADAPTIVE") == "1")
    cmds.setAttr(f"{g}.enableDenoise", False)  # compare raw images (the final EXR is not denoised)
    # Final stills seed from the frame since 24 Nov 2026; the viewport keeps seed 0. The locked
    # pattern gives both the same noise, so the per-pixel comparisons measure the look.
    if os.environ.get("SILICA_VP_NO_LOCK") != "1":  # diagnosis: the harness before 32c4a64
        cmds.setAttr(f"{g}.lockSamplingPattern", True)
    return g


def fresh_scene():
    """yield-able new_scene: File > New, then the deferred work after it (Moldavite's viewport back,
    MtoA's own later reset to Viewport 2.0 and Moldavite's guard turning it on again) before the
    scene is built. Objects made before that off-and-on can crash MayaHydra 0.8.3 on a later
    attribute change (the project notes, viewport V2 phase 2); a scene opened from a file or built by hand
    afterwards does not meet it."""
    g = new_scene()
    yield ("sleep", 2.5)
    return g


def look_through(cam):
    """Look through cam. The viewport frames as Maya's viewport (hdCycles conforms Moldavite's camera
    window with MayaHydra's Film Fit policy), the final frame at the viewport's pixel size as
    Arnold: the same window without overscan or 2D pan/zoom (the golden cameras have neither)."""
    cmds.lookThru(panel(), cam)


def settle_and_show():
    """yield-able: let deferred scene-change work run (MtoA switches the panel to Viewport 2.0
    after File > New; Moldavite's viewport comes back after it; Moldavite's light and material values
    and MayaHydra's mesh data such as UVs arrive), then show the scene in Cycles from a fresh
    start and stamp the edit time just before it, so the first finished image has it all."""
    import silica_maya as silica
    import silica_viewport as vp

    yield ("sleep", 0.8)
    if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
        RESULTS.setdefault("reactivated", []).append(STATE.get("scene_label"))
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
    yield ("sleep", 2.5)
    # Restart the render with a settings change, not by switching the panel off and on: MayaHydra
    # 0.8.3 can crash on a later Arnold light attribute change after an off/on (the project notes).
    # (The integrator seed resets the render; a sample count change only extends it.)
    seed = vp.setting_attr("cycles:integrator:seed")

    def set_seed(value):
        cmds.setAttr(f"defaultRenderGlobals.{seed}", value)
        mel.eval(f'mayaHydra -r "{vp.CYCLES_PLUGIN}" -updateRenderGlobals "{seed}";')
        cmds.refresh(force=True)

    set_seed(1)
    yield ("sleep", 0.3)
    mark_edit()
    set_seed(0)
    try:  # which Moldavite scene indices render now (an empty list: hdCycles without Moldavite's values)
        import silica_viewport_overrides as ov

        log("settled", scene=STATE.get("scene_label"), override=vp.panel_override(panel()),
            registry=ov.describe("", 3).strip())
    except Exception as exc:
        log("settled", scene=STATE.get("scene_label"), error=str(exc))


def converge(label, t_edit, requested=None, *, min_samples=None):
    """yield-able wait for the finished viewport image after t_edit."""
    result = yield ("until", lambda: converged_after(t_edit, requested, min_samples=min_samples), CONVERGE_TIMEOUT)
    log("converged" if result else "converge_timeout", label=label)
    return result


def final_render(label, cam, w, h, samples=None):
    import cycles_render

    out = OUT / "final" / label / "beauty.exr"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    exr = cycles_render.render_cycles_exr(output_exr=str(out), width=w, height=h, spp=samples or SPP_SQRT * SPP_SQRT,
                                          camera=cam, denoise_png=False, export_aovs=False,
                                          export_light_groups=False, keep_exr=True, write_aov_previews=False)
    log("final_render", label=label, seconds=round(time.time() - t0, 2))
    return Path(exr)


def view_vs_final(label, cam, sheet=True, before_final=None, samples=None, converged=None, regions=None):
    """yield-able: wait for the viewport, render the final frame at its size, compare. before_final:
    called between the two (a Render Settings change only the final frame follows)."""
    t_edit = STATE.get("t_edit", time.time())
    got = converged or (yield from converge(label, t_edit, samples))
    if not got:
        return {"label": label, "error": "viewport did not converge"}
    # Textures load asynchronously: a later finished image (the same scene with its textures)
    # replaces the first one.
    if converged is None:
        yield ("sleep", 1.5)
        requested = got[0]["sample"]
        later = [r for r in timing_lines(got[0]["wall"] + 1e-3) if r["kind"] == "final" and r["sample"] == requested]
        if later:
            newer = next((s for s in snapshots(later[-1]["wall"] - 1e-4) if s["sample"] == requested), None)
            if newer:
                (SNAP_DIR / got[1]["file"]).unlink(missing_ok=True)
                got = (later[-1], newer)
    final_row, snap = got
    view = read_pfm(SNAP_DIR / snap["file"])
    if before_final is not None:
        before_final()
    exr = final_render(label, cam, snap["w"], snap["h"], samples=samples)
    final = read_exr(exr)
    if os.environ.get("SILICA_VP_KEEP"):  # debugging: both images as .npy next to the sheets
        np.save(OUT / "sheets" / f"{label}.view.npy", view.astype(np.float16))
        np.save(OUT / "sheets" / f"{label}.final.npy", final.astype(np.float16))
    (SNAP_DIR / snap["file"]).unlink(missing_ok=True)  # ~60 MB each
    shutil.rmtree(exr.parent, ignore_errors=True)
    if final.shape != view.shape:
        return {"label": label, "error": f"size {view.shape} vs {final.shape}"}
    metrics = compare(view, final)
    if regions is not None:
        metrics["regions"] = {"viewport": regions(view), "final": regions(final)}
    metrics.update(label=label, size=[snap["w"], snap["h"]], view_samples=snap["sample"],
                   converge_s=round(final_row["wall"] - t_edit, 3))
    if sheet:
        write_sheet(label, view, final)
    return metrics


def mark_edit():
    STATE["t_edit"] = time.time()


# --------------------------------------------------------------------------- steps

def _layout_problems(page) -> tuple[list, list]:
    """Labels whose text is wider than the label, and rows that reach past the bottom of their layout."""
    from PySide6 import QtWidgets

    clipped, overflow = [], []
    for label in page.findChildren(QtWidgets.QLabel):
        if not label.isVisibleTo(page) or label.wordWrap() or not label.text().strip() or label.width() <= 0:
            continue
        need = label.fontMetrics().horizontalAdvance(label.text())
        have = label.contentsRect().width() - 2 * label.margin() - max(label.indent(), 0)
        if need > have + 1:
            clipped.append({"text": label.text(), "need": need, "have": have})
    for button in page.findChildren(QtWidgets.QAbstractButton):
        if button.isVisibleTo(page) and button.text().strip() and button.sizeHint().width() > button.width() + 1:
            clipped.append({"text": button.text(), "need": button.sizeHint().width(), "have": button.width()})
    for widget in page.findChildren(QtWidgets.QWidget):
        parent = widget.parentWidget()
        if (parent is None or not widget.isVisibleTo(page) or widget.height() <= 0
                or isinstance(parent, QtWidgets.QScrollArea) or parent.objectName() == "qt_scrollarea_viewport"):
            continue
        over = widget.geometry().bottom() - parent.rect().bottom()
        if over > 1:
            overflow.append({"widget": f"{type(widget).__name__}:{widget.objectName()}",
                             "parent": parent.objectName(), "px": over})
    return clipped, overflow


def step_rslayout():
    from PySide6 import QtWidgets
    from shiboken6 import isValid, wrapInstance

    keep = {}

    def renderer_tabs():
        # Keep the window wrapper alive: when it is collected, shiboken invalidates the child wrappers.
        ptr = omui.MQtUtil.findWindow("unifiedRenderGlobalsWindow")
        if not ptr:
            return None
        keep["window"] = window = wrapInstance(int(ptr), QtWidgets.QWidget)
        for tabs in window.findChildren(QtWidgets.QTabWidget):
            names = [tabs.tabText(i) for i in range(tabs.count())] if isValid(tabs) and tabs.isVisible() else []
            if "Common" in names and len(names) > 1:
                return tabs
        return None

    previous = cmds.getAttr("defaultRenderGlobals.currentRenderer")
    cmds.setAttr("defaultRenderGlobals.currentRenderer", "silica", type="string")
    mel.eval("unifiedRenderGlobalsWindow")
    record = RESULTS["rslayout"] = {}
    checks = RESULTS["rslayout_checks"] = {}
    tabs = yield ("until", renderer_tabs, 20)
    checks["rslayout_window"] = tabs is not None
    names = [tabs.tabText(i) for i in range(tabs.count())] if tabs is not None else []
    folder = OUT / "rslayout"
    folder.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        if name == "Common":  # Maya's own tab
            continue
        renderer_tabs().setCurrentIndex(index)
        yield ("sleep", 2.0)
        tabs = renderer_tabs()
        page = tabs.currentWidget() if tabs is not None and tabs.currentIndex() == index else None
        key = re.sub(r"\W+", "_", name.lower()).strip("_")
        if page is None:
            checks[f"rslayout_{key}_shown"] = False
            continue
        clipped, overflow = _layout_problems(page)
        record[name] = {"clipped": clipped, "overflow": overflow}
        checks[f"rslayout_{key}_labels_fit"] = not clipped
        checks[f"rslayout_{key}_rows_inside"] = not overflow
        areas = page.findChildren(QtWidgets.QScrollArea)
        (areas[0].widget() if areas and areas[0].widget() is not None else page).grab().save(str(folder / f"{key}.png"))
    cmds.deleteUI("unifiedRenderGlobalsWindow", window=True)
    cmds.setAttr("defaultRenderGlobals.currentRenderer", previous, type="string")

    # MayaHydra's "Maya to Hydra Settings" window for Hydra Cycles (option box of the panel's Renderer
    # menu). Our MayaHydra labels it with readable names; the settings' keys did not fit.
    override = "mayaHydraRenderOverride_HdCyclesPlugin"

    def hydra_window():
        ptr = omui.MQtUtil.findWindow(override + "OptionsWindow")
        if not ptr:
            return None
        keep["hydra"] = window = wrapInstance(int(ptr), QtWidgets.QWidget)
        return window

    if not cmds.pluginInfo("mayaHydra", q=True, loaded=True):
        cmds.loadPlugin("mayaHydra")
    mel.eval(override + "OptionBox")
    window = yield ("until", hydra_window, 10)
    checks["rslayout_hydra_window"] = window is not None
    if window is not None:
        window.resize(560, 1000)
        yield ("sleep", 1.5)
        window = hydra_window()
        clipped, overflow = _layout_problems(window)
        record["Hydra Cycles"] = {"clipped": clipped, "overflow": overflow}
        checks["rslayout_hydra_labels_fit"] = not clipped
        checks["rslayout_hydra_rows_inside"] = not overflow
        areas = window.findChildren(QtWidgets.QScrollArea)
        (areas[0].widget() if areas and areas[0].widget() is not None else window).grab().save(
            str(folder / "hydra_cycles.png"))
        cmds.deleteUI(override + "OptionsWindow", window=True)
    log("rslayout", **checks)
    save()


def step_wiring():
    import silica_maya as silica
    import silica_viewport as vp

    w = RESULTS["wiring"] = {"renderers": vp.available_renderers(),
                             "env": {k: os.environ.get(k) for k in ("CYCLES_DEVICE", "SILICA_CYCLES_DIR")}}
    w["module_has_cycles"] = vp.CYCLES_PLUGIN in w["renderers"]
    g = yield from fresh_scene()
    cam = __import__("golden_scenes").scene_materials(cmds, silica, OUT)
    look_through(cam)
    yield ("sleep", 0.8)  # MtoA's deferred File > New reset of the panel
    cmds.modelEditor(panel(), e=True, rendererOverrideName="")
    checks = w["checks"] = {}
    checks["toggle_on"] = silica.toggle_viewport_ipr() == vp.CYCLES_OVERRIDE
    attr = "defaultRenderGlobals." + vp.setting_attr("cycles:samples")
    checks["samples_pushed"] = cmds.getAttr(attr) == SPP_SQRT * SPP_SQRT
    mark_edit()
    yield ("sleep", 2.0)
    log("wiring_state", panels=vp.silica_panels(), state={k: str(v) for k, v in vp._STATE.items()})
    if SPP_SQRT == 3:
        cmds.setAttr(f"{g}.pixelSamplesSqrt", 2)  # exercise a real sample change even at 9 spp
    yield ("sleep", 2.0)
    mark_edit()
    cmds.setAttr(f"{g}.pixelSamplesSqrt", 3)
    yield ("sleep", 0.5)
    checks["settings_follow"] = cmds.getAttr(attr) == 9
    got = yield from converge("wiring_samples", STATE["t_edit"], min_samples=9)
    cmds.setAttr(f"{g}.pixelSamplesSqrt", SPP_SQRT)
    yield ("sleep", 0.6)
    count = got[0]["sample"] if got else None
    w["delegate_samples"] = count
    checks["delegate_samples_9"] = count == 9
    checks["toggle_off_to_vp2"] = silica.toggle_viewport_ipr() == ""
    checks["light_icons_restored"] = bool(cmds.modelEditor(panel(), q=True, lights=True))
    storm = "mayaHydraRenderOverride_HdStormRendererPlugin"
    cmds.modelEditor(panel(), e=True, lights=False)  # MayaHydra crashes on light icons (silica_viewport)
    cmds.modelEditor(panel(), e=True, rendererOverrideName=storm)
    silica.toggle_viewport_ipr()
    checks["light_icons_hidden_while_on"] = not cmds.modelEditor(panel(), q=True, lights=True)
    checks["toggle_off_restores_storm"] = silica.toggle_viewport_ipr() == storm
    cmds.modelEditor(panel(), e=True, rendererOverrideName="")
    cmds.modelEditor(panel(), e=True, lights=True)
    log("wiring", **checks)
    save()


def step_look():
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden

    RESULTS["look"] = []
    for name in ("materials", "lights", "textures", "motion_dof", "instancing_curves"):
        STATE["scene_label"] = f"golden_{name}"
        yield from fresh_scene()
        builder = golden.SCENES[name][0]
        cam = builder(cmds, silica, OUT)
        look_through(cam)
        # File > New without MtoA keeps the Hydra panel and turned Show > Lights back on; the
        # golden_lights spot / point icons then crashed MayaHydra 0.8.3 (UpdateFromDelta).
        # Only a panel that kept Moldavite's viewport through File > New (the first scene's panel is
        # still Viewport 2.0 here; activate() hides the icons when it turns the viewport on).
        if vp.panel_override(panel()) == vp.CYCLES_OVERRIDE:
            checks = RESULTS.setdefault("look_checks", {})
            checks["light_icons_off_after_new"] = (checks.get("light_icons_off_after_new", True)
                                                   and not cmds.modelEditor(panel(), q=True, lights=True))
        yield from settle_and_show()
        if name == "instancing_curves":  # Moldavite's strands are there when the image is made
            import silica_viewport_overrides as ov

            listing = ov.describe(f"{ov.SILICA_ROOT}/curves", 2)
            drawn = sum(1 for line in listing.splitlines() if line.endswith(" basisCurves"))
            log("look_curves", drawn=drawn, known=len(ov._STATE["curves"]), active=ov._STATE["active"],
                state=ov.describe("", 3).strip())
        result = yield from view_vs_final(f"golden_{name}", cam)
        if name == "instancing_curves":  # judged on the image: hdCycles drew the strands
            RESULTS.setdefault("curve_checks", {})["look_curves_drawn"] = abs((result.get("mean_ratio") or 0) - 1) < 0.02
        RESULTS["look"].append(result)
        log("look", **result)
        save()
    # A material changed while the viewport shows it: Moldavite's network follows.
    STATE["scene_label"] = "golden_materials_live_edit"
    yield from fresh_scene()
    cam = golden.SCENES["materials"][0](cmds, silica, OUT)
    look_through(cam)
    yield from settle_and_show()
    yield from converge("golden_materials_live_edit_before", STATE["t_edit"])
    plastic = [s for s in cmds.ls(type="openPBRSurface") if s.startswith("Plastic")][0]
    cmds.setAttr(f"{plastic}.baseColor", 0.1, 0.8, 0.2, type="double3")
    cmds.setAttr(f"{plastic}.transmissionWeight", 0.5)
    mark_edit()
    result = yield from view_vs_final("golden_materials_live_edit", cam)
    RESULTS["look"].append(result)
    log("look", **result)
    save()
    yield from _look_no_lights()


def _black(result) -> bool:
    """Both images black: no light, and no grey fallback sky in the viewport (stock hdCycles adds
    one, 0.5, to a scene without lights; the final frame and Arnold render it black)."""
    return (not result.get("error") and max(result["view_mean_rgb"]) < 1e-4
            and max(result["final_mean_rgb"]) < 1e-4)


def _look_no_lights():
    """yield-able: a scene without lights, a light added while the viewport shows it, then deleted."""
    checks = RESULTS.setdefault("look_checks", {})

    def record(result):
        RESULTS["look"].append(result)
        log("look", **result)
        save()
        return result

    STATE["scene_label"] = "no_lights"
    yield from fresh_scene()
    cam = _grey_stage()
    look_through(cam)
    yield from settle_and_show()
    result = record((yield from view_vs_final("no_lights", cam, sheet=False)))
    checks["no_lights_black"] = _black(result)
    shape = cmds.directionalLight(name="Key")
    light = cmds.listRelatives(shape, parent=True, fullPath=True)[0]
    cmds.rotate(-55, 0, 0, light)
    mark_edit()
    result = record((yield from view_vs_final("no_lights_light_added", cam)))
    checks["no_lights_light_added"] = not result.get("error") and abs((result.get("mean_ratio") or 0) - 1) < 0.02
    cmds.delete(light)
    mark_edit()
    result = record((yield from view_vs_final("no_lights_light_deleted", cam, sheet=False)))
    checks["no_lights_light_deleted_black"] = _black(result)
    log("look_checks", **checks)
    save()


def step_open():
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden

    RESULTS["open"] = []
    checks = RESULTS.setdefault("open_checks", {})
    STATE["scene_label"] = "open_textures_before"
    yield from fresh_scene()
    cam = golden.SCENES["textures"][0](cmds, silica, OUT)
    # The viewport on before the open (this step can run alone): the open must keep it.
    look_through(cam)
    yield from settle_and_show()
    STATE["scene_label"] = "open_textures"
    path = OUT / "open_textures.ma"
    cmds.file(rename=str(path))
    cmds.file(save=True, type="mayaAscii", force=True)
    cmds.file(str(path), open=True, force=True)
    yield ("sleep", 2.5)  # Moldavite's deferred work after the open (Textured toggle or round trip)
    # Moldavite itself must have kept (or brought back) the viewport: settle_and_show() below would
    # quietly turn it back on and hide a failed restore.
    checks["open_viewport_kept"] = vp.panel_override(panel()) == vp.CYCLES_OVERRIDE
    look_through(cam)
    yield from settle_and_show()
    checks["open_viewport_kept"] = (checks["open_viewport_kept"]
                                    and "open_textures" not in RESULTS.get("reactivated", []))
    result = yield from view_vs_final("open_textures", cam)
    RESULTS["open"].append(result)
    log("open", **result)
    checks["open_textures"] = (not result.get("error") and abs((result.get("mean_ratio") or 0) - 1) < 0.02
                               and (result.get("structure_corr") or 0) > 0.99)
    save()

    STATE["scene_label"] = "open_heavy"
    yield from fresh_scene()
    cam = heavy_scene()
    path = OUT / "open_heavy.ma"
    cmds.file(rename=str(path))
    cmds.file(save=True, type="mayaAscii", force=True)
    look_through(cam)
    yield from settle_and_show()
    yield from converge("open_heavy_before", STATE["t_edit"])
    t_open = time.time()
    cmds.file(str(path), open=True, force=True)
    loaded = time.time() - t_open
    # Count only images Cycles finished after Moldavite's restore (the Textured toggle or the
    # Viewport 2.0 round trip): an image from before it can lack the scene's UVs.
    restored = yield ("until", lambda: vp._STATE.get("restored_at", 0) > t_open, 30)
    restored_at = vp._STATE.get("restored_at", 0) if restored else None
    checks["open_heavy_restored"] = bool(restored)
    checks["open_heavy_viewport_kept"] = vp.panel_override(panel()) == vp.CYCLES_OVERRIDE
    got = yield from converge("open_heavy", restored_at or t_open)
    rows = timing_lines(t_open)
    timing = {"label": "open_heavy", "load_s": round(loaded, 3),
              "restored_s": round(restored_at - t_open, 3) if restored_at else None,
              "first_image_s": round(rows[0]["wall"] - t_open, 3) if rows else None,
              "converged_s": round(got[0]["wall"] - t_open, 3) if got else None,
              "camera": cmds.modelPanel(panel(), q=True, camera=True),
              "round_trip": os.environ.get("SILICA_VIEWPORT_VP2_ROUND_TRIP") == "1"}
    RESULTS["open_timing"] = timing
    log("open_timing", **timing)
    checks["open_heavy_converged"] = bool(got)
    log("open_checks", **checks)
    save()


def step_scene():
    import silica_maya as silica
    from analyze_cycles_viewport import idle_restart_evidence
    from production_scene_check import LocalTextures, within

    raw = os.environ.get("SILICA_VP_SCENE")
    if not raw:
        raise ValueError("The scene step requires SILICA_VP_SCENE=/path/to/scene.ma")
    source = Path(raw).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in (".ma", ".mb"):
        raise ValueError(f"Expected a Maya scene file: {source}")
    output = OUT.resolve()
    if within(output, source.parent) or within(output, (Path.home() / "Documents").resolve()):
        raise ValueError("The scene step needs an output directory outside the scene folder and ~/Documents.")
    work = Path(mkdtemp(prefix="scene-", dir=output))
    copy = work / source.name
    shutil.copyfile(source, copy)
    STATE["scene_label"] = "production_scene"
    if os.environ.get("SILICA_VP_GPU_DEFORMER") == "0":  # diagnosis: Maya's GPU Override (OpenCL) off
        cmds.evaluator(name="deformer", enable=False)
        RESULTS.setdefault("scene_env", {})["gpu_deformer"] = False
    cmds.file(str(copy), open=True, force=True, executeScriptNodes=False, prompt=False, ignoreVersion=True)
    local = LocalTextures(cmds, source, work / "textures")
    local.retarget_file_nodes()
    camera = silica.resolve_render_camera()
    frame = cmds.currentTime(q=True)
    silica.set_render_engine("cycles")
    cmds.setAttr(f"{silica.ensure_globals_node()}.adaptiveSampling", False)
    cfg = silica.read_render_settings()
    samples = cfg["spp"]
    result = RESULTS["scene"] = {"source": str(source), "copy": str(copy), "camera": camera, "frame": frame,
                                 "spp": samples, "denoise": cfg["denoise"], "motion_blur": cfg["enable_motion_blur"],
                                 "adaptive": cfg["adaptive"], "shutter": cfg["shutter"], "scratch_tree": str(local.scratch),
                                 "timing_log": str(TIMING), "frames": []}
    look_through(camera)
    yield from settle_and_show()
    opened_at = STATE["t_edit"]
    initial = yield from converge("production_scene", opened_at, samples)
    result["opened_frame"] = scene_image_timing(opened_at, initial)
    if initial:
        idle_start = initial[0]["wall"]
        yield ("sleep", 10)
        idle_end = time.time()
        result.update(idle_start_wall=idle_start, idle_end_wall=idle_end, idle_seconds=round(idle_end - idle_start, 3),
                      **idle_restart_evidence(timing_lines(idle_start), idle_start, idle_end))
        log("scene_idle", frame=frame, idle_seconds=result["idle_seconds"], idle_restarts=result["idle_restarts"])
        save()
        try:
            with ExitStack() as stack:
                local.install(stack)
                result["view_vs_final"] = yield from view_vs_final(
                    "production_scene", camera, samples=samples, converged=initial)
        except Exception as exc:
            result["view_vs_final"] = {"error": str(exc), "traceback": traceback.format_exc()}
    else:
        result["view_vs_final"] = {"error": "viewport did not converge"}
    log("scene_comparison", frame=frame, **result["view_vs_final"])
    save()

    for offset in range(1, 11):
        target = frame + offset
        label = f"production_scene_{offset:02d}"
        changed, _, rig_eval = scene_frame_change(label, target)
        got = yield from converge(label, changed, samples)
        timing = {"label": label, "frame": target, "frame_change_wall": changed, "rig_evaluation_s": rig_eval,
                  **scene_image_timing(changed, got)}
        result["frames"].append(timing)
        log("scene_frame_timing", **timing)
        save()

    last = frame + 10
    targets = [last + offset for offset in (-1, -2, -3, -4, -5, -4, -3, -2, -1, 0)]
    edits = []
    for index, target in enumerate(targets):
        changed, scrub_end, rig_eval = scene_frame_change("production_scene_scrub", target)
        edits.append({"frame": target, "frame_change_wall": changed, "rig_evaluation_s": rig_eval})
        if index < len(targets) - 1:
            yield ("sleep", 0.05)
    got = yield from converge("production_scene_scrub", changed, samples)
    result["scrub"] = {"edits": edits, "end_wall": scrub_end, **scene_image_timing(scrub_end, got)}
    log("scene_scrub_timing", **result["scrub"])
    save()


def _view_flags():
    target = panel()
    import silica_viewport as vp

    return {"override": vp.panel_override(target), "lights": cmds.modelEditor(target, q=True, lights=True),
            "joints": cmds.modelEditor(target, q=True, joints=True),
            "gpu_deformer": cmds.evaluator(name="deformer", q=True, enable=True),
            "em_mode": cmds.evaluationManager(q=True, mode=True)}


def step_crashiso():
    """Diagnosis only (crash isolation on a production scene): open SILICA_VP_SCENE in Viewport 2.0, then
    show it with SILICA_VP_ISO_RENDERER (vp2: never leave Viewport 2.0; storm: MayaHydra Storm with light
    icons hidden as Moldavite hides them; cycles: Moldavite's Cycles viewport), Maya's GPU Override per
    SILICA_VP_GPU_DEFORMER (0 off, else on) and the evaluation mode per SILICA_VP_ISO_EVAL (dg / parallel),
    then refresh and step ten frames forward and back. Each action is logged before it runs."""
    import silica_maya as silica
    import silica_viewport as vp
    from production_scene_check import LocalTextures

    renderer = os.environ.get("SILICA_VP_ISO_RENDERER", "cycles")
    if renderer not in ("vp2", "storm", "cycles"):
        raise ValueError(f"SILICA_VP_ISO_RENDERER must be vp2, storm or cycles, not {renderer!r}")
    gpu = os.environ.get("SILICA_VP_GPU_DEFORMER", "1") != "0"
    mode = os.environ.get("SILICA_VP_ISO_EVAL", "parallel")
    source = Path(os.environ["SILICA_VP_SCENE"]).expanduser().resolve(strict=True)
    work = Path(mkdtemp(prefix="scene-", dir=OUT.resolve()))
    copy = work / source.name
    shutil.copyfile(source, copy)
    STATE["scene_label"] = "crashiso"
    result = RESULTS["crashiso"] = {"renderer": renderer, "eval_requested": mode, "gpu_requested": gpu,
                                    "defaults": _view_flags(), "copy": str(copy),
                                    "mayahydra": cmds.pluginInfo("mayaHydra", q=True, path=True),
                                    "mayahydra_env": {k: v for k, v in os.environ.items() if k.startswith("MAYA_HYDRA_SILICA")}}
    cmds.evaluationManager(mode="off" if mode == "dg" else "parallel")
    cmds.evaluator(name="deformer", enable=gpu)
    result["set"] = _view_flags()
    log("iso_setup", **result)
    save()
    log("iso_open_start")
    cmds.file(str(copy), open=True, force=True, executeScriptNodes=False, prompt=False, ignoreVersion=True)
    result["after_open"] = _view_flags()
    log("iso_open_done", **result["after_open"])
    save()
    LocalTextures(cmds, source, work / "textures").retarget_file_nodes()
    look_through(silica.resolve_render_camera())
    # "", nojoints, polys (polygon meshes only); joints / joints+lights: shown again after the switch;
    # keepjoints / keeplights / keepboth: Moldavite's PANEL_FLAGS (and the Storm case) leave joints /
    # light icons on, so they are on at the first Hydra redraw (past Moldavite's safeguard, to reproduce
    # MayaHydra's render item crash).
    show = os.environ.get("SILICA_VP_ISO_SHOW", "")
    if show == "nojoints":
        cmds.modelEditor(panel(), e=True, joints=False)
    elif show == "polys":
        cmds.modelEditor(panel(), e=True, allObjects=False)
        cmds.modelEditor(panel(), e=True, polymeshes=True)
    elif show in ("keepjoints", "keeplights", "keepboth"):
        kept = {"keepjoints": ("joints",), "keeplights": ("lights",), "keepboth": ("joints", "lights")}[show]
        vp.PANEL_FLAGS = {**vp.PANEL_FLAGS, **{flag: True for flag in kept}}
        cmds.modelEditor(panel(), e=True, **{flag: True for flag in kept})
    elif show not in ("", "joints", "joints+lights"):
        raise ValueError(f"SILICA_VP_ISO_SHOW must be nojoints, polys, joints, joints+lights, keepjoints, "
                         f"keeplights or keepboth, not {show!r}")
    result["show"] = show
    yield ("sleep", 1.0)
    log("iso_vp2_refresh", show=show, **_view_flags())
    cmds.refresh(force=True)
    yield ("sleep", 1.0)
    storm = "mayaHydraRenderOverride_HdStormRendererPlugin"
    if renderer == "cycles":
        silica.set_render_engine("cycles")
        log("iso_activate", target=vp.CYCLES_OVERRIDE, **_view_flags())
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
    elif renderer == "storm":
        if show not in ("keeplights", "keepboth"):
            cmds.modelEditor(panel(), e=True, lights=False)  # as Moldavite's Cycles viewport (MayaHydra light icons)
        log("iso_activate", target=storm, **_view_flags())
        cmds.modelEditor(panel(), e=True, rendererOverrideName=storm)
    if show in ("joints", "joints+lights"):
        cmds.modelEditor(panel(), e=True, joints=True, **({"lights": True} if show == "joints+lights" else {}))
    result["active"] = _view_flags()
    log("iso_active", **result["active"])
    save()
    for index in range(3):
        log("iso_refresh", index=index)
        cmds.refresh(force=True)
        yield ("sleep", 1.0)
    frame = cmds.currentTime(q=True)
    targets = [frame + offset for offset in range(1, 11)] + [frame + offset for offset in range(9, -1, -1)]
    for target in targets:
        log("iso_frame", frame=target)
        cmds.currentTime(target, edit=True)
        cmds.refresh(force=True)
        yield ("sleep", 0.4)
    yield ("sleep", 5.0)
    result["end"] = _view_flags()
    import maya.api.OpenMayaUI as omui2

    image = om.MImage()
    omui2.M3dView.active3dView().readColorBuffer(image, True)
    image.writeToFile(str(OUT / "iso_view.png"), "png")
    log("iso_done", **result["end"])
    save()


def step_skystress():
    """Diagnosis only (3 Dec city scene crash): crashiso's open and Cycles viewport, then the user's
    actions of that night while it renders: viewport denoiser OIDN <-> MetalFX, an extra ambient light,
    sun moves, selection, a second Physical Sky & Sun rig and deleting the first. Each action is logged
    and saved before it runs, so a crash names the last one."""
    import silica_maya as silica

    yield from step_crashiso()
    STATE["scene_label"] = "skystress"
    work = Path(RESULTS["crashiso"]["copy"]).parent
    cmds.workspace(str(work), openWorkspace=True)
    g = silica.ensure_globals_node()
    meshes = (cmds.ls(type="mesh", long=True) or [])[:200]
    rig = "Silica_PhysicalSky_Rig" if cmds.objExists("Silica_PhysicalSky_Rig") else None
    done = RESULTS["skystress"] = {"actions": 0}

    def act(name, fn):
        log("stress_action", name=name)
        save()
        fn()
        cmds.refresh(force=True)
        done["actions"] += 1
        done["last"] = name

    for rnd in range(3):
        act(f"r{rnd}_denoiser_oidn", lambda: cmds.setAttr(f"{g}.viewportDenoiser", 0))
        yield ("sleep", 2.0)
        act(f"r{rnd}_denoiser_metalfx", lambda: cmds.setAttr(f"{g}.viewportDenoiser", 1))
        yield ("sleep", 3.0)
        holder = {}
        act(f"r{rnd}_add_ambient", lambda: holder.update(amb=cmds.ambientLight(intensity=0.3)))
        yield ("sleep", 3.0)
        for i in range(3):
            sun = cmds.ls("Silica_PhysicalSun*", type="transform") or []
            if sun:
                act(f"r{rnd}_sun_move{i}", lambda s=sun[0]: cmds.setAttr(f"{s}.rotateX", cmds.getAttr(f"{s}.rotateX") - 4.0))
                yield ("sleep", 1.0)
        act(f"r{rnd}_select", lambda: cmds.select(meshes[:50], replace=True))
        yield ("sleep", 1.0)
        act(f"r{rnd}_select_clear", lambda: cmds.select(clear=True))
        yield ("sleep", 1.0)
        made = {}
        act(f"r{rnd}_new_sky_rig", lambda: made.update(silica.create_physical_sky_sun(elevation=20.0 + 10.0 * rnd)))
        yield ("sleep", 3.0)
        if rig and cmds.objExists(rig):
            act(f"r{rnd}_delete_old_rig", lambda r=rig: cmds.delete(r))
            yield ("sleep", 3.0)
        rig = made.get("rig")
        amb = holder.get("amb")
        if amb and cmds.objExists(amb):
            act(f"r{rnd}_delete_ambient", lambda a=amb: cmds.delete(cmds.listRelatives(a, parent=True) or a))
            yield ("sleep", 2.0)
    yield ("sleep", 5.0)
    log("skystress_done", **done)
    save()


def scene_frame_change(label, frame):
    changed = time.time()
    started = time.monotonic()
    cmds.currentTime(frame, edit=True)
    rig_eval = round(time.monotonic() - started, 4)
    ended = time.time()
    log("scene_frame_change", label=label, frame=frame, frame_change_wall=changed, rig_evaluation_s=rig_eval)
    return changed, ended, rig_eval


def scene_image_timing(changed, got):
    rows = timing_lines(changed)
    return {"first_image_s": round(rows[0]["wall"] - changed, 3) if rows else None,
            "converged_s": round(max(0, got[0]["wall"] - changed), 3) if got else None,
            "samples": got[0]["sample"] if got else None, "status": "ok" if got else "timed out"}


def _icons_scene():
    from golden_scenes import _camera

    ground = cmds.polyPlane(name="Ground", width=20, height=20)[0]
    cmds.move(0, -1, 0, ground)
    cmds.polySphere(name="Ball")
    spot = cmds.spotLight(name="Spot", coneAngle=35, penumbra=8)
    spot = cmds.listRelatives(spot, parent=True, fullPath=True)[0]
    cmds.move(-2.5, 3.5, 2.5, spot)
    cmds.rotate(-50, -40, 0, spot)
    point = cmds.pointLight(name="Point")
    cmds.move(4.5, 0.5, 2.0, cmds.listRelatives(point, parent=True, fullPath=True)[0])
    # More icon shapes (SILICA_VP_ICON_EXTRA_LIGHTS, e.g. "areaLight,directionalLight"): the
    # golden_lights scene that crashed after File > New also had an area light.
    for kind in filter(None, (k.strip() for k in os.environ.get("SILICA_VP_ICON_EXTRA_LIGHTS", "").split(","))):
        extra = cmds.shadingNode(kind, asLight=True, name=f"Extra_{kind}")
        extra = (cmds.listRelatives(extra, parent=True, fullPath=True) or [extra])[0]
        cmds.move(0.0, 4.5, 3.0, extra)
        cmds.rotate(-70, 0, 0, extra)
    # A wider view than the golden lights scene keeps both icons in frame.
    cam = _camera(cmds, name="IconsCam", pos=(0.0, 2.4, 12.0), rot=(-10.0, 0.0, 0.0), focal=28.0)
    cmds.select(clear=True)
    return cam, spot


def _icons_saved_ui(path, cycles, *, enable_lights):
    """Inspect the saved panel configuration and optionally enable its model editor light icons."""
    scene = path.read_bytes()
    # Maya ASCII writes node declarations at the left margin and their attributes (including
    # the quoted fragments of the MEL script) on indented lines.
    match = re.search(rb'^createNode script -n "uiConfigurationScriptNode";'
                      rb'(?:\r?\n[ \t]+[^\r\n]*)*', scene, re.MULTILINE)
    info = {"block_found": match is not None, "mentions_cycles_override": False,
            "lights_replacements": 0}
    if match is None:
        return info

    block = match[0]
    info["mentions_cycles_override"] = b"rendererOverrideName" in block or cycles.encode() in block
    if not enable_lights:
        return info

    def enable_model_editor_lights(command):
        updated, count = re.subn(rb'(?:(?<!\S)|(?<=\\n)|(?<=[ \t]"))'
                                 rb'(-lights[ \t]+)0(?=[ \t;\r\n]|\\+n|$)',
                                 rb'\g<1>1', command[0])
        info["lights_replacements"] += count
        return updated

    # The MEL contains escaped newlines, including double escapes in embedded panel presets.
    updated = re.sub(rb"(?:\b|(?<=\\n))modelEditor[ \t]+[^;]*;", enable_model_editor_lights, block)
    if info["lights_replacements"]:
        path.write_bytes(scene[:match.start()] + updated + scene[match.end():])
    return info


def _exercise_icons(spot):
    for _ in range(8):
        cmds.refresh(force=True)
        yield ("sleep", 0.5)
    cmds.select(spot, replace=True)
    cmds.move(0.3, 0.0, 0.0, spot, relative=True)
    cmds.refresh(force=True)
    yield ("sleep", 1.5)
    cmds.select(clear=True)
    cmds.refresh(force=True)
    yield ("sleep", 1.0)


@contextmanager
def _watch_icon_flags(target, result, *messages):
    import silica_viewport as vp

    flags = result["flags"] = []
    change_number = 0

    def record(number, when):
        # Keep the saved-open record format, with "open" numbering the scene changes in the case.
        flags.append({"open": number, "when": when, "lights": cmds.modelEditor(target, q=True, lights=True),
                      "override": vp.panel_override(target), "t": time.time()})
        save()

    def after_change(when):
        def callback(*_args):
            nonlocal change_number
            change_number += 1
            record(change_number, when)
            # Normal priority runs ahead of Moldavite's lowest-priority restore.
            cmds.evalDeferred(lambda n=change_number: record(n, "first_idle"))

        return callback

    def settle():
        number = change_number
        yield ("sleep", 0.3)
        record(number, "0.3s")
        yield ("sleep", 2.2)
        record(number, "2.5s")

    callbacks = []
    try:
        for when in messages:
            callbacks.append(om.MSceneMessage.addCallback(getattr(om.MSceneMessage, when), after_change(when)))
        yield settle
    finally:
        for callback in callbacks:
            om.MMessage.removeCallback(callback)


def _icons_open_saved(name, target, cycles, result):
    import silica_maya as silica
    import silica_viewport as vp

    from_vp2 = name == "open_saved_vp2"
    if from_vp2:
        vp.deactivate(target, restore=False)
    elif vp.panel_override(target) != cycles:
        silica.activate_viewport(cycles, target)
    yield from fresh_scene()
    if not from_vp2:
        cmds.modelEditor(target, e=True, lights=False)
    cam, _ = _icons_scene()
    look_through(cam)
    if from_vp2:
        cmds.modelEditor(target, e=True, lights=True)
        cmds.refresh(force=True)
    else:
        yield from settle_and_show()

    path = OUT / ("icons_saved_vp2.ma" if from_vp2 else "icons_saved_cycles.ma")
    cmds.file(rename=str(path))
    cmds.file(uiConfiguration=True)  # Maya 2027 startup/initPanels.mel uses this save setting.
    cmds.file(save=True, type="mayaAscii", force=True)
    result["ui_configuration"] = {"save_enabled": True,
                                  **_icons_saved_ui(path, cycles, enable_lights=not from_vp2)}
    save()

    yield from fresh_scene()
    if vp.panel_override(target) != cycles:
        silica.activate_viewport(cycles, target)
    yield ("sleep", 2.5)

    options = ("useScenePanelConfig", "useSaveScenePanelConfig")
    result["option_vars_before"] = {option: cmds.optionVar(q=option) for option in options}
    def mel_global(global_name):
        try:  # recorded only; a MEL quirk here must not stop the case before its opens
            return mel.eval(f"global int ${global_name}; $silicaIconsPrevious = ${global_name};")
        except RuntimeError as exc:
            return f"unread: {exc}"

    result["mel_globals_before"] = {global_name: mel_global(global_name)
                                    for global_name in ("gUseScenePanelConfig", "gUseSaveScenePanelConfig")}
    for option in options:
        cmds.optionVar(iv=(option, 1))
    mel.eval("global int $gUseScenePanelConfig; $gUseScenePanelConfig = 1; "
             "global int $gUseSaveScenePanelConfig; $gUseSaveScenePanelConfig = 1;")
    # Match Maya's Restore Saved Layouts preference (startup/createPrefWndUI.mel).
    cmds.file(uiLoadConfiguration=True)

    started = time.monotonic()
    with _watch_icon_flags(target, result, "kAfterOpen") as settle:
        for open_number in (1, 2):
            if vp.panel_override(target) != cycles:
                # The previous observation is complete. Start this open in Cycles.
                result.setdefault("reactivated_before_open", []).append(open_number)
                save()
                silica.activate_viewport(cycles, target)
                yield ("sleep", 2.5)
            log("icons_case", case=name, phase=f"open{open_number}")
            save()
            cmds.file(str(path), open=True, force=True)
            yield from settle()
            spot = cmds.ls("Spot", type="transform", long=True)[0]
            yield from _exercise_icons(spot)

    result.update(survived=True, seconds=round(time.monotonic() - started, 3))
    log("icons_case", case=name, phase="survived")
    save()
    cmds.modelEditor(target, e=True, lights=False)
    if vp.panel_override(target) != cycles:
        silica.activate_viewport(cycles, target)


def _icons_build_with_icons(target, cycles, results, name):
    """The flow that crashed 7/7 before 32c4a64: icons on in Moldavite's panel after File > New
    (Maya turned them on then), and the golden_lights scene (spot, point, area light; exposure
    attributes set after creation) built while the Hydra panel draws icons. after_final_render
    first does what the look step did before that File > New: the golden_materials scene shown
    in Cycles and its final frame rendered at the viewport's size."""
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden

    if vp.panel_override(target) != cycles:
        silica.activate_viewport(cycles, target)
    if name in ("after_final_render", "maya_reset"):
        yield from fresh_scene()
        cam = golden.SCENES["materials"][0](cmds, silica, OUT)
        look_through(cam)
        yield from settle_and_show()
        before = yield from view_vs_final("icons_materials", cam, sheet=False)
        results[name]["materials"] = {k: before.get(k) for k in ("mean_ratio", "error")}
        save()
    if name == "maya_reset":
        # Before 32c4a64 Moldavite left Show > Lights as File > New set it (on, without MtoA). Test
        # process only: with PANEL_FLAGS["lights"] on, the restore after File > New keeps Maya's
        # reset, so the icons are on from the new scene's first draw, not turned on by hand later.
        flags_before = dict(vp.PANEL_FLAGS)
        vp.PANEL_FLAGS["lights"] = True
        try:
            log("icons_case", case=name, phase="before_new")
            save()
            yield from fresh_scene()
        finally:
            vp.PANEL_FLAGS.clear()
            vp.PANEL_FLAGS.update(flags_before)
        results[name]["lights_after_new"] = cmds.modelEditor(target, q=True, lights=True)
        save()
    else:
        yield from fresh_scene()
        cmds.modelEditor(target, e=True, lights=True)
    cmds.refresh(force=True)
    log("icons_case", case=name, phase="before")
    save()
    started = time.monotonic()
    cam = golden.SCENES["lights"][0](cmds, silica, OUT)
    look_through(cam)
    lights_flag_built = cmds.modelEditor(target, q=True, lights=True)
    yield from settle_and_show()
    spot = cmds.listRelatives(cmds.ls(type="spotLight")[0], parent=True, fullPath=True)[0]
    yield from _exercise_icons(spot)
    results[name].update({"survived": True, "lights_flag_built": lights_flag_built,
                          "lights_flag_after": cmds.modelEditor(target, q=True, lights=True),
                          "light_kinds": sorted({cmds.nodeType(l) for l in cmds.ls(lights=True)}),
                          "override": vp.panel_override(target),
                          "seconds": round(time.monotonic() - started, 3)})
    log("icons_case", case=name, phase="survived")
    save()
    cmds.modelEditor(target, e=True, lights=False)


def _icons_panel_case(name, target, cycles, result, settle):
    import silica_maya as silica
    import silica_viewport as vp

    if name in ("fresh", "raw_switch"):
        vp.deactivate(target, restore=False)
    elif vp.panel_override(target) != cycles:
        # File > New must start in Cycles even when this is the only case selected.
        silica.activate_viewport(cycles, target)
    if name == "fresh":
        new_scene()
    elif settle is not None:
        new_scene()
        yield from settle()
    else:
        yield from fresh_scene()
    cam, spot = _icons_scene()
    look_through(cam)

    if name == "after_open":
        path = OUT / "icons_open.ma"
        cmds.file(rename=str(path))
        cmds.file(save=True, type="mayaAscii", force=True)
        new_scene()
        yield from settle()
        cmds.file(str(path), open=True, force=True)
        yield from settle()
        look_through(cam)
    if name == "raw_switch":
        cmds.modelEditor(target, e=True, lights=True)
        cmds.refresh(force=True)
    else:
        yield from settle_and_show()

    log("icons_case", case=name, phase="before")
    save()
    started = time.monotonic()
    lights_flag_before = cmds.modelEditor(target, q=True, lights=True)
    if name == "raw_switch":
        # Leave the VP2 icons on for the first Hydra draw: the override set directly, as the
        # 21 Nov MayaHydra probe did (spike/mayahydra/gui_light_icons.py), not through activate().
        cmds.modelEditor(target, e=True, rendererOverrideName=cycles)
    else:
        cmds.modelEditor(target, e=True, lights=True)
    yield from _exercise_icons(spot)

    result.update(survived=True, lights_flag_before=lights_flag_before,
                  lights_flag_after=cmds.modelEditor(target, q=True, lights=True),
                  override=vp.panel_override(target), seconds=round(time.monotonic() - started, 3))
    log("icons_case", case=name, phase="survived")
    save()
    cmds.modelEditor(target, e=True, lights=False)
    if name == "raw_switch":
        vp.deactivate(target, restore=False)  # Later steps can activate with Moldavite's setup.


def step_icons():
    import silica_viewport as vp

    cases = ("fresh", "after_new", "after_open", "open_saved_vp2", "open_saved_cycles", "build_with_icons",
             "after_final_render", "maya_reset", "raw_switch")
    requested = os.environ.get("SILICA_VP_ICON_CASES") or ",".join(cases)
    chosen = {name.strip() for name in requested.split(",")} - {""}
    if not chosen or chosen.difference(cases):
        raise ValueError(f"SILICA_VP_ICON_CASES must select from {', '.join(cases)}: {requested!r}")
    results = RESULTS["icons"] = {}
    RESULTS["icons_env"] = {"mayaHydra": cmds.pluginInfo("mayaHydra", q=True, path=True),
                            "mtoa_loaded": RESULTS["mtoa_loaded"]}
    target, cycles = panel(), vp.CYCLES_OVERRIDE
    for name in cases:
        if name not in chosen:
            continue
        STATE["scene_label"] = f"icons_{name}"
        results[name] = {"survived": False}
        log("icons_case", case=name, phase="setup")
        save()

        if name in ("open_saved_vp2", "open_saved_cycles"):
            yield from _icons_open_saved(name, target, cycles, results[name])
            continue
        if name in ("build_with_icons", "after_final_render", "maya_reset"):
            yield from _icons_build_with_icons(target, cycles, results, name)
            continue

        messages = {"after_new": ("kAfterNew",), "after_open": ("kAfterNew", "kAfterOpen")}.get(name)
        watch = _watch_icon_flags(target, results[name], *messages) if messages else nullcontext()
        with watch as settle:
            yield from _icons_panel_case(name, target, cycles, results[name], settle)

    first_idle = [flag for result in results.values() for flag in result.get("flags", [])
                  if flag["when"] == "first_idle" and flag["override"] == cycles]
    RESULTS["icons_checks"] = {"lights_off_at_first_idle": bool(first_idle)
                               and all(flag["lights"] is False for flag in first_idle)}
    save()


def step_motion():
    RESULTS["motion"] = []
    checks = RESULTS.setdefault("motion_checks", {})
    STATE["scene_label"] = "motion_viewport"
    g = yield from fresh_scene()
    cam = _grey_stage()
    key = cmds.directionalLight(name="Key")
    cmds.rotate(-55, 0, 0, cmds.listRelatives(key, parent=True, fullPath=True)[0])
    cmds.setKeyframe("Ball", attribute="translateX", time=1, value=0.0)
    cmds.setKeyframe("Ball", attribute="translateX", time=2, value=2.0)
    cmds.keyTangent("Ball", attribute="translateX", inTangentType="linear", outTangentType="linear")
    cmds.currentTime(1)
    cmds.setAttr(f"{g}.enableMotionBlur", True)
    cmds.setAttr(f"{g}.motionBlurShutter", 0.5)
    look_through(cam)
    yield from settle_and_show()
    # The final frame without motion blur: what the viewport shows with it on.
    result = yield from view_vs_final("motion_viewport", cam,
                                      before_final=lambda: cmds.setAttr(f"{g}.enableMotionBlur", False))
    RESULTS["motion"].append(result)
    log("motion", **result)
    checks["motion_blur_leaves_the_viewport"] = (not result.get("error")
                                                 and abs((result.get("mean_ratio") or 0) - 1) < 0.02
                                                 and (result.get("structure_corr") or 0) > 0.99)
    log("motion_checks", **checks)
    save()


LIGHT_VARIANTS = (
    ("area_base", "areaLight", {}),
    ("area_nested_namespace_exposure_plus3", "areaLight", {"exposure": 3.0, "_nest": True}),
    ("area_exposure_plus2_live", "areaLight", {"_live_exposure": 2.0}),
    ("area_exposure_plus3", "areaLight", {"exposure": 3.0}),
    ("area_intensity_x8", "areaLight", {"intensity": 8.0}),
    ("area_unnormalized", "areaLight", {"aiNormalize": False}),
    ("area_temperature_3000K", "areaLight", {"aiUseColorTemperature": True, "aiColorTemperature": 3000.0}),
    ("point", "pointLight", {}),
    ("spot", "spotLight", {}),
    ("directional", "directionalLight", {}),
)


def _grey_stage():
    """A grey ground and ball without lights; returns the camera that looks at them."""
    floor = cmds.polyPlane(name="Ground", width=20, height=20)[0]
    cmds.move(0, -1, 0, floor)
    ball = cmds.polySphere(name="Ball", radius=0.8, sx=48, sy=32)[0]
    golden = __import__("golden_scenes")
    golden._assign(cmds, golden._openpbr(cmds, "GreyMtl", (0.5, 0.5, 0.5), rough=0.7), floor, ball)
    return golden._camera(cmds, pos=(0.0, 1.0, 7.0), rot=(-8.0, 0.0, 0.0))


def _light_scene(kind, attrs):
    import arnold_lights

    cam = _grey_stage()
    if kind == "areaLight":
        shape = cmds.shadingNode("areaLight", asLight=True, name="Key")
    elif kind == "pointLight":
        shape = cmds.pointLight(name="Key")
    elif kind == "spotLight":
        shape = cmds.spotLight(name="Key", coneAngle=50, penumbra=5)
    else:
        shape = cmds.directionalLight(name="Key")
    shape = (cmds.listRelatives(shape, shapes=True) or [shape])[0] if cmds.nodeType(shape) == "transform" else shape
    tr = cmds.listRelatives(shape, parent=True)[0]
    cmds.move(0.0, 3.5, 2.5, tr)
    cmds.rotate(-55, 0, 0, tr)
    if kind == "areaLight":
        cmds.scale(1.5, 1.5, 1.5, tr)
    cmds.setAttr(f"{shape}.intensity", float(attrs.get("intensity", 1.0 if kind in ("areaLight", "directionalLight") else 4.0)))
    if "exposure" in attrs:
        arnold_lights.set_light_exposure(cmds, shape, attrs["exposure"])
    if attrs.get("_nest"):  # a light under a group, in a namespace: MayaHydra's prim path
        if not cmds.namespace(exists="rig"):
            cmds.namespace(add="rig")
        group = cmds.group(empty=True, name="rig:LightRig")
        tr = cmds.parent(tr, group)[0]
        tr = cmds.rename(tr, "rig:KeyXform")
        shape = cmds.listRelatives(tr, shapes=True, fullPath=True)[0]
    for name, value in attrs.items():
        if name in ("intensity", "exposure") or name.startswith("_"):
            continue
        if cmds.attributeQuery(name, node=shape, exists=True):
            cmds.setAttr(f"{shape}.{name}", value)
        else:
            RESULTS.setdefault("light_attr_missing", []).append(f"{kind}.{name}")
    return cam


def step_lights():
    import silica_maya as silica
    import silica_viewport as vp

    RESULTS["lights"] = []
    for label, kind, attrs in LIGHT_VARIANTS:
        STATE["scene_label"] = f"light_{label}"
        yield from fresh_scene()
        cam = _light_scene(kind, attrs)
        look_through(cam)
        yield from settle_and_show()
        if "_live_exposure" in attrs:  # change the light while the viewport shows it
            yield from converge(f"light_{label}_before", STATE["t_edit"])
            import arnold_lights

            shape = cmds.ls(type="areaLight")[0]
            arnold_lights.set_light_exposure(cmds, shape, attrs["_live_exposure"])
            mark_edit()
        result = yield from view_vs_final(f"light_{label}", cam, sheet=label in ("area_base", "spot", "area_temperature_3000K"))
        RESULTS["lights"].append(result)
        log("light", **result)
        save()


def step_links():
    import cycles_render
    import silica_maya as silica

    assert RESULTS["mtoa_loaded"], "the links step requires MtoA (SILICA_VP_PASSES=links:links:1)"
    assert hasattr(cycles_render, "shadow_link_closure"), "install the final-frame shadow linking changes first"
    import mtoa.core

    STATE["scene_label"] = "light_links"
    g = yield from fresh_scene()
    mtoa.core.createOptions()
    options = "defaultArnoldRenderOptions"
    cmds.setAttr(f"{options}.lightLinking", 1)
    cmds.setAttr(f"{options}.shadowLinking", 2)  # Maya shadow rows, independent of illumination
    direct_only = next(index for index, mode in silica._SHADING_MODE_BY_IDX.items() if mode == "direct_only")
    cmds.setAttr(f"{g}.shadingMode", direct_only)
    cmds.setAttr("lambert1.color", 0.7, 0.7, 0.7, type="double3")
    cmds.setAttr("lambert1.diffuse", 1.0)

    camera_width = 7.0
    cam, cam_shape = cmds.camera(name="LinkCamera", orthographic=True, orthographicWidth=camera_width)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # horizontal
    cmds.setAttr(f"{cam}.translateZ", 10)
    positions = {"A": -2.0, "B": 0.0, "C": 2.0}
    shapes = {}
    for name, x in positions.items():
        obj = cmds.polySphere(name=name, radius=0.65, sx=48, sy=32)[0]
        # A is in front of B along the red light's rays and to its left in the camera.
        cmds.move(x, 0, 1.58 if name == "A" else 0, obj)
        shapes[name] = cmds.listRelatives(obj, shapes=True, fullPath=True)[0]

    key = cmds.directionalLight(name="Key", intensity=1)
    fill = cmds.directionalLight(name="Fill", intensity=1)
    cmds.setAttr(f"{key}.color", 1, 0, 0, type="double3")
    cmds.setAttr(f"{fill}.color", 0, 1, 0, type="double3")
    cmds.setAttr(f"{cmds.listRelatives(key, parent=True)[0]}.rotateY", -65)
    rim_transform = cmds.createNode("transform", name="Rim")
    rim = cmds.createNode("directionalLight", name="RimShape", parent=rim_transform)
    cmds.setAttr(f"{rim}.color", 0, 0, 1, type="double3")
    cmds.setAttr(f"{rim}.intensity", 4)
    assert not cmds.sets(rim_transform, isMember="defaultLightSet")
    cmds.lightlink(b=True, light=key, object=shapes["C"])
    for name in ("A", "B"):
        cmds.lightlink(b=True, light=fill, object=shapes[name])
    cmds.lightlink(b=True, shadow=True, light=key, object=shapes["C"])
    cmds.select(clear=True)
    look_through(cam)
    yield from settle_and_show()
    cmds.file(rename=str(OUT / "light_links.ma"))
    cmds.file(save=True, type="mayaAscii", force=True)

    def measure(image):
        height, width, _ = image.shape
        half = max(1, round(0.01 * width))
        mid = height // 2
        values = {}
        for name, x in positions.items():
            column = round(width * (0.5 + x / camera_width))
            values[name] = image[mid - half:mid + half + 1, column - half:column + half + 1].mean(axis=(0, 1)).tolist()
        return values

    def record(result):
        RESULTS.setdefault("links", []).append(result)
        log("light_links", **result)
        save()
        assert "error" not in result, result
        regions = result["regions"]
        for name, channel in (("A", 0), ("B", 0), ("C", 1)):
            view, final = regions["viewport"][name], regions["final"][name]
            # MEASURE: tune region agreement and colour-leakage tolerances on the first GUI run.
            np.testing.assert_allclose(view, final, rtol=0.15, atol=0.012, err_msg=name)
            for rgb in (view, final):
                assert max(abs(value) for i, value in enumerate(rgb) if i != channel) < 0.012, (name, rgb)
                if name != "B":
                    assert rgb[channel] > 0.025, (name, rgb)
        return regions

    before = record((yield from view_vs_final("links_before", cam, regions=measure)))
    mark_edit()
    cmds.lightlink(b=True, shadow=True, light=key, object=shapes["A"])
    after = record((yield from view_vs_final("links_live_shadow_break", cam, regions=measure)))
    for image in ("viewport", "final"):
        old_red, new_red = before[image]["B"][0], after[image]["B"][0]
        # MEASURE: confirm the shadow coverage and red-channel lift in B's centre region.
        assert new_red > 0.025 and old_red < 0.15 * new_red, (image, old_red, new_red)

    # Point-instancer targets are not compared here: the Cycles viewport (MayaHydra) draws no Maya particle
    # instances at all (26 Nov 2026: three instances in the final frame, none in the viewport), so their links
    # are checked in the final frame only (verify_cycles_shadow_linking).


def step_proxy_links():
    import mayaUsd.ufe
    from pxr import Sdf, Usd, UsdGeom
    import silica_maya as silica

    STATE["scene_label"] = "proxy_links"
    g = yield from fresh_scene()
    direct_only = next(index for index, mode in silica._SHADING_MODE_BY_IDX.items() if mode == "direct_only")
    cmds.setAttr(f"{g}.shadingMode", direct_only)

    # Like _author_mesh_lights, use a native Cycles emission shader: hdCycles' Preview Surface
    # translation does not set Principled emission strength. No light group or UsdLux light is needed.
    asset = OUT / "proxy_links.usda"
    asset.write_text("""#usda 1.0
(
    metersPerUnit = 0.01
    upAxis = "Y"
)

def Sphere "A" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    double radius = 0.7
    float3[] extent = [(-0.7, -0.7, -0.7), (0.7, 0.7, 0.7)]
    double3 xformOp:translate = (-1.5, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel material:binding = </Looks/Grey>
}

def Sphere "B" (prepend apiSchemas = ["MaterialBindingAPI"]) {
    double radius = 0.7
    float3[] extent = [(-0.7, -0.7, -0.7), (0.7, 0.7, 0.7)]
    double3 xformOp:translate = (1.5, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]
    rel material:binding = </Looks/Grey>
}

def Mesh "Emitter" (prepend apiSchemas = ["CollectionAPI:lightLink", "MaterialBindingAPI"]) {
    point3f[] points = [(-1.5, 1.8, 3), (-1.5, 3, 3), (1.5, 3, 3), (1.5, 1.8, 3)]
    int[] faceVertexCounts = [4]
    int[] faceVertexIndices = [0, 1, 2, 3]
    float3[] extent = [(-1.5, 1.8, 3), (1.5, 3, 3)]
    uniform token subdivisionScheme = "none"
    uniform bool doubleSided = 1
    uniform token collection:lightLink:expansionRule = "explicitOnly"
    bool collection:lightLink:includeRoot = 0
    rel collection:lightLink:includes = </A>
    rel material:binding = </Looks/Red>
}

def Scope "Looks" {
    def Material "Grey" {
        token outputs:surface.connect = </Looks/Grey/Surface.outputs:surface>
        def Shader "Surface" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0.5, 0.5, 0.5)
            float inputs:ior = 1
            token outputs:surface
        }
    }
    def Material "Red" {
        token outputs:surface.connect = </Looks/Red/Preview.outputs:surface>
        token outputs:cycles:surface.connect = </Looks/Red/Emission.outputs:Emission>
        def Shader "Preview" {
            uniform token info:id = "UsdPreviewSurface"
            color3f inputs:diffuseColor = (0, 0, 0)
            color3f inputs:emissiveColor = (16, 0, 0)
            token outputs:surface
        }
        def Shader "Emission" {
            uniform token info:id = "cycles:emission"
            color3f inputs:color = (1, 0, 0)
            float inputs:strength = 16
            token outputs:Emission
        }
    }
}
""", encoding="utf-8")
    proxy = cmds.createNode("mayaUsdProxyShape", name="ProxyLinksShape",
                            parent=cmds.createNode("transform", name="ProxyLinks"))
    cmds.setAttr(f"{proxy}.filePath", str(asset), type="string")
    stage = mayaUsd.ufe.getStage(cmds.ls(proxy, long=True)[0])
    assert stage, f"no live stage for {proxy}"
    includes = Usd.CollectionAPI.Get(stage.GetPrimAtPath("/Emitter"), "lightLink").GetIncludesRel()
    assert includes.GetTargets() == [Sdf.Path("/A")], includes.GetTargets()
    positions = {
        name: UsdGeom.Xformable(stage.GetPrimAtPath(f"/{name}")).GetLocalTransformation().ExtractTranslation()[0]
        for name in ("A", "B")
    }

    camera_width = 7.0
    cam, cam_shape = cmds.camera(name="ProxyLinkCamera", orthographic=True, orthographicWidth=camera_width)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # horizontal
    cmds.setAttr(f"{cam}.translateZ", 10)
    cmds.select(clear=True)
    look_through(cam)
    yield from settle_and_show()

    captures = RESULTS["proxylinks"] = []

    def capture(label, linked):
        view = yield from _view_now(label, STATE["t_edit"])
        result = {"label": label, "linked": linked}
        if view is None:
            result["error"] = "viewport did not converge after the edit"
        else:
            height, width, _ = view.shape
            # MEASURE: confirm the centre patches cover each sphere in the first GUI run.
            half = max(1, round(0.01 * width))
            mid = height // 2
            regions = {}
            for name, x in positions.items():
                column = int(width * (0.5 + x / camera_width))
                patch = view[mid - half:mid + half + 1, column - half:column + half + 1]
                regions[name] = patch.mean(axis=(0, 1)).tolist()
            result.update(size=[width, height], regions=regions)
        captures.append(result)
        log("proxy_links", **result)
        save()
        assert view is not None, result
        return view

    before = yield from capture("proxy_links_before", "A")
    target = [Sdf.Path("/B")]
    mark_edit()
    edited = includes.SetTargets(target)
    assert edited and includes.GetTargets() == target, includes.GetTargets()
    # Draw the live notice in the same delegate. A seed reset or reload could hide the regression.
    cmds.refresh(force=True)
    after = yield from capture("proxy_links_after", "B")
    # The final frame references the saved proxy file, so it would miss this unsaved change.
    write_sheet("proxy_links_before_after", before, after)
    for result, unlinked in zip(captures, ("B", "A")):
        red, green, blue = result["regions"][result["linked"]]
        dark = result["regions"][unlinked]
        # MEASURE: tune the minimum lit red, colour leakage and maximum dark RGB in linear space.
        assert red > 0.025 and max(abs(green), abs(blue)) < 0.012, result
        assert max(map(abs, dark)) < 0.012, result


def step_dome():
    import silica_maya as silica

    STATE["scene_label"] = "dome"
    globals_node = yield from fresh_scene()
    cmds.setAttr(f"{globals_node}.lightsVisibleInCamera", True)
    cmds.setAttr(f"{globals_node}.transparentBackground", False)
    cam = _grey_stage()

    # Keep every direction lit. A broad, off-centre HDR gradient changes the camera image
    # substantially under rotation without relying on sampling a tiny bright spot.
    width, height = 128, 64
    u = (np.arange(width) + 0.5) / width
    v = (np.arange(height)[:, None] + 0.5) / height
    radiance = 0.25 + (0.5 + 0.48 * np.cos(2 * np.pi * u + 0.7)) * (2.8 - 1.8 * v)
    rgb = radiance[..., None] * np.array([1.0, 0.8, 0.6])
    texture = OUT / "dome.hdr"
    pfm = texture.with_suffix(".pfm")
    pfm.write_bytes(f"PF\n{width} {height}\n-1.0\n".encode() + rgb[::-1].astype("<f4").tobytes())
    subprocess.run([silica._find_tool("oiiotool"), str(pfm), "-d", "float", "-o", str(texture)], check=True)
    transform = silica.create_hdri_skydome(str(texture))
    rig = cmds.group(transform, name="DomeRig")
    shape = cmds.listRelatives(rig, allDescendents=True, type="ambientLight", fullPath=True)[0]
    file_node = cmds.listConnections(f"{shape}.color", source=True, destination=False, type="file")[0]
    cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
    cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
    cmds.setAttr(f"{shape}.intensity", 0.75)
    cmds.select(clear=True)
    look_through(cam)
    yield from settle_and_show()

    means = []
    RESULTS["dome"] = []
    for label, plug, value in (("dome_base", None, None), ("dome_live_exposure", f"{shape}.exposure", 1.0),
                               ("dome_live_rotation", f"{rig}.rotateY", 180.0)):
        if plug:
            mark_edit()
            cmds.setAttr(plug, value)
        result = yield from view_vs_final(label, cam)
        RESULTS["dome"].append(result)
        log("dome", **result)
        save()
        assert not result.get("error"), result
        view_mean = float(luminance(np.array(result["view_mean_rgb"])))
        assert view_mean > 0.01 and abs(result["mean_ratio"] - 1.0) <= 0.02, result
        means.append(view_mean)
    assert abs(means[1] / means[0] - 2.0) <= 0.04, means
    assert abs(means[2] / means[1] - 1.0) > 0.10, means


CAMERA_VARIANTS = (
    ("vertical_tall_film", {"filmFit": 2, "horizontalFilmAperture": 0.8, "verticalFilmAperture": 1.2}),
    ("fill", {"filmFit": 0}),
    ("overscan_fit", {"filmFit": 3}),
    ("offset_camera_scale", {"horizontalFilmOffset": 0.15, "verticalFilmOffset": -0.05, "cameraScale": 1.3}),
    ("film_back", {"preScale": 1.2, "filmTranslateH": 0.1, "postScale": 1.1}),
    ("parent_scale_100", {"nearClipPlane": 1.0, "farClipPlane": 35.0}),
)

# Window-only checks (the final frame has no overscan or 2D pan/zoom; Maya's viewport does).
FRAMING_CASES = (
    ("overscan", {"overscan": 1.3}),
    ("panzoom_offset", {"horizontalFilmOffset": 0.2, "panZoomEnabled": True, "zoom": 0.5, "horizontalPan": 0.3,
                        "verticalPan": 0.1}),
    ("vertical_overscan_panzoom", {"filmFit": 2, "overscan": 1.3, "panZoomEnabled": True, "zoom": 0.7,
                                   "horizontalPan": -0.2}),
    ("film_back_vertical", {"filmFit": 2, "preScale": 1.5, "filmTranslateH": 0.2, "filmTranslateV": 0.1,
                            "postScale": 1.2}),
    ("squeeze_fill", {"filmFit": 0, "lensSqueezeRatio": 2.0}),
)


def _prim_values(text: str) -> dict:
    """The camera container's values from silica_viewport_overrides.describe."""
    values, key = {}, None
    for line in text.splitlines():
        if line.startswith("\t[") and line.count("\t") == 1:
            key = line.strip()[1:-1]
        elif line.startswith("\t\t") and key:
            values[key], key = line.strip(), None
    return values


def framing_error(shape: str) -> float | None:
    """Largest difference between Maya's viewport window (the panel's projection) and the window
    hdCycles conforms from the camera values it receives, relative to the window's width."""
    from pxr import CameraUtil, Gf
    import maya.api.OpenMayaUI as omui2
    import silica_viewport_overrides as ov

    view = omui2.M3dView.getM3dViewFromModelPanel(panel())
    P = view.projectionMatrix()
    hx, hy = 1 / P.getElement(0, 0), 1 / P.getElement(1, 1)
    cx, cy = P.getElement(2, 0) * hx, P.getElement(2, 1) * hy
    maya_window = (cx - hx, cx + hx, cy - hy, cy + hy)
    path = ov.hydra_sprim_path(cmds.ls(shape, long=True)[0])
    ours, theirs = _prim_values(ov.describe(path, 0)), _prim_values(ov.describe(path, 1))
    if "focalLength" not in ours or "windowPolicy" not in theirs:
        return None
    f = float(ours["focalLength"])
    ha, va = float(ours["horizontalAperture"]), float(ours["verticalAperture"])
    ho, vo = float(ours["horizontalApertureOffset"]), float(ours["verticalApertureOffset"])
    window = Gf.Range2d(Gf.Vec2d((ho - ha / 2) / f, (vo - va / 2) / f), Gf.Vec2d((ho + ha / 2) / f, (vo + va / 2) / f))
    policy = getattr(CameraUtil, theirs["windowPolicy"].replace("CameraUtil", ""))
    c = CameraUtil.ConformedWindow(window, policy, view.portWidth() / view.portHeight())
    hd = (c.GetMin()[0], c.GetMax()[0], c.GetMin()[1], c.GetMax()[1])
    return max(abs(a - b) for a, b in zip(maya_window, hd)) / (maya_window[1] - maya_window[0])


def step_camera():
    import silica_maya as silica
    import golden_scenes as golden

    RESULTS["camera"] = []
    checks = RESULTS["camera_checks"] = {}
    for label, attrs in CAMERA_VARIANTS:
        STATE["scene_label"] = f"camera_{label}"
        yield from fresh_scene()
        cam = golden.SCENES["materials"][0](cmds, silica, OUT)
        shape = cmds.listRelatives(cam, shapes=True)[0]
        for name, value in attrs.items():
            cmds.setAttr(f"{shape}.{name}", value)
        if label == "parent_scale_100":
            root = cmds.createNode("transform", name="CameraImportRoot")
            cmds.setAttr(f"{root}.translate", *cmds.getAttr(f"{cam}.translate")[0], type="double3")
            cmds.setAttr(f"{root}.scale", 100, 100, 100, type="double3")
            cam = cmds.ls(cmds.parent(cam, root, relative=True)[0], long=True)[0]
            cmds.setAttr(f"{cam}.translate", 0, 0, 0, type="double3")
            shape = cmds.listRelatives(cam, shapes=True, fullPath=True)[0]
            # MayaUSD-style lengths: distances / 100 (the local far clip cannot see the scene on its
            # own). The lens doubles first (same field of view) so focal / 100 stays above Maya's
            # 0.5 mm minimum.
            for name in ("focalLength", "horizontalFilmAperture", "verticalFilmAperture"):
                plug = f"{shape}.{name}"
                cmds.setAttr(plug, cmds.getAttr(plug) * 2 / 100)
            for name in ("nearClipPlane", "farClipPlane", "focusDistance"):
                plug = f"{shape}.{name}"
                cmds.setAttr(plug, cmds.getAttr(plug) / 100)
        look_through(cam)
        yield from settle_and_show()
        result = yield from view_vs_final(f"camera_{label}", cam, sheet=label in ("vertical_tall_film", "film_back"))
        if label == "parent_scale_100":
            checks["parent_scale_100_view_not_black"] = max(result.get("view_mean_rgb", [0])) > 1e-4
            checks["parent_scale_100_matches_final"] = (not result.get("error")
                                                       and abs((result.get("mean_ratio") or 0) - 1) < 0.02
                                                       and (result.get("structure_corr") or 0) > 0.99)
        RESULTS["camera"].append(result)
        log("camera", **result)
        save()
    # Depth of field: turned off on the camera while the viewport shows it (hdCycles must drop
    # the aperture it had), then off in Render Settings.
    for label in ("dof_camera_off_live", "dof_render_settings_off"):
        STATE["scene_label"] = label
        g = yield from fresh_scene()
        cam = golden.SCENES["motion_dof"][0](cmds, silica, OUT)
        shape = cmds.listRelatives(cam, shapes=True)[0]
        if label == "dof_render_settings_off":
            cmds.setAttr(f"{g}.enableDof", False)
        look_through(cam)
        yield from settle_and_show()
        if label == "dof_camera_off_live":
            yield from converge(f"{label}_before", STATE["t_edit"])
            cmds.setAttr(f"{shape}.depthOfField", False)
            mark_edit()
        result = yield from view_vs_final(label, cam, sheet=label == "dof_camera_off_live")
        RESULTS["camera"].append(result)
        log("camera", **result)
        save()
    # Window-only cases.
    yield from fresh_scene()
    cam = golden.SCENES["materials"][0](cmds, silica, OUT)
    shape = cmds.listRelatives(cam, shapes=True)[0]
    look_through(cam)
    yield ("sleep", 2.0)
    base = {name: cmds.getAttr(f"{shape}.{name}") for _label, attrs in FRAMING_CASES for name in attrs}
    errors = RESULTS["camera_framing"] = {}
    for label, attrs in FRAMING_CASES:
        for name, value in base.items():
            cmds.setAttr(f"{shape}.{name}", value)
        for name, value in attrs.items():
            cmds.setAttr(f"{shape}.{name}", value)
        cmds.refresh(force=True)
        yield ("sleep", 1.5)
        errors[label] = framing_error(shape)
        checks[f"framing_{label}"] = errors[label] is not None and errors[label] < 1e-4
    # Vertical fit with a film translate in a panel made narrower: the translate follows the panel's
    # new width (silica_viewport_overrides._watch_panels).
    for name, value in {**base, **dict(FRAMING_CASES)["film_back_vertical"]}.items():
        cmds.setAttr(f"{shape}.{name}", value)
    yield ("sleep", 1.5)
    mel.eval('setNamedPanelLayout "Two Panes Side by Side"')
    yield ("sleep", 2.0)
    cmds.refresh(force=True)
    yield ("sleep", 1.5)
    errors["film_back_vertical_resized"] = framing_error(shape)
    checks["framing_film_back_vertical_resized"] = (errors["film_back_vertical_resized"] is not None
                                                    and errors["film_back_vertical_resized"] < 1e-4)
    mel.eval('setNamedPanelLayout "Single Perspective View"')
    cmds.setFocus(panel())
    yield ("sleep", 1.5)
    log("camera_framing", **errors)
    # The camera renamed, then its focal length keyed: Moldavite's values follow the new prim path and
    # the time slider (hdCycles reads them: they are what describe shows after the overrides).
    import silica_viewport_overrides as ov

    for name, value in base.items():
        cmds.setAttr(f"{shape}.{name}", value)
    cam = cmds.rename(cam, "RenamedCam")
    shape = cmds.listRelatives(cam, shapes=True, fullPath=True)[0]
    yield ("sleep", 1.5)
    focal = _prim_values(ov.describe(ov.hydra_sprim_path(shape), 0)).get("focalLength")
    checks["renamed_camera_keeps_silica_lens"] = focal is not None and abs(float(focal) - 3.5) < 1e-4
    cmds.setKeyframe(shape, attribute="focalLength", time=1, value=35.0)
    cmds.setKeyframe(shape, attribute="focalLength", time=10, value=70.0)
    cmds.currentTime(10, edit=True)
    yield ("sleep", 1.5)
    focal = _prim_values(ov.describe(ov.hydra_sprim_path(shape), 0)).get("focalLength")
    checks["keyed_focal_length_follows_time"] = focal is not None and abs(float(focal) - 7.0) < 1e-4
    cmds.currentTime(1, edit=True)
    log("camera_checks", **checks)
    save()


def step_curves():
    import silica_maya as silica
    import silica_viewport_overrides as ov
    import golden_scenes as golden

    def strands():  # Moldavite's curve prims as hdCycles sees them
        return sum(1 for line in ov.describe(f"{ov.SILICA_ROOT}/curves", 2).splitlines() if line.endswith(" basisCurves"))

    RESULTS["curves"] = []
    checks = RESULTS.setdefault("curve_checks", {})
    STATE["scene_label"] = "curves_live_edit"
    yield from fresh_scene()
    cam = golden.SCENES["instancing_curves"][0](cmds, silica, OUT)
    look_through(cam)
    yield from settle_and_show()
    checks["curves_drawn"] = strands() == 12
    yield from converge("curves_before", STATE["t_edit"])
    cmds.move(0.3, 0.2, 0, "Strand1", relative=True)  # a move: only its matrix
    cmds.move(0.4, 0, 0, "Strand4.cv[2]", relative=True)  # a CV: a new strand
    shape = cmds.listRelatives("Strand7", shapes=True)[0]
    cmds.addAttr(shape, longName="silicaCurveRadius", attributeType="double", defaultValue=0.04)
    cmds.setAttr(f"{shape}.silicaCurveRadius", 0.1)  # wider
    cmds.setAttr("Strand10.visibility", False)  # hidden: gone from the final frame too
    mark_edit()
    result = yield from view_vs_final("curves_live_edit", cam)
    RESULTS["curves"].append(result)
    checks["hidden_curve_removed"] = strands() == 11
    cmds.setAttr("Strand10.visibility", True)
    yield ("sleep", 1.0)
    checks["shown_curve_back"] = strands() == 12
    cmds.delete("Strand0")
    yield ("sleep", 1.0)
    checks["deleted_curve_removed"] = strands() == 11
    # Keyed: visibility off at frame 5, a CV moving; the time slider follows (no attribute callback
    # runs for an evaluated animation).
    cmds.setKeyframe("Strand3", attribute="visibility", time=1, value=1)
    cmds.setKeyframe("Strand3", attribute="visibility", time=5, value=0)
    cmds.setKeyframe("Strand6", attribute="visibility", time=1, value=0)  # hidden now, shown at 5
    cmds.setKeyframe("Strand6", attribute="visibility", time=5, value=1)
    cmds.setKeyframe("Strand5.cv[2]", attribute="xValue", time=1)
    cmds.setKeyframe("Strand5.cv[2]", attribute="xValue", time=5, value=cmds.getAttr("Strand5.cv[2].xValue") + 0.5)
    yield ("sleep", 1.0)
    prim = ov.curve_prim_path(cmds.ls(cmds.listRelatives("Strand5", shapes=True)[0], long=True)[0])
    first = list(ov._material_stage().GetPrimAtPath(prim).GetAttribute("points").Get())
    cmds.currentTime(5, edit=True)
    yield ("sleep", 1.5)
    shown6 = ov.curve_prim_path(cmds.ls(cmds.listRelatives("Strand6", shapes=True)[0], long=True)[0]).rsplit("/", 1)[-1]
    listing = ov.describe(f"{ov.SILICA_ROOT}/curves", 2)
    checks["keyed_visibility_follows_time"] = strands() == 10 and shown6 in listing
    checks["keyed_hidden_curve_appears"] = shown6 in listing
    moved = list(ov._material_stage().GetPrimAtPath(prim).GetAttribute("points").Get())
    checks["keyed_cv_follows_time"] = max(abs(a[0] - b[0]) for a, b in zip(first, moved)) > 0.05
    cmds.currentTime(1, edit=True)
    yield ("sleep", 1.5)
    checks["keyed_visibility_back"] = strands() == 10  # Strand6 hidden again at frame 1
    log("curves", **result)
    log("curve_checks", **checks)
    save()


def _grab_viewport(name: str) -> np.ndarray:
    """Maya's composited viewport (render override plus Maya's own overlays such as the grid), RGB 0-1,
    read from the live panel's colour buffer (a playblast does not draw the override's image)."""
    import maya.api.OpenMaya as om
    import maya.api.OpenMayaUI as omui

    view = omui.M3dView.getM3dViewFromModelPanel(panel())
    view.refresh(False, True)
    image = om.MImage()
    view.readColorBuffer(image, True)
    width, height = image.getSize()
    out = OUT / "griddepth" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.writeToFile(str(out), "png")
    import ctypes

    # API 2.0 MImage.pixels() returns the buffer's address, not the bytes.
    rgba = np.frombuffer(ctypes.string_at(image.pixels(), width * height * 4), dtype=np.uint8)
    return rgba.reshape(height, width, 4)[:, :, :3].astype(np.float32) / 255.0


def step_griddepth():
    """Maya draws its grid before the Hydra image and composites that image by depth: hdCycles must give
    window depth (0-1), not camera distance, or the grid shows through every object (user, 30 Nov 2026)."""
    import silica_maya as silica  # noqa: F401

    STATE["scene_label"] = "griddepth"
    checks = RESULTS["griddepth_checks"] = {}
    yield from fresh_scene()
    cube = cmds.polyCube(name="GridBlocker", width=8, height=1, depth=8)[0]
    cmds.move(0, 0.5, 0, cube)
    red = cmds.shadingNode("surfaceShader", asShader=True, name="GridBlockerRed")  # unlit: no light needed
    cmds.setAttr(f"{red}.outColor", 1.0, 0.0, 0.0, type="double3")
    group = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name="GridBlockerSG")
    cmds.connectAttr(f"{red}.outColor", f"{group}.surfaceShader")
    cmds.sets(cube, edit=True, forceElement=group)
    cam = cmds.camera(name="GridCam")[0]
    cmds.move(0, 14, 20, cam)
    cmds.rotate(-32, 0, 0, cam)
    look_through(cam)
    yield from settle_and_show()
    got = yield from converge("griddepth", STATE["t_edit"])
    checks["converged"] = bool(got)
    target = panel()
    cmds.modelEditor(target, edit=True, grid=True)
    yield ("sleep", 1.0)
    with_grid = _grab_viewport("grid_on")
    cmds.modelEditor(target, edit=True, grid=False)
    yield ("sleep", 1.0)
    without_grid = _grab_viewport("grid_off")
    cmds.modelEditor(target, edit=True, grid=True)
    red_mask = (without_grid[:, :, 0] > 0.4) & (without_grid[:, :, 1] < 0.15) & (without_grid[:, :, 2] < 0.15)
    changed = np.abs(with_grid - without_grid).max(axis=2) > 0.04
    inside = float(changed[red_mask].mean()) if red_mask.any() else None
    outside = float(changed[~red_mask].mean()) if (~red_mask).any() else None
    record = RESULTS["griddepth"] = {"cube_pixels": int(red_mask.sum()), "grid_pixels_inside_cube": inside,
                                     "grid_pixels_outside_cube": outside}
    checks["cube_visible"] = int(red_mask.sum()) > 2000
    checks["grid_drawn"] = outside is not None and outside > 0.002
    checks["grid_hidden_by_cube"] = inside is not None and inside < 0.005  # 0.022 before the fix, 0.0014 after (base edges)
    log("griddepth", **record)
    log("griddepth_checks", **checks)
    save()


def step_objects():
    import silica_maya as silica
    import verify_cycles_object_flags as flags

    RESULTS["objects"] = []
    checks = RESULTS.setdefault("object_checks", {})

    def compare(label, sheet=False):
        result = yield from view_vs_final(label, cam, sheet=sheet)
        RESULTS["objects"].append(result)
        checks[label] = abs((result.get("mean_ratio") or 0) - 1) < 0.02 and (result.get("structure_corr") or 0) > 0.99
        log("objects", **result)
        save()

    # Flags, each changed while the viewport shows the scene and changed back after.
    STATE["scene_label"] = "objects_flags"
    g = yield from fresh_scene()
    cam = flags.build_scene(cmds)
    cmds.addAttr("ProbeShape", longName="silicaHoldout", attributeType="bool")
    look_through(cam)
    yield from settle_and_show()
    yield from compare("flags_base")
    variants = (
        ("flags_probe_camera_off", "ProbeShape.primaryVisibility", False, True),
        ("flags_probe_no_shadow", "ProbeShape.castsShadows", False, True),
        ("flags_shadows_off", f"{g}.enableShadows", False, True),
        ("flags_probe_holdout", "ProbeShape.silicaHoldout", True, False),
    )
    for label, attr, on, off in variants:
        cmds.setAttr(attr, on)
        mark_edit()
        yield from compare(label, sheet=label == "flags_probe_holdout")
        cmds.setAttr(attr, off)
    # A smooth-preview (subdivided) mesh: a flag change applies to it too.
    cmds.setAttr("ProbeShape.displaySmoothMesh", 2)
    mark_edit()
    yield from compare("flags_smooth_probe")
    cmds.setAttr("ProbeShape.castsShadows", False)
    mark_edit()
    yield from compare("flags_smooth_probe_no_shadow")
    cmds.setAttr("ProbeShape.castsShadows", True)
    cmds.setAttr("ProbeShape.displaySmoothMesh", 0)
    # A flag driven by an expression: it follows the time slider.
    cmds.expression(name="ProbeCameraKey", string="ProbeShape.primaryVisibility = frame < 5;")
    cmds.currentTime(6, edit=True)
    mark_edit()
    yield from compare("flags_driven_camera_off")
    cmds.delete("ProbeCameraKey")
    cmds.currentTime(1, edit=True)
    cmds.setAttr("ProbeShape.primaryVisibility", True)
    cmds.select("Ground")
    silica.create_shadow_catcher()
    cmds.select(clear=True)
    mark_edit()
    yield from compare("flags_shadow_catcher", sheet=True)

    # Mesh lights: a panel over the scene lit only by it, then brighter and scaled while shown.
    STATE["scene_label"] = "objects_mesh_light"
    g = yield from fresh_scene()
    golden = __import__("golden_scenes")
    golden._ground(cmds, silica)
    ball = cmds.polySphere(name="Ball", radius=0.8, sx=48, sy=32)[0]
    golden._assign(cmds, golden._openpbr(cmds, "BallMtl", (0.7, 0.5, 0.3), rough=0.5), ball)
    # A dim sun too: with no light left (the mesh light hidden) hdCycles' viewport session lights
    # the scene with a grey sky and the final frame's session does not (the project notes, phase 5).
    golden._legacy_exposure(cmds, cmds.directionalLight(name="DimSun", intensity=0.05), "directionalLight")
    panel_mesh = cmds.polyPlane(name="Lamp", width=2, height=1, sx=1, sy=1)[0]
    cmds.move(0, 2.5, 1.0, panel_mesh)
    cmds.rotate(180, 0, 0, panel_mesh)  # faces down
    cmds.select(panel_mesh)
    silica.make_selected_mesh_light(intensity=6.0, exposure=1.0)
    cmds.select(clear=True)
    cam = golden._camera(cmds)
    look_through(cam)
    yield from settle_and_show()
    yield from compare("mesh_light", sheet=True)
    node = panel_mesh if cmds.attributeQuery("silicaLightIntensity", node=panel_mesh, exists=True) else \
        cmds.listRelatives(panel_mesh, shapes=True)[0]
    cmds.setAttr(f"{node}.silicaLightIntensity", 12.0)
    mark_edit()
    yield from compare("mesh_light_brighter")
    cmds.scale(1.5, 1.0, 1.5, panel_mesh)  # normalized: the same power over a larger area
    mark_edit()
    yield from compare("mesh_light_scaled")
    group = cmds.group(panel_mesh, name="LampGroup")  # hidden through a parent: it stops lighting
    yield ("sleep", 1.0)
    cmds.setAttr(f"{group}.visibility", False)
    mark_edit()
    yield from compare("mesh_light_group_hidden")
    cmds.setAttr(f"{group}.visibility", True)

    if RESULTS.get("mtoa_loaded"):  # MtoA's aiMeshLight: a new emitter mesh, its source hidden
        import mtoa.utils

        STATE["scene_label"] = "objects_ai_mesh_light"
        yield from fresh_scene()
        golden._ground(cmds, silica)
        ball = cmds.polySphere(name="Ball", radius=0.8, sx=48, sy=32)[0]
        golden._assign(cmds, golden._openpbr(cmds, "BallMtl", (0.7, 0.5, 0.3), rough=0.5), ball)
        golden._legacy_exposure(cmds, cmds.directionalLight(name="DimSun", intensity=0.05), "directionalLight")
        source = cmds.polyPlane(name="Panel", width=2, height=1, sx=1, sy=1)[0]
        cmds.move(0, 2.5, 1.0, source)
        cmds.rotate(180, 0, 0, source)
        cmds.select(source)
        mtoa.utils.createMeshLight()
        cmds.select(clear=True)
        shape = cmds.ls(type="aiMeshLight", long=True)[0]
        cmds.setAttr(f"{shape}.intensity", 6.0)
        cmds.setAttr(f"{shape}.aiExposure", 1.0)
        cmds.setAttr(f"{shape}.color", 1.0, 0.6, 0.3, type="double3")
        cam = golden._camera(cmds)
        look_through(cam)
        yield from settle_and_show()
        yield from compare("ai_mesh_light", sheet=True)
        group = cmds.group(source, name="PanelGroup")  # hidden through a parent: the emitter goes
        yield ("sleep", 1.0)
        cmds.setAttr(f"{group}.visibility", False)
        mark_edit()
        yield from compare("ai_mesh_light_group_hidden")
        # SILICA_VP_MESHLIGHT_REPEAT=N (opt-in): show the group, then hide it again N times at
        # different points of the restart that the show caused, and record whether hdCycles
        # restarted after each hide. Measures the reset race (the project notes, 24 Nov 2026): a hide applied to
        # the running render without a restart mixes lit and unlit samples.
        repeat = int(os.environ.get("SILICA_VP_MESHLIGHT_REPEAT", "0") or 0)
        if repeat:
            stress = RESULTS.setdefault("meshlight_stress", [])
            for i in range(repeat):
                cmds.setAttr(f"{group}.visibility", True)
                delay = 0.35 + 0.1 * (i % 8)  # after the show's own restart (~0.22 s)
                yield ("sleep", delay)
                t_hide = time.time()
                cmds.setAttr(f"{group}.visibility", False)
                yield ("sleep", 1.5)
                restarted = any(r["kind"] == "update" and r["sample"] == 0 for r in timing_lines(t_hide))
                stress.append({"i": i, "delay": round(delay, 2), "restarted": restarted})
                save()
            checks["meshlight_hide_always_restarts"] = all(t["restarted"] for t in stress)
    log("object_checks", **checks)
    save()


def heavy_scene():
    golden = __import__("golden_scenes")
    floor = cmds.polyPlane(name="Ground", width=60, height=60)[0]
    cmds.move(0, -1, 0, floor)
    golden._assign(cmds, golden._openpbr(cmds, "GroundMtl", (0.5, 0.5, 0.5), rough=0.8), floor)
    materials = [golden._openpbr(cmds, f"Mtl{i}", ((i * 37 % 100) / 100, (i * 61 % 100) / 100, (i * 17 % 100) / 100),
                                 metal=float(i % 5 == 0), rough=0.2 + (i % 7) * 0.1) for i in range(40)]
    for i in range(400):
        sphere = cmds.polySphere(name=f"Heavy{i}", radius=0.45, sx=80, sy=60)[0]
        cmds.move((i % 20) * 1.1 - 10.5, -0.5 + (i // 20 % 2) * 0.2, -(i // 20) * 1.1, sphere)
        golden._assign(cmds, materials[i % 40], sphere)
    for j, pos in enumerate(((6, 6, 6), (-6, 5, 2), (0, 8, -8))):
        golden._area_light(cmds, f"HeavyKey{j}", pos, (-50, 20 * (j - 1), 0), 0.5, scale=3.0)
    tris = sum(cmds.polyEvaluate(s, triangle=True) for s in cmds.ls(type="mesh"))
    RESULTS.setdefault("heavy", {})["triangles"] = int(tris)
    return golden._camera(cmds, pos=(0.0, 4.0, 14.0), rot=(-18.0, 0.0, 0.0))


def step_latency():
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden

    RESULTS["latency_edits"] = []
    RESULTS["edit_window"] = EDIT_WINDOW  # seconds after each edit before the next step
    for scene in ("materials", "heavy"):
        g = new_scene()
        cmds.setAttr(f"{g}.pixelSamplesSqrt", 4)  # 16 spp: an interactive viewport setting
        t_build = time.time()
        cam = golden.scene_materials(cmds, silica, OUT) if scene == "materials" else heavy_scene()
        RESULTS.setdefault("build_s", {})[scene] = round(time.time() - t_build, 2)
        look_through(cam)
        STATE["scene_label"] = f"latency_{scene}"
        yield ("sleep", 0.8)  # MtoA's deferred File > New reset, then Moldavite's restore
        silica.activate_viewport("", panel())
        yield ("sleep", 0.5)
        t_on = time.time()
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
        RESULTS["latency_edits"].append({"scene": scene, "what": "viewport_on", "wall": t_on})
        yield from converge(f"{scene}_first", t_on, min_samples=16)
        yield ("sleep", 1.0)
        shader = [s for s in cmds.ls(type="openPBRSurface") if s.startswith(("Plastic", "Mtl3"))][0]
        light = (cmds.ls(type="areaLight") or [None])[0]
        mover = "Plastic" if scene == "materials" else "Heavy210"
        edits = [
            ("dolly", lambda: cmds.move(0, 0, -0.6, cam, relative=True, objectSpace=True)),
            ("orbit", lambda: cmds.rotate(0, 6, 0, cam, relative=True, worldSpace=True, pivot=(0, 0, 0))),
            ("material", lambda: cmds.setAttr(f"{shader}.baseColor", 0.1, 0.8, 0.2, type="double3")),
            ("light", lambda: cmds.setAttr(f"{light}.intensity", cmds.getAttr(f"{light}.intensity") * 2)),
            ("transform", lambda: cmds.move(0, 0.3, 0, mover, relative=True)),
        ]
        for name, action in edits:
            t = time.time()
            action()
            RESULTS["latency_edits"].append({"scene": scene, "what": name, "wall": t})
            log("edit", scene=scene, what=name)
            yield ("sleep", EDIT_WINDOW)
        # Denoising on (Render Settings denoise): the same material edit with OIDN in the viewport.
        cmds.setAttr(f"{g}.enableDenoise", True)
        yield ("sleep", 3.0)
        t = time.time()
        cmds.setAttr(f"{shader}.baseColor", 0.8, 0.2, 0.1, type="double3")
        RESULTS["latency_edits"].append({"scene": scene, "what": "material_denoised", "wall": t})
        yield ("sleep", EDIT_WINDOW)
        cmds.setAttr(f"{g}.enableDenoise", False)
        save()
    RESULTS["timing_log"] = str(TIMING)
    import silica_viewport_overrides as ov

    RESULTS["redraw"] = ov.redraw_stats()  # images, refreshes on the main thread, hook state, enabled
    log("redraw", **RESULTS["redraw"])


# --------------------------------------------------------------------------- viewport displacement (measurement)
# The user chooses how the viewport shows displacement after these numbers (23 November 2026), so
# the three options are measured here, not built into Moldavite's viewport: "bump" and "true" give the
# viewport's Cycles materials the shading group's displacement with that method (MayaHydra's own,
# undivided triangles); "subdivided" adds the final frame's subdivided copies of the displaced meshes
# to Moldavite's stage (bilinear, level 2) and hides MayaHydra's ones from every ray. "none" is today's
# viewport. SILICA_VP_DISP_MODES / SILICA_VP_DISP_SCENES pick them. Since the user chose
# "subdivided", Moldavite's viewport does it itself ("product", silica_viewport_overrides.sync_displaced);
# the other modes run with it off (SILICA_VIEWPORT_DISPLACEMENT=0).

DISP_MODES = [m for m in os.environ.get("SILICA_VP_DISP_MODES", "none,product").split(",") if m]
DISP_SCENES = [s for s in os.environ.get("SILICA_VP_DISP_SCENES", "planes,heavy").split(",") if s]


def _process_footprint_mb() -> float | None:
    """This Maya's process memory footprint (macOS phys_footprint of the whole process: unified CPU and GPU memory,
    not GPU memory alone)."""
    out = subprocess.run(["/usr/bin/footprint", "-p", str(os.getpid()), "-f", "bytes"], capture_output=True,
                         text=True).stdout
    match = re.search(r"phys_footprint:\s*(\d+)\s*B", out)
    return round(int(match.group(1)) / 2 ** 20, 1) if match else None


def _displaced_sgs() -> list[str]:
    return [sg for sg in cmds.ls(type="shadingEngine") or []
            if cmds.listConnections(f"{sg}.displacementShader", source=True, destination=False)]


def _patch_viewport_displacement(mode: str) -> None:
    """The viewport's materials with the displacement method of the mode (measurement only)."""
    import cycles_materials

    original = STATE.setdefault("read_material", cycles_materials.read_material)
    if mode == "none":
        cycles_materials.read_material = original
        return
    method = "bump" if mode == "bump" else "true"

    def read_material(cmds_, shader, **kwargs):
        material = original(cmds_, shader, **kwargs)
        sgs = cmds_.listConnections(f"{shader}.outColor", type="shadingEngine") or []
        if material is not None and sgs:
            disp = material.displacement or cycles_materials.read_displacement(
                cmds_, sgs[0], [], translator=kwargs.get("translator"))
            if disp is not None:
                disp.method = method
                material.displacement = disp
        return material

    cycles_materials.read_material = read_material


def _probe_mesh(stage, path: str, shape: str):
    """A displaced mesh as the final frame subdivides it, on Moldavite's stage."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    import cycles_render

    sel = om.MSelectionList()
    sel.add(shape)
    dag = sel.getDagPath(0)
    fn = om.MFnMesh(dag)
    points = fn.getPoints(om.MSpace.kObject)
    counts, indices = fn.getVertices()
    us, vs = fn.getUVs()
    _uv_counts, uv_ids = fn.getAssignedUVs()
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(p.x, p.y, p.z) for p in points]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(list(counts)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(indices)))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.bilinear)
    api = UsdGeom.PrimvarsAPI(mesh)
    st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([Gf.Vec2f(u, v) for u, v in zip(us, vs)]))
    st.SetIndices(Vt.IntArray(list(uv_ids)))
    api.CreatePrimvar(cycles_render.SUBDIVISION_LEVEL_PRIMVAR, Sdf.ValueTypeNames.Int, UsdGeom.Tokens.constant).Set(2)
    op = UsdGeom.Xformable(mesh).AddTransformOp()
    op.Set(Gf.Matrix4d(*[dag.inclusiveMatrix().getElement(r, c) for r in range(4) for c in range(4)]))
    return mesh, op, len(indices) - 2 * len(counts)


def _probe_meshes(on: bool) -> dict:
    """The final frame's subdivided displaced meshes on Moldavite's stage, MayaHydra's hidden (on), or
    neither (off). Returns {shape: transform op} and the counts."""
    from pxr import UsdGeom, UsdShade

    import cycles_materials
    import cycles_render
    import silica_viewport_overrides as ov

    lib = ov.library()
    stage = ov._material_stage()
    root = f"{ov.SILICA_ROOT}/dispProbe"
    stage.RemovePrim(root)
    hidden, ops, triangles = {}, {}, 0
    if on:
        UsdGeom.Scope.Define(stage, ov.SILICA_ROOT)
        UsdGeom.Scope.Define(stage, root)
        for sg in _displaced_sgs():
            material = stage.GetPrimAtPath(ov.hydra_material_path(sg))
            for shape in cycles_render._sg_mesh_shapes(cmds, sg):
                name = cycles_materials.usd_name(shape.split("|")[-1])
                mesh, op, tris = _probe_mesh(stage, f"{root}/{name}_{len(ops)}", shape)
                if material:
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(UsdShade.Material(material))
                ops[shape] = op
                triangles += tris
                hidden[ov.hydra_rprim_path(shape)] = {
                    "primvars": {cycles_render.VISIBILITY_PRIMVAR.format(ray): False for ray in cycles_render.RAY_STATS},
                    "material": ""}
    if lib.silica_hd_apply_stage() != 0:
        raise RuntimeError("the scene index library has no stage")
    overrides = {path: dict(value) for path, value in (ov._STATE.get("object_flags") or {}).items()}
    overrides.update(hidden)
    ov.push(overrides, kind="object")
    STATE["probe_ops"] = ops
    return {"meshes": len(ops), "triangles": triangles}


def _height_map(path: Path, size: int = 256) -> Path:
    """A smooth bump pattern (sum of sines) as a float EXR."""
    import silica_maya as silica

    y, x = np.mgrid[0:size, 0:size] / size * 2 * math.pi
    img = (0.5 + 0.25 * np.sin(6 * x) * np.sin(4 * y) + 0.25 * np.sin(11 * x + 3 * y)).astype("<f4")
    pfm = path.with_suffix(".pfm")
    with pfm.open("wb") as stream:
        stream.write(f"Pf\n{size} {size}\n-1.0\n".encode())
        stream.write(img[::-1].tobytes())
    subprocess.run([silica._find_tool("oiiotool"), str(pfm), "-d", "float", "-o", str(path)], check=True,
                   capture_output=True)
    pfm.unlink(missing_ok=True)
    return path


def _disp_scene(scene: str):
    """(camera, the displaced shading group the edits change, a displaced object, its displacement
    shader). planes: the displacement test's scene; heavy: the latency scene with every other
    material displaced (200 spheres, a smooth bump map, scale 0.06)."""
    import silica_maya as silica

    if scene == "planes":
        import verify_cycles_displacement as planes

        root = OUT / "disp_planes"
        root.mkdir(exist_ok=True)
        cam, _fine = planes.build_scene(cmds, silica._find_tool("oiiotool"), root)
        if os.environ.get("SILICA_VP_DISP_TEXTURED") == "1":
            # A grey texture on each displaced surface: Viewport 2.0's shader then wants UVs, and
            # MayaHydra gives the meshes their UVs (it leaves them out for untextured shaders).
            grey = root / "grey.exr"
            subprocess.run([silica._find_tool("oiiotool"), "--pattern", "constant:color=0.6,0.6,0.6", "8x8", "3",
                            "-d", "float", "-o", str(grey)], check=True, capture_output=True)
            for sg in _displaced_sgs():
                shader = cmds.listConnections(f"{sg}.surfaceShader")[0]
                tex = cmds.shadingNode("file", asTexture=True, name=f"{shader}Grey")
                cmds.setAttr(f"{tex}.fileTextureName", str(grey), type="string")
                cmds.connectAttr(f"{tex}.outColor", f"{shader}.baseColor", force=True)
        return cam, "TanYMtlSG", "TanY", "TanYDisp"
    cam = heavy_scene()
    bumps = _height_map(OUT / "bumps.exr")
    for i in range(0, 40, 2):
        sg = (cmds.listConnections(f"Mtl{i}.outColor", type="shadingEngine") or [None])[0]
        disp = cmds.shadingNode("displacementShader", asShader=True, name=f"HeavyDisp{i}")
        tex = cmds.shadingNode("file", asTexture=True, name=f"HeavyBump{i}")
        cmds.setAttr(f"{tex}.fileTextureName", str(bumps), type="string")
        cmds.setAttr(f"{tex}.colorSpace", "Raw", type="string")
        cmds.setAttr(f"{tex}.alphaIsLuminance", True)
        cmds.connectAttr(f"{tex}.outAlpha", f"{disp}.displacement")
        cmds.setAttr(f"{disp}.scale", 0.06)
        cmds.connectAttr(f"{disp}.displacement", f"{sg}.displacementShader", force=True)
    sg0 = cmds.listConnections("Mtl0.outColor", type="shadingEngine")[0]
    return cam, sg0, "Heavy0", "HeavyDisp0"


def step_dispvp():
    import silica_maya as silica
    import silica_viewport as vp
    import silica_viewport_overrides as ov

    RESULTS["dispvp"] = {}
    for scene in DISP_SCENES:
        STATE["scene_label"] = f"dispvp_{scene}"
        g = yield from fresh_scene()
        cam, sg, mover, disp_node = _disp_scene(scene)
        look_through(cam)
        yield from settle_and_show()
        views: dict = {}
        out = RESULTS["dispvp"][scene] = {"base_triangles": int(sum(cmds.polyEvaluate(m, triangle=True)
                                                                    for m in cmds.ls(type="mesh", noIntermediate=True)))}
        for mode in DISP_MODES:
            label = f"{scene}_{mode}"
            row = out[mode] = {}
            os.environ["SILICA_VIEWPORT_DISPLACEMENT"] = "1" if mode == "product" else "0"
            _patch_viewport_displacement("none" if mode == "product" else mode)
            # The cost of turning the viewport on with this option: off, then on from cold.
            silica.activate_viewport("", panel())
            yield ("sleep", 1.5)
            row["memory_off_mb"] = _process_footprint_mb()
            t_on = time.time()
            silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
            ov.sync_materials()  # (the activation syncs too; again after the patch, to be sure)
            if mode == "subdivided":
                row.update(_probe_meshes(True))
            if mode == "product":
                row["meshes"] = len(ov._STATE["displaced"])
            got = yield from converge(f"{label}_on", t_on)
            rows = timing_lines(t_on)
            row["on_first_image_s"] = round(rows[0]["wall"] - t_on, 3) if rows else None
            row["on_converged_s"] = round(got[0]["wall"] - t_on, 3) if got else None
            row["memory_on_mb"] = _process_footprint_mb()
            if not got:
                row["error"] = "the viewport did not finish after it was turned on"
                log("dispvp", scene=scene, mode=mode, **row)
                save()
                continue
            # The viewport image, compared with the final frame once the viewport is off (below).
            snap = got[1]
            views[mode] = (read_pfm(SNAP_DIR / snap["file"]).astype(np.float32), (snap["w"], snap["h"]))
            (SNAP_DIR / snap["file"]).unlink(missing_ok=True)
            # Edits: the first image (the 0.3 s target) and the finished one.
            shader = cmds.listConnections(f"{sg}.surfaceShader")[0]
            scale = cmds.getAttr(f"{disp_node}.scale")
            roughness = cmds.getAttr(f"{shader}.specularRoughness")

            def move():
                cmds.move(0, 0.3, 0, mover, relative=True)
                op = STATE.get("probe_ops", {}).get(next((s for s in STATE.get("probe_ops", {}) if f"|{mover}|" in s), ""))
                if op is not None and mode == "subdivided":
                    from pxr import Gf

                    sel = om.MSelectionList()
                    sel.add(mover)
                    m = sel.getDagPath(0).inclusiveMatrix()
                    op.Set(Gf.Matrix4d(*[m.getElement(r, c) for r in range(4) for c in range(4)]))

            def displacement():
                cmds.setAttr(f"{disp_node}.scale", scale * 1.5)
                if mode != "product":  # the measured prototypes do not watch displacement nodes
                    ov.sync_materials([sg])

            edits = [("orbit", lambda: cmds.rotate(0, 6, 0, cam, relative=True, worldSpace=True, pivot=(0, 0, 0))),
                     ("material", lambda: cmds.setAttr(f"{shader}.specularRoughness", 0.9 if roughness < 0.5 else 0.1)),
                     ("material_again", lambda: cmds.setAttr(f"{shader}.specularRoughness", 0.7 if roughness < 0.5 else 0.3)),
                     ("transform", move)]
            if mode != "none":
                edits.append(("displacement", displacement))
            row["edits"] = {}
            syncs: list = []
            original_sync = ov.sync

            def timed_sync(kinds=ov.KINDS):  # how long Moldavite's own update takes after each edit
                t0 = time.time()
                try:
                    return original_sync(kinds)
                finally:
                    syncs.append((sorted(kinds), round(time.time() - t0, 3)))

            ov.sync = timed_sync
            try:
                for name, action in edits:
                    yield ("sleep", 1.0)
                    syncs.clear()
                    if name == os.environ.get("SILICA_VP_SAMPLE_EDIT"):  # diagnosis: where the edit's time goes
                        subprocess.Popen(["/usr/bin/sample", str(os.getpid()), "2", "-file",
                                          str(OUT / f"sample_{label}_{name}.txt")], stdout=subprocess.DEVNULL,
                                         stderr=subprocess.DEVNULL)
                        yield ("sleep", 0.3)
                    t = time.time()
                    action()
                    got = yield from converge(f"{label}_{name}", t)
                    rows = timing_lines(t)
                    row["edits"][name] = {"first_image_s": round(rows[0]["wall"] - t, 3) if rows else None,
                                          "converged_s": round(got[0]["wall"] - t, 3) if got else None,
                                          "silica_sync_s": sum(d for _k, d in syncs),
                                          "syncs": [k for k, _d in syncs][:4]}
            finally:
                ov.sync = original_sync
            # Undo the edits for the next option.
            cmds.rotate(0, -6, 0, cam, relative=True, worldSpace=True, pivot=(0, 0, 0))
            cmds.setAttr(f"{shader}.specularRoughness", roughness)
            cmds.move(0, -0.3, 0, mover, relative=True)
            cmds.setAttr(f"{disp_node}.scale", scale)
            if mode == "subdivided":
                _probe_meshes(False)
            log("dispvp", scene=scene, mode=mode, **row)
            save()
        _patch_viewport_displacement("none")
        os.environ.pop("SILICA_VIEWPORT_DISPLACEMENT", None)
        # The look against the final frame (Moldavite's: true displacement, level 2), rendered once with
        # the viewport off so that the two never hold the scene at the same time.
        silica.activate_viewport("", panel())
        yield ("sleep", 1.5)
        finals: dict = {}
        for mode, (view, key) in views.items():
            if key not in finals:
                t0 = time.time()
                finals[key] = read_exr(final_render(f"dispvp_{scene}", cam, *key))
                out["final_render_s"] = round(time.time() - t0, 2)
            final = finals[key]
            look = compare(view.astype(np.float64), final)
            if scene == "planes":  # black background: the silhouettes
                a, b = luminance(view) > 0.02, luminance(final) > 0.02
                look["silhouette_iou"] = round(float((a & b).sum() / max((a | b).sum(), 1)), 4)
            out[mode]["look"] = look
            write_sheet(f"dispvp_{scene}_{mode}", view.astype(np.float64), final)
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
        save()
    RESULTS["timing_log"] = str(TIMING)


def _set_ai(node: str, attr: str, value, kind: str = "double") -> None:
    """An MtoA shape attribute (added as MtoA would when MtoA is not loaded)."""
    if not cmds.attributeQuery(attr, node=node, exists=True):
        cmds.addAttr(node, longName=attr, attributeType=kind)
    cmds.setAttr(f"{node}.{attr}", value)


def _view_now(label: str, t: float):
    """yield-able: the viewport image finished after t (None if none)."""
    got = yield from converge(label, t)
    if not got:
        return None
    view = read_pfm(SNAP_DIR / got[1]["file"])
    (SNAP_DIR / got[1]["file"]).unlink(missing_ok=True)
    return view


def step_displaced():
    """Moldavite's displaced copies in the viewport (silica_viewport_overrides.sync_displaced): which
    instances get one, per-face materials, flags, the look against the final frame (and, as a
    control, without the copies), the time slider (a keyed mesh, a deforming one), a colour edit in
    place, assignments, MtoA settings, the displacement shader disconnected, hiding, Clay Override,
    the off switch and File > New."""
    import silica_viewport_overrides as ov
    import golden_scenes as golden
    from pxr import UsdGeom, UsdShade

    checks = RESULTS.setdefault("displaced_checks", {})
    STATE["scene_label"] = "displaced"
    g = yield from fresh_scene()
    bumps = _height_map(OUT / "bumps_displaced.exr")
    disp_sg = golden._openpbr(cmds, "DispMtl", (0.6, 0.6, 0.6), rough=0.5)
    plain_sg = golden._openpbr(cmds, "PlainMtl", (0.2, 0.45, 0.8), rough=0.5)
    disp = cmds.shadingNode("displacementShader", asShader=True, name="DispShader")
    tex = cmds.shadingNode("file", asTexture=True, name="DispBumps")
    cmds.setAttr(f"{tex}.fileTextureName", str(bumps), type="string")
    cmds.setAttr(f"{tex}.colorSpace", "Raw", type="string")
    cmds.setAttr(f"{tex}.alphaIsLuminance", True)
    cmds.connectAttr(f"{tex}.outAlpha", f"{disp}.displacement")
    cmds.setAttr(f"{disp}.scale", 0.3)
    cmds.connectAttr(f"{disp}.displacement", f"{disp_sg}.displacementShader", force=True)

    def plane(name, x, z=0.0, sg=disp_sg):
        p = cmds.polyPlane(name=name, width=1.6, height=1.6, sx=8, sy=8)[0]
        cmds.move(x, 0, z, p)
        golden._assign(cmds, sg, p)
        return p

    whole = plane("Whole", -2.0, 0.9)
    inst = cmds.instance(whole, name="WholeInst")[0]
    cmds.move(-2.0, 0, -0.9, inst)
    split = plane("Split", 0.0, 0.9)
    cmds.sets(f"{split}.f[32:63]", edit=True, forceElement=plain_sg)
    flagged = plane("Flagged", 2.0, 0.9)
    cmds.setAttr(f"{cmds.listRelatives(flagged, shapes=True)[0]}.castsShadows", False)
    keyed = plane("Keyed", 2.0, -0.9)
    cmds.setKeyframe(keyed, attribute="translateX", time=1, value=2.0)
    cmds.setKeyframe(keyed, attribute="translateX", time=10, value=2.4)
    bent = plane("Bent", 0.0, -0.9)
    bend, _handle = cmds.nonLinear(bent, type="bend", curvature=0.0)
    cmds.setKeyframe(bend, attribute="curvature", time=1, value=0.0)
    cmds.setKeyframe(bend, attribute="curvature", time=10, value=60.0)
    hidden = plane("Hidden", 4.0, 0.0)
    cmds.setAttr(f"{hidden}.visibility", False)
    ground = cmds.polyPlane(name="Ground", width=20, height=20)[0]
    cmds.move(0, -0.4, 0, ground)
    golden._assign(cmds, plain_sg, ground)
    cmds.currentTime(1)
    golden._area_light(cmds, "DispKey", (2, 6, 5), (-50, 15, 0), 3.0, scale=3.0)
    cam = golden._camera(cmds, pos=(0.0, 4.2, 4.2), rot=(-45.0, 0.0, 0.0))  # the planes fill the frame
    look_through(cam)
    yield from settle_and_show()
    yield ("sleep", 1.0)

    stage = ov._material_stage()
    state = ov._STATE["displaced"]
    names = ("Whole", "Split", "Flagged", "Keyed", "Bent")
    expected = {f"|{n}|{n}Shape" for n in names} | {f"|{inst}|WholeShape"}
    checks["copies_are_the_displaced_instances"] = set(state) == expected
    RESULTS["displaced_copies"] = sorted(state)
    hide = ov._hidden_primvars()

    def pushed(path):
        return json.loads(ov._STATE["pushed_objects"].get(ov.hydra_rprim_path(path), "{}")).get("primvars", {})

    checks["mayahydra_items_hidden_from_every_ray"] = ov._STATE["displaced_hidden"] == expected and all(
        all(pushed(p).get(k) is False for k in hide) for p in expected)
    split_prim = stage.GetPrimAtPath(ov.displaced_prim_path(f"|{split}|SplitShape"))
    faces = {str(UsdShade.MaterialBindingAPI(c).GetDirectBindingRel().GetTargets()[0]):
             list(UsdGeom.Subset(c).GetIndicesAttr().Get()) for c in split_prim.GetChildren()}
    checks["per_face_materials"] = faces == {ov.displaced_material_path(disp_sg): list(range(32)),
                                             ov.hydra_material_path(plain_sg): list(range(32, 64))}
    flag = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(ov.displaced_prim_path(f"|{flagged}|FlaggedShape"))).GetPrimvar(
        "cycles:visibility:shadow")
    checks["flags_on_the_copy"] = bool(flag) and flag.Get() is False
    variant = UsdShade.Material(stage.GetPrimAtPath(ov.displaced_material_path(disp_sg)))
    checks["variant_has_the_displacement"] = bool(variant) and variant.GetDisplacementOutput("cycles").HasConnectedSource()
    mayahydra = UsdShade.Material(stage.GetPrimAtPath(ov.hydra_material_path(disp_sg)))
    checks["mayahydra_material_without_displacement"] = bool(mayahydra) and not (
        mayahydra.GetDisplacementOutput("cycles") and mayahydra.GetDisplacementOutput("cycles").HasConnectedSource())

    # The look against the final frame, and without the copies as a control (it must fail).
    mark_edit()
    result = yield from view_vs_final("displaced", cam)
    RESULTS["displaced_look"] = result
    os.environ["SILICA_VIEWPORT_DISPLACEMENT"] = "0"
    ov._schedule("displaced")
    yield ("sleep", 1.5)
    checks["off_switch_drops_copies_and_shows_mayahydra"] = not state and not any(
        pushed(p).get("cycles:visibility:camera") is False for p in expected)
    mark_edit()
    control = yield from view_vs_final("displaced_off", cam)
    RESULTS["displaced_look_off"] = control
    os.environ.pop("SILICA_VIEWPORT_DISPLACEMENT", None)
    ov._schedule("displaced")
    yield ("sleep", 1.5)
    # Judged after a 3x3 box filter: with MtoA, Auto Bump adds fine detail whose per-pixel noise at
    # the viewport's sample count left 95% of raw pixels within 10% (zero-mean; 99.8% filtered),
    # while the control without copies stays at ~29% either way.
    checks["displaced_look"] = (not result.get("error") and abs((result.get("mean_ratio") or 0) - 1) < 0.03
                                and (result.get("structure_corr") or 0) > 0.98
                                and (result.get("pixels_within_10pct_box3") or 0) > 0.97)
    checks["control_without_copies_fails"] = (not control.get("error")
                                              and (control.get("pixels_within_10pct_box3") or 1) < 0.9
                                              and (control.get("pixels_within_10pct_box3") or 1)
                                              < (result.get("pixels_within_10pct_box3") or 0) - 0.05)
    checks["copies_back_after_the_switch"] = set(state) == expected

    # The time slider: the keyed mesh's copy moves (matrix only), the bent one's points change.
    keyed_copy = stage.GetPrimAtPath(ov.displaced_prim_path(f"|{keyed}|KeyedShape"))
    bent_copy = UsdGeom.Mesh(stage.GetPrimAtPath(ov.displaced_prim_path(f"|{bent}|BentShape")))
    points_before = [tuple(p) for p in bent_copy.GetPointsAttr().Get()]
    cmds.currentTime(10)
    yield ("sleep", 1.5)
    matrix = UsdGeom.Xformable(keyed_copy).ComputeLocalToWorldTransform(0)
    RESULTS["keyed_copy"] = {"x": matrix.ExtractTranslation()[0], "maya_x": cmds.getAttr(f"{keyed}.translateX"),
                             "animated": {k: sorted(v) if isinstance(v, set) else v
                                          for k, v in ov._STATE["animated_displaced"].items()}}
    checks["keyed_copy_follows_the_time_slider"] = abs(matrix.ExtractTranslation()[0] - 2.4) < 1e-3
    points_after = [tuple(p) for p in bent_copy.GetPointsAttr().Get()]
    checks["deformed_copy_follows_the_time_slider"] = points_after != points_before
    cmds.currentTime(1)
    yield ("sleep", 1.5)

    # A colour edit: the materials updated in place (no copy authored again) and the image changes.
    calls = {"in_place": 0}
    original = ov.update_material_in_place

    def counting(*args, **kwargs):
        done = original(*args, **kwargs)
        calls["in_place"] += bool(done)
        return done

    ov.update_material_in_place = counting
    layer = stage.GetRootLayer()
    specs = [layer.GetPrimAtPath(ov.displaced_prim_path(p)) for p in state]
    try:
        t0 = time.time()
        cmds.setAttr("DispMtl.specularRoughness", 0.49)  # a neutral restart: the image before
        before = yield from _view_now("displaced_colour_before", t0)
        t1 = time.time()
        cmds.setAttr("DispMtl.baseColor", 0.9, 0.15, 0.1, type="double3")
        after = yield from _view_now("displaced_colour_after", t1)
    finally:
        ov.update_material_in_place = original
    def red(img):
        return float(img[..., 0].mean() / max(img[..., 2].mean(), 1e-9))

    RESULTS["displaced_colour"] = {"in_place": calls["in_place"],
                                   "red_over_blue": [red(before) if before is not None else None,
                                                     red(after) if after is not None else None]}
    checks["colour_edit_in_place_and_rendered"] = (calls["in_place"] >= 2  # MayaHydra's material and the variant
                                                   and all(spec and not spec.expired for spec in specs)
                                                   and before is not None and after is not None
                                                   and red(after) > red(before) * 1.2)

    # A per-instance assignment: the instance now plain loses its copy, the other keeps it.
    cmds.sets(f"|{inst}|WholeShape", edit=True, forceElement=plain_sg)
    yield ("sleep", 1.5)
    checks["per_instance_assignment"] = (f"|{inst}|WholeShape" not in state and f"|{whole}|WholeShape" in state)
    golden._assign(cmds, disp_sg, f"|{inst}|WholeShape")
    yield ("sleep", 1.5)

    # MtoA's settings on one shape: per-mesh height for that material's copies, Arnold's subdivision.
    _set_ai(cmds.listRelatives(flagged, shapes=True, fullPath=True)[0], "aiDispHeight", 2.0)
    split_shape = cmds.listRelatives(split, shapes=True, fullPath=True)[0]
    _set_ai(split_shape, "aiSubdivType", 2, "long")
    _set_ai(split_shape, "aiSubdivIterations", 3, "long")
    yield ("sleep", 1.5)

    def primvar(path, name):
        value = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(ov.displaced_prim_path(path))).GetPrimvar(name)
        return value.Get() if value else None

    import cycles_render

    heights = {p: primvar(p, cycles_render.DISP_HEIGHT_PRIMVAR) for p in state}
    RESULTS["displaced_heights"] = {p: (list(v) if v is not None else None) for p, v in heights.items()}
    checks["mtoa_height_per_mesh"] = (list(heights.get(f"|{flagged}|FlaggedShape") or []) == [2.0]
                                      and list(heights.get(f"|{whole}|WholeShape") or []) == [1.0])
    checks["mtoa_subdivision"] = primvar(f"|{split}|SplitShape", cycles_render.SUBDIVISION_LEVEL_PRIMVAR) == 3

    # The displacement shader disconnected: no copies; connected again: back.
    cmds.disconnectAttr(f"{disp}.displacement", f"{disp_sg}.displacementShader")
    yield ("sleep", 1.5)
    checks["disconnected_shader_drops_the_copies"] = not state and not ov._STATE["displaced_hidden"]
    cmds.connectAttr(f"{disp}.displacement", f"{disp_sg}.displacementShader", force=True)
    yield ("sleep", 1.5)
    checks["reconnected_shader_brings_them_back"] = set(state) == expected

    # Hidden through its transform: the copy goes and MayaHydra's item shows again; shown: back.
    cmds.setAttr(f"{whole}.visibility", False)
    yield ("sleep", 1.5)
    checks["hidden_instance_loses_its_copy"] = (f"|{whole}|WholeShape" not in state
                                                 and f"|{whole}|WholeShape" not in ov._STATE["displaced_hidden"]
                                                 and pushed(f"|{whole}|WholeShape").get("cycles:visibility:camera") is not False
                                                 and f"|{inst}|WholeShape" in state)
    cmds.setAttr(f"{whole}.visibility", True)
    yield ("sleep", 1.5)
    checks["shown_again_gets_its_copy_back"] = f"|{whole}|WholeShape" in state
    # Clay Override: no displacement, no copies; back again.
    clay = ov._clay_mode()
    checks["clay_override_known"] = clay >= 0
    if clay >= 0:
        cmds.setAttr(f"{g}.shadingMode", clay)
        yield ("sleep", 1.5)
        checks["clay_override_drops_the_copies"] = not state and not ov._STATE["displaced_hidden"]
        cmds.setAttr(f"{g}.shadingMode", 0)
        yield ("sleep", 1.5)
        checks["copies_come_back_after_clay"] = set(state) == expected
    # A texture on the displaced material while MayaHydra's items are hidden, then the displacement
    # shader disconnected: the same items (same shading group) show again with a material that now
    # needs UVs.
    base = cmds.shadingNode("file", asTexture=True, name="DispColour")
    cmds.setAttr(f"{base}.fileTextureName", str(bumps), type="string")
    cmds.setAttr(f"{base}.colorSpace", "Raw", type="string")
    cmds.connectAttr(f"{base}.outColor", "DispMtl.baseColor", force=True)
    yield ("sleep", 1.5)
    cmds.disconnectAttr(f"{disp}.displacement", f"{disp_sg}.displacementShader")
    yield ("sleep", 1.5)
    checks["texture_while_hidden_then_disconnected"] = not state and not ov._STATE["displaced_hidden"]
    mark_edit()
    same_items = yield from view_vs_final("displaced_texture_while_hidden", cam)
    RESULTS["displaced_texture_while_hidden_look"] = same_items
    checks["same_items_shown_again_read_their_uvs"] = (not same_items.get("error")
                                                       and (same_items.get("structure_corr") or 0) > 0.98
                                                       and (same_items.get("pixels_within_10pct") or 0) > 0.95)
    cmds.connectAttr(f"{disp}.displacement", f"{disp_sg}.displacementShader", force=True)
    yield ("sleep", 1.5)
    checks["copies_back_with_the_texture"] = set(state) == expected
    # A textured material without displacement on every plane: they leave the displaced set and
    # MayaHydra's items show again. Their material changed while they were hidden from every ray,
    # when the scene index does not re-read primvars, so showing them again must bring the UVs
    # the texture needs (without them the planes read one texel and the look check fails).
    tex_sg = golden._openpbr(cmds, "TexMtl", (1.0, 1.0, 1.0), rough=0.5)
    colour = cmds.shadingNode("file", asTexture=True, name="TexColour")
    cmds.setAttr(f"{colour}.fileTextureName", str(bumps), type="string")
    cmds.setAttr(f"{colour}.colorSpace", "Raw", type="string")
    cmds.connectAttr(f"{colour}.outColor", "TexMtl.baseColor", force=True)
    golden._assign(cmds, tex_sg, *[f"|{n}" for n in names], f"|{inst}")
    yield ("sleep", 1.5)
    checks["textured_material_leaves_the_set"] = not state and not ov._STATE["displaced_hidden"]
    mark_edit()
    textured = yield from view_vs_final("displaced_textured", cam)
    RESULTS["displaced_textured_look"] = textured
    checks["shown_again_reads_its_uvs"] = (not textured.get("error")
                                           and (textured.get("structure_corr") or 0) > 0.98
                                           and (textured.get("pixels_within_10pct") or 0) > 0.95)
    # File > New: nothing of the old scene is left.
    yield from fresh_scene()
    yield ("sleep", 1.0)
    meshes = stage.GetPrimAtPath(f"{ov.DISPLACED_ROOT}/meshes")
    checks["file_new_clears_the_copies"] = (not ov._STATE["displaced"] and not ov._STATE["displaced_hidden"]
                                            and not (meshes and meshes.GetChildren()))
    log("displaced_checks", **checks)
    save()


_TEX_SIZE = 128


def _checker(first, second, size: int = _TEX_SIZE) -> np.ndarray:
    """An even checker, so the mean is the average of the two colours and the image has structure."""
    y, x = np.mgrid[0:size, 0:size]
    block = size // 4
    on = ((x // block + y // block) % 2) == 0
    rgb = np.empty((size, size, 3), dtype=np.float64)
    rgb[on] = first
    rgb[~on] = second
    return rgb


def _write_png8(path: Path, rgb: np.ndarray, alpha: float | None = None) -> Path:
    """8-bit PNG via silica_pipeline.write_png8. alpha is straight and constant, including 0.5."""
    import silica_pipeline

    height, width = rgb.shape[:2]
    channels = [rgb[..., 0], rgb[..., 1], rgb[..., 2]]
    if alpha is not None:
        channels.append(np.full((height, width), alpha, dtype=np.float64))
    stacked = np.stack([np.clip(np.rint(channel * 255.0), 0, 255) for channel in channels], axis=-1)
    pixels = np.ascontiguousarray(stacked.astype(np.uint8)).tobytes()
    return silica_pipeline.write_png8(path, pixels, width, height, alpha=alpha is not None)


def _bump_mtime(path: Path) -> None:
    """Move the file's mtime at least two seconds later so the idle stat cannot miss the edit."""
    info = path.stat()
    os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns + 2_000_000_000))


def _set_file_alpha(node: str, has_alpha: bool) -> None:
    """fileHasAlpha is what makes Moldavite associate a straight-alpha PNG. Maya sometimes locks it."""
    if not cmds.attributeQuery("fileHasAlpha", node=node, exists=True):
        return
    plug = f"{node}.fileHasAlpha"
    try:
        if cmds.getAttr(plug, lock=True):
            cmds.setAttr(plug, lock=False)
        cmds.setAttr(plug, bool(has_alpha))
    except RuntimeError:
        pass


def _mean_rgb(image: np.ndarray) -> list[float]:
    return [round(float(v), 5) for v in np.asarray(image, dtype=np.float64).reshape(-1, 3).mean(0)]


def _frame_means(image: np.ndarray) -> dict:
    """Full-frame mean, plus the interior of each half. U 0 is camera-left on the textured plane, so the
    right half is the UDIM above 1. The inset stays off the tile seam and the frame edge."""
    height, width, _ = image.shape
    y0, y1 = int(height * 0.08), max(int(height * 0.92), int(height * 0.08) + 1)
    mid = max(1, width // 2)
    inset = max(1, int(width * 0.02))
    band = image[y0:y1]
    left = band[:, inset:max(inset + 1, mid - inset)]
    right = band[:, min(width - 1, mid + inset):max(mid + inset + 1, width - inset)]
    return {"mean": _mean_rgb(image), "left": _mean_rgb(left), "right": _mean_rgb(right)}


def _luma(rgb) -> float:
    return float(np.dot(np.asarray(rgb, dtype=np.float64), (0.2126, 0.7152, 0.0722)))


def _scale_fit(observed, source) -> float:
    """The uniform scale (the light) that best matches source colours to the viewport."""
    observed = np.asarray(observed, dtype=np.float64)
    source = np.asarray(source, dtype=np.float64)
    return float(np.dot(observed, source) / max(float(np.dot(source, source)), 1e-12))


def _toward(start, end, target) -> float:
    """1 when `end` arrives at `target`, 0.5 at the midpoint. 0 when the target is the start."""
    start = np.asarray(start, dtype=np.float64)
    expected = np.asarray(target, dtype=np.float64) - start
    observed = np.asarray(end, dtype=np.float64) - start
    denom = float(np.dot(expected, expected))
    if denom <= 1e-8:
        return 0.0
    return float(np.dot(observed, expected) / denom)


def _matches_final(result) -> bool:
    """The viewport/final agreement the look, motion and open steps use."""
    return (not result.get("error") and abs((result.get("mean_ratio") or 0) - 1) < 0.02
            and (result.get("structure_corr") or 0) > 0.99)


def _rgb_distance(a, b) -> float:
    return float(np.linalg.norm(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)))


def _latest_mean(after: float):
    """Mean colour of the newest viewport snapshot written after `after`, or None."""
    rows = [row for row in snapshots(after) if (SNAP_DIR / row["file"]).is_file()]
    if not rows:
        return None
    try:
        return _mean_rgb(read_pfm(SNAP_DIR / rows[-1]["file"]))
    except (OSError, ValueError):
        return None


def _converged_view(label, t_edit):
    """yield-able: the finished viewport image after t_edit, including a texture that lands on a later
    final (the same extra wait as view_vs_final). Removes the snapshot it reads."""
    got = yield from converge(label, t_edit)
    if not got:
        return None
    yield ("sleep", 1.5)
    requested = got[0]["sample"]
    later = [row for row in timing_lines(got[0]["wall"] + 1e-3)
             if row["kind"] == "final" and row["sample"] == requested]
    if later:
        newer = next((snap for snap in snapshots(later[-1]["wall"] - 1e-4) if snap["sample"] == requested), None)
        if newer:
            (SNAP_DIR / got[1]["file"]).unlink(missing_ok=True)
            got = (later[-1], newer)
    view = read_pfm(SNAP_DIR / got[1]["file"])
    (SNAP_DIR / got[1]["file"]).unlink(missing_ok=True)
    return view


def _wait_for_refresh(case: str, before_mean, t_edit: float):
    """yield-able: up to 10 s of idle time. Log when a viewport image after t_edit moves."""
    started = time.time()
    changed = None
    for _second in range(1, 11):
        yield ("sleep", 1.0)
        mean = _latest_mean(t_edit)
        if mean is None or _rgb_distance(before_mean, mean) <= 0.05:
            continue
        changed = mean
        log("texrefresh", case=case, stage="viewport_changed", seconds=round(time.time() - started, 2), mean=mean)
        break
    else:
        log("texrefresh", case=case, stage="viewport_unchanged", seconds=round(time.time() - started, 2))
    return changed


def _textured_plane(name: str, image: Path, *, has_alpha: bool, tiling: int = 0,
                    default_color=None, uv_span: float = 1.0) -> dict:
    """A plane that fills the frame, a file texture on baseColor, a white directional light, an ortho camera.
    The plane's normal is +Z, so the camera at +Z and the light aimed down -Z see its front. U increases
    toward +X, which is camera-right (the links step's negative X is camera-left)."""
    import golden_scenes

    pixels = RESULTS.get("viewport_pixels") or [1, 1]
    plane_w = 4.0
    visible_h = plane_w * (pixels[1] / max(pixels[0], 1))
    plane = cmds.polyPlane(name=name, width=plane_w, height=visible_h * 1.05, sx=1, sy=1,
                           constructionHistory=False)[0]
    cmds.rotate(90, 0, 0, plane)
    shape = cmds.listRelatives(plane, shapes=True, fullPath=True)[0]
    if uv_span != 1.0:
        cmds.polyEditUV(f"{shape}.map[*]", pivotU=0, pivotV=0, scaleU=uv_span, scaleV=1.0)
    us = cmds.polyEditUV(f"{shape}.map[*]", query=True, uValue=True) or []
    sg = golden_scenes._openpbr(cmds, f"{name}Mtl", (1, 1, 1), rough=1.0)
    shader = cmds.listConnections(f"{sg}.surfaceShader")[0]
    for attr, value in (("specularWeight", 0.0), ("coatWeight", 0.0), ("baseWeight", 1.0)):
        if cmds.attributeQuery(attr, node=shader, exists=True):
            cmds.setAttr(f"{shader}.{attr}", value)
    file_node = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=f"{name}File")
    place = cmds.shadingNode("place2dTexture", asUtility=True, name=f"{name}Place")
    cmds.connectAttr(f"{place}.outUV", f"{file_node}.uvCoord", force=True)
    cmds.setAttr(f"{file_node}.fileTextureName", str(image), type="string")
    cmds.setAttr(f"{file_node}.ignoreColorSpaceFileRules", True)
    cmds.setAttr(f"{file_node}.colorSpace", "Raw", type="string")
    if tiling:
        cmds.setAttr(f"{file_node}.uvTilingMode", tiling)
    if default_color is not None:
        cmds.setAttr(f"{file_node}.defaultColor", *default_color, type="double3")
    _set_file_alpha(file_node, has_alpha)
    cmds.connectAttr(f"{file_node}.outColor", f"{shader}.baseColor", force=True)
    golden_scenes._assign(cmds, sg, plane)
    light = cmds.directionalLight(name=f"{name}Key", intensity=1)
    light_parent = cmds.listRelatives(light, parent=True, fullPath=True)[0]
    cmds.rotate(0, 0, 0, light_parent)
    cmds.move(0, 0, 8, light_parent)
    cmds.setAttr(f"{light}.color", 1, 1, 1, type="double3")
    cam, cam_shape = cmds.camera(name=f"{name}Cam", orthographic=True, orthographicWidth=plane_w)
    cmds.setAttr(f"{cam_shape}.filmFit", 1)  # horizontal: orthographicWidth is the frame width
    cmds.setAttr(f"{cam_shape}.orthographicWidth", plane_w)
    cmds.setAttr(f"{cam}.translateZ", 6)
    cmds.select(clear=True)
    return {"camera": cam, "file": file_node,
            "uv": [round(min(us), 4), round(max(us), 4)] if us else None}


def _texrefresh_keyed_gain(root: Path, record: dict, checks: dict):
    """colorGain keyed from 1 at frame 1 to 0.25 at frame 10. Only the time slider moves between the two views."""
    STATE["scene_label"] = "texrefresh_keyed_gain"
    yield from fresh_scene()
    first, second = (0.80, 0.22, 0.12), (0.18, 0.55, 0.72)
    image = _write_png8(root / "keyed_gain.png", _checker(first, second))
    scene = _textured_plane("KeyedGain", image, has_alpha=False)
    file_node = scene["file"]
    cmds.playbackOptions(minTime=1, maxTime=10, animationStartTime=1, animationEndTime=10)
    cmds.currentTime(1)
    for channel in "RGB":
        cmds.setKeyframe(file_node, attribute=f"colorGain{channel}", time=1, value=1.0)
        cmds.setKeyframe(file_node, attribute=f"colorGain{channel}", time=10, value=0.25)
        cmds.keyTangent(file_node, attribute=f"colorGain{channel}", inTangentType="linear", outTangentType="linear")
    look_through(scene["camera"])
    yield from settle_and_show()
    frame1 = yield from view_vs_final("texrefresh_keyed_f1", scene["camera"])
    # Stamp the comparison clock, then move the time slider and nothing else. The keyed network has to
    # resync on timeChanged; mark_edit does not touch Maya.
    mark_edit()
    cmds.currentTime(10)
    gain = [cmds.getAttr(f"{file_node}.colorGain{channel}") for channel in "RGB"]
    log("texrefresh", case="keyed_gain", stage="frame", frame=cmds.currentTime(q=True),
        color_gain=[round(float(v), 4) for v in gain])
    frame10 = yield from view_vs_final("texrefresh_keyed_f10", scene["camera"])
    luma1 = _luma(frame1["view_mean_rgb"]) if frame1.get("view_mean_rgb") else 0.0
    luma10 = _luma(frame10["view_mean_rgb"]) if frame10.get("view_mean_rgb") else 0.0
    ratio = round(luma10 / luma1, 4) if luma1 > 1e-4 else None
    record["luminance_ratio"] = ratio
    record["keyed_gain"] = {"frame1": frame1, "frame10": frame10, "luminance_ratio": ratio, "uv": scene["uv"]}
    checks["keyed_gain_follows_time"] = ratio is not None and abs(ratio - 0.25) <= 0.05
    checks["keyed_gain_matches_final"] = _matches_final(frame10)
    log("texrefresh", case="keyed_gain", luminance_ratio=ratio, mean_ratio=frame10.get("mean_ratio"),
        structure_corr=frame10.get("structure_corr"), error=frame10.get("error"),
        follows_time=checks["keyed_gain_follows_time"], matches_final=checks["keyed_gain_matches_final"])
    save()


def _texrefresh_external_edit(root: Path, record: dict, checks: dict):
    """Rewrite a straight-alpha PNG on disk. No Maya edit: the idle check has to notice the new mtime."""
    STATE["scene_label"] = "texrefresh_external"
    yield from fresh_scene()
    before_rgb = _checker((0.92, 0.10, 0.08), (0.62, 0.16, 0.06))
    after_rgb = _checker((0.08, 0.20, 0.95), (0.10, 0.55, 0.72))
    image = _write_png8(root / "external.png", before_rgb, alpha=0.5)
    scene = _textured_plane("ExternalEdit", image, has_alpha=True)
    look_through(scene["camera"])
    yield from settle_and_show()
    if not cmds.getAttr(f"{scene['file']}.fileHasAlpha"):
        _set_file_alpha(scene["file"], True)
        mark_edit()
    before = yield from _converged_view("texrefresh_external_before", STATE["t_edit"])
    if before is None:
        checks["external_edit_refreshes"] = False
        checks["external_edit_matches_final"] = False
        log("texrefresh", case="external_edit", stage="before_missing")
        save()
        return
    before_means = _frame_means(before)
    _write_png8(image, after_rgb, alpha=0.5)
    _bump_mtime(image)
    mark_edit()
    changed = yield from _wait_for_refresh("external_edit", before_means["mean"], STATE["t_edit"])
    result = yield from view_vs_final("texrefresh_external", scene["camera"])
    old = [float(v) * 0.5 for v in before_rgb.reshape(-1, 3).mean(0)]
    new = [float(v) * 0.5 for v in after_rgb.reshape(-1, 3).mean(0)]
    after_mean = result.get("view_mean_rgb")
    scale = _scale_fit(before_means["mean"], old)
    progress = _toward(before_means["mean"], after_mean, np.asarray(new) * scale) if after_mean and scale > 1e-4 else 0.0
    record["external_progress"] = round(progress, 4)
    record["external_edit"] = {"before": before_means, "after": after_mean, "progress": record["external_progress"],
                               "scale": round(scale, 4), "idle_mean": changed, "view_vs_final": result}
    checks["external_edit_refreshes"] = progress > 0.5
    checks["external_edit_matches_final"] = _matches_final(result)
    log("texrefresh", case="external_edit", progress=record["external_progress"], mean_ratio=result.get("mean_ratio"),
        structure_corr=result.get("structure_corr"), error=result.get("error"),
        refreshes=checks["external_edit_refreshes"], matches_final=checks["external_edit_matches_final"])
    save()


def _texrefresh_added_tile(root: Path, record: dict, checks: dict):
    """One UDIM tile at first, defaultColor on the missing half. tex.1002.png arrives with no Maya edit."""
    STATE["scene_label"] = "texrefresh_added_tile"
    yield from fresh_scene()
    folder = root / "udim"
    folder.mkdir(parents=True, exist_ok=True)
    tile_1001 = _checker((0.90, 0.12, 0.08), (0.55, 0.10, 0.06))
    tile_1002 = _checker((0.08, 0.22, 0.92), (0.12, 0.50, 0.70))
    _write_png8(folder / "tex.1001.png", tile_1001, alpha=0.5)
    template = folder / "tex.<UDIM>.png"
    default_color = (0.80, 0.12, 0.75)
    scene = _textured_plane("AddedTile", template, has_alpha=True, tiling=3, default_color=default_color, uv_span=2.0)
    look_through(scene["camera"])
    yield from settle_and_show()
    if not cmds.getAttr(f"{scene['file']}.fileHasAlpha"):
        _set_file_alpha(scene["file"], True)
        mark_edit()
    before = yield from _converged_view("texrefresh_added_tile_before", STATE["t_edit"])
    if before is None:
        checks["added_tile_appears"] = False
        checks["added_tile_matches_final"] = False
        log("texrefresh", case="added_tile", stage="before_missing", uv=scene["uv"])
        save()
        return
    before_means = _frame_means(before)
    _write_png8(folder / "tex.1002.png", tile_1002, alpha=0.5)
    mark_edit()
    changed = yield from _wait_for_refresh("added_tile", before_means["mean"], STATE["t_edit"])
    result = yield from view_vs_final("texrefresh_added_tile", scene["camera"], regions=_frame_means)
    after = ((result.get("regions") or {}).get("viewport") or {})
    left_src = [float(v) * 0.5 for v in tile_1001.reshape(-1, 3).mean(0)]
    right_src = [float(v) * 0.5 for v in tile_1002.reshape(-1, 3).mean(0)]
    scale = _scale_fit(before_means["left"], left_src)
    progress = (_toward(before_means["right"], after.get("right"), np.asarray(right_src) * scale)
                if after.get("right") and scale > 1e-4 else 0.0)
    record["added_tile_progress"] = round(progress, 4)
    record["added_tile"] = {"before": before_means, "after": after, "progress": record["added_tile_progress"],
                            "scale": round(scale, 4), "uv": scene["uv"], "idle_mean": changed,
                            "default_color": list(default_color), "view_vs_final": result}
    checks["added_tile_appears"] = progress > 0.5
    checks["added_tile_matches_final"] = _matches_final(result)
    log("texrefresh", case="added_tile", progress=record["added_tile_progress"], uv=scene["uv"],
        mean_ratio=result.get("mean_ratio"), structure_corr=result.get("structure_corr"), error=result.get("error"),
        appears=checks["added_tile_appears"], matches_final=checks["added_tile_matches_final"])
    save()


def step_vp2limit():
    """Moldavite's Viewport 2.0 texture limit (silica_vp2_textures) in a real Maya: set while a panel
    shows the Cycles viewport, the scene's own values back when it leaves, in a saved file and
    after File > Open; the limit again after a save; no modified flag or undo entry from the
    limit itself; a value the user changed meanwhile kept; 0 leaves Maya alone; leaving through the
    panel's own Renderer menu (rendererOverrideName) instead of Moldavite's toggle puts it back too.
    Informative: the modified flag after a whole toggle, with and without the limit."""
    import silica_viewport as vp
    import silica_vp2_textures as vt

    checks = RESULTS.setdefault("vp2limit_checks", {})
    info = RESULTS.setdefault("vp2limit_info", {})
    STATE["scene_label"] = "vp2limit"
    yield from fresh_scene()
    node = "hardwareRenderingGlobals"

    def values():
        return (bool(cmds.getAttr(f"{node}.enableTextureMaxRes")), int(cmds.getAttr(f"{node}.textureMaxResMode")),
                int(cmds.getAttr(f"{node}.textureMaxResolution")))

    def on():
        if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
            vp.activate(panel=panel())

    def off():
        if vp.panel_override(panel()) == vp.CYCLES_OVERRIDE:
            vp.deactivate(panel())

    limit = vt.limit()
    ours = (True, vt.CUSTOM, limit)
    off()
    yield ("sleep", 1.0)
    info["maya_default"] = values()
    own = (True, vt.CUSTOM, 1024)
    cmds.setAttr(f"{node}.enableTextureMaxRes", True)
    cmds.setAttr(f"{node}.textureMaxResMode", vt.CUSTOM)
    cmds.setAttr(f"{node}.textureMaxResolution", 1024)
    cmds.polyCube(name="Vp2LimitCube")
    path = OUT / "vp2limit.ma"
    cmds.file(rename=str(path))
    cmds.file(save=True, type="mayaAscii", force=True)
    checks["saved_scene_is_unmodified"] = not cmds.file(q=True, modified=True)

    # The limit alone: no modified flag, no undo entry.
    undo_before = cmds.undoInfo(q=True, undoName=True)
    vt.apply(True)
    checks["apply_sets_the_limit"] = values() == ours
    checks["apply_leaves_the_scene_unmodified"] = not cmds.file(q=True, modified=True)
    checks["apply_adds_no_undo_entry"] = cmds.undoInfo(q=True, undoName=True) == undo_before
    vt.release()
    checks["release_puts_the_own_values_back"] = values() == own
    checks["release_leaves_the_scene_unmodified"] = not cmds.file(q=True, modified=True)
    checks["release_adds_no_undo_entry"] = cmds.undoInfo(q=True, undoName=True) == undo_before

    # The viewport on and off.
    on()
    yield ("sleep", 2.0)
    checks["viewport_on_sets_the_limit"] = values() == ours
    info["modified_after_toggle_on"] = bool(cmds.file(q=True, modified=True))
    off()
    yield ("sleep", 1.0)
    checks["viewport_off_puts_the_own_values_back"] = values() == own

    # A save while the viewport is on: the file has the scene's values, the limit is back after it.
    on()
    yield ("sleep", 2.0)
    cmds.file(save=True, type="mayaAscii", force=True)
    text = path.read_text(errors="replace")
    sizes = re.findall(r'setAttr "\.(?:textureMaxResolution|tmr)" (\d+)', text)  # Maya writes short names
    info["saved_sizes"] = sizes
    # Maya writes only values that differ from the attribute's default.
    checks["saved_file_has_the_own_size"] = sizes == ([] if info["maya_default"][2] == 1024 else ["1024"])
    checks["limit_again_after_the_save"] = values() == ours
    checks["unmodified_after_the_save"] = not cmds.file(q=True, modified=True)

    # A value the user changes while the limit is set stays.
    cmds.setAttr(f"{node}.textureMaxResolution", 256)
    off()
    yield ("sleep", 1.0)
    checks["user_change_is_kept"] = values() == (True, vt.CUSTOM, 256)
    cmds.setAttr(f"{node}.textureMaxResolution", 1024)
    cmds.file(save=True, type="mayaAscii", force=True)

    # File > Open with the viewport on: the opened scene's values are remembered, the limit is set.
    on()
    yield ("sleep", 2.0)
    cmds.file(str(path), open=True, force=True)
    yield ("sleep", 3.0)
    if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
        RESULTS.setdefault("reactivated", []).append("vp2limit")
        on()
        yield ("sleep", 2.0)
    checks["limit_after_file_open"] = values() == ours
    off()
    yield ("sleep", 1.0)
    checks["opened_scene_values_back"] = values() == own

    # 0 leaves Maya alone (and shows whether the toggle alone marks the scene modified).
    cmds.file(save=True, type="mayaAscii", force=True)
    os.environ[vt.ENV] = "0"
    try:
        on()
        yield ("sleep", 2.0)
        checks["zero_leaves_maya_alone"] = values() == own
        info["modified_after_toggle_on_without_limit"] = bool(cmds.file(q=True, modified=True))
        off()
        yield ("sleep", 1.0)
    finally:
        os.environ.pop(vt.ENV, None)

    # The modified flag a moment after the limit (Maya may mark it at the next idle).
    cmds.file(save=True, type="mayaAscii", force=True)
    vt.apply(True)
    info["modified_right_after_apply"] = bool(cmds.file(q=True, modified=True))
    yield ("sleep", 2.0)
    info["modified_2s_after_apply"] = bool(cmds.file(q=True, modified=True))
    vt.release()
    yield ("sleep", 2.0)
    info["modified_2s_after_release"] = bool(cmds.file(q=True, modified=True))
    cmds.file(save=True, type="mayaAscii", force=True)
    on()
    yield ("sleep", 2.0)
    info["modified_after_later_toggle_on"] = bool(cmds.file(q=True, modified=True))
    off()
    yield ("sleep", 1.0)

    # Leaving through the panel's own Renderer menu (Moldavite's render-override-changed watch).
    on()
    yield ("sleep", 2.0)
    checks["limit_before_the_menu_switch"] = values() == ours
    cmds.modelEditor(panel(), e=True, rendererOverrideName="")
    yield ("sleep", 2.0)
    info["menu_switch_values"] = values()
    checks["menu_switch_puts_the_own_values_back"] = values() == own
    on()
    yield ("sleep", 2.0)
    checks["limit_again_after_the_menu_switch"] = values() == ours
    off()
    yield ("sleep", 1.0)
    log("vp2limit", checks=checks, info=info)
    save()


def step_texrefresh():
    """Three texture-refresh cases. Not in the default STEPS list: SILICA_VP_STEPS=texrefresh.

    keyed_gain keys file.colorGain and moves the time slider. external_edit and added_tile change files
    on disk only; the viewport has to pick that up on the idle source check (about once a second)."""
    root = OUT / "texrefresh"
    root.mkdir(parents=True, exist_ok=True)
    record = RESULTS["texrefresh"] = {
        "luminance_ratio": None, "external_progress": None, "added_tile_progress": None}
    checks = RESULTS["texrefresh_checks"] = {
        "keyed_gain_follows_time": None, "keyed_gain_matches_final": None,
        "external_edit_refreshes": None, "external_edit_matches_final": None,
        "added_tile_appears": None, "added_tile_matches_final": None}
    save()
    yield from _texrefresh_keyed_gain(root, record, checks)
    yield from _texrefresh_external_edit(root, record, checks)
    yield from _texrefresh_added_tile(root, record, checks)
    log("texrefresh", stage="checks", **checks)
    save()


def step_metalfx():
    """Opt-in MetalFX viewport pass (SILICA_VP_PASSES=metalfx:metalfx:0 or metalfx:metalfx:1):
    switch OIDN -> MetalFX 1x -> MetalFX 2x, measure first image after camera move and frame step,
    verify depth AOV overlays (selection highlight, grid) without errors, then switch back to OIDN
    and verify the converged image matches pre-switch OIDN within pass tolerance."""
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden

    STATE["scene_label"] = "metalfx"
    record = RESULTS["metalfx"] = {}
    checks = RESULTS["metalfx_checks"] = {}
    g = yield from fresh_scene()
    cam = golden.SCENES["materials"][0](cmds, silica, OUT)
    # Keyframe the foreground sphere so frame steps move scene geometry.
    plastic_x = cmds.getAttr("Plastic.translateX")
    cmds.setKeyframe("Plastic", attribute="translateX", time=1, value=plastic_x)
    cmds.setKeyframe("Plastic", attribute="translateX", time=5, value=plastic_x + 0.8)
    cmds.keyTangent("Plastic", attribute="translateX", inTangentType="linear", outTangentType="linear")
    cmds.currentTime(1, edit=True)
    cam_pos = cmds.getAttr(f"{cam}.translate")[0]
    cam_rot = cmds.getAttr(f"{cam}.rotate")[0]

    # 1. Baseline converged OIDN image.
    cmds.setAttr(f"{g}.enableDenoise", True)
    cmds.setAttr(f"{g}.viewportDenoiser", 0)
    cmds.setAttr(f"{g}.viewportUpscale", 1.0)
    look_through(cam)
    # Warm up cold Metal kernels and OIDN initialization before stamping the convergence timer
    # when metalfx runs as the first step in a fresh Maya process.
    if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
        t_warm = time.time()
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
        yield ("until", lambda: bool(timing_lines(t_warm)), CONVERGE_TIMEOUT)
    yield from settle_and_show()
    oidn_before = yield from _converged_view("metalfx_oidn_before", STATE["t_edit"])
    checks["oidn_before_converged"] = oidn_before is not None
    save()

    denoiser_attr = "defaultRenderGlobals." + vp.setting_attr("cycles:viewport_denoiser")
    upscale_attr = "defaultRenderGlobals." + vp.setting_attr("cycles:upscale")

    # 2. Switch to MetalFX 1x then 2x and time camera move + frame step.
    for idx, (scale_key, factor) in enumerate((("1x", 1.0), ("2x", 2.0))):
        cmds.setAttr(f"{g}.viewportDenoiser", 1)
        cmds.setAttr(f"{g}.viewportUpscale", factor)
        yield ("sleep", 1.0)
        pushed_denoiser = cmds.getAttr(denoiser_attr) if cmds.objExists(denoiser_attr) else None
        pushed_upscale = cmds.getAttr(upscale_attr) if cmds.objExists(upscale_attr) else None
        checks[f"metalfx_{scale_key}_settings_pushed"] = (
            pushed_denoiser == 1 and pushed_upscale is not None and abs(float(pushed_upscale) - factor) < 1e-4
        )
        t_init = time.time()
        cmds.refresh(force=True)
        yield from converge(f"metalfx_{scale_key}_init", t_init)

        t_cam = time.time()
        cmds.rotate(0, 6, 0, cam, relative=True, worldSpace=True, pivot=(0, 0, 0))
        cmds.refresh(force=True)
        got_cam = yield from converge(f"metalfx_{scale_key}_camera", t_cam)
        cam_timing = scene_image_timing(t_cam, got_cam)

        t_frm = time.time()
        cmds.currentTime(2 + idx, edit=True)
        cmds.refresh(force=True)
        got_frm = yield from converge(f"metalfx_{scale_key}_frame", t_frm)
        frm_timing = scene_image_timing(t_frm, got_frm)

        record[scale_key] = {
            "upscale": factor,
            "camera_move": cam_timing,
            "frame_step": frm_timing,
        }
        checks[f"metalfx_{scale_key}_camera_first_image"] = cam_timing["first_image_s"] is not None
        checks[f"metalfx_{scale_key}_camera_converged"] = cam_timing["status"] == "ok"
        checks[f"metalfx_{scale_key}_frame_first_image"] = frm_timing["first_image_s"] is not None
        checks[f"metalfx_{scale_key}_frame_converged"] = frm_timing["status"] == "ok"
        log("metalfx", scale=scale_key, camera_move=cam_timing, frame_step=frm_timing)
        save()

    # 3. Depth AOV check under MetalFX 2x: selection highlight + grid occluded behind objects.
    errors_before = len(RESULTS["errors"])
    redraws_before = len(STATE["post"])
    grid_before = bool(cmds.modelEditor(panel(), q=True, grid=True))
    cmds.modelEditor(panel(), e=True, grid=True)
    cmds.select("Plastic", replace=True)
    for _ in range(3):
        cmds.refresh(force=True)
        yield ("sleep", 0.4)
    checks["depth_aov_overlay_no_errors"] = (
        len(RESULTS["errors"]) == errors_before
        and len(STATE["post"]) > redraws_before
        and vp.panel_override(panel()) == vp.CYCLES_OVERRIDE
    )
    record["depth_overlay_redraws"] = len(STATE["post"]) - redraws_before
    cmds.select(clear=True)
    cmds.modelEditor(panel(), e=True, grid=grid_before)

    # 4. Switch back to OIDN at the original camera and frame; compare against pre-switch OIDN.
    cmds.currentTime(1, edit=True)
    cmds.setAttr(f"{cam}.translate", *cam_pos, type="double3")
    cmds.setAttr(f"{cam}.rotate", *cam_rot, type="double3")
    cmds.setAttr(f"{g}.viewportDenoiser", 0)
    cmds.setAttr(f"{g}.viewportUpscale", 1.0)
    yield ("sleep", 1.0)
    yield from settle_and_show()
    oidn_after = yield from _converged_view("metalfx_oidn_after", STATE["t_edit"])
    checks["oidn_after_converged"] = oidn_after is not None
    if oidn_before is not None and oidn_after is not None and oidn_before.shape == oidn_after.shape:
        roundtrip = compare(oidn_after, oidn_before)
        write_sheet("metalfx_oidn_before_after", oidn_before, oidn_after)
        record["oidn_roundtrip"] = roundtrip
        checks["oidn_roundtrip_matches"] = _matches_final(roundtrip)
    else:
        record["oidn_roundtrip"] = {"error": "missing or mismatched OIDN before/after snapshot"}
        checks["oidn_roundtrip_matches"] = False
    cmds.setAttr(f"{g}.enableDenoise", False)
    log("metalfx_checks", **checks)
    save()


def step_metalfxdeform():
    """Opt-in MetalFX deformation-AOV live viewport pass (SILICA_VP_PASSES=metalfxdeform:metalfxdeform:0):
    open a copy of SILICA_VP_DEFORM_SCENE (skip cleanly if unset), step ~20 frames under MetalFX 1.5x
    at a fixed small sample count with SILICA_METALFX_DEFORM_AOV off and on, compare steady-state
    frames against high-sample final renders via MAE, verify 'on' MAE < 'off' MAE, and orbit the
    camera after playback stops to verify the stale-delta gate without crashing."""
    import silica_maya as silica
    import silica_viewport as vp
    from analyze_cycles_viewport import (
        evaluate_metalfxdeform_checks,
        image_mae,
        select_deform_compare_frames,
    )
    from production_scene_check import LocalTextures, within

    STATE["scene_label"] = "metalfxdeform"
    raw = os.environ.get("SILICA_VP_DEFORM_SCENE", "").strip()
    if not raw:
        RESULTS["metalfxdeform"] = {"skipped": True, "reason": "SILICA_VP_DEFORM_SCENE unset"}
        RESULTS["metalfxdeform_checks"] = {"skipped": True}
        log("metalfxdeform_skipped", reason="SILICA_VP_DEFORM_SCENE unset")
        save()
        return

    source = Path(raw).expanduser().resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in (".ma", ".mb"):
        raise ValueError(f"Expected a Maya scene file for SILICA_VP_DEFORM_SCENE: {source}")
    output = OUT.resolve()
    if within(output, source.parent) or within(output, (Path.home() / "Documents").resolve()):
        raise ValueError("metalfxdeform needs an output directory outside the scene folder and ~/Documents.")

    work = Path(mkdtemp(prefix="metalfxdeform-", dir=output))
    copy = work / source.name
    shutil.copyfile(source, copy)
    if os.environ.get("SILICA_VP_GPU_DEFORMER") == "0":
        cmds.evaluator(name="deformer", enable=False)

    # prompt=False: a third-party scene can raise a modal dialog on open (legacy render layers)
    # that blocks the GUI run until the watchdog kills it. Without the dialog, GUI Maya raises on the same
    # recoverable read error while the scene is open; record it and go on when the scene loaded.
    open_error = None
    try:
        cmds.file(str(copy), open=True, force=True, executeScriptNodes=False, prompt=False, ignoreVersion=True)
    except RuntimeError as exc:
        open_error = str(exc).strip()
        opened = Path(cmds.file(q=True, sceneName=True) or "").name == copy.name
        if not opened or not cmds.ls(type="mesh"):
            raise
    local = LocalTextures(cmds, source, work / "textures")
    local.retarget_file_nodes()
    camera = silica.resolve_render_camera()
    start_frame = int(round(float(os.environ.get("SILICA_VP_DEFORM_START_FRAME", cmds.currentTime(q=True)))))
    num_frames = max(6, int(os.environ.get("SILICA_VP_DEFORM_FRAMES", "20")))
    view_spp_sqrt = max(1, min(12, int(os.environ.get("SILICA_VP_DEFORM_SPP_SQRT", "1"))))
    view_spp = view_spp_sqrt * view_spp_sqrt
    final_spp = max(16, int(os.environ.get("SILICA_VP_DEFORM_FINAL_SPP", "128")))
    compare_offsets = select_deform_compare_frames(num_frames, count=4)

    silica.set_render_engine("cycles")
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.enableDenoise", True)
    cmds.setAttr(f"{g}.viewportDenoiser", 1)
    cmds.setAttr(f"{g}.viewportUpscale", 1.5)
    cmds.setAttr(f"{g}.adaptiveSampling", False)
    cmds.setAttr(f"{g}.enableMotionBlur", False)
    cmds.setAttr(f"{g}.pixelSamplesSqrt", view_spp_sqrt)
    look_through(camera)

    record = RESULTS["metalfxdeform"] = {
        "open_error": open_error,
        "source": str(source),
        "copy": str(copy),
        "camera": camera,
        "start_frame": start_frame,
        "num_frames": num_frames,
        "upscale": 1.5,
        "view_spp": view_spp,
        "final_spp": final_spp,
        "compare_offsets": compare_offsets,
        "runs": {},
        "comparisons": [],
    }
    captured = {"off": {}, "on": {}}
    ref_size = [None, None]
    prev_env = os.environ.get("SILICA_METALFX_DEFORM_AOV")

    def _run_playback(mode: str, env_value: str):
        if vp.panel_override(panel()) == vp.CYCLES_OVERRIDE:
            vp.deactivate(panel(), restore=False)
            yield ("sleep", 0.5)
        os.environ["SILICA_METALFX_DEFORM_AOV"] = env_value
        cmds.currentTime(start_frame, edit=True)
        look_through(camera)
        t_open = time.time()
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
        got0 = yield from converge(f"metalfxdeform_{mode}_f00", t_open, view_spp)
        frames_log = [{
            "offset": 0,
            "frame": start_frame,
            "frame_change_wall": t_open,
            **scene_image_timing(t_open, got0),
        }]
        if got0:
            snap0 = got0[1]
            ref_size[0], ref_size[1] = snap0["w"], snap0["h"]
            if 0 in compare_offsets:
                captured[mode][0] = read_pfm(SNAP_DIR / snap0["file"])
            (SNAP_DIR / snap0["file"]).unlink(missing_ok=True)
        for offset in range(1, num_frames):
            target = start_frame + offset
            label = f"metalfxdeform_{mode}_f{offset:02d}"
            changed, _, rig_eval = scene_frame_change(label, target)
            got = yield from converge(label, changed, view_spp)
            row = {
                "offset": offset,
                "frame": target,
                "frame_change_wall": changed,
                "rig_evaluation_s": rig_eval,
                **scene_image_timing(changed, got),
            }
            frames_log.append(row)
            if got:
                snap = got[1]
                ref_size[0], ref_size[1] = snap["w"], snap["h"]
                if offset in compare_offsets:
                    captured[mode][offset] = read_pfm(SNAP_DIR / snap["file"])
                (SNAP_DIR / snap["file"]).unlink(missing_ok=True)
            log("metalfxdeform_frame", mode=mode, **row)
        record["runs"][mode] = {"env": env_value, "frames": frames_log}
        save()

    try:
        # 1. Baseline MetalFX 1.5x with deform AOV explicitly disabled ('0').
        yield from _run_playback("off", "0")

        # 2. MetalFX 1.5x with live MayaHydra silica_dP deform AOV enabled ('1').
        yield from _run_playback("on", "1")

        # 3. Stale-delta gate check: playback stopped at the last frame, orbit the camera.
        errors_before = len(RESULTS["errors"])
        orbit_cam = camera
        temp_orbit_cam = None
        saved_cam_xform = None
        can_rotate = all(cmds.getAttr(f"{camera}.{a}", settable=True)
                         for a in ("translateX", "translateY", "translateZ", "rotateX", "rotateY", "rotateZ"))
        if can_rotate:
            saved_cam_xform = (cmds.getAttr(f"{camera}.translate")[0], cmds.getAttr(f"{camera}.rotate")[0])
        else:
            temp_orbit_cam = cmds.camera()[0]
            cmds.xform(temp_orbit_cam, ws=True, m=cmds.xform(camera, q=True, ws=True, m=True))
            look_through(temp_orbit_cam)
            orbit_cam = temp_orbit_cam
        orbit_steps = []
        try:
            for step_idx in range(5):
                t_orb = time.time()
                cmds.rotate(0, 8, 0, orbit_cam, relative=True, worldSpace=True, pivot=(0, 0, 0))
                cmds.refresh(force=True)
                got_orb = yield from converge(f"metalfxdeform_orbit_{step_idx:02d}", t_orb, view_spp)
                orbit_steps.append({"step": step_idx, **scene_image_timing(t_orb, got_orb)})
                if got_orb:
                    (SNAP_DIR / got_orb[1]["file"]).unlink(missing_ok=True)
        finally:
            if saved_cam_xform is not None:
                cmds.setAttr(f"{camera}.translate", *saved_cam_xform[0], type="double3")
                cmds.setAttr(f"{camera}.rotate", *saved_cam_xform[1], type="double3")
            if temp_orbit_cam is not None:
                look_through(camera)
                if cmds.objExists(temp_orbit_cam):
                    cmds.delete(temp_orbit_cam)
        record["post_stop_orbit"] = {
            "steps": orbit_steps,
            "new_errors": len(RESULTS["errors"]) - errors_before,
            "override_active": vp.panel_override(panel()) == vp.CYCLES_OVERRIDE,
        }
        save()

        # 4. High-sample final reference renders at the compared frames.
        if vp.panel_override(panel()) == vp.CYCLES_OVERRIDE:
            vp.deactivate(panel(), restore=False)
            yield ("sleep", 0.5)

        off_maes, on_maes = [], []
        if ref_size[0] and ref_size[1]:
            with ExitStack() as stack:
                local.install(stack)
                for offset in compare_offsets:
                    target = start_frame + offset
                    off_img = captured["off"].get(offset)
                    on_img = captured["on"].get(offset)
                    entry = {"offset": offset, "frame": target}
                    if off_img is None or on_img is None:
                        entry["error"] = "missing viewport capture"
                        record["comparisons"].append(entry)
                        continue
                    cmds.currentTime(target, edit=True)
                    exr = final_render(f"metalfxdeform_ref_f{offset:02d}", camera,
                                       ref_size[0], ref_size[1], samples=final_spp)
                    ref_img = read_exr(exr)
                    shutil.rmtree(exr.parent, ignore_errors=True)
                    if ref_img.shape != off_img.shape or ref_img.shape != on_img.shape:
                        entry["error"] = f"size mismatch {off_img.shape} / {on_img.shape} vs {ref_img.shape}"
                        record["comparisons"].append(entry)
                        continue
                    off_mae = round(image_mae(off_img, ref_img), 6)
                    on_mae = round(image_mae(on_img, ref_img), 6)
                    off_maes.append(off_mae)
                    on_maes.append(on_mae)
                    entry["off_mae"] = off_mae
                    entry["on_mae"] = on_mae
                    entry["delta_mae"] = round(on_mae - off_mae, 6)
                    entry["off_compare"] = compare(off_img, ref_img)
                    entry["on_compare"] = compare(on_img, ref_img)
                    write_sheet(f"metalfxdeform_f{offset:02d}_off_vs_on", off_img, on_img)
                    write_sheet(f"metalfxdeform_f{offset:02d}_on_vs_ref", on_img, ref_img)
                    record["comparisons"].append(entry)
                    log("metalfxdeform_compare", **entry)
                    save()
        record["off_mean_mae"] = round(sum(off_maes) / len(off_maes), 6) if off_maes else None
        record["on_mean_mae"] = round(sum(on_maes) / len(on_maes), 6) if on_maes else None
    finally:
        if prev_env is None:
            os.environ.pop("SILICA_METALFX_DEFORM_AOV", None)
        else:
            os.environ["SILICA_METALFX_DEFORM_AOV"] = prev_env

    checks = RESULTS["metalfxdeform_checks"] = evaluate_metalfxdeform_checks(record)
    log("metalfxdeform_checks", **checks)
    save()


def step_volumes():
    """Opt-in live-viewport stability & display-gap check for volumes (task/viewport-volumes):
    opens aiVolume (VDB), Bifrost volume, and Maya fluid scenes in Cycles live viewport,
    scrubs frames and orbits the camera for several cycles (must not crash), and compares
    the viewport snapshot against the final-frame Cycles render."""
    import silica_maya as silica
    import silica_viewport as vp
    import verify_viewport_volumes as vv

    RESULTS["volumes"] = {}
    checks = RESULTS["volumes_checks"] = {}
    scenes = [
        ("aivolume_vdb", vv.SCENES_DIR / "aivolume_vdb.ma"),
        ("bifrost_volume", vv.BIFROST_VOLUME_SCENE),
        ("maya_fluid", vv.SCENES_DIR / "maya_fluid.ma"),
    ]
    for plugin in ("mtoa", "bifrostGraph"):
        try:
            if not cmds.pluginInfo(plugin, q=True, loaded=True):
                cmds.loadPlugin(plugin, quiet=True)
        except RuntimeError:
            pass

    for label, path in scenes:
        STATE["scene_label"] = f"volumes_{label}"
        entry = RESULTS["volumes"][label] = {"scene": str(path), "survived": False}
        if not path.is_file():
            entry["error"] = f"missing scene: {path}"
            log("volumes", case=label, error=entry["error"])
            save()
            continue
        cmds.file(str(path), open=True, force=True, executeScriptNodes=False, prompt=False, ignoreVersion=True)
        silica.set_render_engine("cycles")
        g = silica.ensure_globals_node()
        cmds.setAttr(f"{g}.pixelSamplesSqrt", SPP_SQRT)
        cmds.setAttr(f"{g}.adaptiveSampling", False)
        cmds.setAttr(f"{g}.enableDenoise", False)
        cam = silica.resolve_render_camera()
        start_frame = int(round(cmds.currentTime(q=True)))
        look_through(cam)
        yield from settle_and_show()

        scrub_frames = [max(1, start_frame - 5 + i) for i in range(10)] + [start_frame]
        for target in scrub_frames:
            cmds.currentTime(target, edit=True)
            cmds.refresh(force=True)
            yield ("sleep", 0.35)

        cam_tr = cmds.listRelatives(cam, parent=True, fullPath=True)[0] if cmds.nodeType(cam) == "camera" else cam
        saved_rot = cmds.getAttr(f"{cam_tr}.rotate")[0]
        for _ in range(12):
            cmds.rotate(0.0, 15.0, 0.0, cam_tr, relative=True, worldSpace=True, pivot=(0.0, 0.0, 0.0))
            cmds.refresh(force=True)
            yield ("sleep", 0.35)
        cmds.setAttr(f"{cam_tr}.rotate", *saved_rot, type="double3")
        cmds.refresh(force=True)
        mark_edit()

        try:
            cmp_res = yield from view_vs_final(f"volumes_{label}", cam)
        except Exception as exc:
            cmp_res = {"error": f"{type(exc).__name__}: {exc}"}
        entry["view_vs_final"] = cmp_res
        entry["override_active"] = vp.panel_override(panel()) == vp.CYCLES_OVERRIDE
        entry["survived"] = True
        checks[f"{label}_survived"] = True
        log("volumes", case=label, survived=True, comparison=cmp_res)
        save()


def _grab_viewport_nav(name: str, *, refresh: bool = False) -> np.ndarray:
    """Read the live composited viewport colour buffer as float32 RGB in [0, 1] and save a PNG."""
    import ctypes
    import maya.api.OpenMaya as om2
    import maya.api.OpenMayaUI as omui2

    view = omui2.M3dView.getM3dViewFromModelPanel(panel())
    if refresh:
        view.refresh(False, True)
    image = om2.MImage()
    view.readColorBuffer(image, True)
    width, height = image.getSize()
    out = OUT / "viewport_nav" / f"{name}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    image.writeToFile(str(out), "png")
    rgba = np.frombuffer(ctypes.string_at(image.pixels(), width * height * 4), dtype=np.uint8)
    return rgba.reshape(height, width, 4)[:, :, :3].astype(np.float32) / 255.0


def _parse_nav_modes(raw: str) -> list[tuple[str, str, float]]:
    modes = []
    for item in (raw or "oidn:1.0,metalfx:1.0,metalfx:1.5,metalfx:2.0").split(","):
        part = item.strip()
        if not part:
            continue
        if ":" in part:
            den, scale_s = part.split(":", 1)
            scale = float(scale_s)
        else:
            den, scale = part, 1.0
        den = den.strip().lower()
        if den not in ("oidn", "metalfx"):
            raise ValueError(f"Unsupported viewport_nav denoiser: {den!r}")
        key = f"{den}_{scale:g}x"
        modes.append((key, den, scale))
    return modes


def step_viewport_nav():
    """Opt-in viewport navigation benchmark (SILICA_VP_PASSES=vpnav:viewport_nav:0, Track R0):
    moves the camera along a fixed orbit -> pan -> stop path across OIDN and MetalFX (1x, 1.5x, 2x)
    on the light golden_materials scene or an optional production scene (SILICA_VP_NAV_SCENE),
    recording refresh p50/p90, edit-to-pixel latency p50/p90, syncs per frame, process memory footprint (unified CPU+GPU),
    and post-settle static-camera temporal stability. The estimator bias test is tests/bias_test.py."""
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden
    from analyze_cycles_viewport import (
        compute_temporal_stability,
        edge_ghost_mae,
        evaluate_viewport_nav_checks,
        high_frequency_energy,
        image_mae,
        nav_loop_image_rates,
        nav_per_image_counts,
        nav_probe_metrics,
        nav_reset_gen_floor,
        nav_step_log_metrics,
        viewport_nav_check_reasons,
    )
    from production_scene_check import LocalTextures, open_scene, within

    STATE["scene_label"] = "viewport_nav"
    errors_before = len(RESULTS["errors"])
    modes = _parse_nav_modes(os.environ.get("SILICA_VP_NAV_MODES", ""))
    orbit_steps = max(2, int(os.environ.get("SILICA_VP_NAV_ORBIT_STEPS", "12")))
    pan_steps = max(2, int(os.environ.get("SILICA_VP_NAV_PAN_STEPS", "8")))
    step_delay = max(0.0, float(os.environ.get("SILICA_VP_NAV_STEP_DELAY", "0.016")))
    nav_spp_sqrt = max(1, min(16, int(os.environ.get("SILICA_VP_NAV_SPP_SQRT", "4"))))
    nav_spp = nav_spp_sqrt * nav_spp_sqrt
    # Static-camera frames measured after the first settled frame (which is excluded): 16 by default.
    static_frames = max(3, int(os.environ.get("SILICA_VP_NAV_STATIC_FRAMES", "16")))
    e2p_probes = max(0, int(os.environ.get("SILICA_VP_NAV_E2P_PROBES", "8")))
    static_delay = max(0.05, float(os.environ.get("SILICA_VP_NAV_STATIC_DELAY", "0.15")))

    raw_scene = os.environ.get("SILICA_VP_NAV_SCENE", "").strip()
    scene_name = "golden_materials"
    if raw_scene:
        source = Path(raw_scene).expanduser().resolve(strict=True)
        if not source.is_file() or source.suffix.lower() not in (".ma", ".mb"):
            raise ValueError(f"Expected a Maya scene file for SILICA_VP_NAV_SCENE: {source}")
        output = OUT.resolve()
        if within(output, source.parent) or within(output, (Path.home() / "Documents").resolve()):
            raise ValueError("viewport_nav needs an output directory outside the scene folder and ~/Documents.")
        work = Path(mkdtemp(prefix="vpnav-", dir=output))
        (work / "workspace.mel").write_text(
            'workspace -fr "scene" "scenes";\n'
            'workspace -fr "sourceImages" "sourceimages";\n'
            'workspace -fr "images" "images";\n',
            encoding="utf-8",
        )
        copy = work / source.name
        shutil.copyfile(source, copy)
        cmds.file(new=True, force=True)
        open_scene(cmds, OUT, work, copy)
        LocalTextures(cmds, source, work / "textures").retarget_file_nodes()
        g = silica.ensure_globals_node()
        silica.set_render_engine("cycles")
        cam = silica.resolve_render_camera()
        scene_name = source.name
    else:
        g = yield from fresh_scene()
        cam = golden.SCENES["materials"][0](cmds, silica, OUT)

    cmds.setAttr(f"{g}.pixelSamplesSqrt", nav_spp_sqrt)
    cmds.setAttr(f"{g}.adaptiveSampling", False)
    cmds.setAttr(f"{g}.enableMotionBlur", False)
    cmds.setAttr(f"{g}.enableDenoise", True)
    # Track R2: SILICA_VP_NAV_METAL_PRESENT=1 turns on the render setting cycles:viewport_metal_present
    # (silicaGlobals.viewportMetalPresent) for this run. The plug-in has no environment switch; this
    # harness variable only sets the setting. An open Cycles panel is restarted by the push, as
    # hdCycles reads the setting when it creates its render pass; every image line of the timing log
    # then carries "present": "metal" (the CPU path logs "cpu").
    metal_present = os.environ.get("SILICA_VP_NAV_METAL_PRESENT", "") == "1"
    cmds.setAttr(f"{g}.viewportMetalPresent", metal_present)
    vp.push_cycles_settings()

    nav_cam = cam
    temp_cam = None
    can_move = all(
        cmds.getAttr(f"{cam}.{a}", settable=True)
        for a in ("translateX", "translateY", "translateZ", "rotateX", "rotateY", "rotateZ")
    )
    if not can_move:
        temp_cam = cmds.camera(name="ViewportNavCam")[0]
        cmds.xform(temp_cam, ws=True, m=cmds.xform(cam, q=True, ws=True, m=True))
        nav_cam = temp_cam
    start_pos = cmds.getAttr(f"{nav_cam}.translate")[0]
    start_rot = cmds.getAttr(f"{nav_cam}.rotate")[0]
    look_through(nav_cam)

    record = RESULTS["viewport_nav"] = {
        "scene": scene_name,
        "spp": nav_spp,
        "orbit_steps": orbit_steps,
        "pan_steps": pan_steps,
        "step_delay_s": step_delay,
        "static_frames": static_frames,
        "requested_modes": [m[0] for m in modes],
        "metal_present_requested": metal_present,
        "modes": {},
    }
    capture_indices = {orbit_steps // 2, orbit_steps - 1, orbit_steps + pan_steps - 1}

    try:
        if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
            t_warm = time.time()
            silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
            yield ("until", lambda: bool(timing_lines(t_warm)), CONVERGE_TIMEOUT)

        for mode_key, denoiser, upscale in modes:
            cmds.setAttr(f"{nav_cam}.translate", *start_pos, type="double3")
            cmds.setAttr(f"{nav_cam}.rotate", *start_rot, type="double3")
            cmds.setAttr(f"{g}.enableDenoise", True)
            cmds.setAttr(f"{g}.viewportDenoiser", 1 if denoiser == "metalfx" else 0)
            cmds.setAttr(f"{g}.viewportUpscale", float(upscale))
            yield ("sleep", 1.0)
            t_warmup = time.time()
            cmds.refresh(force=True)
            yield from converge(f"vpnav_{mode_key}_warmup", t_warmup, nav_spp)
            yield ("sleep", 0.3)

            mem_before = _process_footprint_mb()
            mem_peak = mem_before
            step_rows = []
            motion_last_img = None
            total_steps = orbit_steps + pan_steps
            window_start = None  # the previous step's end: the steps' log windows tile the timeline
            loop_start = time.time()
            capture_windows = []  # the capture steps' windows: the grab blocks the host there
            for idx in range(total_steps):
                phase = "orbit" if idx < orbit_steps else "pan"
                edit_wall = time.time()
                # Largest reset generation the log showed before this edit (see nav_step_log_metrics).
                gen_floor = nav_reset_gen_floor(timing_lines(0.0), draw_timing_lines(0.0), edit_wall)
                if phase == "orbit":
                    cmds.rotate(0.0, 4.0, 0.0, nav_cam, relative=True, worldSpace=True, pivot=(0.0, 0.0, 0.0))
                else:
                    cmds.move(0.15, 0.0, 0.0, nav_cam, relative=True, objectSpace=True)

                t0 = time.perf_counter()
                cmds.refresh(force=True)
                refresh_ms = round((time.perf_counter() - t0) * 1000.0, 2)

                row = {"step": idx, "phase": phase, "refresh_ms": refresh_ms}
                if idx in capture_indices:
                    img = _grab_viewport_nav(f"{mode_key}_step{idx:02d}_{phase}", refresh=False)
                    row["hf_energy"] = round(high_frequency_energy(img), 6)
                    mem_now = _process_footprint_mb()
                    if mem_now is not None and (mem_peak is None or mem_now > mem_peak):
                        mem_peak = mem_now
                    if idx == total_steps - 1:
                        motion_last_img = img
                if step_delay > 0.0:
                    yield ("sleep", step_delay)

                # The step's timing-log window: [previous step's end (first step: the edit), now].
                step_end = time.time()
                lines_from = window_start if window_start is not None else edit_wall - 1e-4
                window_start = step_end
                emitted = [r for r in timing_lines(lines_from) if r["wall"] <= step_end]
                draw_emitted = [r for r in draw_timing_lines(lines_from) if r["wall"] <= step_end]
                posts = [p for p in STATE["post"] if lines_from < p <= step_end]
                last_img_row = emitted[-1] if emitted else None
                last_draw_row = draw_emitted[-1] if draw_emitted else None

                # syncs_in_window / d2h_in_window: SUMS of the image lines' counts over the window (per-image
                # counts come from nav_per_image_counts below). None when the log lacks the fields.
                # edit_to_pixel_ms is NOT recorded per step: the loop edits every ~31 ms and a capture step
                # blocks in the grab, so the nav loop cannot measure it; the probes after the loop do.
                step_metrics = nav_step_log_metrics(emitted, draw_emitted, posts, edit_wall=edit_wall,
                                                    gen_floor=gen_floor)
                step_metrics.pop("edit_to_pixel_ms", None)
                step_metrics.pop("edit_reset_gen", None)
                row.update(step_metrics)
                if idx in capture_indices:
                    capture_windows.append((lines_from, step_end))
                row.update({
                    "images_emitted": len(emitted),
                    "copy_ms": round(max(float(r.get("copy_ms", 0.0)) for r in emitted), 2) if emitted else None,
                    "wait_ms": round(float(last_draw_row.get("wait_ms", 0.0)), 2) if last_draw_row and "wait_ms" in last_draw_row else None,
                    "reset_ms": round(float(last_draw_row.get("reset_ms", 0.0)), 2) if last_draw_row and "reset_ms" in last_draw_row else None,
                    "draw_ms": round(float(last_draw_row.get("draw_ms", 0.0)), 2) if last_draw_row and "draw_ms" in last_draw_row else None,
                    "exec_ms": round(float(last_draw_row.get("exec_ms", 0.0)), 2) if last_draw_row and "exec_ms" in last_draw_row else None,
                    "sample": int(last_img_row["sample"]) if last_img_row and "sample" in last_img_row else None,
                    "effective_size": (
                        [int(last_img_row["ew"]), int(last_img_row["eh"])]
                        if last_img_row and "ew" in last_img_row else None
                    ),
                    "full_size": (
                        [int(last_img_row["fw"]), int(last_img_row["fh"])]
                        if last_img_row and "fw" in last_img_row else None
                    ),
                    "kind": last_img_row.get("kind") if last_img_row else None,
                    "present": last_img_row.get("present") if last_img_row else None,
                })
                step_rows.append(row)

            loop_end = time.time()

            # Real edit-to-pixel probes: nudge, one forced refresh, then leave the host free to idle-draw
            # (short sleeps only, never a grab) until a post-render callback follows the first image that
            # contains the edit, or 2 s pass.
            nav_probes = []
            for p_idx in range(e2p_probes):
                p_edit = time.time()
                p_floor = nav_reset_gen_floor(timing_lines(0.0), draw_timing_lines(0.0), p_edit)
                cmds.rotate(0.0, 1.0 if p_idx % 2 == 0 else -1.0, 0.0, nav_cam, relative=True,
                            worldSpace=True, pivot=(0.0, 0.0, 0.0))
                cmds.refresh(force=True)
                probe = {"probe": p_idx, "edit_to_image_ms": None, "edit_to_pixel_ms": None}
                while time.time() - p_edit < 2.0:
                    yield ("sleep", 0.005)
                    if not any(p >= p_edit for p in STATE["post"]):
                        continue
                    got_p = nav_probe_metrics(timing_lines(p_edit - 1e-4),
                                              [p for p in STATE["post"] if p >= p_edit],
                                              edit_wall=p_edit, gen_floor=p_floor)
                    if got_p["edit_to_pixel_ms"] is not None:
                        probe.update(got_p)
                        break
                else:
                    # timed out: keep the image-side value if an image did arrive
                    probe.update({"edit_to_image_ms": nav_probe_metrics(
                        timing_lines(p_edit - 1e-4), [], edit_wall=p_edit, gen_floor=p_floor)["edit_to_image_ms"]})
                nav_probes.append(probe)
                yield ("sleep", 0.25)

            t_stop = time.time()
            got_stop = yield from converge(f"vpnav_{mode_key}_stop", t_stop, nav_spp)
            settle_end = time.time()
            nav_images = timing_lines(loop_start - 1e-4)
            nav_draws = draw_timing_lines(loop_start - 1e-4)
            nav_metrics = nav_per_image_counts(nav_images, loop_start, settle_end)
            nav_metrics.update(nav_loop_image_rates(nav_images, nav_draws, loop_start, loop_end,
                                                    excluded=capture_windows))
            stop_timing = scene_image_timing(t_stop, got_stop)
            if got_stop:
                (SNAP_DIR / got_stop[1]["file"]).unlink(missing_ok=True)
            stop_img = _grab_viewport_nav(f"{mode_key}_stop_converged", refresh=True)
            stop_hf = round(high_frequency_energy(stop_img), 6)

            # Post-settle static-camera temporal stability (Track R0): the first settled frame is grabbed
            # but excluded; the mean and p90 frame-to-frame MAE cover the `static_frames` frames after it.
            static_imgs = [stop_img]
            for s_idx in range(1, static_frames + 1):
                yield ("sleep", static_delay)
                static_imgs.append(_grab_viewport_nav(f"{mode_key}_static_{s_idx:02d}", refresh=True))
            temporal_stability = compute_temporal_stability(static_imgs, skip_first=1)

            mem_after = _process_footprint_mb()
            process_footprint_mb = {
                "before_mb": mem_before,
                "motion_peak_mb": mem_peak,
                "after_mb": mem_after,
                "delta_mb": (
                    round(mem_after - mem_before, 1)
                    if mem_before is not None and mem_after is not None
                    else None
                ),
            }

            grain_mae = (
                round(image_mae(motion_last_img, stop_img), 6)
                if motion_last_img is not None and motion_last_img.shape == stop_img.shape
                else None
            )
            ghost_mae = (
                round(edge_ghost_mae(motion_last_img, stop_img), 6)
                if motion_last_img is not None and motion_last_img.shape == stop_img.shape
                else None
            )
            if motion_last_img is not None and motion_last_img.shape == stop_img.shape:
                write_sheet(f"vpnav_{mode_key}_motion_vs_stop", motion_last_img, stop_img)

            record["modes"][mode_key] = {
                "denoiser": denoiser,
                "upscale": upscale,
                "steps": step_rows,
                "nav_metrics": nav_metrics,
                "nav_probes": nav_probes,
                "stop_status": stop_timing["status"],
                "stop_first_image_s": stop_timing["first_image_s"],
                "stop_converge_s": stop_timing["converged_s"],
                "stop_samples": stop_timing["samples"],
                "stop_hf_energy": stop_hf,
                "motion_grain_mae": grain_mae,
                "edge_ghost_mae": ghost_mae,
                "process_footprint_mb": process_footprint_mb,
                "temporal_stability": temporal_stability,
            }
            log("viewport_nav_mode", mode=mode_key, stop=stop_timing,
                motion_grain_mae=grain_mae, edge_ghost_mae=ghost_mae, stop_hf_energy=stop_hf,
                process_footprint_mb=process_footprint_mb, temporal_stability=temporal_stability)
            save()

    finally:
        cmds.setAttr(f"{nav_cam}.translate", *start_pos, type="double3")
        cmds.setAttr(f"{nav_cam}.rotate", *start_rot, type="double3")
        if temp_cam is not None:
            look_through(cam)
            if cmds.objExists(temp_cam):
                cmds.delete(temp_cam)
        cmds.setAttr(f"{g}.viewportDenoiser", 0)
        cmds.setAttr(f"{g}.viewportUpscale", 1.0)
        cmds.setAttr(f"{g}.viewportMetalPresent", False)
        cmds.setAttr(f"{g}.enableDenoise", False)

    record["new_errors"] = len(RESULTS["errors"]) - errors_before
    RESULTS["viewport_nav_checks"] = evaluate_viewport_nav_checks(record)
    RESULTS["viewport_nav_check_reasons"] = viewport_nav_check_reasons(record)
    log("viewport_nav_checks", **RESULTS["viewport_nav_checks"],
        reasons=RESULTS["viewport_nav_check_reasons"])
    save()


def _tail_jsonl(path: Path, after: float, max_bytes: int = 1_500_000) -> list[dict]:
    """Rows of a JSONL log with wall > after, reading only the last max_bytes (a 15 minute soak's
    timing log is tens of MB; whole-file parsing every 0.5 s would block the host)."""
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        size = stream.tell()
        stream.seek(max(0, size - max_bytes))
        data = stream.read().decode("utf-8", "replace")
    rows = []
    for line in data.splitlines()[1:] if size > max_bytes else data.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("wall", 0.0) > after:
            rows.append(row)
    return rows


def _soak_converged(t_edit: float, expected: int, size: list[int] | None = None):
    """converged_after() over the log tails: the 'final' line at `expected` samples after t_edit and
    its snapshot. With `size` (the panel port) only a final of that size counts: a resize event looks
    from the event start, where the last orbit image of the old size may still converge."""
    from analyze_cycles_viewport import soak_size_matches

    final = next((r for r in _tail_jsonl(TIMING, t_edit)
                  if r.get("kind") == "final" and r.get("sample") == expected
                  and (size is None or soak_size_matches(r.get("fw"), r.get("fh"), size[0], size[1]))), None)
    if final is None:
        return None
    snap = next((s for s in _tail_jsonl(SNAP_DIR / "snapshots.jsonl", final["wall"] - 1e-4)
                 if s.get("sample") == expected), None)
    return (final, snap) if snap else None


def _soak_port() -> list[int]:
    import maya.api.OpenMayaUI as omui2

    view = omui2.M3dView.getM3dViewFromModelPanel(panel())
    return [int(view.portWidth()), int(view.portHeight())]


def _soak_drop_snapshots() -> None:
    for pfm in SNAP_DIR.glob("*.pfm"):
        pfm.unlink(missing_ok=True)  # reset-cut renders also write snapshots: ~60 MB each during an orbit


def _soak_visible_panels() -> list[str]:
    return [p for p in (cmds.getPanel(visiblePanels=True) or []) if cmds.getPanel(typeOf=p) == "modelPanel"]


def _soak_panel_shows(p: str, cam: str) -> bool:
    try:
        shown = cmds.modelPanel(p, q=True, camera=True) or ""
    except RuntimeError:
        return False
    names = {cam.split("|")[-1]} | {s.split("|")[-1] for s in (cmds.listRelatives(cam, shapes=True) or [])}
    return shown.split("|")[-1] in names


def _soak_rebind(cam: str, event: dict) -> None:
    """After a layout or window change: the panel showing the soak camera keeps the Cycles override.
    Records on the event whether the panel was replaced (rebound) or had lost the override (reactivated)."""
    import silica_maya as silica
    import silica_viewport as vp

    visible = _soak_visible_panels()
    current = STATE.get("panel")
    if current not in visible or not _soak_panel_shows(current, cam):
        showing = [p for p in visible if _soak_panel_shows(p, cam)]
        if current in visible:
            target = current
        else:
            target = showing[0] if showing else (visible[0] if visible else current)
        if target != current:
            event["rebound"] = [current, target]
            STATE["panel"] = target
        if not _soak_panel_shows(target, cam):
            cmds.lookThru(target, cam)
            event["looked_through"] = True
    if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
        silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
        event["reactivated"] = True


def step_presentsoak():
    """Opt-in soak of the Metal present path (Track R2, SILICA_VP_PASSES=presentsoak:presentsoak:0):
    orbit the camera for SILICA_VP_SOAK_SEC (900) and, every SILICA_VP_SOAK_RESIZE_SEC (20), change the
    panel size (Four View / Single Perspective View, Maya main window 100 % <-> ~70 %), settle, grab the
    viewport twice and record what the image line, the panel and the pictures say. SILICA_VP_SOAK_METAL_PRESENT
    "0" runs the same on the CPU path as a control; SILICA_VP_SOAK_MODE is the denoiser mode (default
    metalfx:2.0, e.g. oidn:1.0); SILICA_VP_NAV_SCENE as in viewport_nav. Checks: tests/analyze_cycles_viewport.py
    evaluate_present_soak_checks. Panel "maximize" has no clean Maya command: that resize kind is skipped (noted)."""
    import silica_maya as silica
    import silica_viewport as vp
    import golden_scenes as golden
    from analyze_cycles_viewport import (
        evaluate_present_soak_checks,
        image_mae,
        parse_metal_present_lines,
        present_soak_check_reasons,
        soak_image_valid,
        soak_size_matches,
        summarise_metal_present,
    )
    from production_scene_check import LocalTextures, open_scene, within

    STATE["scene_label"] = "presentsoak"
    errors_before = len(RESULTS["errors"])
    duration = max(1.0, float(os.environ.get("SILICA_VP_SOAK_SEC", "900")))
    resize_sec = max(1.0, float(os.environ.get("SILICA_VP_SOAK_RESIZE_SEC", "20")))
    metal_requested = os.environ.get("SILICA_VP_SOAK_METAL_PRESENT", "1") == "1"
    mode_key, denoiser, upscale = _parse_nav_modes(os.environ.get("SILICA_VP_SOAK_MODE", "metalfx:2.0"))[0]
    # Pause after each orbit step (s). Longer pauses let images finish between edits (leak tests).
    step_sleep = max(0.0, float(os.environ.get("SILICA_VP_SOAK_STEP_SLEEP", "0.016")))
    soak_sqrt = 4
    soak_spp = soak_sqrt * soak_sqrt
    maya_log = OUT / "maya.log"
    log_offset = maya_log.stat().st_size if maya_log.is_file() else 0

    raw_scene = os.environ.get("SILICA_VP_NAV_SCENE", "").strip()
    scene_name = "golden_materials"
    if raw_scene:
        source = Path(raw_scene).expanduser().resolve(strict=True)
        if not source.is_file() or source.suffix.lower() not in (".ma", ".mb"):
            raise ValueError(f"Expected a Maya scene file for SILICA_VP_NAV_SCENE: {source}")
        output = OUT.resolve()
        if within(output, source.parent) or within(output, (Path.home() / "Documents").resolve()):
            raise ValueError("presentsoak needs an output directory outside the scene folder and ~/Documents.")
        work = Path(mkdtemp(prefix="vpsoak-", dir=output))
        (work / "workspace.mel").write_text(
            'workspace -fr "scene" "scenes";\n'
            'workspace -fr "sourceImages" "sourceimages";\n'
            'workspace -fr "images" "images";\n',
            encoding="utf-8",
        )
        copy = work / source.name
        shutil.copyfile(source, copy)
        cmds.file(new=True, force=True)
        open_scene(cmds, OUT, work, copy)
        LocalTextures(cmds, source, work / "textures").retarget_file_nodes()
        g = silica.ensure_globals_node()
        silica.set_render_engine("cycles")
        cam = silica.resolve_render_camera()
        scene_name = source.name
    else:
        g = yield from fresh_scene()
        cam = golden.SCENES["materials"][0](cmds, silica, OUT)

    before = {"metal": bool(cmds.getAttr(f"{g}.viewportMetalPresent")),
              "denoiser": cmds.getAttr(f"{g}.viewportDenoiser"),
              "upscale": cmds.getAttr(f"{g}.viewportUpscale"),
              "denoise": bool(cmds.getAttr(f"{g}.enableDenoise"))}
    cmds.setAttr(f"{g}.pixelSamplesSqrt", soak_sqrt)
    cmds.setAttr(f"{g}.adaptiveSampling", False)
    cmds.setAttr(f"{g}.enableMotionBlur", False)
    cmds.setAttr(f"{g}.enableDenoise", True)
    cmds.setAttr(f"{g}.viewportDenoiser", 1 if denoiser == "metalfx" else 0)
    cmds.setAttr(f"{g}.viewportUpscale", float(upscale))
    cmds.setAttr(f"{g}.viewportMetalPresent", metal_requested)
    vp.push_cycles_settings()

    # Its own camera, bound to the Cycles panel (the scene's camera may be locked).
    soak_cam = cmds.camera(name="PresentSoakCam")[0]
    cmds.xform(soak_cam, ws=True, m=cmds.xform(cam, q=True, ws=True, m=True))
    src_shapes = cmds.listRelatives(cam, shapes=True) or []
    dst_shapes = cmds.listRelatives(soak_cam, shapes=True) or []
    if src_shapes and dst_shapes:
        for attr in ("focalLength", "horizontalFilmAperture", "verticalFilmAperture", "filmFit",
                     "nearClipPlane", "farClipPlane", "orthographic", "orthographicWidth"):
            try:
                cmds.setAttr(f"{dst_shapes[0]}.{attr}", cmds.getAttr(f"{src_shapes[0]}.{attr}"))
            except (RuntimeError, ValueError):
                pass
    look_through(soak_cam)

    # The Maya main window for the window resize kind.
    win = orig_size = None
    window_note = None
    try:
        import shiboken6
        from PySide6 import QtWidgets

        win = shiboken6.wrapInstance(int(omui.MQtUtil.mainWindow()), QtWidgets.QWidget)
        orig_size = (win.width(), win.height())
        orig_maximized = bool(win.isMaximized())
    except Exception as exc:
        win = None
        window_note = f"main window not reachable ({exc}); window resize kind skipped"
    sequence = [("layout", "four_view"), ("layout", "single_view")]
    if win is not None:
        sequence += [("window", "shrink_70"), ("window", "restore_100")]
    notes = ["panel maximize: Maya has no clean panel-maximize command; that kind is skipped"]
    if window_note:
        notes.append(window_note)

    record = RESULTS["presentsoak"] = {
        "scene": scene_name, "mode": mode_key, "duration_s": duration, "resize_sec": resize_sec,
        "metal_present_requested": metal_requested, "before": before, "notes": notes,
        "sequence": [f"{k}:{n}" for k, n in sequence], "events": [], "orbit_steps": 0,
        "size_relation": "fw/fh == panel port size (ratio 1.0, 2 px tolerance per axis)",
    }
    t_warm = time.time()
    t_start = t_end = None
    try:
        if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
            silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
        yield ("sleep", 1.0)
        cmds.refresh(force=True)
        t_warm = time.time()
        cmds.refresh(force=True)
        warm = yield ("until", lambda: _soak_converged(t_warm, soak_spp), CONVERGE_TIMEOUT)
        record["warmup_converged"] = bool(warm)
        log("presentsoak_warmup", converged=bool(warm), metal=metal_requested, mode=mode_key)
        yield ("sleep", 0.3)
        t_warm = time.time()  # image lines after this one must show the requested present
        _soak_drop_snapshots()

        t_start = time.time()
        next_event = t_start + resize_sec
        next_tick = t_start + 30.0
        action = 0
        while time.time() - t_start < duration:
            now = time.time()
            if now >= next_event:
                kind, name = sequence[action % len(sequence)]
                action += 1
                event = {"i": len(record["events"]), "kind": f"{kind}:{name}", "t": round(now - t_start, 2)}
                # Images and convergence count from the event start: a small panel can converge within
                # the 1.5 s settle below, before the forced refresh.
                t_event = time.time()
                if kind == "layout":
                    mel.eval('setNamedPanelLayout "%s"' % ("Four View" if name == "four_view" else "Single Perspective View"))
                else:
                    if name == "shrink_70":
                        if win.isMaximized():
                            win.showNormal()
                        win.resize(int(orig_size[0] * 0.7), int(orig_size[1] * 0.7))
                    else:
                        win.resize(*orig_size)
                    event["window_size"] = [win.width(), win.height()]
                yield ("sleep", 1.0)
                try:
                    _soak_rebind(soak_cam, event)
                except Exception as exc:
                    event["rebind_error"] = str(exc)
                    RESULTS["errors"].append(traceback.format_exc())
                yield ("sleep", 0.5)
                t_edit = time.time()
                settle_port = _soak_port()
                cmds.refresh(force=True)
                done = yield ("until", lambda: _soak_converged(t_event, soak_spp, settle_port), 15.0)
                event["converged"] = bool(done)
                event["converge_s"] = round(time.time() - t_edit, 2)
                img1 = _grab_viewport_nav(f"soak_{event['i']:03d}_a", refresh=True)
                yield ("sleep", 0.3)
                img2 = _grab_viewport_nav(f"soak_{event['i']:03d}_b", refresh=True)
                valid1, why1 = soak_image_valid(img1)
                valid2, why2 = soak_image_valid(img2)
                event["valid"] = bool(valid1 and valid2)
                event["valid_reason"] = why1 or why2
                try:
                    event["still_mae"] = round(image_mae(img1, img2), 6)
                except ValueError as exc:
                    event["still_mae"] = None
                    event["mae_error"] = str(exc)
                port = _soak_port()
                event["port"] = port
                event["grab_size"] = [int(img1.shape[1]), int(img1.shape[0])]
                rows = [r for r in _tail_jsonl(TIMING, t_event - 1e-4) if r.get("kind") in ("update", "final")]
                last = rows[-1] if rows else None
                event["fw"] = int(last["fw"]) if last and "fw" in last else None
                event["fh"] = int(last["fh"]) if last and "fh" in last else None
                event["present"] = last.get("present") if last else None
                event["size_ok"] = soak_size_matches(event["fw"], event["fh"], port[0], port[1])
                record["events"].append(event)
                log("presentsoak_event", **event)
                save()
                _soak_drop_snapshots()
                next_event += resize_sec  # a fixed timeline: events are duration/resize_sec, not slowed by settling
                continue
            if now >= next_tick:
                next_tick = now + 30.0
                log("presentsoak_tick", elapsed=round(now - t_start, 1), orbit_steps=record["orbit_steps"],
                    events=len(record["events"]))
                _soak_drop_snapshots()
            cmds.rotate(0.0, 2.0, 0.0, soak_cam, relative=True, worldSpace=True, pivot=(0.0, 0.0, 0.0))
            cmds.refresh(force=True)
            record["orbit_steps"] += 1
            yield ("sleep", step_sleep)
        t_end = time.time()
    finally:
        try:
            if t_start is not None:
                record["ran_s"] = round((t_end or time.time()) - t_start, 2)
            if win is not None:
                if orig_maximized:
                    win.showMaximized()
                else:
                    win.resize(*orig_size)
            mel.eval('setNamedPanelLayout "Single Perspective View"')
            visible = _soak_visible_panels()
            if STATE.get("panel") not in visible and visible:
                STATE["panel"] = visible[0]
            try:
                look_through(cam)
            except RuntimeError:
                pass
            if cmds.objExists(soak_cam):
                cmds.delete(soak_cam)
            cmds.setAttr(f"{g}.viewportDenoiser", before["denoiser"])
            cmds.setAttr(f"{g}.viewportUpscale", before["upscale"])
            cmds.setAttr(f"{g}.enableDenoise", before["denoise"])
            if vp.panel_override(panel()) != vp.CYCLES_OVERRIDE:
                silica.activate_viewport(vp.CYCLES_OVERRIDE, panel())
            lines_before = len(parse_metal_present_lines(
                maya_log.read_text(errors="replace")[log_offset:] if maya_log.is_file() else ""))
            cmds.setAttr(f"{g}.viewportMetalPresent", before["metal"])
            vp.push_cycles_settings()  # restarts the panel when the value flips: the driver is torn down
            record["restored"] = True
        except Exception:
            RESULTS["errors"].append(traceback.format_exc())
            lines_before = 0
        _soak_drop_snapshots()

    # present per image line after the warm-up (streamed: the log is large).
    counts: dict = {}
    if TIMING.is_file():
        with TIMING.open() as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("wall", 0.0) > t_warm and row.get("kind") in ("update", "final"):
                    key = row.get("present", "missing")
                    counts[key] = counts.get(key, 0) + 1
    record["present_counts"] = counts

    def teardown_lines():
        if not maya_log.is_file():
            return []
        return parse_metal_present_lines(maya_log.read_text(errors="replace")[log_offset:])

    yield ("until", lambda: len(teardown_lines()) > lines_before, 15.0)
    yield ("sleep", 1.0)
    rows = teardown_lines()
    record["teardown_lines"] = rows
    record["teardown"] = summarise_metal_present(rows)

    record["new_errors"] = len(RESULTS["errors"]) - errors_before
    maes = [e["still_mae"] for e in record["events"] if e.get("still_mae") is not None]
    record["worst_still_mae"] = max(maes) if maes else None
    RESULTS["presentsoak_checks"] = evaluate_present_soak_checks(record)
    RESULTS["presentsoak_check_reasons"] = present_soak_check_reasons(record)
    teardown = record["teardown"] or {}
    log("presentsoak_summary", **RESULTS["presentsoak_checks"], reasons=RESULTS["presentsoak_check_reasons"],
        events=len(record["events"]), orbit_steps=record["orbit_steps"], ran_s=record.get("ran_s"),
        worst_still_mae=record["worst_still_mae"], present_counts=counts,
        teardown_frames=teardown.get("frames"), teardown_dropped=teardown.get("dropped"),
        teardown_gpu_errors=teardown.get("gpu_errors"), teardown_blit_fail=teardown.get("blit_fail"))
    save()


def keep_awake():
    """Hold an NSProcessInfo activity (user initiated, latency critical) for this Maya's lifetime,
    as macOS treats an app someone works in. Without it a run on a locked screen or behind other
    windows is App Napped: timers throttled, edits 0.6-0.9 s to the first image instead of ~0.2 s
    (the project notes, latency 23 November). Only this test process; nothing persistent is changed.
    SILICA_VP_APP_NAP=1 leaves it out."""
    if os.environ.get("SILICA_VP_APP_NAP") == "1" or sys.platform != "darwin":
        return None
    import ctypes
    import ctypes.util

    objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
    ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    send0 = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)
    send_str = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p)(address)
    send_activity = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64,
                                     ctypes.c_void_p)(address)
    info = send0(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    reason = send_str(objc.objc_getClass(b"NSString"), objc.sel_registerName(b"stringWithUTF8String:"),
                      b"Moldavite Cycles viewport GUI check")
    user_initiated, latency_critical = 0x00FFFFFF | (1 << 20), 0xFF00000000
    token = send_activity(info, objc.sel_registerName(b"beginActivityWithOptions:reason:"),
                          user_initiated | latency_critical, reason)
    send0(token, objc.sel_registerName(b"retain"))  # held until the process exits
    return token


def main():
    RESULTS["app_nap_prevented"] = bool(keep_awake())
    mel.eval('setNamedPanelLayout "Single Perspective View"')
    target = cmds.getPanel(withFocus=True)
    if cmds.getPanel(typeOf=target) != "modelPanel":
        target = [p for p in cmds.getPanel(visiblePanels=True) if cmds.getPanel(typeOf=p) == "modelPanel"][0]
    STATE["panel"] = target
    view = omui.M3dView.active3dView()
    RESULTS["viewport_pixels"] = [view.portWidth(), view.portHeight()]
    # The end of each of the panel's draws. (Maya's pre-render callback misses most of the Hydra
    # panel's draws; where a draw reads hdCycles' buffers comes from the timing log's "draw" lines.)
    STATE["callbacks"].append(omui.MUiMessage.add3dViewPostRenderMsgCallback(target, lambda *_: STATE["post"].append(time.time())))
    if os.environ.get("SILICA_VP_MTOA") == "1":
        try:
            cmds.loadPlugin("mtoa", quiet=True)
        except RuntimeError as exc:
            RESULTS["errors"].append(f"mtoa: {exc}")
    try:
        RESULTS["mtoa_loaded"] = bool(cmds.pluginInfo("mtoa", q=True, loaded=True))
    except RuntimeError:
        RESULTS["mtoa_loaded"] = False
    for plugin in ("mayaUsdPlugin", "mayaHydra"):
        if not cmds.pluginInfo(plugin, q=True, loaded=True):
            cmds.loadPlugin(plugin, quiet=True)
    if os.environ.get("SILICA_VP_PREFIX_ICONS") == "1":
        # Diagnosis only (test process): leave Show > Lights as Maya set it, as before 32c4a64.
        # Skip the immediate edit and put the icon flags back after the deferred restore.
        import silica_viewport as vp

        vp._hide_light_icons_after_scene_change = lambda: None
        restore = vp._restore_after_new

        def restore_like_before_32c4a64():
            kept = [p for p in (vp._STATE.get("kept") or []) if cmds.modelPanel(p, exists=True)]
            before = {p: cmds.modelEditor(p, q=True, lights=True) for p in kept}
            restore()
            for p, lights in before.items():
                cmds.modelEditor(p, e=True, lights=lights)
            RESULTS.setdefault("prefix_icons", []).append(before)

        vp._restore_after_new = restore_like_before_32c4a64
    log("start", steps=STEPS, panel=target, pixels=RESULTS["viewport_pixels"], mtoa=RESULTS["mtoa_loaded"])
    for name in STEPS:
        RESULTS.setdefault("ran", []).append(name)
        yield from {"wiring": step_wiring, "rslayout": step_rslayout, "look": step_look, "lights": step_lights, "links": step_links,
                    "proxylinks": step_proxy_links,
                    "dome": step_dome, "camera": step_camera,
                    "curves": step_curves, "objects": step_objects, "motion": step_motion,
                    "texrefresh": step_texrefresh, "metalfx": step_metalfx,
                    "metalfxdeform": step_metalfxdeform, "viewport_nav": step_viewport_nav,
                    "presentsoak": step_presentsoak,
                    "griddepth": step_griddepth, "open": step_open,
                    "icons": step_icons, "latency": step_latency, "dispvp": step_dispvp, "scene": step_scene,
                    "crashiso": step_crashiso, "skystress": step_skystress, "volumes": step_volumes,
                    "displaced": step_displaced, "vp2limit": step_vp2limit}[name]()
    # The runner samples the threads parked in -[NSAnimation _runBlocking] at "start" and "ending".
    log("ending")
    yield ("sleep", 3.0)


QtCore.QTimer.singleShot(4000, lambda: run(main()))
