"""Cycles as a render engine without Maya: driver commands, sequence frames and the queue worker.

A stand-in silica-cycles-render (a Python script) writes every --output it is given, so
silica_sequence.run_frame and silica-render-queue.py are exercised end to end.
"""

import importlib
import json
import os
import subprocess
import sys
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
# numpy first loads here, not inside a mock.patch.dict(sys.modules) below: leaving that block drops it from
# sys.modules and its C extension cannot load a second time in one process (aov_exr_to_png imports it).
try:
    import numpy  # noqa: E402, F401
except ImportError:
    pass
import cycles_render  # noqa: E402
import cycles_texture_cache  # noqa: E402
from cycles_preview import CyclesPreviewSession  # noqa: E402
import silica_pipeline as pipeline  # noqa: E402
import silica_sequence as sequence  # noqa: E402

FAKE_DRIVER = """#!{python}
import os, sys, time
from pathlib import Path
args = sys.argv[1:]
texture_fd = os.environ.get("FAKE_CYCLES_TEXTURE_FD")
if texture_fd:
    assert os.fstat(int(texture_fd)).st_ino == int(os.environ["FAKE_CYCLES_TEXTURE_INODE"])
log = os.environ.get("FAKE_CYCLES_LOG")
if log:
    with open(log, "a") as stream:
        stream.write(" ".join(args) + "\\n")
started = os.environ.get("FAKE_CYCLES_STARTED")
if started:
    Path(started).touch()
time.sleep(float(os.environ.get("FAKE_CYCLES_SLEEP", "0")))
if os.environ.get("FAKE_CYCLES_EXIT"):
    sys.stderr.write("fake driver failure\\n")
    raise SystemExit(int(os.environ["FAKE_CYCLES_EXIT"]))
if "--denoise-quality" in args and os.environ.get("FAKE_CYCLES_OIDN_ABORT"):
    raise SystemExit(4)
for i, arg in enumerate(args):
    if arg == "--output":
        kind, path = args[i + 1].split("=", 1)
        if kind == "denoised" and os.environ.get("FAKE_CYCLES_OIDN_FAILURE"):
            continue
        Path(path).write_bytes(("fake " + kind).encode())
"""

SETTINGS = {"max_depth": 6, "max_diffuse_depth": 3, "max_glossy_depth": 4, "max_mirror_depth": 6,
            "adaptive": True, "adaptive_error": 0.03, "sample_clamping": False, "sample_clamping_value": 10.0,
            "transparent_background": False}
NEW_DEFAULTS = {"pixel_filter_type": "blackman_harris", "pixel_filter_width": 1.5, "sampling_seed": 0,
                "lock_sampling_pattern": False, "render_time_limit_seconds": 0.0}
NEW_AOVS = ("position", "cryptomatte_material", "cryptomatte_asset")
MOTIONVEC_BLUR_ADVICE = (
    "motionvec is not rendered with motion blur on: Cycles computes motion vectors only on sharp frames. "
    "Render the vectors with Motion Blur off and add the blur in compositing."
)


def fake_install(root: Path) -> cycles_render.CyclesInstall:
    install = cycles_render.CyclesInstall.at(root)
    install.hydra_plugins.mkdir(parents=True)
    (install.hydra_plugins / "hdCycles.dylib").write_bytes(b"plugin")
    install.driver.write_text(FAKE_DRIVER.format(python=sys.executable))
    install.driver.chmod(0o755)
    return install


def args_of(cmd, flag):
    return [cmd[i + 1] for i, value in enumerate(cmd) if value == flag]


class FrameBufferEngineTests(unittest.TestCase):
    def test_auto_ipr_watches_crease_history_and_historyless_shapes(self):
        qt = SimpleNamespace(
            QtCore=SimpleNamespace(QThread=object, Signal=lambda *args: None),
            QtGui=SimpleNamespace(),
            QtWidgets=SimpleNamespace(QGraphicsView=object, QWidget=object, QMainWindow=object, QDialog=object),
        )
        crease, shape = "polyCrease1", "|pCube1|pCubeShape1"
        cmds = mock.Mock()
        cmds.ls.side_effect = lambda **kwargs: {"polyCrease": [crease], "mesh": [shape]}.get(kwargs.get("type"), [])
        cmds.pluginInfo.return_value = False
        silica = mock.Mock()
        silica.resolve_render_camera.return_value = None
        silica.ensure_globals_node.return_value = "silicaGlobals"
        selection = mock.Mock()
        selection.getDependNode.side_effect = lambda _: selection.add.call_args.args[0]
        messages = mock.Mock(kAttributeSet=1, kConnectionMade=2, kConnectionBroken=4)
        messages.addAttributeChangedCallback.side_effect = lambda node, _: node
        messages.addNodeDirtyPlugCallback.return_value = "mesh dirty callback"
        open_maya = SimpleNamespace(MSelectionList=lambda: selection, MNodeMessage=messages, MMessage=mock.Mock())
        modules = {"maya": SimpleNamespace(cmds=cmds), "maya.api": SimpleNamespace(OpenMaya=open_maya),
                   "PySide6": qt, "silica_maya": silica}
        window = SimpleNamespace(_ipr_nodes=set(), _ipr_node_callbacks=[], _ipr_input_changed=mock.Mock())
        with mock.patch.dict(sys.modules, modules):
            view = importlib.import_module("silica_render_view")
            with mock.patch.object(view, "cmds", cmds):
                window._clear_ipr_node_callbacks = lambda: view.SilicaFrameBuffer._clear_ipr_node_callbacks(window)
                view.SilicaFrameBuffer._watch_ipr_inputs(window)
                callbacks = dict(call.args for call in messages.addAttributeChangedCallback.call_args_list)
                dirty_shape, dirty = messages.addNodeDirtyPlugCallback.call_args.args
                self.assertEqual(dirty_shape, shape)
                self.assertIn("silicaGlobals", callbacks)

                emit = window._ipr_input_changed.emit
                callbacks[crease](messages.kAttributeSet, mock.Mock(), None, None)
                callbacks[shape](messages.kAttributeSet, mock.Mock(), None, None)
                for name in ("creaseData", "creaseVertexData", "visibility"):
                    dirty(shape, mock.Mock(**{"partialName.return_value": name}), None)
                self.assertEqual(emit.call_count, 4)
                with mock.patch.object(cycles_render, "probing_time", return_value=True):
                    callbacks[crease](messages.kAttributeSet, None, None, None)
                    dirty(shape, mock.Mock(**{"partialName.return_value": "creaseData"}), None)
                self.assertEqual(emit.call_count, 4)
                window._clear_ipr_node_callbacks()
                open_maya.MMessage.removeCallback.assert_any_call("mesh dirty callback")

    def test_frame_buffer_uses_cycles_for_render_and_both_ipr_passes(self):
        qt = SimpleNamespace(
            QtCore=SimpleNamespace(QThread=object, Signal=lambda *args: None),
            QtGui=SimpleNamespace(),
            QtWidgets=SimpleNamespace(QGraphicsView=object, QWidget=object, QMainWindow=object, QDialog=object),
        )
        region = (8, 8, 40, 24)
        session = mock.Mock()
        session.stage_path.return_value = Path("kept.cycles.usd")
        window = mock.Mock(_worker=None, _region=region, _cycles_session=session)
        window._btn_progressive.isChecked.return_value = True
        window._btn_metalfx.isChecked.return_value = True
        meta = {"engine": "cycles", "mode": "xpu", "width": 64, "height": 36, "spp": 16}
        stdout = StringIO()
        modules = {"maya": SimpleNamespace(cmds=None), "PySide6": qt}
        with mock.patch.dict(sys.modules, modules), \
                mock.patch.object(cycles_render, "prepare_cycles_job", return_value=([], {}, meta)) as prepare, \
                redirect_stdout(stdout):
            view = importlib.import_module("silica_render_view")
            with mock.patch.object(view, "_RenderWorker") as worker:
                worker.return_value.isRunning.return_value = False
                view.SilicaFrameBuffer.start_async_render(window)
                for refine in (False, True):
                    view.SilicaFrameBuffer.start_async_render(window, ipr=True, refine=refine)
                    self.addCleanup(worker.call_args.kwargs["preview_workspace"].cleanup)

                final, fast, clean = prepare.call_args_list
                self.assertEqual(final, mock.call(region=region))
                self.assertEqual([fast.kwargs["spp"], clean.kwargs["spp"]], [1, 4])
                for job in (fast, clean):
                    self.assertEqual(job.kwargs["region"], region)
                    self.assertEqual(job.kwargs["usd_path"], session.stage_path.return_value)
                    self.assertIs(job.kwargs["preview_session"], session)
                self.assertEqual([call.kwargs["preview_denoise"] for call in worker.call_args_list],
                                 [False, False, True])
                self.assertEqual([call.kwargs["metalfx_upscale"] for call in worker.call_args_list],
                                 [True, False, True])
                self.assertEqual([call.kwargs["cycles_session"] for call in worker.call_args_list],
                                 [None, session, session])
                self.assertTrue(all(call.args[1]["engine"] == "cycles" for call in worker.call_args_list))
        self.assertEqual(stdout.getvalue(), "")


    def test_frame_buffer_and_ipr_show_missing_build(self):
        qt = SimpleNamespace(
            QtCore=SimpleNamespace(QThread=object, Signal=lambda *args: None),
            QtGui=SimpleNamespace(),
            QtWidgets=SimpleNamespace(QGraphicsView=object, QWidget=object, QMainWindow=object, QDialog=object,
                                      QMessageBox=mock.Mock()),
        )
        modules = {"maya": SimpleNamespace(cmds=None), "PySide6": qt, "silica_maya": mock.Mock()}
        window = mock.Mock(_worker=None, _region=None)
        with TemporaryDirectory() as root, mock.patch.dict(os.environ, SILICA_CYCLES_DIR=root), \
                mock.patch.dict(sys.modules, modules):
            view = importlib.import_module("silica_render_view")
            with mock.patch.object(view, "QtWidgets", qt.QtWidgets), mock.patch.object(view, "_RenderWorker") as worker:
                for ipr in (False, True):
                    view.SilicaFrameBuffer.start_async_render(window, ipr=ipr)
                    message = window._info_lbl.setText.call_args.args[0]
                    self.assertIn("cycles_render.find_install did not find", message)
                    self.assertIn(root, message)
                    self.assertIn("$SILICA_CYCLES_DIR", message)
                    self.assertIn("spike/cycles/build-cycles-maya.zsh", message)
                worker.assert_not_called()
            qt.QtWidgets.QMessageBox.warning.assert_called_once()


class MetalArchiveEnvTests(unittest.TestCase):
    """Cycles' Metal binary archives leave a gpuarchiver-* folder per new archive in the user's
    cache for good (24 Nov 2026), so Moldavite's Cycles processes run without them unless asked."""

    def test_driver_env_disables_metal_binary_archives_by_default(self):
        install = cycles_render.CyclesInstall.at("/nowhere")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(install.env()["CYCLES_METAL_DISABLE_BINARY_ARCHIVES"], "1")

    def test_driver_env_keeps_an_explicit_choice(self):
        install = cycles_render.CyclesInstall.at("/nowhere")
        with mock.patch.dict(os.environ, {"CYCLES_METAL_DISABLE_BINARY_ARCHIVES": "0"}, clear=True):
            self.assertEqual(install.env()["CYCLES_METAL_DISABLE_BINARY_ARCHIVES"], "0")

    def test_user_setup_sets_the_default_before_maya_hydra_loads(self):
        fake_maya = SimpleNamespace(utils=SimpleNamespace(executeDeferred=lambda *_: None))
        modules = {"maya": fake_maya, "maya.utils": fake_maya.utils,
                   "silica_mayahydra": SimpleNamespace(startup_check=lambda: None)}
        source = (PROJECT / "maya_scripts" / "userSetup.py").read_text()
        for environ, expected in (({}, "1"), ({"CYCLES_METAL_DISABLE_BINARY_ARCHIVES": "0"}, "0")):
            with mock.patch.dict(os.environ, environ, clear=True), mock.patch.dict(sys.modules, modules):
                exec(compile(source, "userSetup.py", "exec"), {"__name__": "userSetup"})
                self.assertEqual(os.environ["CYCLES_METAL_DISABLE_BINARY_ARCHIVES"], expected)


class DriverCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.install = fake_install(self.root / "cycles")

    def meta(self, **extra):
        return {"exr": "/out/shot.exr", "aov_paths": {"albedo": "/out/aovs/shot.albedo.exr"},
                "light_group_paths": {"key": "/out/aovs/shot.lg_key.exr"},
                "width": 640, "height": 360, "spp": 64, **extra}

    def test_command_maps_settings_outputs_and_region(self):
        cmd = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(region=(10, 20, 110, 220.0)),
                                           {**SETTINGS, "sample_clamping": True, "transparent_background": True},
                                           "/HeroCam", device="CPU")
        self.assertIn("--quiet", cmd)
        self.assertEqual(args_of(cmd, "--output"),
                         ["beauty=/out/shot.exr", "albedo=/out/aovs/shot.albedo.exr", "lg:key=/out/aovs/shot.lg_key.exr"])
        i = cmd.index("--region")
        self.assertEqual(cmd[i + 1:i + 5], ["10", "20", "110", "220"])
        self.assertEqual(args_of(cmd, "--device"), ["CPU"])
        self.assertEqual(args_of(cmd, "--transmission-bounces"), ["6"])
        self.assertEqual(args_of(cmd, "--clamp-direct"), ["10.0"])
        self.assertIn("--transparent", cmd)
        plain = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(region=None), SETTINGS, "/HeroCam")
        self.assertNotIn("--region", plain)
        self.assertNotIn("--transparent", plain)
        self.assertEqual(args_of(plain, "--adaptive-threshold"), ["0.03"])

    def test_only_final_denoise_requests_add_driver_options(self):
        def command(**settings):
            return cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(),
                                                {**SETTINGS, **settings}, "/Cam",
                                                ipr=settings.get("ipr", False))

        for settings in ({"denoise": False}, {"denoise": True, "denoise_mix": 0},
                         {"denoise": True, "ipr": True}):
            with self.subTest(settings=settings):
                cmd = command(**settings)
                self.assertFalse(any(arg.startswith(("--denoise-", "denoised=")) for arg in cmd))
        for quality in ("high", "balanced", "fast"):
            for device in ("auto", "metal", "cpu"):
                for aux in (False, True):
                    for clean in (False, True):
                        with self.subTest(quality=quality, device=device, aux=aux, clean=clean):
                            cmd = command(denoise=True, denoise_mix=50, oidn_quality=quality,
                                          oidn_device=device, oidn_use_aovs=aux, oidn_clean_aux=clean)
                            output = pipeline.denoised_exr_path(Path(self.meta()["exr"]))
                            self.assertIn(f"denoised={output}", args_of(cmd, "--output"))
                            self.assertEqual(args_of(cmd, "--denoise-quality"), [quality])
                            self.assertEqual(args_of(cmd, "--denoise-device"), [device])
                            self.assertEqual(args_of(cmd, "--denoise-prefilter"), ["accurate" if clean else "fast"])
                            # self.meta() exports albedo only: no guides without the normal AOV.
                            self.assertEqual(args_of(cmd, "--denoise-guides"), ["none"])
        both = {"albedo": "/out/aovs/shot.albedo.exr", "normal": "/out/aovs/shot.normal.exr"}
        for aux in (False, True):
            with self.subTest(exported="albedo+normal", aux=aux):
                cmd = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(aov_paths=both),
                                                   {**SETTINGS, "denoise": True, "oidn_use_aovs": aux}, "/Cam")
                self.assertEqual(args_of(cmd, "--denoise-guides"), ["albedo-normal" if aux else "none"])

    def test_default_options_keep_the_old_still_command(self):
        def command(cfg, **kwargs):
            return cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), cfg, "/Cam", **kwargs)

        legacy = command(SETTINGS)
        self.assertEqual(command({**SETTINGS, **NEW_DEFAULTS}), legacy)
        self.assertEqual(command(SETTINGS, sequence_frame=17), legacy)
        for flag in ("--filter-type", "--filter-width", "--seed", "--time-limit"):
            self.assertNotIn(flag, legacy)

    def test_filter_type_width_seed_and_time_limit(self):
        for filter_type in ("blackman_harris", "box", "gaussian"):
            with self.subTest(filter_type=filter_type):
                cfg = {**SETTINGS, "pixel_filter_type": filter_type, "pixel_filter_width": 2.25,
                       "sampling_seed": -17, "render_time_limit_seconds": 0.25}
                cmd = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), cfg, "/Cam")
                self.assertEqual(args_of(cmd, "--filter-type"), [] if filter_type == "blackman_harris" else [filter_type])
                self.assertEqual(args_of(cmd, "--filter-width"), ["2.25"])
                self.assertEqual(args_of(cmd, "--seed"), ["-17"])
                self.assertEqual(args_of(cmd, "--time-limit"), ["0.25"])

    def test_sequence_seed_uses_the_frame_not_usd_time(self):
        def command(frame, *, time=None, **settings):
            cfg = {**SETTINGS, **NEW_DEFAULTS, **settings}
            return cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(time=time), cfg, "/Cam",
                                                sequence_frame=frame)

        frames = (-37, -1, 0, 1, 12, 13)
        seeds = [args_of(command(frame), "--seed") for frame in frames]
        self.assertEqual(len({tuple(seed) for seed in seeds}), len(frames))
        self.assertEqual(seeds, [args_of(command(frame), "--seed") for frame in frames])
        self.assertEqual(args_of(command(12, time=500.25), "--seed"), seeds[-2])
        self.assertNotEqual(args_of(command(12, sampling_seed=3), "--seed"), seeds[-2])
        for frame in frames:
            with self.subTest(frame=frame):
                locked = command(frame, sampling_seed=17, lock_sampling_pattern=True)
                self.assertEqual(args_of(locked, "--seed"), ["17"])
                self.assertNotIn("--seed", command(frame, lock_sampling_pattern=True))

    def test_retargeting_preserves_final_settings_and_omits_the_preview_time_limit(self):
        paths = {name: f"/out/aovs/{name}.exr" for name in ("cryptomatte", *NEW_AOVS)}
        meta = self.meta(aov_paths=paths)
        settings = {**SETTINGS, "pixel_filter_type": "gaussian", "pixel_filter_width": 2.0,
                    "sampling_seed": 17, "render_time_limit_seconds": 3.5}
        meta["cycles"] = {"root": str(self.install.root), "usd": "/w/shot.cycles.usd", "camera": "/Cam",
                          "device": "CPU", "settings": settings}
        final = cycles_render.command_for(meta, exr="/stage/shot.exr", aov_paths=paths)
        preview = cycles_render.command_for(meta, exr="/stage/preview.exr", spp=1, ipr=True)
        self.assertEqual(args_of(final, "--output"), ["beauty=/stage/shot.exr",
                                                     *(f"{kind}={path}" for kind, path in paths.items())])
        self.assertEqual(args_of(final, "--time-limit"), ["3.5"])
        self.assertNotIn("--time-limit", preview)
        for command in (final, preview):
            self.assertEqual(args_of(command, "--filter-type"), ["gaussian"])
            self.assertEqual(args_of(command, "--filter-width"), ["2.0"])
            self.assertEqual(args_of(command, "--seed"), ["17"])

    def test_proxy_time_mapping_reads_the_rate_across_the_motion_window(self):
        # An expression-driven proxy's rate comes from DG-context reads across the stage's motion window, which
        # do not move the scene's time (no timeChanged). currentTime -update false read a stale value there
        # (rate 0, a frozen proxy under motion blur). Only when the context read at the frame disagrees with
        # outTime does the time move, with a full update, flagged by probing_time().
        class FakeCmds:
            def __init__(self, sources, rate, context_offset=0.0):
                self.sources, self.rate, self.offset = sources, rate, context_offset
                self.now, self.moves, self.probing, self.context_times = 10.0, [], [], []

            def value(self, at):
                return 15.0 + self.rate * (at - 10.0)

            def getAttr(self, plug, time=None):
                assert plug == "P.outTime", plug
                if time is None:
                    return self.value(self.now)
                self.context_times.append(time)
                return self.value(time) + self.offset

            def listConnections(self, plug, **_):
                return self.sources

            def currentTime(self, value, update=True):
                assert update is True
                self.moves.append(value)
                self.probing.append(cycles_render.probing_time())
                self.now = value

        blur = (10.0, 10.25, 10.5)
        expression = ["unitToTimeConversion1.output"]
        vectors = (9.0, 10.0, 11.0)
        for sources, times, offset, expected, moves, context in (
                ([], blur, 0.0, (15.0, 0.0), [], []),
                (["time1.outTime"], blur, 0.0, (15.0, 1.0), [], []),
                (expression, (), 0.0, (15.0, 1.0), [], []),  # a sharp frame reads the code alone
                (expression, blur, 0.0, (15.0, 0.5), [], [10.0, 10.5, 10.0]),
                (expression, vectors, 0.0, (15.0, 0.5), [], [10.0, 11.0, 9.0]),
                (expression, vectors, 14.94, (15.0, 0.5), [11.0, 10.0], [10.0]),
                (expression, blur, 14.94, (15.0, 0.5), [10.5, 10.0], [10.0]),
                (expression, (9.75, 10.0, 10.25), 14.94, (15.0, 0.5), [9.75, 10.25, 10.0], [10.0]),
                (expression, (9.5, 9.75, 10.0), 14.94, (15.0, 0.5), [9.5, 10.0], [10.0])):
            with self.subTest(sources=sources, times=times, offset=offset):
                fake = FakeCmds(sources, 0.5, offset)
                self.assertEqual(
                    cycles_render.proxy_time_mapping(fake, "P", 10.0, times, motion_pass=times == vectors), expected)
                self.assertEqual(fake.moves, moves)
                self.assertEqual(fake.context_times, context)
                self.assertTrue(all(fake.probing))
                self.assertFalse(cycles_render.probing_time())

    def test_single_threaded_restores_the_thread_count(self):
        # Sequence exports run with one Maya thread (byte-identical stages for Skip Existing) and give Maya back
        # the count it had, also after an error; a Maya without the command or already at one thread is left alone.
        class FakeCmds:
            def __init__(self, threads):
                self.threads, self.calls = threads, []

            def threadCount(self, query=False, numberOfThreads=None):
                if self.threads is None:
                    raise RuntimeError("no threadCount")
                if query:
                    return self.threads
                self.calls.append(numberOfThreads)
                self.threads = numberOfThreads

        fake = FakeCmds(14)
        with cycles_render.single_threaded(fake):
            self.assertEqual(fake.threads, 1)
        self.assertEqual((fake.threads, fake.calls), (14, [1, 14]))
        fake = FakeCmds(8)
        with self.assertRaises(ValueError):
            with cycles_render.single_threaded(fake):
                raise ValueError("export failed")
        self.assertEqual((fake.threads, fake.calls), (8, [1, 8]))
        for threads in (1, None):
            fake = FakeCmds(threads)
            with cycles_render.single_threaded(fake):
                pass
            self.assertEqual(fake.calls, [])

    def test_without_cached_playback_turns_it_back_on(self):
        # GUI Maya's Cached Playback keeps every frame a sequence export evaluates: off meanwhile, on again after
        # (also after an error); off already, or a batch Maya without the evaluator: left alone.
        class FakeCmds:
            def __init__(self, enabled):
                self.enabled, self.calls = enabled, []

            def evaluator(self, name, query=False, enable=None):
                assert name == "cache"
                if self.enabled is None:
                    raise RuntimeError("no cache evaluator")
                if query:
                    return self.enabled
                self.calls.append(enable)
                self.enabled = enable

        fake = FakeCmds(True)
        with cycles_render.without_cached_playback(fake):
            self.assertFalse(fake.enabled)
        self.assertEqual((fake.enabled, fake.calls), (True, [False, True]))
        fake = FakeCmds(True)
        with self.assertRaises(KeyError):
            with cycles_render.without_cached_playback(fake):
                raise KeyError("export failed")
        self.assertEqual((fake.enabled, fake.calls), (True, [False, True]))
        for enabled in (False, None):
            fake = FakeCmds(enabled)
            with cycles_render.without_cached_playback(fake):
                pass
            self.assertEqual(fake.calls, [])

    def test_proxy_layer_offset_reads_the_proxy_time(self):
        # USD: stage time s = offset + scale * root_tcps / file_tcps * file time l. The proxy's file must be read at
        # code + per_frame * (s - frame) (MayaUSD's mapping of the proxy's time attribute).
        def file_time(s, offset, scale, file_tcps, root_tcps):
            return (s - offset) / (scale * root_tcps / file_tcps)

        for code, per_frame, frame, file_tcps, root_tcps in ((10, 1, 10, 30, 24), (15, 1, 10, 30, 24),
                                                              (5, 0.5, 10, 24, 30), (0, 0, 10, 30, 24),
                                                              (7.25, 2, 3.5, 24, 24)):
            with self.subTest(code=code, per_frame=per_frame):
                offset, scale = cycles_render.proxy_layer_offset(code, per_frame, frame, file_tcps, root_tcps)
                for s in (frame - 0.5, frame - 0.25, frame, frame + 0.25, frame + 1):
                    expected = code + per_frame * (s - frame)
                    self.assertAlmostEqual(file_time(s, offset, scale, file_tcps, root_tcps), expected, places=5)

    def test_motion_blur_renders_the_exported_frame_over_the_shutter(self):
        blur = {**SETTINGS, "enable_motion_blur": True, "shutter": 0.5}
        for position, offsets in (("start", []), ("center", ["-0.25"]), ("end", ["-0.5"])):
            with self.subTest(position=position):
                cfg = {**blur, "shutter_position": position}
                cmd = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(time=12.0), cfg, "/C")
                self.assertEqual((args_of(cmd, "--time"), args_of(cmd, "--shutter")), (["12"], ["0.5"]))
                self.assertEqual(args_of(cmd, "--shutter-offset"), offsets)
                vector_meta = self.meta(time=12.0, aov_paths={"motionvec": "/out/shot.motionvec.exr"})
                vector_cmd = cycles_render.driver_command(self.install, Path("/s.usd"), vector_meta,
                                                           {**cfg, "shutter": 0.0}, "/C")
                self.assertIn("--motion-pass", vector_cmd)
                self.assertNotIn("--shutter", vector_cmd)
                self.assertNotIn("--shutter-offset", vector_cmd)
        # Auto-IPR renders with motion blur forced off: no shutter flags, whatever the position.
        sharp_end = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(time=12.0),
                                                 {**blur, "enable_motion_blur": False, "shutter_position": "end"},
                                                 "/C", ipr=True)
        self.assertNotIn("--shutter", sharp_end)
        self.assertNotIn("--shutter-offset", sharp_end)
        off = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(time=12.0),
                                           {**blur, "enable_motion_blur": False}, "/C")
        # A stage with a frame (motion samples or USD proxies) is read at it, blurred or not.
        self.assertNotIn("--shutter", off)
        self.assertNotIn("--shutter-offset", off)
        self.assertEqual(args_of(off, "--time"), ["12"])
        self.assertNotIn("--motion-pass", off)
        self.assertNotIn("--time", cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(),
                                                                {**blur, "enable_motion_blur": False}, "/C"))
        no_time = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), blur, "/C")
        self.assertNotIn("--shutter", no_time)  # a stage without the export's samples
        self.assertNotIn("--shutter-offset", no_time)
        subframe = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(time=1001.125), blur, "/C")
        self.assertEqual(args_of(subframe, "--time"), ["1001.125"])  # MayaUSD's sample times, exactly
        self.assertEqual(cycles_render.motion_shutter({"enable_motion_blur": True, "shutter": 2.0}), 1.0)
        self.assertEqual(cycles_render.motion_shutter({"enable_motion_blur": False, "shutter": 0.5}), 0.0)
        self.assertIn("shutter", cycles_render.DRIVER_SETTINGS)  # kept for IPR previews (command_for)
        self.assertIn("shutter_position", cycles_render.DRIVER_SETTINGS)

    def test_motion_window_uses_the_configured_position(self):
        cfg = {"enable_motion_blur": True, "shutter": 0.5}
        self.assertEqual(cycles_render.motion_window(cfg), (-0.25, 0.5))
        for position, offset in (("start", 0.0), ("center", -0.25), ("end", -0.5)):
            with self.subTest(position=position):
                positioned = {**cfg, "shutter_position": position}
                self.assertEqual(cycles_render.motion_window(positioned), (offset, 0.5))
                self.assertEqual(cycles_render.motion_window({**positioned, "enable_motion_blur": False}), (0.0, 0.0))
                self.assertEqual(cycles_render.motion_window({**positioned, "shutter": 0.0}), (0.0, 0.0))

    def test_shading_toggles_set_bounce_limits(self):
        def bounces(**cfg):
            cmd = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), {**SETTINGS, **cfg}, "/C")
            return tuple(int(args_of(cmd, flag)[0]) for flag in
                         ("--max-bounces", "--diffuse-bounces", "--glossy-bounces", "--transmission-bounces",
                          "--volume-bounces"))

        self.assertEqual(bounces(), (6, 3, 4, 6, 0))
        self.assertEqual(bounces(max_depth=2), (6, 3, 4, 6, 0), "total bounces covers the largest lobe limit")
        self.assertEqual(bounces(max_volume_depth=3), (6, 3, 4, 6, 3))
        self.assertEqual(bounces(max_volume_depth=8), (8, 3, 4, 6, 8), "total bounces covers volume depth")
        self.assertEqual(bounces(enable_gi=False, max_volume_depth=3), (6, 0, 4, 6, 0))
        self.assertEqual(bounces(enable_reflections=False), (6, 3, 0, 6, 0))
        self.assertEqual(bounces(enable_refractions=False), (6, 3, 4, 0, 0))
        self.assertEqual(bounces(shading_mode="direct_only", max_volume_depth=3), (0, 0, 0, 0, 0))
        self.assertEqual(bounces(enable_gi=False, enable_reflections=False, enable_refractions=False), (0, 0, 0, 0, 0))
        self.assertEqual(bounces(shading_mode="clay_override"), (6, 3, 4, 6, 0))
        self.assertEqual(bounces(max_glossy_depth=8, enable_reflections=False), (6, 3, 0, 6, 0),
                         "refractions use the mirror depth when reflections are off")
        self.assertEqual(bounces(max_glossy_depth=8), (8, 3, 8, 8, 0))
        self.assertTrue(set(cycles_render.DRIVER_SETTINGS) >= {"shading_mode", "enable_gi", "enable_reflections",
                                                                "enable_refractions", "max_volume_depth"})

    def test_command_for_retargets_a_prepared_job(self):
        meta = self.meta(region=(0, 0, 32, 32))
        meta["cycles"] = {"root": str(self.install.root), "usd": "/w/shot.cycles.usd", "camera": "/Cam",
                          "device": "METAL", "settings": SETTINGS}
        cmd = cycles_render.command_for(meta, exr="/stage/preview.exr", size=(160, 90), spp=1, adaptive=False)
        self.assertEqual(cmd[0], str(self.install.driver))
        self.assertEqual(args_of(cmd, "--input"), ["/w/shot.cycles.usd"])
        self.assertEqual(args_of(cmd, "--output"), ["beauty=/stage/preview.exr"])
        self.assertEqual((args_of(cmd, "--width"), args_of(cmd, "--height"), args_of(cmd, "--samples")),
                         (["160"], ["90"], ["1"]))
        self.assertEqual(args_of(cmd, "--adaptive-threshold"), ["0.0"])
        self.assertIn("--region", cmd)
        staged = cycles_render.command_for(meta, exr="/stage/shot.exr", aov_paths={"depth": Path("/stage/d.exr")})
        self.assertEqual(args_of(staged, "--output"), ["beauty=/stage/shot.exr", "depth=/stage/d.exr"])
        self.assertEqual(args_of(staged, "--samples"), ["64"])

    def test_command_for_retargets_motion_and_uses_the_frame_for_the_beauty_preview(self):
        meta = self.meta(time=12.0, aov_paths={"motionvec": "/out/aovs/shot.motionvec.exr"})
        meta["cycles"] = {"root": str(self.install.root), "usd": "/w/shot.cycles.usd", "camera": "/Cam",
                          "device": "METAL", "settings": SETTINGS}
        staged = cycles_render.command_for(meta, exr="/stage/shot.exr",
                                           aov_paths={"motionvec": Path("/stage/shot.motionvec.exr")})
        self.assertEqual(args_of(staged, "--output"), ["beauty=/stage/shot.exr", "motion=/stage/shot.motionvec.exr"])
        self.assertEqual(args_of(staged, "--time"), ["12"])
        self.assertIn("--motion-pass", staged)
        self.assertNotIn("--shutter", staged)
        preview = cycles_render.command_for(meta, exr="/stage/preview.exr", spp=1)
        self.assertEqual(args_of(preview, "--output"), ["beauty=/stage/preview.exr"])
        self.assertEqual(args_of(preview, "--time"), ["12"])
        self.assertNotIn("--motion-pass", preview)

    def test_bvh_and_time_overrides_in_driver_command_and_command_for(self):
        plain = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam")
        self.assertNotIn("--bvh", plain)
        for mode in ("static", "dynamic"):
            cmd = cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam", bvh=mode)
            self.assertEqual(args_of(cmd, "--bvh"), [mode])
        with self.assertRaises(ValueError):
            cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam", bvh="bogus")

        meta = self.meta(time=None)
        meta["cycles"] = {"root": str(self.install.root), "usd": "/w/range.cycles.usd", "camera": "/Cam",
                          "device": "METAL", "settings": SETTINGS}
        stepped = cycles_render.command_for(meta, exr="/stage/f05.exr", size=(960, 540), spp=8,
                                            time=5.0, bvh="dynamic", ipr=True)
        self.assertEqual(args_of(stepped, "--time"), ["5"])
        self.assertEqual(args_of(stepped, "--bvh"), ["dynamic"])
        self.assertEqual((args_of(stepped, "--width"), args_of(stepped, "--height"), args_of(stepped, "--samples")),
                         (["960"], ["540"], ["8"]))
        self.assertIsNone(meta["time"])

    def test_metalfx_denoiser_upscale_and_motion_pass_in_driver_command_and_command_for(self):
        meta = self.meta(time=15.0)
        meta["cycles"] = {"root": str(self.install.root), "usd": "/w/pb.cycles.usd", "camera": "/Cam",
                          "device": "METAL", "settings": {**SETTINGS, "enable_motion_blur": True, "shutter": 0.5}}
        cmd = cycles_render.command_for(
            meta, exr="/stage/f15.exr", size=(960, 540), spp=1, adaptive=False, ipr=True,
            motion_pass=True, denoiser="metalfx", upscale=1.5,
        )
        self.assertEqual((args_of(cmd, "--width"), args_of(cmd, "--height"), args_of(cmd, "--samples")),
                         (["960"], ["540"], ["1"]))
        self.assertEqual(args_of(cmd, "--time"), ["15"])
        self.assertIn("--motion-pass", cmd)
        self.assertNotIn("--shutter", cmd)
        self.assertEqual(args_of(cmd, "--denoiser"), ["metalfx"])
        self.assertEqual(args_of(cmd, "--upscale"), ["1.5"])
        self.assertEqual(args_of(cmd, "--output"), ["denoised=/stage/f15.exr"])

        with self.assertRaises(ValueError):
            cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam", denoiser="bogus")
        with self.assertRaises(ValueError):
            cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam",
                                         denoiser="metalfx", upscale=0.5)
        with self.assertRaises(ValueError):
            cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam",
                                         denoiser="metalfx", upscale=3.5)
        with self.assertRaises(ValueError):
            cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(), SETTINGS, "/Cam",
                                         denoiser="oidn", upscale=1.5)
        with self.assertRaises(ValueError):
            cycles_render.driver_command(self.install, Path("/s.usd"), self.meta(time=None), SETTINGS, "/Cam",
                                         motion_pass=True)

    def test_engine_helpers(self):
        self.assertEqual(cycles_render.device_for("xpu"), "METAL")
        self.assertEqual(cycles_render.device_for("vector"), "CPU")
        self.assertEqual(cycles_render.AOV_KINDS["motionvec"], "motion")
        selected = ("albedo", "motionvec", "cryptomatte", "unsupported")
        self.assertEqual(cycles_render.supported_aovs(iter(selected)),
                         (selected[:3], ["unsupported is not rendered by Cycles yet"]))
        self.assertEqual(cycles_render.supported_aovs(selected, enable_motion_blur=True),
                         (("albedo", "cryptomatte"), [MOTIONVEC_BLUR_ADVICE, "unsupported is not rendered by Cycles yet"]))
        self.assertIsNone(cycles_render.find_install(self.root / "missing"))
        self.assertEqual(cycles_render.find_install(self.install.root).driver, self.install.driver)
        with self.assertRaisesRegex(RuntimeError, "cycles_render.find_install did not find"):
            os.environ[cycles_render.CYCLES_DIR_ENV] = str(self.root / "missing")
            try:
                cycles_render.require_install()
            finally:
                del os.environ[cycles_render.CYCLES_DIR_ENV]

    def test_builds_from_before_the_rename_are_found(self):
        old = self.root / "old-build"
        install = fake_install(old)
        install.driver.rename(install.driver.with_name(cycles_render.LEGACY_DRIVER))
        found = cycles_render.find_install(old)
        self.assertIsNotNone(found)
        self.assertEqual(found.driver.name, cycles_render.LEGACY_DRIVER)
        saved = {k: os.environ.pop(k, None) for k in (cycles_render.CYCLES_DIR_ENV, cycles_render.LEGACY_CYCLES_DIR_ENV)}
        try:
            os.environ[cycles_render.LEGACY_CYCLES_DIR_ENV] = str(old)
            self.assertEqual(cycles_render.find_install().root, old)
            os.environ[cycles_render.CYCLES_DIR_ENV] = str(self.install.root)
            self.assertEqual(cycles_render.find_install().root, self.install.root)
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None)
                if value is not None:
                    os.environ[key] = value

    def test_engine_labels(self):
        self.assertEqual(pipeline.engine_label({"engine": "cycles", "mode": "xpu"}), "Cycles Metal")
        self.assertEqual(pipeline.engine_label({"engine": "cycles", "mode": "vector"}), "Cycles CPU")
        self.assertEqual(pipeline.engine_label({"mode": "vector"}), "MoonRay Vector")
        self.assertEqual(pipeline.engine_label({"mode": "xpu"}, short=True), "XPU")
        stamp = pipeline.format_render_stamp({"width": 8, "height": 8, "spp": 4, "engine": "cycles", "mode": "xpu"})
        self.assertIn("4 spp (Cycles Metal)", stamp)


class MotionVectorJobTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.install = fake_install(self.root / "cycles")
        self.cmds = SimpleNamespace(currentTime=mock.Mock(return_value=12), about=lambda **kwargs: True)
        with mock.patch.dict(sys.modules, {"maya": SimpleNamespace(cmds=self.cmds, mel=None)}):
            self.silica = importlib.import_module("silica_maya")
        self.cfg = {**SETTINGS, "shading_mode": "full_pathtracing", "enable_gi": True,
                    "enable_reflections": True, "enable_refractions": True, "enable_dof": True,
                    "enable_motion_blur": False, "shutter": 0.5}
        self.report = {"camera": "/Cam", "warnings": {}, "lights": [], "light_groups": [], "assets": []}

    def prepare(self, names, *, blur=False, shutter=0.5, settings=None, preview_session=None, keep_usd=False,
                motion_pass=False):
        exr = self.root / "shot.exr"
        meta = {"exr": str(exr), "camera": "Cam", "width": 64, "height": 36, "spp": 4, "mode": "vector",
                "aov_paths": pipeline.aov_paths(self.root / "aovs", exr.stem, names), "light_group_paths": {},
                "denoise": False}
        cfg = {**self.cfg, "enable_motion_blur": blur, "shutter": shutter, **(settings or {})}

        def stage(_cmds, _usd, **options):
            return {**self.report, "time": 12.0 if options["motion_pass"] or options["shutter"] else None}

        with mock.patch.dict(sys.modules, {"maya": SimpleNamespace(cmds=self.cmds), "silica_maya": self.silica}), \
                mock.patch.object(self.silica, "single_frame_meta", return_value=(cfg, meta)), \
                mock.patch.object(cycles_render, "export_stage", side_effect=stage) as export, \
                mock.patch.object(cycles_render, "print_warnings"):
            cmd, _env, meta = cycles_render.prepare_cycles_job(install=self.install, preview_session=preview_session,
                                                               keep_usd=keep_usd, motion_pass=motion_pass)
        return cmd, meta, export.call_args.kwargs

    def test_still_passes_keep_usd_to_the_stage_exporter(self):
        for keep_usd in (True, False):
            _, meta, stage_options = self.prepare((), keep_usd=keep_usd)
            self.assertIs(meta["keep_usd"], keep_usd)
            self.assertIs(stage_options["keep_usd"], keep_usd)

    def test_still_uses_driver_denoise_or_displays_raw_on_oidn_failure(self):
        exr = self.root / "shot.exr"
        denoised = pipeline.denoised_exr_path(exr)
        png = exr.with_suffix(".png")
        usd = self.root / "scene.usd"
        meta = {"exr": str(exr), "png": str(png), "usd": str(usd), "keep_usd": True,
                "width": 64, "height": 36, "spp": 4, "mode": "vector",
                "aov_paths": {}, "light_group_paths": {}, "denoise": True, "denoise_mix": 100,
                "keep_exr": True, "ldr_enabled": True, "image_format": "png", "image_quality": 90,
                "tonemap": "aces", "exposure": 1.0, "gamma": 2.2,
                "cycles": {"stats": str(self.root / "stats.json"), "camera": "/Cam", "device": "CPU",
                           "export_sec": 0, "warnings": {}}}
        cmd = cycles_render.driver_command(self.install, usd, meta, {**SETTINGS, "denoise": True}, "/Cam")

        def display(source, image, tools, **settings):
            self.assertNotIn("denoise_mix", settings)
            image.write_bytes(Path(source).read_bytes())

        log = StringIO()
        with mock.patch.dict(sys.modules, {"silica_maya": self.silica}), \
                mock.patch.object(cycles_render, "prepare_cycles_job",
                                  side_effect=lambda **kwargs: (cmd, self.install.env(), meta)), \
                mock.patch.object(pipeline, "exr_to_image", side_effect=display), \
                mock.patch.object(self.silica, "_find_tool", side_effect=AssertionError("unexpected tool lookup")), \
                redirect_stdout(log):
            self.assertEqual(cycles_render.render_cycles_exr(str(exr)), exr)
            self.assertEqual(png.read_bytes(), b"fake denoised")
            self.assertEqual(self.silica._LAST_RENDER_STATE["denoised_exr"], str(denoised))
            with mock.patch.dict(os.environ, FAKE_CYCLES_OIDN_FAILURE="1"):
                # Repeat on the same path to check that the previous denoised EXR is ignored.
                self.assertEqual(cycles_render.render_cycles_exr(str(exr)), exr)
            with mock.patch.dict(os.environ, FAKE_CYCLES_OIDN_ABORT="1"):
                exr.unlink()
                self.assertEqual(cycles_render.render_cycles_exr(str(exr)), exr)
        self.assertEqual(exr.read_bytes(), b"fake beauty")
        self.assertEqual(png.read_bytes(), b"fake beauty")
        self.assertFalse(denoised.exists())
        self.assertFalse(self.silica._LAST_RENDER_STATE["denoised_exr"])
        self.assertIn("using the raw render", log.getvalue())

    def test_globals_and_selected_aovs_keep_legacy_defaults(self):
        attrs = {}
        globals_node = self.silica.GLOBALS_NODE
        common = {"defaultResolution.width": 64, "defaultResolution.height": 36,
                  "defaultRenderGlobals.startFrame": 1, "defaultRenderGlobals.endFrame": 2,
                  "defaultRenderGlobals.byFrameStep": 1}

        def get_attr(plug):
            return attrs[plug.split(".", 1)[1]] if plug.startswith(f"{globals_node}.") else common[plug]

        def add_attr(_plug, *, longName=None, defaultValue=None, q=False, **_):
            if q:
                return self.silica._TONEMAP_ENUM
            attrs[longName] = defaultValue

        cmds = SimpleNamespace(objExists=lambda name: name == globals_node,
                               attributeQuery=lambda attr, **_: attr in attrs,
                               addAttr=add_attr,
                               setAttr=lambda plug, value, **_: attrs.update({plug.split(".", 1)[1]: value}),
                               getAttr=get_attr, workspace=lambda **_: str(self.root), currentTime=lambda **_: 12)
        with mock.patch.multiple(self.silica, cmds=cmds, _MIGRATION_STARTED=True), \
                mock.patch.object(self.silica, "_migrate_color_pipeline"), \
                mock.patch.object(self.silica, "_migrate_light_units"), \
                mock.patch.object(self.silica, "resolve_render_camera", return_value="Cam"):
            cfg, meta = self.silica.single_frame_meta(panel="test", export_aovs=True)
            self.assertEqual({key: cfg[key] for key in NEW_DEFAULTS}, NEW_DEFAULTS)
            self.assertEqual(tuple(meta["aov_paths"]), pipeline.DEFAULT_AOVS)
            legacy = {k: v for k, v in cfg.items() if k not in NEW_DEFAULTS}
            self.assertEqual(cycles_render.driver_command(self.install, Path("/s.usd"), meta, cfg, "/Cam"),
                             cycles_render.driver_command(self.install, Path("/s.usd"), meta, legacy, "/Cam"))
            attrs.update(aovPosition=True, aovCryptomatte=True, aovCryptomatteMaterial=True, aovCryptomatteAsset=True,
                         pixelFilterType=2, pixelFilterWidth=2.0, samplingSeed=25, lockSamplingPattern=True,
                         renderTimeLimitSeconds=5.0)
            cfg, meta = self.silica.single_frame_meta(panel="test", export_aovs=True)
            self.assertEqual(tuple(meta["aov_paths"]), (*pipeline.DEFAULT_AOVS, "cryptomatte", *NEW_AOVS))
            self.assertEqual(self.silica._selected_aovs(), tuple(meta["aov_paths"]))
            self.assertEqual(tuple(cfg[k] for k in NEW_DEFAULTS), ("gaussian", 2.0, 25, True, 5.0))

            attrs["renderEngine"] = 0
            notice = StringIO()
            with redirect_stdout(notice):
                self.assertEqual(self.silica.ensure_globals_node(), globals_node)
                self.assertEqual(self.silica.set_render_engine("cycles"), "cycles")
            self.assertEqual(attrs["renderEngine"], 1)
            self.assertEqual(notice.getvalue(),
                             "[Moldavite] This scene was saved with MoonRay and now renders with Cycles.\n")

            # The old Ultra preset's light / BSDF samples and a checkpoint: named once, values kept.
            attrs.update(renderEngine=0, lightSamplesSqrt=2, bsdfSamplesSqrt=2, enableCheckpoint=True)
            notice = StringIO()
            with redirect_stdout(notice):
                self.silica.ensure_globals_node()
                self.silica.ensure_globals_node()
            self.assertEqual(notice.getvalue().splitlines(), [
                "[Moldavite] This scene was saved with MoonRay and now renders with Cycles.",
                f"[Moldavite] Cycles does not use these settings saved with the scene (they stay on {globals_node}, "
                "without a Render Settings control): lightSamplesSqrt=2, bsdfSamplesSqrt=2, enableCheckpoint=True.",
            ])
            self.assertEqual((attrs["lightSamplesSqrt"], attrs["bsdfSamplesSqrt"], attrs["enableCheckpoint"]),
                             (2, 2, True))
            with self.assertRaisesRegex(ValueError, r"^MoonRay was removed\. Moldavite renders with Cycles\.$"):
                self.silica.set_render_engine("moonray")

    def test_missing_build_error_from_render_entry_points(self):
        missing = self.root / "empty"
        missing.mkdir()
        expected = (
            f"Moldavite cannot render: cycles_render.find_install did not find a usable Cycles build at "
            f"{missing / 'install-maya' / cycles_render.DRIVER}. "
            "Set $SILICA_CYCLES_DIR to a Cycles build or build it with spike/cycles/build-cycles-maya.zsh."
        )
        with mock.patch.dict(os.environ, SILICA_CYCLES_DIR=str(missing)), \
                mock.patch.dict(sys.modules, {"maya": SimpleNamespace(cmds=self.cmds), "silica_maya": self.silica}), \
                mock.patch.object(self.silica, "read_render_settings", return_value={"image_format": "png", "export_aovs": False}):
            for render, args in ((self.silica.render_frame, ()), (self.silica.render_sequence, (str(self.root),)),
                                 (self.silica.submit_background_sequence, (str(self.root),))):
                with self.subTest(entry=render.__name__), self.assertRaises(RuntimeError) as error:
                    render(*args)
                self.assertEqual(str(error.exception), expected)


    def test_still_seed_matches_sequence_and_retargeted_commands(self):
        settings = {**NEW_DEFAULTS, "sampling_seed": 17}
        final, meta, _ = self.prepare((), settings=settings)
        self.assertEqual(meta["cycles"]["sequence_frame"], 12)
        job = {**meta["cycles"]["settings"], "cycles_root": str(self.install.root), "cycles_device": "CPU",
               **{key: meta[key] for key in ("width", "height", "spp")}}
        item = {"frame": 12, "camera_prim": meta["cycles"]["camera"]}
        with mock.patch.object(sequence.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            sequence.render_cycles_frame(Path(meta["usd"]), item, job, Path(meta["exr"]), {}, {})
        seed = args_of(final, "--seed")
        self.assertEqual(len(seed), 1)
        self.assertEqual(seed, args_of(run.call_args.args[0], "--seed"))

        self.cmds.currentTime.return_value = 13
        next_frame, _, _ = self.prepare((), settings=settings)
        self.assertNotEqual(seed, args_of(next_frame, "--seed"))
        staged = cycles_render.command_for(meta, exr=self.root / "staged.exr")
        progressive = cycles_render.command_for(meta, exr=self.root / "progressive.exr", spp=1, ipr=True)
        self.assertEqual(args_of(staged, "--seed"), seed)
        self.assertEqual(args_of(progressive, "--seed"), seed)

        for frame in (12.0000001, 11.75):
            with self.subTest(frame=frame):
                self.cmds.currentTime.return_value = frame
                fractional, meta, _ = self.prepare((), settings=settings)
                self.assertEqual(meta["cycles"]["sequence_frame"], 12)
                self.assertEqual(args_of(fractional, "--seed"), seed)

    def test_locked_still_seed_stays_at_base_seed(self):
        for frame in (12, 13):
            with self.subTest(frame=frame):
                self.cmds.currentTime.return_value = frame
                final, _, _ = self.prepare((), settings={"sampling_seed": 17, "lock_sampling_pattern": True})
                self.assertEqual(args_of(final, "--seed"), ["17"])

    def test_auto_ipr_latches_seed_across_frames_and_skips_time_limit(self):
        session = CyclesPreviewSession()
        self.addCleanup(session.close)
        settings = {"sampling_seed": 17, "render_time_limit_seconds": 2.0}
        final, _, _ = self.prepare((), settings=settings)
        self.assertEqual(args_of(final, "--time-limit"), ["2.0"])
        for frame, spp, seed in ((12, 1, 17), (13, 4, 23), (12, 1, 42)):
            self.cmds.currentTime.return_value = frame
            prepared, meta, _ = self.prepare((), settings={**settings, "sampling_seed": seed},
                                             preview_session=session)
            self.assertNotIn("sequence_frame", meta["cycles"])
            retargeted = cycles_render.command_for(meta, exr="/stage/preview.exr", spp=spp)
            for cmd in (prepared, retargeted):
                self.assertEqual(args_of(cmd, "--seed"), ["17"])
                self.assertNotIn("--time-limit", cmd)
        session.close()
        restarted, _, _ = self.prepare((), settings={**settings, "sampling_seed": 0}, preview_session=session)
        updated, _, _ = self.prepare((), settings=settings, preview_session=session)
        self.assertNotIn("--seed", restarted)
        self.assertNotIn("--seed", updated)

    def test_all_cryptomatte_aovs_skip_png_conversion(self):
        exr = self.root / "matte.exr"
        exr.touch()
        png = exr.with_suffix(".png")
        with mock.patch.object(self.silica, "_find_tool", return_value="oiiotool"), \
                mock.patch.object(self.silica.subprocess, "run") as run:
            for name in ("cryptomatte", "cryptomatte_material", "cryptomatte_asset"):
                with self.subTest(name=name):
                    self.assertIsNone(self.silica.aov_exr_to_png(exr, png, name))
            run.assert_not_called()
        self.assertFalse(png.exists())

    def test_depth_preview_uses_ffmpeg_only_without_oiiotool(self):
        exr = self.root / "depth.exr"
        exr.touch()
        for name in ("oiiotool", "ffmpeg"):
            with self.subTest(tool=name):
                png = exr.with_suffix(f".{name}.png")

                def decode(path, oiiotool, channels, *, ffmpeg):
                    import numpy as np

                    self.assertEqual((path, channels), (exr, (0,)))
                    self.assertEqual((oiiotool, ffmpeg), (name, None) if name == "oiiotool" else (None, name))
                    return np.array([1, 2, 3], dtype=np.float32).reshape(3, 1, 1)

                def write(path, pixels, width, height, *, oiiotool, ffmpeg):
                    expected = b"\xff" * 3 + b"\x80" * 3 + b"\0" * 3
                    self.assertEqual((pixels, width, height), (expected, 1, 3))
                    self.assertEqual((oiiotool, ffmpeg), (name, None) if name == "oiiotool" else (None, name))
                    return pipeline.write_png8(path, pixels, width, height)

                with mock.patch.object(self.silica, "_find_tool", side_effect=lambda tool, extra=None: name if tool == name else None) as find, \
                        mock.patch.object(pipeline, "read_exr_pixels", side_effect=decode) as run, \
                        mock.patch.object(pipeline, "write_image8", side_effect=write) as encode:
                    self.assertEqual(self.silica.aov_exr_to_png(exr, png, "depth"), png)
                run.assert_called_once()
                encode.assert_called_once()
                self.assertEqual([call.args[0] for call in find.call_args_list],
                                 ["oiiotool"] if name == "oiiotool" else ["oiiotool", "ffmpeg"])

    def test_single_frame_only_samples_and_requests_the_motion_pass_when_selected(self):
        plain, plain_meta, plain_export = self.prepare(("albedo",))
        self.assertFalse(plain_export["motion_pass"])
        self.assertEqual(plain_export["shutter"], 0.0)
        self.assertIsNone(plain_meta["time"])
        self.assertEqual(args_of(plain, "--output"), [f"beauty={self.root / 'shot.exr'}",
                                                      f"albedo={self.root / 'aovs/shot.albedo.exr'}"])
        for flag in ("--time", "--motion-pass", "--shutter"):
            self.assertNotIn(flag, plain)

        cmd, meta, export = self.prepare(("albedo", "motionvec"))
        self.assertTrue(export["motion_pass"])
        self.assertEqual(export["shutter"], 0.0)
        self.assertEqual(cmd.count("--motion-pass"), 1)
        self.assertEqual(args_of(cmd, "--time"), ["12"])
        self.assertNotIn("--shutter", cmd)
        self.assertEqual(args_of(cmd, "--output"), [*args_of(plain, "--output"),
                                                    f"motion={self.root / 'aovs/shot.motionvec.exr'}"])
        self.assertNotIn("aovs", meta["cycles"]["warnings"])

    def test_motion_blur_on_with_a_zero_shutter_keeps_motionvec(self):
        """Motion Blur on with a 0 shutter renders sharp frames (Arnold users' way of getting vectors)."""
        cmd, meta, export = self.prepare(("albedo", "motionvec"), blur=True, shutter=0.0)
        self.assertNotIn("aovs", meta["cycles"]["warnings"])
        self.assertEqual(tuple(meta["aov_paths"]), ("albedo", "motionvec"))
        self.assertEqual((export["shutter"], export["motion_pass"]), (0.0, True))
        self.assertEqual(cmd.count("--motion-pass"), 1)
        self.assertNotIn("--shutter", cmd)

        # Explicit motion_pass=True without motionvec AOV exports time samples and passes --motion-pass.
        mp_cmd, mp_meta, mp_export = self.prepare((), blur=False, motion_pass=True)
        self.assertEqual((mp_export["shutter"], mp_export["motion_pass"]), (0.0, True))
        self.assertEqual(mp_meta["time"], 12.0)
        self.assertEqual(args_of(mp_cmd, "--time"), ["12"])
        self.assertIn("--motion-pass", mp_cmd)
        self.assertNotIn("--shutter", mp_cmd)

    def test_single_frame_drops_motionvec_and_preserves_the_blur_command(self):
        settings = {"shutter_position": "end"}
        plain, _, plain_export = self.prepare(("albedo",), blur=True, settings=settings)
        cmd, meta, export = self.prepare(("albedo", "motionvec"), blur=True, settings=settings)
        self.assertEqual(meta["cycles"]["warnings"]["aovs"], [MOTIONVEC_BLUR_ADVICE])
        self.assertEqual(tuple(meta["aov_paths"]), ("albedo",))
        self.assertEqual(export, plain_export)
        self.assertEqual((export["shutter_offset"], export["shutter"], export["motion_pass"]), (-0.5, 0.5, False))
        self.assertEqual(cmd, plain)
        self.assertNotIn("--motion-pass", cmd)
        self.assertEqual(args_of(cmd, "--shutter"), ["0.5"])
        self.assertEqual(args_of(cmd, "--shutter-offset"), ["-0.5"])
        preview = cycles_render.command_for(meta, exr=self.root / "preview.exr", ipr=True)
        self.assertEqual(args_of(preview, "--shutter-offset"), ["-0.5"])

    def test_sequence_filters_motionvec_by_blur_and_exports_the_right_stage(self):
        cfg = {**self.cfg, "engine": "cycles", "pixel_samples_sqrt": 2, "export_aovs": True,
               "export_light_groups": False, "exec_mode": "vector", "tonemap": "aces", "exposure": 0.0,
               "image_format": "exr", "image_quality": 90, "keep_exr": True, "video_crf": 24,
               "video_preset": "medium", "shutter_position": "end"}
        for blur, shutter in ((False, 0.5), (True, 0.5), (True, 0.0)):
            dropped = blur and shutter > 0
            with self.subTest(blur=blur, shutter=shutter), \
                    mock.patch.object(self.silica, "_selected_aovs", return_value=("albedo", "motionvec")), \
                    mock.patch.object(cycles_render, "require_install", return_value=self.install), \
                    mock.patch.object(cycles_render, "print_warnings") as warn, \
                    mock.patch.object(self.silica, "resolve_render_camera", return_value="Cam"), \
                    mock.patch.object(cycles_render, "export_stage", return_value={**self.report, "time": 12.0}) as export:
                job = self.silica._sequence_settings(
                    {**cfg, "shutter": shutter}, name="seq", output_dir=str(self.root), image_format=None, image_quality=None, keep_exr=None,
                    video_crf=None, video_preset=None, exec_mode=None, tonemap=None, exposure=None, export_aovs=None,
                    width=64, height=36, spp=4, make_video=False, enable_motion_blur=blur)
                job["keep_usd"] = blur
                if dropped:
                    warn.assert_called_once_with({"aovs": [MOTIONVEC_BLUR_ADVICE]})
                    self.assertEqual(job["aov_names"], ("albedo",))
                else:
                    warn.assert_not_called()
                    self.assertEqual(job["aov_names"], ("albedo", "motionvec"))
                item = self.silica._export_sequence_frame(job, 12, None, "Cam")
                self.assertEqual(item["time"], 12.0)
                self.assertEqual(job["shutter_position"], "end")
                self.assertEqual(export.call_args.kwargs["motion_pass"], not dropped)
                self.assertEqual(export.call_args.kwargs["keep_usd"], blur)
                self.assertEqual(export.call_args.kwargs["shutter"], 0.5 if dropped else 0.0)
                self.assertEqual(export.call_args.kwargs["shutter_offset"], -0.5 if dropped else 0.0)

    def test_motion_preview_selects_named_forward_channels_and_uses_a_fixed_scale(self):
        exr = self.root / "shot.motionvec.exr"
        png = exr.with_suffix(".png")
        exr.touch()
        png.write_bytes(b"preview")
        with mock.patch.object(self.silica, "_find_tool", return_value="oiiotool"), \
                mock.patch.object(self.silica.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run:
            self.assertEqual(self.silica.aov_exr_to_png(exr, png, "motionvec"), png)
            run.assert_called_once_with(
                ["oiiotool", str(exr), "--ch", "R=forward.u,G=forward.v,B=0", "--mulc", "0.015625,0.015625,1",
                 "--addc", "0.5", "-d", "uint8", "-o", str(png)], capture_output=True, text=True)
            self.assertEqual(self.silica.aov_exr_to_png(exr, png, "motionvec"), png)


class SequenceCameraTests(unittest.TestCase):
    def test_one_renderable_scene_camera_wins_over_startup_and_panel(self):
        cameras = [("persp", True, True), ("ShotCam", True, False), ("OtherCam", False, False)]
        self.assertEqual(sequence.select_sequence_camera(cameras, "ViewportCam"), ("ShotCam", None))

    def test_multiple_renderable_scene_cameras_warn_in_original_order(self):
        cameras = [("ZCamera", True, False), ("persp", True, True), ("ACamera", True, False)]
        camera, warning = sequence.select_sequence_camera(cameras, "ViewportCam")
        self.assertEqual(camera, "ZCamera")
        self.assertIn("ZCamera, ACamera", warning)
        self.assertIn("Rendering ZCamera", warning)

    def test_only_renderable_startup_camera_falls_back_to_the_panel(self):
        cameras = [("persp", True, True), ("ShotCam", False, False)]
        camera, warning = sequence.select_sequence_camera(cameras, "ViewportCam")
        self.assertEqual(camera, "ViewportCam")
        self.assertIn("No renderable camera in Render Settings", warning)
        self.assertIn("Rendering the viewport's camera ViewportCam", warning)

    def test_batch_falls_back_to_the_first_renderable_startup_camera_or_persp(self):
        for startup_enabled, expected in ((True, "top"), (False, "persp")):
            with self.subTest(startup_enabled=startup_enabled):
                cameras = [("top", startup_enabled, True), ("persp", startup_enabled, True),
                           ("ShotCam", False, False)]
                camera, warning = sequence.select_sequence_camera(cameras, None)
                self.assertEqual(camera, expected)
                self.assertIn("No renderable camera in Render Settings", warning)
                self.assertIn(f"Rendering {expected} in batch", warning)
                # A GUI session without a model panel falls back the same way but does not say batch.
                camera, warning = sequence.select_sequence_camera(cameras, None, batch=False)
                self.assertEqual(camera, expected)
                self.assertNotIn("batch", warning)
                self.assertIn("no viewport camera", warning)


class SequenceExportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cmds = mock.Mock()
        self.cmds.about.return_value = False
        self.cmds.evaluator.return_value = True
        with mock.patch.dict(sys.modules, {"maya": SimpleNamespace(cmds=self.cmds, mel=None)}):
            self.silica = importlib.import_module("silica_maya")
        self.enterContext(mock.patch.object(self.silica, "cmds", self.cmds))
        self.enterContext(mock.patch.object(self.silica, "get_active_model_panel", return_value="modelPanel1"))
        self.enterContext(mock.patch.object(self.silica, "read_render_settings"))
        self.enterContext(mock.patch.object(
            self.silica, "_sequence_settings",
            side_effect=lambda cfg, **options: {**options, "aov_names": (), "write_preview": False, "engine": "cycles"},
        ))

    def test_foreground_cleans_video_exrs_on_success_cancel_and_error(self):
        self.silica._sequence_settings.side_effect = lambda cfg, **options: {
            **options, "aov_names": (), "write_preview": True, "engine": "cycles",
            "transparent_background": True, "image_format": "png", "keep_exr": False,
        }
        for outcome in ("success", "cancel", "error"):
            with self.subTest(outcome=outcome):
                items = [{"exr": str(self.root / f"shot.{frame:04d}.exr"),
                          "image": str(self.root / f"shot.{frame:04d}.png")} for frame in (1, 2)]
                cancel_checks = iter((False, outcome == "cancel"))
                self.cmds.progressWindow.side_effect = (
                    lambda **kw: next(cancel_checks) if kw.get("isCancelled") else True)
                retained = []

                def run_frame(item, job, *_):
                    source = job["_video_exr_dir"] / Path(item["exr"]).name
                    source.write_bytes(b"beauty")
                    retained.append(source)
                    return False, False

                def encode(frames, job, *_):
                    self.assertEqual(frames, items)
                    self.assertEqual([source.read_bytes() for source in retained], [b"beauty", b"beauty"])
                    if outcome == "error":
                        raise RuntimeError("encode failed")

                with mock.patch.object(self.silica, "_resolve_sequence_camera", return_value="Cam"), \
                        mock.patch.object(self.silica, "_export_sequence_frame", side_effect=items), \
                        mock.patch.object(self.silica, "_find_tool", return_value="ffmpeg"), \
                        mock.patch.object(sequence, "run_frame", side_effect=run_frame), \
                        mock.patch.object(sequence, "encode_video", side_effect=encode) as video:
                    if outcome == "error":
                        with self.assertRaisesRegex(RuntimeError, "encode failed"):
                            self.silica.render_sequence(str(self.root), end_frame=2)
                    else:
                        result = self.silica.render_sequence(str(self.root), end_frame=2)
                        self.assertEqual(result["cancelled"], outcome == "cancel")
                    self.assertEqual(video.call_count, int(outcome != "cancel"))
                self.assertTrue(retained)
                self.assertFalse(retained[0].parent.exists())

    def test_encode_existing_checks_each_record_against_current_display_settings(self):
        self.cmds.about.return_value = True
        cfg = {"output_dir": str(self.root), "output_name": "shot", "image_format": "exr",
               "transparent_background": True, "tonemap": "linear_srgb", "gamma": 2.2, "denoise": True,
               "video_codec": "prores", "fps": 30, "video_crf": 20, "video_preset": "slow"}
        self.silica.read_render_settings.return_value = cfg
        current_job = {**cfg, "image_format": "png"}
        frames = []
        for index, old_job in enumerate((current_job, {**current_job, "gamma": 1.8}, None), 1):
            exr = self.root / f"shot.{index:04d}.exr"
            frames.append(exr.with_suffix(".png"))
            frames[-1].write_bytes(b"still")
            source = pipeline.denoised_exr_path(exr)
            source.write_bytes(b"denoised")
            if old_job is not None:
                version = f"render-{index}"
                pipeline.write_json(sequence.record_path(exr), {
                    "render_version": version, "image_version": sequence.image_version(version, old_job),
                    "outputs": {str(path): sequence.file_stamp(path) for path in (frames[-1], source)},
                })
        video = self.root / "shot.mov"
        with mock.patch.object(self.silica, "_find_tool", return_value="ffmpeg") as tools, \
                mock.patch.object(pipeline, "encode_frames") as encode:
            self.assertEqual(self.silica.encode_existing_sequence_from_settings(), video)
        encode.assert_called_once_with(
            frames, video, "ffmpeg", 30, "prores", crf=20, preset="slow", find_tool=tools,
            exr_sources=[pipeline.denoised_exr_path(frames[0].with_suffix(".exr")), None, None],
            display=sequence.display_settings(current_job),
        )

    def test_sequence_entry_points_share_camera_choice_and_respect_busy_progress_window(self):
        self.cmds.ls.return_value = ["|persp|perspShape", "|ZCamera|ZCameraShape", "|ACamera|ACameraShape"]
        self.cmds.listRelatives.side_effect = lambda shape, **kwargs: [shape.rsplit("|", 1)[0]]
        self.cmds.getAttr.return_value = True
        self.cmds.camera.side_effect = lambda shape, **kwargs: shape == "|persp|perspShape"
        self.cmds.modelEditor.return_value = "ViewportCam"
        self.cmds.progressWindow.return_value = False
        entries = ((self.silica.submit_background_sequence, False), (self.silica.submit_background_sequence, True),
                   (self.silica.render_sequence, False), (self.silica.render_sequence, True))
        for run, batch in entries:
            with self.subTest(entry=run.__name__, batch=batch):
                self.cmds.reset_mock()
                self.cmds.about.return_value = batch
                stdout = StringIO()
                with mock.patch.object(self.silica, "_export_sequence_frame", return_value={}) as export, \
                        mock.patch.object(sequence, "run_frame", return_value=(False, False)), \
                        mock.patch.object(self.silica, "_queue_python", return_value=sys.executable), \
                        mock.patch.object(self.silica.subprocess, "Popen"), redirect_stdout(stdout):
                    run(str(self.root), start_frame=1, end_frame=2, make_video=False)
                self.assertEqual([call.args[3] for call in export.call_args_list], ["|ZCamera", "|ZCamera"])
                self.cmds.ls.assert_called_once_with(type="camera", long=True)
                self.cmds.warning.assert_called_once()
                self.assertIn("|ZCamera, |ACamera", self.cmds.warning.call_args.args[0])
                self.assertEqual(stdout.getvalue(), f"[Moldavite] {self.cmds.warning.call_args.args[0]}\n")
                if batch:
                    self.cmds.modelEditor.assert_not_called()
                    self.cmds.progressWindow.assert_not_called()
                else:
                    self.assertEqual(self.cmds.progressWindow.call_count, 1)
                    self.assertIn("title", self.cmds.progressWindow.call_args.kwargs)

    def test_cancel_export_cleans_stages_and_releases_resources(self):
        for cancelled_after in (1, 3):
            with self.subTest(cancelled_after=cancelled_after):
                self.cmds.reset_mock()
                current_time = 12
                exported = []

                def maya_time(frame=None, **kwargs):
                    nonlocal current_time
                    if kwargs.get("q"):
                        return current_time
                    current_time = frame

                def export(job, frame, panel, camera):
                    self.assertEqual(camera, "ExplicitCam")
                    maya_time(frame)
                    stage = self.root / f"shot.{frame}.cycles.usd"
                    stage.touch()
                    exported.append(frame)
                    return {"usd": str(stage)}

                def progress(**kwargs):
                    return len(exported) == cancelled_after if kwargs.get("q") else True

                self.cmds.currentTime.side_effect = maya_time
                self.cmds.progressWindow.side_effect = progress
                with mock.patch.object(self.silica, "_export_sequence_frame", side_effect=export), \
                        mock.patch.object(pipeline, "write_json") as write_json, \
                        mock.patch.object(self.silica.subprocess, "Popen") as launch, \
                        self.assertRaises(self.silica.SequenceExportCancelled) as cancelled:
                    self.silica.submit_background_sequence(
                        str(self.root), name="shot", start_frame=2, end_frame=6, by_frame=2,
                        camera="ExplicitCam", keep_usd=True,
                    )
                self.assertEqual(exported, [2, 4, 6][:cancelled_after])
                self.assertEqual((cancelled.exception.frames_exported, cancelled.exception.frames_total),
                                 (cancelled_after, 3))
                self.assertFalse(list(self.root.glob("*.cycles.usd")))
                self.assertEqual(current_time, 12)
                self.assertEqual(self.cmds.evaluator.call_args_list, [
                    mock.call(name="cache", query=True, enable=True),
                    mock.call(name="cache", enable=False), mock.call(name="cache", enable=True),
                ])
                progress_calls = self.cmds.progressWindow.call_args_list
                self.assertEqual(progress_calls[0], mock.call(title="Moldavite | Exporting sequence", progress=0,
                                                              maxValue=3, status="Preparing export...",
                                                              isInterruptable=True))
                self.assertEqual([call for call in progress_calls if call.kwargs.get("e")], [
                    mock.call(e=True, progress=i, status=f"Frame {frame} ({i}/3)")
                    for i, frame in enumerate(exported, start=1)
                ])
                self.assertEqual(progress_calls[-1], mock.call(endProgress=True))
                self.cmds.ls.assert_not_called()  # An explicit camera skips the camera rule.
                self.cmds.warning.assert_not_called()
                write_json.assert_not_called()
                launch.assert_not_called()
                with sequence.queue_lock(self.root, "shot"):
                    pass

    def test_shelf_reports_cancelled_export(self):
        cfg = dict.fromkeys((
            "output_dir", "output_name", "start_frame", "end_frame", "by_frame", "width", "height", "spp", "fps",
            "denoise", "export_aovs", "adaptive", "adaptive_error", "max_depth", "light_samples", "bsdf_samples",
            "enable_motion_blur", "skip_existing", "make_video", "video_codec", "tonemap", "exec_mode", "exposure",
            "image_format", "image_quality", "keep_exr", "video_crf", "video_preset",
        ))
        self.silica.read_render_settings.return_value = cfg
        with mock.patch.object(self.silica, "submit_background_sequence",
                               side_effect=self.silica.SequenceExportCancelled(2, 5)):
            self.assertEqual(self.silica.render_sequence_from_settings(background=True),
                             {"cancelled": True, "frames_exported": 2, "frames_total": 5})
        self.cmds.inViewMessage.assert_called_once_with(
            amg="Sequence export cancelled (2 of 5 frames exported, removed)", pos="midCenter", fade=True,
        )


class CyclesSequenceFrameTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.install = fake_install(self.root / "cycles")
        self.out = self.root / "out"
        self.out.mkdir()
        self.texture = self.root / "checker.png"
        self.texture.write_bytes(b"texture v1")
        self.log = self.root / "driver.log"
        os.environ["FAKE_CYCLES_LOG"] = str(self.log)
        self.addCleanup(os.environ.pop, "FAKE_CYCLES_LOG", None)
        self.job = {"name": "shot", "output_dir": str(self.out), "engine": "cycles",
                    "cycles_root": str(self.install.root), "cycles_device": "METAL",
                    "width": 64, "height": 36, "spp": 4, "write_preview": True, "keep_exr": True,
                    "image_format": "png", "denoise": False, "skip_existing": True, "light_groups": (),
                    **SETTINGS}

    def item(self, scene=b"#usda 1.0\n(stage)\n"):
        exr = self.out / "shot.0001.exr"
        usd = exr.with_suffix(".cycles.usd")
        usd.write_bytes(scene)
        return {"frame": 1, "usd": str(usd), "camera_prim": "/Cam", "assets": [str(self.texture)],
                "exr": str(exr), "png": str(exr.with_suffix(".png")), "image": str(exr.with_suffix(".png"))}

    def run_frame(self, item, job=None):
        def convert(exr, png, tools, **settings):
            self.assertNotIn("denoise_mix", settings)
            Path(png).write_bytes(b"png of " + Path(exr).read_bytes())
            return False

        def find_tool(name):
            self.assertNotEqual(name, "oidnDenoise")
            return None

        with mock.patch.object(pipeline, "exr_to_image", side_effect=convert):
            return sequence.run_frame(item, job or self.job, ("albedo", "depth"), find_tool)

    def test_driver_denoised_file_is_used_for_preview_and_reused_for_tonemap(self):
        job = {**self.job, "denoise": True}
        item = self.item()
        # Rendered, and no OIDN guides: the frame exports albedo and depth, not normal.
        self.assertEqual(self.run_frame(item, job), (True, False))
        denoised = pipeline.denoised_exr_path(Path(item["exr"]))
        self.assertEqual(denoised.read_bytes(), b"fake denoised")
        self.assertEqual(Path(item["png"]).read_bytes(), b"png of fake denoised")
        self.run_frame(self.item(), {**job, "tonemap": "filmic"})
        self.assertEqual(self.renders(), 1)
        self.run_frame(self.item(), {**job, "oidn_quality": "balanced"})
        self.assertEqual(self.renders(), 2)
        denoised.unlink()
        self.run_frame(self.item(), {**job, "oidn_quality": "balanced"})
        self.assertEqual(self.renders(), 3)
        self.run_frame(self.item(), {**job, "denoise_mix": 0})
        self.assertFalse(denoised.exists())

    def test_video_retains_the_still_source_without_recording_it(self):
        def render(scene, item, job, exr, aovs, groups):
            exr.write_bytes(b"beauty")
            if job["denoise"]:
                pipeline.denoised_exr_path(exr).write_bytes(b"denoised")
            for path in aovs.values():
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(b"aov")

        with mock.patch.object(sequence, "render_cycles_frame", side_effect=render):
            for denoise, content in ((False, b"beauty"), (True, b"denoised")):
                with self.subTest(denoise=denoise):
                    job = {**self.job, "denoise": denoise, "keep_exr": False, "make_video": True,
                           "transparent_background": True}
                    item = self.item(f"#usda 1.0\n{denoise}\n".encode())
                    exr, image = Path(item["exr"]), Path(item["image"])
                    denoised = pipeline.denoised_exr_path(exr)
                    with sequence.retain_video_exrs(job):
                        self.assertEqual(self.run_frame(item, job), (True, False))
                        retained = job["_video_exr_dir"] / (denoised if denoise else exr).name
                        self.assertEqual(list(retained.parent.iterdir()), [retained])
                        self.assertEqual(retained.read_bytes(), content)
                        self.assertEqual(image.read_bytes(), b"png of " + content)
                        self.assertFalse(exr.exists())
                        self.assertFalse(denoised.exists())
                        record = sequence.read_record(exr)
                        self.assertIsNone(record["denoised_version"])
                        self.assertEqual(set(record["outputs"]), {str(image), *map(str, pipeline.aov_paths(
                            self.out / "aovs", exr.stem, ("albedo", "depth")).values())})
                        with mock.patch.object(pipeline, "encode_frames") as encode:
                            sequence.encode_video([item], job, self.out / "video.mp4", "ffmpeg", {}.get)
                        self.assertEqual(encode.call_args.kwargs["exr_sources"], [retained])
                    self.assertFalse(retained.parent.exists())
                    self.assertNotIn("_video_exr_dir", job)
                    Path(item["usd"]).write_bytes(f"#usda 1.0\n{denoise}\n".encode())
                    with sequence.retain_video_exrs(job):
                        self.assertEqual(self.run_frame(item, job), (False, False))
                        with mock.patch.object(pipeline, "encode_frames") as encode:
                            sequence.encode_video([item], job, self.out / "video.mp4", "ffmpeg", {}.get)
                        self.assertEqual(encode.call_args.kwargs["exr_sources"], [None])

    def test_missing_driver_denoised_file_fails_a_sequence_frame(self):
        for keep_exr in (False, True):
            with self.subTest(keep_exr=keep_exr), mock.patch.dict(os.environ, FAKE_CYCLES_OIDN_FAILURE="1"):
                item = self.item()
                with self.assertRaisesRegex(RuntimeError, "Denoised EXR was not written"):
                    self.run_frame(item, {**self.job, "denoise": True, "keep_exr": keep_exr})
                self.assertFalse(Path(item["exr"]).exists())
                self.assertFalse(Path(item["png"]).exists())

    def renders(self):
        return len(self.log.read_text().splitlines()) if self.log.is_file() else 0

    def test_keep_usd_keeps_the_frame_stage(self):
        # render_sequence / submit_background_sequence(keep_usd=True) put keep_usd in the job.
        item = self.item()
        self.assertEqual(self.run_frame(item, {**self.job, "keep_usd": True}), (True, False))
        self.assertTrue(Path(item["usd"]).is_file())
        self.assertEqual(self.run_frame(item, {**self.job, "keep_usd": True}), (False, False))  # reused
        self.assertTrue(Path(item["usd"]).is_file())
        self.assertEqual(sequence.remove_scenes([item], {**self.job, "keep_usd": True}), 0)
        self.assertEqual(sequence.remove_scenes([item], self.job), 1)

    def test_sequence_entry_points_take_keep_usd(self):
        import ast

        tree = ast.parse((PROJECT / "maya_scripts" / "silica_maya.py").read_text(encoding="utf-8"))
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        for name in ("render_sequence", "submit_background_sequence"):
            with self.subTest(name=name):
                function = functions[name]
                self.assertIn("keep_usd", [arg.arg for arg in function.args.args])
                calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)
                         and getattr(node.func, "id", None) == "_sequence_settings"]
                self.assertEqual(len(calls), 1)
                self.assertIn("keep_usd", [keyword.arg for keyword in calls[0].keywords])

    def test_frame_renders_publishes_and_removes_its_stage(self):
        item = self.run_frame_item = self.item()
        self.assertEqual(self.run_frame(item), (True, False))
        self.assertEqual((self.out / "shot.0001.exr").read_bytes(), b"fake beauty")
        self.assertEqual((self.out / "aovs" / "shot.0001.depth.exr").read_bytes(), b"fake depth")
        self.assertTrue((self.out / "shot.0001.png").is_file())
        self.assertFalse(Path(item["usd"]).exists())
        self.assertFalse(list(self.out.glob(".silica-frame-*")))
        line = self.log.read_text().splitlines()[0].split()
        self.assertIn("--quiet", line)
        self.assertEqual(line[line.index("--camera") + 1], "/Cam")
        self.assertEqual(line[line.index("--samples") + 1], "4")

    def test_reuse_follows_stage_assets_and_settings(self):
        self.run_frame(self.item())
        self.assertEqual(self.run_frame(self.item()), (False, False), "an identical frame rendered again")
        self.assertEqual(self.renders(), 1)
        self.run_frame(self.item(b"#usda 1.0\n(edited)\n"))
        self.assertEqual(self.renders(), 2, "a changed stage was reused")
        self.texture.write_bytes(b"texture v2, longer")
        self.run_frame(self.item(b"#usda 1.0\n(edited)\n"))
        self.assertEqual(self.renders(), 3, "a changed texture was reused")
        self.run_frame(self.item(b"#usda 1.0\n(edited)\n"), {**self.job, "spp": 16})
        self.assertEqual(self.renders(), 4, "a changed sample count was reused")

    def test_pre_bloom_fix_converter_record_reencodes_kept_exr_once(self):
        job = {**self.job, "transparent_background": True, "postfx": {"enabled": True, "bloom_intensity": 0.5}}
        item = self.item()
        self.assertEqual(self.run_frame(item, job), (True, False))
        exr, still = Path(item["exr"]), Path(item["image"])
        record = sequence.read_record(exr)
        render_version = record["render_version"]
        kept_exr = sequence.file_stamp(exr)
        legacy = sequence.signature(render_version, {key: job.get(key) for key in sequence._IMAGE_SETTINGS}, None)
        with mock.patch.object(sequence, "_IMAGE_CONVERTER_REVISION", 1):
            obsolete = sequence.image_version(render_version, job)
        for version in (legacy, obsolete):
            with self.subTest(image_version=version), mock.patch.object(sequence, "render_cycles_frame") as render:
                still.write_bytes(b"outdated still")
                record["outputs"][str(still)] = sequence.file_stamp(still)
                pipeline.write_json(sequence.record_path(exr), {**record, "image_version": version})
                self.assertEqual(self.run_frame(self.item(), job), (True, False))
                self.assertEqual(sequence.file_stamp(exr), kept_exr)
                self.assertEqual(still.read_bytes(), b"png of " + exr.read_bytes())
                self.assertEqual(sequence.read_record(exr)["image_version"], record["image_version"])
                self.assertEqual(self.run_frame(self.item(), job), (False, False))
                render.assert_not_called()

    def test_queue_command_uses_the_frame_number_for_sharp_and_sampled_stages(self):
        job = {**self.job, **NEW_DEFAULTS, "sampling_seed": 17, "render_time_limit_seconds": 0.5}
        item = self.item()
        scene, exr = Path(item["usd"]), Path(item["exr"])
        sequence.render_cycles_frame(scene, item, job, exr, {}, {})
        sequence.render_cycles_frame(scene, {**item, "frame": 2}, job, exr, {}, {})
        sequence.render_cycles_frame(scene, {**item, "time": 5.0},
                                     {**job, "enable_motion_blur": True, "shutter": 0.5}, exr, {}, {})
        commands = [line.split() for line in self.log.read_text().splitlines()]
        seeds = [args_of(cmd, "--seed") for cmd in commands]
        self.assertNotEqual(seeds[0], seeds[1])
        self.assertEqual(seeds[0], seeds[2])
        self.assertEqual([args_of(cmd, "--time") for cmd in commands], [[], [], ["5"]])
        for cmd in commands:
            self.assertEqual(args_of(cmd, "--time-limit"), ["0.5"])

    def test_new_driver_options_and_aovs_invalidate_queue_reuse(self):
        item = {**self.item(), "frame": 0}
        scene = Path(item["usd"])
        job = {**self.job, **NEW_DEFAULTS}
        names = ("albedo", "depth", "cryptomatte")

        def versions(cfg, aovs=names, frame=item):
            return (
                sequence.cycles_settings_version(cfg, frame["camera_prim"], aovs, sequence_frame=frame["frame"]),
                sequence.frame_version(scene, frame, cfg, aovs),
            )

        baseline = versions(job)
        self.assertEqual(versions(self.job), baseline)
        changes = [({key: value}, names) for key, value in {
            "pixel_filter_type": "box", "pixel_filter_width": 2.0, "sampling_seed": 17,
            "lock_sampling_pattern": True, "render_time_limit_seconds": 0.5,
        }.items()]
        changes.extend(({}, (*names, name)) for name in NEW_AOVS)
        for changes_to_job, aovs in changes:
            with self.subTest(settings=changes_to_job, aovs=aovs):
                for before, after in zip(baseline, versions({**job, **changes_to_job}, aovs)):
                    self.assertNotEqual(before, after)
        self.assertNotEqual(baseline, versions(job, frame={**item, "frame": 1}))
        locked = {**job, "lock_sampling_pattern": True}
        self.assertEqual(versions(locked), versions(locked, frame={**item, "frame": 1}))

    def test_shutter_position_invalidates_sequence_reuse(self):
        item = {**self.item(), "time": 1.0}
        job = {**self.job, "enable_motion_blur": True, "shutter": 0.5}
        versions = {sequence.cycles_settings_version({**job, "shutter_position": position},
                                                    item["camera_prim"], (), item["time"])
                    for position in ("start", "center", "end")}
        self.assertEqual(len(versions), 3)  # the driver command carries --shutter-offset
        sharp = {**self.job, "enable_motion_blur": False}
        self.assertEqual(len({sequence.cycles_settings_version({**sharp, "shutter_position": position},
                                                              item["camera_prim"], (), item["time"])
                              for position in ("start", "center", "end")}), 1)  # no blur: nothing to re-render

    def test_missing_stage_or_driver_fails_clearly(self):
        item = self.item()
        Path(item["usd"]).unlink()
        with self.assertRaisesRegex(RuntimeError, "needs a scene export"):
            self.run_frame(item)
        self.install.driver.unlink()
        with self.assertRaisesRegex(RuntimeError, "cycles_render.find_install did not find"):
            self.run_frame(self.item())


class CyclesQueueTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.install = fake_install(self.root / "cycles")
        self.id = uuid4().hex
        self.exr = self.root / "shot.0001.exr"
        usd = self.exr.with_suffix(".cycles.usd")
        usd.write_bytes(b"#usda 1.0\n")
        self.status = self.root / "shot.queue_status.json"
        self.started = self.root / "driver-started"
        self.job = self.root / "shot.render_job.json"
        self.job.write_text(json.dumps({
            "name": "shot", "job_id": self.id, "output_dir": str(self.root), "engine": "cycles",
            "cycles_root": str(self.install.root), "cycles_device": "METAL",
            "width": 64, "height": 36, "spp": 1, "make_video": False, "denoise": False, "export_aovs": False,
            "image_format": "png", "keep_exr": True, **SETTINGS,
            "frames": [{"frame": 1, "usd": str(usd), "camera_prim": "/Cam", "assets": [],
                        "exr": str(self.exr), "png": str(self.exr.with_suffix(".png")),
                        "image": str(self.exr.with_suffix(".png"))}],
        }))

    def launch(self, *, pass_fds=(), **env):
        worker = subprocess.Popen(
            [sys.executable, str(PROJECT / "silica-render-queue.py"), str(self.job)],
            env={**os.environ, "FAKE_CYCLES_STARTED": str(self.started), **env}, start_new_session=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, pass_fds=pass_fds,
        )
        self.addCleanup(worker.stderr.close)
        self.addCleanup(lambda: worker.poll() is None and os.killpg(worker.pid, 9))
        return worker

    def test_queue_worker_renders_a_cycles_frame(self):
        worker = self.launch()
        _, err = worker.communicate(timeout=60)
        self.assertEqual(worker.returncode, 0, err)
        self.assertEqual(json.loads(self.status.read_text())["state"], "completed")
        self.assertEqual(self.exr.read_bytes(), b"fake beauty")
        self.assertFalse(self.exr.with_suffix(".cycles.usd").exists())

    def test_worker_owns_and_cleans_the_transient_video_sources(self):
        spec = importlib.util.spec_from_file_location("test_queue_worker", PROJECT / "silica-render-queue.py")
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
        job = json.loads(self.job.read_text())
        job.update(make_video=True, transparent_background=True, keep_exr=False, keep_usd=True,
                   skip_existing=False, gamma=1.8, tonemap="linear_srgb")
        self.job.write_text(json.dumps(job))

        for state, code in (("completed", 0), ("cancelled", 130), ("error", 1)):
            with self.subTest(state=state):
                retained = []

                def encode(frames, output, *args, exr_sources, display, **kwargs):
                    self.assertEqual(frames, [self.exr.with_suffix(".png")])
                    source, = exr_sources
                    retained.append(source)
                    self.assertEqual(source.read_bytes(), b"beauty")
                    self.assertEqual(display["gamma"], 1.8)
                    self.assertEqual(display["tonemap"], "linear_srgb")
                    if state == "cancelled":
                        raise worker.QueueCancelled()
                    if state == "error":
                        raise RuntimeError("encoder failed")
                    output.write_bytes(b"video")

                with mock.patch.object(worker.sequence, "render_cycles_frame",
                                       side_effect=lambda scene, item, job, exr, *_: exr.write_bytes(b"beauty")), \
                        mock.patch.object(worker.pipeline, "exr_to_image",
                                          side_effect=lambda src, dst, *a, **kw: dst.write_bytes(src.read_bytes())), \
                        mock.patch.object(worker.pipeline, "find_tool", return_value="ffmpeg"), \
                        mock.patch.object(worker.pipeline, "encode_frames", side_effect=encode), \
                        mock.patch("sys.stderr", StringIO()), redirect_stdout(StringIO()):
                    self.assertEqual(worker.run_job(self.job), code)
                source, = retained
                self.assertFalse(source.parent.exists())
                self.assertFalse(self.exr.exists())
                self.assertEqual(json.loads(self.job.read_text()), job)
                self.assertEqual(json.loads(self.status.read_text())["state"], state)

    def test_queue_worker_passes_the_export_lease_to_its_driver(self):
        cache = cycles_texture_cache
        folder = cache.owned_directory(self.root.resolve() / "cache")
        image = folder / f"gamma_{'a' * 64}.exr"
        image.write_bytes(b"oversize texture")
        with cache.TextureLease() as lease:
            with cache.locked(folder) as directory:
                lease.pin(folder, directory, image.name, image.name, oversize=True)
            job = json.loads(self.job.read_text())
            job["oversize_textures"] = lease.oversize()
            job["frames"][0]["assets"] = [str(image)]
            self.job.write_text(json.dumps(job))
            fd, = lease.fds()
            worker = self.launch(pass_fds=(fd,), SILICA_TEXTURE_LEASE_FDS=str(fd),
                                 FAKE_CYCLES_TEXTURE_FD=str(fd), FAKE_CYCLES_TEXTURE_INODE=str(os.fstat(fd).st_ino))
        _, err = worker.communicate(timeout=20)
        self.assertEqual(worker.returncode, 0, err)
        self.assertEqual(self.exr.read_bytes(), b"fake beauty")
        self.assertFalse(image.exists())

    def test_queue_worker_renders_motion_vectors_at_the_exported_time(self):
        job = json.loads(self.job.read_text())
        job.update(export_aovs=True, aov_names=["motionvec"], enable_motion_blur=False)
        job["frames"][0]["time"] = 1.0
        self.job.write_text(json.dumps(job))
        log = self.root / "driver.log"
        worker = self.launch(FAKE_CYCLES_LOG=str(log))
        _, err = worker.communicate(timeout=60)
        self.assertEqual(worker.returncode, 0, err)
        self.assertEqual(json.loads(self.status.read_text())["state"], "completed")
        self.assertEqual((self.root / "aovs" / "shot.0001.motionvec.exr").read_bytes(), b"fake motion")
        cmd = log.read_text().split()
        self.assertEqual(args_of(cmd, "--time"), ["1"])
        self.assertIn("--motion-pass", cmd)
        self.assertNotIn("--shutter", cmd)
        self.assertNotIn("--shutter-offset", cmd)

    def test_queue_worker_uses_the_submitted_shutter_position(self):
        job = json.loads(self.job.read_text())
        job.update(enable_motion_blur=True, shutter=0.5, keep_usd=True, skip_existing=False)
        job["frames"][0]["time"] = 1.0
        for settings, offsets in (({}, []), ({"shutter_position": "center"}, ["-0.25"]),
                                  ({"shutter_position": "end"}, ["-0.5"])):
            with self.subTest(settings=settings):
                self.job.write_text(json.dumps({**job, **settings}))
                log = self.root / "driver.log"
                worker = self.launch(FAKE_CYCLES_LOG=str(log))
                _, err = worker.communicate(timeout=60)
                self.assertEqual(worker.returncode, 0, err)
                self.assertEqual(json.loads(self.status.read_text())["state"], "completed")
                cmd = log.read_text().splitlines()[-1].split()
                self.assertEqual(args_of(cmd, "--time"), ["1"])
                self.assertEqual(args_of(cmd, "--shutter"), ["0.5"])
                self.assertEqual(args_of(cmd, "--shutter-offset"), offsets)

    def test_queue_worker_stops_a_running_cycles_frame(self):
        self.exr.write_bytes(b"previous beauty")
        worker = self.launch(FAKE_CYCLES_SLEEP="30")
        deadline = time.monotonic() + 20
        while not self.started.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(self.started.exists(), "the driver never started")
        sequence.queue_cancel_path(self.root, "shot", self.id).touch()
        self.assertEqual(worker.wait(timeout=10), 130)
        self.assertEqual(json.loads(self.status.read_text())["state"], "cancelled")
        self.assertEqual(self.exr.read_bytes(), b"previous beauty")
        self.assertFalse(list(self.root.glob(".silica-frame-*")))
        self.assertFalse(self.exr.with_suffix(".cycles.usd").exists(), "a cancelled frame's stage was left behind")

    def test_worker_reports_a_missing_build(self):
        self.install.driver.unlink()
        worker = self.launch()
        _, stderr = worker.communicate(timeout=10)
        self.assertEqual(worker.returncode, 1, stderr)
        status = json.loads(self.status.read_text())
        self.assertEqual(status["state"], "error")
        self.assertIn(str(self.install.driver), status["stderr"])
        self.assertIn("cycles_render.find_install", status["stderr"])
        self.assertIn("$SILICA_CYCLES_DIR", status["stderr"])
        self.assertIn("spike/cycles/build-cycles-maya.zsh", status["stderr"])

    def test_failed_queue_removes_the_stages_it_will_not_render(self):
        worker = self.launch(FAKE_CYCLES_EXIT="4")
        _, err = worker.communicate(timeout=60)
        self.assertEqual(worker.returncode, 1, err)
        status = json.loads(self.status.read_text())
        self.assertEqual(status["state"], "error")
        self.assertIn("fake driver failure", status["stderr"])
        # P1.1 resume keeps failed frames' USD stages on disk so the queue can resume cleanly.
        self.assertTrue(self.exr.with_suffix(".cycles.usd").exists())


class FilteredCopyStampTests(unittest.TestCase):
    """Skip Existing and filtered texture copies (main session's audit 18: frames never reused on APFS)."""

    def test_owned_cache_stamps_survive_lru_touches_and_eviction(self):
        digest = "ab" * 32
        with TemporaryDirectory() as temporary:
            filtered = cycles_texture_cache.owned_directory(Path(temporary).resolve() / "cache")
            copy = filtered / f"associated_{digest}.tif"
            template = filtered / f"gamma_{digest}.<UDIM>.exr"
            tile = filtered / template.name.replace("<UDIM>", "1001")
            copy.write_bytes(b"copy")
            tile.write_bytes(b"tile")
            paths = [str(copy), str(template)]
            before = sequence.asset_stamp(paths)
            time.sleep(0.01)
            os.utime(copy, ns=(time.time_ns(), copy.stat().st_mtime_ns))
            tile.unlink()
            self.assertEqual(sequence.asset_stamp(paths), before)

    def test_sidecar_and_unowned_filtered_folder_use_stat_stamps(self):
        with TemporaryDirectory() as temporary:
            for name in ("shot.cycles_textures", "filtered", "maps"):
                with self.subTest(folder=name):
                    folder = Path(temporary) / name
                    folder.mkdir()
                    source = folder / f"associated_{'ab' * 32}.1001.tif"
                    source.write_bytes(b"original")
                    paths = [str(source)]
                    before = sequence.asset_stamp(paths)
                    source.write_bytes(b"edited in place")
                    self.assertNotEqual(sequence.asset_stamp(paths), before)


if __name__ == "__main__":
    unittest.main()
