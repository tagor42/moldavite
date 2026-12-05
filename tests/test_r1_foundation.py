"""Track R stage R1: final frames never depend on viewport state (behaviour tests).

- cycles_viewport_settings: the deform AOV is the render setting cycles:viewport_deform_aov.
- push_cycles_settings leaves os.environ alone (apart from SILICA_CYCLES_OCIO_CONFIG, which is
  the one remaining viewport environment write).
- CyclesInstall.env() (the environment of every final-frame silica-cycles-render) drops every
  viewport-only variable and keeps what a final render reads.

The Metal side (final frames from a polluted environment equal a clean one) is
tests/final_isolation_check.py, run by the main session.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS = Path(__file__).resolve().parent
PROJECT = TESTS.parent
for path in (PROJECT / "maya_scripts", TESTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cycles_render  # noqa: E402
from test_cycles_viewport import CFG, ViewportTestCase  # noqa: E402

# Variables only the viewport reads (cycles_render.sanitize_final_env removes them).
VIEWPORT_ENV = {
    "SILICA_RESTIR_RIS_M": "8",
    "SILICA_RESTIR_REUSE": "1",
    "SILICA_NRC_ENABLE": "1",
    "SILICA_WAVEFRONT_OPT": "1",
    "SILICA_METALFX_DEFORM_AOV": "1",
    "SILICA_METALFX_DEFORM_SOMETHING_NEW": "1",
    "SILICA_METALFX_NAV_UPSCALE": "2.5",
    "SILICA_VIEWPORT_ZERO_COPY": "1",
    "SILICA_VIEWPORT_VP2_ROUND_TRIP": "1",
    "SILICA_VIEWPORT_DISPLACEMENT": "0",
    "CYCLES_HYDRA_RESOLUTION_DIVIDER": "2",
    "CYCLES_HYDRA_PIXEL_SIZE": "2",
    "CYCLES_HYDRA_AUTO_TILE": "1",
    "CYCLES_HYDRA_TIMING_LOG": "/tmp/viewport_timing.jsonl",
    "CYCLES_HYDRA_SNAPSHOT_DIR": "/tmp/viewport_snapshots",
    "SILICA_CYCLES_OCIO_CONFIG": "/tmp/viewport_ocio.ocio",
    "SILICA_VP_CONCURRENT_STATES_MAX": "1048576",
    "SILICA_TX_CACHE": "/tmp/viewport_tx_cache",
    "SILICA_TX_JOBS": "4",
    "SILICA_VP_MESH_COMPACT": "0",
    "SILICA_VP_VP2_TEXTURE_MAX": "64",
}

# Variables a final-frame render reads: they must survive.
FINAL_ENV = {
    "SILICA_METALFX_FINAL_MODE": "per_sample",
    "SILICA_METALFX_AUTO_EXPOSURE": "1",
    "SILICA_METALFX_NORMAL_SPACE": "view",
    "SILICA_METALFX_TONEMAP": "0",
    "SILICA_METALFX_ROUNDTRIP": "1",
    "SILICA_METALFX_PRE_EXPOSURE": "1.5",
    "SILICA_METALFX_JITTER_SCALE": "0.5",
    "SILICA_METALFX_DUMP_MOTION_DIR": "/tmp/dump",
    "SILICA_OCIO": "0",
    "SILICA_OCIO_CACHE_DIR": "/tmp/ocio",
    "SILICA_CYCLES_DIR": "/tmp/cycles",
    "SILICA_BIN_DIR": "/tmp/bin",
    "SILICA_TEXTURE_CACHE_DIR": "/tmp/tex",
    "CYCLES_METAL_DISABLE_BINARY_ARCHIVES": "0",
    "CYCLES_METAL_SPECIALIZATION_LEVEL": "2",
    "CYCLES_DEVICE": "METAL",
    "PATH": "/usr/bin:/bin",
}


class DeformAovSettingTokenTests(ViewportTestCase):
    TOKEN = "cycles:viewport_deform_aov"

    def test_metalfx_turns_the_setting_on(self):
        view = self.vp.cycles_viewport_settings({**CFG, "viewport_denoiser": "metalfx"})
        self.assertIs(view[self.TOKEN], True)
        self.assertEqual(view["cycles:viewport_denoiser"], 1)

    def test_oidn_and_the_default_leave_it_off(self):
        self.assertIs(self.vp.cycles_viewport_settings({**CFG, "viewport_denoiser": "oidn"})[self.TOKEN], False)
        self.assertIs(self.vp.cycles_viewport_settings(dict(CFG))[self.TOKEN], False)

    def test_oidn_cannot_force_it_on(self):
        view = self.vp.cycles_viewport_settings({**CFG, "viewport_denoiser": "oidn", "viewport_deform_aov": True})
        self.assertIs(view[self.TOKEN], False)

    def test_explicit_opt_out_keeps_metalfx_without_the_aov(self):
        view = self.vp.cycles_viewport_settings({**CFG, "viewport_denoiser": "metalfx", "viewport_deform_aov": False})
        self.assertIs(view[self.TOKEN], False)
        self.assertEqual(view["cycles:viewport_denoiser"], 1)

    def test_only_the_stages_real_switches_exist(self):
        """The other Track R switches arrive with the stage that reads them (no dead toggles): the
        deform AOV (R1) and the Metal present path (R2, tests/test_r2_present.py)."""
        view = self.vp.cycles_viewport_settings({**CFG, "viewport_denoiser": "metalfx"})
        self.assertEqual(sorted(k for k in view if k.startswith("cycles:viewport_")),
                         ["cycles:viewport_deform_aov", "cycles:viewport_denoiser",
                          "cycles:viewport_metal_present"])

    def test_the_token_is_a_mayahydra_attribute(self):
        self.assertEqual(self.vp.setting_attr(self.TOKEN), "HdCyclesPlugin__cycles_mtohns_viewport_deform_aov")


class PushLeavesEnvironmentAloneTests(ViewportTestCase):
    def test_push_with_metalfx_changes_no_environment_variable_but_the_ocio_config(self):
        before = dict(os.environ)
        self.cmds.panels["modelPanel4"] = self.vp.CYCLES_OVERRIDE
        self.vp.push_cycles_settings({**CFG, "denoise": True, "viewport_denoiser": "metalfx",
                                      "viewport_upscale": 2.0})
        self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "oidn"})
        after = dict(os.environ)
        after.pop("SILICA_CYCLES_OCIO_CONFIG", None)
        before.pop("SILICA_CYCLES_OCIO_CONFIG", None)
        self.assertEqual(after, before)
        self.assertNotIn("SILICA_METALFX_DEFORM_AOV", os.environ)
        self.assertTrue(self.cmds.set_calls)  # it did push settings

    def test_push_with_a_polluted_environment_does_not_change_the_setting(self):
        """The developer override "0" is the C++ side's business: the setting itself follows the cfg."""
        with mock.patch.dict(os.environ, {"SILICA_METALFX_DEFORM_AOV": "0"}):
            self.vp.push_cycles_settings({**CFG, "viewport_denoiser": "metalfx"})
            self.assertEqual(os.environ["SILICA_METALFX_DEFORM_AOV"], "0")
        self.assertIs(self.cmds.attrs[self.vp.setting_attr("cycles:viewport_deform_aov")], True)

    def test_activate_leaves_the_environment_alone(self):
        before = dict(os.environ)
        self.vp._silica().read_render_settings = lambda: {**CFG, "viewport_denoiser": "metalfx"}
        self.vp.activate()
        after = dict(os.environ)
        after.pop("SILICA_CYCLES_OCIO_CONFIG", None)
        before.pop("SILICA_CYCLES_OCIO_CONFIG", None)
        self.assertEqual(after, before)


class FinalEnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.install = cycles_render.CyclesInstall.at("/tmp/fake-cycles")

    def test_install_env_drops_every_viewport_variable_and_keeps_the_final_ones(self):
        with mock.patch.dict(os.environ, {**VIEWPORT_ENV, **FINAL_ENV}, clear=True):
            env = self.install.env()
        for name in VIEWPORT_ENV:
            self.assertNotIn(name, env, name)
        for name, value in FINAL_ENV.items():
            self.assertEqual(env.get(name), value, name)

    def test_install_env_does_not_touch_the_process_environment(self):
        polluted = {**VIEWPORT_ENV, **FINAL_ENV}
        with mock.patch.dict(os.environ, polluted, clear=True):
            self.install.env()
            self.assertEqual(dict(os.environ), polluted)

    def test_install_env_still_sets_the_library_paths_and_metal_defaults(self):
        with mock.patch.dict(os.environ, {"DYLD_LIBRARY_PATH": "/x", "PXR_PLUGINPATH_NAME": "/y"}, clear=True):
            env = self.install.env()
        self.assertEqual(env["DYLD_LIBRARY_PATH"].split(os.pathsep), [str(self.install.usd_lib), "/x"])
        self.assertEqual(env["PXR_PLUGINPATH_NAME"].split(os.pathsep), [str(self.install.hydra_plugins), "/y"])
        for name, value in cycles_render.METAL_ENV_DEFAULTS.items():
            self.assertIn(name, env)

    def test_a_polluted_environment_gives_the_same_final_environment_as_a_clean_one(self):
        clean = {**FINAL_ENV}
        with mock.patch.dict(os.environ, clean, clear=True):
            expected = self.install.env()
        with mock.patch.dict(os.environ, {**clean, **VIEWPORT_ENV}, clear=True):
            self.assertEqual(self.install.env(), expected)

    def test_prefix_match_is_by_prefix_only(self):
        env = cycles_render.sanitize_final_env({
            "SILICA_RESTIR_X": "1", "XSILICA_RESTIR_X": "1", "SILICA_METALFX_NAV_X": "1",
            "SILICA_METALFX_FINAL_MODE": "accum", "SILICA_METALFX_NAVY": "1", "SILICA_VIEWPORT": "1",
        })
        # "SILICA_METALFX_NAVY" shares no viewport prefix ("SILICA_METALFX_NAV_" needs the underscore).
        self.assertEqual(sorted(env), ["SILICA_METALFX_FINAL_MODE", "SILICA_METALFX_NAVY", "SILICA_VIEWPORT",
                                       "XSILICA_RESTIR_X"])


class FinalIsolationCheckHelperTests(unittest.TestCase):
    """The pure parts of tests/final_isolation_check.py (the Metal run itself is the main session's)."""

    def setUp(self):
        import final_isolation_check

        self.check = final_isolation_check

    def test_pollution_covers_every_viewport_variable_class_and_is_sanitized_away(self):
        names = set(self.check.POLLUTION)
        for prefix in cycles_render.VIEWPORT_ENV_PREFIXES:
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        self.assertLessEqual(names, set(self.check.viewport_names(self.check.POLLUTION)))
        self.assertEqual(cycles_render.sanitize_final_env(self.check.POLLUTION), {})
        for required in ("SILICA_METALFX_DEFORM_AOV", "SILICA_RESTIR_RIS_M", "CYCLES_HYDRA_RESOLUTION_DIVIDER"):
            self.assertIn(required, names)

    def test_environment_clean_and_polluted_are_restored(self):
        base = {"PATH": "/bin", "SILICA_RESTIR_RIS_M": "4", "SILICA_METALFX_FINAL_MODE": "accum"}
        with mock.patch.dict(os.environ, base, clear=True):
            with self.check.environment(clean=True):
                self.assertEqual(dict(os.environ), {"PATH": "/bin", "SILICA_METALFX_FINAL_MODE": "accum"})
            self.assertEqual(dict(os.environ), base)
            with self.check.environment(clean=False):
                self.assertEqual(os.environ["SILICA_RESTIR_RIS_M"], "8")
                self.assertEqual(os.environ["SILICA_METALFX_DEFORM_AOV"], "1")
                self.assertEqual(os.environ["SILICA_METALFX_FINAL_MODE"], "accum")
            self.assertEqual(dict(os.environ), base)

    def test_compare_images(self):
        import numpy as np

        a = np.zeros((4, 5, 3))
        b = a.copy()
        b[1, 2, 0] = 0.0005
        d = self.check.compare_images(a, b)
        self.assertAlmostEqual(d["max_abs"], 0.0005)
        self.assertAlmostEqual(d["mean_abs"], 0.0005 / 60)
        self.assertEqual(self.check.compare_images(a, a)["max_abs"], 0.0)
        self.assertEqual(self.check.compare_images(a, np.zeros((4, 4, 3)))["max_abs"], float("inf"))
        bad = a.copy()
        bad[0, 0, 0] = float("nan")
        self.assertEqual(self.check.compare_images(a, bad)["max_abs"], float("inf"))


if __name__ == "__main__":
    unittest.main()
