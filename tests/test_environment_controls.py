"""mayapy verification tests for Moldavite Environment Light & Sun controls + UsdLux export."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))


class EnvironmentControlsMayaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import maya.standalone
            from maya import cmds
        except ImportError:
            raise unittest.SkipTest("maya.standalone unavailable")
        try:
            maya.standalone.initialize(name="python")
        except RuntimeError:
            pass
        cls.cmds = cmds
        cmds.loadPlugin("mayaUsdPlugin", quiet=True)
        cmds.loadPlugin("mtoa", quiet=True)

    def test_dome_and_sun_create_edit_and_export_usdlux(self):
        from pxr import Usd, UsdGeom, UsdLux

        import cycles_render
        import silica_environment as env

        cmds = self.cmds
        cmds.file(new=True, force=True)
        cam = cmds.camera(name="envCam")[0]
        cmds.polySphere(name="probeSphere")

        with tempfile.TemporaryDirectory() as tmp:
            hdr = Path(tmp) / "studio.exr"
            hdr.write_bytes(b"exr-stub")

            state = env.configure_dome_light(
                cmds,
                intensity=1.75,
                exposure=0.5,
                rotation=45.0,
                hdr_file=str(hdr),
                camera_visible=False,
                reflection_visible=True,
                transmission_visible=False,
            )
            self.assertTrue(state["dome"]["exists"])
            self.assertAlmostEqual(state["dome"]["intensity"], 1.75, places=4)
            self.assertAlmostEqual(state["dome"]["exposure"], 0.5, places=4)
            self.assertAlmostEqual(state["dome"]["rotation"], 45.0, places=4)
            self.assertEqual(state["dome"]["hdr_file"], str(hdr))
            self.assertFalse(state["dome"]["camera_visible"])
            self.assertFalse(state["dome"]["transmission_visible"])

            state = env.configure_sun_light(
                cmds,
                elevation=28.0,
                azimuth=120.0,
                intensity=3.2,
                use_color_temperature=True,
                color_temperature=4800.0,
                angle=1.25,
            )
            self.assertTrue(state["sun"]["exists"])
            self.assertAlmostEqual(state["sun"]["elevation"], 28.0, places=4)
            self.assertAlmostEqual(state["sun"]["azimuth"], 120.0, places=4)
            self.assertAlmostEqual(state["sun"]["intensity"], 3.2, places=4)
            self.assertTrue(state["sun"]["use_color_temperature"])
            self.assertAlmostEqual(state["sun"]["color_temperature"], 4800.0, places=3)
            self.assertAlmostEqual(state["sun"]["angle"], 1.25, places=4)

            usd_path = Path(tmp) / "env_sun.usda"
            report = cycles_render.export_stage(cmds, usd_path, camera=cam, width=128, height=128, spp=8)
            stage = Usd.Stage.Open(str(usd_path))
            types = {item["type"]: item["prim"] for item in report["lights"]}
            self.assertIn("DomeLight", types)
            self.assertIn("DistantLight", types)

            dome_prim = stage.GetPrimAtPath(types["DomeLight"])
            self.assertTrue(dome_prim.IsA(UsdLux.DomeLight))
            self.assertAlmostEqual(dome_prim.GetAttribute("inputs:intensity").Get(), 1.75, places=4)
            self.assertAlmostEqual(dome_prim.GetAttribute("inputs:exposure").Get(), 0.5, places=4)
            self.assertEqual(dome_prim.GetAttribute("inputs:texture:file").Get().path, str(hdr))
            self.assertIs(dome_prim.GetAttribute("visibleInPrimaryRay").Get(), False)
            self.assertFalse(bool(UsdGeom.PrimvarsAPI(dome_prim).GetPrimvar("cycles:use_transmission")))

            sun_prim = stage.GetPrimAtPath(types["DistantLight"])
            self.assertTrue(sun_prim.IsA(UsdLux.DistantLight))
            self.assertAlmostEqual(sun_prim.GetAttribute("inputs:angle").Get(), 1.25, places=4)
            self.assertTrue(sun_prim.GetAttribute("inputs:enableColorTemperature").Get())
            self.assertAlmostEqual(sun_prim.GetAttribute("inputs:colorTemperature").Get(), 4800.0, places=3)

            # Linking aiPhysicalSky and updating sun elevation/azimuth syncs the sky node.
            state = env.configure_dome_light(cmds, use_physical_sky=True, sky_turbidity=3.5)
            sky_node = state["dome"]["physical_sky"]
            self.assertTrue(bool(sky_node))
            env.configure_sun_light(cmds, elevation=18.0, azimuth=65.0, sync_physical_sky=True)
            self.assertAlmostEqual(cmds.getAttr(f"{sky_node}.elevation"), 18.0, places=4)
            self.assertAlmostEqual(cmds.getAttr(f"{sky_node}.azimuth"), 65.0, places=4)


if __name__ == "__main__":
    unittest.main()
