"""Unit tests for Maya fluid VDB handoff (maya_fluid_vdb) and fluid shading/extraction (cycles_fluid)."""

from __future__ import annotations

import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))

import cycles_fluid
import maya_fluid_vdb


class FluidVdbHandoffTest(unittest.TestCase):
    def test_header_and_raw_layout(self):
        header_bytes, raw = maya_fluid_vdb.encode_grids(
            (2, 3, 1),
            (4.0, 6.0, 2.0),
            [
                ("density", "float", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
                ("vel", "vec3s", [float(i) for i in range(18)]),
            ],
        )
        header = json.loads(header_bytes.decode("utf-8"))
        self.assertEqual(header["resolution"], [2, 3, 1])
        self.assertEqual(header["voxel_size"], [2.0, 2.0, 2.0])
        self.assertEqual(header["origin"], [-1.0, -2.0, 0.0])
        self.assertEqual(header["grids"], [
            {"name": "density", "offset": 0, "type": "float"},
            {"name": "vel", "offset": 24, "type": "vec3s"},
        ])
        self.assertEqual(header["byte_count"], 24 + 72)
        self.assertEqual(len(raw), 96)
        self.assertEqual(struct.unpack("<6f", raw[:24]), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        self.assertEqual(struct.unpack("<18f", raw[24:]), tuple(float(i) for i in range(18)))

    def test_validation_rejects_bad_grid_spec(self):
        with self.assertRaises(ValueError):
            maya_fluid_vdb.make_header((0, 2, 2), (1, 1, 1), [("density", "float")])
        with self.assertRaises(ValueError):
            maya_fluid_vdb.make_header((2, 2, 2), (1, 0, 1), [("density", "float")])
        with self.assertRaises(ValueError):
            maya_fluid_vdb.make_header((2, 2, 2), (1, 1, 1), [("bad name", "float")])
        with self.assertRaises(ValueError):
            maya_fluid_vdb.make_header((2, 2, 2), (1, 1, 1), [("density", "double")])
        with self.assertRaises(ValueError):
            maya_fluid_vdb.make_header((2, 2, 2), (1, 1, 1), [("density", "float"), ("density", "float")])
        with self.assertRaises(ValueError):
            maya_fluid_vdb.encode_grids((2, 2, 2), (1, 1, 1), [("density", "float", [0.0] * 7)])

    def test_write_vdb_reuses_cached_file_for_same_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = root / "fake-writer"
            calls = root / "calls.txt"
            helper.write_text(
                "#!/bin/sh\n"
                f"echo call >> '{calls}'\n"
                "cp \"$2\" \"$3\"\n",
                encoding="utf-8",
            )
            helper.chmod(0o755)
            grids = [("density", "float", [0.0, 1.0])]
            first = maya_fluid_vdb.write_vdb((2, 1, 1), (2.0, 1.0, 1.0), grids, cache_root=root, helper=helper)
            second = maya_fluid_vdb.write_vdb((2, 1, 1), (2.0, 1.0, 1.0), grids, cache_root=root, helper=helper)
            self.assertEqual(first, second)
            self.assertTrue(first.is_file())
            self.assertEqual(calls.read_text(encoding="utf-8").splitlines(), ["call"])

    def test_real_silica_vdb_write_binary_roundtrip(self):
        binary = Path(__file__).resolve().parents[1] / "bin" / "silica-vdb-write"
        if not binary.is_file():
            self.skipTest("silica-vdb-write binary not built")
        with tempfile.TemporaryDirectory() as tmp:
            vdb = maya_fluid_vdb.write_vdb(
                (2, 2, 2),
                (4.0, 4.0, 4.0),
                [
                    ("density", "float", [0.0, 0.5, 1.0, 0.25, 0.0, 0.0, 0.75, 0.1]),
                    ("vel", "vec3s", [0.0, 1.0, 0.0] * 8),
                ],
                cache_root=tmp,
                helper=binary,
            )
            self.assertTrue(vdb.is_file())
            self.assertGreater(vdb.stat().st_size, 64)


class _FakeFluidCmds:
    def __init__(self, attrs: dict, fluid_attrs: dict | None = None, multi_indices: dict | None = None):
        self.attrs = attrs
        self.fluid_attrs = fluid_attrs or {}
        self.multi_indices = multi_indices or {}

    def attributeQuery(self, attr: str, *, node: str, exists: bool = False, **_):
        return f"{node}.{attr}" in self.attrs if exists else None

    def getAttr(self, plug: str, *, multiIndices: bool = False, **_):
        if multiIndices:
            return list(self.multi_indices.get(plug, ()))
        return self.attrs[plug]

    def getFluidAttr(self, shape: str, *, at: str, **_):
        return list(self.fluid_attrs.get((shape, at), ()))


class FluidShadingAndReaderTest(unittest.TestCase):
    def test_read_fluid_grids_3d_and_2d(self):
        cmds = _FakeFluidCmds(
            attrs={
                "fluidShape1.resolution": [(2, 2, 2)],
                "fluidShape1.dimensions": [(4.0, 4.0, 4.0)],
                "fluidShape1.is2d": False,
                "fluidShape1.densityMethod": 1,
                "fluidShape1.temperatureMethod": 2,
                "fluidShape1.fuelMethod": 0,
                "fluidShape1.velocityMethod": 1,
                "fluidShape1.colorMethod": 1,
            },
            fluid_attrs={
                ("fluidShape1", "density"): [0.5] * 8,
                ("fluidShape1", "temperature"): [1.0] * 8,
                ("fluidShape1", "velocity"): [0.0, 1.0, 0.0] * 8,
                ("fluidShape1", "color"): [0.8, 0.2, 0.1] * 8,
            },
        )
        res, dims, grids = cycles_fluid.read_fluid_grids(cmds, "fluidShape1")
        self.assertEqual(res, (2, 2, 2))
        self.assertEqual(dims, (4.0, 4.0, 4.0))
        self.assertEqual([(n, t) for n, t, _ in grids], [
            ("density", "float"), ("temperature", "float"), ("vel", "vec3s"), ("color", "vec3s"),
        ])

        # 2D fluid with nz=1 and dz=1.0
        cmds2 = _FakeFluidCmds(
            attrs={
                "fluidShape2.resolution": [(2, 3, 1)],
                "fluidShape2.dimensions": [(4.0, 6.0, 1.0)],
                "fluidShape2.is2d": True,
                "fluidShape2.densityMethod": 1,
            },
            fluid_attrs={("fluidShape2", "density"): [0.9] * 6},
        )
        res2, dims2, grids2 = cycles_fluid.read_fluid_grids(cmds2, "fluidShape2")
        self.assertEqual(res2, (2, 3, 1))
        self.assertEqual(dims2, (4.0, 6.0, 1.0))
        self.assertEqual(len(grids2), 1)
        self.assertEqual(grids2[0][0], "density")

    def test_fluid_volume_input_ramps_bias_transparency_and_warnings(self):
        cmds = _FakeFluidCmds(
            attrs={
                "F.transparency": [(0.2, 0.2, 0.2)],
                "F.opacityInput": 5,  # Density
                "F.opacityInputBias": 0.0,
                "F.opacity[0].opacity_Position": 0.0,
                "F.opacity[0].opacity_FloatValue": 0.0,
                "F.opacity[0].opacity_Interp": 1,
                "F.opacity[1].opacity_Position": 1.0,
                "F.opacity[1].opacity_FloatValue": 1.0,
                "F.opacity[1].opacity_Interp": 1,
                "F.colorMethod": 0,
                "F.colorInput": 2,  # Y Gradient -> unsupported warning
                "F.color[0].color_Position": 0.0,
                "F.color[0].color_Color": [(0.4, 0.5, 0.6)],
                "F.color[0].color_Interp": 1,
                "F.incandescenceInput": 6,  # Temperature
                "F.incandescenceInputBias": 0.15,
                "F.incandescence[0].incandescence_Position": 0.0,
                "F.incandescence[0].incandescence_Color": [(0.0, 0.0, 0.0)],
                "F.incandescence[0].incandescence_Interp": 1,
                "F.incandescence[1].incandescence_Position": 1.0,
                "F.incandescence[1].incandescence_Color": [(1.5, 0.8, 0.2)],
                "F.incandescence[1].incandescence_Interp": 1,
                "F.glowIntensity": 0.5,
                "F.aiPhaseFunc": 0.3,
            },
            multi_indices={
                "F.opacity": [0, 1],
                "F.color": [0],
                "F.incandescence": [0, 1],
            },
        )
        warnings: list[str] = []
        vol = cycles_fluid.fluid_volume_input(cmds, "F", available_grids={"density", "temperature"}, warnings=warnings)
        # Opacity ramp clamps density to [0, 1], multiplies by (1 - 0.2) / 0.2 = 4.0, and scales
        # shadow rays by shadowOpacity (default 0.5).
        self.assertIn("density", vol.textures)
        self.assertAlmostEqual(vol.params["density"], 1.0, places=5)
        self.assertAlmostEqual(vol.params["anisotropy"], 0.3, places=5)
        dens_sig = vol.textures["density"].signal
        self.assertIsNotNone(dens_sig)
        self.assertEqual(dens_sig.node.id, "cycles:math")
        op_sig = dict(dens_sig.node.inputs)["value1"]
        self.assertEqual(op_sig.node.id, "cycles:math")
        self.assertAlmostEqual(dict(op_sig.node.inputs)["value2"], (1.0 - 0.2) / 0.2, places=5)
        # Incandescence driven by temperature ramp -> emission_color + (1 - T) * extinction emission_strength.
        self.assertIn("emission_color", vol.textures)
        self.assertIn("emission_strength", vol.textures)
        em_sig = vol.textures["emission_strength"].signal
        self.assertEqual(em_sig.node.id, "cycles:math")
        self.assertAlmostEqual(dict(em_sig.node.inputs)["value2"], 1.0 - 0.2, places=5)
        self.assertAlmostEqual(vol.params["emission_strength"], 1.0, places=5)
        # Warnings for Y Gradient and glowIntensity
        joined = " | ".join(warnings)
        self.assertIn("Y Gradient", joined)
        self.assertIn("glowIntensity", joined)

    def test_expand_2d_z_slices_preserves_3d_and_replicates_2d(self):
        res3, grids3 = cycles_fluid.expand_2d_z_slices((2, 2, 2), [("density", "float", [1.0] * 8)])
        self.assertEqual(res3, (2, 2, 2))
        self.assertEqual(len(grids3[0][2]), 8)

        res2, grids2 = cycles_fluid.expand_2d_z_slices((2, 3, 1), [("density", "float", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])], slices=6)
        self.assertEqual(res2, (2, 3, 6))
        self.assertEqual(len(grids2[0][2]), 36)
        self.assertEqual(grids2[0][2][:6], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        self.assertEqual(grids2[0][2][-6:], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


if __name__ == "__main__":
    unittest.main()
