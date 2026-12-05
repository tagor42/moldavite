"""Pure-Python unit tests for tests/auto_triage.py (no Maya required)."""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import auto_triage as triage  # noqa: E402


def _metrics(
    name: str,
    ratio_rgb,
    *,
    cycles_rgb=None,
    arnold_rgb=None,
    corr: float | None = 0.995,
    status: str = "ok",
    error: str | None = None,
) -> dict:
    cy_luma = triage.rgb_luminance(cycles_rgb) if cycles_rgb is not None else None
    ar_luma = triage.rgb_luminance(arnold_rgb) if arnold_rgb is not None else None
    return {
        "name": name,
        "scene": f"/tmp/{name}.mb",
        "out_dir": f"/tmp/out/{name}",
        "report_json": f"/tmp/out/{name}/report.json",
        "exit_code": 0 if status == "ok" else 1,
        "status": status,
        "mean_rgb_ratio": list(ratio_rgb) if ratio_rgb is not None else None,
        "scalar_ratio": triage.scalar_ratio(ratio_rgb) if ratio_rgb is not None else None,
        "deviation": triage.rgb_deviation(ratio_rgb) if ratio_rgb is not None else None,
        "correlation": corr,
        "cycles_mean_rgb": list(cycles_rgb) if cycles_rgb is not None else None,
        "arnold_mean_rgb": list(arnold_rgb) if arnold_rgb is not None else None,
        "cycles_luma": round(cy_luma, 8) if cy_luma is not None else None,
        "arnold_luma": round(ar_luma, 8) if ar_luma is not None else None,
        "wall_seconds": 1.0,
        "error": error,
    }


class FakeMayaCmds:
    """Minimal pure-Python fake of maya.cmds for testing scene inspection and mutation."""

    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.attrs: dict[tuple[str, str], dict] = {}
        self.connections: dict[str, list[str]] = {}  # dst_plug -> [src_plug, ...]
        self.sets_members: dict[str, list[str]] = {}
        self.descendants: dict[str, list[str]] = {}
        self.parents: dict[str, list[str]] = {}
        self.saved_files: list[tuple[str, str]] = []
        self.current_file: str = ""
        self._counter = 0

    def add_node(self, name: str, node_type: str, *, members=None, parent=None):
        self.nodes[name] = {"type": node_type}
        if members is not None:
            self.sets_members[name] = list(members)
        if parent is not None:
            self.parents[name] = [parent]
            self.descendants.setdefault(parent, []).append(name)

    def add_attr(
        self,
        node: str,
        attr: str,
        value,
        default,
        *,
        attr_type: str = "float",
        children: list[str] | None = None,
        parent: str | None = None,
        multi: bool = False,
        locked: bool = False,
        parent_has_default: bool = True,
    ):
        self.attrs[(node, attr)] = {
            "value": value,
            "default": default,
            "type": attr_type,
            "children": list(children or []),
            "parent": [parent] if parent else None,
            "multi": multi,
            "locked": locked,
            "parent_has_default": parent_has_default,
        }

    def connect(self, src_plug: str, dst_plug: str):
        self.connections[dst_plug] = [src_plug]

    # --- maya.cmds API subset ---

    def allNodeTypes(self):
        return sorted({info["type"] for info in self.nodes.values()} | {"lambert", "shadingEngine"})

    def ls(self, *, type=None, long=False):
        if type is not None:
            types = {type} if isinstance(type, str) else set(type)
            return [name for name, info in self.nodes.items() if info["type"] in types]
        return list(self.nodes)

    def nodeType(self, node: str):
        return self.nodes[node]["type"]

    def sets(self, name: str, query: bool = False):
        if query:
            return list(self.sets_members.get(name, []))
        raise NotImplementedError

    def listRelatives(self, node: str, *, parent=False, allDescendents=False, fullPath=False, shapes=False):
        if parent:
            return list(self.parents.get(node, []))
        if allDescendents:
            result = list(self.descendants.get(node, []))
            if shapes:
                result = [n for n in result if self.nodes.get(n, {}).get("type") != "transform"]
            return result
        return []

    def listAttr(self, node: str, *, write=False, connectable=False):
        return [attr for (n, attr) in self.attrs if n == node]

    def attributeQuery(
        self,
        attr: str,
        *,
        node: str,
        exists=False,
        listDefault=False,
        listParent=False,
        listChildren=False,
        multi=False,
    ):
        info = self.attrs.get((node, attr))
        if exists:
            return info is not None
        if info is None:
            raise RuntimeError(f"Attribute {node}.{attr} does not exist")
        if multi:
            return bool(info["multi"])
        if listParent:
            return info["parent"]
        if listChildren:
            return info["children"] or None
        if listDefault:
            if not info["parent_has_default"]:
                return None
            d = info["default"]
            if d is None:
                return None
            if isinstance(d, (list, tuple)):
                return [float(x) for x in d]
            return [float(d)]
        raise NotImplementedError

    def getAttr(self, plug: str, *, type=False, lock=False):
        node, attr = plug.split(".", 1)
        info = self.attrs[(node, attr)]
        if type:
            return info["type"]
        if lock:
            return bool(info["locked"])
        val = info["value"]
        if info["children"] and isinstance(val, tuple):
            return [val]  # Maya returns [(r, g, b)] for compound plugs
        return val

    def setAttr(self, plug: str, *values, type=None, lock=None):
        node, attr = plug.split(".", 1)
        info = self.attrs.setdefault(
            (node, attr),
            {"value": None, "default": None, "type": type or "float", "children": [], "parent": None, "multi": False, "locked": False, "parent_has_default": True},
        )
        if lock is not None:
            info["locked"] = bool(lock)
            return
        if info["locked"]:
            raise RuntimeError(f"Attribute {plug} is locked")
        if len(values) > 1:
            info["value"] = tuple(values)
            for child, val in zip(info["children"], values):
                if (node, child) in self.attrs:
                    self.attrs[(node, child)]["value"] = val
        elif len(values) == 1:
            info["value"] = values[0]

    def listConnections(self, plug: str, *, source=True, destination=False, plugs=False):
        if source and not destination:
            return list(self.connections.get(plug, []))
        return []

    def disconnectAttr(self, src_plug: str, dst_plug: str):
        conns = self.connections.get(dst_plug, [])
        if src_plug in conns:
            conns.remove(src_plug)
        if not conns:
            self.connections.pop(dst_plug, None)

    def connectAttr(self, src_plug: str, dst_plug: str, *, force=False):
        node, attr = dst_plug.split(".", 1)
        info = self.attrs.get((node, attr))
        if info and info["locked"]:
            raise RuntimeError(f"Cannot connect to locked plug {dst_plug}")
        self.connections[dst_plug] = [src_plug]

    def shadingNode(self, node_type: str, *, asShader=False, name=None):
        self._counter += 1
        node_name = name or f"{node_type}{self._counter + 1}"
        self.add_node(node_name, node_type)
        self.add_attr(node_name, "color", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), attr_type="float3",
                      children=["colorR", "colorG", "colorB"])
        self.add_attr(node_name, "diffuse", 0.8, 0.8, attr_type="float")
        return node_name

    def file(self, *args, rename=None, save=False, type=None, force=False, **kwargs):
        if rename is not None:
            self.current_file = rename
            return rename
        if save:
            self.saved_files.append((self.current_file, type))
            Path(self.current_file).write_bytes(b"FAKE_MAYA_SCENE")
            return self.current_file
        return self.current_file


class MetricsAndParsingTests(unittest.TestCase):
    def test_scalar_and_deviation_metrics(self):
        self.assertAlmostEqual(triage.scalar_ratio([1.2, 1.2, 1.2]), 1.2)
        self.assertAlmostEqual(triage.rgb_deviation([1.2, 1.2, 1.2]), 0.2)
        # Tint shift cancels in scalar_ratio, but rgb_deviation catches it.
        self.assertAlmostEqual(triage.scalar_ratio([1.3, 0.7, 1.0]), 1.0)
        self.assertAlmostEqual(triage.rgb_deviation([1.3, 0.7, 1.0]), 0.2)
        # Missing channels are ignored cleanly.
        self.assertAlmostEqual(triage.scalar_ratio([None, 0.8, 0.9]), 0.85)
        self.assertIsNone(triage.scalar_ratio([None, None, None]))

    def test_projection_and_explained_percentage(self):
        before = _metrics("before", [1.20, 1.20, 1.20])
        after_full = _metrics("full", [1.00, 1.00, 1.00])
        after_half = _metrics("half", [1.10, 1.10, 1.10])
        after_none = _metrics("none", [1.20, 1.20, 1.20])
        self.assertAlmostEqual(triage.explained_percentage(after_full, before), 100.0)
        self.assertAlmostEqual(triage.explained_percentage(after_half, before), 50.0)
        self.assertAlmostEqual(triage.explained_percentage(after_none, before), 0.0)
        # Works when Cycles is darker than Arnold (< 1.0).
        dark_before = _metrics("dark", [0.80, 0.80, 0.80])
        self.assertAlmostEqual(triage.explained_percentage(after_full, dark_before), 100.0)
        # Works on color tint offsets.
        tint_before = _metrics("tint", [1.30, 0.70, 1.00])
        self.assertAlmostEqual(triage.explained_percentage(after_full, tint_before), 100.0)

    def test_extract_metrics_from_report_json(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            report = {
                "stages": {
                    "inventory": {"status": "ok"},
                    "final": {"status": "ok", "outputs": [{"layer": "beauty", "path": "/tmp/cy.exr", "exists": True}]},
                    "arnold": {"status": "ok", "outputs": [{"layer": "beauty", "path": "/tmp/ar.exr", "exists": True}]},
                    "images": {
                        "status": "ok",
                        "arnold_comparison": {
                            "mean_rgb_ratio": [1.15, 1.16, 1.14],
                            "structure_correlation": 0.9921,
                        },
                        "image_stats": {
                            "/tmp/cy.exr": {"subimages": [{"mean": {"R": 0.23, "G": 0.232, "B": 0.228}}]},
                            "/tmp/ar.exr": {"subimages": [{"mean": {"R": 0.20, "G": 0.20, "B": 0.20}}]},
                        },
                    },
                }
            }
            (out / "report.json").write_text(json.dumps(report), encoding="utf-8")
            m = triage.extract_metrics_from_report("baseline", "/tmp/scene.mb", out, 0, 12.34)
            self.assertEqual(m["status"], "ok")
            self.assertEqual(m["mean_rgb_ratio"], [1.15, 1.16, 1.14])
            self.assertAlmostEqual(m["scalar_ratio"], 1.15)
            self.assertAlmostEqual(m["deviation"], 0.15)
            self.assertAlmostEqual(m["correlation"], 0.9921)
            self.assertAlmostEqual(m["cycles_luma"], 0.231286, places=5)
            self.assertAlmostEqual(m["arnold_luma"], 0.20, places=5)

    def test_extract_metrics_handles_missing_and_refused(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            m_missing = triage.extract_metrics_from_report("x", "/tmp/s.mb", out, 1, 0.5)
            self.assertEqual(m_missing["status"], "failed")
            self.assertIn("no report.json", m_missing["error"])

            (out / "report.json").write_text(json.dumps({
                "stages": {"inventory": {"status": "refused", "error": "unstaged"}}
            }), encoding="utf-8")
            m_refused = triage.extract_metrics_from_report("x", "/tmp/s.mb", out, 1, 0.5)
            self.assertEqual(m_refused["status"], "refused")

    def test_production_check_command_flags(self):
        cmd = triage.production_check_command(
            Path("/vol/models/creature/scenes/triage_creature/v.mb"),
            Path("/tmp/out/001"),
            camera="persp",
            width=320,
            spp=16,
            device="metal",
            stage_timeout=600,
            arnold_cache="/tmp/cache",
            python_exe="/usr/bin/mayapy",
        )
        self.assertEqual(cmd[0], "/usr/bin/mayapy")
        self.assertTrue(cmd[1].endswith("production_scene_check.py"))
        self.assertIn("--only", cmd)
        self.assertEqual(cmd[cmd.index("--only") + 1], "final,arnold")
        self.assertIn("--arnold", cmd)
        self.assertEqual(cmd[cmd.index("--width") + 1], "320")
        self.assertEqual(cmd[cmd.index("--spp") + 1], "16")
        self.assertEqual(cmd[cmd.index("--device") + 1], "metal")
        self.assertEqual(cmd[cmd.index("--camera") + 1], "persp")
        self.assertEqual(cmd[cmd.index("--arnold-cache") + 1], "/tmp/cache")


class LightSelectionTests(unittest.TestCase):
    def test_ignores_negligible_noisy_light_and_picks_real_culprit(self):
        baseline = _metrics("baseline", [1.12, 1.12, 1.12], cycles_rgb=[0.56, 0.56, 0.56], arnold_rgb=[0.50, 0.50, 0.50])
        lights = [
            {"name": "key", "shape": "|key|keyShape", "metrics": _metrics("key", [1.20, 1.20, 1.20], cycles_rgb=[0.36, 0.36, 0.36], arnold_rgb=[0.30, 0.30, 0.30])},
            {"name": "fill", "shape": "|fill|fillShape", "metrics": _metrics("fill", [1.02, 1.02, 1.02], cycles_rgb=[0.20, 0.20, 0.20], arnold_rgb=[0.196, 0.196, 0.196])},
            # Occluded bounce light: tiny luminance (0.04% of baseline), noisy 3.0 ratio.
            {"name": "occluded", "shape": "|occ|occShape", "metrics": _metrics("occ", [3.0, 3.0, 3.0], cycles_rgb=[0.0003, 0.0003, 0.0003], arnold_rgb=[0.0001, 0.0001, 0.0001])},
        ]
        chosen, exceeds = triage.select_culprit_light(baseline, lights, min_light_share=0.01, tolerance=0.01)
        self.assertEqual(chosen["name"], "key")
        self.assertTrue(exceeds)
        self.assertTrue(lights[2]["negligible"])
        self.assertFalse(lights[0]["negligible"])

    def test_prioritizes_one_sided_light(self):
        baseline = _metrics("baseline", [1.5, 1.5, 1.5], cycles_rgb=[0.3, 0.3, 0.3], arnold_rgb=[0.2, 0.2, 0.2])
        lights = [
            {"name": "normal", "shape": "|n|nS", "metrics": _metrics("n", [1.1, 1.1, 1.1], cycles_rgb=[0.22, 0.22, 0.22], arnold_rgb=[0.20, 0.20, 0.20])},
            {"name": "cyclesOnly", "shape": "|c|cS", "metrics": _metrics("c", [None, None, None], cycles_rgb=[0.08, 0.08, 0.08], arnold_rgb=[0.0, 0.0, 0.0])},
        ]
        chosen, exceeds = triage.select_culprit_light(baseline, lights)
        self.assertEqual(chosen["name"], "cyclesOnly")
        self.assertTrue(exceeds)
        self.assertTrue(lights[1]["one_sided"])

    def test_within_tolerance(self):
        baseline = _metrics("baseline", [1.003, 1.002, 1.004], cycles_rgb=[0.5, 0.5, 0.5], arnold_rgb=[0.498, 0.499, 0.498])
        lights = [
            {"name": "key", "shape": "|k|kS", "metrics": _metrics("k", [1.004, 1.004, 1.004], cycles_rgb=[0.5, 0.5, 0.5], arnold_rgb=[0.498, 0.498, 0.498])},
        ]
        chosen, exceeds = triage.select_culprit_light(baseline, lights, tolerance=0.01)
        self.assertEqual(chosen["name"], "key")
        self.assertFalse(exceeds)


class BisectionAlgorithmTests(unittest.TestCase):
    def test_single_culprit_every_index_and_run_count(self):
        for n in (1, 2, 7, 16):
            items = [f"sg_{i:02d}" for i in range(n)]
            indices = sorted({0, n // 2, n - 1})
            for culprit_idx in indices:
                culprit = items[culprit_idx]
                calls = []

                def evaluate(subset, label):
                    calls.append(tuple(subset))
                    has_bug = culprit in subset
                    val = 1.18 if has_bug else 1.00
                    return _metrics(label, [val, val, val], cycles_rgb=[0.5 * val] * 3, arnold_rgb=[0.5] * 3)

                ref_lo = _metrics("grey", [1.0, 1.0, 1.0], cycles_rgb=[0.5] * 3, arnold_rgb=[0.5] * 3)
                ref_hi = _metrics("orig", [1.18, 1.18, 1.18], cycles_rgb=[0.59] * 3, arnold_rgb=[0.5] * 3)
                winner, winner_res, _history = triage.bisect_items(
                    items, evaluate, ref_lo=ref_lo, ref_hi=ref_hi, use_diff=True
                )
                with self.subTest(n=n, culprit_idx=culprit_idx):
                    self.assertEqual(winner, culprit)
                    self.assertAlmostEqual(winner_res["scalar_ratio"], 1.18)
                    max_expected = 1 if n == 1 else math.ceil(math.log2(n)) + 1
                    self.assertLessEqual(len(calls), max_expected)
                    # No duplicate subset evaluations.
                    self.assertEqual(len(calls), len(set(calls)))

    def test_dark_albedo_dilution_handled_by_diff_signal(self):
        """Small culprit SG diluted by huge dark cloth replaced with bright grey lambert."""
        # 8 SGs: sg_0 is small bright culprit (A=0.10, C=0.12 -> diff=+0.02);
        # sg_1..7 are huge dark cloth (orig A=C=0.05/7 each, grey A=C=0.40/7 each).
        items = [f"sg_{i}" for i in range(8)]

        def sim(restored):
            rset = set(restored)
            cy = 0.12 if "sg_0" in rset else 0.10
            ar = 0.10
            for s in items[1:]:
                if s in rset:
                    cy += 0.05 / 7.0
                    ar += 0.05 / 7.0
                else:
                    cy += 0.40 / 7.0
                    ar += 0.40 / 7.0
            ratio = cy / ar
            return _metrics("sim", [ratio] * 3, cycles_rgb=[cy] * 3, arnold_rgb=[ar] * 3)

        ref_lo = sim([])
        ref_hi = sim(items)
        # Verify the dilution trap actually exists: left half ratio_frac is ~0.39 (< 0.5)!
        left_res = sim(items[:4])
        r_frac = triage.projection_fraction(triage.ratio_vector(left_res), triage.ratio_vector(ref_lo), triage.ratio_vector(ref_hi))
        self.assertLess(r_frac, 0.5)

        winner, _res, _hist = triage.bisect_items(items, lambda sub, lbl: sim(sub), ref_lo=ref_lo, ref_hi=ref_hi, use_diff=True)
        self.assertEqual(winner, "sg_0")

    def test_multiple_contributors_picks_dominant(self):
        # sg_2 contributes +0.12, sg_5 contributes +0.06, total +0.18.
        items = [f"sg_{i}" for i in range(8)]
        contrib = {"sg_2": 0.12, "sg_5": 0.06}

        def evaluate(subset, label):
            delta = sum(contrib.get(s, 0.0) for s in subset)
            val = 1.0 + delta
            return _metrics(label, [val] * 3, cycles_rgb=[0.5 * val] * 3, arnold_rgb=[0.5] * 3)

        ref_lo = evaluate([], "grey")
        ref_hi = evaluate(items, "orig")
        winner, _res, _hist = triage.bisect_items(items, evaluate, ref_lo=ref_lo, ref_hi=ref_hi, use_diff=True)
        self.assertEqual(winner, "sg_2")

    def test_opposite_sign_and_darker_than_arnold(self):
        # Cycles darker than Arnold (-0.20 on attr_5, +0.04 on attr_1 -> net -0.16).
        items = [f"attr_{i}" for i in range(8)]
        contrib = {"attr_1": +0.04, "attr_5": -0.20}

        def evaluate(reset_subset, label):
            remaining = sum(v for k, v in contrib.items() if k not in reset_subset)
            val = 1.0 + remaining
            return _metrics(label, [val] * 3)

        ref_lo = evaluate([], "orig")        # 0.84
        ref_hi = evaluate(items, "all_reset")  # 1.00
        winner, _res, _hist = triage.bisect_items(items, evaluate, ref_lo=ref_lo, ref_hi=ref_hi, use_diff=False)
        self.assertEqual(winner, "attr_5")

    def test_color_tint_offset_isolated(self):
        # R is +30%, G is -30%, B is 0% (scalar mean == 1.00!).
        items = [f"attr_{i}" for i in range(6)]

        def evaluate(reset_subset, label):
            if "attr_4" in reset_subset:
                return _metrics(label, [1.0, 1.0, 1.0])
            return _metrics(label, [1.3, 0.7, 1.0])

        winner, _res, _hist = triage.bisect_items(
            items,
            evaluate,
            ref_lo=evaluate([], "orig"),
            ref_hi=evaluate(items, "reset"),
            use_diff=False,
        )
        self.assertEqual(winner, "attr_4")


class MayaSceneHelpersTests(unittest.TestCase):
    def test_discover_visible_lights_filters_portals_hidden_and_plain_ambient(self):
        cmds = FakeMayaCmds()
        raw = [
            {"kind": "aiAreaLight", "shape": "|key|keyShape", "transform": "|key", "visible": True, "attrs": {}},
            {"kind": "aiSkyDomeLight", "shape": "|dome|domeShape", "transform": "|dome", "visible": False, "attrs": {}},
            {"kind": "aiLightPortal", "shape": "|portal|portalShape", "transform": "|portal", "visible": True, "attrs": {}},
            {"kind": "ambientLight", "shape": "|amb|ambShape", "transform": "|amb", "visible": True, "attrs": {}},
            {"kind": "ambientLight", "shape": "|hdri|hdriShape", "transform": "|hdri", "visible": True, "attrs": {"texture": "sky.exr"}},
        ]
        mesh_lights = [{"name": "meshKey", "kind": "aiMeshLight", "shape": "|meshKey|meshKeyShape", "transform": "|meshKey"}]
        lights = triage.discover_visible_lights(
            cmds,
            rendered_lights_fn=lambda _c: raw,
            is_silica_dome_fn=lambda k, a: k == "ambientLight" and bool(a.get("texture")),
            mesh_lights_fn=lambda _c: mesh_lights,
        )
        self.assertEqual([item["name"] for item in lights], ["hdri", "key", "meshKey"])

    def test_isolate_light_unlocks_disconnects_and_protects_ancestors_and_meshes(self):
        cmds = FakeMayaCmds()
        # |rigKey is an ancestor of |rigKey|childRim AND has locked/animated visibility.
        # |meshParent has both a light shape and a mesh shape child.
        # |fill is a normal standalone light transform.
        for node, ntype in (
            ("|rigKey", "transform"),
            ("|rigKey|rigKeyShape", "aiAreaLight"),
            ("|rigKey|childRim", "transform"),
            ("|rigKey|childRim|childRimShape", "spotLight"),
            ("|meshParent", "transform"),
            ("|meshParent|meshLightShape", "pointLight"),
            ("|meshParent|bodyMeshShape", "mesh"),
            ("|fill", "transform"),
            ("|fill|fillShape", "areaLight"),
        ):
            cmds.add_node(node, ntype)
            cmds.add_attr(node, "visibility", True, True, attr_type="bool")

        cmds.descendants["|meshParent"] = ["|meshParent|meshLightShape", "|meshParent|bodyMeshShape"]
        cmds.attrs[("|fill", "visibility")]["locked"] = True
        cmds.connect("animCurve1.output", "|fill.visibility")

        lights = [
            {"name": "rigKey", "kind": "aiAreaLight", "shape": "|rigKey|rigKeyShape", "transform": "|rigKey"},
            {"name": "childRim", "kind": "spotLight", "shape": "|rigKey|childRim|childRimShape", "transform": "|rigKey|childRim"},
            {"name": "meshParent", "kind": "pointLight", "shape": "|meshParent|meshLightShape", "transform": "|meshParent"},
            {"name": "fill", "kind": "areaLight", "shape": "|fill|fillShape", "transform": "|fill"},
        ]

        hidden = triage.isolate_light(cmds, lights, lights[1])  # keep childRim
        # rigKey is ancestor of childRim -> hide shape, NOT transform!
        self.assertIn("|rigKey|rigKeyShape", hidden)
        self.assertNotIn("|rigKey", hidden)
        self.assertTrue(cmds.getAttr("|rigKey.visibility"))
        self.assertFalse(cmds.getAttr("|rigKey|rigKeyShape.visibility"))
        # meshParent owns a mesh -> hide light shape, NOT transform!
        self.assertIn("|meshParent|meshLightShape", hidden)
        self.assertTrue(cmds.getAttr("|meshParent.visibility"))
        # fill is normal -> hide transform (after unlocking & disconnecting)!
        self.assertIn("|fill", hidden)
        self.assertFalse(cmds.getAttr("|fill.visibility"))
        self.assertEqual(cmds.listConnections("|fill.visibility", source=True, destination=False, plugs=True), [])

    def test_material_discovery_and_grey_replacement(self):
        cmds = FakeMayaCmds()
        cmds.add_node("skinMat", "aiStandardSurface")
        cmds.add_node("armorMat", "aiStandardSurface")
        cmds.add_node("volMat", "aiStandardVolume")
        cmds.add_node("skinSG", "shadingEngine", members=["pSphere1"])
        cmds.add_node("armorSG", "shadingEngine", members=["pCube1"])
        cmds.add_node("emptySG", "shadingEngine", members=[])
        cmds.add_node("volSG", "shadingEngine", members=["aiVolume1"])

        for sg in ("skinSG", "armorSG", "emptySG", "volSG"):
            cmds.add_attr(sg, "surfaceShader", None, None, attr_type="message")
            cmds.add_attr(sg, "aiSurfaceShader", None, None, attr_type="message")
        cmds.connect("skinMat.outColor", "skinSG.surfaceShader")
        cmds.connect("armorMat.outColor", "armorSG.surfaceShader")
        cmds.connect("armorMat.outColor", "armorSG.aiSurfaceShader")

        sgs = triage.discover_surface_shading_groups(cmds)
        self.assertEqual([g["sg"] for g in sgs], ["armorSG", "skinSG"])

        replaced = triage.apply_material_subset(cmds, sgs, keep_original_sgs={"skinSG"})
        self.assertEqual(replaced, ["armorSG"])
        # skinSG untouched
        self.assertEqual(cmds.connections["skinSG.surfaceShader"], ["skinMat.outColor"])
        # armorSG replaced with a grey lambert and aiSurfaceShader disconnected
        new_src = cmds.connections["armorSG.surfaceShader"][0]
        new_shader = new_src.split(".")[0]
        self.assertEqual(cmds.nodeType(new_shader), "lambert")
        self.assertEqual(cmds.getAttr(f"{new_shader}.color"), [(0.5, 0.5, 0.5)])
        self.assertAlmostEqual(cmds.getAttr(f"{new_shader}.diffuse"), 0.8)
        self.assertNotIn("armorSG.aiSurfaceShader", cmds.connections)

    def test_attribute_discovery_and_reset_with_attribute_query(self):
        cmds = FakeMayaCmds()
        cmds.add_node("creatureSkinMat", "aiStandardSurface")
        # Non-default scalar float: diffuseRoughness
        cmds.add_attr("creatureSkinMat", "diffuseRoughness", 0.75, 0.0, attr_type="float", locked=True)
        # Default scalar float: metalness (should NOT appear)
        cmds.add_attr("creatureSkinMat", "metalness", 0.0, 0.0, attr_type="float")
        # Connected compound color: baseColor (children should NOT appear separately)
        cmds.add_attr("creatureSkinMat", "baseColor", (0.8, 0.8, 0.8), (0.8, 0.8, 0.8), attr_type="float3",
                      children=["baseColorR", "baseColorG", "baseColorB"])
        for ch in ("baseColorR", "baseColorG", "baseColorB"):
            cmds.add_attr("creatureSkinMat", ch, 0.8, 0.8, attr_type="float", parent="baseColor")
        cmds.connect("skinFile.outColor", "creatureSkinMat.baseColor")
        # Compound color whose default lives only on children: specularColor
        cmds.add_attr("creatureSkinMat", "specularColor", (0.2, 0.3, 0.4), None, attr_type="float3",
                      children=["specularColorR", "specularColorG", "specularColorB"], parent_has_default=False)
        for ch, val in (("specularColorR", 0.2), ("specularColorG", 0.3), ("specularColorB", 0.4)):
            cmds.add_attr("creatureSkinMat", ch, val, 1.0, attr_type="float", parent="specularColor")
        # Non-default bool & enum
        cmds.add_attr("creatureSkinMat", "thinWalled", True, 0.0, attr_type="bool")
        cmds.add_attr("creatureSkinMat", "subsurfaceType", 2, 1.0, attr_type="enum")
        # Boilerplate and multi attrs (should be skipped)
        cmds.add_attr("creatureSkinMat", "caching", True, 0.0, attr_type="bool")
        cmds.add_attr("creatureSkinMat", "outColor", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), attr_type="float3")
        cmds.add_attr("creatureSkinMat", "aovList", 1.0, 0.0, attr_type="float", multi=True)

        attrs = triage.discover_non_default_attributes(cmds, "creatureSkinMat")
        names = [a["attr"] for a in attrs]
        self.assertEqual(names, ["baseColor", "diffuseRoughness", "specularColor", "subsurfaceType", "thinWalled"])
        by_name = {a["attr"]: a for a in attrs}
        self.assertTrue(by_name["baseColor"]["connected"])
        self.assertEqual(by_name["specularColor"]["default"], [1.0, 1.0, 1.0])
        self.assertEqual(by_name["diffuseRoughness"]["default"], 0.0)

        triage.reset_shader_attributes(cmds, "creatureSkinMat", attrs)
        self.assertAlmostEqual(cmds.getAttr("creatureSkinMat.diffuseRoughness"), 0.0)
        self.assertNotIn("creatureSkinMat.baseColor", cmds.connections)
        self.assertEqual(cmds.getAttr("creatureSkinMat.baseColor"), [(0.8, 0.8, 0.8)])
        self.assertEqual(cmds.getAttr("creatureSkinMat.specularColor"), [(1.0, 1.0, 1.0)])
        self.assertIs(cmds.getAttr("creatureSkinMat.thinWalled"), False)
        self.assertEqual(cmds.getAttr("creatureSkinMat.subsurfaceType"), 1)
        self.assertIsInstance(cmds.getAttr("creatureSkinMat.subsurfaceType"), int)

    def test_save_variant_scene_safety(self):
        cmds = FakeMayaCmds()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scenes = root / "models" / "creature" / "scenes"
            scenes.mkdir(parents=True)
            original = scenes / "creature.mb"
            original.write_bytes(b"ORIGINAL")

            # Refuses overwriting original or saving directly in scenes/
            with self.assertRaises(ValueError):
                triage.save_variant_scene(cmds, original, original)
            with self.assertRaises(ValueError):
                triage.save_variant_scene(cmds, original, scenes / "sibling.mb")

            vdir = triage.make_variant_dir(original)
            self.assertEqual(vdir.parent, scenes / "triage_creature")
            saved = triage.save_variant_scene(cmds, original, vdir / "001_test.mb")
            self.assertTrue(saved.is_file())
            self.assertEqual(cmds.saved_files[-1][1], "mayaBinary")
            self.assertEqual(original.read_bytes(), b"ORIGINAL")

            saved_ma = triage.save_variant_scene(cmds, original, vdir / "002_test.ma")
            self.assertEqual(cmds.saved_files[-1][1], "mayaAscii")
            self.assertTrue(saved_ma.is_file())


class EndToEndTriageSimulationTests(unittest.TestCase):
    def test_creature_diffuse_roughness_pipeline(self):
        """Simulate a creature scene with 4 lights, 12 SGs, 10 attrs where diffuseRoughness causes +15%."""
        lights = [
            {"name": "keyLight", "kind": "aiAreaLight", "shape": "|keyLight|keyLightShape", "transform": "|keyLight"},
            {"name": "fillLight", "kind": "aiSkyDomeLight", "shape": "|fillLight|fillLightShape", "transform": "|fillLight"},
            {"name": "rimLight", "kind": "spotLight", "shape": "|rimLight|rimLightShape", "transform": "|rimLight"},
            {"name": "occludedBounce", "kind": "pointLight", "shape": "|occ|occShape", "transform": "|occ"},
        ]
        sgs = [
            {"sg": f"mat{i:02d}SG", "shader": f"mat{i:02d}Shader", "shader_type": "aiStandardSurface", "member_count": 3}
            for i in range(12)
        ]
        sgs[7] = {"sg": "creatureSkinSG", "shader": "creatureSkinMat", "shader_type": "aiStandardSurface", "member_count": 12}

        shader_attrs = [
            {"attr": "base", "type": "float", "children": [], "default": 1.0, "current": 0.9, "connected": False, "sources": []},
            {"attr": "baseColor", "type": "float3", "children": ["baseColorR", "baseColorG", "baseColorB"], "default": [0.8, 0.8, 0.8], "current": [0.3, 0.25, 0.22], "connected": True, "sources": ["skinTex.outColor"]},
            {"attr": "coat", "type": "float", "children": [], "default": 0.0, "current": 0.15, "connected": False, "sources": []},
            {"attr": "coatRoughness", "type": "float", "children": [], "default": 0.1, "current": 0.35, "connected": False, "sources": []},
            {"attr": "diffuseRoughness", "type": "float", "children": [], "default": 0.0, "current": 0.75, "connected": False, "sources": []},
            {"attr": "metalness", "type": "float", "children": [], "default": 0.0, "current": 0.05, "connected": False, "sources": []},
            {"attr": "normalCamera", "type": "float3", "children": ["normalCameraX", "normalCameraY", "normalCameraZ"], "default": [0.0, 0.0, 0.0], "current": [0.0, 0.0, 0.0], "connected": True, "sources": ["normalMap.outValue"]},
            {"attr": "specular", "type": "float", "children": [], "default": 1.0, "current": 0.6, "connected": False, "sources": []},
            {"attr": "specularRoughness", "type": "float", "children": [], "default": 0.2, "current": 0.45, "connected": False, "sources": []},
            {"attr": "subsurface", "type": "float", "children": [], "default": 0.0, "current": 0.1, "connected": False, "sources": []},
        ]

        class FakeCreatureRunner:
            def __init__(self):
                self.runs = []

            def inspect_scene(self):
                return lights, sgs

            def inspect_shader_attributes(self, shader):
                assert shader == "creatureSkinMat"
                return shader_attrs

            def _sim(self, label, active_lights, kept_sgs, reset_attr_names):
                # Physically plausible additive radiance per light and SG.
                # keyLight dominates (+15% offset when creatureSkinSG has diffuseRoughness != 0);
                # fillLight has tiny +2% offset; rimLight matches; occludedBounce is near-black noise.
                ar = 0.0
                cy = 0.0
                bug_active = ("creatureSkinSG" in kept_sgs) and ("diffuseRoughness" not in reset_attr_names)
                if "keyLight" in active_lights:
                    ar += 0.30
                    cy += 0.345 if bug_active else 0.30
                if "fillLight" in active_lights:
                    ar += 0.15
                    cy += 0.153 if bug_active else 0.15
                if "rimLight" in active_lights:
                    ar += 0.05
                    cy += 0.05
                if "occludedBounce" in active_lights and len(active_lights) == 1:
                    ar += 0.0001
                    cy += 0.0004  # noisy 4x ratio, but < 0.1% of baseline!
                ratio = cy / ar if ar > 1e-12 else None
                m = _metrics(label, [ratio, ratio, ratio], cycles_rgb=[cy] * 3, arnold_rgb=[ar] * 3)
                self.runs.append(m)
                return m

            def run_check(self, scene_path, label):
                return self._sim(label, {l["name"] for l in lights}, {g["sg"] for g in sgs}, set())

            def evaluate_variant(self, label, *, lights, keep_light=None, shading_groups=None,
                                 keep_original_sgs=None, reset_shader=None, reset_attrs=None):
                active = {keep_light["name"]} if keep_light else {l["name"] for l in lights}
                kept = set(keep_original_sgs) if keep_original_sgs is not None else {g["sg"] for g in sgs}
                reset_names = {a["attr"] for a in (reset_attrs or [])} if reset_shader == "creatureSkinMat" else set()
                return self._sim(label, active, kept, reset_names)

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            runner = FakeCreatureRunner()
            report = triage.run_triage(
                Path("/assets/models/creature/scenes/creature.mb"),
                out,
                runner,
                variant_dir=Path("/assets/models/creature/scenes/triage_creature/run-test"),
            )
            c = report["conclusion"]
            self.assertEqual(c["status"], "isolated_attribute")
            self.assertEqual(c["light"], "keyLight")
            self.assertEqual(c["shading_group"], "creatureSkinSG")
            self.assertEqual(c["shader"], "creatureSkinMat")
            self.assertEqual(c["attribute"], "diffuseRoughness")
            self.assertAlmostEqual(c["explained_pct"], 100.0)
            self.assertLessEqual(report["run_count"], 20)

            md = (out / "triage.md").read_text(encoding="utf-8")
            self.assertIn("light keyLight, shading group creatureSkinSG (shader creatureSkinMat (aiStandardSurface)), attribute diffuseRoughness explains 100.0 % of the offset", md)
            self.assertIn("All intermediate runs", md)
            saved_json = json.loads((out / "triage.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_json["run_count"], len(runner.runs))

    def test_early_exit_when_light_level_issue_persists_with_grey_lambert(self):
        lights = [
            {"name": "sun", "kind": "directionalLight", "shape": "|sun|sunShape", "transform": "|sun"},
        ]
        sgs = [{"sg": "matSG", "shader": "mat", "shader_type": "aiStandardSurface", "member_count": 1}]

        class LightBugRunner:
            def __init__(self):
                self.runs = []

            def inspect_scene(self):
                return lights, sgs

            def run_check(self, scene_path, label):
                m = _metrics(label, [1.5, 1.5, 1.5], cycles_rgb=[0.75] * 3, arnold_rgb=[0.5] * 3)
                self.runs.append(m)
                return m

            def evaluate_variant(self, label, **kwargs):
                # Grey lambert STILL has 1.5x ratio -> light exposure bug, not material!
                m = _metrics(label, [1.5, 1.5, 1.5], cycles_rgb=[0.6] * 3, arnold_rgb=[0.4] * 3)
                self.runs.append(m)
                return m

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            runner = LightBugRunner()
            report = triage.run_triage(Path("/tmp/s.mb"), out, runner)
            self.assertEqual(report["conclusion"]["status"], "light_or_scene_level")
            # Only baseline + grey_all (single light reused baseline, no material/attr bisection!)
            self.assertEqual(report["run_count"], 2)

    def test_early_exit_when_within_tolerance(self):
        lights = [
            {"name": "key", "kind": "aiAreaLight", "shape": "|key|keyShape", "transform": "|key"},
            {"name": "fill", "kind": "aiAreaLight", "shape": "|fill|fillShape", "transform": "|fill"},
        ]
        sgs = [{"sg": "matSG", "shader": "mat", "shader_type": "aiStandardSurface", "member_count": 1}]

        class CleanRunner:
            def __init__(self):
                self.runs = []

            def inspect_scene(self):
                return lights, sgs

            def run_check(self, scene_path, label):
                m = _metrics(label, [1.002, 1.001, 1.003], cycles_rgb=[0.5] * 3, arnold_rgb=[0.499] * 3)
                self.runs.append(m)
                return m

            def evaluate_variant(self, label, **kwargs):
                m = _metrics(label, [1.003, 1.002, 1.001], cycles_rgb=[0.25] * 3, arnold_rgb=[0.2495] * 3)
                self.runs.append(m)
                return m

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            runner = CleanRunner()
            report = triage.run_triage(Path("/tmp/s.mb"), out, runner, tolerance=0.01)
            self.assertEqual(report["conclusion"]["status"], "within_tolerance")
            # Baseline + 2 lights only.
            self.assertEqual(report["run_count"], 3)

    def test_shader_defaults_when_resetting_all_attrs_leaves_offset(self):
        lights = [{"name": "key", "kind": "aiAreaLight", "shape": "|key|keyShape", "transform": "|key"}]
        sgs = [{"sg": "hairSG", "shader": "hairMat", "shader_type": "aiStandardHair", "member_count": 1}]
        attrs = [{"attr": "melanin", "type": "float", "children": [], "default": 0.5, "current": 0.8, "connected": False, "sources": []}]

        class DefaultBugRunner:
            def __init__(self):
                self.runs = []

            def inspect_scene(self):
                return lights, sgs

            def inspect_shader_attributes(self, shader):
                return attrs

            def run_check(self, scene_path, label):
                m = _metrics(label, [1.25, 1.25, 1.25], cycles_rgb=[0.5] * 3, arnold_rgb=[0.4] * 3)
                self.runs.append(m)
                return m

            def evaluate_variant(self, label, *, keep_original_sgs=None, **kwargs):
                if keep_original_sgs == set():
                    m = _metrics(label, [1.0, 1.0, 1.0], cycles_rgb=[0.4] * 3, arnold_rgb=[0.4] * 3)
                else:
                    # Resetting melanin didn't change the 1.25 ratio.
                    m = _metrics(label, [1.25, 1.25, 1.25], cycles_rgb=[0.5] * 3, arnold_rgb=[0.4] * 3)
                self.runs.append(m)
                return m

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            runner = DefaultBugRunner()
            report = triage.run_triage(Path("/tmp/s.mb"), out, runner)
            self.assertEqual(report["conclusion"]["status"], "shader_defaults")
            # Baseline (reused for 1 light) + grey_all + attr_all_reset = 3 runs.
            self.assertEqual(report["run_count"], 3)


if __name__ == "__main__":
    unittest.main()
