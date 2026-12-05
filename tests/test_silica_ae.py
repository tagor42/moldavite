"""Unit tests for silica_ae.py Attribute Editor template registration and new/replace reuse."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))

import silica_ae


class _FakeAECmds:
    def __init__(self, nodes: dict[str, tuple[str, dict]]):
        self.nodes = {name: (ntype, dict(attrs)) for name, (ntype, attrs) in nodes.items()}
        self.editor_calls: list[tuple[tuple, dict]] = []
        self.ui_template_stack: list[str] = []
        self.layouts: dict[str, dict] = {}
        self.controls: dict[str, dict] = {}
        self.buttons: list[dict] = []
        self._counter = 0

    def objExists(self, name: str) -> bool:
        return name in self.nodes

    def nodeType(self, name: str) -> str:
        return self.nodes[name][0]

    def attributeQuery(self, attr: str, *, node: str, exists: bool = False, **_):
        return attr in self.nodes[node][1] if exists else None

    def addAttr(self, node: str, *, longName: str, defaultValue=None, **_):
        self.nodes[node][1][longName] = defaultValue

    def setAttr(self, plug: str, value, **_):
        node, _, attr = plug.partition(".")
        self.nodes[node][1][attr] = value

    def listConnections(self, *args, **kwargs):
        return []

    def editorTemplate(self, *args, **kwargs):
        self.editor_calls.append((args, kwargs))

    def setUITemplate(self, name: str = "", *, pushTemplate: bool = False, popTemplate: bool = False):
        if pushTemplate:
            self.ui_template_stack.append(name)
        elif popTemplate:
            self.ui_template_stack.pop()

    def columnLayout(self, name: str = "", *, edit: bool = False, exists: bool = False, **kwargs):
        if exists:
            return name in self.layouts
        if edit:
            self.layouts[name].update(kwargs)
            return name
        self._counter += 1
        cid = name or f"col_{self._counter}"
        self.layouts[cid] = dict(kwargs)
        return cid

    def attrControlGrp(self, name: str = "", *, edit: bool = False, exists: bool = False, **kwargs):
        if exists:
            return name in self.controls
        if edit:
            self.controls[name].update(kwargs)
            return name
        self._counter += 1
        cid = name or f"ctrl_{self._counter}"
        self.controls[cid] = {"kind": "ctrl", **kwargs}
        return cid

    def attrFieldSliderGrp(self, name: str = "", *, edit: bool = False, exists: bool = False, **kwargs):
        if exists:
            return name in self.controls
        if edit:
            self.controls[name].update(kwargs)
            return name
        self._counter += 1
        cid = name or f"slider_{self._counter}"
        self.controls[cid] = {"kind": "slider", **kwargs}
        return cid

    def button(self, **kwargs):
        self.buttons.append(dict(kwargs))
        self._counter += 1
        return f"btn_{self._counter}"

    def setParent(self, *args, query: bool = False):
        return "parent_layout" if query else None


class SilicaAETest(unittest.TestCase):
    def setUp(self):
        silica_ae._AE_STATE.clear()

    def test_build_ae_section_uses_only_editor_template_call_custom(self):
        fake = _FakeAECmds({"spot1": ("spotLight", {})})
        fake_maya = types.SimpleNamespace(cmds=fake)
        with mock.patch.dict(sys.modules, {"maya": fake_maya, "maya.cmds": fake}):
            silica_ae._build_ae_section("spot1")

        # Must only issue editorTemplate calls (no direct frameLayout/columnLayout inside AETemplateCustomContent).
        self.assertEqual(fake.layouts, {})
        self.assertEqual(fake.controls, {})
        self.assertEqual(len(fake.editor_calls), 3)
        self.assertEqual(fake.editor_calls[0][1], {"beginLayout": "Moldavite", "collapse": False})
        self.assertEqual(fake.editor_calls[1][0], ("message",))
        self.assertEqual(
            fake.editor_calls[1][1]["callCustom"],
            [silica_ae._ae_custom_new, silica_ae._ae_custom_replace],
        )
        self.assertEqual(fake.editor_calls[2][1], {"endLayout": True})

    def test_call_custom_new_and_replace_reuses_controls_without_fixed_heights(self):
        fake = _FakeAECmds({
            "spot1": ("spotLight", {}),
            "spot2": ("spotLight", {}),
        })
        fake_maya = types.SimpleNamespace(cmds=fake)
        with mock.patch.dict(sys.modules, {"maya": fake_maya, "maya.cmds": fake}):
            silica_ae._ae_custom_new("spot1.message")
            self.assertEqual(fake.ui_template_stack, [])
            self.assertEqual(len(fake.layouts), 1)
            self.assertEqual(len(fake.controls), 2)
            self.assertEqual(len(fake.buttons), 1)
            self.assertNotIn("height", fake.buttons[0])
            self.assertEqual(
                {c["attribute"] for c in fake.controls.values()},
                {"spot1.silicaLightGroup", "spot1.silicaIesProfile"},
            )

            # Switching to spot2 must rebind the existing controls instead of creating new ones.
            silica_ae._ae_custom_replace("spot2.message")
            self.assertEqual(len(fake.layouts), 1)
            self.assertEqual(len(fake.controls), 2)
            self.assertEqual(
                {c["attribute"] for c in fake.controls.values()},
                {"spot2.silicaLightGroup", "spot2.silicaIesProfile"},
            )

    def test_transform_vdb_visibility_toggles_across_replace(self):
        fake = _FakeAECmds({
            "plainGrp": ("transform", {}),
            "vdbLoc": ("transform", {"silicaVdbFile": "/tmp/a.vdb", "silicaVdbDensity": 1.5}),
        })
        fake_maya = types.SimpleNamespace(cmds=fake)
        with mock.patch.dict(sys.modules, {"maya": fake_maya, "maya.cmds": fake}):
            silica_ae._ae_custom_new("plainGrp.message")
            col = silica_ae._AE_STATE["transform"]["layout"]
            self.assertFalse(fake.layouts[col]["visible"])
            self.assertFalse(fake.layouts[col]["manage"])

            silica_ae._ae_custom_replace("vdbLoc.message")
            self.assertTrue(fake.layouts[col]["visible"])
            self.assertTrue(fake.layouts[col]["manage"])
            self.assertEqual(
                {c["attribute"] for c in fake.controls.values()},
                {"vdbLoc.silicaVdbFile", "vdbLoc.silicaVdbDensity"},
            )

            silica_ae._ae_custom_replace("plainGrp.message")
            self.assertFalse(fake.layouts[col]["visible"])


if __name__ == "__main__":
    unittest.main()
