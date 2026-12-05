"""Preset aliases and Maya's scalar and compound setAttr calls, without Maya."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
import silica_library as library


class PresetWriterTest(unittest.TestCase):
    def setUp(self):
        self.types = {
            "Open.specularRoughnessAnisotropy": "float", "Open.subsurfaceRadiusScale": "float3",
            "Open.baseColor": "double3", "Standard.specularAnisotropy": "float",
            "Standard.subsurfaceScale": "float", "Standard.base": "float", "Standard.specular": "float",
        }
        self.cmds = types.SimpleNamespace(
            attributeQuery=lambda attr, node, exists: f"{node}.{attr}" in self.types,
            getAttr=mock.Mock(side_effect=lambda plug, type: self.types[plug]), setAttr=mock.Mock(),
        )
        patcher = mock.patch.dict(sys.modules, {"maya": types.SimpleNamespace(cmds=self.cmds)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_resolves_aliases_and_reports_absent_keys(self):
        for shader, key, expected in (
            ("Open", "specularRoughnessAnisotropy", "specularRoughnessAnisotropy"),
            ("Standard", "specularRoughnessAnisotropy", "specularAnisotropy"),
            ("Open", "subsurfaceRadiusScale", "subsurfaceRadiusScale"),
            ("Standard", "subsurfaceRadiusScale", "subsurfaceScale"),
            ("Standard", "baseWeight", "base"), ("Standard", "specularWeight", "specular"),
            ("Open", "baseColor", "baseColor"), ("Standard", "someUnknownKey", None),
        ):
            with self.subTest(shader=shader, key=key):
                self.assertEqual(library.resolve_shader_attr(self.cmds, shader, key), expected)

    def test_sets_preset_values_according_to_maya_attribute_type(self):
        for shader in ("Open", "Standard"):
            for key, preset in (("specularRoughnessAnisotropy", "brushed_aluminum"),
                                ("subsurfaceRadiusScale", "realistic_skin_sss")):
                library._set_shader_attr(shader, key, library.MATERIAL_PRESETS[preset]["attrs"][key])
        library._set_shader_attr("Open", "subsurfaceRadiusScale", 0.4)
        library._set_shader_attr("Open", "baseColor", (0.1, 0.2, 0.3))
        library._set_shader_attr("Open", "someUnknownKey", 1.0)
        self.assertEqual(self.cmds.setAttr.call_args_list, [
            mock.call("Open.specularRoughnessAnisotropy", 0.45),
            mock.call("Open.subsurfaceRadiusScale", 0.8, 0.8, 0.8, type="float3"),
            mock.call("Standard.specularAnisotropy", 0.45), mock.call("Standard.subsurfaceScale", 0.8),
            mock.call("Open.subsurfaceRadiusScale", 0.4, 0.4, 0.4, type="float3"),
            mock.call("Open.baseColor", 0.1, 0.2, 0.3, type="double3"),
        ])


if __name__ == "__main__":
    unittest.main()
