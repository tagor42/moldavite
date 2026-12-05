"""Test sidecar discovery, confirmation and Trash without Maya or OIIO."""

from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
import silica_texture_cleanup as cleanup

SIGNED = b"Software\0maketx --oiio -o /project/sourceimages/.silica-tx-temp/image.tx"


class TextureCleanupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.sources = self.root / "textures [set]"
        self.sources.mkdir()
        self.trash = self.root / ".Trash"

    def file(self, name, contents=b"source image"):
        path = self.sources / name
        path.write_bytes(contents)
        return path

    def test_find_only_signed_sidecars_for_the_given_stems(self):
        source = self.file("paint.png")
        signed = self.file("paint.tx", SIGNED)
        foreign_src = self.file("metal.png")
        self.file("metal.tx", b"Software\0maketx -o arnold/metal.tx")
        self.file("unrelated.tx", SIGNED)
        linked_src = self.file("linked.png")
        linked_src.with_suffix(".tx").symlink_to(signed)
        self.assertEqual(cleanup.find_silica_tx([source, source, foreign_src, linked_src]), [signed])
        self.assertEqual(cleanup.find_silica_tx([source, signed]), [])

    def test_udim_sidecars_include_signature_split_across_scan_chunks(self):
        self.file("cloth.1001.tif")
        self.file("cloth.1002.tif")
        first = self.file("cloth.1001.tx", b"x" * (1024 * 1024 - 4) + SIGNED[SIGNED.index(b".silica-tx-"):])
        self.file("cloth.1002.tx", b"no Moldavite signature")
        self.file("cloth.1003.exr.tx", SIGNED)
        self.assertEqual(cleanup.find_silica_tx([self.sources / "cloth.<UDIM>.tif"]), [first])
        self.assertEqual(cleanup.find_silica_tx([self.sources / "cloth.<UDIM>.tif",
                                                self.sources / "cloth.<UDIM>.tx"]), [])

    def test_trash_uses_unique_names_and_checks_signatures_again(self):
        signed = self.file("paint.tx", SIGNED)
        foreign = self.file("metal.tx", b"Arnold tx")
        self.trash.mkdir()
        occupied = self.trash / signed.name
        occupied.write_bytes(b"existing")
        with mock.patch.object(Path, "home", return_value=self.root):
            moved = cleanup.trash_files([signed, foreign])
        destination = self.trash / "paint (1).tx"
        self.assertEqual(moved, {signed: destination})
        self.assertFalse(signed.exists())
        self.assertEqual(destination.read_bytes(), SIGNED)
        self.assertEqual(occupied.read_bytes(), b"existing")
        self.assertEqual(foreign.read_bytes(), b"Arnold tx")

    def test_scene_dialog_previews_tiles_and_requires_confirmation(self):
        self.file("paint.1001.png")
        sidecar = self.file("paint.1001.tx", SIGNED)
        cmds = mock.Mock()
        cmds.ls.return_value = ["Paint"]
        cmds.getAttr.side_effect = {"Paint.fileTextureName": "textures [set]/paint.1001.png",
                                    "Paint.uvTilingMode": 3}.__getitem__
        cmds.workspace.side_effect = lambda expandName: str(self.root / expandName)
        with mock.patch.dict(sys.modules, maya=types.SimpleNamespace(cmds=cmds)), \
                mock.patch.object(Path, "home", return_value=self.root):
            for choice in ("Cancel", None):
                cmds.confirmDialog.return_value = choice
                self.assertEqual(cleanup.show_cleanup(cmds), {})
                self.assertTrue(sidecar.is_file())
                self.assertFalse(self.trash.exists())
            dialog = cmds.confirmDialog.call_args.kwargs
            self.assertIn(f"1 Moldavite .tx file(s) ({len(SIGNED)} bytes)", dialog["message"])
            self.assertIn(str(self.sources), dialog["message"])
            self.assertEqual(dialog["defaultButton"], "Cancel")
            cmds.confirmDialog.return_value = "Move to Trash"
            self.assertEqual(cleanup.show_cleanup(cmds), {sidecar: self.trash / sidecar.name})
        self.assertFalse(sidecar.exists())


if __name__ == "__main__":
    unittest.main()
