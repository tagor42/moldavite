"""Exercise Cycles diagnostics with the real resolvers and a small mocked Maya graph."""

from __future__ import annotations

import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))

import cycles_materials as cm


class Graph:
    def __init__(self):
        self.nodes = {}
        self.attrs = {}
        self.edges = {}
        self.parents = {}
        self.children = {}
        self.defaults = {}
        self.members = {}
        self.bakes = set()
        self.parent_queries_include_children = False

    def add(self, name, kind, **attrs):
        if kind == "openPBRSurface":
            colors = {*cm.COLORS, "baseColor", "subsurfaceRadiusScale", "emissionColor",
                      "transmissionColor", "subsurfaceColor"}
            attrs = {**dict.fromkeys(cm.OPENPBR_TEXTURED | dict.fromkeys(cm._OPENPBR_CONSTANTS), 0.5),
                     **dict.fromkeys(colors, (0.5, 0.5, 0.5)), "subsurfaceWeight": 0.0, **attrs}
        elif kind in ("standardSurface", "aiStandardSurface"):
            colors = {*cm.STANDARD_COLORS, "baseColor", "transmissionColor", "subsurfaceColor", "opacity"}
            attrs = {**dict.fromkeys(cm.STANDARD_TEXTURED | dict.fromkeys(cm._STANDARD_CONSTANTS), 0.5),
                     **dict.fromkeys(colors, (0.5, 0.5, 0.5)), "subsurface": 0.0, **attrs}
        elif kind in cm._LEGACY_TYPES:
            attrs = {**cm.LEGACY_DEFAULTS[kind], "incandescence": (0, 0, 0), **attrs}
        elif kind == "file":
            attrs = {"outColor": (0., 0., 0.), **attrs}
        self.nodes[name] = kind
        self.attrs.update({f"{name}.{attr}": value for attr, value in attrs.items()})
        return name

    def file(self, name="Image", **attrs):
        return self.add(name, "file", **{"fileTextureName": f"/maps/{name}.exr", "colorSpace": "Raw", **attrs})

    def wire(self, source, dest, *, parent=None):
        self.edges[dest] = source
        if parent:
            node, _, attr = dest.partition(".")
            self.parents[node, attr.rsplit(".", 1)[-1]] = parent

    def assigned(self, shader, sg=None):
        sg = self.add(sg or f"{shader}SG", "shadingEngine")
        self.members[sg] = [f"|{shader}Mesh"]
        self.wire(f"{shader}.outColor", f"{sg}.surfaceShader")
        return sg

    def nodeType(self, node):
        return self.nodes[node]

    def objExists(self, name):
        return name in self.nodes or name in self.attrs or name in self.edges

    def attributeQuery(self, attr, *, node, exists=False, listParent=False, listDefault=False, listChildren=False):
        if listParent:
            parent = self.parents.get((node, attr))
            return [parent] if parent else None
        if listDefault:
            return self.defaults.get((node, attr))
        if listChildren:
            if isinstance(self.attrs.get(f"{node}.{attr}"), tuple):
                return self.children.get((node, attr), [f"{attr}{c}" for c in "RGB"])
            return None
        return self.objExists(f"{node}.{attr}")

    def getAttr(self, plug, multiIndices=False, type=False):
        if type:
            return "float3" if isinstance(self.attrs.get(plug), tuple) else "float"
        result = self.attrs[plug]
        return [result] if isinstance(result, tuple) else result

    def listConnections(self, plug, *, plugs=False, connections=False, type=None, **kwargs):
        def matches(dst):
            if "." not in plug:
                return dst.startswith(f"{plug}.")
            return dst == plug or (self.parent_queries_include_children and cm._parent_plug(self, dst) == plug)

        result = []
        for dst, src in self.edges.items():
            if not matches(dst) or (type and self.nodes[src.split(".", 1)[0]] != type):
                continue
            if connections:
                result.append(dst)
            result.append(src if plugs else src.split(".", 1)[0])
        return result

    def ls(self, node=None, type=None, **kwargs):
        return [n for n in self.nodes if self.nodes[n] == type] if type else [node]

    def sets(self, sg, query=True):
        return self.members.get(sg, [])


@contextmanager
def load_resolver(graph, module="cycles_textures"):
    maya = types.ModuleType("maya")
    maya.cmds = graph
    maya_api = types.ModuleType("maya.api")
    maya_api.OpenMaya = types.ModuleType("maya.api.OpenMaya")
    spec = importlib.util.spec_from_file_location(module, PROJECT / "maya_scripts" / f"{module}.py")
    resolver = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"maya": maya, "maya.api": maya_api, module: resolver}):
        spec.loader.exec_module(resolver)
        yield resolver


@contextmanager
def fake_resolver(graph):
    with load_resolver(graph) as resolver:
        resolver._resolve_source = lambda node, raw: raw if raw and "/missing/" not in raw else None
        resolver._bake_procedural_plug = lambda plug, tag: f"/bakes/{plug}.png" if plug in graph.bakes else None
        resolver._height_to_normal = mock.Mock(return_value=None)
        resolver.pipeline = mock.Mock()
        resolver.pipeline.composite_masked_png.return_value = None
        yield resolver


class TextureResolverTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        self.resolver = self.enterContext(load_resolver(self.graph))
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.sources = self.root / "user [textures]"
        self.sources.mkdir()
        self.cache = self.root / "cache"
        self.enterContext(mock.patch.dict("os.environ", {"SILICA_TEXTURE_CACHE_DIR": str(self.cache)}))
        self.filtered = self.resolver.filtered_cache
        self.lease = self.enterContext(self.filtered.TextureLease())
        self.enterContext(mock.patch.object(self.filtered, "_SESSION_LEASE", self.lease))
        self.enterContext(mock.patch.object(self.filtered, "_LAST_PRUNE", {}))

    def fake_conversion(self):
        self.enterContext(mock.patch.object(self.resolver.pipeline, "find_tool", return_value="oiiotool"))

        def convert(_tool, _source, staged, *_settings):
            staged.write_bytes(b"converted")
            return True

        return self.enterContext(mock.patch.object(self.resolver, "_convert_filtered_copy", side_effect=convert))

    def test_filtered_conversions_are_byte_identical_across_staging_paths(self):
        tools = (Path.home() / "silica-build/cycles/install-maya/bin/oiiotool",
                 Path("/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"))
        tools = [str(tool) for tool in tools if os.access(tool, os.X_OK)]
        if not tools:
            tools = [tool for tool in (self.resolver.pipeline.find_tool("oiiotool"),) if tool]
        if not tools:
            self.skipTest("oiiotool unavailable")
        source = self.resolver.pipeline.write_png8(self.sources / "rgba.png", bytes((77, 128, 179, 128)),
                                                   1, 1, alpha=True)
        with tempfile.TemporaryDirectory(dir=self.root) as first, tempfile.TemporaryDirectory(dir=self.root) as second:
            def convert(directory):
                copies = {}
                for index, tool in enumerate(tools):
                    for suffix, gamma in (("tif", None), ("exr", 2.2)):
                        with self.subTest(tool=tool, suffix=suffix):
                            output = Path(directory) / f"{index}.{suffix}"
                            self.assertTrue(self.resolver._convert_filtered_copy(tool, str(source), output, True, gamma))
                            copies[tool, suffix] = output.read_bytes()
                return copies

            before = convert(first)
            time.sleep(1.05)  # Also catch a wall-clock DateTime tag.
            after = convert(second)
            for key in before:
                with self.subTest(tool=key[0], suffix=key[1]):
                    self.assertEqual(before[key], after[key])

    def source(self, filename, contents=b"source image"):
        path = self.sources / filename
        path.write_bytes(contents)
        return str(path)

    def test_source_alpha_association_follows_format_and_tiff_tags(self):
        straight = self.resolver._has_straight_alpha
        self.assertTrue(straight(self.source("straight.PNG")))
        self.assertTrue(straight(self.source("straight.PSD")))
        self.assertTrue(straight(self.source("legacy.tga", bytes(30))))
        self.assertFalse(straight(self.source("associated.exr")))
        for endian, order in (("<", b"II"), (">", b"MM")):
            for sample in (1, 2):
                with self.subTest(order=order, sample=sample):
                    header = order + struct.pack(endian + "HI", 42, 8)
                    entry = struct.pack(endian + "HHHIH2xI", 1, 338, 3, 1, sample, 0)
                    self.assertEqual(straight(self.source("paint.TIFF", header + entry)), sample == 2)
        big_tiff = b"II" + struct.pack("<HHHQQHHQH6xQ", 43, 8, 0, 16, 1, 338, 3, 1, 2, 0)
        self.source("tiles.1001.tx", big_tiff)
        self.assertTrue(straight(str(self.sources / "tiles.<UDIM>.tx")))

    def test_tga_extension_marks_associated_alpha(self):
        header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28)
        pixels = b"\x28\x18\x08\0"
        footer = struct.pack("<II18s", len(header + pixels), 0, b"TRUEVISION-XFILE.\0")
        for alpha_type, expected in ((0, "ignore"), (2, "ignore"), (3, "straight"), (4, "associated")):
            with self.subTest(alpha_type=alpha_type):
                extension = struct.pack("<H", 495) + bytes(492) + bytes((alpha_type,))
                tga = header + pixels + extension + footer
                self.assertEqual(self.resolver._tga_alpha(self.source(f"image{alpha_type}.tga", tga)), expected)

    def test_tga_zero_alpha_probe_checks_pixel_packets(self):
        r = self.resolver
        for kind, bits, prefix, pixel in ((2, 32, b"", b"\x44\x24\x14"),
                                          (3, 16, b"", b"\x44"),
                                          (10, 32, b"\x81", b"\x44\x24\x14"),
                                          (11, 16, b"\x01", b"\x44")):
            for alpha in (0, 1):
                with self.subTest(kind=kind, alpha=alpha):
                    header = struct.pack("<BBBHHBHHHHBB", 3, 0, kind, 0, 0, 0, 0, 0, 2, 1, bits, 0x28)
                    second = (pixel + bytes((alpha,))) if kind != 10 else b""
                    tga = header + b"ID!" + prefix + pixel + bytes((alpha if kind == 10 else 0,)) + second
                    path = self.source(f"image_{kind}_{alpha}.tga", tga)
                    self.assertEqual(r._tga_alpha(path), "straight" if alpha else "ignore")
        short_header = struct.pack("<BBBHHBHHHHBB", 0, 0, 2, 0, 0, 0, 0, 0, 1, 1, 32, 0x28)
        self.assertEqual(r._tga_alpha(self.source("short.tga", short_header + b"\x11\x22\x33\0")), "ignore")

    def test_alpha_header_cache_reuses_reads_and_invalidates_on_mtime(self):
        footer = struct.pack("<II18s", 18, 0, b"TRUEVISION-XFILE.\0")
        prefix = bytes(18 + 494)
        path = Path(self.source("paint.1001.tga", prefix + b"\x03" + footer))
        template = str(path).replace("1001", "<UDIM>")
        r = self.resolver
        with mock.patch.object(r, "_tga_alpha_mode", wraps=r._tga_alpha_mode) as probe:
            self.assertTrue(r._has_straight_alpha(template))
            self.assertTrue(r._has_straight_alpha(str(path)))
            probe.assert_called_once()
            st = path.stat()
            path.write_bytes(prefix + b"\x04" + footer)
            os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
            self.assertFalse(r._has_straight_alpha(template))
            self.assertFalse(r._has_straight_alpha(str(path)))
            self.assertEqual(probe.call_count, 2)

    def test_gamma_preparation_reuses_each_unchanged_tile(self):
        sources = [Path(self.source(f"gamma.{tile}.png")) for tile in (1001, 1002)]
        template = str(self.sources / "gamma.<UDIM>.png")

        def convert(command, *, capture_output):
            self.assertIn("--no-autopremult", command)
            self.assertIn("2.2,2.2,2.2,1", command)
            self.assertEqual("--premult" in command, command[2] == str(sources[1]))
            Path(command[-1]).write_bytes(b"decoded image")
            return subprocess.CompletedProcess(command, 0)

        r = self.resolver
        with mock.patch.object(r.pipeline, "find_tool", return_value="/fake/oiiotool"), \
                mock.patch.object(r.subprocess, "run", side_effect=convert) as run:
            prepared = r._prepare_gamma(template, (1001, 1002), 2.2, (1002,))
            self.assertIn("<UDIM>", prepared)
            self.assertEqual(run.call_count, 2)
            self.assertEqual(r._prepare_gamma(template, (1001, 1002), 2.2, (1002,)), prepared)
            self.assertEqual(run.call_count, 2)
            for tile in (1001, 1002):
                self.assertTrue(Path(prepared.replace("<UDIM>", str(tile))).is_file())
            sources[0].write_bytes(b"new revision")
            replaced = r._prepare_gamma(template, (1001, 1002), 2.2, (1002,))
            self.assertNotEqual(replaced, prepared)
            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args.args[0][2], str(sources[0]))
            self.assertTrue(os.path.samefile(prepared.replace("<UDIM>", "1002"), replaced.replace("<UDIM>", "1002")))

    def test_idle_source_watch_detects_an_edit_between_translation_and_sync(self):
        import silica_viewport_overrides as viewport

        convert = self.fake_conversion()
        source = self.source("paint.png")
        self.graph.file(fileTextureName=source, fileHasAlpha=True)
        self.graph.add("Surface", "standardSurface")
        self.graph.wire("Image.outColor", "Surface.baseColor")
        with mock.patch.dict(viewport._STATE, {"active": True, "source_revisions": {}, "material_assets": {},
                                             "last_source_check": float("-inf")}), \
                mock.patch.object(viewport, "_schedule") as schedule, \
                mock.patch.object(viewport, "time", types.SimpleNamespace(monotonic=mock.Mock(side_effect=(1., 2.)))):
            for group in ("ColdSG", "WarmSG"):
                material = cm.read_material(self.graph, "Surface")
                self.assertEqual(convert.call_count, 1)  # the second translation used the cached copy
                viewport._watch_material_sources(group, material)
            viewport._check_material_sources()
            schedule.assert_not_called()
            old_graph = cm.read_material(self.graph, "Surface")
            self.assertEqual(convert.call_count, 1)
            Path(source).write_bytes(b"edited after translation")
            viewport._watch_material_sources("BetweenSG", old_graph)
            viewport._check_material_sources()
            schedule.assert_has_calls([mock.call(f"material:{group}")
                                       for group in ("ColdSG", "WarmSG", "BetweenSG")], any_order=True)

    def test_idle_source_watch_detects_a_new_udim_tile(self):
        import silica_viewport_overrides as viewport

        self.fake_conversion()
        self.source("atlas.1001.png")
        self.graph.file(fileTextureName=str(self.sources / "atlas.<UDIM>.png"), fileHasAlpha=True)
        self.graph.add("Surface", "standardSurface")
        self.graph.wire("Image.outColor", "Surface.baseColor")
        material = cm.read_material(self.graph, "Surface")
        with mock.patch.dict(viewport._STATE, {"active": True, "source_revisions": {}, "material_assets": {},
                                             "last_source_check": float("-inf")}), \
                mock.patch.object(viewport, "_schedule") as schedule, \
                mock.patch.object(viewport.time, "monotonic", side_effect=(0., .5, 1.)):
            viewport._watch_material_sources("AtlasSG", material)
            viewport._check_material_sources()
            self.source("atlas.1002.png")
            viewport._check_material_sources()
            schedule.assert_not_called()
            viewport._check_material_sources()
            schedule.assert_called_once_with("material:AtlasSG")

    def test_associated_preparation_premultiplies_only_straight_tiles_and_caches_by_revision(self):
        sources = [Path(self.source(f"assoc.{tile}.png")) for tile in (1001, 1002)]
        template = str(self.sources / "assoc.<UDIM>.png")
        standalone = False  # a single (non-UDIM) image with straight alpha is premultiplied

        def convert(command, *, capture_output, text=False):
            if "--info" in command:  # the source's stored type
                return subprocess.CompletedProcess(command, 0, stdout=f"{command[-1]} :  2 x 2, 4 channel, uint8 png")
            self.assertIn("--no-autopremult", command)
            self.assertEqual("--powc" in command, ".silica-gamma-" in command[-1])  # associated copies keep the encoding
            self.assertEqual("--premult" in command, command[2] == str(sources[1]) or standalone)
            Path(command[-1]).write_bytes(b"associated image")
            return subprocess.CompletedProcess(command, 0)

        r = self.resolver
        with mock.patch.object(r.pipeline, "find_tool", return_value="/fake/oiiotool"), \
                mock.patch.object(r.subprocess, "run", side_effect=convert) as run:
            prepared = r._prepare_associated(template, (1001, 1002), (1002,))
            self.assertIn("associated_", prepared)
            self.assertIn("<UDIM>", prepared)
            self.assertEqual(run.call_count, 4)  # an --info and a conversion per tile
            self.assertEqual(r._prepare_associated(template, (1001, 1002), (1002,)), prepared)
            self.assertEqual(run.call_count, 4)
            for tile in (1001, 1002):
                self.assertTrue(Path(prepared.replace("<UDIM>", str(tile))).is_file())
            self.assertNotEqual(r._prepare_gamma(template, (1001, 1002), 2.2, (1002,)), prepared)
            sources[1].write_bytes(b"new revision")
            self.assertNotEqual(r._prepare_associated(template, (1001, 1002), (1002,)), prepared)
            self.assertEqual(run.call_count, 8)
            single, standalone = str(sources[0]), True
            # The associated copy keeps the source's format in a TIFF. A gamma copy is half-float EXR.
            self.assertTrue(r._prepare_associated(single, (), True).endswith(".tif"))
            command = run.call_args.args[0]
            self.assertEqual(command[command.index("-d") + 1], "uint8")  # the 8-bit source stays 8-bit
            self.assertEqual(command[command.index("--compression") + 1], "zip")
            self.assertTrue(r._prepare_gamma(single, (), 2.2, True).endswith(".exr"))
            self.assertEqual(run.call_args.args[0][run.call_args.args[0].index("-d") + 1], "half")
            self.assertNotIn("<UDIM>", r._prepare_associated(single, (), True))

    def test_type_probe_ignores_types_in_the_file_path(self):
        r = self.resolver
        source = self.source("texture uint8 with spaces.tif")
        for fields, expected in (("half tiff", "half"), ("uint16 tiff", "uint16"), ("unknown tiff", None)):
            with self.subTest(fields=fields), mock.patch.object(r.subprocess, "run") as run:
                run.return_value.stdout = f"{source} : 32 x 64, 4 channel, {fields}\n"
                self.assertEqual(r._image_data_type("oiiotool", source), expected)

    def test_associated_copy_uses_source_bit_depth_when_oiio_probe_fails(self):
        r = self.resolver
        png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sIIB", 13, b"IHDR", 1, 1, 16)
        tiff = b"II" + struct.pack("<HIHHHIH2xI", 42, 8, 1, 258, 3, 1, 8, 0)

        def convert(command, *, capture_output, text=False):
            if text:
                return subprocess.CompletedProcess(command, 1, stdout="")
            Path(command[-1]).write_bytes(b"converted")
            return subprocess.CompletedProcess(command, 0)

        with mock.patch.object(r.pipeline, "find_tool", return_value="oiiotool"), \
                mock.patch.object(r.subprocess, "run", side_effect=convert) as run:
            for source, dtype in (("paint.tga", "uint8"), ("paint.png", "uint16"),
                                  ("paint.tif", "uint8"), ("paint.exr", "half")):
                with self.subTest(source=source):
                    contents = {".tif": tiff, ".png": png}.get(Path(source).suffix, b"image")
                    self.assertIsNotNone(r._prepare_associated(self.source(source, contents), (), True))
                    command = run.call_args.args[0]
                    self.assertEqual(command[command.index("-d") + 1], dtype)
                    self.assertEqual(command[command.index("--compression") + 1], "zip")

    def test_eviction_removes_old_inactive_copies_but_keeps_a_leased_atlas(self):
        cache = self.filtered
        folder = cache.owned_directory(self.cache)
        oldest = folder / f"associated_{'a' * 64}.tif"
        newer = folder / f"gamma_{'b' * 64}.exr"
        canonical = folder / f"associated_{'c' * 64}.tif"
        atlas = folder / f"associated_{'d' * 64}.1002.tif"
        unrelated = folder / "bake_uncapped.png"
        for timestamp, file in enumerate((canonical, oldest, newer, unrelated), start=1):
            file.write_bytes(b"12345678")
            os.utime(file, ns=(timestamp, timestamp))
        os.link(canonical, atlas)
        with cache.locked(folder) as directory:
            self.lease.pin(folder, directory, "atlas", atlas.name.replace("1002", "<UDIM>"))
        cache.prune(folder, limit=16)
        self.assertFalse(oldest.exists())
        self.assertTrue(newer.exists())
        self.assertTrue(os.path.samefile(canonical, atlas))
        self.assertTrue(unrelated.exists())
        cache.prune(folder, limit=0)
        self.assertFalse(newer.exists())
        self.assertTrue(os.path.samefile(canonical, atlas))

    def test_driver_keeps_inherited_lease_after_its_exporter_closes_it(self):
        cache = self.filtered
        self.fake_conversion()
        with cache.TextureLease() as export, export.collect():
            image = Path(self.resolver._prepare_associated(self.source("paint.png"), (), True))
            with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.buffer.read(1)"],
                                  stdin=subprocess.PIPE, pass_fds=export.fds()) as child:
                export.close()
                cache.prune(image.parent, limit=0)
                self.assertTrue(image.exists())
                child.communicate(input=b"q", timeout=5)
        cache.prune(image.parent, limit=0)
        self.assertFalse(image.exists())
        self.assertEqual(list(image.parent.glob(".filtered-lease-*")), [])

    def test_override_root_and_unmarked_subdirectory_are_never_pruned(self):
        cache = self.filtered
        folder = self.cache / "filtered"
        folder.mkdir(parents=True)
        foreign = []
        for parent in (self.cache, folder):
            copy = parent / f"associated_{'a' * 64}.tif"
            lease = parent / ".filtered-lease-foreign"
            staging = parent / ".silica-associated-foreign"
            copy.write_bytes(b"user data")
            lease.write_bytes(b"user data")
            staging.mkdir()
            (staging / "image").write_bytes(b"user data")
            foreign.extend((copy, lease, staging / "image"))
            cache.prune(parent, limit=0)
        convert = self.fake_conversion()
        self.assertIsNone(self.resolver._prepare_associated(self.source("paint.png"), (), True))
        convert.assert_not_called()
        self.assertTrue(all(path.read_bytes() == b"user data" for path in foreign))
        self.assertEqual({path.name for path in folder.iterdir()}, {p.name for p in foreign[3:5]} | {foreign[5].parent.name})

    def test_cache_pins_its_directory_and_restores_the_readme(self):
        cache = self.filtered
        with mock.patch.object(cache, "_open_root", wraps=cache._open_root) as opened:
            folder = cache.owned_directory(self.cache)
            readme = folder / "README.txt"
            message = "Managed by Moldavite. Files here are deleted automatically.\n"
            self.assertEqual(readme.read_text(), message)
            readme.unlink()
            with cache.locked(folder):
                self.assertEqual(readme.read_text(), message)
            cache.prune(folder, limit=0)
            opened.assert_called_once_with(folder, True)

    def test_root_switch_releases_shared_directory_pins_and_preserves_live_leases(self):
        cache = self.filtered
        first = cache.owned_directory(self.cache)
        name = f"associated_{'a' * 64}.tif"
        asset = first / name
        asset.write_bytes(b"filtered texture")
        with cache.locked(first) as directory:
            self.lease.pin(first, directory, name, name)
        for index in range(3):
            (previous, (fd, identity)), = cache._PINNED_DIRECTORIES.items()
            current = cache.owned_directory(self.root / f"cache-{index}")
            self.assertNotIn(previous, cache._PINNED_DIRECTORIES)
            self.assertEqual(set(cache._PINNED_DIRECTORIES), {current})
            try:
                reused_identity = cache.directory_identity(fd)
            except OSError:
                pass  # The OS can reuse the closed descriptor number for the new directory.
            else:
                self.assertNotEqual(reused_identity, identity)
        destination = self.root / "kept"
        self.lease.copy_asset(asset, destination, ())
        self.lease.close()
        self.assertEqual((destination / name).read_bytes(), b"filtered texture")
        self.assertEqual(set(cache._PINNED_DIRECTORIES), {current})

    def test_replaced_cache_root_is_validated_before_use(self):
        cache = self.filtered
        folder = cache.owned_directory(self.cache)
        old_identity = cache._PINNED_DIRECTORIES[folder][1]
        old_cache = self.root / "old-cache"
        self.cache.rename(old_cache)
        folder.mkdir(parents=True)
        filename = f"gamma_{'e' * 64}.exr"
        foreign = folder / filename
        foreign.write_bytes(b"user data")
        cache.prune(folder, limit=0)
        self.assertEqual(list(folder.iterdir()), [foreign])
        self.assertEqual(foreign.read_bytes(), b"user data")
        folder.rename(self.root / "foreign")
        replacement = cache.owned_directory(self.root / "replacement")
        replacement.rename(folder)
        with cache.locked(folder, create=True) as directory:
            self.assertNotEqual(cache.directory_identity(directory), old_identity)
            self.assertEqual(cache.directory_identity(directory), cache._PINNED_DIRECTORIES[folder][1])
        with self.assertRaisesRegex(OSError, "was replaced"):
            with cache.locked(folder, expected=old_identity):
                self.fail("accepted a replacement for an in-flight cache operation")

    def test_filtered_copy_names_match_the_stamp_pattern(self):
        single = self.source("paint.png")
        tile = Path(self.source("paint.1001.png"))
        template = str(tile).replace("1001", "<UDIM>")
        for prefix, extension, gamma in (("associated", ".tif", None), ("gamma", ".exr", 2.2)):
            for path, tiles in ((single, ()), (template, (1001,))):
                name, jobs = self.resolver._filtered_jobs(path, tiles, True, gamma, prefix, extension)
                names = {name, *(copy for *_, copy in jobs)}
                if tiles:
                    names.add(name.replace("<UDIM>", "1001"))
                for filename in names:
                    with self.subTest(filename=filename):
                        self.assertTrue(self.filtered.FILTERED_COPY_NAME.fullmatch(filename))

    def test_conversion_cannot_publish_into_a_replaced_root(self):
        cache = self.filtered
        folder = cache.owned_directory(self.cache)
        old_cache = self.root / "old-cache"
        replacement = cache.owned_directory(self.root / "replacement")
        convert = self.fake_conversion()
        source = self.source("paint.png")
        _, jobs = self.resolver._filtered_jobs(source, (), True, None, "associated", ".tif")
        filename = jobs[0][3]

        def replace_root(_tool, _source, output, *_settings):
            self.assertNotIn(folder, output.parents)
            self.cache.rename(old_cache)
            self.cache.mkdir()
            replacement.rename(folder)
            (folder / filename).write_bytes(b"from the replacement cache")
            output.write_bytes(b"late conversion")
            return True

        convert.side_effect = replace_root
        self.assertIsNone(self.resolver._prepare_associated(source, (), True))
        self.assertEqual((folder / filename).read_bytes(), b"from the replacement cache")
        self.assertEqual(list((old_cache / "filtered").glob(".silica-associated-*")), [])
        self.assertFalse((old_cache / "filtered" / filename).exists())

    def test_symlinks_in_override_and_owned_subdirectory_are_refused(self):
        real_cache = self.root / "project"
        real_cache.mkdir()
        self.cache.symlink_to(real_cache, target_is_directory=True)
        convert = self.fake_conversion()
        path = self.source("paint.png")
        for override in (self.cache, self.cache / "nested"):
            with mock.patch.dict("os.environ", SILICA_TEXTURE_CACHE_DIR=str(override)):
                self.assertIsNone(self.resolver._prepare_associated(path, (), True))
        self.assertEqual(list(real_cache.iterdir()), [])
        outside = self.filtered.owned_directory(real_cache)
        other = self.root / "other"
        other.mkdir()
        (other / "filtered").symlink_to(outside, target_is_directory=True)
        with mock.patch.dict("os.environ", SILICA_TEXTURE_CACHE_DIR=str(other)):
            self.assertIsNone(self.resolver._prepare_associated(path, (), True))
        convert.assert_not_called()

    def test_symlink_at_copy_or_udim_alias_never_touches_its_target(self):
        r = self.resolver
        folder = self.filtered.owned_directory(self.cache)
        convert = self.fake_conversion()
        source = Path(self.source("paint.1001.png"))
        os.utime(source, ns=(1, 2))
        template = str(source).replace("1001", "<UDIM>")
        name, jobs = r._filtered_jobs(template, (1001,), True, None, "associated", ".tif")
        for filename in (jobs[0][3], name.replace("<UDIM>", "1001")):
            with self.subTest(filename=filename):
                link = folder / filename
                link.symlink_to(source)
                self.assertIsNone(r._prepare_associated(template, (1001,), True))
                self.filtered.prune(folder, limit=0)
                self.assertTrue(link.is_symlink())
                self.assertEqual((source.stat().st_atime_ns, source.stat().st_mtime_ns), (1, 2))
                link.unlink()
        convert.assert_not_called()

    def test_oversize_atlas_warns_once_and_is_removed_after_render(self):
        r = self.resolver
        self.fake_conversion()
        self.source("paint.1001.png")
        self.source("paint.1002.png")
        template = str(self.sources / "paint.<UDIM>.png")
        with mock.patch.object(r, "_FILTERED_CACHE_LIMIT", 12):
            with self.assertWarnsRegex(RuntimeWarning, "exceeds the cache limit"):
                self.assertIsNone(r._prepare_associated(template, (1001, 1002), True))
            with self.filtered.TextureLease() as render, render.collect():
                with mock.patch.object(r.warnings, "warn") as warn:
                    prepared = r._prepare_associated(template, (1001, 1002), True)
                    warn.assert_not_called()
                folder = Path(prepared).parent
                self.filtered.prune(folder, limit=12)
                self.assertEqual(len(list(folder.glob("*.tif"))), 4)
                self.assertTrue(render.fds())
            self.assertEqual(list(folder.glob("*.tif")), [])
            self.assertEqual(self.lease.fds(), ())

    def test_prune_cleans_crashed_staging_and_leaves_live_staging(self):
        cache = self.filtered
        folder = cache.owned_directory(self.cache)
        with cache.locked(folder) as directory:
            live, live_fd = cache.make_staging(directory, "associated")
            stale, stale_fd = cache.make_staging(directory, "gamma")
        os.close(stale_fd)
        (folder / stale / "partial").write_bytes(b"partial")
        linked = folder / ".silica-associated-link"
        linked.symlink_to(self.sources, target_is_directory=True)
        try:
            cache.prune(folder, limit=0)
            self.assertTrue((folder / live).is_dir())
            self.assertFalse((folder / stale).exists())
            self.assertTrue(linked.is_symlink())
        finally:
            os.close(live_fd)
        cache.prune(folder, limit=0)
        self.assertFalse((folder / live).exists())

    def test_revision_releases_session_name_but_keeps_the_exported_stage_lease(self):
        self.fake_conversion()
        r = self.resolver
        source = self.source("paint.png")
        first = Path(r._prepare_associated(source, (), True))
        with self.filtered.TextureLease() as render:
            with render.collect():
                self.assertEqual(r._prepare_associated(source, (), True), str(first))
            Path(source).write_bytes(b"a new revision")
            second = Path(r._prepare_associated(source, (), True))
            self.assertNotEqual(first, second)
            self.assertEqual(self.lease.assets(), {str(second)})
            self.filtered.prune(first.parent, limit=0)
            self.assertTrue(first.exists())
        self.filtered.prune(first.parent, limit=0)
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())

    def test_viewport_lease_retires_an_oversize_revision_after_its_replacement(self):
        self.fake_conversion()
        r = self.resolver
        source = self.source("paint.png")
        with self.filtered.TextureLease() as viewport:
            with self.filtered.TextureLease() as pending, pending.collect(), \
                    mock.patch.object(r, "_FILTERED_CACHE_LIMIT", 1), self.assertWarns(RuntimeWarning):
                first = Path(r._prepare_associated(source, (), True))
                viewport.update_assets([first], pending)
                self.assertEqual(pending.oversize(), {})
            self.assertTrue(first.exists())
            Path(source).write_bytes(b"a new revision")
            with self.filtered.TextureLease() as pending, pending.collect():
                second = Path(r._prepare_associated(source, (), True))
                self.assertTrue(first.exists())
                viewport.update_assets([second], pending)
            self.assertFalse(first.exists())
            self.filtered.prune(second.parent, limit=0)
            self.assertTrue(second.exists())

    def test_prune_runs_on_time_or_bytes_threshold_instead_of_each_miss(self):
        self.fake_conversion()
        cache = self.filtered
        r = self.resolver
        with mock.patch.object(cache, "_PRUNE_INTERVAL", 10), mock.patch.object(cache, "_PRUNE_BYTES", 18), \
                mock.patch.object(cache.time, "monotonic", side_effect=[0, 1, 2, 3, 12]), \
                mock.patch.object(cache, "_prune", wraps=cache._prune) as prune:
            paths = [self.source(f"paint{i}.png") for i in range(4)]
            for path, count in zip([paths[0], paths[1], paths[2], paths[3], paths[0]], [1, 1, 2, 2, 3]):
                self.assertIsNotNone(r._prepare_associated(path, (), True))
                self.assertEqual(prune.call_count, count)

    def test_cache_hit_finishes_while_another_client_is_converting(self):
        convert = self.fake_conversion()
        r = self.resolver
        cached_source = self.source("hit.png")
        cached = r._prepare_associated(cached_source, (), True)
        convert_source = self.source("slow.png")
        started, finish = threading.Event(), threading.Event()
        original = convert.side_effect

        def slow(*args):
            started.set()
            self.assertTrue(finish.wait(5))
            return original(*args)

        convert.side_effect = slow
        with ThreadPoolExecutor(2) as workers:
            miss = workers.submit(r._prepare_associated, convert_source, (), True)
            try:
                self.assertTrue(started.wait(5))
                hit = workers.submit(r._prepare_associated, cached_source, (), True)
                self.assertEqual(hit.result(timeout=2), cached)
            finally:
                finish.set()
            self.assertIsNotNone(miss.result(timeout=5))

    def fake_image_reader(self):
        oiiotool = self.root / "oiiotool"

        def find_tool(name):
            self.assertEqual(name, "oiiotool")
            return str(oiiotool)

        def run(argv, *, capture_output):
            self.assertEqual(argv[0], str(oiiotool))
            self.assertTrue(Path(argv[2]).is_file())
            self.assertIn("--flip", argv)
            path = Path(argv[-1])
            if path.suffix == ".pgm":
                pixels = b"P5\n3 3\n255\n" + bytes((0, 128, 255)) * 3
            else:
                size = int(argv[argv.index("--resize:filter=triangle") + 1].split("x")[0])
                pixels = f"P6\n{size} {size}\n255\n".encode() + bytes((64, 128, 192)) * (size * size)
            path.write_bytes(pixels)
            return subprocess.CompletedProcess(argv, 0)

        r = self.resolver
        self.enterContext(mock.patch.object(r.pipeline, "find_tool", side_effect=find_tool))
        reader = self.enterContext(mock.patch.object(r.subprocess, "run", side_effect=run))
        writer = self.enterContext(mock.patch.object(r.pipeline, "write_png8", wraps=r.pipeline.write_png8))
        return reader, writer

    def test_source_keeps_path_placement_color_space_and_processor(self):
        g, r = self.graph, self.resolver
        self.source("paint.tx")
        path = self.source("paint.png")
        g.file("Image", fileTextureName=path, colorSpace="sRGB")
        g.add("Place", "place2dTexture", repeatU=2., offsetV=.5, rotateUV=45.)
        g.add("Surface", "openPBRSurface")
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Image.outColor", "Surface.baseColor")
        trace = {}
        expected = dict(path=path, repeat=(2., 1.), offset=(0., .5), rotate=45., is_srgb=True)
        with mock.patch.object(r.subprocess, "run") as run:
            self.assertEqual(r._find_connected_tex_info("Surface", "baseColor", diagnostics=trace), expected)
            self.assertEqual(trace, {"file": "Image", "placement": "Place"})
            self.assertEqual(r._find_connected_tex_info("Surface", "baseColor", is_data=True),
                             {**expected, "is_srgb": False})
            g.add("Reverse", "reverse")
            g.wire("Image.outColor", "Reverse.input")
            g.wire("Reverse.output", "Surface.baseColor")
            trace = {}
            self.assertEqual(r._find_connected_tex_info("Surface", "baseColor", diagnostics=trace),
                             {**expected, "gain": (-1.,) * 3, "cc_offset": (1.,) * 3})
            self.assertEqual(trace, {"file": "Image", "placement": "Place", "processor": "Reverse"})
            for suffix in (".tx", ".exr", ".psd", ".iff"):
                with self.subTest(suffix=suffix):
                    path = self.source("paint" + suffix)
                    g.attrs["Image.fileTextureName"] = path
                    self.assertEqual(r._find_connected_tex_info("Surface", "baseColor")["path"], path)
            run.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_udim_templates_keep_source_suffix_and_require_source_tiles(self):
        g, r = self.graph, self.resolver
        tile = self.source("paint.1002.tif")
        self.source("paint.1003.tx")
        template = tile.replace("1002", "<UDIM>")
        g.file("Image", fileTextureName=template, uvTilingMode=0)
        self.assertEqual(r._resolve_source("Image", template), template)
        self.assertEqual(cm._udim_tiles(template), [1002])
        g.attrs["Image.uvTilingMode"] = 3
        self.assertEqual(r._resolve_source("Image", tile), template)
        self.assertEqual(r._resolve_source("Image", self.source("plain.png")), str(self.sources / "plain.png"))
        Path(tile).unlink()
        self.assertIsNone(r._resolve_source("Image", template))
        self.assertFalse(self.cache.exists())

    def test_missing_source_and_failed_bake_keep_exact_diagnostics(self):
        g, r = self.graph, self.resolver
        g.add("Surface", "openPBRSurface")
        g.file("Image", fileTextureName="")
        g.wire("Image.outColor", "Surface.baseColor")
        trace = {}
        self.assertIsNone(r._find_connected_tex_info("Surface", "baseColor", diagnostics=trace))
        self.assertEqual(trace, {"failure": "Image.fileTextureName is empty"})

        g.attrs["Image.fileTextureName"] = str(self.sources / "missing.<UDIM>.png")
        g.add("Reverse", "reverse")
        g.wire("Image.outColor", "Reverse.input")
        g.wire("Reverse.output", "Surface.baseColor")
        g.colorAtPoint = mock.Mock(return_value=[])
        trace = {}
        self.assertIsNone(r._find_connected_tex_info("Surface", "baseColor", diagnostics=trace))
        self.assertEqual(trace, {"failure": "Image.fileTextureName has no available image or UDIM tiles"
                                            " and the network could not be baked"})
        self.assertFalse(self.cache.exists())

    def test_cold_ramp_default_is_discarded_before_baking(self):
        g, r = self.graph, self.resolver
        reader, writer = self.fake_image_reader()
        g.add("Surface", "phong")
        g.add("Ramp", "ramp")
        g.wire("Ramp.outAlpha", "Surface.reflectivity")
        r._PROCEDURAL_BAKE_RES = 64
        cold = True

        def color_at_point(node, *, output, su=1, sv=1, **uv):
            nonlocal cold
            self.assertEqual((node, output), ("Ramp", "A"))
            if cold:
                cold = False
                return [1.] * (su * sv)
            # colorAtPoint varies V fastest.
            return [y / (sv - 1) if sv > 1 else 0.5 for _ in range(su) for y in range(sv)]

        g.colorAtPoint = mock.Mock(side_effect=color_at_point)
        first = r._find_connected_tex_info("Surface", "reflectivity", is_data=True)
        pixels = writer.call_args.args[1]
        self.assertEqual((pixels[:3], pixels[-3:]), (b"\xff" * 3, b"\0" * 3))
        self.assertEqual(first, r._find_connected_tex_info("Surface", "reflectivity", is_data=True))
        self.assertEqual(g.colorAtPoint.call_args_list[0], mock.call("Ramp", output="A", u=0.5, v=0.5))
        self.assertEqual(len(list(self.cache.iterdir())), 1)
        reader.assert_not_called()
        writer.assert_called_once()

    def test_procedural_and_height_outputs_are_cached_by_content(self):
        g, r = self.graph, self.resolver
        reader, writer = self.fake_image_reader()
        g.add("Surface", "openPBRSurface")
        g.add("Noise", "noise")
        g.wire("Noise.outAlpha", "Surface.baseColor")
        r._PROCEDURAL_BAKE_RES = 64
        g.colorAtPoint = mock.Mock(return_value=[.5] * (64 ** 2))
        trace = {}
        baked = r._find_connected_tex_info("Surface", "baseColor", diagnostics=trace)
        self.assertEqual(trace, {"baked": "Noise.outAlpha"})
        self.assertEqual(Path(baked["path"]).parent, self.cache)
        self.assertEqual(writer.call_args.args[1][:3], b"\x80" * 3)
        self.assertEqual(r._find_connected_tex_info("Surface", "baseColor"), baked)
        self.assertEqual(writer.call_count, 1)
        g.colorAtPoint.return_value = [.8] * (64 ** 2)
        self.assertNotEqual(r._find_connected_tex_info("Surface", "baseColor")["path"], baked["path"])

        path = self.source("height.png")
        g.file("Height", fileTextureName=path)
        g.add("Bump", "bump2d", bumpInterp=0, bumpDepth=-.6)
        g.wire("Bump.outNormal", "Surface.normalCamera")
        g.wire("Height.outAlpha", "Bump.bumpValue")
        trace = {}
        bump = r._find_connected_normal_info("Surface", diagnostics=trace)
        self.assertEqual(trace, {"file": "Height", "normal_node": "Bump", "bump_mode": 0})
        self.assertEqual(bump, dict(path=bump["path"], repeat=(1., 1.), offset=(0., 0.),
                                    rotate=0., strength=.6, is_bump=True))
        self.assertEqual(Path(bump["path"]).parent, self.cache)
        normals = np.frombuffer(writer.call_args.args[1], dtype=np.uint8).reshape(3, 3, 3)
        self.assertTrue((normals[:, :, 1] == 128).all())
        self.assertLess(normals[1, 1, 0], 128)
        self.assertEqual(r._find_connected_normal_info("Surface"), bump)
        reader.assert_called_once()
        self.assertEqual(writer.call_count, 3)
        Path(path).write_bytes(b"changed image")
        self.assertNotEqual(r._find_connected_normal_info("Surface")["path"], bump["path"])
        self.assertEqual(list(self.sources.iterdir()), [Path(path)])

    def test_mix_composites_write_png_and_preserve_trace(self):
        g, r = self.graph, self.resolver
        self.fake_image_reader()
        r._PROCEDURAL_BAKE_RES = 32
        g.add("Mix", "aiMixShader", mix=.25)
        g.add("Top", "standardSurface", baseColor=(1., 0., 0.))
        g.add("Base", "standardSurface", baseColor=(0., 1., 0.))
        g.file("Mask", fileTextureName=self.source("mask.png"))
        g.wire("Mask.outColorR", "Mix.mix")
        g.wire("Top.outColor", "Mix.shader2")
        g.wire("Base.outColor", "Mix.shader1")
        trace = {}
        result = r._extract_child_pbr("Mix", diagnostics=trace)
        for channel, name in (("albedo", "albedo"), ("roughness", "rough"), ("metallic", "metal")):
            info = trace["blends"][0]["composites"][channel]
            self.assertEqual(result[f"tex_{name}"], info)
            path = Path(info["path"])
            self.assertEqual((path.parent, path.suffix), (self.cache, ".png"))
            self.assertTrue(path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(trace["textures"]["mix"][1], {"file": "Mask"})
        self.assertEqual(set(trace["children"]), {"shader1", "shader2"})
        self.assertEqual(result, r._extract_child_pbr("Mix"))
        self.assertEqual([path.name for path in self.sources.iterdir()], ["mask.png"])
        self.assertTrue(all(path.suffix == ".png" for path in self.cache.iterdir()))


class MaterialWarnings(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)

    def read(self, shader="Surface"):
        mat = cm.read_material(self.graph, shader)
        self.assertEqual(len(mat.warnings), len(set(mat.warnings)))
        return mat

    def test_unresolved_mapped_inputs_name_the_precise_source_and_reason(self):
        g = self.graph
        g.add("Surface", "openPBRSurface")
        g.file("Empty", fileTextureName="")
        g.file("Missing", fileTextureName="/missing/map.<UDIM>.exr")
        g.add("Unsupported", "samplerInfo")
        g.wire("Empty.outColor", "Surface.baseColor")
        g.wire("Missing.outAlpha", "Surface.baseMetalness")
        g.wire("Unsupported.outputX", "Surface.specularRoughness")
        mat = self.read()
        # An absent image reads as the file's defaultColor and alpha 0, as MtoA's missing_texture_color.
        self.assertEqual(sorted(mat.textures), ["base_color", "metallic"])
        self.assertEqual(mat.textures["base_color"].signal.node.inputs, (("value", (0.5, 0.5, 0.5)),))
        self.assertEqual(mat.textures["metallic"].signal.node.inputs, (("value", 0.0),))
        self.assertEqual(sorted(mat.warnings), [
            "Empty.fileTextureName: no image (the path is empty). Cycles uses the file's defaultColor and alpha 0, as Arnold",
            "Missing.fileTextureName: no image or UDIM tiles at this path. Cycles uses the file's defaultColor and alpha 0, as Arnold",
            "Surface.specularRoughness <- Unsupported.outputX (samplerInfo): the network has no usable file and could not be baked. Cycles uses the evaluated Maya value as a constant",
        ])

    def test_material_name_follows_mayausd_for_default_named_groups(self):
        connections = {"blinn14SG": ["bodyDisLayer"], "lambert3SG": ["otherShader"], "foo12SG": ["bar"],
                       "my_group5SG": ["x"], "blinn20SG1": ["renamedB"], "phong3SG": ["ns:nsShader"],
                       "lambert9SG": []}
        fake = types.SimpleNamespace(
            allNodeTypes=lambda: ["blinn", "lambert", "phong", "transform"],
            listConnections=lambda plug, **_: connections[plug.split(".", 1)[0]])
        names = {sg: cm.material_name(fake, sg) for sg in [*connections, "ns:blinn42SG"]}
        self.assertEqual(names, {
            "blinn14SG": "bodyDisLayerSG", "lambert3SG": "otherShaderSG", "foo12SG": "foo12SG",
            "my_group5SG": "my_group5SG", "blinn20SG1": "blinn20SG1", "phong3SG": "ns_nsShaderSG",
            "lambert9SG": "lambert9SG", "ns:blinn42SG": "ns_blinn42SG"})

    def test_material_name_keeps_the_group_when_the_shader_name_is_default_too(self):
        # Measured with mayaUSDExport (1 Dec 2026); a character's phongE9SG (shader phong2) fell back to
        # UsdPreviewSurface because Moldavite authored its network on phong2SG.
        connections = {"phongE9SG": ["phong2"], "blinn5SG": ["phong3"], "blinn8SG": ["phongE4"],
                       "lambert5SG": ["phong"], "blinn11SG": ["rampShader5"], "lambert4SG": ["lambert40"],
                       "blinn9SG": ["Lambert2"], "lambert7SG": ["foo12"], "phong30SG": ["phong30a"],
                       "blinn10SG": ["blinn_2"], "blinn12SG": ["ns:phong2"], "lambert10SG": ["aiStandardSurface7"]}
        fake = types.SimpleNamespace(
            allNodeTypes=lambda: ["blinn", "lambert", "phong", "phongE", "rampShader", "transform"],
            listConnections=lambda plug, **_: connections[plug.split(".", 1)[0]])
        names = {sg: cm.material_name(fake, sg) for sg in connections}
        self.assertEqual(names, {
            "phongE9SG": "phongE9SG", "blinn5SG": "blinn5SG", "blinn8SG": "blinn8SG", "lambert5SG": "lambert5SG",
            "blinn11SG": "blinn11SG", "lambert4SG": "lambert4SG", "blinn9SG": "Lambert2SG", "lambert7SG": "foo12SG",
            "phong30SG": "phong30aSG", "blinn10SG": "blinn_2SG", "blinn12SG": "ns_phong2SG",
            "lambert10SG": "aiStandardSurface7SG"})  # MtoA not loaded: aiStandardSurface is no live type

    def test_missing_image_behind_a_utility_never_cuts_out_the_surface(self):
        g = self.graph
        g.add("Surface", "standardSurface")
        g.file("Empty", fileTextureName="", defaultColor=(0.0, 0.0, 0.0))
        g.add("Gamma", "gammaCorrect")
        g.wire("Empty.outColor", "Gamma.value")
        g.wire("Gamma.outValue", "Surface.opacity")
        g.wire("Gamma.outValue", "Surface.baseColor")
        material = self.read()
        # Colour takes the defaultColor through the gamma; opacity keeps its untextured value.
        self.assertEqual(sorted(material.textures), ["base_color"])
        self.assertTrue(any(w.startswith("Surface.opacity <- Gamma.outValue (gammaCorrect)") for w in material.warnings))

    def test_material_name_checks_live_node_types(self):
        def node_type(name, isTypeName=False):
            if name != "blinn":
                raise RuntimeError(f"nodeType: Unrecognized node type '{name}'.")
            return name

        fake = types.SimpleNamespace(nodeType=node_type, listConnections=lambda plug, **_: ["body"])
        self.assertEqual(cm.material_name(fake, "blinn3SG"), "bodySG")
        self.assertEqual(cm.material_name(fake, "customShader2SG"), "customShader2SG")  # plug-in unloaded

    def test_missing_image_reads_default_color_channels_but_never_a_normal_map(self):
        g = self.graph
        g.add("Surface", "standardSurface")
        g.file("Empty", fileTextureName="", defaultColor=(0.1, 0.8, 0.2))
        g.wire("Empty.outColor", "Surface.baseColor")
        g.wire("Empty.outColorG", "Surface.specularRoughness")
        g.add("Bump", "bump2d", bumpInterp=1)
        g.wire("Empty.outAlpha", "Bump.bumpValue")
        g.wire("Bump.outNormal", "Surface.normalCamera")
        material = self.read()
        self.assertEqual(material.textures["base_color"].signal.node.inputs, (("value", (0.1, 0.8, 0.2)),))
        self.assertEqual(material.textures["roughness"].signal.node.inputs, (("value", 0.8),))
        # A grey tangent-space normal decodes to a zero vector: the surface normal stays.
        self.assertIsNone(material.normal_map)
        self.assertIn("Surface.normalCamera <- Bump.outNormal (bump2d): the normal network has no usable image. "
                      "Cycles uses the surface normal", material.warnings)

    def test_unsupported_color_component_stays_constant_when_maya_lists_it_on_the_parent(self):
        g = self.graph
        g.add("Surface", "standardSurface")
        g.file()
        g.wire("Image.unknownFloat", "Surface.baseColorR", parent="baseColor")
        msg = "Surface.baseColorR <- Image.unknownFloat (file): "
        self.assertEqual(self.read().warnings, [msg + cm._VALUE_FALLBACK])
        g.parent_queries_include_children = True
        material = self.read()
        self.assertEqual(material.warnings, [msg + cm._VALUE_FALLBACK])
        self.assertNotIn("base_color", material.textures)

    def test_unknown_outputs_name_the_channel_actually_used(self):
        g = self.graph
        g.add("Surface", "standardSurface")
        g.file()
        g.wire("Image.unknownColor", "Surface.baseColor")
        g.wire("Image.unknownFloat", "Surface.specularRoughness")
        self.assertEqual(self.read().warnings, [
            "Surface.baseColor <- Image.unknownColor (file): the source output has no mapping, so Cycles reads image color",
            "Surface.specularRoughness <- Image.unknownFloat (file): the source output has no mapping, so Cycles reads image r",
        ])

    def test_all_constant_only_inputs_components_omissions_and_coat_normals(self):
        g = self.graph
        g.file()
        g.add("Bump", "bump2d")
        for kind, constants, coat in (
            ("openPBRSurface", cm._OPENPBR_CONSTANTS, "geometryCoatNormal"),
            ("standardSurface", cm._STANDARD_CONSTANTS, "coatNormal"),
            ("aiStandardSurface", cm._STANDARD_CONSTANTS, "coatNormal"),
        ):
            with self.subTest(kind=kind):
                g.add(kind, kind)
                for attr in constants:
                    source = "Image.outColor" if isinstance(g.attrs[f"{kind}.{attr}"], tuple) else "Image.outAlpha"
                    g.wire(source, f"{kind}.{attr}")
                g.wire("Bump.outNormal", f"{kind}.{coat}")
                g.wire("Image.outAlpha", f"{kind}.omittedLobe")
                g.wire("Image.outColorG", f"{kind}.transmissionColorR", parent="transmissionColor")
                g.wire("Image.outColor", f"{kind}.hardwareShader")
                mat = self.read(kind)
                self.assertEqual(len(mat.warnings), len(constants) + 3)
                self.assertTrue(any(f".{coat} <- Bump.outNormal (bump2d): Cycles uses the default coat normal" in w
                                    for w in mat.warnings))
                self.assertTrue(any("omittedLobe <- Image.outAlpha (file): the Cycles shader has no input" in w
                                    for w in mat.warnings))
                for attr in constants | {"transmissionColorR"}:
                    self.assertTrue(any(w.startswith(f"{kind}.{attr} <- ") and "constant" in w for w in mat.warnings))

    def test_standard_rgb_opacity_uses_live_mean_with_component_fallback(self):
        g = self.graph
        g.file(colorSpace="Raw")
        for kind in ("standardSurface", "aiStandardSurface"):
            with self.subTest(kind=kind):
                shader = g.add(kind, kind, opacity=(1., .5, .25))
                g.wire("Image.outColor", f"{shader}.opacity")
                mat = self.read(shader)
                self.assertEqual(mat.params["alpha"], 1.75 / 3.0)
                self.assertEqual(mat.textures["alpha"].signal.kind, "color")
                self.assertEqual(replace(mat.textures["alpha"], signal=None),
                                 cm.TextureInput("/maps/Image.exr", cm.DATA, scalar_operations=("mean",)))
                self.assertEqual(mat.warnings, [])
                del g.edges[f"{shader}.opacity"]
                g.wire("Image.outColorG", f"{shader}.opacityR", parent="opacity")
                mat = self.read(shader)
                self.assertNotIn("alpha", mat.textures)
                self.assertIn("mean of the evaluated Maya opacity as constant alpha", mat.warnings[0])

    def test_supported_file_channels_placement_and_successful_procedurals_are_quiet(self):
        g = self.graph
        g.add("Surface", "openPBRSurface", coatWeight=0.0)    # the coat mapping warns for a textured IOR
        g.file(fileHasAlpha=True, alphaIsLuminance=False)
        g.add("Place", "place2dTexture", repeatU=2.0, offsetV=0.25)
        for source, dest in (("outUV", "uvCoord"), ("outUvFilterSize", "uvFilterSize"), ("repeatUV", "repeatUV")):
            g.wire(f"Place.{source}", f"Image.{dest}")
        g.wire("Image.outColor", "Surface.baseColor")
        g.wire("Image.outAlpha", "Surface.baseMetalness")
        g.wire("Image.outColorG", "Surface.specularIOR")
        for kind, attr in zip(("ramp", "noise", "checker", "fractal"),
                              ("emissionColor", "coatRoughness", "coatColor", "specularRoughness")):
            g.add(kind, kind)
            source = f"{kind}.outColor" if attr.endswith("Color") else f"{kind}.outAlpha"
            g.bakes.add(source)
            g.wire(source, f"Surface.{attr}")
        mat = self.read()
        self.assertEqual(mat.warnings, [  # The fake ramp and checker lack their attributes and bake too.
            "Surface.specularRoughness <- fractal.outAlpha (fractal): baked, 512 px",
            "Surface.coatRoughness <- noise.outAlpha (noise): baked, 512 px",
            "Surface.coatColor <- checker.outColor (checker): baked, 512 px",
            "Surface.emissionColor <- ramp.outColor (ramp): baked, 512 px",
        ])
        self.assertEqual(mat.textures["base_color"].repeat, (2, 1))
        self.assertEqual(mat.textures["base_color"].offset, (0, 0.25))
        self.assertEqual(mat.textures["metallic"].output, "alpha")
        self.assertEqual(mat.textures["ior"].output, "g")
        self.assertEqual(len(mat.textures), 7)

    def test_place2d_connections_to_file_uv_components_remain_quiet(self):
        g = self.graph
        g.add("Surface", "openPBRSurface")
        g.file(repeatUV=(2.0, 1.0))
        g.add("Place", "place2dTexture", repeatU=2.0)
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Place.repeatU", "Image.repeatU", parent="repeatUV")
        g.wire("Image.outColor", "Surface.baseColor")
        self.assertEqual(self.read().warnings, [])

    def test_bypass_uses_actual_result_and_detects_corrections_outside_shared_metadata(self):
        g = self.graph
        g.file()
        g.add("Control", "noise")
        # Batch B translates these processors natively; the legacy bypass (and its warning) remains for
        # the declined cases, preceded by the handler's reason.
        corrections = (
            ("remapHsv", "color", "outColor", {}, "remapHsv.hue has no ramp entries"),
            ("remapValue", "inputValue", "outColor", {}, "remapValue.color has no ramp entries"),
            ("colorCorrect", "inColor", "outColor", {"colContrast": 1.8}, None),
            ("aiColorCorrect", "input", "outColor", {"hue": 0.25}, "exposure <- Control.outAlpha (noise) has no Cycles translation"),
            ("gammaCorrect", "value", "outValue", {"gamma": (1, 2, 1), "gammaY": 2}, None),
            ("reverse", "input", "output", {}, None),
        )
        for kind, input_attr, output_attr, attrs, reason in corrections:
            with self.subTest(kind=kind):
                shader = g.add(f"Surf_{kind}", "openPBRSurface")
                node = g.add(f"Node_{kind}", kind, **attrs)
                g.wire("Image.outColor", f"{node}.{input_attr}")
                g.wire(f"{node}.{output_attr}", f"{shader}.baseColor")
                if kind == "colorCorrect":
                    g.defaults[node, "colContrast"] = [1.0]
                elif kind == "aiColorCorrect":
                    g.defaults[node, "hue"] = [0.0]
                    g.wire("Control.outAlpha", f"{node}.exposure")
                elif kind == "gammaCorrect":
                    g.defaults[node, "gamma"] = [1.0, 1.0, 1.0]
                mat = self.read(shader)
                if reason is None:
                    self.assertEqual(mat.warnings, [])
                    self.assertIsNotNone(mat.textures["base_color"].signal)
                    continue
                self.assertEqual(len(mat.warnings), 2, mat.warnings)
                self.assertIn("Cycles cannot translate this network natively", mat.warnings[0])
                self.assertIn(reason, mat.warnings[0])
                self.assertIn(f"Cycles bypasses {kind}", mat.warnings[1])
                self.assertEqual(mat.textures["base_color"].path, "/maps/Image.exr")
                for attr in ("colContrast", "hue", "gamma"):
                    if attr in attrs:
                        self.assertIn(f"{node}.{attr}", mat.warnings[1])

    def test_missing_file_behind_a_processor_is_named_and_reads_its_default_color(self):
        g = self.graph
        g.add("Surface", "standardSurface")
        g.file(fileTextureName="")
        g.add("Gamma", "gammaCorrect")
        g.wire("Image.outColor", "Gamma.value")
        g.wire("Gamma.outValue", "Surface.baseColor")
        missing = "Image.fileTextureName: no image (the path is empty). Cycles uses the file's defaultColor and alpha 0, as Arnold"
        material = self.read()
        self.assertEqual(material.warnings, [missing])
        self.assertIn("base_color", material.textures)
        # The processor reads the constant natively: nothing is baked.
        g.wire("Gamma.outValueY", "Surface.baseColor")
        g.bakes.add("Gamma.outValueY")
        self.assertEqual(self.read().warnings, [missing])

    def test_file_adjustments_custom_uvs_and_placement_rotation(self):
        g = self.graph
        g.add("Surface", "standardSurface")
        g.file(colorGain=(0.7, 1, 1), alphaGain=0.5)
        g.add("Place", "place2dTexture", rotateUV=25, repeatU=2)
        g.add("Chooser", "uvChooser")
        g.add("Driver", "noise")
        g.wire("Chooser.outUv", "Place.uvCoord")
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Place.rotateUV", "Image.rotateUV")
        g.wire("Driver.outAlpha", "Image.colorOffsetB", parent="colorOffset")
        g.wire("Image.outColor", "Surface.baseColor")
        self.assertEqual(self.read().warnings, [
            "Surface.baseColor <- Image.outColor (file): Cycles uses the image without file adjustments (Image.colorGain, Image.colorOffsetB <- Driver.outAlpha (noise))",
            "Surface.baseColor <- Image.outColor (file): Cycles uses the default UV set with exported repeat and offset only, omitting UV settings (Place.rotateUV, Place.uvCoord <- Chooser.outUv (uvChooser))",
        ])
        g.wire("Chooser.outUv", "Image.uvCoord")
        self.assertIn("Image.uvCoord <- Chooser.outUv (uvChooser)", self.read().warnings[1])

    def test_normal_fallbacks_and_successful_height_bake(self):
        g = self.graph
        g.add("Surface", "openPBRSurface")
        g.add("Bump", "bump2d", bumpInterp=2, bumpDepth=1)
        g.wire("Bump.outNormal", "Surface.normalCamera")
        msg = "Surface.normalCamera <- Bump.outNormal (bump2d): "
        self.assertEqual(self.read().warnings, [msg + "the normal network has no usable image. Cycles uses the surface normal"])
        g.file()
        g.wire("Image.outAlpha", "Bump.bumpValue")
        # An object-space map is a native object-space normal map now (kick: tangent_space off, color_to_signed off).
        mat = self.read()
        self.assertEqual(mat.warnings, [])
        self.assertEqual(dict(mat.normal_map.signal.node.inputs)["space"], "object")
        g.attrs["Bump.bumpInterp"] = 0
        # Heights are a native Cycles bump now, with no height-to-normal conversion.
        mat = self.read()
        self.assertEqual(mat.normal_map.signal.node.id, "cycles:bump")
        self.assertEqual(mat.warnings, [])
        g.add("Ramp", "ramp")
        g.wire("Ramp.outAlpha", "Bump.bumpValue")
        g.bakes.add("Ramp.outAlpha")
        mat = self.read()
        self.assertEqual(mat.normal_map.signal.node.id, "cycles:bump")
        self.assertEqual(mat.warnings, ["Bump.bumpValue <- Ramp.outAlpha (ramp): baked, 512 px"])
        self.resolver._height_to_normal.assert_not_called()

    def test_normal_intermediary_and_uv_on_normal_and_legacy_routes(self):
        g = self.graph
        g.add("Surface", "lambert")
        g.file()
        g.add("Node", "samplerInfo")  # no native handler (blendColors is translated since batch B)
        g.add("Place", "place2dTexture", rotateUV=30)
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Image.outColor", "Node.color1")
        g.wire("Node.output", "Surface.normalCamera")
        g.wire("Image.outColor", "Surface.color")
        self.assertEqual(self.read().warnings, [
            "Surface.normalCamera <- Node.output (samplerInfo): Cycles replaces Node with its first usable upstream file Image as a tangent-space normal map",
            "Surface.normalCamera <- Node.output (samplerInfo): Cycles uses the default UV set with exported repeat and offset only, omitting UV settings (Place.rotateUV)",
        ])

    def test_legacy_constant_roughness_transparency_emission_and_missing_color(self):
        g = self.graph
        g.file()
        g.file("Missing", fileTextureName="")
        g.add("Bump", "bump2d")
        for kind, driven in (("lambert", ("diffuse",)), ("blinn", ("eccentricity", "specularRollOff")),
                             ("phong", ("cosinePower",)), ("phongE", ("roughness",))):
            with self.subTest(kind=kind):
                g.add(kind, kind)
                g.wire("Missing.outColor", f"{kind}.color")
                g.wire("Image.outColor", f"{kind}.incandescence")
                g.wire("Image.outColor", f"{kind}.transparency")
                g.wire("Bump.outNormal", f"{kind}.normalCamera")
                for attr in driven:
                    g.wire("Image.outAlpha", f"{kind}.{attr}")
                mat = self.read(kind)
                self.assertEqual(len(mat.warnings), 2 + len(driven) + (kind == "lambert"))
                self.assertEqual(mat.textures["alpha"].scalar_operations, ("mean", "invert"))
                self.assertEqual("emission_color" in mat.textures, kind != "lambert")
                if kind == "lambert":
                    self.assertTrue(any("incandescence" in w and "has no input" in w for w in mat.warnings))
                self.assertTrue(any("has no usable image" in w for w in mat.warnings))
                for attr in driven:
                    self.assertTrue(any(f".{attr} <- " in w and "evaluated Maya" in w for w in mat.warnings))

    def test_legacy_file_parent_transparency_reads_the_image_alpha_as_opacity(self):
        # MtoA exports file.outTransparency -> transparency as opacity = file.a (round 2, kick 27 Nov 2026).
        g = self.graph
        g.file("Image", fileHasAlpha=True)
        g.file("Other")
        for kind in ("lambert", "blinn", "phong", "phongE"):
            with self.subTest(kind=kind):
                g.add(kind, kind)
                g.wire("Image.outTransparency", f"{kind}.transparency")
                mat = self.read(kind)
                alpha = mat.textures["alpha"]
                self.assertEqual((alpha.output, alpha.scalar_operations), ("alpha", ()))
                self.assertEqual((alpha.signal.socket, alpha.signal.kind), ("alpha", "float"))
                self.assertEqual(alpha.path, "/maps/Image.exr")
                # Any other transparency source keeps the colour channels: one minus their mean.
                g.wire("Image.outColor", f"{kind}.transparency")
                self.assertEqual(self.read(kind).textures["alpha"].scalar_operations, ("mean", "invert"))
                g.wire("Other.outTransparency", f"{kind}.transparency")
                self.assertEqual(self.read(kind).textures["alpha"].output, "alpha")

    def test_layered_mask_from_file_parent_transparency_is_not_inverted(self):
        g = self.graph
        mask = self.mix("layeredShader")
        g.file("Mask", fileHasAlpha=True)
        g.wire("Mask.outTransparency", mask)
        factors = [texture.factor for texture in self.read().textures.values() if hasattr(texture, "factor")]
        self.assertTrue(factors)
        for factor in factors:
            self.assertEqual((factor.output, factor.scalar_operations), ("alpha", ()))

    def mix(self, kind):
        g = self.graph
        g.add("Surface", kind, mix=0.3, inputs=[0, 1], **{
            "inputs[0].transparency": (0.4, 0.4, 0.4), "inputs[1].transparency": (0, 0, 0),
        })
        g.add("Lower", "lambert", color=(0.3, 0.2, 1))
        g.add("Upper", "lambert", color=(0.7, 0.2, 0))
        if kind == "aiMixShader":
            lower, upper, mask = "shader1", "shader2", "mix"
        else:
            lower, upper, mask = "inputs[1].color", "inputs[0].color", "inputs[0].transparency"
        g.wire("Lower.outColor", f"Surface.{lower}")
        g.wire("Upper.outColor", f"Surface.{upper}")
        return f"Surface.{mask}"

    def test_mix_mask_cannot_resolve_and_uses_evaluated_constant(self):
        g = self.graph
        mask = self.mix("aiMixShader")
        g.add("Failed", "samplerInfo")
        g.wire("Failed.outputX", mask)
        self.assertEqual(self.read().warnings, [
            "Surface.mix <- Failed.outputX (samplerInfo): the network has no usable file and could not be baked. Cycles uses a constant blend from the evaluated Maya mix",
        ])
        del g.edges["Surface.shader2"]
        self.assertEqual(self.read().warnings, [])  # Both mix slots use the same resolved layer.

    def test_layer_mask_failure_and_bottom_layer_mask(self):
        g = self.graph
        mask = self.mix("layeredShader")
        g.add("Failed", "samplerInfo")
        g.wire("Failed.output", mask)
        g.wire("Failed.output", "Surface.inputs[1].transparency")
        self.assertEqual(self.read().warnings, [
            "Surface.inputs[0].transparency <- Failed.output (samplerInfo): the network has no usable file and could not be baked. Cycles uses a constant blend from the evaluated Maya transparency",
            "Surface.inputs[1].transparency <- Failed.output (samplerInfo): Cycles uses the bottom layer as the opaque base of the blend",
        ])

    def test_failed_composites_and_discarded_normal_layers_name_the_real_fallback(self):
        g = self.graph
        mask = self.mix("aiMixShader")
        for name in ("Image", "NormalLow", "NormalHigh", "Mask"):
            g.file(name)
        g.add("Lower", "surfaceShader", color=(0.3, 0.2, 1))
        g.add("Upper", "surfaceShader", color=(0.7, 0.2, 0))
        g.wire("Image.outColor", "Lower.color")
        g.wire("NormalLow.outColor", "Lower.normalCamera")
        g.wire("NormalHigh.outColor", "Upper.normalCamera")
        g.wire("Mask.outColorR", mask)
        with mock.patch.dict(cm.graph.HANDLERS, file=mock.Mock(return_value=None)):
            mat = self.read()
        self.assertEqual(mat.textures["base_color"].path, "/maps/Image.exr")
        self.assertEqual(mat.normal_map.path, "/maps/NormalHigh.exr")
        self.assertEqual(mat.warnings, [
            "Lower.color <- Image.outColor (file): the albedo composite on Surface failed. Cycles keeps /maps/Image.exr",
            "Surface.mix <- Mask.outColorR (file): mask composites failed (albedo: Cycles keeps /maps/Image.exr)",
            "Lower.normalCamera <- NormalLow.outColor (file): Surface discards this normal layer and keeps /maps/NormalHigh.exr",
            "Surface.mix <- Mask.outColorR (file): Cycles uses /maps/NormalHigh.exr across the surface without blending normals by the mask",
        ])

    def test_successful_composite_warns_only_for_real_mask_and_uv_losses(self):
        g = self.graph
        mask = self.mix("aiMixShader")
        g.add("Mask", "noise")
        g.bakes.add("Mask.outAlpha")
        g.wire("Mask.outAlpha", mask)
        self.resolver.pipeline.composite_masked_png.return_value = Path("/bakes/composite.png")
        self.assertEqual(self.read().warnings, ["Surface.mix <- Mask.outAlpha (noise): baked, 512 px"])
        g.add("Upper", "surfaceShader", incandescence=(1, 0, 0))
        g.add("Lower", "surfaceShader", color=(0.3, 0.2, 1))
        g.file()
        g.add("Place", "place2dTexture", repeatU=2, offsetV=0.5)
        g.wire("Place.outUV", "Image.uvCoord")
        g.wire("Image.outColor", "Lower.color")
        with mock.patch.dict(cm.graph.HANDLERS, file=mock.Mock(return_value=None)):
            self.assertEqual(self.read().warnings, [
                "Lower.color <- Image.outColor (file): the composite samples untransformed images, omitting UV settings (Place.offset, Place.repeatUV)",
                "Surface.mix <- Mask.outAlpha (noise): baked, 512 px",
                "Surface.mix <- Mask.outAlpha (noise): Cycles uses a constant blend at weight 0.3 for emission",
            ])

    def test_recursion_limit_names_the_edge_where_the_child_is_replaced(self):
        g = self.graph
        g.add("Surface", "aiMixShader")
        g.add("Mid", "aiMixShader")
        g.add("Deep", "lambert")
        g.wire("Mid.outColor", "Surface.shader1")
        g.wire("Deep.outColor", "Mid.shader1")
        self.assertEqual(self.read().warnings, [
            "Mid.shader1 <- Deep.outColor (lambert): the shader recursion limit was reached. Cycles uses the default PBR layer",
        ])

    def test_diagnostics_leave_shared_return_values_identical(self):
        g = self.graph
        self.mix("aiMixShader")
        g.file("Image", fileHasAlpha=True)
        g.file("Normal")
        g.wire("Image.outColor", "Lower.color")
        g.wire("Normal.outColor", "Upper.normalCamera")
        for resolve, args in (
            (self.resolver._find_connected_tex_info, ("Lower", "color")),
            (self.resolver._find_connected_normal_info, ("Upper",)),
            (self.resolver._extract_child_pbr, ("Surface",)),
        ):
            with self.subTest(resolve=resolve.__name__):
                trace = {}
                self.assertEqual(resolve(*args), resolve(*args, diagnostics=trace))
                self.assertTrue(trace)

    def test_stage_uses_preview_only_when_native_network_is_missing(self):
        g = self.graph
        g.add("Fallback", "lambert")
        g.add("Quiet", "usdPreviewSurface")
        g.add("Preview", "usdPreviewSurface")
        g.file()
        g.add("Lost", "samplerInfo")
        for shader in ("Fallback", "Quiet", "Preview"):
            g.assigned(shader)
        g.wire("Image.outColor", "Quiet.diffuseColor")
        g.wire("Lost.output", "Preview.diffuseColor")
        g.wire("Image.outAlpha", "Preview.occlusion")
        g.wire("Lost.output", "Fallback.color")
        response, warnings = cm.scene_materials(g)
        self.assertIn("FallbackSG", warnings)

        def surface(connected_attrs):
            shader = mock.Mock()
            shader.GetIdAttr.return_value.Get.return_value = "UsdPreviewSurface"
            shader.GetInput.side_effect = lambda attr: types.SimpleNamespace(
                GetConnectedSource=lambda: attr in connected_attrs,
            )
            material = mock.Mock()
            material.GetSurfaceOutput.return_value.GetConnectedSource.return_value = (
                types.SimpleNamespace(GetPrim=lambda: shader), "surface", None,
            )
            return material

        usd_materials = {"QuietSG": surface({"diffuseColor"}), "PreviewSG": surface({"occlusion"})}
        pxr = types.ModuleType("pxr")
        pxr.UsdShade = types.SimpleNamespace(Shader=lambda shader: shader)
        with mock.patch.dict(sys.modules, {"pxr": pxr}), mock.patch.object(
            cm, "_bound_material", return_value=(True, surface(set())),
        ):
            response.check_previews(mock.Mock(), usd_materials, {})
        self.assertEqual(warnings, {
            "FallbackSG": [
                "FallbackSG.surfaceShader <- Fallback.outColor (lambert): Cycles uses MayaUSD's UsdPreviewSurface because the native surface did not carry over",
                "Fallback.color <- Lost.output (samplerInfo): the connection did not carry over to UsdPreviewSurface. Cycles uses a constant surface input",
            ],
            "PreviewSG": [
                "Preview.diffuseColor <- Lost.output (samplerInfo): the connection did not carry over to UsdPreviewSurface. Cycles uses a constant surface input",
                "Preview.occlusion <- Image.outAlpha (file): Cycles renders UsdPreviewSurface without this input",
            ],
        })

    def test_stage_distinguishes_absent_geometry_from_an_exported_unbound_surface(self):
        g = self.graph
        g.add("Surface", "lambert")
        g.assigned("Surface")
        materials, warnings = cm.scene_materials(g)
        pxr = types.ModuleType("pxr")
        pxr.UsdShade = types.SimpleNamespace()
        with mock.patch.dict(sys.modules, {"pxr": pxr}), mock.patch.object(
            cm, "_bound_material", side_effect=[(False, None), (True, None)],
        ):
            materials.check_previews(mock.Mock(), {}, {})
            self.assertEqual(warnings, {})
            materials.check_previews(mock.Mock(), {}, {})
        self.assertEqual(warnings, {"SurfaceSG": [
            "SurfaceSG.surfaceShader <- Surface.outColor (lambert): no usable USD surface was exported. Cycles uses the default surface",
        ]})

    def test_displacement_fallback_reports_the_connection_and_the_surface_left_in_place(self):
        g = self.graph
        g.add("Surface", "lambert")
        g.assigned("Surface")
        g.add("Disp", "displacementShader")
        g.file(fileTextureName="")
        g.wire("Disp.displacement", "SurfaceSG.displacementShader")
        g.wire("Image.outAlpha", "Disp.displacement")
        materials, warnings = cm.scene_materials(g)
        self.assertIsNone(materials["SurfaceSG"].displacement)
        self.assertEqual(warnings, {"SurfaceSG": [
            "Disp.displacement <- Image.outAlpha (file): Image.fileTextureName is empty. Cycles leaves the surface in place",
        ]})

    def test_unassigned_material_and_volume_shader_are_quiet(self):
        g = self.graph
        g.add("Orphan", "openPBRSurface")
        g.add("Volume", "volumeShader")
        g.add("UnusedSG", "shadingEngine")
        g.file(fileTextureName="")
        g.wire("Image.outColor", "Orphan.baseColor")
        g.wire("Orphan.outColor", "UnusedSG.surfaceShader")
        g.wire("Volume.outColor", "UnusedSG.volumeShader")
        g.add("Assigned", "standardSurface")
        sg = g.assigned("Assigned")
        g.wire("Volume.outColor", f"{sg}.volumeShader")
        self.assertEqual(cm.scene_materials(g)[1], {})


class _FakePath(str):
    def AppendChild(self, child):
        return _FakePath(f"{self}/{child}")


class _FakePort:
    def __init__(self, owner, name):
        self.owner = owner
        self.name = name
        self.value = None
        self.source = None

    def Set(self, value):
        self.value = value

    def ConnectToSource(self, source):
        self.source = source


class _FakeShader:
    def __init__(self, path):
        self.path = path
        self.id = None
        self.inputs = {}
        self.outputs = {}

    def CreateIdAttr(self, node_id):
        self.id = node_id

    def CreateInput(self, name, _type):
        return self.inputs.setdefault(name, _FakePort(self, name))

    def CreateOutput(self, name, _type):
        return self.outputs.setdefault(name, _FakePort(self, name))

    def GetPath(self):
        return self.path


class _FakeMaterialPrim:
    def __init__(self, name):
        self._name = name
        self._path = _FakePath(f"/Materials/{name}")
        self.surface_outputs = {}
        self.shaders = {}

    def IsA(self, _kind):
        return True

    def GetName(self):
        return self._name

    def GetPath(self):
        return self._path

    def CreateSurfaceOutput(self, context):
        return self.surface_outputs.setdefault(context, _FakePort(self, f"surface:{context}"))


class UnlitShaderTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)

    def _author(self, name, material):
        prim = _FakeMaterialPrim(name)
        stage = types.SimpleNamespace(Traverse=lambda: [prim])

        def define_shader(_stage, path):
            shader = _FakeShader(path)
            prim.shaders[path.rsplit("/", 1)[-1]] = shader
            return shader

        pxr = types.ModuleType("pxr")
        pxr.Sdf = types.SimpleNamespace(
            ValueTypeNames=types.SimpleNamespace(
                Bool="bool", Int="int", Float="float", Color3f="color3f",
                IntArray="int[]", Asset="asset", String="string", Token="token",
            ),
            AssetPath=lambda path: path,
        )
        pxr.Vt = types.SimpleNamespace(IntArray=list)
        pxr.UsdShade = types.SimpleNamespace(
            Material=lambda p: p,
            Shader=types.SimpleNamespace(Define=define_shader),
        )
        with mock.patch.dict(sys.modules, {"pxr": pxr}):
            done = cm.author_networks(stage, {name: material})
        return prim, done

    def test_constant_color_and_no_reduced_warning(self):
        g = self.graph
        g.add("FlatSurf", "surfaceShader", outColor=(0.8, 0.2, 0.1), outTransparency=(0.0, 0.0, 0.0))
        g.add("FlatAi", "aiFlat", color=(0.1, 0.6, 0.3))
        surf_sg = g.assigned("FlatSurf")
        flat_sg = g.assigned("FlatAi")
        materials, warnings = cm.scene_materials(g)
        self.assertEqual(warnings, {})
        self.assertIn("surfaceShader", cm._NATIVE_SHADERS)
        self.assertIn("aiFlat", cm._NATIVE_SHADERS)

        surf = materials[surf_sg]
        self.assertTrue(surf.unlit)
        self.assertEqual(surf.params, {"color": (0.8, 0.2, 0.1), "alpha": 1.0})
        self.assertEqual(surf.textures, {})

        flat = materials[flat_sg]
        self.assertTrue(flat.unlit)
        self.assertEqual(flat.params, {"color": (0.1, 0.6, 0.3), "alpha": 1.0})
        self.assertEqual(flat.textures, {})

        prim, done = self._author(flat_sg, flat)
        self.assertEqual(done[flat_sg], f"/Materials/{flat_sg}/CyclesEmission")
        emission = prim.shaders["CyclesEmission"]
        self.assertEqual(emission.id, "cycles:emission")
        self.assertEqual(emission.inputs["color"].value, (0.1, 0.6, 0.3))
        self.assertEqual(emission.inputs["strength"].value, 1.0)
        self.assertEqual(emission.inputs["silica:emission_sampling"].value, "none")
        self.assertIs(prim.surface_outputs["cycles"].source, emission.outputs["Emission"])

    def test_connected_color_goes_through_shared_graph_translator(self):
        g = self.graph
        g.file("Paint", colorSpace="sRGB")
        g.add("Reverse", "reverse")
        g.wire("Paint.outColor", "Reverse.input")
        for name, kind, attr in (("SurfTex", "surfaceShader", "outColor"), ("FlatTex", "aiFlat", "color")):
            with self.subTest(kind=kind):
                g.add(name, kind, **{attr: (0.0, 0.0, 0.0)})
                g.wire("Reverse.output", f"{name}.{attr}")
                mat = cm.read_material(g, name)
                self.assertTrue(mat.unlit)
                self.assertEqual(mat.warnings, [])
                self.assertIn("color", mat.textures)
                self.assertIsNotNone(mat.textures["color"].signal)
                prim, _ = self._author(f"{name}SG", mat)
                emission = prim.shaders["CyclesEmission"]
                self.assertIsNotNone(emission.inputs["color"].source)
                self.assertEqual(emission.inputs["strength"].value, 1.0)
                self.assertEqual(emission.inputs["silica:emission_sampling"].value, "none")

    def test_surface_shader_transparency_constant_and_textured(self):
        g = self.graph
        g.add("Semi", "surfaceShader", outColor=(0.2, 0.3, 0.9), outTransparency=(0.5, 0.5, 0.5))
        mat = cm.read_material(g, "Semi")
        self.assertTrue(mat.unlit)
        self.assertEqual(mat.warnings, [])
        self.assertAlmostEqual(mat.params["alpha"], 0.5)

        prim, done = self._author("SemiSG", mat)
        self.assertEqual(done["SemiSG"], "/Materials/SemiSG/CyclesMix")
        mix = prim.shaders["CyclesMix"]
        emission = prim.shaders["CyclesEmission"]
        transparent = prim.shaders["CyclesTransparent"]
        self.assertEqual(mix.id, "cycles:mix_closure")
        self.assertEqual(transparent.id, "cycles:transparent_bsdf")
        self.assertAlmostEqual(mix.inputs["fac"].value, 0.5)
        self.assertIs(mix.inputs["closure1"].source, transparent.outputs["BSDF"])
        self.assertIs(mix.inputs["closure2"].source, emission.outputs["emission"])
        self.assertEqual(mix.inputs["silica:emission_sampling"].value, "none")
        self.assertIs(prim.surface_outputs["cycles"].source, mix.outputs["Closure"])

        # Connected RGB transparency -> mean + invert.
        g.file("Mask", fileHasAlpha=True)
        g.wire("Mask.outColor", "Semi.outTransparency")
        tex_mat = cm.read_material(g, "Semi")
        self.assertEqual(tex_mat.warnings, [])
        self.assertEqual(tex_mat.textures["alpha"].scalar_operations, ("mean", "invert"))
        tex_prim, _ = self._author("SemiTexSG", tex_mat)
        self.assertIsNotNone(tex_prim.shaders["CyclesMix"].inputs["fac"].source)

        # Connected file.outTransparency -> image alpha directly (no invert), matching MtoA.
        g.wire("Mask.outTransparency", "Semi.outTransparency")
        file_tr = cm.read_material(g, "Semi")
        self.assertEqual(file_tr.warnings, [])
        self.assertEqual((file_tr.textures["alpha"].output, file_tr.textures["alpha"].scalar_operations), ("alpha", ()))

    def test_unsupported_unlit_connections_warn_without_reduced_bsdf_warning(self):
        g = self.graph
        g.file("Glow")
        g.add("Surf", "surfaceShader", outColor=(0.5, 0.5, 0.5), outTransparency=(0.0, 0.0, 0.0))
        g.wire("Glow.outColor", "Surf.outGlowColor")
        sg = g.assigned("Surf")
        _, warnings = cm.scene_materials(g)
        self.assertEqual(warnings[sg], [
            "Surf.outGlowColor <- Glow.outColor (file): the Cycles shader has no input for this connection",
        ])


class DiffuseRoughnessTests(unittest.TestCase):
    def setUp(self):
        self.graph = Graph()
        resolver = fake_resolver(self.graph)
        self.resolver = resolver.__enter__()
        self.addCleanup(resolver.__exit__, None, None, None)

    def _author(self, name, material):
        prim = _FakeMaterialPrim(name)
        stage = types.SimpleNamespace(Traverse=lambda: [prim])

        def define_shader(_stage, path):
            shader = _FakeShader(path)
            prim.shaders[path.rsplit("/", 1)[-1]] = shader
            return shader

        pxr = types.ModuleType("pxr")
        pxr.Sdf = types.SimpleNamespace(
            ValueTypeNames=types.SimpleNamespace(
                Bool="bool", Int="int", Float="float", Color3f="color3f",
                IntArray="int[]", Asset="asset", String="string", Token="token",
            ),
            AssetPath=lambda path: path,
        )
        pxr.Vt = types.SimpleNamespace(IntArray=list)
        pxr.UsdShade = types.SimpleNamespace(
            Material=lambda p: p,
            Shader=types.SimpleNamespace(Define=define_shader),
        )
        with mock.patch.dict(sys.modules, {"pxr": pxr}):
            done = cm.author_networks(stage, {name: material})
        return prim, done

    def test_standard_constant_negated_and_zero_stays_zero(self):
        import math

        g = self.graph
        for kind in ("aiStandardSurface", "standardSurface"):
            with self.subTest(kind=kind):
                rough = g.add(f"{kind}Rough", kind, diffuseRoughness=0.6, transmission=0.0)
                mat = cm.read_material(g, rough)
                self.assertAlmostEqual(mat.params["diffuse_roughness"], -0.6)
                prim, _ = self._author(f"{kind}RoughSG", mat)
                self.assertAlmostEqual(prim.shaders["CyclesPrincipled"].inputs["diffuse_roughness"].value, -0.6)

                zero = g.add(f"{kind}Zero", kind, diffuseRoughness=0.0, transmission=0.0)
                mat0 = cm.read_material(g, zero)
                self.assertEqual(mat0.params["diffuse_roughness"], 0.0)
                self.assertEqual(math.copysign(1.0, mat0.params["diffuse_roughness"]), 1.0)
                prim0, _ = self._author(f"{kind}ZeroSG", mat0)
                authored0 = prim0.shaders["CyclesPrincipled"].inputs["diffuse_roughness"].value
                self.assertEqual(authored0, 0.0)
                self.assertEqual(math.copysign(1.0, authored0), 1.0)

                neg = g.add(f"{kind}Neg", kind, diffuseRoughness=-0.2)
                self.assertEqual(cm.read_material(g, neg).params["diffuse_roughness"], 0.0)

    def test_openpbr_stays_positive(self):
        g = self.graph
        g.add("OpenPbr", "openPBRSurface", baseDiffuseRoughness=0.6, transmissionWeight=0.0)
        mat = cm.read_material(g, "OpenPbr")
        self.assertAlmostEqual(mat.params["diffuse_roughness"], 0.6)
        prim, _ = self._author("OpenPbrSG", mat)
        self.assertAlmostEqual(prim.shaders["CyclesPrincipled"].inputs["diffuse_roughness"].value, 0.6)

        g.add("OpenPbrZero", "openPBRSurface", baseDiffuseRoughness=0.0)
        self.assertEqual(cm.read_material(g, "OpenPbrZero").params["diffuse_roughness"], 0.0)

    def test_textured_standard_negates_and_openpbr_does_not(self):
        g = self.graph
        g.file("RoughMap", colorSpace="Raw", fileHasAlpha=True)
        for kind in ("standardSurface", "aiStandardSurface"):
            with self.subTest(kind=kind):
                shader = g.add(f"{kind}Tex", kind, diffuseRoughness=0.0, transmission=0.0)
                g.wire("RoughMap.outAlpha", f"{shader}.diffuseRoughness")
                mat = cm.read_material(g, shader)
                self.assertEqual(mat.warnings, [])
                self.assertEqual(mat.textures["diffuse_roughness"].scalar_operations, ("negate",))
                prim, _ = self._author(f"{kind}TexSG", mat)
                principled = prim.shaders["CyclesPrincipled"]
                negate = prim.shaders["Negate_diffuse_roughness"]
                self.assertEqual(negate.id, "cycles:math")
                self.assertEqual(negate.inputs["math_type"].value, "multiply")
                self.assertEqual(negate.inputs["value2"].value, -1.0)
                self.assertIsNotNone(negate.inputs["value1"].source)
                self.assertIs(principled.inputs["diffuse_roughness"].source, negate.outputs["value"])

        # OpenPBR textured baseDiffuseRoughness stays positive (no multiply -1 node).
        g.add("OpenPbrTex", "openPBRSurface", baseDiffuseRoughness=0.0, transmissionWeight=0.0)
        g.wire("RoughMap.outAlpha", "OpenPbrTex.baseDiffuseRoughness")
        openpbr_mat = cm.read_material(g, "OpenPbrTex")
        self.assertEqual(openpbr_mat.warnings, [])
        self.assertEqual(openpbr_mat.textures["diffuse_roughness"].scalar_operations, ())
        openpbr_prim, _ = self._author("OpenPbrTexSG", openpbr_mat)
        self.assertNotIn("Negate_diffuse_roughness", openpbr_prim.shaders)
        self.assertIsNotNone(openpbr_prim.shaders["CyclesPrincipled"].inputs["diffuse_roughness"].source)

    def test_legacy_and_preview_surface_never_negative(self):
        g = self.graph
        g.add("PlainLambert", "lambert")
        self.assertEqual(cm.read_material(g, "PlainLambert").params["diffuse_roughness"], 0.0)
        g.add("Preview", "usdPreviewSurface")
        self.assertIsNone(cm.read_material(g, "Preview"))


if __name__ == "__main__":
    unittest.main()
