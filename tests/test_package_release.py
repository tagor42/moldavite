"""Pure-Python unit tests for the binary release tooling (package-release.py, packaging/).

Covers:
- fake otool parsing and LC_RPATH relocation plan;
- developer-path scanner (LC_LOAD_DYLIB, LC_ID_DYLIB, LC_RPATH) and ad-hoc re-signing / codesign verify;
- manifest assembly and USD version resolution;
- licence gathering across install-maya/license, cycles/lib/macos_arm64/<lib>, and mayahydra/licenses;
- exclusion list, `--verify <staged dir>`, `--forbid` and the archive;
- shell scripts on fake trees: install-maya-module.zsh without SDK headers, install.zsh and
  uninstall.zsh against a fake Maya / MayaUSD / preferences folder (no Maya is started).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from unittest.mock import patch
from contextlib import redirect_stderr, redirect_stdout

ROOT = Path(__file__).resolve().parents[1]
ZSH = shutil.which("zsh")

SPEC = importlib.util.spec_from_file_location("package_release", ROOT / "package-release.py")
pr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pr)

DEV = "/Users/dev"  # a placeholder developer home in fake load commands

FAKE_OTOOL_L_HDCYCLES = """\
hydra/hdCycles.dylib:
\t@rpath/hdCycles.dylib (compatibility version 0.0.0, current version 0.0.0)
\t@rpath/libusd_hd.dylib (compatibility version 0.0.0, current version 0.0.0)
\t@rpath/libOpenImageIO.dylib (compatibility version 3.1.0, current version 3.1.16)
\t/usr/lib/libc++.1.dylib (compatibility version 1.0.0, current version 1500.65.0)
"""

FAKE_OTOOL_D_HDCYCLES = """\
hydra/hdCycles.dylib:
@rpath/hdCycles.dylib
"""

FAKE_OTOOL_LOAD_CMDS_HDCYCLES = f"""\
Load command 12
          cmd LC_LOAD_DYLIB
      cmdsize 56
         name @rpath/libOpenImageIO.dylib (offset 24)
Load command 13
          cmd LC_RPATH
      cmdsize 80
         path {DEV}/silica-build/cycles/cycles/lib/macos_arm64/openimageio/lib (offset 12)
Load command 14
          cmd LC_RPATH
      cmdsize 64
         path {DEV}/silica-build/cycles/maya-usd-sdk/lib (offset 12)
Load command 15
          cmd LC_RPATH
      cmdsize 40
         path /opt/homebrew/lib (offset 12)
"""

MAYAUSD_VERSION_DIR = "0.38.0_202610071136-3abe23c"


def _make_fake_sources(work: Path, *, with_pxr_h: bool = True, with_macho: bool = False) -> tuple[Path, Path, Path]:
    """A fake repository checkout, Cycles build and MayaHydra install; returns (source, cycles, mayahydra)."""
    source = work / "checkout"
    source.mkdir()
    for name in pr.PACKAGE_FILES:
        src_real = ROOT / name
        if src_real.is_file():
            shutil.copy2(src_real, source / name)
        else:
            (source / name).write_text("#!/bin/zsh\n", encoding="utf-8")
    (source / "packaging").mkdir()
    for name in pr.RELEASE_SCRIPTS:
        shutil.copy2(ROOT / "packaging" / name, source / "packaging" / name)
    for directory in pr.PACKAGE_DIRS:
        (source / directory).mkdir()
        (source / directory / "sample.py").write_text("x = 1\n", encoding="utf-8")
    # Excluded files inside plugin source tree
    (source / "maya_scripts" / "__pycache__").mkdir()
    (source / "maya_scripts" / "__pycache__" / "sample.cpython-313.pyc").write_bytes(b"pyc")
    (source / "maya_scripts" / "bench_speed.py").write_text("pass\n", encoding="utf-8")
    (source / "maya_scripts" / "benchmark_old.py").write_text("pass\n", encoding="utf-8")
    (source / "maya_scripts" / "fix.patch").write_text("diff\n", encoding="utf-8")
    (source / "maya_scripts" / ".DS_Store").write_bytes(b"ds")
    (source / "tests").mkdir()
    (source / "tests" / "test_foo.py").write_text("pass\n", encoding="utf-8")
    (source / "spike").mkdir()
    (source / "spike" / "note.md").write_text("hi\n", encoding="utf-8")
    (source / ".cursor_runs").mkdir()
    (source / ".cursor_runs" / "log.txt").write_text("log\n", encoding="utf-8")

    cycles = work / "cycles-build"
    install_maya = cycles / "install-maya"
    (install_maya / "hydra").mkdir(parents=True)
    (install_maya / "lib").mkdir(parents=True)
    (install_maya / "bin").mkdir(parents=True)
    (install_maya / "license").mkdir(parents=True)
    (install_maya / ".DS_Store").write_bytes(b"ds")

    payload = b"\xcf\xfa\xed\xfe\x00\x00\x00\x00" if with_macho else b"stub\n"
    (install_maya / "silica-cycles-render").write_bytes(payload)
    (install_maya / "hydra" / "hdCycles.dylib").write_bytes(payload)
    (install_maya / "hydra" / "silicaSceneIndex.dylib").write_bytes(payload)
    (install_maya / "lib" / "libOpenImageIO.dylib").write_bytes(payload)
    (install_maya / "bin" / "oiiotool").write_bytes(payload)
    (install_maya / "license" / "Apache2-license.txt").write_text("Apache 2.0\n", encoding="utf-8")
    (install_maya / "license" / "MIT-license.txt").write_text("MIT\n", encoding="utf-8")

    if with_pxr_h:
        pxr = cycles / "maya-usd-sdk" / "include" / "pxr"
        pxr.mkdir(parents=True)
        (pxr / "pxr.h").write_text(
            "#define PXR_MAJOR_VERSION 0\n"
            "#define PXR_MINOR_VERSION 25\n"
            "#define PXR_PATCH_VERSION 11\n",
            encoding="utf-8",
        )

    mayahydra = work / "mayahydra-build" / "install"
    (mayahydra / "lib" / "maya").mkdir(parents=True)
    (mayahydra / "licenses").mkdir(parents=True)
    (mayahydra / "include" / "hvt" / "resources" / "shaders").mkdir(parents=True)
    (mayahydra / "lib" / "libmayaHydraLib.dylib").write_bytes(payload)
    (mayahydra / "lib" / "libhvt.0.26.05.dylib").write_bytes(payload)
    (mayahydra / "lib" / "libhvt.dylib").symlink_to("libhvt.0.26.05.dylib")
    (mayahydra / "lib" / "maya" / "mayaHydra.bundle").write_bytes(payload)
    (mayahydra / "mayaHydra.mod").write_text(f"+ MAYAHYDRA 0.8.3 {DEV}/mayahydra/install\n", encoding="utf-8")
    (mayahydra / ".DS_Store").write_bytes(b"ds")
    (mayahydra / "licenses" / "maya-hydra-LICENSE.md").write_text("Apache 2.0 MayaHydra\n", encoding="utf-8")
    (mayahydra / "licenses" / "hydra-viewport-toolbox-LICENSE").write_text("Apache 2.0 HVT\n", encoding="utf-8")
    (mayahydra / "include" / "hvt" / "resources" / "shaders" / "matcap.png.license").write_text("Apache 2.0 matcap\n", encoding="utf-8")
    (mayahydra / "silica-mayahydra.json").write_text(json.dumps({
        "mayahydra": "0.8.3",
        "source": "v0.8.3 422d08ae",
        "maya": "2027.3.0.2358",
        "mayausd_version": "0.38.0",
        "mayausd_lib": "/Applications/Autodesk/mayausd/maya2027/0.38.0_202610071136-3abe23c/mayausd/MayaUSD/lib",
        "usd_version": "0.25.11",
    }, indent=2), encoding="utf-8")

    return source, cycles, mayahydra


def _stage(work: Path, staged_name: str = "staged", *, with_pxr_h: bool = False, mayahydra: bool = True, **kw) -> tuple[Path, Path]:
    source, cycles, mh = _make_fake_sources(work, with_pxr_h=with_pxr_h)
    staged = work / staged_name
    options = dict(version="1.2.3", git_commit="abc1234", build_date="2026-12-01T12:00:00Z")
    options.update(kw)
    with redirect_stdout(io.StringIO()):
        pr.stage(staged, root=source, cycles_dir=cycles, mayahydra_dir=mh, include_mayahydra=mayahydra, **options)
    return staged, source


class OtoolAndRpathPlanTests(unittest.TestCase):
    def test_parse_otool_outputs(self):
        deps = pr.parse_otool_deps(FAKE_OTOOL_L_HDCYCLES)
        self.assertEqual(deps, [
            "@rpath/hdCycles.dylib",
            "@rpath/libusd_hd.dylib",
            "@rpath/libOpenImageIO.dylib",
            "/usr/lib/libc++.1.dylib",
        ])
        self.assertEqual(pr.parse_otool_id(FAKE_OTOOL_D_HDCYCLES), "@rpath/hdCycles.dylib")
        self.assertIsNone(pr.parse_otool_id("silica-cycles-render:\n"))
        rpaths = pr.parse_otool_rpaths(FAKE_OTOOL_LOAD_CMDS_HDCYCLES)
        self.assertEqual(rpaths, [
            f"{DEV}/silica-build/cycles/cycles/lib/macos_arm64/openimageio/lib",
            f"{DEV}/silica-build/cycles/maya-usd-sdk/lib",
            "/opt/homebrew/lib",
        ])

    def test_rpath_plan_for_hydra_and_non_hydra(self):
        rpaths = pr.parse_otool_rpaths(FAKE_OTOOL_LOAD_CMDS_HDCYCLES)
        delete_list, add_list = pr.plan_rpath_changes(Path("cycles/install-maya/hydra/hdCycles.dylib"), rpaths)
        self.assertEqual(delete_list, rpaths)
        self.assertEqual(add_list, ["@loader_path/../lib"])

        # Already has @loader_path/../lib -> do not add duplicate
        delete_list, add_list = pr.plan_rpath_changes(
            Path("cycles/install-maya/hydra/silicaSceneIndex.dylib"),
            [f"{DEV}/sdk/lib", "@loader_path/../lib"],
        )
        self.assertEqual(delete_list, [f"{DEV}/sdk/lib"])
        self.assertEqual(add_list, [])

        # MayaHydra keeps its absolute MayaUSD / Maya rpaths (policy of build-mayahydra.zsh) and
        # only loses developer paths
        mh_rpaths = [
            "@loader_path",
            "/tmp/build-lib",
            "/private/tmp/other",
            "/usr/local/lib",
            "/Applications/Autodesk/mayausd/maya2027/0.38.0_abc/mayausd/USD/lib",
            "/Applications/Autodesk/maya2027/Maya.app/Contents/MacOS",
        ]
        delete_list, add_list = pr.plan_rpath_changes(Path("mayahydra/lib/libmayaHydraLib.dylib"), mh_rpaths)
        self.assertEqual(delete_list, ["/tmp/build-lib", "/private/tmp/other", "/usr/local/lib"])
        self.assertEqual(add_list, [])

    def test_developer_path_scanner(self):
        for prefix in ("/Users/a/b", "/tmp/x", "/private/tmp/y", "/opt/homebrew/lib/z", "/usr/local/lib/w"):
            self.assertTrue(pr.is_developer_path(prefix), prefix)
        for allowed in (
            "@rpath/libOpenImageIO.dylib",
            "@loader_path/../lib",
            "@executable_path/../Frameworks/Python.framework/Versions/3.13/Python",
            "/usr/lib/libSystem.B.dylib",
            "/System/Library/Frameworks/Metal.framework/Metal",
            "/Applications/Autodesk/maya2027/Maya.app/Contents/MacOS",
        ):
            self.assertFalse(pr.is_developer_path(allowed), allowed)

        findings = pr.scan_developer_paths(
            deps=[f"{DEV}/libbad.dylib", "@rpath/libgood.dylib", "/opt/homebrew/lib/libfoo.dylib"],
            dylib_id=f"{DEV}/libbad.dylib",
            current_rpaths=["@loader_path", "/private/tmp/build"],
        )
        self.assertEqual(findings["id_dylib"], [f"{DEV}/libbad.dylib"])
        self.assertEqual(findings["load_dylib"], ["/opt/homebrew/lib/libfoo.dylib"])
        self.assertEqual(findings["rpath"], ["/private/tmp/build"])

    def test_relocate_macho_runs_install_name_tool_and_resigns_only_modified(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        hydra_bin = work / "hdCycles.dylib"
        hydra_bin.write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")
        lib_bin = work / "libOpenImageIO.dylib"
        lib_bin.write_bytes(b"\xcf\xfa\xed\xfe\x00\x00\x00\x00")

        calls: list[tuple[str, ...]] = []
        state = {
            str(hydra_bin): {
                "L": FAKE_OTOOL_L_HDCYCLES,
                "D": FAKE_OTOOL_D_HDCYCLES,
                "l": FAKE_OTOOL_LOAD_CMDS_HDCYCLES,
            },
            str(lib_bin): {
                "L": "libOpenImageIO.dylib:\n\t@rpath/libOpenImageIO.dylib (compatibility version 3.1.0, current version 3.1.16)\n",
                "D": "libOpenImageIO.dylib:\n@rpath/libOpenImageIO.dylib\n",
                "l": "Load command 10\n  cmd LC_RPATH\n  path @loader_path (offset 12)\n",
            },
        }

        def fake_run(*args: str) -> str:
            calls.append(args)
            if args[0] == "otool":
                flag = args[3]
                target = args[4]
                return state[target][flag.lstrip("-")]
            if args[0] == "install_name_tool":
                target = args[-1]
                # Simulate updated rpath state after install_name_tool
                state[target]["l"] = "Load command 13\n  cmd LC_RPATH\n  path @loader_path/../lib (offset 12)\n"
                return ""
            if args[0] == "codesign":
                return ""
            raise AssertionError(f"Unexpected command: {args}")

        with patch.object(pr, "run", side_effect=fake_run):
            changed_hydra = pr.relocate_macho(hydra_bin, Path("cycles/install-maya/hydra/hdCycles.dylib"))
            changed_lib = pr.relocate_macho(lib_bin, Path("cycles/install-maya/lib/libOpenImageIO.dylib"))
            pr.verify_macho(hydra_bin, Path("cycles/install-maya/hydra/hdCycles.dylib"))
            pr.verify_macho(lib_bin, Path("cycles/install-maya/lib/libOpenImageIO.dylib"))

        self.assertTrue(changed_hydra)
        self.assertFalse(changed_lib)
        install_calls = [c for c in calls if c[0] == "install_name_tool"]
        self.assertEqual(len(install_calls), 1)
        self.assertIn("-delete_rpath", install_calls[0])
        self.assertIn("/opt/homebrew/lib", install_calls[0])
        self.assertIn("-add_rpath", install_calls[0])
        self.assertIn("@loader_path/../lib", install_calls[0])
        resign_calls = [c for c in calls if c[:3] == ("codesign", "--force", "--sign")]
        self.assertEqual(resign_calls, [("codesign", "--force", "--sign", "-", str(hydra_bin))])
        verify_calls = [c for c in calls if c[:2] == ("codesign", "--verify")]
        self.assertEqual(len(verify_calls), 2)


class ForbiddenSymbolTests(unittest.TestCase):
    def test_find_forbidden_symbols(self):
        out = ("0000000000001000 T _heif_context_alloc\n0000000000002000 S _aom_codec_av1_dx_algo\n"
               "0000000000003000 T __ZN11OpenImageIO4v3_16xxhash5XXH32EPKvmj\n\n")
        self.assertEqual(pr.find_forbidden_symbols(out), ["_heif_context_alloc", "_aom_codec_av1_dx_algo"])
        self.assertEqual(pr.find_forbidden_symbols("0000000000003000 T _OIIO_ok\n"), [])


class LicenceGatheringTests(unittest.TestCase):
    def test_gather_staged_third_party_licences(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, cycles, mayahydra = _make_fake_sources(work)
        source_licences = source / "licenses" / "third-party"
        source_licences.mkdir(parents=True)
        (source_licences / "BSD-2-Clause.txt").write_text("BSD text\n", encoding="utf-8")
        (source_licences / "COPYRIGHTS.md").write_text("attributions\n", encoding="utf-8")
        (source_licences / ".DS_Store").write_bytes(b"metadata")

        stage_dir = work / "stage"
        inventory = pr.gather_licences(stage_dir, source, cycles / "install-maya", mayahydra)
        self.assertEqual(inventory["third_party"], [
            "licenses/third-party/BSD-2-Clause.txt",
            "licenses/third-party/COPYRIGHTS.md",
        ])
        for name, expected in (("BSD-2-Clause.txt", "BSD text\n"), ("COPYRIGHTS.md", "attributions\n")):
            self.assertEqual((stage_dir / "licenses" / "third-party" / name).read_text(), expected)
        self.assertFalse((stage_dir / "licenses" / "third-party" / ".DS_Store").exists())

    def test_gather_licences_on_fake_tree(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, cycles, mayahydra = _make_fake_sources(work)
        libs_dir = cycles / "cycles" / "lib" / "macos_arm64"

        # 1. Root-level LICENSE file
        (libs_dir / "openimageio").mkdir(parents=True)
        (libs_dir / "openimageio" / "LICENSE.md").write_text("OIIO Apache-2.0\n", encoding="utf-8")
        # 2. share/doc licence file
        (libs_dir / "openexr" / "share" / "doc" / "openexr").mkdir(parents=True)
        (libs_dir / "openexr" / "share" / "doc" / "openexr" / "COPYING").write_text("OpenEXR BSD-3\n", encoding="utf-8")
        # 3. Next to headers (*.license and LICENSE.txt), plus regular header that must be ignored
        (libs_dir / "embree" / "include" / "embree4").mkdir(parents=True)
        (libs_dir / "embree" / "include" / "embree4" / "rtcore.h").write_text("// code\n", encoding="utf-8")
        (libs_dir / "embree" / "include" / "embree4" / "LICENSE.txt").write_text("Embree Apache-2.0\n", encoding="utf-8")
        (libs_dir / "embree" / "include" / "embree4" / "extra.h.license").write_text("extra\n", encoding="utf-8")
        # 4. Bundled lib with no standalone licence file
        (libs_dir / "imath" / "include" / "Imath").mkdir(parents=True)
        (libs_dir / "imath" / "include" / "Imath" / "ImathVec.h").write_text("// header\n", encoding="utf-8")
        # 5. Unbundled lib (must not be gathered)
        (libs_dir / "ffmpeg").mkdir(parents=True)
        (libs_dir / "ffmpeg" / "LICENSE").write_text("GPL\n", encoding="utf-8")

        stage_dir = work / "stage"
        stage_dir.mkdir()
        inv = pr.gather_licences(
            stage_dir,
            root=source,
            cycles_install=cycles / "install-maya",
            mayahydra_dir=mayahydra,
            cycles_libs_dir=libs_dir,
        )

        self.assertEqual(inv["notices"], "licenses/THIRD_PARTY_NOTICES.md")
        self.assertTrue((stage_dir / "licenses" / "THIRD_PARTY_NOTICES.md").is_file())
        self.assertEqual(sorted(inv["cycles"]), [
            "licenses/cycles/Apache2-license.txt",
            "licenses/cycles/MIT-license.txt",
        ])
        self.assertEqual(sorted(inv["mayahydra"]), [
            "licenses/mayahydra/hydra-viewport-toolbox-LICENSE",
            "licenses/mayahydra/matcap.png.license",
            "licenses/mayahydra/maya-hydra-LICENSE.md",
        ])
        self.assertEqual(inv["libs"]["openimageio"], ["licenses/libs/openimageio/LICENSE.md"])
        self.assertEqual(inv["libs"]["openexr"], ["licenses/libs/openexr/share/doc/openexr/COPYING"])
        self.assertEqual(sorted(inv["libs"]["embree"]), [
            "licenses/libs/embree/include/embree4/LICENSE.txt",
            "licenses/libs/embree/include/embree4/extra.h.license",
        ])
        self.assertIn("imath", inv["libs_without_files"])
        self.assertNotIn("ffmpeg", inv["libs"])
        self.assertFalse((stage_dir / "licenses" / "libs" / "ffmpeg").exists())

    def test_gather_licences_without_mayahydra(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, cycles, _mayahydra = _make_fake_sources(work)
        stage_dir = work / "stage"
        inv = pr.gather_licences(stage_dir, source, cycles / "install-maya", None)
        self.assertEqual(inv["mayahydra"], [])
        self.assertFalse((stage_dir / "licenses" / "mayahydra").exists())


class ManifestExclusionAndVerifyTests(unittest.TestCase):
    def test_stage_manifest_exclusions_and_verify(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        # Without pxr.h, USD version falls back to silica-mayahydra.json
        staged, _source = _stage(work, with_pxr_h=False)
        plugin = staged / "Moldavite"

        # Layout
        for rel in ("install.zsh", "uninstall.zsh", "INSTALL.md", "Moldavite/LICENSE", "Moldavite/NOTICE",
                    "Moldavite/README.md", "Moldavite/THIRD_PARTY_NOTICES.md", "Moldavite/install-maya-module.zsh",
                    "Moldavite/launch-maya-silica.zsh", "Moldavite/silica-render-queue.py",
                    "Moldavite/maya_scripts/sample.py", "Moldavite/rendererDesc/sample.py", "Moldavite/icons/sample.py",
                    "cycles/install-maya/silica-cycles-render", "cycles/install-maya/hydra/hdCycles.dylib",
                    "mayahydra/silica-mayahydra.json", "licenses/THIRD_PARTY_NOTICES.md"):
            self.assertTrue((staged / rel).is_file(), rel)
        self.assertTrue(os.access(staged / "install.zsh", os.X_OK))
        self.assertTrue(os.access(staged / "uninstall.zsh", os.X_OK))

        # Excluded files never reach the staged tree
        self.assertEqual(pr.find_excluded_paths(staged), [])
        self.assertFalse((plugin / "tests").exists())
        self.assertFalse((plugin / "spike").exists())
        self.assertFalse((plugin / ".cursor_runs").exists())
        self.assertFalse((plugin / "maya_scripts" / "__pycache__").exists())
        self.assertFalse((plugin / "maya_scripts" / "bench_speed.py").exists())
        self.assertFalse((plugin / "maya_scripts" / "benchmark_old.py").exists())
        self.assertFalse((plugin / "maya_scripts" / "fix.patch").exists())
        self.assertFalse((staged / "mayahydra" / "mayaHydra.mod").exists())
        self.assertTrue((staged / "mayahydra" / "lib" / "libhvt.dylib").is_symlink())
        self.assertFalse((staged / "cycles" / "maya-usd-sdk").exists())

        # mayaUsdPlugInfo.json written with USD version from silica-mayahydra.json
        plug_info = json.loads((staged / "cycles" / "install-maya" / "hydra" / "mayaUsdPlugInfo.json").read_text())
        self.assertEqual(plug_info["MayaUsdIncludes"][0]["VersionCheck"], {"Python": "3", "USD": "0.25.11"})

        # Manifest fields & file sizes
        manifest = json.loads((plugin / "release-manifest.json").read_text())
        self.assertEqual(manifest["name"], "Moldavite")
        self.assertEqual(manifest["version"], "1.2.3")
        self.assertEqual(manifest["release"], "Moldavite-1.2.3-maya2027.3-macos-arm64")
        self.assertEqual(manifest["maya"], "2027.3")
        self.assertEqual(manifest["maya_usd"], "0.38.0")
        self.assertEqual(manifest["usd"], "0.25.11")
        self.assertEqual(manifest["mayahydra"], "0.8.3")
        self.assertTrue(manifest["mayahydra_included"])
        self.assertEqual(manifest["git_commit"], "abc1234")
        self.assertEqual(manifest["build_date"], "2026-12-01T12:00:00Z")
        self.assertEqual(manifest["file_count"], len(manifest["files"]))
        self.assertEqual(manifest["total_size_bytes"], sum(f["size"] for f in manifest["files"]))
        paths = {f["path"] for f in manifest["files"]}
        for rel in ("install.zsh", "uninstall.zsh", "INSTALL.md", "Moldavite/install-maya-module.zsh",
                    "cycles/install-maya/hydra/mayaUsdPlugInfo.json", "licenses/THIRD_PARTY_NOTICES.md"):
            self.assertIn(rel, paths)
        self.assertNotIn("Moldavite/release-manifest.json", paths)

        # --verify passes on clean stage (both function and CLI entrypoint)
        summary = pr.verify_stage(staged)
        self.assertEqual(summary["usd"], "0.25.11")
        self.assertEqual(summary["file_count"], manifest["file_count"])
        self.assertEqual(summary["release"], "Moldavite-1.2.3-maya2027.3-macos-arm64")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pr.main(["--verify", str(staged)]), 0)

        # Planting an excluded file makes --verify fail
        planted = plugin / "maya_scripts" / "bench_bad.py"
        planted.write_text("x\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Excluded files"):
            pr.verify_stage(staged)
        planted.unlink()

        # A symlink with a development path fails
        link = plugin / "icons" / "evil"
        link.symlink_to(f"{DEV}/somewhere")
        with self.assertRaisesRegex(RuntimeError, "Symlinks with a development path"):
            pr.verify_stage(staged)
        link.unlink()

        # Modifying a file size makes --verify fail
        target = plugin / "README.md"
        target.write_text(target.read_text() + "tampered\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Size mismatch"):
            pr.verify_stage(staged)
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(pr.main(["--verify", str(staged)]), 1)
        self.assertIn("Size mismatch", err.getvalue())

    def test_stage_without_mayahydra_and_with_pxr_h(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        staged, _source = _stage(work, with_pxr_h=True, mayahydra=False)
        self.assertFalse((staged / "mayahydra").exists())
        manifest = json.loads((staged / "Moldavite" / "release-manifest.json").read_text())
        self.assertFalse(manifest["mayahydra_included"])
        self.assertEqual(manifest["usd"], "0.25.11")
        self.assertEqual(manifest["maya"], "2027.3")
        self.assertEqual(manifest["maya_usd"], "0.38.0")
        self.assertEqual(manifest["release"], "Moldavite-1.2.3-maya2027.3-macos-arm64")
        self.assertEqual(pr.verify_stage(staged)["usd"], "0.25.11")

    def test_stage_refuses_existing_output_and_bad_version_and_keeps_failed_stage(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, cycles, mayahydra = _make_fake_sources(work)
        existing = work / "exists"
        existing.mkdir()
        with self.assertRaises(FileExistsError):
            pr.stage(existing, root=source, cycles_dir=cycles, mayahydra_dir=mayahydra, version="1")
        for bad in ("../x", "a b", "-x", ""):
            with self.assertRaises(ValueError, msg=bad):
                pr.stage(work / "out", root=source, cycles_dir=cycles, mayahydra_dir=mayahydra, version=bad)
        self.assertFalse((work / "out").exists())
        # A missing MayaHydra install says what to do
        with self.assertRaisesRegex(FileNotFoundError, "--no-mayahydra"):
            pr.stage(work / "out", root=source, cycles_dir=cycles, mayahydra_dir=work / "nope", version="1")
        # A default version is <date>-<commit>
        staged = pr.stage(work / "dated", root=source, cycles_dir=cycles, mayahydra_dir=mayahydra,
                          git_commit="deadbee", build_date="2026-12-05T10:00:00Z")
        manifest = json.loads((staged / "Moldavite" / "release-manifest.json").read_text())
        self.assertEqual(manifest["version"], "20261205-deadbee")
        # A failing verification leaves the stage in place (nothing is deleted)
        with self.assertRaises(RuntimeError):
            pr.stage(work / "kept", root=source, cycles_dir=cycles, mayahydra_dir=mayahydra, version="1",
                     forbidden=["Apache 2.0"])
        self.assertTrue((work / "kept" / "Moldavite").is_dir())

    def test_verify_stage_checks_macho_rpath_and_codesign(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        source, cycles, mayahydra = _make_fake_sources(work, with_pxr_h=True, with_macho=True)
        staged = work / "staged"

        rpath_map: dict[str, str] = {}

        def fake_run(*args: str) -> str:
            if args[0] == "otool":
                flag = args[3]
                target = str(Path(args[4]).resolve())
                if flag == "-L":
                    return f"{target}:\n\t@rpath/example.dylib (compatibility version 1.0.0, current version 1.0.0)\n"
                if flag == "-D":
                    return f"{target}:\n@rpath/example.dylib\n" if target.endswith((".dylib", ".bundle")) else f"{target}:\n"
                if flag == "-l":
                    if target in rpath_map:
                        return rpath_map[target]
                    if Path(target).parent.name == "hydra":
                        return FAKE_OTOOL_LOAD_CMDS_HDCYCLES
                    return "Load command 10\n  cmd LC_RPATH\n  path @loader_path (offset 12)\n"
            if args[0] == "install_name_tool":
                target = str(Path(args[-1]).resolve())
                rpath_map[target] = "Load command 10\n  cmd LC_RPATH\n  path @loader_path/../lib (offset 12)\n"
                return ""
            if args[0] == "codesign":
                return ""
            if args[0] == "nm":
                return nm_output["value"]
            raise AssertionError(f"Unexpected command: {args}")

        nm_output = {"value": "0000000000001000 T _OIIO_example\n"}
        with patch.object(pr, "run", side_effect=fake_run):
            pr.stage(
                staged,
                root=source,
                cycles_dir=cycles,
                mayahydra_dir=mayahydra,
                version="1",
                git_commit="abc1234",
                build_date="2026-12-01T12:00:00Z",
            )
            summary = pr.verify_stage(staged)
            self.assertEqual(summary["macho_count"], 8)

            # HEIF/AVIF codec code in the staged OpenImageIO fails verify_stage (libheif is LGPL)
            nm_output["value"] = "0000000000001000 T _heif_context_alloc\n0000000000002000 T _aom_codec_av1_dx\n"
            with self.assertRaisesRegex(RuntimeError, "HEIF/AVIF codec code.*_heif_context_alloc"):
                pr.verify_stage(staged)
            nm_output["value"] = "0000000000001000 T _OIIO_example\n"

            # Missing @loader_path/../lib on hydra/*.dylib fails verify_stage
            hd_path = str((staged / "cycles" / "install-maya" / "hydra" / "hdCycles.dylib").resolve())
            rpath_map[hd_path] = "Load command 10\n  cmd LC_RPATH\n  path @loader_path (offset 12)\n"
            with self.assertRaisesRegex(RuntimeError, "Missing expected rpath @loader_path/../lib"):
                pr.verify_stage(staged)

            # Remaining dev rpath fails verify_stage
            rpath_map[hd_path] = FAKE_OTOOL_LOAD_CMDS_HDCYCLES
            with self.assertRaisesRegex(RuntimeError, "Development path"):
                pr.verify_stage(staged)

            # codesign --verify failure propagates
            rpath_map[hd_path] = "Load command 10\n  cmd LC_RPATH\n  path @loader_path/../lib (offset 12)\n"

        def fail_codesign(*args: str) -> str:
            if args[0] == "codesign" and "--verify" in args:
                raise subprocess.CalledProcessError(1, args, stderr="invalid signature")
            return fake_run(*args)

        with patch.object(pr, "run", side_effect=fail_codesign):
            with self.assertRaises(subprocess.CalledProcessError):
                pr.verify_stage(staged)

    def test_stage_with_vdb_writer_and_metalfx_helper(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, cycles, mayahydra = _make_fake_sources(work)
        (source / "bin").mkdir()
        (source / "bin" / "silica-vdb-write").write_bytes(b"vdb")
        (source / "bin" / "silica-metalfx-upscale").write_bytes(b"fx")
        staged = pr.stage(work / "s", root=source, cycles_dir=cycles, mayahydra_dir=mayahydra, version="1")
        self.assertEqual((staged / "Moldavite" / "bin" / "silica-vdb-write").read_bytes(), b"vdb")
        manifest = json.loads((staged / "Moldavite" / "release-manifest.json").read_text())
        self.assertTrue(manifest["bundled_vdb_write"])
        self.assertTrue(manifest["bundled_metalfx_upscale"])


class ForbidTests(unittest.TestCase):
    def test_load_forbidden(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        listing = work / "forbid.txt"
        listing.write_text("alpha\n\n  \nbeta gamma\r\n", encoding="utf-8")
        self.assertEqual(pr.load_forbidden(listing), ["alpha", "beta gamma"])
        listing.write_text("\n\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            pr.load_forbidden(listing)

    def test_scan_finds_text_binary_names_and_links_across_chunks(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        tree = work / "tree"
        (tree / "dir").mkdir(parents=True)
        (tree / "dir" / "text.txt").write_text("hello secret-one world\n", encoding="utf-8")
        (tree / "dir" / "blob.bin").write_bytes(b"\x00\xcf\xfa" * 100 + b"secret-two" + b"\x00" * 50)
        (tree / "clean.txt").write_text("nothing here\n", encoding="utf-8")
        (tree / "secret-three-name.txt").write_text("x\n", encoding="utf-8")
        (tree / "link").symlink_to("target-secret-four")
        # A string that straddles the chunk boundary
        (tree / "split.bin").write_bytes(b"a" * 13 + b"secret-five" + b"b" * 9)
        needles = ["secret-one", "secret-two", "secret-three", "secret-four", "secret-five", "absent-six"]
        with patch.object(pr, "SCAN_CHUNK", 16):
            hits = pr.scan_forbidden(tree, needles)
        found = {(rel, text) for rel, text in hits}
        self.assertIn(("dir/text.txt", "secret-one"), found)
        self.assertIn(("dir/blob.bin", "secret-two"), found)
        self.assertIn(("secret-three-name.txt (file name)", "secret-three"), found)
        self.assertIn(("link (symlink target)", "secret-four"), found)
        self.assertIn(("split.bin", "secret-five"), found)
        self.assertNotIn("absent-six", {text for _rel, text in hits})
        self.assertFalse(any(rel == "clean.txt" for rel, _t in hits))
        self.assertEqual(pr.scan_forbidden(tree, ["absent-six"]), [])

    def test_stage_verify_and_main_use_forbid_file(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        staged, _source = _stage(work)
        # Clean: passes
        self.assertEqual(pr.verify_stage(staged, forbidden=["no-such-string-anywhere"])["usd"], "0.25.11")
        # A string inside a staged text file: file and string are reported (the manifest is
        # rewritten with the new size, as a file edit would need)
        with self.assertRaises(RuntimeError) as ctx:
            pr.verify_stage(staged, forbidden=["Apache 2.0 MayaHydra"])
        self.assertIn("mayahydra/maya-hydra-LICENSE.md", str(ctx.exception).replace("licenses/", ""))
        self.assertIn("Apache 2.0 MayaHydra", str(ctx.exception))
        forbid_file = work / "forbid.txt"
        forbid_file.write_text("no-such-string-anywhere\nApache 2.0 HVT\n", encoding="utf-8")
        err = io.StringIO()
        with redirect_stderr(err), redirect_stdout(io.StringIO()):
            code = pr.main(["--verify", str(staged), "--forbid", str(forbid_file)])
        self.assertEqual(code, 1)
        self.assertIn("hydra-viewport-toolbox-LICENSE", err.getvalue())
        self.assertIn("Apache 2.0 HVT", err.getvalue())
        forbid_file.write_text("no-such-string-anywhere\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(pr.main(["--verify", str(staged), "--forbid", str(forbid_file)]), 0)


class ArchiveTests(unittest.TestCase):
    def test_archive_top_folder_and_sha256(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        staged, _source = _stage(work, staged_name="any-name")
        archive = work / "out" / "Moldavite-1.2.3-maya2027.3-macos-arm64.tar.gz"
        with redirect_stdout(io.StringIO()):
            pr.create_archive(staged, archive)
        sha_text = (archive.parent / (archive.name + ".sha256")).read_text()
        digest, name = sha_text.split()
        self.assertEqual(name, archive.name)
        self.assertEqual(digest, pr.sha256_of(archive))
        with tarfile.open(archive) as tar:
            names = tar.getnames()
            top = {n.split("/")[0] for n in names}
            self.assertEqual(top, {"Moldavite-1.2.3-maya2027.3-macos-arm64"})
            self.assertIn("Moldavite-1.2.3-maya2027.3-macos-arm64/install.zsh", names)
            self.assertIn("Moldavite-1.2.3-maya2027.3-macos-arm64/Moldavite/release-manifest.json", names)
            member = tar.getmember("Moldavite-1.2.3-maya2027.3-macos-arm64/install.zsh")
            self.assertTrue(member.mode & 0o100)
            self.assertEqual((member.uid, member.gid, member.uname), (0, 0, ""))
            link = tar.getmember("Moldavite-1.2.3-maya2027.3-macos-arm64/mayahydra/lib/libhvt.dylib")
            self.assertTrue(link.issym())
        with self.assertRaises(ValueError):
            pr.create_archive(staged, staged / "inside.tar.gz")

    def test_main_stages_and_archives(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        source, cycles, mayahydra = _make_fake_sources(work)
        # main() stages from the real checkout (ROOT); the fake checkout is patched in
        original_stage = pr.stage

        def fake_stage(output, **kw):
            return original_stage(output, root=source, **kw)

        out = work / "Moldavite-9-maya2027.3-macos-arm64"
        archive = work / "dl" / "m.tar.gz"
        with patch.object(pr, "stage", side_effect=fake_stage), redirect_stdout(io.StringIO()):
            code = pr.main([str(out), "--cycles-dir", str(cycles), "--mayahydra-dir", str(mayahydra),
                            "--version", "9", "--archive", str(archive)])
        self.assertEqual(code, 0)
        self.assertTrue(archive.is_file())
        self.assertTrue((archive.parent / "m.tar.gz.sha256").is_file())
        with tarfile.open(archive) as tar:
            self.assertEqual({n.split("/")[0] for n in tar.getnames()}, {"Moldavite-9-maya2027.3-macos-arm64"})
        # Conflicting options
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            pr.main([str(work / "x"), "--no-mayahydra", "--mayahydra-dir", str(mayahydra)])
        # A runtime failure becomes exit status 1
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(pr.main([str(work / "y"), "--cycles-dir", str(work / "missing"), "--no-mayahydra"]), 1)
        self.assertIn("Cycles install directory not found", err.getvalue())


def _make_fake_maya(work: Path, *, usd: str = "0.25.11", with_pxr_in_devkit: bool = True) -> dict:
    """A fake Maya + MayaUSD under work/Autodesk and an env for install.zsh; no real binaries."""
    autodesk = work / "Autodesk"
    maya = autodesk / "maya2027"
    (maya / "Maya.app" / "Contents" / "MacOS").mkdir(parents=True)
    (maya / "Maya.app" / "Contents" / "Frameworks").mkdir(parents=True)
    (maya / "Maya.app" / "Contents" / "MacOS" / "Maya").write_text("#!/bin/sh\n", encoding="utf-8")
    (maya / "cut-info.yaml").write_text("version: 2027.3.0.2358\n", encoding="utf-8")

    # Mixed casing, as on a real Mac (MayaUSD / mayausd)
    usd_dir = autodesk / "MayaUSD" / "maya2027" / MAYAUSD_VERSION_DIR / "MayaUSD" / "USD"
    usd_lib = usd_dir / "lib"
    (usd_lib / "usd").mkdir(parents=True)
    (usd_dir / "plugin").mkdir(parents=True)
    (usd_lib / "libusd_usd.dylib").touch()
    (usd_lib / "libtbb.12.dylib").touch()
    (usd_lib / "libOpenImageIO.dylib").touch()
    (usd_lib / "libOpenImageIO_Util.2.5.16.dylib").touch()
    if with_pxr_in_devkit:
        src = work / "devkit-src" / "include" / "pxr"
        src.mkdir(parents=True)
        major, minor, patch_level = usd.split(".")
        (src / "pxr.h").write_text(
            f"#define PXR_MAJOR_VERSION {major}\n#define PXR_MINOR_VERSION {minor}\n#define PXR_PATCH_VERSION {patch_level}\n",
            encoding="utf-8",
        )
        subprocess.run(["/usr/bin/tar", "-czf", str(usd_dir / "devkit.tgz"), "-C", str(work / "devkit-src"), "."], check=True)

    fake_mayapy = work / "fake-mayapy"
    fake_mayapy.write_text("#!/bin/sh\necho 'SILICA_MAYAHYDRA_REASON test-stub' >&2\nexit 0\n", encoding="utf-8")
    fake_mayapy.chmod(0o755)

    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(work / "home"),
        "MAYA_APP_DIR": str(work / "prefs"),
        "MAYA_LOCATION_DIR": str(maya),
        "SILICA_MAYAPY": str(fake_mayapy),
        "_USD_LIB": str(usd_lib),
        "_FRAMEWORKS": str(maya / "Maya.app" / "Contents" / "Frameworks"),
    }


def _run_zsh(script: Path, env: dict, *args: str, input_text: str | None = None) -> subprocess.CompletedProcess:
    clean = {k: v for k, v in env.items() if not k.startswith("_")}
    return subprocess.run([ZSH, str(script), *args], env=clean, text=True, capture_output=True, input=input_text)


@unittest.skipUnless(ZSH, "zsh is required to test shell scripts")
class ScriptTests(unittest.TestCase):
    def test_install_maya_module_reads_usd_version_from_readonly_pluginfo(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        cycles = work / "cycles"
        hydra = cycles / "install-maya" / "hydra"
        hydra.mkdir(parents=True)
        (hydra / "hdCycles.dylib").touch()
        plug = hydra / "mayaUsdPlugInfo.json"
        plug.write_text(
            '{\n  "MayaUsdIncludes": [{"PlugPath": ".", "VersionCheck": {"Python": "3", "USD": "0.25.11"}}]\n}\n',
            encoding="utf-8",
        )
        # Simulate a read-only package folder
        plug.chmod(0o444)
        hydra.chmod(0o555)
        self.addCleanup(lambda: (hydra.chmod(0o755), plug.chmod(0o644)))

        env = {
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": str(work),
            "MAYA_APP_DIR": str(work / "prefs"),
            "SILICA_CYCLES_DIR": str(cycles),
            "SILICA_MAYAHYDRA": "0",
        }
        res = subprocess.run([ZSH, str(ROOT / "install-maya-module.zsh")], env=env, text=True, capture_output=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertNotIn("yazilamadi", res.stderr)
        self.assertNotIn("USD surumu okunamadi", res.stderr)
        mod = (work / "prefs" / "2027" / "modules" / "Moldavite.mod").read_text(encoding="utf-8")
        self.assertIn(f"SILICA_CYCLES_DIR = {cycles}", mod)
        self.assertIn(f"MAYA_PXR_PLUGINPATH_NAME += {hydra}", mod)
        self.assertIn("CYCLES_DEVICE = METAL", mod)

    def _install_fixture(self, work: Path, *, usd: str = "0.25.11", mayahydra: bool = True) -> tuple[Path, dict]:
        staged, _source = _stage(work, staged_name="Moldavite-1.2.3-maya2027.3-macos-arm64", mayahydra=mayahydra,
                                 with_pxr_h=not mayahydra)
        env = _make_fake_maya(work, usd=usd)
        return staged, env

    def test_install_links_mayausd_excludes_oiio_registers_mod_and_is_idempotent(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work)
        usd_lib = Path(env["_USD_LIB"])
        frameworks = Path(env["_FRAMEWORKS"])
        # Quarantine on a package file and on a file outside the package
        outside = work / "outside.txt"
        outside.write_text("x\n", encoding="utf-8")
        for target in (staged / "Moldavite" / "README.md", outside):
            subprocess.run(["/usr/bin/xattr", "-w", "com.apple.quarantine", "0081;00000000;test;", str(target)], check=True)

        for round_number in (1, 2):
            # Run from another folder: "run from anywhere"
            res = subprocess.run([ZSH, str(staged / "install.zsh")], cwd=str(work), env={k: v for k, v in env.items() if not k.startswith("_")},
                                 text=True, capture_output=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            sdk_lib = staged / "cycles" / "maya-usd-sdk" / "lib"
            self.assertTrue((sdk_lib / "libusd_usd.dylib").is_symlink())
            self.assertEqual((sdk_lib / "libusd_usd.dylib").resolve(), (usd_lib / "libusd_usd.dylib").resolve())
            self.assertTrue((sdk_lib / "libtbb.12.dylib").is_symlink())
            self.assertFalse((sdk_lib / "libOpenImageIO.dylib").exists())
            self.assertFalse((sdk_lib / "libOpenImageIO_Util.2.5.16.dylib").exists())
            self.assertTrue((sdk_lib / "usd").is_symlink())
            self.assertTrue((staged / "cycles" / "maya-usd-sdk" / "plugin").is_symlink())
            self.assertTrue((staged / "cycles" / "Frameworks").is_symlink())
            self.assertEqual((staged / "cycles" / "Frameworks").resolve(), frameworks.resolve())

            mod_text = (work / "prefs" / "2027" / "modules" / "Moldavite.mod").read_text(encoding="utf-8")
            self.assertTrue(mod_text.startswith(f"+ MAYAVERSION:2027 Moldavite 1.0 {staged / 'Moldavite'}\n"), mod_text)
            self.assertIn(f"SILICA_CYCLES_DIR = {staged / 'cycles'}", mod_text)
            self.assertIn(f"MAYA_PXR_PLUGINPATH_NAME += {staged / 'cycles' / 'install-maya' / 'hydra'}", mod_text)
            # Without --mayahydra Autodesk's MayaHydra stays
            self.assertNotIn("MAYAHYDRA", mod_text)
            self.assertIn("uninstall.zsh", res.stdout)
            self.assertIn("Restart Maya", res.stdout)

        # A stale link from an earlier MayaUSD is dropped on the next run
        (staged / "cycles" / "maya-usd-sdk" / "lib" / "libstale.dylib").symlink_to(work / "gone")
        res = _run_zsh(staged / "install.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertFalse(os.path.lexists(staged / "cycles" / "maya-usd-sdk" / "lib" / "libstale.dylib"))

        # Quarantine: removed inside the package, untouched outside
        listing = subprocess.run(["/usr/bin/xattr", str(staged / "Moldavite" / "README.md")], text=True, capture_output=True).stdout
        self.assertNotIn("com.apple.quarantine", listing)
        listing = subprocess.run(["/usr/bin/xattr", str(outside)], text=True, capture_output=True).stdout
        self.assertIn("com.apple.quarantine", listing)

    def test_install_with_mayahydra_option(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work)
        res = _run_zsh(staged / "install.zsh", env, "--mayahydra")
        self.assertEqual(res.returncode, 0, res.stderr)
        # The fake mayapy answers; the real installer reached the MayaHydra step with our folder
        self.assertIn("MayaHydra: test-stub", res.stdout)
        # The bundled build was made for a MayaUSD path that this fake does not have
        self.assertIn("MayaHydra was built against", res.stderr)
        self.assertTrue((work / "prefs" / "2027" / "modules" / "Moldavite.mod").is_file())

        # A release without MayaHydra refuses the option
        work2 = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged2, env2 = self._install_fixture(work2, mayahydra=False)
        res = _run_zsh(staged2 / "install.zsh", env2, "--mayahydra")
        self.assertEqual(res.returncode, 1)
        self.assertIn("no mayahydra/ folder", res.stderr)
        self.assertFalse((work2 / "prefs").exists())

    def test_install_checks_and_error_messages(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work)
        prefs_mod = work / "prefs" / "2027" / "modules" / "Moldavite.mod"

        # Unknown option
        res = _run_zsh(staged / "install.zsh", env, "--bogus")
        self.assertEqual(res.returncode, 1)
        self.assertIn("unknown argument", res.stderr)

        # Maya missing
        bad = dict(env, MAYA_LOCATION_DIR=str(work / "nomaya" / "maya2027"))
        res = _run_zsh(staged / "install.zsh", bad)
        self.assertEqual(res.returncode, 1)
        self.assertIn("Maya was not found", res.stderr)
        self.assertIn("MAYA_LOCATION_DIR", res.stderr)

        # MayaUSD missing next to Maya
        lonely = work / "lonely"
        (lonely / "maya2027").mkdir(parents=True)
        shutil.copytree(Path(env["MAYA_LOCATION_DIR"]), lonely / "maya2027", dirs_exist_ok=True)
        res = _run_zsh(staged / "install.zsh", dict(env, MAYA_LOCATION_DIR=str(lonely / "maya2027")))
        self.assertEqual(res.returncode, 1)
        self.assertIn("MayaUSD 0.38.0 was not found", res.stderr)
        self.assertIn("MAYAUSD_USD_DIR", res.stderr)

        # MAYAUSD_USD_DIR pointing nowhere
        res = _run_zsh(staged / "install.zsh", dict(env, MAYAUSD_USD_DIR=str(work / "nowhere")))
        self.assertEqual(res.returncode, 1)
        self.assertIn("has no lib folder", res.stderr)

        # MAYAUSD_USD_DIR override works for a MayaUSD elsewhere
        usd_dir = Path(env["_USD_LIB"]).parent
        res = _run_zsh(staged / "install.zsh", dict(env, MAYA_LOCATION_DIR=str(lonely / "maya2027"), MAYAUSD_USD_DIR=str(usd_dir)))
        self.assertEqual(res.returncode, 0, res.stderr)
        prefs_mod.unlink()

        # Not a release folder
        stray = work / "stray"
        stray.mkdir()
        shutil.copy2(staged / "install.zsh", stray / "install.zsh")
        res = _run_zsh(stray / "install.zsh", env)
        self.assertEqual(res.returncode, 1)
        self.assertIn("does not look like a Moldavite release", res.stderr)

        self.assertFalse(prefs_mod.exists())

    def test_install_refuses_other_usd_version_and_unreadable_version(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work, usd="0.25.10")
        res = _run_zsh(staged / "install.zsh", env)
        self.assertEqual(res.returncode, 1)
        self.assertIn("USD 0.25.10", res.stderr)
        self.assertIn("USD 0.25.11", res.stderr)
        self.assertFalse((work / "prefs").exists())
        self.assertFalse((staged / "cycles" / "maya-usd-sdk").exists())

        work2 = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged2, env2 = self._install_fixture(work2)
        (Path(env2["_USD_LIB"]).parent / "devkit.tgz").unlink()
        res = _run_zsh(staged2 / "install.zsh", env2)
        self.assertEqual(res.returncode, 1)
        self.assertIn("Could not read the USD version", res.stderr)

    def test_install_warns_on_other_maya_version(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work)
        (Path(env["MAYA_LOCATION_DIR"]) / "cut-info.yaml").write_text("version: 2027.2.0.1\n", encoding="utf-8")
        res = _run_zsh(staged / "install.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("built for Maya 2027.3", res.stderr)

    def test_uninstall_removes_only_the_mod_that_points_here(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work)
        mod_file = work / "prefs" / "2027" / "modules" / "Moldavite.mod"

        # No module file at all
        res = _run_zsh(staged / "uninstall.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("No Moldavite.mod found", res.stdout)

        # A Moldavite.mod for another copy is kept
        mod_file.parent.mkdir(parents=True)
        mod_file.write_text("+ MAYAVERSION:2027 Moldavite 1.0 /somewhere/else/Moldavite\nscripts: maya_scripts\n", encoding="utf-8")
        res = _run_zsh(staged / "uninstall.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertTrue(mod_file.is_file())
        self.assertIn("Kept", res.stdout)

        # After install.zsh it points here and is removed; the package stays
        res = _run_zsh(staged / "install.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn(str(staged / "Moldavite"), mod_file.read_text(encoding="utf-8"))
        res = _run_zsh(staged / "uninstall.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertFalse(mod_file.exists())
        self.assertIn("Removed", res.stdout)
        self.assertIn("Trash", res.stdout)
        self.assertTrue((staged / "Moldavite" / "release-manifest.json").is_file())
        self.assertTrue((staged / "cycles" / "Frameworks").is_symlink())

    def test_install_replaces_a_module_for_another_copy_with_a_note(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        staged, env = self._install_fixture(work)
        mod_file = work / "prefs" / "2027" / "modules" / "Moldavite.mod"
        mod_file.parent.mkdir(parents=True)
        mod_file.write_text("+ MAYAVERSION:2027 Moldavite 1.0 /somewhere/else/Moldavite\n", encoding="utf-8")
        res = _run_zsh(staged / "install.zsh", env)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("/somewhere/else/Moldavite", res.stdout)
        self.assertIn(str(staged / "Moldavite"), mod_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
