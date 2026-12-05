#!/usr/bin/env python3
"""Stage, check and archive a binary Moldavite release (macOS arm64, Maya 2027.3).

Stages the plug-in from the repository checkout this file lives in, together with a Cycles
install and (optionally) the patched MayaHydra install. The Mach-O load commands are relocated
to relative paths and re-signed ad hoc, third-party licences are gathered, a manifest is written
and everything is verified. Optionally the stage is archived as a .tar.gz with a SHA-256 file.

Layout of the staged release folder (named Moldavite-<version>-maya2027.3-macos-arm64):

    Moldavite/            the plug-in (maya_scripts, rendererDesc, icons, bin/, scripts, notices, manifest)
    cycles/install-maya/  Cycles install (hdCycles + scene index in hydra/, silica-cycles-render, lib/, bin/, license/)
    mayahydra/            optional patched MayaHydra install
    licenses/             gathered licence files and THIRD_PARTY_NOTICES.md
    install.zsh  uninstall.zsh  INSTALL.md
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
MACH_O = {b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"}
DEVELOPER_PREFIXES = ("/Users/", "/tmp/", "/private/tmp/", "/opt/homebrew/", "/usr/local/")
METALFX_UPSCALE = Path("bin/silica-metalfx-upscale")
VDB_WRITE = Path("bin/silica-vdb-write")
HYDRA_RPATH = "@loader_path/../lib"

PLUGIN_DIRNAME = "Moldavite"
DEFAULT_MAYA = "2027.3"
DEFAULT_MAYAUSD = "0.38.0"
# The default build locations of spike/cycles/build-cycles-maya.zsh and spike/mayahydra/build-mayahydra.zsh.
DEFAULT_CYCLES_DIR = "~/silica-build/cycles"
DEFAULT_MAYAHYDRA_DIR = "~/silica-build/mayahydra/install"
VERSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

PACKAGE_FILES = (
    "install-maya-module.zsh",
    "launch-maya-silica.zsh",
    "silica-render-queue.py",
    "README.md",
    "LICENSE",
    "NOTICE",
    "THIRD_PARTY_NOTICES.md",
)
PACKAGE_DIRS = ("maya_scripts", "rendererDesc", "icons")
# Top-level files of the release folder; the sources live in packaging/ of the repository.
RELEASE_SCRIPTS = ("install.zsh", "uninstall.zsh", "INSTALL.md")
RELEASE_SCRIPT_SOURCE_DIR = "packaging"

PLUGIN_EXCLUDE_PATTERNS = (
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    "*.patch",
    ".cursor_runs",
    ".codex_runs",
    ".gemini_runs",
    "tests",
    "spike",
    "bench_*",
    "benchmark_*",
)
MAYAHYDRA_EXCLUDE_PATTERNS = (
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
    "mayaHydra.mod",
)
CYCLES_EXCLUDE_PATTERNS = (
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".DS_Store",
)

# Prebuilt library directories under cycles/lib/macos_arm64 that correspond to
# shared libraries or statically linked components in install-maya.
BUNDLED_CYCLES_LIBS = (
    "openimageio",
    "openexr",
    "imath",
    "opencolorio",
    "openimagedenoise",
    "embree",
    "openvdb",
    "openjph",
    "tbb",
    "zstd",
    "sse2neon",
    "pugixml",
    "fmt",
    "jpeg",
    "png",
    "openjpeg",
    "webp",
)

LICENCE_NAME_RE = re.compile(
    r"(^|[._-])(licen[cs]e|copying|notice|patents?|copyright)([._-]|$)|\.licen[cs]e$",
    re.IGNORECASE,
)
CODE_SUFFIXES = {".h", ".hpp", ".hh", ".hxx", ".inl", ".c", ".cc", ".cpp", ".m", ".mm", ".a", ".dylib", ".cmake", ".pc"}


def run(*args: str) -> str:
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def is_binary(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return stream.read(4) in MACH_O


def is_developer_path(value: str) -> bool:
    return bool(value) and value.startswith(DEVELOPER_PREFIXES)


def parse_otool_deps(output: str) -> list[str]:
    """Parse LC_LOAD_DYLIB / LC_ID_DYLIB entries from `otool -L` output."""
    return re.findall(r"(?m)^\s+(.+?) \(compatibility version", output)


def parse_otool_id(output: str) -> str | None:
    """Parse LC_ID_DYLIB from `otool -D` output."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    if len(lines) >= 2:
        return lines[1]
    return None


def parse_otool_rpaths(output: str) -> list[str]:
    """Parse LC_RPATH entries from `otool -l` output.

    If load command headers (`cmd ...`) are present, only `LC_RPATH` sections are read.
    Snippets without `cmd` headers still match `path ... (offset ...)` lines directly.
    """
    if re.search(r"(?m)^\s*cmd\s+\S+", output):
        rpaths: list[str] = []
        in_rpath = False
        for line in output.splitlines():
            cmd_match = re.match(r"^\s*cmd\s+(\S+)", line)
            if cmd_match:
                in_rpath = cmd_match.group(1) == "LC_RPATH"
                continue
            if in_rpath:
                path_match = re.match(r"^\s*path\s+(.+?)\s+\(offset\b", line)
                if path_match:
                    rpaths.append(path_match.group(1))
        return rpaths
    return re.findall(r"(?m)^\s*path (.+?) \(offset", output)


def dependencies(path: Path) -> list[str]:
    return parse_otool_deps(run("otool", "-arch", "arm64", "-L", str(path)))


def install_id(path: Path) -> str | None:
    return parse_otool_id(run("otool", "-arch", "arm64", "-D", str(path)))


def rpaths(path: Path) -> list[str]:
    return parse_otool_rpaths(run("otool", "-arch", "arm64", "-l", str(path)))


def is_hydra_dylib(rel_path: Path) -> bool:
    return rel_path.suffix == ".dylib" and rel_path.parent.name == "hydra"


def plan_rpath_changes(rel_path: Path, current_rpaths: list[str]) -> tuple[list[str], list[str]]:
    """Return `(delete_rpaths, add_rpaths)` for a Mach-O at `rel_path`.

    Every developer-prefix LC_RPATH entry is scheduled for deletion (preserving duplicates so
    each occurrence is removed). Every `hydra/*.dylib` receives `@loader_path/../lib` if absent.

    The patched MayaHydra install keeps the absolute MayaUSD and Maya rpaths that
    spike/mayahydra/build-mayahydra.zsh writes (they are not developer paths): its libraries
    must find MayaUSD's USD and mayaUsdAPI libraries first-hand, in the MayaUSD installation of
    the user's Maya (install.zsh checks that this is the one the build was made for).
    """
    delete_rpaths = [rp for rp in current_rpaths if is_developer_path(rp)]
    remaining = [rp for rp in current_rpaths if not is_developer_path(rp)]
    add_rpaths: list[str] = []
    if is_hydra_dylib(rel_path) and HYDRA_RPATH not in remaining:
        add_rpaths.append(HYDRA_RPATH)
    return delete_rpaths, add_rpaths


def scan_developer_paths(
    deps: list[str],
    dylib_id: str | None,
    current_rpaths: list[str],
) -> dict[str, list[str]]:
    """Find any developer-prefix paths in LC_LOAD_DYLIB, LC_ID_DYLIB, or LC_RPATH."""
    bad_id = [dylib_id] if dylib_id and is_developer_path(dylib_id) else []
    bad_deps = [d for d in deps if is_developer_path(d) and d != dylib_id]
    bad_rpaths = [rp for rp in current_rpaths if is_developer_path(rp)]
    return {
        "load_dylib": bad_deps,
        "id_dylib": bad_id,
        "rpath": bad_rpaths,
    }


def _raise_if_bad_macho_paths(rel_path: Path, findings: dict[str, list[str]], *, check_rpaths: bool = True) -> None:
    problems = []
    for key in ("id_dylib", "load_dylib"):
        for item in findings[key]:
            problems.append(f"{key}={item}")
    if check_rpaths:
        for item in findings["rpath"]:
            problems.append(f"rpath={item}")
    if problems:
        raise RuntimeError(f"Development path in {rel_path.as_posix()}: {', '.join(problems)}")


def relocate_macho(path: Path, rel_path: Path) -> bool:
    """Strip developer LC_RPATHs, add hydra rpath where needed, and ad-hoc re-sign if modified.

    Raises RuntimeError if LC_LOAD_DYLIB or LC_ID_DYLIB contains a developer path.
    Returns True if the Mach-O was modified.
    """
    deps = dependencies(path)
    dylib_id = install_id(path)
    current_rpaths = rpaths(path)
    findings = scan_developer_paths(deps, dylib_id, current_rpaths)
    _raise_if_bad_macho_paths(rel_path, findings, check_rpaths=False)

    delete_rpaths, add_rpaths = plan_rpath_changes(rel_path, current_rpaths)
    if not delete_rpaths and not add_rpaths:
        return False

    orig_mode = path.stat().st_mode
    if not (orig_mode & 0o200):
        path.chmod(orig_mode | 0o200)
    cmd = ["install_name_tool"]
    for rp in delete_rpaths:
        cmd.extend(["-delete_rpath", rp])
    for rp in add_rpaths:
        cmd.extend(["-add_rpath", rp])
    cmd.append(str(path))
    run(*cmd)
    run("codesign", "--force", "--sign", "-", str(path))
    if not (orig_mode & 0o200):
        path.chmod(orig_mode)
    return True


def verify_macho(path: Path, rel_path: Path) -> None:
    """Verify a Mach-O has no developer paths, expected hydra rpath, and valid code signature."""
    deps = dependencies(path)
    dylib_id = install_id(path)
    current_rpaths = rpaths(path)
    findings = scan_developer_paths(deps, dylib_id, current_rpaths)
    _raise_if_bad_macho_paths(rel_path, findings, check_rpaths=True)
    if is_hydra_dylib(rel_path) and HYDRA_RPATH not in current_rpaths:
        raise RuntimeError(f"Missing expected rpath {HYDRA_RPATH} in {rel_path.as_posix()}")
    run("codesign", "--verify", "--strict", str(path))


def iter_macho_files(stage_dir: Path) -> list[tuple[Path, Path]]:
    found = []
    for path in sorted(stage_dir.rglob("*")):
        if is_binary(path):
            found.append((path, path.relative_to(stage_dir)))
    return found


def resolve_cycles_paths(cycles_dir: Path | None) -> tuple[Path, Path]:
    """Return `(cycles_root, cycles_install)` from the argument, $SILICA_CYCLES_DIR or ~/silica-build/cycles."""
    raw = cycles_dir
    if raw is None:
        env_val = os.environ.get("SILICA_CYCLES_DIR")
        raw = Path(env_val) if env_val else Path(DEFAULT_CYCLES_DIR)
    base = Path(raw).expanduser().resolve()
    if (base / "install-maya").is_dir():
        return base, base / "install-maya"
    if (base / "hydra").is_dir() and (base / "lib").is_dir():
        return base.parent, base
    raise FileNotFoundError(
        f"Cycles install directory not found under {base} (expected {base / 'install-maya'})"
    )


def resolve_mayahydra_dir(mayahydra_dir: Path | None) -> Path:
    raw = mayahydra_dir
    if raw is None:
        env_val = os.environ.get("SILICA_MAYAHYDRA_DIR")
        raw = Path(env_val) if env_val else Path(DEFAULT_MAYAHYDRA_DIR)
    resolved = Path(raw).expanduser().resolve()
    if not (resolved / "silica-mayahydra.json").is_file():
        raise FileNotFoundError(
            f"MayaHydra install not found at {resolved} (missing silica-mayahydra.json); "
            "pass --mayahydra-dir, or --no-mayahydra for a release without it"
        )
    return resolved


def parse_pxr_version(pxr_h: Path) -> str | None:
    if not pxr_h.is_file():
        return None
    text = pxr_h.read_text(encoding="utf-8", errors="replace")
    major = re.search(r"#define\s+PXR_MAJOR_VERSION\s+(\d+)", text)
    minor = re.search(r"#define\s+PXR_MINOR_VERSION\s+(\d+)", text)
    patch = re.search(r"#define\s+PXR_PATCH_VERSION\s+(\d+)", text)
    if major and minor and patch:
        return f"{major.group(1)}.{minor.group(1)}.{patch.group(1)}"
    return None


def read_plug_info_usd_version(plug_info: Path) -> str | None:
    if not plug_info.is_file():
        return None
    try:
        data = json.loads(plug_info.read_text(encoding="utf-8"))
        for entry in data.get("MayaUsdIncludes", []):
            usd = entry.get("VersionCheck", {}).get("USD")
            if usd:
                return str(usd)
    except (ValueError, TypeError, AttributeError):
        return None
    return None


def read_usd_version(
    cycles_root: Path,
    mayahydra_meta: dict,
    cycles_install: Path,
) -> str:
    """Resolve USD version from pxr.h, else silica-mayahydra.json, else existing mayaUsdPlugInfo.json."""
    version = parse_pxr_version(cycles_root / "maya-usd-sdk" / "include" / "pxr" / "pxr.h")
    if version:
        return version
    if mayahydra_meta.get("usd_version"):
        return str(mayahydra_meta["usd_version"])
    version = read_plug_info_usd_version(cycles_install / "hydra" / "mayaUsdPlugInfo.json")
    if version:
        return version
    raise RuntimeError(
        "Unable to determine USD version from pxr.h, silica-mayahydra.json, or mayaUsdPlugInfo.json"
    )


def write_maya_usd_plug_info(hydra_dir: Path, usd_version: str) -> Path:
    plug_info = hydra_dir / "mayaUsdPlugInfo.json"
    payload = {
        "MayaUsdIncludes": [
            {"PlugPath": ".", "VersionCheck": {"Python": "3", "USD": usd_version}},
        ],
    }
    plug_info.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    return plug_info


def find_library_licence_files(lib_dir: Path) -> list[Path]:
    """Find standalone licence/notice/copying/patent files inside a prebuilt library directory."""
    if not lib_dir.is_dir():
        return []
    found: list[Path] = []
    for path in sorted(lib_dir.rglob("*")):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.relative_to(lib_dir)
        parts_lower = [part.lower() for part in rel.parts[:-1]]
        in_doc = ("share" in parts_lower and "doc" in parts_lower) or "doc" in parts_lower or "licenses" in parts_lower
        if LICENCE_NAME_RE.search(path.name):
            if path.suffix.lower() not in CODE_SUFFIXES or path.name.lower().endswith((".license", ".licence")):
                found.append(path)
        elif in_doc and path.suffix.lower() not in CODE_SUFFIXES:
            found.append(path)
    return found


def gather_licences(
    stage_dir: Path,
    root: Path,
    cycles_install: Path,
    mayahydra_dir: Path | None,
    cycles_libs_dir: Path | None = None,
    bundled_libs: tuple[str, ...] = BUNDLED_CYCLES_LIBS,
) -> dict:
    """Gather third-party licence files into `<stage_dir>/licenses/` and return an inventory.

    `mayahydra_dir` is None for a release without MayaHydra."""
    lic_root = stage_dir / "licenses"
    lic_root.mkdir(parents=True, exist_ok=True)
    inventory: dict[str, object] = {
        "notices": None,
        "cycles": [],
        "third_party": [],
        "mayahydra": [],
        "libs": {},
        "libs_without_files": [],
    }

    notices_src = root / "THIRD_PARTY_NOTICES.md"
    if notices_src.is_file():
        dst = lic_root / "THIRD_PARTY_NOTICES.md"
        shutil.copy2(notices_src, dst)
        inventory["notices"] = dst.relative_to(stage_dir).as_posix()

    cycles_lic_src = cycles_install / "license"
    if cycles_lic_src.is_dir():
        cycles_lic_dst = lic_root / "cycles"
        cycles_lic_dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(cycles_lic_src.iterdir()):
            if item.is_file() and item.name != ".DS_Store":
                target = cycles_lic_dst / item.name
                shutil.copy2(item, target)
                inventory["cycles"].append(target.relative_to(stage_dir).as_posix())

    third_party_src = root / "licenses" / "third-party"
    if third_party_src.is_dir():
        third_party_dst = lic_root / "third-party"
        third_party_dst.mkdir(parents=True, exist_ok=True)
        for item in sorted(third_party_src.iterdir()):
            if item.is_file() and item.name != ".DS_Store":
                target = third_party_dst / item.name
                shutil.copy2(item, target)
                inventory["third_party"].append(target.relative_to(stage_dir).as_posix())

    if mayahydra_dir is not None:
        mh_lic_dst = lic_root / "mayahydra"
        mh_files: list[Path] = []
        mh_lic_src = mayahydra_dir / "licenses"
        if mh_lic_src.is_dir():
            mh_files.extend(p for p in sorted(mh_lic_src.rglob("*")) if p.is_file() and p.name != ".DS_Store")
        for extra in sorted(mayahydra_dir.rglob("*.license")) + sorted(mayahydra_dir.rglob("*.licence")):
            if extra.is_file() and extra not in mh_files:
                mh_files.append(extra)
        if mh_files:
            mh_lic_dst.mkdir(parents=True, exist_ok=True)
            seen_names: set[str] = set()
            for src in mh_files:
                name = src.name
                if name in seen_names:
                    name = "_".join(src.relative_to(mayahydra_dir).parts)
                seen_names.add(name)
                target = mh_lic_dst / name
                shutil.copy2(src, target)
                inventory["mayahydra"].append(target.relative_to(stage_dir).as_posix())

    if cycles_libs_dir is not None and cycles_libs_dir.is_dir():
        for lib_name in bundled_libs:
            lib_dir = cycles_libs_dir / lib_name
            if not lib_dir.is_dir():
                continue
            matches = find_library_licence_files(lib_dir)
            if not matches:
                inventory["libs_without_files"].append(lib_name)
                continue
            lib_dst = lic_root / "libs" / lib_name
            lib_dst.mkdir(parents=True, exist_ok=True)
            copied: list[str] = []
            for src in matches:
                rel = src.relative_to(lib_dir)
                target = lib_dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
                copied.append(target.relative_to(stage_dir).as_posix())
            inventory["libs"][lib_name] = copied

    return inventory


def git_short_commit(root: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if out:
            return out
    except (OSError, subprocess.CalledProcessError):
        pass
    return "unknown"


def collect_file_list(stage_dir: Path, *, exclude: set[str] | None = None) -> list[dict]:
    """Return sorted file entries `{path, size}` (and `symlink` target for symlinks) under `stage_dir`."""
    skip = exclude or set()
    entries: list[dict] = []
    for path in sorted(stage_dir.rglob("*")):
        rel = path.relative_to(stage_dir).as_posix()
        if rel in skip:
            continue
        if path.is_symlink():
            entries.append({"path": rel, "size": 0, "symlink": os.readlink(path)})
        elif path.is_file():
            entries.append({"path": rel, "size": path.stat().st_size})
    return entries


def find_excluded_paths(stage_dir: Path) -> list[str]:
    """Return any staged paths that violate the release exclusion list."""
    bad: list[str] = []
    plugin_dir = stage_dir / PLUGIN_DIRNAME
    mayahydra_dir = stage_dir / "mayahydra"
    junk_dirs = (".DS_Store", "__pycache__", ".cursor_runs", ".codex_runs", ".gemini_runs")
    for path in sorted(stage_dir.rglob("*")):
        rel = path.relative_to(stage_dir)
        name = path.name
        if name in junk_dirs or fnmatch.fnmatch(name, "*.pyc") or fnmatch.fnmatch(name, "*.pyo") or fnmatch.fnmatch(name, "*.patch"):
            bad.append(rel.as_posix())
            continue
        if plugin_dir in path.parents:
            for pattern in ("tests", "spike", "bench_*", "benchmark_*"):
                if fnmatch.fnmatch(name, pattern):
                    bad.append(rel.as_posix())
                    break
        if mayahydra_dir in path.parents and name == "mayaHydra.mod":
            bad.append(rel.as_posix())
    return bad


def maya_short_version(maya_full: str) -> str:
    return ".".join(maya_full.split(".")[:2]) if "." in maya_full else maya_full


def release_name(version: str, maya: str = DEFAULT_MAYA) -> str:
    """The top folder name of a release: Moldavite-<version>-maya<maya>-macos-arm64."""
    return f"{PLUGIN_DIRNAME}-{version}-maya{maya}-macos-arm64"


def build_manifest(
    stage_dir: Path,
    *,
    version: str,
    usd_version: str,
    mayahydra_meta: dict,
    git_commit: str,
    build_date: str,
    has_metalfx_helper: bool,
    licence_inventory: dict,
    has_vdb_writer: bool = False,
) -> dict:
    manifest_rel = f"{PLUGIN_DIRNAME}/release-manifest.json"
    files = collect_file_list(stage_dir, exclude={manifest_rel})
    total_size = sum(item["size"] for item in files)
    maya_full = str(mayahydra_meta.get("maya") or DEFAULT_MAYA)
    maya_short = maya_short_version(maya_full)
    return {
        "name": PLUGIN_DIRNAME,
        "version": version,
        "release": release_name(version, maya_short),
        "architecture": "arm64",
        "maya": maya_short,
        "maya_build": maya_full,
        "maya_usd": str(mayahydra_meta.get("mayausd_version") or DEFAULT_MAYAUSD),
        "usd": usd_version,
        "mayahydra_included": bool(mayahydra_meta),
        "mayahydra": str(mayahydra_meta.get("mayahydra") or ""),
        "mayahydra_source": str(mayahydra_meta.get("source") or ""),
        "git_commit": git_commit,
        "build_date": build_date,
        "cycles": {
            "root_env": "SILICA_CYCLES_DIR",
            "bundled_root": "cycles",
            "files": [
                "install-maya/hydra/hdCycles.dylib",
                "install-maya/hydra/silicaSceneIndex.dylib",
                "install-maya/bin/oiiotool",
                "install-maya/bin/maketx",
            ],
            "renderer_paths": [
                "install-maya/silica-cycles-render",
            ],
            "library_dir": "install-maya/lib",
        },
        "host_tools": {"ffmpeg": "video encoding"},
        "bundled_metalfx_upscale": has_metalfx_helper,
        "bundled_vdb_write": has_vdb_writer,
        "licences": licence_inventory,
        "file_count": len(files),
        "total_size_bytes": total_size,
        "files": files,
    }


# ---------------------------------------------------------------------------------------------
# --forbid: strings that must not occur anywhere in a staged release
# ---------------------------------------------------------------------------------------------

SCAN_CHUNK = 8 * 1024 * 1024


def load_forbidden(path: Path) -> list[str]:
    """Read a --forbid file: one substring per line (blank lines ignored, no comments, matched
    case-sensitively against raw bytes and file names)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    forbidden = [line for line in lines if line.strip()]
    if not forbidden:
        raise ValueError(f"The --forbid file {path} lists no strings")
    return forbidden


def scan_forbidden(stage_dir: Path, forbidden: list[str], *, limit: int = 50) -> list[tuple[str, str]]:
    """Find forbidden substrings in the staged tree, text and binary alike (raw bytes), in file
    names and in symlink targets. Returns up to `limit` `(relative path, string)` pairs."""
    needles = [(text, text.encode("utf-8")) for text in forbidden]
    overlap = max(len(raw) for _, raw in needles) - 1
    hits: list[tuple[str, str]] = []

    def add(rel: str, text: str) -> bool:
        if (rel, text) not in hits:
            hits.append((rel, text))
        return len(hits) >= limit

    for path in sorted(stage_dir.rglob("*")):
        rel = path.relative_to(stage_dir).as_posix()
        rel_raw = rel.encode("utf-8", errors="surrogateescape")
        for text, raw in needles:
            if raw in rel_raw and add(f"{rel} (file name)", text):
                return hits
        if path.is_symlink():
            target = os.readlink(path).encode("utf-8", errors="surrogateescape")
            for text, raw in needles:
                if raw in target and add(f"{rel} (symlink target)", text):
                    return hits
            continue
        if not path.is_file():
            continue
        found: set[str] = set()
        carry = b""
        with path.open("rb") as stream:
            while True:
                block = stream.read(SCAN_CHUNK)
                if not block:
                    break
                data = carry + block
                for text, raw in needles:
                    if text not in found and raw in data:
                        found.add(text)
                carry = data[-overlap:] if overlap > 0 else b""
        for text, _raw in needles:
            if text in found and add(rel, text):
                return hits
    return hits


def check_forbidden(stage_dir: Path, forbidden: list[str] | None) -> None:
    if not forbidden:
        return
    hits = scan_forbidden(stage_dir, forbidden)
    if hits:
        lines = [f"  {rel}: contains {text!r}" for rel, text in hits]
        raise RuntimeError("Forbidden strings found in the stage:\n" + "\n".join(lines))


# ---------------------------------------------------------------------------------------------
# stage
# ---------------------------------------------------------------------------------------------

def validate_version(version: str) -> str:
    if not VERSION_RE.match(version):
        raise ValueError(
            f"Invalid version {version!r}: use letters, digits, '.', '_', '+' and '-' (it becomes part of a folder name)"
        )
    return version


def stage(
    output: Path,
    root: Path = ROOT,
    *,
    cycles_dir: Path | None = None,
    mayahydra_dir: Path | None = None,
    include_mayahydra: bool = True,
    cycles_libs_dir: Path | None = None,
    version: str | None = None,
    git_commit: str | None = None,
    build_date: str | None = None,
    forbidden: list[str] | None = None,
) -> Path:
    """Stage a release into the new directory `output`. A failed stage is left in place for
    inspection (move it to the Trash yourself); nothing is deleted."""
    if output.exists():
        raise FileExistsError(f"The release staging directory already exists: {output}")

    cycles_root, cycles_install = resolve_cycles_paths(cycles_dir)
    mh_dir = resolve_mayahydra_dir(mayahydra_dir) if include_mayahydra else None
    libs_dir = cycles_libs_dir if cycles_libs_dir is not None else (cycles_root / "cycles" / "lib" / "macos_arm64")

    mayahydra_meta = json.loads((mh_dir / "silica-mayahydra.json").read_text(encoding="utf-8")) if mh_dir else {}
    usd_version = read_usd_version(cycles_root, mayahydra_meta, cycles_install)

    commit = git_commit if git_commit is not None else git_short_commit(root)
    timestamp = build_date if build_date is not None else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if version is None:
        version = f"{timestamp[:10].replace('-', '')}-{commit}"
    validate_version(version)

    for name in PACKAGE_FILES:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing required package file: {root / name}")
    for name in RELEASE_SCRIPTS:
        if not (root / RELEASE_SCRIPT_SOURCE_DIR / name).is_file():
            raise FileNotFoundError(f"Missing release file: {root / RELEASE_SCRIPT_SOURCE_DIR / name}")

    helper = root / METALFX_UPSCALE
    has_helper = helper.is_file()
    vdb_writer = root / VDB_WRITE
    has_vdb = vdb_writer.is_file()

    plugin_dst = output / PLUGIN_DIRNAME
    plugin_dst.mkdir(parents=True)

    for name in PACKAGE_FILES:
        shutil.copy2(root / name, plugin_dst / name)

    for name in PACKAGE_DIRS:
        src_dir = root / name
        if src_dir.is_dir():
            shutil.copytree(
                src_dir,
                plugin_dst / name,
                symlinks=True,
                ignore=shutil.ignore_patterns(*PLUGIN_EXCLUDE_PATTERNS),
            )

    if has_helper:
        (plugin_dst / METALFX_UPSCALE.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(helper, plugin_dst / METALFX_UPSCALE)
    if has_vdb:
        (plugin_dst / VDB_WRITE.parent).mkdir(parents=True, exist_ok=True)
        shutil.copy2(vdb_writer, plugin_dst / VDB_WRITE)

    for name in RELEASE_SCRIPTS:
        shutil.copy2(root / RELEASE_SCRIPT_SOURCE_DIR / name, output / name)
        if name.endswith(".zsh"):
            (output / name).chmod(0o755)

    cycles_dst = output / "cycles" / "install-maya"
    shutil.copytree(
        cycles_install,
        cycles_dst,
        symlinks=True,
        ignore=shutil.ignore_patterns(*CYCLES_EXCLUDE_PATTERNS),
    )
    write_maya_usd_plug_info(cycles_dst / "hydra", usd_version)

    if mh_dir is not None:
        shutil.copytree(
            mh_dir,
            output / "mayahydra",
            symlinks=True,
            ignore=shutil.ignore_patterns(*MAYAHYDRA_EXCLUDE_PATTERNS),
        )

    licence_inventory = gather_licences(
        output,
        root=root,
        cycles_install=cycles_install,
        mayahydra_dir=mh_dir,
        cycles_libs_dir=libs_dir,
    )

    for binary_path, rel_path in iter_macho_files(output):
        relocate_macho(binary_path, rel_path)

    manifest = build_manifest(
        output,
        version=version,
        usd_version=usd_version,
        mayahydra_meta=mayahydra_meta,
        git_commit=commit,
        build_date=timestamp,
        has_metalfx_helper=has_helper,
        licence_inventory=licence_inventory,
        has_vdb_writer=has_vdb,
    )
    (plugin_dst / "release-manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    verify_stage(output, forbidden=forbidden)

    print(
        f"Staged Moldavite release in {output} "
        f"({manifest['file_count']} files, {manifest['total_size_bytes'] / (1024 * 1024):.1f} MiB)"
    )
    return output


# libheif (LGPL-3.0-or-later) and libaom were statically linked into Blender's prebuilt OpenImageIO;
# Moldavite ships an OIIO rebuilt without them (spike/cycles/build-oiio-noheif.zsh).
FORBIDDEN_OIIO_SYMBOL_PREFIXES = ("_heif_", "_aom_codec_")


def find_forbidden_symbols(nm_output: str, prefixes: tuple[str, ...] = FORBIDDEN_OIIO_SYMBOL_PREFIXES) -> list[str]:
    """Defined symbols in `nm -gU` output that belong to codecs Moldavite must not ship."""
    found = []
    for line in nm_output.splitlines():
        parts = line.split()
        if parts and parts[-1].startswith(prefixes):
            found.append(parts[-1])
    return found


def find_developer_symlinks(stage_dir: Path) -> list[str]:
    """Symlinks in the stage whose target is a developer path (/Users/..., /tmp/..., ...)."""
    bad = []
    for path in sorted(stage_dir.rglob("*")):
        if path.is_symlink() and is_developer_path(os.readlink(path)):
            bad.append(f"{path.relative_to(stage_dir).as_posix()} -> {os.readlink(path)}")
    return bad


def verify_stage(staged_dir: Path, *, forbidden: list[str] | None = None) -> dict:
    """Re-run all layout, exclusion, Mach-O, signature, plugInfo, manifest and (with `forbidden`)
    forbidden-string checks on a stage."""
    staged = staged_dir.resolve()
    if not staged.is_dir():
        raise FileNotFoundError(f"Staging directory does not exist: {staged}")

    manifest_path = staged / PLUGIN_DIRNAME / "release-manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing required staged path: {PLUGIN_DIRNAME}/release-manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("version", "maya", "maya_usd", "usd", "mayahydra", "git_commit", "build_date", "files"):
        if key not in manifest:
            raise RuntimeError(f"Manifest missing required field: {key}")

    required_paths = [f"{PLUGIN_DIRNAME}/{name}" for name in PACKAGE_FILES]
    required_paths += [f"{PLUGIN_DIRNAME}/maya_scripts", f"{PLUGIN_DIRNAME}/rendererDesc"]
    required_paths += list(RELEASE_SCRIPTS)
    required_paths += [
        "cycles/install-maya/silica-cycles-render",
        "cycles/install-maya/hydra/hdCycles.dylib",
        "cycles/install-maya/hydra/mayaUsdPlugInfo.json",
        "licenses/THIRD_PARTY_NOTICES.md",
    ]
    if manifest.get("mayahydra_included", True):
        required_paths.append("mayahydra/silica-mayahydra.json")
    for rel in required_paths:
        if not (staged / rel).exists():
            raise RuntimeError(f"Missing required staged path: {rel}")

    excluded = find_excluded_paths(staged)
    if excluded:
        raise RuntimeError(f"Excluded files present in stage: {', '.join(excluded[:10])}")
    bad_links = find_developer_symlinks(staged)
    if bad_links:
        raise RuntimeError(f"Symlinks with a development path in stage: {', '.join(bad_links[:10])}")

    plug_usd = read_plug_info_usd_version(staged / "cycles" / "install-maya" / "hydra" / "mayaUsdPlugInfo.json")
    if not plug_usd:
        raise RuntimeError("Invalid or empty USD version in cycles/install-maya/hydra/mayaUsdPlugInfo.json")
    if plug_usd != manifest["usd"]:
        raise RuntimeError(
            f"USD version mismatch: mayaUsdPlugInfo.json has {plug_usd}, manifest has {manifest['usd']}"
        )

    macho_files = iter_macho_files(staged)
    for binary_path, rel_path in macho_files:
        verify_macho(binary_path, rel_path)

    oiio_lib = staged / "cycles" / "install-maya" / "lib" / "libOpenImageIO.dylib"
    if is_binary(oiio_lib):
        forbidden_symbols = find_forbidden_symbols(run("nm", "-gU", "-arch", "arm64", str(oiio_lib)))
        if forbidden_symbols:
            raise RuntimeError(
                "libOpenImageIO.dylib contains HEIF/AVIF codec code (libheif is LGPL; rebuild with "
                f"spike/cycles/build-oiio-noheif.zsh): {', '.join(forbidden_symbols[:5])}"
            )

    manifest_rel = f"{PLUGIN_DIRNAME}/release-manifest.json"
    actual_files = collect_file_list(staged, exclude={manifest_rel})
    expected_map = {entry["path"]: entry for entry in manifest["files"]}
    actual_map = {entry["path"]: entry for entry in actual_files}
    missing = sorted(set(expected_map) - set(actual_map))
    extra = sorted(set(actual_map) - set(expected_map))
    if missing or extra:
        raise RuntimeError(f"Manifest file list mismatch (missing={missing[:5]}, extra={extra[:5]})")
    for rel_key, expected_entry in expected_map.items():
        if actual_map[rel_key]["size"] != expected_entry["size"]:
            raise RuntimeError(
                f"Size mismatch for {rel_key}: expected {expected_entry['size']}, got {actual_map[rel_key]['size']}"
            )

    check_forbidden(staged, forbidden)

    return {
        "staged": str(staged),
        "macho_count": len(macho_files),
        "file_count": len(actual_files),
        "total_size_bytes": sum(item["size"] for item in actual_files),
        "usd": plug_usd,
        "version": manifest["version"],
        "release": manifest.get("release") or release_name(manifest["version"], manifest["maya"]),
    }


def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    if info.name.endswith(".DS_Store"):
        return None
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def create_archive(staged_dir: Path, archive_path: Path, top_name: str | None = None) -> Path:
    """Write `<archive_path>` (.tar.gz) and `<archive_path>.sha256`. The archive's top folder is
    `top_name` (default: the release name from the stage's manifest), whatever the stage is called."""
    staged_dir = staged_dir.resolve()
    archive_path = archive_path.resolve()
    if staged_dir == archive_path or staged_dir in archive_path.parents:
        raise ValueError("The archive must be written outside the staged directory")
    if top_name is None:
        manifest = json.loads((staged_dir / PLUGIN_DIRNAME / "release-manifest.json").read_text(encoding="utf-8"))
        top_name = manifest.get("release") or release_name(manifest["version"], manifest["maya"])
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(staged_dir, arcname=top_name, filter=_tar_filter)
    digest = sha256_of(archive_path)
    sha_file = archive_path.with_name(archive_path.name + ".sha256")
    sha_file.write_text(f"{digest}  {archive_path.name}\n", encoding="utf-8")
    print(f"Created archive {archive_path} (top folder {top_name}, SHA-256: {digest[:16]}...)")
    return archive_path


def main(argv: list[str] | None = None) -> int:
    try:
        return _main(argv)
    except (RuntimeError, FileNotFoundError, FileExistsError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


def _main(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", nargs="?", type=Path,
                        help="New staging directory (conventionally named Moldavite-<version>-maya2027.3-macos-arm64)")
    parser.add_argument("--verify", type=Path, default=None, metavar="DIR", help="Verify an existing staged directory")
    parser.add_argument("--cycles-dir", type=Path, default=None,
                        help=f"Cycles root (default $SILICA_CYCLES_DIR or {DEFAULT_CYCLES_DIR})")
    parser.add_argument("--mayahydra-dir", type=Path, default=None,
                        help=f"MayaHydra install (default $SILICA_MAYAHYDRA_DIR or {DEFAULT_MAYAHYDRA_DIR})")
    parser.add_argument("--no-mayahydra", action="store_true", help="Stage a release without the patched MayaHydra")
    parser.add_argument("--version", default=None, help="Release version, part of the folder name (default <date>-<git commit>)")
    parser.add_argument("--archive", type=Path, default=None, metavar="FILE.tar.gz",
                        help="Also write this .tar.gz and FILE.tar.gz.sha256")
    parser.add_argument("--forbid", type=Path, action="append", default=[], metavar="FILE",
                        help="Text file of substrings (one per line) that must not occur in any staged file, "
                             "text or binary; keep the file outside the repository")
    args = parser.parse_args(argv)

    forbidden: list[str] | None = None
    if args.forbid:
        forbidden = []
        for forbid_file in args.forbid:
            forbidden.extend(load_forbidden(forbid_file))

    if args.verify is not None:
        summary = verify_stage(args.verify.resolve(), forbidden=forbidden)
        print(
            f"Verified Moldavite stage {summary['staged']} "
            f"({summary['file_count']} files, {summary['macho_count']} Mach-O binaries, "
            f"{summary['total_size_bytes'] / (1024 * 1024):.1f} MiB, USD {summary['usd']})"
        )
        if args.archive:
            create_archive(args.verify, args.archive)
        return 0

    if args.output is None:
        parser.error("Provide an output staging directory, or pass --verify <staged dir>.")
    if args.no_mayahydra and args.mayahydra_dir is not None:
        parser.error("--no-mayahydra and --mayahydra-dir exclude each other.")

    staged = stage(
        args.output.resolve(),
        cycles_dir=args.cycles_dir,
        mayahydra_dir=args.mayahydra_dir,
        include_mayahydra=not args.no_mayahydra,
        version=args.version,
        forbidden=forbidden,
    )
    if args.archive:
        create_archive(staged, args.archive)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
