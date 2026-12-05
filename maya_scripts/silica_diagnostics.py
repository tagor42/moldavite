"""Moldavite — Collect Diagnostics zip bundler (P4.3).

Writes one zip archive containing:
- Moldavite and Cycles versions
- Render settings
- Scene Check output
- Last driver / queue logs
- Active Moldavite.mod module file
- Environment variables Moldavite reads (with key/token-like values dropped)
- Last crash report (.ips / .crash) ONLY when `include_crash_reports=True` (with environment blocks stripped)

Contains NO scene geometry or textures unless `include_scene_assets=True`.
Paths under `$HOME` are shortened to `~`, and absolute paths outside `$HOME`
(such as `/Volumes/...` or other users' paths) are redacted.

No sys.path mutations are performed at import or run time.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent

# Environment variable prefixes / exact keys that Moldavite reads.
SILICA_ENV_PREFIXES: tuple[str, ...] = (
    "SILICA_",
    "CYCLES_",
    "HD_CYCLES_",
)
SILICA_ENV_KEYS: tuple[str, ...] = (
    "MAYA_APP_DIR",
    "MAYA_MODULE_PATH",
    "MAYA_LOCATION",
    "PXR_PLUGINPATH_NAME",
    "OCIO",
    "XDG_CACHE_HOME",
)

# Extensions treated as scene geometry or textures (never included unless opted in).
SCENE_ASSET_EXTENSIONS: frozenset[str] = frozenset({
    ".ma", ".mb", ".fbx", ".obj", ".abc", ".usd", ".usda", ".usdc", ".usdz",
    ".vdb", ".exr", ".hdr", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".tx",
    ".tga", ".bmp", ".webp", ".mp4", ".mov",
})

_MAX_LOG_BYTES = 512 * 1024  # 512 KiB tail per log/crash file

_SECRET_KEY_RE = re.compile(
    r"(?:KEY|TOKEN|SECRET|PASS(?:WORD|WD)?|AUTH|CREDENTIAL|LICENSE|LICENCE|BEARER|COOKIE|PRIVATE|CERT)",
    re.IGNORECASE,
)
_SECRET_VAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"),  # JWT
    re.compile(r"\b(?:sk|pk|rk|ghp|gho|ghu|ghs|ghr|glpat|xox[baprs]|AIza)[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{12,}\b", re.IGNORECASE),
    re.compile(r"^[0-9a-fA-F]{32,}$"),  # raw hex key/token
)

# Absolute paths outside $HOME that are safe macOS system/app prefixes (kept readable).
# Temp, /var/folders, /Volumes and Application Support carry project and user names: never readable.
_SAFE_ABS_PREFIXES: tuple[str, ...] = (
    "/Applications/",
    "/System/",
    "/Library/Frameworks/",
    "/usr/",
    "/bin/",
    "/sbin/",
)

# A path runs until a quote, comma, newline, `)`, `]`, `>` or end of text, so it may contain spaces.
_ABS_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_~:./])"  # not inside a URL (scheme://host/...) or a relative path
    r"(/[^\s/\"'`,)\]>][^/\n\"'`,)\]>]*(?:/[^/\n\"'`,)\]>]*)+)"
)


def looks_like_secret(key: str, value: str) -> bool:
    """Return True if an env var name or value looks like a key, token, or credential."""
    if _SECRET_KEY_RE.search(key or ""):
        return True
    val = (value or "").strip()
    if not val:
        return False
    for pat in _SECRET_VAL_PATTERNS:
        if pat.search(val):
            return True
    # Opaque high-entropy token without path separators or spaces (e.g. API keys / base64 tokens >= 24 chars)
    if (
        len(val) >= 24
        and "/" not in val
        and "\\" not in val
        and " " not in val
        and re.fullmatch(r"[A-Za-z0-9_+=/.-]+", val)
        and any(c.isdigit() for c in val)
        and any(c.isalpha() for c in val)
    ):
        return True
    return False


def redact_paths_in_text(text: str, home_dir: str | Path | None = None) -> str:
    """Replace `$HOME` with `~` and redact absolute paths outside `$HOME` (e.g. `/Volumes/...`)."""
    if not text:
        return text
    homes: list[str] = []
    if home_dir is not None:
        h = str(home_dir).rstrip("/")
        if h:
            homes.append(h)
        try:
            hr = str(Path(home_dir).resolve()).rstrip("/")
            if hr and hr not in homes:
                homes.append(hr)
        except OSError:
            pass
    else:
        for cand in (os.environ.get("HOME", ""), str(Path.home())):
            c = cand.rstrip("/")
            if c and c not in homes:
                homes.append(c)
            try:
                cr = str(Path(cand).resolve()).rstrip("/")
                if cr and cr not in homes:
                    homes.append(cr)
            except OSError:
                pass
    out = text
    for h in sorted(homes, key=len, reverse=True):
        out = out.replace(h, "~")

    def _redact_abs(match: re.Match[str]) -> str:
        full = match.group(1)
        for safe in _SAFE_ABS_PREFIXES:
            if full.startswith(safe):
                # Keep only the first whitespace-delimited token; anything after a space may be
                # another (private) path, so scan it again.
                parts = re.split(r"(\s+)", full, maxsplit=1)
                if len(parts) == 1:
                    return full
                return parts[0] + parts[1] + _ABS_PATH_RE.sub(_redact_abs, parts[2])
        return "<REDACTED_PATH>"

    return _ABS_PATH_RE.sub(_redact_abs, out)


# Backward-compatible alias
shorten_home_in_text = redact_paths_in_text


def strip_crash_environment(text: str) -> str:
    """Strip environment blocks from `.ips` (JSON header + JSON body) or `.crash` reports."""
    if not text:
        return text

    # Apple `.ips` v2 format: line 1 is JSON header, remainder is JSON payload
    stripped = text.lstrip()
    if stripped.startswith("{"):
        lines = text.splitlines(keepends=True)
        # Try 2-part JSON (.ips) or single JSON document
        header_obj = None
        body_obj = None
        body_text = text
        if len(lines) >= 2:
            try:
                header_obj = json.loads(lines[0])
                body_text = "".join(lines[1:])
                body_obj = json.loads(body_text)
            except (ValueError, TypeError):
                header_obj = None
                body_obj = None
        if body_obj is None:
            try:
                body_obj = json.loads(text)
            except (ValueError, TypeError):
                body_obj = None

        if isinstance(body_obj, dict):
            _ENV_KEYS = {
                "environment", "env", "procEnvironment", "processEnvironment",
                "environmentVariables", "envVars",
            }

            def _prune(obj: Any) -> Any:
                if isinstance(obj, dict):
                    return {
                        k: "<STRIPPED_ENV>" if k in _ENV_KEYS else _prune(v)
                        for k, v in obj.items()
                    }
                if isinstance(obj, list):
                    return [_prune(v) for v in obj]
                return obj

            clean_body = _prune(body_obj)
            if isinstance(header_obj, dict):
                clean_header = _prune(header_obj)
                return json.dumps(clean_header, ensure_ascii=False) + "\n" + json.dumps(clean_body, indent=2, ensure_ascii=False) + "\n"
            return json.dumps(clean_body, indent=2, ensure_ascii=False) + "\n"

    # Text `.crash` or malformed `.ips`: strip Environment: blocks and `"environment": { ... }` / `[ ... ]`
    out = re.sub(
        r'"(?:environment|env|procEnvironment|processEnvironment|environmentVariables|envVars)"\s*:\s*(?:\{[^{}]*\}|\[[^\[\]]*\])',
        '"environment": "<STRIPPED_ENV>"',
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    out_lines: list[str] = []
    skipping_env = False
    for line in out.splitlines(keepends=True):
        if re.match(r"^\s*(?:Process\s+)?Environment(?:\s+Variables)?\s*:\s*$", line, re.IGNORECASE):
            skipping_env = True
            out_lines.append("Environment: <STRIPPED_ENV>\n")
            continue
        if skipping_env:
            # Blank line or new top-level section header ends the environment block
            if not line.strip() or (not line[0].isspace() and ":" in line and "=" not in line.split(":", 1)[0]):
                skipping_env = False
                out_lines.append(line)
            continue
        out_lines.append(line)
    return "".join(out_lines)


def sanitize_value(obj: Any, home_dir: str | Path | None = None) -> Any:
    """Recursively redact paths in strings inside dicts, lists, and tuples."""
    if isinstance(obj, str):
        return redact_paths_in_text(obj, home_dir)
    if isinstance(obj, Path):
        return redact_paths_in_text(str(obj), home_dir)
    if isinstance(obj, dict):
        return {str(k): sanitize_value(v, home_dir) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_value(v, home_dir) for v in obj]
    return obj


def collect_silica_env(env: dict[str, str] | None = None, home_dir: str | Path | None = None) -> dict[str, str]:
    """Return only the environment variables Moldavite reads, dropping key/token-like values and redacting paths."""
    src = os.environ if env is None else env
    picked: dict[str, str] = {}
    for key in sorted(src.keys()):
        if key in SILICA_ENV_KEYS or any(key.startswith(pref) for pref in SILICA_ENV_PREFIXES):
            raw_val = str(src[key])
            if looks_like_secret(key, raw_val):
                continue
            picked[key] = redact_paths_in_text(raw_val, home_dir)
    return picked


def _git_short_head(repo_dir: Path) -> str:
    try:
        res = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=3,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _read_tail_text(path: Path, max_bytes: int = _MAX_LOG_BYTES) -> str:
    data = path.read_bytes()
    if len(data) > max_bytes:
        data = data[-max_bytes:]
        prefix = f"... [truncated to last {max_bytes} bytes] ...\n"
    else:
        prefix = ""
    return prefix + data.decode("utf-8", errors="replace")


def _find_module_file(env: dict[str, str] | None = None, home_dir: str | Path | None = None) -> Path | None:
    src = os.environ if env is None else env
    candidates: list[Path] = []
    maya_app = src.get("MAYA_APP_DIR")
    if maya_app:
        candidates.append(Path(maya_app) / "2027" / "modules" / "Moldavite.mod")
    for entry in (src.get("MAYA_MODULE_PATH") or "").split(os.pathsep):
        if entry.strip():
            candidates.append(Path(entry.strip()) / "Moldavite.mod")
    h = Path(home_dir) if home_dir is not None else Path.home()
    candidates.append(h / "Library" / "Preferences" / "Autodesk" / "maya" / "2027" / "modules" / "Moldavite.mod")
    for cand in candidates:
        try:
            if cand.is_file():
                return cand
        except OSError:
            continue
    return None


def _find_recent_files(dirs: list[Path], patterns: tuple[str, ...], limit: int = 5) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        try:
            if not d.is_dir():
                continue
            for pat in patterns:
                for p in d.glob(pat):
                    if not p.is_file():
                        continue
                    rp = p.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        found.append(p)
        except OSError:
            continue
    found.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0.0, reverse=True)
    return found[:limit]


def _collect_versions(cmds_mod: Any, home_dir: str | Path | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "silica_project_dir": redact_paths_in_text(str(PROJECT_DIR), home_dir),
        "silica_git_commit": _git_short_head(PROJECT_DIR.parent),
    }
    if cmds_mod is not None:
        try:
            info["maya_version"] = str(cmds_mod.about(version=True))
            info["maya_api_version"] = str(cmds_mod.about(apiVersion=True))
        except Exception:
            pass
    try:
        import cycles_render

        install = cycles_render.find_install()
        info["cycles_install_root"] = (
            redact_paths_in_text(str(install.root), home_dir) if install is not None else None
        )
    except Exception as exc:
        info["cycles_install_error"] = redact_paths_in_text(str(exc), home_dir)
    return info


_UNSET = object()


def collect_diagnostics_zip(
    output_zip: str | Path | None = None,
    *,
    include_scene_assets: bool = False,
    include_crash_reports: bool = False,
    cmds_mod: Any = _UNSET,
    env: dict[str, str] | None = None,
    home_dir: str | Path | None = None,
    log_dirs: list[Path] | None = None,
    crash_dirs: list[Path] | None = None,
    module_file: Path | None = None,
    max_logs: int = 5,
    max_crashes: int = 2,
) -> Path:
    """Create a Moldavite diagnostics zip archive and return its path."""
    if cmds_mod is _UNSET:
        cmds_mod = sys.modules.get("maya.cmds")

    ts = time.strftime("%Y%m%d-%H%M%S")
    if output_zip is None:
        out_path = Path(tempfile.gettempdir()) / f"silica-diagnostics-{ts}.zip"
    else:
        out_path = Path(output_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    versions = _collect_versions(cmds_mod, home_dir)
    silica_env = collect_silica_env(env=env, home_dir=home_dir)

    settings: dict[str, Any] = {}
    if cmds_mod is not None:
        try:
            import silica_maya

            settings = sanitize_value(silica_maya.read_render_settings(), home_dir)
        except Exception as exc:
            settings = {"error": redact_paths_in_text(str(exc), home_dir)}

    scene_check_data: dict[str, Any] = {}
    if cmds_mod is not None:
        try:
            import silica_scene_support

            scene_check_data["scene_check"] = sanitize_value(
                silica_scene_support.scene_check(cmds_mod), home_dir
            )
        except Exception as exc:
            scene_check_data["scene_check_error"] = redact_paths_in_text(str(exc), home_dir)
        try:
            import silica_maya

            scene_check_data["scene_doctor"] = sanitize_value(
                silica_maya.run_scene_doctor(auto_fix=False), home_dir
            )
        except Exception as exc:
            scene_check_data["scene_doctor_error"] = redact_paths_in_text(str(exc), home_dir)

    # Locate driver/queue logs
    if log_dirs is None:
        candidate_log_dirs = [Path(tempfile.gettempdir())]
        raw_out = settings.get("output_dir") if isinstance(settings, dict) else None
        if isinstance(raw_out, str) and raw_out and "<REDACTED_PATH>" not in raw_out:
            expanded = raw_out.replace("~", str(home_dir or Path.home()), 1) if raw_out.startswith("~") else raw_out
            candidate_log_dirs.insert(0, Path(expanded))
    else:
        candidate_log_dirs = list(log_dirs)
    recent_logs = _find_recent_files(
        candidate_log_dirs,
        ("*.queue.log", "*cycles*.log", "*silica*.log", "*.batch_report.json", "*.batch_report.md"),
        limit=max_logs,
    )

    # Locate crash reports ONLY when explicitly opted in
    recent_crashes: list[Path] = []
    if include_crash_reports:
        if crash_dirs is None:
            h = Path(home_dir) if home_dir is not None else Path.home()
            candidate_crash_dirs = [h / "Library" / "Logs" / "DiagnosticReports"]
        else:
            candidate_crash_dirs = list(crash_dirs)
        recent_crashes = _find_recent_files(
            candidate_crash_dirs,
            ("*Maya*.ips", "*Maya*.crash", "*cycles*.ips", "*cycles*.crash", "*silica*.ips", "*silica*.crash"),
            limit=max_crashes,
        )

    mod_path = module_file if module_file is not None else _find_module_file(env=env, home_dir=home_dir)

    included_files: list[str] = []
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        def _write_json(arcname: str, payload: Any) -> None:
            zf.writestr(arcname, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            included_files.append(arcname)

        _write_json("versions.json", versions)
        _write_json("settings.json", settings)
        _write_json("scene_check.json", scene_check_data)
        _write_json("environment.json", silica_env)

        if mod_path is not None and mod_path.is_file():
            try:
                mod_txt = redact_paths_in_text(mod_path.read_text(encoding="utf-8", errors="replace"), home_dir)
                zf.writestr(f"module/{mod_path.name}", mod_txt)
                included_files.append(f"module/{mod_path.name}")
            except OSError:
                pass

        for log_p in recent_logs:
            try:
                txt = redact_paths_in_text(_read_tail_text(log_p), home_dir)
                arc = f"logs/{log_p.name}"
                zf.writestr(arc, txt)
                included_files.append(arc)
            except OSError:
                continue

        for idx, crash_p in enumerate(recent_crashes, start=1):
            try:
                raw_txt = _read_tail_text(crash_p)
                clean_txt = redact_paths_in_text(strip_crash_environment(raw_txt), home_dir)
                arc = f"crash_reports/crash_{idx:02d}{crash_p.suffix}"
                zf.writestr(arc, clean_txt)
                included_files.append(arc)
            except OSError:
                continue

        if include_scene_assets and cmds_mod is not None:
            try:
                scene_name = (cmds_mod.file(q=True, sceneName=True) or "").strip()
                if scene_name and Path(scene_name).is_file():
                    sp = Path(scene_name)
                    zf.write(sp, arcname=f"scene_assets/{sp.name}")
                    included_files.append(f"scene_assets/{sp.name}")
            except Exception:
                pass

        manifest = {
            "include_scene_assets": bool(include_scene_assets),
            "include_crash_reports": bool(include_crash_reports),
            "files": included_files,
            "module_file": redact_paths_in_text(str(mod_path), home_dir) if mod_path else None,
            "logs_count": len(recent_logs),
            "crash_reports_count": len(recent_crashes),
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    return out_path


def collect_diagnostics_ui(*_args) -> Path | None:
    """Interactive Maya entrypoint for 'Moldavite > Collect Diagnostics...'."""
    from maya import cmds

    include_assets = False
    include_crashes = False
    target_zip: Path | None = None
    if not cmds.about(batch=True):
        choice = cmds.confirmDialog(
            title="Moldavite — Collect Diagnostics",
            message=(
                "Create a diagnostics zip (versions, settings, Scene Check, recent logs, "
                "Moldavite.mod, and sanitized Moldavite env vars)?\n\n"
                "Home paths are shortened to '~' and paths outside '~' are redacted.\n"
                "Crash reports and scene files are NOT included unless you opt in below."
            ),
            button=[
                "Diagnostics Only (Recommended)",
                "Include Crash Reports",
                "Include Crash Reports + Scene File",
                "Cancel",
            ],
            defaultButton="Diagnostics Only (Recommended)",
            cancelButton="Cancel",
            dismissString="Cancel",
        )
        if choice == "Cancel":
            return None
        include_crashes = choice in ("Include Crash Reports", "Include Crash Reports + Scene File")
        include_assets = (choice == "Include Crash Reports + Scene File")
        picked = cmds.fileDialog2(
            caption="Save Moldavite Diagnostics Zip",
            fileFilter="Zip Archive (*.zip)",
            fileMode=0,
        )
        if not picked:
            return None
        target_zip = Path(picked[0])
        if target_zip.suffix.lower() != ".zip":
            target_zip = target_zip.with_suffix(".zip")

    out = collect_diagnostics_zip(
        output_zip=target_zip,
        include_scene_assets=include_assets,
        include_crash_reports=include_crashes,
        cmds_mod=cmds,
    )
    print(f"[Moldavite] Diagnostics written to: {out}")
    if not cmds.about(batch=True):
        cmds.inViewMessage(amg=f"Moldavite diagnostics saved: <hl>{out.name}</hl>", pos="midCenterTop", fade=True)
    return out
