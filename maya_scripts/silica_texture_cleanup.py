"""Find Moldavite's old tiled sidecars and move confirmed files to the macOS Trash."""

from __future__ import annotations

import glob
import os
import shutil
from pathlib import Path

_SIGNATURE = b".silica-tx-"


def _is_silica_tx(path: Path) -> bool:
    try:
        if path.suffix.lower() != ".tx" or path.is_symlink() or not path.is_file():
            return False
        with path.open("rb") as handle:
            tail = b""
            while chunk := handle.read(1024 * 1024):
                data = tail + chunk
                if _SIGNATURE in data:
                    return True
                tail = data[-(len(_SIGNATURE) - 1):]
    except OSError:
        pass
    return False


def _matching_paths(path: Path):
    if "<UDIM>" not in str(path):
        yield path
        return
    pattern = glob.escape(str(path)).replace("<UDIM>", "[0-9]" * 4)
    yield from map(Path, glob.iglob(pattern))


def find_silica_tx(paths) -> list[Path]:
    """Find signed .tx sidecars for source image paths and <UDIM> templates."""
    candidates = set()
    explicit_tx = set()
    for raw in paths:
        if not raw:
            continue
        path = Path(raw).expanduser()
        if not path.suffix:
            continue
        path = path.parent.resolve() / path.name
        if path.suffix.lower() == ".tx":
            # A .tx may itself be a source asset used by another file node.
            explicit_tx.update(str(tx.resolve()).casefold() for tx in _matching_paths(path))
        else:
            candidates.update(_matching_paths(path.with_suffix(".tx")))
    return [path for path in sorted(candidates)
            if str(path).casefold() not in explicit_tx and _is_silica_tx(path)]


def _reserve_trash_name(directory: Path, path: Path) -> Path:
    destination = directory / path.name
    index = 1
    while True:
        try:
            with destination.open("xb"):
                pass
            return destination
        except FileExistsError:
            destination = directory / f"{path.stem} ({index}){path.suffix}"
            index += 1


def trash_files(files) -> dict[Path, Path]:
    """Move signed files to Trash, returning the original and destination paths."""
    directory = Path.home() / ".Trash"
    moved = {}
    for path in dict.fromkeys(map(Path, files)):
        if not _is_silica_tx(path):
            print(f"[Moldavite] Skipped unsigned or unavailable .tx: {path}")
            continue
        destination = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            destination = _reserve_trash_name(directory, path)
            shutil.move(str(path), str(destination))
        except OSError as exc:
            print(f"[Moldavite] Could not move {path} to Trash: {exc}")
            if destination is not None:
                try:
                    destination.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    print(f"[Moldavite] Could not remove the incomplete Trash copy {destination}: {cleanup_error}")
            continue
        moved[path] = destination
        print(f"[Moldavite] Moved {path} to {destination}")
    return moved


def show_cleanup(cmds) -> dict[Path, Path]:
    """Preview sidecars for the current scene and require explicit confirmation."""
    from cycles_textures import udim_template

    paths = []
    for node in cmds.ls(type="file") or []:
        raw = (cmds.getAttr(f"{node}.fileTextureName") or "").strip()
        if raw:
            mode = int(cmds.getAttr(f"{node}.uvTilingMode") or 0)
            path = os.path.expanduser(os.path.expandvars(raw))
            if not os.path.isabs(path):
                path = cmds.workspace(expandName=path)
            paths.append(udim_template(path, mode))

    files = []
    size = 0
    for path in find_silica_tx(paths):
        try:
            size += path.stat().st_size
        except OSError:
            continue
        files.append(path)

    title = "Clean Up Moldavite .tx Files"
    if not files:
        message = "No Moldavite .tx sidecars found for this scene."
        cmds.confirmDialog(title=title, message=message, button=["OK"])
        print(f"[Moldavite] {message}")
        return {}

    folders = "\n".join(sorted({str(path.parent) for path in files}))
    preview = "\n".join(map(str, files[:12]))
    if len(files) > 12:
        preview += f"\n… and {len(files) - 12} more. See the Script Editor for the full list."
    print("[Moldavite] Found these .tx sidecars:\n" + "\n".join(map(str, files)))
    confirm = "Move to Trash"
    choice = cmds.confirmDialog(
        title=title,
        message=f"Move {len(files)} Moldavite .tx file(s) ({size:,} bytes) to the Trash?\n\n"
                f"Folders\n{folders}\n\nFiles\n{preview}",
        button=[confirm, "Cancel"], defaultButton="Cancel", cancelButton="Cancel", dismissString="Cancel",
    )
    if choice != confirm:
        print(f"[Moldavite] Cleanup cancelled. All {len(files)} sidecar(s) were left in place.")
        return {}
    moved = trash_files(files)
    print(f"[Moldavite] Moved {len(moved)} of {len(files)} Moldavite .tx sidecar(s) to the Trash.")
    return moved
