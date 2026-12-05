"""Binary handoff for Maya fluid grids to silica-vdb-write.

The grid data is tightly packed little-endian float32, X varying fastest,
then Y, then Z. Vector samples have interleaved XYZ components.
"""

from __future__ import annotations

from array import array
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def make_header(resolution, dimensions, grids):
    """Describe dense, cell-centred grids in the fluid's local space."""
    resolution = tuple(int(n) for n in resolution)
    dimensions = tuple(float(n) for n in dimensions)
    if len(resolution) != 3 or any(n < 1 for n in resolution):
        raise ValueError("fluid resolution must have three positive values")
    if len(dimensions) != 3 or any(d <= 0 for d in dimensions):
        raise ValueError("fluid dimensions must have three positive values")
    voxel = [d / n for d, n in zip(dimensions, resolution)]
    origin = [-d / 2 + v / 2 for d, v in zip(dimensions, voxel)]
    count = resolution[0] * resolution[1] * resolution[2]
    entries = []
    offset = 0
    for name, kind in grids:
        if not name or not all(c.isalnum() or c == "_" for c in name):
            raise ValueError(f"invalid grid name: {name!r}")
        if kind not in ("float", "vec3s"):
            raise ValueError(f"invalid grid type: {kind!r}")
        if any(item["name"] == name for item in entries):
            raise ValueError(f"duplicate grid: {name}")
        entries.append({"name": name, "type": kind, "offset": offset})
        offset += count * (3 if kind == "vec3s" else 1) * 4
    return {"resolution": list(resolution), "voxel_size": voxel,
            "origin": origin, "grids": entries, "byte_count": offset}


def _float_bytes(values, count):
    floats = array("f", values)
    if floats.itemsize != 4:
        raise RuntimeError("this Python build has no 32-bit float array")
    if len(floats) != count:
        raise ValueError(f"expected {count} float32 values, got {len(floats)}")
    if sys.byteorder != "little":
        floats.byteswap()
    return floats.tobytes()


def encode_grids(resolution, dimensions, grids):
    """Return (JSON header, raw bytes) for [(name, kind, values), ...]."""
    spec = [(name, kind) for name, kind, _ in grids]
    header = make_header(resolution, dimensions, spec)
    count = header["resolution"][0] * header["resolution"][1] * header["resolution"][2]
    raw = b"".join(_float_bytes(values, count * (3 if kind == "vec3s" else 1))
                   for _, kind, values in grids)
    return json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"), raw


def write_vdb(resolution, dimensions, grids, *, cache_root=None, helper=None):
    """Convert grids once per content hash and return the persistent VDB path."""
    header, raw = encode_grids(resolution, dimensions, grids)
    digest = hashlib.sha256(header + raw).hexdigest()
    root = (Path(cache_root) if cache_root is not None else
            Path.home() / "Library/Caches/Silica") / "fluids"
    root.mkdir(parents=True, exist_ok=True)
    destination = root / f"{digest}.vdb"
    if destination.is_file():
        return destination
    executable = (Path(helper) if helper is not None else
                  Path(os.environ.get("SILICA_BIN_DIR") or Path(__file__).resolve().parents[1] / "bin") /
                  "silica-vdb-write")
    if not executable.is_file():
        raise FileNotFoundError(f"Maya fluid VDB writer is missing: {executable}")
    header_path = root / f"{digest}.{os.getpid()}.json"
    raw_path = root / f"{digest}.{os.getpid()}.raw"
    temporary = root / f"{digest}.{os.getpid()}.vdb"
    try:
        header_path.write_bytes(header)
        raw_path.write_bytes(raw)
        subprocess.run([str(executable), str(header_path), str(raw_path), str(temporary)], check=True)
        os.replace(temporary, destination)
    finally:
        for path in (header_path, raw_path, temporary):
            path.unlink(missing_ok=True)
    return destination
