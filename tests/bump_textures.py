"""Deterministic bump/normal test textures (numpy only), shared by the lab and the verify test.

All patterns are analytic in UV, so the same pattern can be sampled at any resolution. Rows run from v = 1 (top).
Each returns (h, dh/du, dh/dv) with h in [0, 1].
"""
from __future__ import annotations

import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np

TAU = 2 * np.pi


def uv_grid(res):
    u = (np.arange(res) + 0.5) / res
    v = 1.0 - (np.arange(res) + 0.5) / res
    return np.meshgrid(u, v)  # U[j,i], V[j,i]


def eggcrate(res, k=8):
    U, V = uv_grid(res)
    h = 0.5 + 0.5 * np.cos(TAU * k * U) * np.cos(TAU * k * V)
    hu = -0.5 * TAU * k * np.sin(TAU * k * U) * np.cos(TAU * k * V)
    hv = -0.5 * TAU * k * np.cos(TAU * k * U) * np.sin(TAU * k * V)
    return h, hu, hv


def pores(res, cells=12, radius=0.28, seed=7):
    """Skin pores: one gaussian dimple per jittered cell (1 = skin level, dimples down to ~0)."""
    U, V = uv_grid(res)
    rng = np.random.default_rng(seed)
    jit = rng.uniform(-0.2, 0.2, (cells, cells, 2))
    dep = rng.uniform(0.6, 1.0, (cells, cells))
    h = np.ones_like(U)
    hu = np.zeros_like(U)
    hv = np.zeros_like(U)
    sig = radius / cells * 0.5
    for ci in range(cells):
        for cj in range(cells):
            cu = (ci + 0.5 + jit[ci, cj, 0]) / cells
            cv = (cj + 0.5 + jit[ci, cj, 1]) / cells
            du, dv = U - cu, V - cv
            g = dep[ci, cj] * np.exp(-(du * du + dv * dv) / (2 * sig * sig))
            h -= g
            hu += g * du / (sig * sig)
            hv += g * dv / (sig * sig)
    return h, hu, hv


def weave(res, k=16):
    U, V = uv_grid(res)
    sa, sb = np.sin(TAU * k * U), np.sin(TAU * k * V)
    ca, cb = np.cos(TAU * k * U) * TAU * k, np.cos(TAU * k * V) * TAU * k
    h = 0.4 + 0.25 * (sa + sb) + 0.1 * sa * sb
    hu = 0.25 * ca + 0.1 * ca * sb
    hv = 0.25 * cb + 0.1 * sa * cb
    return h, hu, hv


def ramp(res):
    U, _ = uv_grid(res)
    return U.copy(), np.ones_like(U), np.zeros_like(U)


PATTERNS = {"eggcrate": eggcrate, "pores": pores, "weave": weave, "ramp": ramp}


def normals_from_height(hu, hv, depth, size):
    """Tangent-space normal (OpenGL: +Y = +v) of the surface z = depth * h on a face of `size` world units per UV."""
    sx, sy = -depth * hu / size, -depth * hv / size
    n = np.stack([sx, sy, np.ones_like(sx)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def encode_normals(n):
    return np.clip(n * 0.5 + 0.5, 0, 1)


def write_png(path, arr, bits=8):
    """arr: HxW or HxWx3 float in [0, 1]."""
    a = np.clip(np.asarray(arr, dtype=np.float64), 0, 1)
    maxv = (1 << bits) - 1
    q = np.round(a * maxv).astype(">u2" if bits == 16 else np.uint8)
    h, w = q.shape[:2]
    ctype = 0 if q.ndim == 2 else 2
    raw = b"".join(b"\x00" + q[j].tobytes() for j in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, ctype, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


def write_pfm(path, arr):
    a = np.asarray(arr, dtype="<f4")
    h, w = a.shape[:2]
    with open(path, "wb") as f:
        f.write((b"Pf\n" if a.ndim == 2 else b"PF\n") + f"{w} {h}\n-1.0\n".encode())
        f.write(np.ascontiguousarray(a[::-1]).tobytes())


def write_exr(path, arr, oiiotool):
    pfm = Path(str(path) + ".pfm")
    write_pfm(pfm, arr)
    subprocess.run([oiiotool, str(pfm), "-d", "float", "-o", str(path)], check=True)
    pfm.unlink()
