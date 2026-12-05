"""Pure-Python unit tests for aiStandardHair translation, hair curve export helpers,
Ogawa Alembic curve reading, and Cycles USD hair authoring (no Maya or pxr required)."""

from __future__ import annotations

import math
import os
import struct
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))

import cycles_hair as ch
import cycles_materials as cm
import silica_viewport_overrides as ov


# ---------------------------------------------------------------------------
# Minimal fakes for Maya cmds and pxr (Usd / UsdGeom / UsdShade / Sdf / Gf / Vt)
# ---------------------------------------------------------------------------


class FakeCmds:
    def __init__(self):
        self.nodes: dict[str, str] = {}
        self.attrs: dict[str, object] = {}
        self.edges: dict[str, str] = {}
        self.outgoing: dict[str, list[tuple[str, str]]] = {}
        self.parents: dict[tuple[str, str], str] = {}
        self.members: dict[str, list[str]] = {}
        self.multi_indices: dict[str, list[int]] = {}

    def add(self, name: str, kind: str, **attrs) -> str:
        if kind == "aiStandardHair":
            attrs = {**ch.STANDARD_HAIR_DEFAULTS, **attrs}
        elif kind == "file":
            attrs = {"outColor": (0.0, 0.0, 0.0), "fileTextureName": "/maps/tex.exr", "colorSpace": "Raw", **attrs}
        self.nodes[name] = kind
        for k, v in attrs.items():
            self.attrs[f"{name}.{k}"] = v
        return name

    def wire(self, src: str, dst: str, *, parent: str | None = None) -> None:
        self.edges[dst] = src
        src_node = src.split(".", 1)[0]
        self.outgoing.setdefault(src_node, []).append((src, dst))
        if parent:
            node, _, attr = dst.partition(".")
            self.parents[(node, attr.rsplit(".", 1)[-1])] = parent

    def assign_sg(self, shape: str, sg: str) -> None:
        self.members.setdefault(sg, []).append(shape)
        self.wire(f"{shape}.instObjGroups[0]", f"{sg}.dagSetMembers[0]")

    def nodeType(self, node: str) -> str:
        return self.nodes[node]

    def objectType(self, node: str, *, isAType: str | None = None):
        kind = self.nodes.get(node, "")
        return kind == isAType if isAType else kind

    def allNodeTypes(self) -> list[str]:
        return sorted(set(self.nodes.values()) | {"nurbsCurve", "xgmSplineDescription", "pfxHair", "hairSystem"})

    def objExists(self, name: str) -> bool:
        return name in self.nodes or name in self.attrs or name in self.edges

    def attributeQuery(self, attr: str, *, node: str, exists=False, listParent=False, listDefault=False,
                       listChildren=False):
        if listParent:
            p = self.parents.get((node, attr))
            return [p] if p else None
        if listDefault:
            return None
        if listChildren:
            val = self.attrs.get(f"{node}.{attr}")
            if isinstance(val, tuple) and len(val) == 3:
                return [f"{attr}R", f"{attr}G", f"{attr}B"]
            return None
        return self.objExists(f"{node}.{attr}")

    def getAttr(self, plug: str, *, multiIndices: bool = False):
        if multiIndices:
            return self.multi_indices.get(plug, [])
        val = self.attrs[plug]
        return [val] if isinstance(val, tuple) else val

    def listConnections(self, target: str, *, source=True, destination=True, plugs=False,
                        skipConversionNodes=False, type=None, connections=False):
        out = []
        if connections and source and not destination:
            for dst, src in self.edges.items():
                if dst.split(".", 1)[0] == target:
                    if type and self.nodes.get(src.split(".", 1)[0]) != type:
                        continue
                    out.extend([dst, src])
            return out or None
        if source and not destination:
            if "." in target:
                src = self.edges.get(target)
                if src:
                    sn = src.split(".", 1)[0]
                    if not type or self.nodes.get(sn) == type:
                        out.append(src if plugs else sn)
            else:
                for dst, src in self.edges.items():
                    if dst.split(".", 1)[0] == target:
                        sn = src.split(".", 1)[0]
                        if not type or self.nodes.get(sn) == type:
                            out.append(src if plugs else sn)
            return out or None
        if destination and not source:
            node = target.split(".", 1)[0]
            for src, dst in self.outgoing.get(node, ()):
                if "." in target and src != target:
                    continue
                dn = dst.split(".", 1)[0]
                if not type or self.nodes.get(dn) == type:
                    out.append(dst if plugs else dn)
            return out or None
        return None

    def connectionInfo(self, plug: str, *, sourceFromDestination=False):
        return self.edges.get(plug, "") if sourceFromDestination else ""

    def ls(self, *args, type=None, long=False, allPaths=False, noIntermediate=False, **kwargs):
        if type is not None:
            kinds = {type} if isinstance(type, str) else set(type)
            return [n for n, k in self.nodes.items() if k in kinds]
        return list(args)

    def sets(self, sg: str, *, query=False):
        return list(self.members.get(sg, ())) if query else None

    def colorManagementPrefs(self, *, query=False, renderingSpaceName=False):
        return "ACEScg" if renderingSpaceName else None


class FakeAttr:
    def __init__(self, name: str, type_name: str = "float"):
        self.name = name
        self.type_name = type_name
        self.value = None
        self.source = None
        self.metadata: dict[str, object] = {}

    def Set(self, value) -> None:
        self.value = value

    def Get(self):
        return self.value

    def ConnectToSource(self, target) -> None:
        self.source = target

    def GetConnectedSource(self):
        return (self.source, "", None) if self.source is not None else None

    def SetMetadata(self, key: str, value) -> None:
        self.metadata[key] = value

    def SetColorSpace(self, cs: str) -> None:
        self.metadata["colorSpace"] = cs


class FakePrimvar(FakeAttr):
    def __init__(self, name: str, type_name: str, interp: str):
        super().__init__(f"primvars:{name}", type_name)
        self.interpolation = interp


class FakePath(str):
    def AppendChild(self, child: str) -> "FakePath":
        return FakePath(f"{self}/{child}")


class FakePrim:
    def __init__(self, stage, path: str, type_name: str = ""):
        self.stage = stage
        self.path = FakePath(path)
        self.type_name = type_name
        self.attrs: dict[str, FakeAttr] = {}
        self.primvars: dict[str, FakePrimvar] = {}
        self.outputs: dict[str, FakeAttr] = {}

    def GetPath(self) -> FakePath:
        return self.path

    def GetName(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def GetTypeName(self) -> str:
        return self.type_name

    def SetTypeName(self, type_name: str) -> None:
        self.type_name = type_name

    def IsA(self, cls) -> bool:
        return self.type_name == getattr(cls, "_type_name", None)

    def HasAttribute(self, name: str) -> bool:
        return name in self.attrs

    def GetAttribute(self, name: str):
        return self.attrs.get(name)

    def CreateAttribute(self, name: str, type_name="float"):
        return self.attrs.setdefault(name, FakeAttr(name, str(type_name)))

    def RemoveProperty(self, name: str) -> None:
        self.attrs.pop(name, None)


class FakeStage:
    def __init__(self):
        self.prims: dict[str, FakePrim] = {}

    def DefinePrim(self, path: str, type_name: str = "") -> FakePrim:
        prim = self.prims.get(path)
        if prim is None:
            prim = FakePrim(self, path, type_name)
            self.prims[path] = prim
        elif type_name:
            prim.SetTypeName(type_name)
        return prim

    def GetPrimAtPath(self, path: str):
        return self.prims.get(path)

    def Traverse(self):
        return list(self.prims.values())


@contextmanager
def fake_pxr():
    """Install a lightweight fake pxr package in sys.modules for authoring tests."""
    gf = types.ModuleType("pxr.Gf")
    gf.Vec2f = lambda x, y: (float(x), float(y))
    gf.Vec3f = lambda x, y, z: (float(x), float(y), float(z))

    vt = types.ModuleType("pxr.Vt")
    vt.IntArray = lambda xs: list(xs)
    vt.FloatArray = lambda xs: list(xs)
    vt.Vec2fArray = lambda xs: list(xs)
    vt.Vec3fArray = lambda xs: list(xs)

    sdf = types.ModuleType("pxr.Sdf")
    sdf.AssetPath = lambda p: ("asset", str(p))
    sdf.ValueTypeNames = types.SimpleNamespace(
        Float="float", Int="int", Bool="bool", String="string", Token="token", Asset="asset",
        Color3f="color3f", Float3="float3", Vector3f="vector3f", TexCoord2fArray="texCoord2f[]",
        Color3fArray="color3f[]",
    )

    class _BasisCurves:
        _type_name = "BasisCurves"

        def __init__(self, prim):
            self._prim = prim

        def GetPrim(self):
            return self._prim

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "BasisCurves"))

        def CreateTypeAttr(self, val):
            a = self._prim.CreateAttribute("type", "token")
            a.Set(val)
            return a

        def CreateWrapAttr(self, val):
            a = self._prim.CreateAttribute("wrap", "token")
            a.Set(val)
            return a

        def CreateCurveVertexCountsAttr(self, val):
            a = self._prim.CreateAttribute("curveVertexCounts", "int[]")
            a.Set(val)
            return a

        def CreatePointsAttr(self, val):
            a = self._prim.CreateAttribute("points", "point3f[]")
            a.Set(val)
            return a

        def CreateWidthsAttr(self, val):
            a = self._prim.CreateAttribute("widths", "float[]")
            a.Set(val)
            return a

        def SetWidthsInterpolation(self, val):
            self._prim.attrs["widths"].metadata["interpolation"] = val

        def CreateExtentAttr(self, val):
            a = self._prim.CreateAttribute("extent", "float3[]")
            a.Set(val)
            return a

    class _PrimvarsAPI:
        def __init__(self, prim):
            self._prim = prim

        def CreatePrimvar(self, name, type_name, interp):
            pv = FakePrimvar(name, str(type_name), interp)
            self._prim.primvars[name] = pv
            return pv

    usd_geom = types.ModuleType("pxr.UsdGeom")
    usd_geom.BasisCurves = _BasisCurves
    usd_geom.PrimvarsAPI = _PrimvarsAPI
    usd_geom.Tokens = types.SimpleNamespace(
        linear="linear", nonperiodic="nonperiodic", vertex="vertex", uniform="uniform",
    )

    class _Shader:
        _type_name = "Shader"

        def __init__(self, prim):
            self._prim = prim

        def GetPrim(self):
            return self._prim

        def GetPath(self):
            return self._prim.path

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "Shader"))

        def CreateIdAttr(self, shader_id):
            a = self._prim.CreateAttribute("info:id", "token")
            a.Set(shader_id)
            return a

        def CreateInput(self, name, type_name):
            return self._prim.CreateAttribute(f"inputs:{name}", str(type_name))

        def CreateOutput(self, name, type_name):
            out = self._prim.outputs.setdefault(name, FakeAttr(f"outputs:{name}", str(type_name)))
            out.owner = self._prim.path
            return out

    class _Material:
        _type_name = "Material"

        def __init__(self, prim):
            self._prim = prim

        def GetPrim(self):
            return self._prim

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "Material"))

        def CreateSurfaceOutput(self, ctx=""):
            key = f"outputs:{ctx}:surface" if ctx else "outputs:surface"
            return self._prim.outputs.setdefault(key, FakeAttr(key, "token"))

        def CreateDisplacementOutput(self, ctx=""):
            key = f"outputs:{ctx}:displacement" if ctx else "outputs:displacement"
            return self._prim.outputs.setdefault(key, FakeAttr(key, "token"))

    usd_shade = types.ModuleType("pxr.UsdShade")
    usd_shade.Shader = _Shader
    usd_shade.Material = _Material

    pxr = types.ModuleType("pxr")
    pxr.Gf = gf
    pxr.Vt = vt
    pxr.Sdf = sdf
    pxr.UsdGeom = usd_geom
    pxr.UsdShade = usd_shade

    saved = {k: sys.modules.get(k) for k in ("pxr", "pxr.Gf", "pxr.Vt", "pxr.Sdf", "pxr.UsdGeom", "pxr.UsdShade")}
    sys.modules.update({
        "pxr": pxr, "pxr.Gf": gf, "pxr.Vt": vt, "pxr.Sdf": sdf,
        "pxr.UsdGeom": usd_geom, "pxr.UsdShade": usd_shade,
    })
    try:
        yield pxr
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------
# Synthetic Ogawa Alembic (.abc) builder for testing read_ogawa_curves
# ---------------------------------------------------------------------------


def _build_synthetic_ogawa_curves(
    *,
    positions: list[tuple[float, float, float]],
    n_vertices: list[int],
    widths: list[float] | None = None,
    uvs: list[tuple[float, float]] | None = None,
    curve_type: int = 0,
    basis: int = 2,
) -> bytes:
    """Construct a valid minimal Ogawa Alembic archive containing one ICurves object."""
    buf = bytearray(16)  # 16-byte header filled at the end

    def write_data(raw: bytes) -> int:
        pos = len(buf)
        buf.extend(struct.pack("<Q", len(raw)))
        buf.extend(raw)
        return (1 << 63) | pos

    def write_group(children: list[int]) -> int:
        pos = len(buf)
        buf.extend(struct.pack("<Q", len(children)))
        for c in children:
            buf.extend(struct.pack("<Q", c))
        return pos

    def encode_scalar_header(name: str, pod: int, extent: int, meta_str: str = "") -> bytes:
        meta_bytes = meta_str.encode()
        name_bytes = name.encode()
        meta_idx = 0xFF if meta_bytes else 0
        # prop_type=1 (scalar), size_hint=2 (uint32), pod, extent, meta_idx
        info = 1 | (2 << 2) | ((pod & 0xF) << 4) | ((extent & 0xFF) << 12) | (meta_idx << 20)
        out = (
            struct.pack("<I", info)
            + struct.pack("<I", 1)  # nextSampleIndex
            + struct.pack("<I", len(name_bytes)) + name_bytes
        )
        if meta_bytes:
            out += struct.pack("<I", len(meta_bytes)) + meta_bytes
        return out

    def encode_array_header(name: str, pod: int, extent: int, meta_str: str = "") -> bytes:
        meta_bytes = meta_str.encode()
        name_bytes = name.encode()
        meta_idx = 0xFF if meta_bytes else 0
        # prop_type=2 (array), size_hint=2 (uint32), pod, extent, meta_idx
        info = 2 | (2 << 2) | ((pod & 0xF) << 4) | ((extent & 0xFF) << 12) | (meta_idx << 20)
        out = (
            struct.pack("<I", info)
            + struct.pack("<I", 1)  # nextSampleIndex
            + struct.pack("<I", len(name_bytes)) + name_bytes
        )
        if meta_bytes:
            out += struct.pack("<I", len(meta_bytes)) + meta_bytes
        return out

    def encode_compound_header(name: str, meta_str: str = "") -> bytes:
        meta_bytes = meta_str.encode()
        name_bytes = name.encode()
        meta_idx = 0xFF if meta_bytes else 0
        # prop_type=0 (compound), size_hint=2 (uint32), meta_idx
        info = 0 | (2 << 2) | (meta_idx << 20)
        out = (
            struct.pack("<I", info)
            + struct.pack("<I", len(name_bytes)) + name_bytes
        )
        if meta_bytes:
            out += struct.pack("<I", len(meta_bytes)) + meta_bytes
        return out

    def make_array_prop(raw: bytes, dims: list[int]) -> int:
        # 16-byte hash prefix + raw payload, followed by dimensions data node
        data_ref = write_data(b"\x00" * 16 + raw)
        dims_ref = write_data(struct.pack(f"<{len(dims)}Q", *dims))
        return write_group([data_ref, dims_ref])

    def make_scalar_prop(raw: bytes) -> int:
        return write_group([write_data(b"\x00" * 16 + raw)])

    # Properties inside .geom
    geom_headers = bytearray()
    geom_children: list[int] = []

    p_raw = struct.pack(f"<{len(positions) * 3}f", *(c for pt in positions for c in pt))
    geom_headers.extend(encode_array_header("P", 10, 3))
    geom_children.append(make_array_prop(p_raw, [len(positions)]))

    nv_raw = struct.pack(f"<{len(n_vertices)}i", *n_vertices)
    geom_headers.extend(encode_array_header("nVertices", 6, 1))
    geom_children.append(make_array_prop(nv_raw, [len(n_vertices)]))

    # curveBasisAndType: 4 bytes [curveType, wrap, basis, unused]
    geom_headers.extend(encode_scalar_header("curveBasisAndType", 1, 4))
    geom_children.append(make_scalar_prop(bytes([curve_type, 0, basis, 0])))

    if widths is not None:
        w_raw = struct.pack(f"<{len(widths)}f", *widths)
        w_headers = encode_array_header(".vals", 10, 1, "geoScope=vtx")
        w_group = write_group([make_array_prop(w_raw, [len(widths)]), write_data(w_headers)])
        geom_headers.extend(encode_compound_header("width", "geoScope=vtx"))
        geom_children.append(w_group)

    if uvs is not None:
        uv_raw = struct.pack(f"<{len(uvs) * 2}f", *(c for uv in uvs for c in uv))
        uv_headers = encode_array_header(".vals", 10, 2, "geoScope=uni")
        uv_group = write_group([make_array_prop(uv_raw, [len(uvs)]), write_data(uv_headers)])
        geom_headers.extend(encode_compound_header("uv", "geoScope=uni"))
        geom_children.append(uv_group)

    geom_children.append(write_data(bytes(geom_headers)))
    geom_group = write_group(geom_children)

    # Object root compound property containing ".geom"
    obj_prop_headers = encode_compound_header(".geom")
    obj_prop_group = write_group([geom_group, write_data(obj_prop_headers)])

    # Curves object node: [prop_group, child_headers]
    curves_obj = write_group([obj_prop_group, write_data(b"")])

    # Root object node containing child "groomCurves" with AbcGeom_Curve_v2 metadata
    meta = b"schema=AbcGeom_Curve_v2"
    child_name = b"groomCurves"
    root_child_headers = (
        struct.pack("<I", len(child_name)) + child_name
        + struct.pack("<B", 0xFF)
        + struct.pack("<I", len(meta)) + meta
    )
    root_obj = write_group([write_group([write_data(b"")]), curves_obj, write_data(root_child_headers)])

    # Archive root group: [archiveVersion, fileVersion, rootObj, timeSamplings, indexedMeta]
    archive_root = write_group([
        write_data(struct.pack("<I", 1)),
        write_data(struct.pack("<I", 10700)),
        root_obj,
        write_data(b""),
        write_data(b""),
    ])

    # Fill 16-byte Ogawa header
    buf[0:16] = b"Ogawa\xff\x00\x01" + struct.pack("<Q", archive_root)
    return bytes(buf)


# ---------------------------------------------------------------------------
# Tests: aiStandardHair -> Cycles Principled Hair BSDF
# ---------------------------------------------------------------------------


class TestStandardHairTranslation(unittest.TestCase):
    def _get(self, overrides: dict | None = None):
        vals = {**ch.STANDARD_HAIR_DEFAULTS, **(overrides or {})}
        return lambda attr: vals[attr]

    def test_defaults_chiang_no_warnings(self):
        params, warnings = ch.standard_hair_to_cycles(self._get(), model="Chiang")
        self.assertEqual(warnings, [])
        self.assertEqual(params["model"], "Chiang")
        self.assertEqual(params["parametrization"], "Melanin concentration")
        exp_m, exp_r = ch.standard_hair_melanin_to_cycles(1.0, 0.5)
        self.assertAlmostEqual(params["melanin"], exp_m, places=6)
        self.assertAlmostEqual(params["melanin_redness"], exp_r, places=6)
        self.assertEqual(params["tint"], (1.0, 1.0, 1.0))
        self.assertAlmostEqual(params["roughness"], 0.2)
        self.assertAlmostEqual(params["radial_roughness"], 0.2)
        self.assertAlmostEqual(params["ior"], 1.55)
        self.assertAlmostEqual(params["offset"], -math.radians(3.0))  # Cycles offset = -Arnold shift
        self.assertAlmostEqual(params["diffuse_weight"], 0.0)
        self.assertAlmostEqual(params["emission_strength"], 0.0)
        self.assertAlmostEqual(params["alpha"], 1.0)
        self.assertNotIn("R", params)

    def test_melanin_and_dye_cases(self):
        for mel in (0.1, 0.5, 0.9):
            params, warnings = ch.standard_hair_to_cycles(self._get({"melanin": mel}), model="Chiang")
            exp_m, exp_r = ch.standard_hair_melanin_to_cycles(mel, 0.5)
            self.assertAlmostEqual(params["melanin"], exp_m, places=6)
            self.assertAlmostEqual(params["melanin_redness"], exp_r, places=6)
            self.assertEqual(warnings, [])

        # Dyed case: base * baseColor scales tint; melanin=0 lets tint control full reflectance
        params, warnings = ch.standard_hair_to_cycles(
            self._get({"melanin": 0.0, "base": 0.8, "baseColor": (0.2, 0.5, 1.0)}), model="Chiang"
        )
        self.assertEqual(params["parametrization"], "Melanin concentration")
        self.assertAlmostEqual(params["melanin"], 0.0)
        for got, exp in zip(params["tint"], (0.16, 0.4, 0.8)):
            self.assertAlmostEqual(got, exp, places=6)
        self.assertEqual(warnings, [])

    def test_melanin_mapping_reproduces_arnold_sigma(self):
        # Zero melanin -> zero absorption regardless of redness
        for r in (0.0, 0.5, 1.0):
            m_c, r_c = ch.standard_hair_melanin_to_cycles(0.0, r)
            self.assertEqual(m_c, 0.0)
            self.assertEqual(ch.cycles_melanin_sigma(m_c, r_c), (0.0, 0.0, 0.0))
            self.assertEqual(ch.arnold_melanin_sigma(0.0, r), (0.0, 0.0, 0.0))

        # Arnold's sigma is quadratic in melanin and linear in redness (measured against kick)
        s_half = ch.arnold_melanin_sigma(0.5, 0.25)
        s_full = ch.arnold_melanin_sigma(1.0, 0.25)
        for h, f in zip(s_half, s_full):
            self.assertAlmostEqual(f / h, 4.0, places=9)

        # Cycles' concentration is m^2 * k(redness) (so m_c = 1 - exp(-c)); redness is always 0 (eumelanin only)
        for m in (0.1, 0.2, 0.4, 0.5, 0.7, 0.9, 1.0):
            for r in (0.0, 0.25, 0.5, 0.75, 1.0):
                m_c, r_c = ch.standard_hair_melanin_to_cycles(m, r)
                self.assertLess(m_c, 0.999)  # stays above Cycles' 1e-4 floor
                self.assertGreaterEqual(m_c, 0.0)
                self.assertEqual(r_c, 0.0)
                self.assertAlmostEqual(-math.log(1.0 - m_c), m * m * ch.melanin_effective_k(r), places=9)
                a_sig = ch.arnold_melanin_sigma(m, r)
                c_sig = ch.cycles_melanin_sigma(m_c, r_c)
                # Cycles' pigment vectors differ in colour from Arnold's: R, G, B fit within the
                # documented non-negative least-squares errors (G, the dominant luminance term, within 6 %).
                for a_ch, c_ch, tol in zip(a_sig, c_sig, (0.25, 0.06, 0.20)):
                    rel = abs(c_ch - a_ch) / a_ch
                    self.assertLess(rel, tol, f"m={m} r={r}: Cycles {c_sig} vs Arnold {a_sig}")
                # Luminance-weighted (ACEScg Y) sigma within 5 %
                lum = (0.2722287, 0.6740818, 0.0536895)
                a_y = sum(w * v for w, v in zip(lum, a_sig))
                c_y = sum(w * v for w, v in zip(lum, c_sig))
                self.assertLess(abs(c_y - a_y) / a_y, 0.05)

        # Out-of-range inputs are clamped to [0, 1]
        self.assertEqual(ch.standard_hair_melanin_to_cycles(-0.5, 0.5), ch.standard_hair_melanin_to_cycles(0.0, 0.5))
        self.assertEqual(ch.standard_hair_melanin_to_cycles(1.5, 0.5), ch.standard_hair_melanin_to_cycles(1.0, 0.5))
        self.assertEqual(ch.standard_hair_melanin_to_cycles(0.5, -0.2), ch.standard_hair_melanin_to_cycles(0.5, 0.0))
        self.assertEqual(ch.standard_hair_melanin_to_cycles(0.5, 2.0), ch.standard_hair_melanin_to_cycles(0.5, 1.0))

    def test_tint_clamping_and_chromatic_opacity_warning(self):
        # base * baseColor > 1.0 must clamp to 1.0 so Cycles' log(tint)^2 does not darken hair
        self.assertEqual(ch.standard_hair_tint_to_cycles(2.0, (0.8, 0.4, 0.0)), (1.0, 0.8, ch._TINT_FLOOR))
        self.assertEqual(ch.standard_hair_tint_to_cycles(0.0, (1.0, 1.0, 1.0)), (ch._TINT_FLOOR,) * 3)

        params, warnings = ch.standard_hair_to_cycles(
            self._get({"opacity": (1.0, 0.5, 0.25)}), model="Chiang"
        )
        self.assertAlmostEqual(params["alpha"], (1.0 + 0.5 + 0.25) / 3.0)
        self.assertTrue(any("opacity" in w for w in warnings))

    def test_roughness_isotropic_vs_anisotropic(self):
        # Isotropic: azimuthalRoughness is ignored and radial_roughness follows roughness
        p_iso, _ = ch.standard_hair_to_cycles(
            self._get({"roughness": 0.6, "roughnessAnisotropic": False, "azimuthalRoughness": 0.1}),
            model="Chiang",
        )
        self.assertAlmostEqual(p_iso["roughness"], 0.6)
        self.assertAlmostEqual(p_iso["radial_roughness"], 0.6)
        self.assertFalse(p_iso["_roughness_anisotropic"])

        # Anisotropic: radial_roughness uses azimuthalRoughness
        p_ani, _ = ch.standard_hair_to_cycles(
            self._get({"roughness": 0.2, "roughnessAnisotropic": True, "azimuthalRoughness": 0.6}),
            model="Chiang",
        )
        self.assertAlmostEqual(p_ani["roughness"], 0.2)
        self.assertAlmostEqual(p_ani["radial_roughness"], 0.6)
        self.assertTrue(p_ani["_roughness_anisotropic"])

    def test_huang_model_maps_lobe_weights_and_warns_anisotropic(self):
        with mock.patch.dict(os.environ, {"SILICA_HAIR_MODEL": "Huang"}):
            self.assertEqual(ch.hair_model(), "Huang")
            params, warnings = ch.standard_hair_to_cycles(
                self._get({
                    "specular": 0.7, "transmission": 0.5, "specular2": 0.3,
                    "roughness": 0.2, "roughnessAnisotropic": True, "azimuthalRoughness": 0.6,
                })
            )
        self.assertEqual(params["model"], "Huang")
        self.assertAlmostEqual(params["aspect_ratio"], 1.0)
        self.assertAlmostEqual(params["R"], 0.7)
        self.assertAlmostEqual(params["TT"], 0.5)
        self.assertAlmostEqual(params["TRT"], 0.3)
        self.assertTrue(any("azimuthalRoughness" in w for w in warnings))

    def test_chiang_warns_non_default_lobe_weights_and_tints(self):
        params, warnings = ch.standard_hair_to_cycles(
            self._get({"specular": 0.4, "transmissionTint": (1.0, 0.2, 0.2), "extraDepth": 4}),
            model="Chiang",
        )
        self.assertEqual(params["model"], "Chiang")
        self.assertTrue(any("specular" in w for w in warnings))
        self.assertTrue(any("transmissionTint" in w for w in warnings))
        self.assertTrue(any("extraDepth" in w for w in warnings))

    def test_diffuse_emission_opacity_and_random(self):
        params, warnings = ch.standard_hair_to_cycles(
            self._get({
                "melaninRandomize": 0.35,
                "diffuse": 0.25, "diffuseColor": (0.4, 0.3, 0.2),
                "emission": 2.0, "emissionColor": (0.5, 0.8, 1.0),
                "opacity": (0.6, 0.6, 0.6),
                "shift": -5.0,
            }),
            model="Chiang",
        )
        self.assertEqual(warnings, [])
        self.assertAlmostEqual(params["random_color"], 0.35)
        self.assertAlmostEqual(params["diffuse_weight"], 0.25)
        self.assertEqual(params["diffuse_color"], (0.4, 0.3, 0.2))
        self.assertAlmostEqual(params["emission_strength"], 2.0)
        self.assertEqual(params["emission_color"], (0.5, 0.8, 1.0))
        self.assertAlmostEqual(params["alpha"], 0.6)
        self.assertAlmostEqual(params["offset"], math.radians(5.0))


class _FakeResolver:
    TGA_SUFFIXES = frozenset()

    def _resolve_source(self, _node: str, raw: str) -> str:
        return raw

    def __call__(self, _node: str):
        return None


class TestStandardHairMaterialGraph(unittest.TestCase):
    def _translator(self, cmds):
        import cycles_graph as cg

        return cg.Translator(cmds, resolver=_FakeResolver())

    def test_read_and_author_constant_hair(self):
        cmds = FakeCmds()
        cmds.add("HairMat", "aiStandardHair", melanin=0.5, roughness=0.3, shift=4.0)
        sg = cmds.add("HairMatSG", "shadingEngine")
        cmds.wire("HairMat.outColor", f"{sg}.surfaceShader")
        cmds.members[sg] = ["|Groom|GroomShape"]

        mat = cm.read_material(cmds, "HairMat", shading_group=sg, translator=self._translator(cmds))
        self.assertIsNotNone(mat)
        self.assertTrue(mat.hair)
        self.assertEqual(mat.warnings, [])
        exp_m, exp_r = ch.standard_hair_melanin_to_cycles(0.5, 0.5)
        self.assertAlmostEqual(mat.params["melanin"], exp_m, places=6)
        self.assertAlmostEqual(mat.params["melanin_redness"], exp_r, places=6)
        self.assertAlmostEqual(mat.params["offset"], -math.radians(4.0))

        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/Looks/HairMatSG", "Material")
            done = cm.author_networks(stage, {"HairMatSG": mat})
            self.assertEqual(done["HairMatSG"], "/Looks/HairMatSG/CyclesPrincipledHair")
            bsdf = stage.GetPrimAtPath("/Looks/HairMatSG/CyclesPrincipledHair")
            self.assertEqual(bsdf.attrs["info:id"].Get(), "cycles:principled_hair_bsdf")
            self.assertEqual(bsdf.attrs["inputs:model"].Get(), "Chiang")
            self.assertAlmostEqual(bsdf.attrs["inputs:melanin"].Get(), exp_m, places=6)
            self.assertAlmostEqual(bsdf.attrs["inputs:melanin_redness"].Get(), exp_r, places=6)
            self.assertAlmostEqual(bsdf.attrs["inputs:roughness"].Get(), 0.3)
            self.assertAlmostEqual(bsdf.attrs["inputs:radial_roughness"].Get(), 0.3)
            # No diffuse/emission/opacity wrappers at defaults
            self.assertIsNone(stage.GetPrimAtPath("/Looks/HairMatSG/CyclesHairDiffuse"))
            self.assertIsNone(stage.GetPrimAtPath("/Looks/HairMatSG/CyclesHairEmission"))
            self.assertIsNone(stage.GetPrimAtPath("/Looks/HairMatSG/CyclesHairTransparent"))

    def test_read_and_author_textured_hair_with_wrappers(self):
        cmds = FakeCmds()
        cmds.add("HairMat", "aiStandardHair", base=0.5, diffuse=0.3, emission=1.5, opacity=(0.7, 0.7, 0.7))
        cmds.add("DyeFile", "file", fileTextureName="/maps/dye.exr", colorSpace="scene-linear Rec.709-sRGB")
        cmds.add("RoughFile", "file", fileTextureName="/maps/rough.exr", colorSpace="Raw")
        cmds.add("ShiftFile", "file", fileTextureName="/maps/shift.exr", colorSpace="Raw")
        cmds.wire("DyeFile.outColor", "HairMat.baseColor")
        cmds.wire("RoughFile.outAlpha", "HairMat.roughness")
        cmds.wire("ShiftFile.outAlpha", "HairMat.shift")

        mat = cm.read_material(cmds, "HairMat", translator=self._translator(cmds))
        self.assertTrue(mat.hair)
        self.assertIn("tint", mat.textures)
        self.assertIn("roughness", mat.textures)
        self.assertIn("offset", mat.textures)
        self.assertEqual(mat.base_chain, [("multiply", (0.5, 0.5, 0.5))])

        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/Looks/HairMatSG", "Material")
            done = cm.author_networks(stage, {"HairMatSG": mat})
            # Outermost wrapper is opacity mix
            self.assertEqual(done["HairMatSG"], "/Looks/HairMatSG/CyclesHairOpacityMix")
            # Textured tint gets clamped base_weight multiply node
            tint_base = stage.GetPrimAtPath("/Looks/HairMatSG/TintBase_0")
            self.assertIsNotNone(tint_base)
            self.assertTrue(tint_base.attrs["inputs:use_clamp_result"].Get())
            # Textured shift gets degrees->radians math multiply node
            shift_rad = stage.GetPrimAtPath("/Looks/HairMatSG/ShiftRadians")
            self.assertIsNotNone(shift_rad)
            self.assertAlmostEqual(shift_rad.attrs["inputs:value2"].Get(), -math.pi / 180.0)
            # Isotropic textured roughness connects to both roughness and radial_roughness
            bsdf = stage.GetPrimAtPath("/Looks/HairMatSG/CyclesPrincipledHair")
            self.assertIsNotNone(bsdf.attrs["inputs:roughness"].GetConnectedSource())
            self.assertIsNotNone(bsdf.attrs["inputs:radial_roughness"].GetConnectedSource())
            # Diffuse, emission, opacity closures all present
            self.assertIsNotNone(stage.GetPrimAtPath("/Looks/HairMatSG/CyclesHairDiffuseMix"))
            self.assertIsNotNone(stage.GetPrimAtPath("/Looks/HairMatSG/CyclesHairEmissionAdd"))
            self.assertIsNotNone(stage.GetPrimAtPath("/Looks/HairMatSG/CyclesHairTransparent"))

    @staticmethod
    def _eval_math_graph(stage: FakeStage, attr: FakeAttr, tex_values: dict[str, float]) -> float:
        """Evaluate an authored Cycles math node graph against supplied image-texture scalars."""
        src_conn = attr.GetConnectedSource()
        if src_conn is None:
            return float(attr.Get())
        out_attr = src_conn[0]
        prim = stage.GetPrimAtPath(str(out_attr.owner))
        node_id = prim.attrs["info:id"].Get()
        if node_id == "cycles:image_texture":
            fname = prim.attrs["inputs:filename"].Get()[1]
            return float(tex_values[fname])
        if node_id == "cycles:math":
            op = prim.attrs["inputs:math_type"].Get()
            v1 = TestStandardHairMaterialGraph._eval_math_graph(stage, prim.attrs["inputs:value1"], tex_values)
            v2 = (TestStandardHairMaterialGraph._eval_math_graph(stage, prim.attrs["inputs:value2"], tex_values)
                  if "inputs:value2" in prim.attrs else 0.0)
            v3 = (TestStandardHairMaterialGraph._eval_math_graph(stage, prim.attrs["inputs:value3"], tex_values)
                  if "inputs:value3" in prim.attrs else 0.0)
            if op == "multiply":
                res = v1 * v2
            elif op == "multiply_add":
                res = v1 * v2 + v3
            elif op == "divide":
                res = v1 / v2
            elif op == "subtract":
                res = v1 - v2
            elif op == "exponent":
                res = math.exp(v1)
            else:
                raise AssertionError(f"Unexpected math_type {op!r}")
            if "inputs:use_clamp" in prim.attrs and prim.attrs["inputs:use_clamp"].Get():
                res = max(0.0, min(1.0, res))
            return res
        raise AssertionError(f"Unexpected shader node {node_id!r}")

    def test_textured_melanin_and_redness_math_graphs_match_scalar_formula(self):
        # 1. Textured melanin only (constant melaninRedness=0.25)
        cmds = FakeCmds()
        cmds.add("HairMat", "aiStandardHair", melaninRedness=0.25)
        cmds.add("MelFile", "file", fileTextureName="/maps/mel.exr", colorSpace="Raw")
        cmds.wire("MelFile.outAlpha", "HairMat.melanin")
        mat = cm.read_material(cmds, "HairMat", translator=self._translator(cmds))
        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/Looks/M1", "Material")
            cm.author_networks(stage, {"M1": mat})
            bsdf = stage.GetPrimAtPath("/Looks/M1/CyclesPrincipledHair")
            for m_val in (0.0, 0.1, 0.5, 0.9, 1.0, 1.3):
                exp_m, exp_r = ch.standard_hair_melanin_to_cycles(m_val, 0.25)
                got_m = self._eval_math_graph(stage, bsdf.attrs["inputs:melanin"], {"/maps/mel.exr": m_val})
                got_r = float(bsdf.attrs["inputs:melanin_redness"].Get())
                self.assertAlmostEqual(got_m, exp_m, places=6)
                self.assertAlmostEqual(got_r, exp_r, places=6)

        # 2. Textured melaninRedness only (constant melanin=0.5 -> both melanin & melanin_redness driven)
        cmds = FakeCmds()
        cmds.add("HairMat", "aiStandardHair", melanin=0.5)
        cmds.add("RedFile", "file", fileTextureName="/maps/red.exr", colorSpace="Raw")
        cmds.wire("RedFile.outAlpha", "HairMat.melaninRedness")
        mat = cm.read_material(cmds, "HairMat", translator=self._translator(cmds))
        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/Looks/M2", "Material")
            cm.author_networks(stage, {"M2": mat})
            bsdf = stage.GetPrimAtPath("/Looks/M2/CyclesPrincipledHair")
            for r_val in (0.0, 0.3, 0.5, 1.0):
                exp_m, exp_r = ch.standard_hair_melanin_to_cycles(0.5, r_val)
                got_m = self._eval_math_graph(stage, bsdf.attrs["inputs:melanin"], {"/maps/red.exr": r_val})
                # Cycles' redness is a constant 0 (eumelanin only), not driven by the texture
                self.assertIsNone(bsdf.attrs["inputs:melanin_redness"].GetConnectedSource())
                got_r = float(bsdf.attrs["inputs:melanin_redness"].Get())
                self.assertAlmostEqual(got_m, exp_m, places=6)
                self.assertAlmostEqual(got_r, exp_r, places=6)

        # 3. Both melanin and melaninRedness textured
        cmds = FakeCmds()
        cmds.add("HairMat", "aiStandardHair")
        cmds.add("MelFile", "file", fileTextureName="/maps/mel.exr", colorSpace="Raw")
        cmds.add("RedFile", "file", fileTextureName="/maps/red.exr", colorSpace="Raw")
        cmds.wire("MelFile.outAlpha", "HairMat.melanin")
        cmds.wire("RedFile.outAlpha", "HairMat.melaninRedness")
        mat = cm.read_material(cmds, "HairMat", translator=self._translator(cmds))
        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/Looks/M3", "Material")
            cm.author_networks(stage, {"M3": mat})
            bsdf = stage.GetPrimAtPath("/Looks/M3/CyclesPrincipledHair")
            for m_val in (0.0, 0.2, 0.5, 1.0):
                for r_val in (0.0, 0.5, 1.0):
                    exp_m, exp_r = ch.standard_hair_melanin_to_cycles(m_val, r_val)
                    vals = {"/maps/mel.exr": m_val, "/maps/red.exr": r_val}
                    got_m = self._eval_math_graph(stage, bsdf.attrs["inputs:melanin"], vals)
                    got_r = float(bsdf.attrs["inputs:melanin_redness"].Get())
                    self.assertAlmostEqual(got_m, exp_m, places=6)
                    self.assertAlmostEqual(got_r, exp_r, places=6)

        # 4. Textured melaninRedness with constant melanin=0 -> melanin stays constant 0.0
        cmds = FakeCmds()
        cmds.add("HairMat", "aiStandardHair", melanin=0.0)
        cmds.add("RedFile", "file", fileTextureName="/maps/red.exr", colorSpace="Raw")
        cmds.wire("RedFile.outAlpha", "HairMat.melaninRedness")
        mat = cm.read_material(cmds, "HairMat", translator=self._translator(cmds))
        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/Looks/M4", "Material")
            cm.author_networks(stage, {"M4": mat})
            bsdf = stage.GetPrimAtPath("/Looks/M4/CyclesPrincipledHair")
            self.assertIsNone(bsdf.attrs["inputs:melanin"].GetConnectedSource())
            self.assertAlmostEqual(float(bsdf.attrs["inputs:melanin"].Get()), 0.0)
            self.assertIsNone(bsdf.attrs["inputs:melanin_redness"].GetConnectedSource())
            self.assertAlmostEqual(float(bsdf.attrs["inputs:melanin_redness"].Get()), 0.0)

    def test_verify_shader_cases_have_no_duplicates_and_cover_parameters(self):
        import ast

        tree = ast.parse((PROJECT / "tests" / "verify_cycles_hair.py").read_text(encoding="utf-8"))
        shader_cases = None
        for node in tree.body:
            if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == "SHADER_CASES":
                shader_cases = ast.literal_eval(node.value)
                break
        self.assertIsInstance(shader_cases, dict)
        seen: dict[tuple, str] = {}
        for name, overrides in shader_cases.items():
            resolved = {**ch.STANDARD_HAIR_DEFAULTS, **overrides}
            sig = tuple(sorted(resolved.items()))
            self.assertNotIn(sig, seen, f"verify_cycles_hair.SHADER_CASES[{name!r}] duplicates {seen.get(sig)!r}")
            seen[sig] = name
        # Every isolated parameter family is exercised
        all_keys = {k for overrides in shader_cases.values() for k in overrides}
        for req in ("melanin", "melaninRedness", "base", "baseColor", "roughness",
                    "roughnessAnisotropic", "azimuthalRoughness", "shift", "ior",
                    "diffuse", "diffuseColor"):
            self.assertIn(req, all_keys)

    def test_display_color_hair_authoring(self):
        mat = cm.CyclesMaterial(params=ch.display_color_hair_params(model="Chiang"), hair=True)
        with fake_pxr():
            stage = FakeStage()
            stage.DefinePrim("/SilicaHairMaterials/silica_pfx_display_color", "Material")
            cm.author_networks(stage, {"silica_pfx_display_color": mat})
            attr_node = stage.GetPrimAtPath("/SilicaHairMaterials/silica_pfx_display_color/HairDisplayColor")
            self.assertIsNotNone(attr_node)
            self.assertEqual(attr_node.attrs["info:id"].Get(), "cycles:attribute")
            self.assertEqual(attr_node.attrs["inputs:attribute"].Get(), "displayColor")
            bsdf = stage.GetPrimAtPath("/SilicaHairMaterials/silica_pfx_display_color/CyclesPrincipledHair")
            self.assertIsNotNone(bsdf.attrs["inputs:color"].GetConnectedSource())


# ---------------------------------------------------------------------------
# Tests: Curve sampling, ramps, MtoA render rules, shaders, Ogawa, USD prims
# ---------------------------------------------------------------------------


class TestHairCurveHelpers(unittest.TestCase):
    def test_cubic_bspline_reproduces_straight_line_and_endpoints(self):
        cvs = [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 3.0, 0.0)]
        widths = [0.4, 0.3, 0.2, 0.1]
        pts, ws = ch.eval_cubic_bspline_strand(cvs, widths, samples_per_span=4, pinned=True)
        self.assertGreaterEqual(len(pts), 5)
        self.assertEqual(len(pts), len(ws))
        self.assertAlmostEqual(pts[0][1], 0.0, places=5)
        self.assertAlmostEqual(pts[-1][1], 3.0, places=5)
        self.assertAlmostEqual(ws[0], 0.4, places=5)
        self.assertAlmostEqual(ws[-1], 0.1, places=5)
        # All sampled points lie along the Y axis
        for x, y, z in pts:
            self.assertAlmostEqual(x, 0.0, places=6)
            self.assertAlmostEqual(z, 0.0, places=6)
            self.assertGreaterEqual(y, -1e-6)
            self.assertLessEqual(y, 3.0 + 1e-6)

    def test_sample_basis_curves_multi_strand(self):
        counts = [4, 4]
        pts = [
            (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 3.0, 0.0),
            (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 2.0, 0.0), (1.0, 3.0, 0.0),
        ]
        widths = [0.2, 0.15, 0.1, 0.05] * 2
        uvs = [(0.1, 0.2), (0.8, 0.9)]
        out = ch.sample_basis_curves(
            counts, pts, widths, curve_type="cubic", basis="bspline",
            samples_per_span=3, root_uvs=uvs,
        )
        self.assertEqual(len(out.counts), 2)
        self.assertEqual(sum(out.counts), len(out.points))
        self.assertEqual(len(out.widths), len(out.points))
        self.assertEqual(out.root_uvs, uvs)

    def test_evaluate_maya_ramp_interpolations(self):
        entries = [(0.0, 1.0, 1), (1.0, 0.0, 1)]  # linear
        self.assertAlmostEqual(ch.evaluate_maya_ramp(entries, 0.0), 1.0)
        self.assertAlmostEqual(ch.evaluate_maya_ramp(entries, 0.5), 0.5)
        self.assertAlmostEqual(ch.evaluate_maya_ramp(entries, 1.0), 0.0)
        self.assertAlmostEqual(ch.evaluate_maya_ramp(entries, -0.5), 1.0)

        step = [(0.0, 1.0, 0), (1.0, 0.2, 0)]  # None (step)
        self.assertAlmostEqual(ch.evaluate_maya_ramp(step, 0.75), 1.0)

        smooth = [(0.0, 0.0, 2), (1.0, 1.0, 2)]  # Smoothstep
        self.assertAlmostEqual(ch.evaluate_maya_ramp(smooth, 0.5), 0.5)
        self.assertAlmostEqual(ch.evaluate_maya_ramp(smooth, 0.25), 3 * 0.25**2 - 2 * 0.25**3)

    def test_nurbs_curve_should_render_rules(self):
        # Standalone curves render (backward compatibility with existing Moldavite scenes)
        self.assertFalse(ch.nurbs_curve_should_render({}, role="standalone"))  # rig controls, as in Arnold
        self.assertTrue(ch.nurbs_curve_should_render({"aiRenderCurve": True}, role="standalone"))
        self.assertTrue(ch.nurbs_curve_should_render({"silicaRenderCurve": True}, role="standalone"))
        self.assertTrue(ch.nurbs_curve_should_render({"silicaRenderCurve": True}, role="guide"))
        # Follicle guide curves are never rendered unless aiRenderCurve=True
        self.assertFalse(ch.nurbs_curve_should_render({}, role="guide"))
        self.assertTrue(ch.nurbs_curve_should_render({"aiRenderCurve": True}, role="guide"))
        # Output curves render when there is no visible pfxHair, hidden when pfxHair is visible
        self.assertTrue(ch.nurbs_curve_should_render({}, role="output", has_visible_pfx=False))
        self.assertFalse(ch.nurbs_curve_should_render({}, role="output", has_visible_pfx=True))
        self.assertTrue(ch.nurbs_curve_should_render({"aiRenderCurve": True}, role="output", has_visible_pfx=True))

    def test_nurbs_curve_widths_precedence(self):
        fracs = [0.0, 0.5, 1.0]
        # 1. Explicit Moldavite override wins
        w1 = ch.nurbs_curve_widths(
            {"aiRenderCurve": True, "aiCurveWidth": 0.5}, fracs,
            silica_radii=[0.1, 0.08, 0.06], has_silica_override=True,
        )
        self.assertEqual(w1, [0.2, 0.16, 0.12])
        # 2. MtoA aiRenderCurve width
        w2 = ch.nurbs_curve_widths(
            {"aiRenderCurve": True, "aiCurveWidth": 0.3}, fracs,
            silica_radii=[0.04, 0.04, 0.04], has_silica_override=False,
        )
        self.assertEqual(w2, [0.3, 0.3, 0.3])
        # 3. hairSystem.hairWidth * hairWidthScale ramp
        w3 = ch.nurbs_curve_widths(
            {}, fracs, hair_system_width=0.2,
            hair_width_ramp=[(0.0, 1.0, 1), (1.0, 0.25, 1)],
        )
        self.assertAlmostEqual(w3[0], 0.2)
        self.assertAlmostEqual(w3[1], 0.125)
        self.assertAlmostEqual(w3[2], 0.05)

    def test_hair_shader_precedence(self):
        cmds = FakeCmds()
        cmds.add("crv", "nurbsCurve", aiOverrideShader=True)
        cmds.add("overrideHair", "aiStandardHair")
        cmds.add("sgHair", "aiStandardHair")
        sg = cmds.add("sgHairSG", "shadingEngine")
        cmds.wire("sgHair.outColor", f"{sg}.surfaceShader")
        cmds.assign_sg("crv", sg)
        cmds.wire("overrideHair.outColor", "crv.aiCurveShader")
        self.assertEqual(ch.hair_shader_for_shape(cmds, "crv"), (None, "overrideHair"))

        cmds.attrs["crv.aiOverrideShader"] = False
        self.assertEqual(ch.hair_shader_for_shape(cmds, "crv"), (sg, None))

        # XGen aiOverrideHair + aiHairShader
        cmds.add("xgm", "xgmSplineDescription", aiOverrideHair=True)
        cmds.wire("overrideHair.outColor", "xgm.aiHairShader")
        self.assertEqual(ch.hair_shader_for_shape(cmds, "xgm"), (None, "overrideHair"))

        cmds.attrs["xgm.aiOverrideHair"] = False
        cmds.assign_sg("xgm", sg)
        self.assertEqual(ch.hair_shader_for_shape(cmds, "xgm"), (sg, None))

    def test_read_ogawa_curves_roundtrip(self):
        positions = [
            (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 2.0, 0.0), (0.0, 3.0, 0.0),
            (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (2.0, 2.0, 0.0), (2.0, 3.0, 0.0),
        ]
        n_vertices = [4, 4]
        widths = [0.2, 0.15, 0.1, 0.05] * 2
        uvs = [(0.25, 0.5), (0.75, 0.25)]
        blob = _build_synthetic_ogawa_curves(
            positions=positions, n_vertices=n_vertices, widths=widths, uvs=uvs, curve_type=0, basis=2,
        )
        with tempfile.TemporaryDirectory() as tmp:
            abc_path = Path(tmp) / "test_groom.abc"
            abc_path.write_bytes(blob)
            curves = ch.read_ogawa_curves(abc_path)
        self.assertEqual(len(curves), 1)
        c = curves[0]
        self.assertEqual(c["counts"], n_vertices)
        self.assertEqual(len(c["points"]), 8)
        self.assertAlmostEqual(c["points"][3][1], 3.0, places=5)
        self.assertEqual(c["curve_type"], "cubic")
        self.assertEqual(c["basis"], "bspline")
        self.assertEqual(len(c["widths"]), 8)
        self.assertAlmostEqual(c["widths"][0], 0.2, places=5)
        self.assertEqual(len(c["root_uvs"]), 2)
        self.assertAlmostEqual(c["root_uvs"][0][0], 0.25, places=5)

    def test_author_hair_prim_writes_basis_curves_and_primvars(self):
        data = ch.HairData(
            counts=[3, 3],
            points=[(0, 0, 0), (0, 1, 0), (0, 2, 0), (1, 0, 0), (1, 1, 0), (1, 2, 0)],
            widths=[0.1, 0.08, 0.05, 0.1, 0.08, 0.05],
            root_uvs=[(0.1, 0.2), (0.8, 0.9)],
            colors=[(0.5, 0.2, 0.1), (0.6, 0.3, 0.2)],
            color_interpolation="uniform",
        )
        with fake_pxr():
            stage = FakeStage()
            prim = stage.DefinePrim("/Groom/GroomShape")
            ch.author_hair_prim(prim, data)
            self.assertEqual(prim.GetTypeName(), "BasisCurves")
            self.assertEqual(prim.attrs["type"].Get(), "linear")
            self.assertEqual(prim.attrs["wrap"].Get(), "nonperiodic")
            self.assertEqual(prim.attrs["curveVertexCounts"].Get(), [3, 3])
            self.assertEqual(len(prim.attrs["points"].Get()), 6)
            self.assertEqual(prim.attrs["widths"].metadata["interpolation"], "vertex")
            self.assertIn("st", prim.primvars)
            self.assertEqual(prim.primvars["st"].interpolation, "uniform")
            self.assertEqual(prim.primvars["st"].type_name, "texCoord2f[]")
            self.assertEqual(len(prim.primvars["st"].Get()), 2)
            self.assertIn("displayColor", prim.primvars)
            self.assertEqual(prim.primvars["displayColor"].interpolation, "uniform")

    def test_viewport_hair_helpers(self):
        self.assertEqual(ov.HAIR_CURVE_TYPES, ("nurbsCurve", "xgmSplineDescription", "pfxHair"))
        self.assertEqual(
            ov.curve_material_path("rig:HairSG"),
            "/SilicaViewport/curves/materials/rig_HairSG",
        )


if __name__ == "__main__":
    unittest.main()
