"""Unit tests for MtoA utility and layering shader translators (cycles_graph_arnold, cycles_materials,
maya_scene, cycles_render).

Runs without Maya using the fake Graph/cmds harness from test_cycles_material_warnings and a small
analytic evaluator extending test_cycles_graph_utility.evaluate.
"""

from __future__ import annotations

import math
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_cycles_graph_utility import MATH, evaluate as _base_evaluate, vec
from test_cycles_material_warnings import Graph

import cycles_graph as graph
import cycles_graph_utility as utility
import cycles_materials
import cycles_render


def _call_maya_scene(fake_cmds, fn_name, *args):
    """Import/invoke maya_scene.<fn_name> with a fake maya.cmds module (no Maya required)."""
    fake_maya = types.ModuleType("maya")
    fake_maya.cmds = fake_cmds
    fake_api = types.ModuleType("maya.api")
    fake_om2 = types.ModuleType("maya.api.OpenMaya")
    fake_api.OpenMaya = fake_om2
    fake_maya.api = fake_api
    with mock.patch.dict(sys.modules, {
        "maya": fake_maya,
        "maya.cmds": fake_cmds,
        "maya.api": fake_api,
        "maya.api.OpenMaya": fake_om2,
    }):
        import maya_scene

        with mock.patch.object(maya_scene, "cmds", fake_cmds):
            return getattr(maya_scene, fn_name)(*args)


# ---------------------------------------------------------------------------
# Fake USD stage for authoring tests without pxr
# ---------------------------------------------------------------------------

class _FakeAttr:
    def __init__(self, value=None):
        self._value = value
        self._source = None

    def Set(self, value):
        self._value = value

    def Get(self):
        return self._value

    def ConnectToSource(self, source):
        self._source = source

    def GetConnectedSource(self):
        return (self._source,) if self._source is not None else None


class _FakeOutput:
    def __init__(self, shader, name):
        self.shader = shader
        self.name = name


class _FakeShader:
    def __init__(self, path):
        self._path = path
        self.id = None
        self.inputs: dict[str, _FakeAttr] = {}
        self.outputs: dict[str, _FakeOutput] = {}

    def GetPath(self):
        return self._path

    def CreateIdAttr(self, node_id):
        self.id = node_id

    def GetIdAttr(self):
        return _FakeAttr(self.id)

    def CreateInput(self, name, _type):
        return self.inputs.setdefault(name, _FakeAttr())

    def CreateOutput(self, name, _type):
        return self.outputs.setdefault(name, _FakeOutput(self, name))


class _FakePath(str):
    def AppendChild(self, name):
        return _FakePath(f"{self}/{name}")

    @property
    def pathString(self):
        return str(self)


class _FakePrim:
    def __init__(self, path, kind="Material"):
        self._path = _FakePath(path)
        self._kind = kind
        self.surface_outputs: dict[str, _FakeAttr] = {}
        self.primvars: dict[str, tuple[object, object, object]] = {}

    def GetPath(self):
        return self._path

    def GetName(self):
        return str(self._path).rsplit("/", 1)[-1]

    def IsA(self, schema):
        return schema.__name__.lstrip("_") == self._kind

    def GetTypeName(self):
        return self._kind


class _FakeStage:
    def __init__(self, *prims):
        self.prims = {str(p.GetPath()): p for p in prims}
        self.shaders: dict[str, _FakeShader] = {}

    def Traverse(self):
        return list(self.prims.values())

    def GetPrimAtPath(self, path):
        return self.prims.get(str(path))


def _fake_pxr():
    class _Material:
        def __init__(self, prim):
            self.prim = prim

        def CreateSurfaceOutput(self, ctx=""):
            return self.prim.surface_outputs.setdefault(ctx, _FakeAttr())

    class _Shader:
        @staticmethod
        def Define(stage, path):
            shader = _FakeShader(path)
            stage.shaders[str(path)] = shader
            return shader

    class _Mesh:
        pass

    class _Primvar:
        def __init__(self, prim, name, typ, interp):
            self.prim = prim
            self.name = name
            self.typ = typ
            self.interp = interp

        def Set(self, value):
            self.prim.primvars[self.name] = (self.typ, self.interp, value)

    class _PrimvarsAPI:
        def __init__(self, prim):
            self.prim = prim

        def CreatePrimvar(self, name, typ, interp):
            return _Primvar(self.prim, name, typ, interp)

    sdf = types.SimpleNamespace(
        ValueTypeNames=types.SimpleNamespace(
            Bool="bool", Int="int", Float="float", Color3f="color3f",
            IntArray="int[]", FloatArray="float[]", Color3fArray="color3f[]",
            Asset="asset", String="string", Token="token",
        ),
        AssetPath=lambda s: str(s),
    )
    vt = types.SimpleNamespace(
        IntArray=lambda xs: list(xs),
        FloatArray=lambda xs: list(xs),
        Vec3fArray=lambda xs: list(xs),
    )
    gf = types.SimpleNamespace(Vec3f=lambda x, y, z: (float(x), float(y), float(z)))
    usd_geom = types.SimpleNamespace(
        Mesh=_Mesh,
        Gprim=_Mesh,
        PrimvarsAPI=_PrimvarsAPI,
        Tokens=types.SimpleNamespace(constant="constant"),
    )
    usd_shade = types.SimpleNamespace(Material=_Material, Shader=_Shader)
    return types.SimpleNamespace(Sdf=sdf, Vt=vt, Gf=gf, UsdGeom=usd_geom, UsdShade=usd_shade)


def _author(material, mat_name="TestSG"):
    """Author a CyclesMaterial into a fake USD stage and return (stage, prim, done)."""
    fake_pxr = _fake_pxr()
    prim = _FakePrim(f"/Materials/{mat_name}", "Material")
    stage = _FakeStage(prim)
    with mock.patch.dict(sys.modules, {
        "pxr": fake_pxr,
        "pxr.Sdf": fake_pxr.Sdf,
        "pxr.Vt": fake_pxr.Vt,
        "pxr.Gf": fake_pxr.Gf,
        "pxr.UsdGeom": fake_pxr.UsdGeom,
        "pxr.UsdShade": fake_pxr.UsdShade,
    }):
        done = cycles_materials.author_networks(stage, {mat_name: material})
    return stage, prim, done


# ---------------------------------------------------------------------------
# Analytic evaluator extended with trig, layer_weight, geometry, uv_map,
# ambient_occlusion, bevel, wireframe, attribute, mapping (with rotation)
# ---------------------------------------------------------------------------

def _eval_arnold(output, *, uv=(0.25, 0.75), obj_pos=(0.2, 0.5, 0.8), normal=(0.0, 1.0, 0.0),
                 ndotv=0.6, ao_val=0.7, ao_inside=0.4, wf_val=0.0, attrs=None, image_fn=None):
    """Evaluate a cycles_graph.Output tree with mock scene inputs."""
    attrs = attrs or {}
    memo = {}
    ext_math = {
        **MATH,
        "arccosine": lambda a, b, c: math.acos(max(-1., min(1., a))),
        "arctan2": lambda a, b, c: math.atan2(a, b),
        "sine": lambda a, b, c: math.sin(a),
        "cosine": lambda a, b, c: math.cos(a),
        "modulo": lambda a, b, c: math.fmod(a, b) if b else 0.,
        "floored_modulo": lambda a, b, c: (a % b) if b else 0.,
        "sqrt": lambda a, b, c: math.sqrt(max(0., a)),
        "pingpong": lambda a, b, c: (b - abs(abs(a) % (2. * b) - b)) if b else 0.,
        "smoothmin": lambda a, b, c: min(a, b),
    }

    def val(v):
        return run(v) if isinstance(v, graph.Output) else v

    def run(out):
        key = (id(out.node), out.socket)
        if key not in memo:
            memo[key] = compute(out.node, out.socket)
        return memo[key]

    def _rot_xyz(p, r):
        x, y, z = p
        rx, ry, rz = r
        cx, sx = math.cos(rx), math.sin(rx)
        y, z = y * cx - z * sx, y * sx + z * cx
        cy, sy = math.cos(ry), math.sin(ry)
        x, z = x * cy + z * sy, -x * sy + z * cy
        cz, sz = math.cos(rz), math.sin(rz)
        x, y = x * cz - y * sz, x * sz + y * cz
        return (x, y, z)

    def compute(n, socket):
        kind = n.id.split(":", 1)[1]
        inputs = dict(n.inputs)

        def get(name, default=None):
            return val(inputs[name]) if name in inputs else default

        if kind == "texture_coordinate":
            if socket == "UV":
                return (*uv, 0.)
            if socket == "object":
                return obj_pos
            if socket == "normal":
                return normal
            return (*uv, 0.)
        if kind == "uvmap":
            return (*uv, 0.)
        if kind == "geometry":
            if socket == "position":
                return obj_pos
            if socket in ("normal", "true_normal"):
                return normal
            return 0.
        if kind == "layer_weight":
            blend = float(get("blend", 0.5))
            b = 2. * blend if blend < 0.5 else 0.5 / max(1e-5, 1. - blend)
            if socket == "facing":
                return 1. - (abs(ndotv) ** b)
            return 0.
        if kind == "ambient_occlusion":
            inside = bool(get("inside", False))
            ao = ao_inside if inside else ao_val
            if socket == "ao":
                return ao
            col = vec(get("color", (1., 1., 1.)))
            return tuple(c * ao for c in col)
        if kind == "wireframe":
            return wf_val
        if kind == "attribute":
            v = attrs.get(get("attribute"), 0.)
            if socket == "color":
                return vec(v)
            return float(v[0] if isinstance(v, tuple) else v)
        if kind == "image_texture":
            u, v, _ = vec(get("vector", (*uv, 0.)))
            if image_fn is not None:
                rgb, alpha = image_fn(inputs["filename"], u, v, inputs)
            else:
                rgb, alpha = (u, v, 0.5), 0.75
            return alpha if socket == "alpha" else rgb
        if kind == "math":
            a, b, c = (float(get(k, 0.)) for k in ("value1", "value2", "value3"))
            res = ext_math[get("math_type")](a, b, c)
            return min(1., max(0., res)) if get("use_clamp", False) else res
        if kind == "vector_math":
            op = get("math_type")
            a, b, c = (vec(get(k, 0.)) for k in ("vector1", "vector2", "vector3"))
            if op == "dot_product":
                return sum(x * y for x, y in zip(a, b))
            if op == "scale":
                return tuple(x * float(get("scale")) for x in a)
            if op == "length":
                return math.sqrt(sum(x * x for x in a))
            if op == "normalize":
                l = math.sqrt(sum(x * x for x in a))
                return tuple(x / l for x in a) if l > 1e-12 else (0., 0., 0.)
            return tuple(ext_math[op](x, y, z) for x, y, z in zip(a, b, c))
        if kind == "mapping":
            p = vec(get("vector", (0., 0., 0.)))
            s = vec(get("scale", (1., 1., 1.)))
            r = vec(get("rotation", (0., 0., 0.)))
            t = vec(get("location", (0., 0., 0.)))
            ps = tuple(x * sv for x, sv in zip(p, s))
            pr = _rot_xyz(ps, r)
            return tuple(x + tv for x, tv in zip(pr, t))
        if kind in ("mix_color", "mix_float"):
            fac = float(get("fac", 0.5))
            if get("use_clamp", True):
                fac = min(1., max(0., fac))
            a, b = get("a", 0.), get("b", 0.)
            if kind == "mix_float":
                return float(a) + (float(b) - float(a)) * fac
            return tuple(x + (y - x) * fac for x, y in zip(vec(a), vec(b)))
        if kind == "separate_color":
            return vec(get("color"))["rgb".index(socket)]
        if kind == "combine_color":
            return tuple(float(get(k, 0.)) for k in "rgb")
        if kind == "separate_xyz":
            return vec(get("vector"))["xyz".index(socket)]
        if kind == "combine_xyz":
            return tuple(float(get(k, 0.)) for k in "xyz")
        if kind == "value":
            return float(get("value"))
        if kind == "color":
            return vec(get("value"))
        return _base_evaluate(graph.Output(n, socket, "color"), uv)

    return run(output)


def _walk_graph(signal):
    """Yield every graph.Node reachable from a graph.Output."""
    seen, pending = set(), [signal.node]
    while pending:
        n = pending.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        yield n
        for _, v in n.inputs:
            if isinstance(v, graph.Output):
                pending.append(v.node)


class _EnumGraph(Graph):
    """Graph helper with declarative init, Maya enum string queries, and dynamic user attributes."""

    def __init__(self, *, nodes=None, attrs=None, wires=None, enums=None, user_attrs=None, cm=None):
        super().__init__()
        self._enums = enums or {}
        self._user_attrs = user_attrs or {}
        for name, kind in (nodes or {}).items():
            self.add(name, kind)
        for plug, value in (attrs or {}).items():
            self.attrs[plug] = value
        for dest, src in (wires or {}).items():
            self.wire(src, dest)

    def getAttr(self, plug, multiIndices=False, type=False, asString=False, **kwargs):
        if asString and plug in self._enums:
            return self._enums[plug]
        if multiIndices:
            return list(self.attrs.get(plug, ()))
        return super().getAttr(plug, multiIndices=multiIndices, type=type)

    def listAttr(self, node, userDefined=False, **kwargs):
        if userDefined:
            return list(self._user_attrs.get(node, ()))
        return []

    def attributeQuery(self, attr, *, node, exists=False, listParent=False, listDefault=False,
                       listChildren=False, listEnum=False):
        if listEnum and f"{node}.{attr}" in self._enums:
            return [self._enums[f"{node}.{attr}"]]
        return super().attributeQuery(attr, node=node, exists=exists, listParent=listParent,
                                      listDefault=listDefault, listChildren=listChildren)

    def colorManagementPrefs(self, **kwargs):
        if kwargs.get("cmEnabled"):
            return False
        if kwargs.get("renderingSpaceName"):
            return "scene-linear Rec.709-sRGB"
        return ""


def _stub_resolver(alpha_map=None):
    """Lightweight resolver stand-in for pure-Python graph translation tests."""
    alpha_map = alpha_map or {}
    return types.SimpleNamespace(
        _resolve_source=lambda node, raw: raw if raw and not str(raw).startswith("/nonexistent") else None,
        _bake_procedural_plug=lambda plug, tag: None,
        _find_connected_normal_info=lambda shader, diagnostics=None, translator=None: None,
        image_alpha_class=lambda path, tiles=(): alpha_map.get(str(path), "opaque"),
        _file_has_alpha=lambda node: False,
        TGA_SUFFIXES=(".tga", ".targa"),
    )


# ---------------------------------------------------------------------------
# 1. aiImage
# ---------------------------------------------------------------------------

class AiImageTests(unittest.TestCase):
    def _translator(self, cmds, existing_paths=(), alpha_map=None):
        existing = {str(p) for p in existing_paths}
        return graph.Translator(cmds, _stub_resolver(alpha_map)), existing

    def test_basic_filename_colorspace_uvset_and_st_transform(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "albedo.png"
            tex.write_bytes(b"png")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage"},
                attrs={
                    "Img.filename": str(tex),
                    "Img.colorSpace": "sRGB",
                    "Img.uvset": "uvSet2",
                    "Img.sscale": 2.0,
                    "Img.tscale": 3.0,
                    "Img.soffset": 0.1,
                    "Img.toffset": 0.2,
                    "Img.swrap": "periodic",
                    "Img.twrap": "periodic",
                },
            )
            tr, _ = self._translator(cmds)
            sig = tr.translate("Img.outColor", is_data=False)
            self.assertIsNotNone(sig)
            nodes = list(_walk_graph(sig))
            imgs = [n for n in nodes if n.id == "cycles:image_texture"]
            self.assertEqual(len(imgs), 1)
            img_in = dict(imgs[0].inputs)
            self.assertEqual(img_in["filename"], tex)
            self.assertEqual(img_in["colorspace"], graph.SRGB)
            self.assertEqual(img_in.get("extension", "repeat"), "repeat")
            uv_maps = [n for n in nodes if n.id == "cycles:uvmap"]
            self.assertEqual(len(uv_maps), 1)
            self.assertEqual(dict(uv_maps[0].inputs)["attribute"], "uvSet2")
            # Verify transformed UV evaluation (Arnold applies offset before scale):
            # s' = (u + soffset) * sscale, t' = (v + toffset) * tscale
            got = _eval_arnold(sig, uv=(0.2, 0.3))
            self.assertAlmostEqual(got[0], (0.2 + 0.1) * 2.0, places=5)
            self.assertAlmostEqual(got[1], (0.3 + 0.2) * 3.0, places=5)

    def test_filter_interpolation_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "albedo.png"
            tex.write_bytes(b"png")
            for arnold_filter, expected_interp in (
                ("closest", "closest"),
                ("bilinear", "linear"),
                ("bicubic", "cubic"),
                ("smart_bicubic", "smart"),
            ):
                cmds = _EnumGraph(
                    nodes={"Img": "aiImage"},
                    attrs={"Img.filename": str(tex), "Img.filter": arnold_filter},
                )
                tr, _ = self._translator(cmds)
                sig = tr.translate("Img.outColor", is_data=False)
                imgs = [n for n in _walk_graph(sig) if n.id == "cycles:image_texture"]
                self.assertEqual(dict(imgs[0].inputs).get("interpolation"), expected_interp, msg=arnold_filter)

    def test_udim_tiles_and_unknown_token_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            t1 = Path(tmp) / "hero.1001.exr"
            t2 = Path(tmp) / "hero.1002.exr"
            t1.write_bytes(b"exr")
            t2.write_bytes(b"exr")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage"},
                attrs={"Img.filename": str(Path(tmp) / "hero.<UDIM>.exr"), "Img.colorSpace": "Raw"},
            )
            tr, _ = self._translator(cmds)
            sig = tr.translate("Img.outColor", is_data=False)
            self.assertIsNotNone(sig)
            imgs = [n for n in _walk_graph(sig) if n.id == "cycles:image_texture"]
            self.assertEqual(len(imgs), 1)
            self.assertEqual(dict(imgs[0].inputs)["tiles"], (1001, 1002))
            self.assertEqual(dict(imgs[0].inputs)["colorspace"], graph.DATA)

        # Unknown Arnold token (<attr:foo>) warns and uses missing-texture colour.
        cmds2 = _EnumGraph(
            nodes={"Img": "aiImage"},
            attrs={"Img.filename": "/tmp/tex_<attr:variant>.exr", "Img.missingTextureColor": (0.2, 0.4, 0.6)},
        )
        tr2, _ = self._translator(cmds2)
        sig2 = tr2.translate("Img.outColor", is_data=False)
        self.assertIsNotNone(sig2)
        self.assertTrue(any("token" in msg.lower() for _, _, msg in sig2.notes))
        self.assertEqual(_eval_arnold(sig2), (0.2, 0.4, 0.6))

    def test_missing_texture_uses_missing_color_and_warns(self):
        cmds = _EnumGraph(
            nodes={"Img": "aiImage"},
            attrs={
                "Img.filename": "/nonexistent/path/diffuse.png",
                "Img.ignoreMissingTextures": True,
                "Img.missingTextureColor": (0.9, 0.1, 0.5),
                "Img.missingTextureColorA": 0.4,
            },
        )
        tr, _ = self._translator(cmds)
        rgb = tr.translate("Img.outColor", is_data=False)
        alpha = tr.translate("Img.outAlpha", is_data=True)
        self.assertIsNotNone(rgb)
        self.assertIsNotNone(alpha)
        self.assertEqual(_eval_arnold(rgb), (0.9, 0.1, 0.5))
        self.assertAlmostEqual(_eval_arnold(alpha), 0.4, places=5)
        self.assertTrue(any("missing" in msg.lower() for _, _, msg in rgb.notes))

    def test_mixed_swrap_twrap_black_and_mirror(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "tile.exr"
            tex.write_bytes(b"exr")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage"},
                attrs={
                    "Img.filename": str(tex),
                    "Img.swrap": "black",
                    "Img.twrap": "mirror",
                },
            )
            tr, _ = self._translator(cmds)
            sig = tr.translate("Img.outColor", is_data=False)
            self.assertIsNotNone(sig)
            # Outside s in [0, 1] -> black (0, 0, 0).
            self.assertEqual(_eval_arnold(sig, uv=(1.3, 0.4)), (0.0, 0.0, 0.0))
            # Inside s in [0, 1], t = 1.3 -> mirrored to 0.7.
            inside = _eval_arnold(sig, uv=(0.3, 1.3))
            self.assertAlmostEqual(inside[0], 0.3, places=5)
            self.assertAlmostEqual(inside[1], 0.7, places=5)

    def test_multiply_offset_and_single_channel(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "mask.exr"
            tex.write_bytes(b"exr")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage"},
                attrs={
                    "Img.filename": str(tex),
                    "Img.multiply": (2.0, 0.5, 1.0),
                    "Img.offset": (0.1, 0.2, 0.0),
                    "Img.singleChannel": True,
                    "Img.startChannel": 1,  # G channel -> v
                },
            )
            tr, _ = self._translator(cmds)
            sig = tr.translate("Img.outColor", is_data=False)
            self.assertIsNotNone(sig)
            got = _eval_arnold(sig, uv=(0.2, 0.4))
            # singleChannel startChannel=1 picks G=0.4 -> broadcast (0.4, 0.4, 0.4) -> * (2, 0.5, 1) + (0.1, 0.2, 0)
            self.assertAlmostEqual(got[0], 0.4 * 2.0 + 0.1, places=5)
            self.assertAlmostEqual(got[1], 0.4 * 0.5 + 0.2, places=5)
            self.assertAlmostEqual(got[2], 0.4 * 1.0 + 0.0, places=5)


# ---------------------------------------------------------------------------
# 2. aiRampRgb & aiRampFloat
# ---------------------------------------------------------------------------

class AiRampTests(unittest.TestCase):
    def _ramp_cmds(self, kind="aiRampRgb", ramp_type="u", interp=1, entries=None, extra=None):
        entries = entries or [(0.0, (0.0, 0.0, 0.0), interp), (1.0, (1.0, 0.5, 0.25), interp)]
        attrs = {f"R.type": ramp_type}
        indices = []
        for idx, (pos, val, ip) in enumerate(entries):
            indices.append(idx)
            attrs[f"R.ramp[{idx}].ramp_Position"] = pos
            if kind == "aiRampRgb":
                attrs[f"R.ramp[{idx}].ramp_Color"] = val
            else:
                attrs[f"R.ramp[{idx}].ramp_FloatValue"] = val
            attrs[f"R.ramp[{idx}].ramp_Interp"] = ip
        attrs["R.ramp"] = indices
        if extra:
            attrs.update(extra)
        return _EnumGraph(nodes={"R": kind}, attrs=attrs)

    def test_ramp_rgb_u_v_diagonal_radial_circular_box(self):
        # u ramp linear
        cmds = self._ramp_cmds("aiRampRgb", "u")
        sig = graph.Translator(cmds, _stub_resolver()).translate("R.outColor", is_data=False)
        self.assertIsNotNone(sig)
        got = _eval_arnold(sig, uv=(0.4, 0.9))
        self.assertAlmostEqual(got[0], 0.4, places=5)
        self.assertAlmostEqual(got[1], 0.2, places=5)
        self.assertAlmostEqual(got[2], 0.1, places=5)

        # v ramp linear
        cmds_v = self._ramp_cmds("aiRampRgb", "v")
        sig_v = graph.Translator(cmds_v, _stub_resolver()).translate("R.outColor", is_data=False)
        self.assertAlmostEqual(_eval_arnold(sig_v, uv=(0.1, 0.6))[0], 0.6, places=5)

        # diagonal ramp: 0.5 * (u + v)
        cmds_d = self._ramp_cmds("aiRampRgb", "diagonal")
        sig_d = graph.Translator(cmds_d, _stub_resolver()).translate("R.outColor", is_data=False)
        self.assertAlmostEqual(_eval_arnold(sig_d, uv=(0.2, 0.6))[0], 0.4, places=5)

        # circular ramp: sqrt(2) * hypot(u-0.5, v-0.5) (1 at the corners, matching Maya/Arnold)
        cmds_c = self._ramp_cmds("aiRampRgb", "circular")
        sig_c = graph.Translator(cmds_c, _stub_resolver()).translate("R.outColor", is_data=False)
        self.assertAlmostEqual(_eval_arnold(sig_c, uv=(0.5, 0.5))[0], 0.0, places=5)
        self.assertAlmostEqual(_eval_arnold(sig_c, uv=(0.75, 0.5))[0], 0.25 * math.sqrt(2.0), places=5)

        # box ramp: 2 * max(|u-0.5|, |v-0.5|)
        cmds_b = self._ramp_cmds("aiRampRgb", "box")
        sig_b = graph.Translator(cmds_b, _stub_resolver()).translate("R.outColor", is_data=False)
        self.assertAlmostEqual(_eval_arnold(sig_b, uv=(0.8, 0.5))[0], 0.6, places=5)

        # radial ramp: angle around (0.5, 0.5) in [0, 1]
        cmds_r = self._ramp_cmds("aiRampRgb", "radial")
        sig_r = graph.Translator(cmds_r, _stub_resolver()).translate("R.outColor", is_data=False)
        val_r = _eval_arnold(sig_r, uv=(0.8, 0.5))[0]
        self.assertTrue(0.0 <= val_r <= 1.0)

    def test_ramp_float_custom_input_and_step_smooth_interp(self):
        # Custom input driven by aiFacingRatio (ndotv = 0.25 -> 0.25)
        cmds = _EnumGraph(
            nodes={"F": "aiFacingRatio", "R": "aiRampFloat"},
            attrs={
                "R.type": "custom",
                "R.ramp": [0, 1],
                "R.ramp[0].ramp_Position": 0.0,
                "R.ramp[0].ramp_FloatValue": 0.2,
                "R.ramp[0].ramp_Interp": 0,  # constant/step
                "R.ramp[1].ramp_Position": 0.5,
                "R.ramp[1].ramp_FloatValue": 0.8,
                "R.ramp[1].ramp_Interp": 0,
            },
            wires={"R.input": "F.outValue"},
        )
        sig = graph.Translator(cmds, _stub_resolver()).translate("R.outValue", is_data=True)
        self.assertIsNotNone(sig)
        self.assertAlmostEqual(_eval_arnold(sig, ndotv=0.25), 0.2, places=5)
        self.assertAlmostEqual(_eval_arnold(sig, ndotv=0.75), 0.8, places=5)

        # Smooth (Hermite) interpolation at midpoint 0.5 equals 0.5, at 0.25 equals 3*(0.25)^2 - 2*(0.25)^3 = 0.15625
        cmds_s = self._ramp_cmds("aiRampFloat", "u", entries=[(0.0, 0.0, 2), (1.0, 1.0, 2)])
        sig_s = graph.Translator(cmds_s, _stub_resolver()).translate("R.outValue", is_data=True)
        self.assertAlmostEqual(_eval_arnold(sig_s, uv=(0.25, 0.0)), 0.15625, places=5)


# ---------------------------------------------------------------------------
# 3. aiTriplanar
# ---------------------------------------------------------------------------

class AiTriplanarTests(unittest.TestCase):
    def test_triplanar_3_axis_blending_and_cell_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "stone.exr"
            tex.write_bytes(b"exr")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage", "Tri": "aiTriplanar"},
                attrs={
                    "Img.filename": str(tex),
                    "Tri.coordSpace": "object",
                    "Tri.blend": 0.0,
                    "Tri.scale": (2.0, 2.0, 2.0),
                    "Tri.offset": (0.0, 0.0, 0.0),
                    "Tri.cell": True,
                },
                wires={"Tri.input": "Img.outColor"},
            )
            sig = graph.Translator(cmds, _stub_resolver()).translate("Tri.outColor", is_data=False)
            self.assertIsNotNone(sig)
            # cell=True emits warning
            self.assertTrue(any("cell" in msg.lower() for _, _, msg in sig.notes))
            # 3 cloned image_texture nodes (one per axis X/Y/Z)
            imgs = [n for n in _walk_graph(sig) if n.id == "cycles:image_texture"]
            self.assertEqual(len(imgs), 3)
            # Pure +Y normal picks Y projection centered at (0.5, 0.5): u=X*2+0.5, v=-Z*2+0.5
            got_y = _eval_arnold(sig, obj_pos=(0.15, 0.35, 0.4), normal=(0.0, 1.0, 0.0))
            self.assertAlmostEqual(got_y[0], 0.30 + 0.5, places=5)
            self.assertAlmostEqual(got_y[1], -0.80 + 0.5, places=5)
            # Pure +Z normal picks Z projection centered at (0.5, 0.5): u=X*2+0.5, v=Y*2+0.5
            got_z = _eval_arnold(sig, obj_pos=(0.15, 0.35, 0.4), normal=(0.0, 0.0, 1.0))
            self.assertAlmostEqual(got_z[0], 0.30 + 0.5, places=5)
            self.assertAlmostEqual(got_z[1], 0.70 + 0.5, places=5)
            # Origin maps to texture center (0.5, 0.5) so no UV seam crosses the face center
            got_origin = _eval_arnold(sig, obj_pos=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
            self.assertAlmostEqual(got_origin[0], 0.5, places=5)
            self.assertAlmostEqual(got_origin[1], 0.5, places=5)

    def test_triplanar_per_axis_and_soft_blend(self):
        cmds = _EnumGraph(
            nodes={"Tri": "aiTriplanar"},
            attrs={
                "Tri.inputPerAxis": True,
                "Tri.input": (1.0, 0.0, 0.0),
                "Tri.inputY": (0.0, 1.0, 0.0),
                "Tri.inputZ": (0.0, 0.0, 1.0),
                "Tri.blend": 0.5,
            },
        )
        sig = graph.Translator(cmds, _stub_resolver()).translate("Tri.outColor", is_data=False)
        self.assertIsNotNone(sig)
        # Diagonal normal (1, 1, 1)/sqrt(3) -> equal weight on X, Y, Z -> (1/3, 1/3, 1/3)
        d = 1.0 / math.sqrt(3.0)
        got = _eval_arnold(sig, normal=(d, d, d))
        for ch in got:
            self.assertAlmostEqual(ch, 1.0 / 3.0, places=5)


# ---------------------------------------------------------------------------
# 4. aiTwoSided
# ---------------------------------------------------------------------------

class AiTwoSidedTests(unittest.TestCase):
    def test_two_sided_authors_geometry_backfacing_and_mix_closure(self):
        cmds = _EnumGraph(
            nodes={"Front": "aiStandardSurface", "Back": "aiStandardSurface", "TS": "aiTwoSided"},
            attrs={
                "Front.base": 1.0, "Front.baseColor": (0.8, 0.1, 0.1),
                "Front.transmission": 0.0, "Front.subsurface": 0.0,
                "Front.coat": 0.0, "Front.coatAffectColor": 0.0, "Front.coatAffectRoughness": 0.0, "Front.sheen": 0.0,
                "Back.base": 1.0, "Back.baseColor": (0.1, 0.2, 0.9),
                "Back.transmission": 0.0, "Back.subsurface": 0.0,
                "Back.coat": 0.0, "Back.coatAffectColor": 0.0, "Back.coatAffectRoughness": 0.0, "Back.sheen": 0.0,
            },
            wires={"TS.front": "Front.outColor", "TS.back": "Back.outColor"},
        )
        mat = cycles_materials.read_material(cmds, "TS", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsNotNone(mat)
        self.assertIsInstance(mat.closure_graph, cycles_materials.TwoSidedClosure)
        stage, prim, _ = _author(mat, "TwoSidedSG")
        mix = stage.shaders["/Materials/TwoSidedSG/TwoSidedMix"]
        self.assertEqual(mix.id, "cycles:mix_closure")
        geom = stage.shaders["/Materials/TwoSidedSG/TwoSidedGeom"]
        self.assertEqual(geom.id, "cycles:geometry")
        self.assertEqual(mix.inputs["fac"]._source.shader, geom)
        self.assertEqual(mix.inputs["fac"]._source.name, "backfacing")
        front_p = mix.inputs["closure1"]._source.shader
        back_p = mix.inputs["closure2"]._source.shader
        self.assertEqual(front_p.id, "cycles:principled_bsdf")
        self.assertEqual(back_p.id, "cycles:principled_bsdf")
        self.assertEqual(front_p.inputs["base_color"].Get(), (0.8, 0.1, 0.1))
        self.assertEqual(back_p.inputs["base_color"].Get(), (0.1, 0.2, 0.9))
        self.assertEqual(prim.surface_outputs["cycles"]._source.name, "Closure")


# ---------------------------------------------------------------------------
# 5. aiUserData* & USD primvar export
# ---------------------------------------------------------------------------

class AiUserDataTests(unittest.TestCase):
    def test_user_data_color_float_int_string(self):
        cmds = _EnumGraph(
            nodes={
                "UC": "aiUserDataColor",
                "UF": "aiUserDataFloat",
                "UI": "aiUserDataInt",
                "US": "aiUserDataString",
            },
            attrs={
                "UC.attribute": "tint",
                "UC.default": (0.0, 0.0, 0.0),
                "UF.attribute": "rough_var",
                "UF.default": 0.5,
                "UI.attribute": "id_var",
                "UI.default": 0,
                "US.attribute": "tag",
            },
        )
        tr = graph.Translator(cmds, _stub_resolver())
        sc = tr.translate("UC.outColor", is_data=False)
        sf = tr.translate("UF.outValue", is_data=True)
        si = tr.translate("UI.outValue", is_data=True)
        ss = tr.translate("US.outValue", is_data=True)

        self.assertIsNotNone(sc)
        self.assertEqual(sc.node.id, "cycles:attribute")
        self.assertEqual(dict(sc.node.inputs)["attribute"], "tint")
        self.assertEqual(_eval_arnold(sc, attrs={"tint": (0.2, 0.6, 0.9)}), (0.2, 0.6, 0.9))

        self.assertIsNotNone(sf)
        self.assertEqual(sf.node.id, "cycles:attribute")
        self.assertEqual(sf.socket, "fac")
        # Non-zero default warns
        self.assertTrue(any("default" in msg.lower() for _, _, msg in sf.notes))

        self.assertIsNotNone(si)
        self.assertEqual(si.node.id, "cycles:attribute")
        self.assertEqual(dict(si.node.inputs)["attribute"], "id_var")

        # aiUserDataString declines with clear reason
        self.assertIsNone(ss)
        self.assertIn("aiUserDataString", utility.decline_reason(tr, "US.outValue"))

    def test_author_mtoa_user_data_primvars(self):
        fake_pxr = _fake_pxr()
        mesh_prim = _FakePrim("/pSphere1/pSphereShape1", "Mesh")
        stage = _FakeStage(mesh_prim)
        cmds = _EnumGraph(
            nodes={"|pSphere1": "transform", "|pSphere1|pSphereShape1": "mesh"},
            attrs={
                "|pSphere1.mtoa_constant_tint": (0.1, 0.2, 0.3),
                "|pSphere1|pSphereShape1.mtoa_constant_tint": (0.8, 0.4, 0.2),  # shape overrides transform
                "|pSphere1|pSphereShape1.mtoa_constant_weight": 0.75,
                "|pSphere1|pSphereShape1.mtoa_constant_count": 3,
                "|pSphere1|pSphereShape1.mtoa_constant_label": "ignored_string",
            },
            user_attrs={
                "|pSphere1": ["mtoa_constant_tint"],
                "|pSphere1|pSphereShape1": [
                    "mtoa_constant_tint", "mtoa_constant_weight", "mtoa_constant_count", "mtoa_constant_label",
                ],
            },
        )
        cmds.ls = lambda *a, **kw: ["|pSphere1|pSphereShape1"] if kw.get("type") == "mesh" else []
        with mock.patch.dict(sys.modules, {
            "pxr": fake_pxr,
            "pxr.Sdf": fake_pxr.Sdf,
            "pxr.Vt": fake_pxr.Vt,
            "pxr.Gf": fake_pxr.Gf,
            "pxr.UsdGeom": fake_pxr.UsdGeom,
        }):
            with mock.patch.object(cycles_render, "_usd_path_of", lambda _c, p: p.replace("|", "/")):
                count = cycles_render._author_mtoa_user_data_primvars(cmds, stage)
        self.assertEqual(count, 3)
        self.assertEqual(mesh_prim.primvars["tint"], ("color3f[]", "constant", [(0.8, 0.4, 0.2)]))
        self.assertEqual(mesh_prim.primvars["weight"], ("float[]", "constant", [0.75]))
        self.assertEqual(mesh_prim.primvars["count"], ("float[]", "constant", [3.0]))
        self.assertNotIn("label", mesh_prim.primvars)


# ---------------------------------------------------------------------------
# 6. aiFacingRatio
# ---------------------------------------------------------------------------

class AiFacingRatioTests(unittest.TestCase):
    def test_facing_ratio_default_invert_linear_bias_gain(self):
        for invert in (False, True):
            for linear in (False, True):
                for bias, gain in ((0.5, 0.5), (0.3, 0.7)):
                    cmds = _EnumGraph(
                        nodes={"F": "aiFacingRatio"},
                        attrs={"F.bias": bias, "F.gain": gain, "F.linear": linear, "F.invert": invert},
                    )
                    sig = graph.Translator(cmds, _stub_resolver()).translate("F.outValue", is_data=True)
                    self.assertIsNotNone(sig)
                    for ndotv in (0.1, 0.5, 0.9):
                        got = _eval_arnold(sig, ndotv=ndotv)
                        # Reference Arnold facing_ratio formula
                        expected = (1.0 - (2.0 / math.pi) * math.acos(ndotv)) if linear else ndotv
                        if abs(bias - 0.5) > 1e-6:
                            expected = expected / (((1.0 / bias - 2.0) * (1.0 - expected)) + 1.0)
                        if abs(gain - 0.5) > 1e-6:
                            # Arnold ARNOLD_NG_gain_float: gain < 0.5 increases contrast, gain > 0.5 flattens.
                            def _b(x, g):
                                return x / (((1.0 / g - 2.0) * (1.0 - x)) + 1.0)
                            expected = (0.5 * _b(2.0 * expected, gain)
                                        if expected < 0.5 else 1.0 - 0.5 * _b(2.0 - 2.0 * expected, gain))
                        if invert:
                            expected = 1.0 - expected
                        self.assertAlmostEqual(got, expected, places=4,
                                               msg=f"invert={invert} linear={linear} bias={bias} gain={gain} ndotv={ndotv}")


# ---------------------------------------------------------------------------
# 7. aiAmbientOcclusion
# ---------------------------------------------------------------------------

class AiAmbientOcclusionTests(unittest.TestCase):
    def test_ao_parameters_colors_and_warnings(self):
        cmds = _EnumGraph(
            nodes={"AO": "aiAmbientOcclusion"},
            attrs={
                "AO.samples": 4,
                "AO.farClip": 2.5,
                "AO.invertNormals": True,
                "AO.selfOnly": True,
                "AO.black": (0.1, 0.0, 0.2),
                "AO.white": (0.9, 0.8, 0.7),
                "AO.spread": 0.5,
                "AO.falloff": 1.0,
            },
        )
        sig = graph.Translator(cmds, _stub_resolver()).translate("AO.outColor", is_data=False)
        self.assertIsNotNone(sig)
        ao_nodes = [n for n in _walk_graph(sig) if n.id == "cycles:ambient_occlusion"]
        self.assertEqual(len(ao_nodes), 1)
        ao_in = dict(ao_nodes[0].inputs)
        self.assertEqual(ao_in["samples"], 16)
        self.assertEqual(ao_in["distance"], 2.5)
        self.assertTrue(ao_in["inside"])
        self.assertTrue(ao_in["only_local"])
        # Lerp between black and white with ao_inside=0.4
        got = _eval_arnold(sig, ao_inside=0.4)
        self.assertAlmostEqual(got[0], 0.1 + 0.4 * (0.9 - 0.1), places=5)
        self.assertAlmostEqual(got[1], 0.0 + 0.4 * (0.8 - 0.0), places=5)
        self.assertAlmostEqual(got[2], 0.2 + 0.4 * (0.7 - 0.2), places=5)
        notes_text = " ".join(m for _, _, m in sig.notes).lower()
        self.assertIn("spread", notes_text)
        self.assertIn("falloff", notes_text)


# ---------------------------------------------------------------------------
# 8. aiRoundCorners
# ---------------------------------------------------------------------------

class AiRoundCornersTests(unittest.TestCase):
    def test_round_corners_bevel_wired_into_standard_surface(self):
        cmds = _EnumGraph(
            nodes={"RC": "aiRoundCorners", "Mat": "aiStandardSurface"},
            attrs={"RC.samples": 8, "RC.radius": 0.05, "RC.traceSet": "edges", "Mat.transmission": 0.0},
            wires={"Mat.normalCamera": "RC.outValue"},
        )
        mat = cycles_materials.read_material(cmds, "Mat", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsNotNone(mat)
        self.assertIsNotNone(mat.normal_map)
        self.assertEqual(mat.normal_map.signal.node.id, "cycles:bevel")
        self.assertEqual(mat.normal_map.signal.kind, "vector")
        bevel_in = dict(mat.normal_map.signal.node.inputs)
        self.assertEqual(bevel_in["samples"], 8)
        self.assertEqual(bevel_in["radius"], 0.05)
        self.assertTrue(any("traceset" in w.lower() for w in mat.warnings))

        # Authored network connects cycles:bevel directly to principled_bsdf.normal (no normal_map wrapper).
        stage, _, _ = _author(mat, "BevelSG")
        principled = stage.shaders["/Materials/BevelSG/CyclesPrincipled"]
        src_shader = principled.inputs["normal"]._source.shader
        self.assertEqual(src_shader.id, "cycles:bevel")
        self.assertEqual(principled.inputs["normal"]._source.name, "bevel")


# ---------------------------------------------------------------------------
# 9. aiCurvature
# ---------------------------------------------------------------------------

class AiCurvatureTests(unittest.TestCase):
    def test_curvature_convex_concave_both_and_warning(self):
        for mode, expected_ao in (("convex", 0.6), ("concave", 0.3), ("both", 0.6)):
            cmds = _EnumGraph(
                nodes={"C": "aiCurvature"},
                attrs={"C.output": mode, "C.radius": 0.2, "C.multiply": 1.0, "C.bias": 0.5, "C.threshold": 0.0},
            )
            sig = graph.Translator(cmds, _stub_resolver()).translate("C.outColor", is_data=False)
            self.assertIsNotNone(sig)
            self.assertTrue(any("approximated" in m.lower() for _, _, m in sig.notes))
            got = _eval_arnold(sig, ao_val=0.7, ao_inside=0.4)
            # convex = 1 - ao_inside = 0.6; concave = 1 - ao_val = 0.3; both = max(0.6, 0.3) = 0.6
            self.assertAlmostEqual(got[0], expected_ao, places=5)


# ---------------------------------------------------------------------------
# 10. aiWireframe
# ---------------------------------------------------------------------------

class AiWireframeTests(unittest.TestCase):
    def test_wireframe_node_and_edge_type_warning(self):
        cmds = _EnumGraph(
            nodes={"W": "aiWireframe"},
            attrs={
                "W.lineWidth": 2.0,
                "W.rasterSpace": True,
                "W.fillColor": (0.8, 0.8, 0.8),
                "W.lineColor": (0.1, 0.2, 0.3),
                "W.edgeType": "polygons",
            },
        )
        sig = graph.Translator(cmds, _stub_resolver()).translate("W.outColor", is_data=False)
        self.assertIsNotNone(sig)
        wf_nodes = [n for n in _walk_graph(sig) if n.id == "cycles:wireframe"]
        self.assertEqual(len(wf_nodes), 1)
        self.assertEqual(dict(wf_nodes[0].inputs)["size"], 2.0)
        self.assertTrue(dict(wf_nodes[0].inputs)["use_pixel_size"])
        for a, b in zip(_eval_arnold(sig, wf_val=0.0), (0.8, 0.8, 0.8)):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(_eval_arnold(sig, wf_val=1.0), (0.1, 0.2, 0.3)):
            self.assertAlmostEqual(a, b, places=5)
        self.assertTrue(any("edgetype" in m.lower() for _, _, m in sig.notes))


# ---------------------------------------------------------------------------
# 11. aiLayerShader
# ---------------------------------------------------------------------------

class AiLayerShaderTests(unittest.TestCase):
    def test_layer_shader_three_layers_and_disabled_slot_and_textured_mix(self):
        cmds = _EnumGraph(
            nodes={
                "S1": "aiStandardSurface",
                "S2": "aiStandardSurface",
                "S3": "aiStandardSurface",
                "S4": "aiStandardSurface",
                "Mask": "aiFacingRatio",
                "LS": "aiLayerShader",
            },
            attrs={
                "S1.base": 1.0, "S1.baseColor": (1.0, 0.0, 0.0), "S1.transmission": 0.0,
                "S2.base": 1.0, "S2.baseColor": (0.0, 1.0, 0.0), "S2.transmission": 0.0,
                "S3.base": 1.0, "S3.baseColor": (0.0, 0.0, 1.0), "S3.transmission": 0.0,
                "S4.base": 1.0, "S4.baseColor": (1.0, 1.0, 0.0), "S4.transmission": 0.0,
                "LS.enable1": True, "LS.mix1": 1.0,
                "LS.enable2": False, "LS.mix2": 0.5,  # disabled!
                "LS.enable3": True, "LS.mix3": 0.4,
                "LS.enable4": True, "LS.mix4": 1.0,   # driven by Mask
            },
            wires={
                "LS.input1": "S1.outColor",
                "LS.input2": "S2.outColor",
                "LS.input3": "S3.outColor",
                "LS.input4": "S4.outColor",
                "LS.mix4": "Mask.outValue",
            },
        )
        mat = cycles_materials.read_material(cmds, "LS", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsNotNone(mat)
        self.assertIsInstance(mat.closure_graph, cycles_materials.LayerShaderClosure)
        # Only 3 enabled layers (S1, S3, S4)
        self.assertEqual(len(mat.closure_graph.layers), 3)
        stage, prim, _ = _author(mat, "LayerSG")
        mixes = [s for s in stage.shaders.values() if s.id == "cycles:mix_closure"]
        self.assertEqual(len(mixes), 2)
        principleds = [s for s in stage.shaders.values() if s.id == "cycles:principled_bsdf"]
        self.assertEqual(len(principleds), 3)
        self.assertEqual(prim.surface_outputs["cycles"]._source.name, "Closure")
        # Layer 4's mix uses cycles:layer_weight from aiFacingRatio
        self.assertTrue(any(s.id == "cycles:layer_weight" for s in stage.shaders.values()))

    def test_layer_shader_mix_above_one_warns_and_clamps(self):
        cmds = _EnumGraph(
            nodes={"S1": "aiStandardSurface", "S2": "aiStandardSurface", "LS": "aiLayerShader"},
            attrs={"LS.enable1": True, "LS.mix1": 1.0, "LS.enable2": True, "LS.mix2": 2.0},
            wires={"LS.input1": "S1.outColor", "LS.input2": "S2.outColor"},
        )
        mat = cycles_materials.read_material(cmds, "LS", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertEqual(mat.closure_graph.layers[1].mix, 1.0)
        self.assertTrue(any("clamps mix" in w.lower() for w in mat.warnings))


# ---------------------------------------------------------------------------
# 12. aiCarPaint
# ---------------------------------------------------------------------------

class AiCarPaintTests(unittest.TestCase):
    def test_car_paint_principled_coat_and_voronoi_flakes_with_warning(self):
        cmds = _EnumGraph(
            nodes={"CP": "aiCarPaint"},
            attrs={
                "CP.base": 0.8,
                "CP.baseColor": (0.1, 0.2, 0.8),
                "CP.specular": 1.0,
                "CP.specularRoughness": 0.1,
                "CP.coat": 1.0,
                "CP.coatRoughness": 0.02,
                "CP.coatIOR": 1.6,
                "CP.flakeDensity": 0.35,
                "CP.flakeScale": 0.01,
                "CP.flakeColor": (0.9, 0.95, 1.0),
                "CP.flakeRoughness": 0.25,
                "CP.flakeNormalRandomize": 0.4,
            },
        )
        mat = cycles_materials.read_material(cmds, "CP", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsNotNone(mat)
        self.assertTrue(any("approximated" in w.lower() for w in mat.warnings))
        self.assertAlmostEqual(mat.params["specular_ior_level"], 1.0, places=5)
        self.assertAlmostEqual(mat.params["coat_weight"], 1.0, places=5)
        self.assertAlmostEqual(mat.params["coat_ior"], 1.6, places=5)
        self.assertIn("metallic", mat.textures)
        self.assertIsNotNone(mat.normal_map)

        stage, _, _ = _author(mat, "CarPaintSG")
        self.assertTrue(any(s.id == "cycles:voronoi_texture" for s in stage.shaders.values()))
        principled = stage.shaders["/Materials/CarPaintSG/CyclesPrincipled"]
        self.assertEqual(principled.id, "cycles:principled_bsdf")
        self.assertIsNotNone(principled.inputs["metallic"]._source)
        self.assertIsNotNone(principled.inputs["normal"]._source)


# ---------------------------------------------------------------------------
# 13. aiToon
# ---------------------------------------------------------------------------

class AiToonTests(unittest.TestCase):
    def test_toon_warns_not_supported_and_falls_back(self):
        cmds = _EnumGraph(
            nodes={"T": "aiToon"},
            attrs={"T.base": 0.9, "T.baseColor": (0.2, 0.7, 0.3), "T.specular": 0.5},
        )
        mat = cycles_materials.read_material(cmds, "T", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsNotNone(mat)
        self.assertTrue(any("not supported" in w.lower() for w in mat.warnings))
        self.assertAlmostEqual(mat.params["base_color"][1], 0.63, places=5)


# ---------------------------------------------------------------------------
# 14. aiShadowMatte, aiMatte, aiClipGeo & object flags
# ---------------------------------------------------------------------------

class AiMatteShadowClipTests(unittest.TestCase):
    def test_shadow_matte_surface_and_warnings(self):
        cmds = _EnumGraph(
            nodes={"SM": "aiShadowMatte"},
            attrs={
                "SM.diffuseColor": (0.8, 0.8, 0.8),
                "SM.diffuseIntensity": 0.5,
                "SM.shadowOpacity": 0.6,
                "SM.backlighting": 0.2,
            },
        )
        mat = cycles_materials.read_material(cmds, "SM", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsNotNone(mat)
        self.assertAlmostEqual(mat.params["base_color"][0], 0.4, places=5)
        joined = " ".join(mat.warnings).lower()
        self.assertIn("shadowopacity", joined)
        self.assertIn("backlighting", joined)
        # maya_scene recognizes aiShadowMatte for cycles:is_shadow_catcher
        self.assertTrue(_call_maya_scene(cmds, "is_shadow_catcher_shader", "SM"))

    def test_matte_plain_and_passthrough_and_holdout_flag(self):
        # Plain opaque aiMatte -> cycles:holdout + is_holdout_shader == True
        cmds = _EnumGraph(
            nodes={"M": "aiMatte"},
            attrs={"M.color": (0.0, 0.0, 0.0), "M.opacity": (1.0, 1.0, 1.0)},
        )
        mat = cycles_materials.read_material(cmds, "M", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsInstance(mat.closure_graph, cycles_materials.MatteClosure)
        stage, prim, _ = _author(mat, "MatteSG")
        self.assertEqual(stage.shaders["/Materials/MatteSG/CyclesHoldout"].id, "cycles:holdout")
        self.assertEqual(prim.surface_outputs["cycles"]._source.name, "Holdout")
        self.assertTrue(_call_maya_scene(cmds, "is_holdout_shader", "M"))

        # aiMatte with passthrough + non-black color -> LightPath.is_camera_ray mix + warning + is_holdout_shader False
        cmds2 = _EnumGraph(
            nodes={"M": "aiMatte", "Base": "aiStandardSurface"},
            attrs={"M.color": (0.5, 0.0, 0.0), "M.opacity": (1.0, 1.0, 1.0), "Base.baseColor": (0.2, 0.8, 0.2)},
            wires={"M.passthrough": "Base.outColor"},
        )
        mat2 = cycles_materials.read_material(cmds2, "M", translator=graph.Translator(cmds2, _stub_resolver()))
        self.assertTrue(any("non-black" in w.lower() for w in mat2.warnings))
        stage2, _, _ = _author(mat2, "MattePassSG")
        self.assertTrue(any(s.id == "cycles:light_path" for s in stage2.shaders.values()))
        self.assertTrue(any(s.id == "cycles:holdout" for s in stage2.shaders.values()))
        self.assertTrue(any(s.id == "cycles:principled_bsdf" for s in stage2.shaders.values()))
        self.assertFalse(_call_maya_scene(cmds2, "is_holdout_shader", "M"))

    def test_clip_geo_warns_not_supported_and_authors_transparent(self):
        cmds = _EnumGraph(nodes={"CG": "aiClipGeo"}, attrs={})
        mat = cycles_materials.read_material(cmds, "CG", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertIsInstance(mat.closure_graph, cycles_materials.TransparentClosure)
        self.assertTrue(any("not supported" in w.lower() for w in mat.warnings))
        stage, prim, _ = _author(mat, "ClipGeoSG")
        self.assertEqual(stage.shaders["/Materials/ClipGeoSG/CyclesClipTransparent"].id, "cycles:transparent_bsdf")
        self.assertEqual(prim.surface_outputs["cycles"]._source.name, "BSDF")

    def test_direct_utility_surface_assignment_unlit(self):
        cmds = _EnumGraph(
            nodes={"W": "aiWireframe"},
            attrs={"W.lineWidth": 1.5, "W.fillColor": (1.0, 1.0, 1.0), "W.lineColor": (0.0, 0.0, 0.0)},
        )
        mat = cycles_materials.read_material(cmds, "W", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertTrue(mat.unlit)
        stage, prim, _ = _author(mat, "WireSG")
        self.assertEqual(stage.shaders["/Materials/WireSG/CyclesEmission"].id, "cycles:emission")
        self.assertTrue(any(s.id == "cycles:wireframe" for s in stage.shaders.values()))
        self.assertEqual(prim.surface_outputs["cycles"]._source.name, "Emission")

    def test_layer_rgba_direct_surface_assignment(self):
        cmds = _EnumGraph(
            nodes={"LR": "aiLayerRgba"},
            attrs={
                "LR.enable1": True, "LR.input1": (0.2, 0.4, 0.6), "LR.mix1": 0.5, "LR.operation1": 0,
                "LR.enable2": True, "LR.input2": (0.8, 0.2, 0.0), "LR.mix2": 1.0, "LR.operation2": 0,
            },
            enums={"LR.operation1": "over:plus:minus:multiply", "LR.operation2": "over:plus:minus:multiply"},
        )
        mat = cycles_materials.read_material(cmds, "LR", translator=graph.Translator(cmds, _stub_resolver()))
        self.assertTrue(mat.unlit)
        self.assertIn("color", mat.textures)
        got = _eval_arnold(mat.textures["color"].signal)
        self.assertAlmostEqual(got[0], 0.5, places=5)
        self.assertAlmostEqual(got[1], 0.3, places=5)
        self.assertAlmostEqual(got[2], 0.3, places=5)

    def test_nested_two_sided_inside_layer_shader(self):
        cmds = _EnumGraph(
            nodes={
                "Front": "aiStandardSurface",
                "Back": "aiStandardSurface",
                "TS": "aiTwoSided",
                "Coat": "aiCarPaint",
                "LS": "aiLayerShader",
            },
            attrs={
                "Front.base": 1.0, "Front.baseColor": (0.8, 0.2, 0.1),
                "Front.transmission": 0.0, "Front.subsurface": 0.0,
                "Back.base": 1.0, "Back.baseColor": (0.1, 0.2, 0.8),
                "Back.transmission": 0.0, "Back.subsurface": 0.0,
                "Coat.flakeDensity": 0.0,
                "LS.enable1": True, "LS.mix1": 1.0,
                "LS.enable2": True, "LS.mix2": 0.3,
            },
            wires={
                "TS.front": "Front.outColor",
                "TS.back": "Back.outColor",
                "LS.input1": "TS.outColor",
                "LS.input2": "Coat.outColor",
            },
        )
        mat = cycles_materials.read_material(cmds, "LS", translator=graph.Translator(cmds, _stub_resolver()))
        # Child warning from aiCarPaint bubbles up to the root material.
        self.assertTrue(any("aicarPaint".lower() in w.lower() for w in mat.warnings))
        stage, prim, _ = _author(mat, "NestedSG")
        self.assertEqual(prim.surface_outputs["cycles"]._source.name, "Closure")
        self.assertEqual(sum(1 for s in stage.shaders.values() if s.id == "cycles:mix_closure"), 2)
        self.assertEqual(sum(1 for s in stage.shaders.values() if s.id == "cycles:principled_bsdf"), 3)
        self.assertEqual(sum(1 for s in stage.shaders.values() if s.id == "cycles:geometry"), 1)

    def test_author_object_flags_holdout_from_ai_matte_shader(self):
        fake_pxr = _fake_pxr()
        mesh_prim = _FakePrim("/pCube1/pCubeShape1", "Mesh")
        stage = _FakeStage(mesh_prim)
        cmds = _EnumGraph(
            nodes={"|pCube1": "transform", "|pCube1|pCubeShape1": "mesh", "Matte": "aiMatte"},
            attrs={"Matte.color": (0.0, 0.0, 0.0), "Matte.opacity": (1.0, 1.0, 1.0)},
        )
        cmds.ls = lambda *a, **kw: ["|pCube1|pCubeShape1"] if kw.get("type") == "mesh" else []
        holdout_from_matte = _call_maya_scene(cmds, "is_holdout_shader", "Matte")
        self.assertTrue(holdout_from_matte)
        fake_maya_scene = types.SimpleNamespace(
            is_mesh_light=lambda s, t: False,
            is_shadow_catcher_shader=lambda s: False,
            is_holdout=lambda s, t: False,
            is_holdout_shader=lambda s: holdout_from_matte if s == "Matte" else False,
            render_stats=lambda s: {"primaryVisibility": 1.0, "castsShadows": 1.0,
                                    "visibleInReflections": 1.0, "visibleInRefractions": 1.0},
        )
        with mock.patch.dict(sys.modules, {
            "pxr": fake_pxr,
            "pxr.Sdf": fake_pxr.Sdf,
            "pxr.UsdGeom": fake_pxr.UsdGeom,
            "maya_scene": fake_maya_scene,
        }):
            with mock.patch.object(cycles_render, "_usd_path_of", lambda _c, p: p.replace("|", "/")), \
                 mock.patch.object(cycles_render, "_face_shaders", lambda _s: ["Matte"]):
                count, warnings = cycles_render._author_object_flags(cmds, stage)
        self.assertEqual(count, 1)
        self.assertEqual(warnings, [])
        self.assertEqual(mesh_prim.primvars[cycles_render.HOLDOUT_PRIMVAR][2], True)


class AiImageAndRampEdgeTests(unittest.TestCase):
    def test_image_sflip_tflip_swap_st(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "uv.exr"
            tex.write_bytes(b"exr")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage"},
                attrs={"Img.filename": str(tex), "Img.sflip": True, "Img.tflip": True, "Img.swapSt": True},
            )
            sig = graph.Translator(cmds, _stub_resolver()).translate("Img.outColor", is_data=False)
            got = _eval_arnold(sig, uv=(0.2, 0.7))
            # swapSt -> (0.7, 0.2), then sflip/tflip -> (1 - 0.7, 1 - 0.2) = (0.3, 0.8)
            self.assertAlmostEqual(got[0], 0.3, places=5)
            self.assertAlmostEqual(got[1], 0.8, places=5)

    def test_image_split_path_offset_swap_flip_scale_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            tex = Path(tmp) / "uv.exr"
            tex.write_bytes(b"exr")
            cmds = _EnumGraph(
                nodes={"Img": "aiImage"},
                attrs={
                    "Img.filename": str(tex),
                    "Img.soffset": 0.1,
                    "Img.toffset": 0.2,
                    "Img.swapSt": True,
                    "Img.sflip": True,
                    "Img.sscale": 2.0,
                    "Img.tscale": 3.0,
                },
            )
            sig = graph.Translator(cmds, _stub_resolver()).translate("Img.outColor", is_data=False)
            # (0.2, 0.3) + (0.1, 0.2) = (0.3, 0.5) -> swap (0.5, 0.3) -> sflip (0.5, 0.3) -> scale (1.0, 0.9)
            got = _eval_arnold(sig, uv=(0.2, 0.3))
            self.assertAlmostEqual(got[0], 1.0, places=5)
            self.assertAlmostEqual(got[1], 0.9, places=5)

    def test_ramp_offset_and_wrap_modes(self):
        for wrap, u_in, expected in (
            ("clamp", 0.9, 1.0),
            ("periodic", 0.9, 0.2),
            ("mirror", 0.9, 0.8),
            ("black", 0.9, 0.0),
        ):
            cmds = _EnumGraph(
                nodes={"R": "aiRampFloat"},
                attrs={
                    "R.type": "u",
                    "R.offset": 0.3,
                    "R.wrap": wrap,
                    "R.ramp": [0, 1],
                    "R.ramp[0].ramp_Position": 0.0, "R.ramp[0].ramp_FloatValue": 0.0, "R.ramp[0].ramp_Interp": 1,
                    "R.ramp[1].ramp_Position": 1.0, "R.ramp[1].ramp_FloatValue": 1.0, "R.ramp[1].ramp_Interp": 1,
                },
            )
            sig = graph.Translator(cmds, _stub_resolver()).translate("R.outValue", is_data=True)
            self.assertAlmostEqual(_eval_arnold(sig, uv=(u_in, 0.0)), expected, places=5, msg=f"wrap={wrap}")

    def test_round_corners_chained_into_ai_bump2d(self):
        cmds = _EnumGraph(
            nodes={"RC": "aiRoundCorners", "B": "aiBump2d", "F": "aiFacingRatio"},
            attrs={"RC.samples": 6, "RC.radius": 0.04, "B.bumpHeight": 0.5},
            wires={"B.normal": "RC.outValue", "B.bumpMap": "F.outValue"},
        )
        sig = graph.Translator(cmds, _stub_resolver()).translate("B.outValue", is_data=True)
        self.assertIsNotNone(sig)
        self.assertEqual(sig.node.id, "cycles:bump")
        self.assertTrue(any(n.id == "cycles:bevel" for n in _walk_graph(sig)))


if __name__ == "__main__":
    unittest.main()
