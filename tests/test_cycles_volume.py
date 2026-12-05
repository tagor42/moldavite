"""Pure-Python unit tests for MtoA aiVolume + aiStandardVolume translation to USD Volume /
OpenVDBAsset and Cycles' Principled Volume (no Maya or pxr required)."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))

import cycles_materials as cm  # noqa: E402
import cycles_render as cr  # noqa: E402
import silica_playblast as sp  # noqa: E402


# ---------------------------------------------------------------------------
# Minimal fakes for Maya cmds and pxr (Usd / UsdGeom / UsdShade / UsdVol / Sdf / Vt)
# ---------------------------------------------------------------------------


class FakeCmds:
    def __init__(self):
        self.nodes: dict[str, str] = {}
        self.attrs: dict[str, object] = {}
        self.edges: dict[str, str] = {}
        self.outgoing: dict[str, list[tuple[str, str]]] = {}
        self.parents: dict[tuple[str, str], str] = {}
        self.members: dict[str, list[str]] = {}
        self.current_frame: float = 1.0
        self.workspace_root: str = ""
        self.scene_name: str = ""

    def add(self, name: str, kind: str, **attrs) -> str:
        if kind == "aiStandardVolume":
            attrs = {**cm.AI_STANDARD_VOLUME_DEFAULTS, **attrs}
        elif kind == "aiStandardSurface":
            attrs = {
                "base": 1.0, "baseColor": (0.8, 0.8, 0.8), "diffuseRoughness": 0.0,
                "metalness": 0.0, "specular": 1.0, "specularColor": (1.0, 1.0, 1.0),
                "specularRoughness": 0.2, "specularIOR": 1.5, "specularAnisotropy": 0.0,
                "specularRotation": 0.0, "transmission": 0.0, "transmissionColor": (1.0, 1.0, 1.0),
                "subsurface": 0.0, "subsurfaceColor": (1.0, 1.0, 1.0),
                "subsurfaceRadius": (1.0, 1.0, 1.0), "subsurfaceScale": 1.0,
                "SubsurfaceAnisotropy": 0.0, "subsurfaceAnisotropy": 0.0,
                "coat": 0.0, "coatColor": (1.0, 1.0, 1.0), "coatRoughness": 0.1, "coatIOR": 1.5,
                "sheen": 0.0, "sheenColor": (1.0, 1.0, 1.0), "sheenRoughness": 0.3,
                "emission": 0.0, "emissionColor": (1.0, 1.0, 1.0),
                "thinFilmThickness": 0.0, "thinFilmIOR": 1.5,
                "opacity": (1.0, 1.0, 1.0), "thinWalled": False,
                **attrs,
            }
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
        return self.nodes.get(node, "unknown")

    def objectType(self, node: str, *, isAType: str | None = None):
        kind = self.nodes.get(node, "")
        if not isAType:
            return kind
        if isAType == "objectSet":
            return kind in ("objectSet", "shadingEngine")
        return kind == isAType

    def allNodeTypes(self) -> list[str]:
        return sorted(set(self.nodes.values()))

    def objExists(self, name: str) -> bool:
        return name in self.nodes or name in self.attrs or name in self.edges

    def attributeQuery(self, attr: str, *, node: str, exists=False, listParent=False, listDefault=False):
        if exists:
            return f"{node}.{attr}" in self.attrs or f"{node}.{attr}" in self.edges
        if listParent:
            p = self.parents.get((node, attr))
            return [p] if p else None
        if listDefault:
            return [0.0]
        return None

    def getAttr(self, plug: str):
        val = self.attrs[plug]
        return [val] if isinstance(val, tuple) else val

    def listConnections(self, target: str, *, source=True, destination=False, plugs=False,
                        connections=False, type=None, **kwargs):
        if connections and source and not destination:
            out = []
            for dst, src in self.edges.items():
                if dst.split(".", 1)[0] == target:
                    out.extend((dst, src))
            return out or None
        if source and not destination:
            out = []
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
            out = []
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

    def listRelatives(self, node: str, *, shapes=False, children=False, fullPath=False,
                      noIntermediate=False, type=None):
        prefix = f"{node}|"
        direct = [
            n for n in self.nodes
            if n.startswith(prefix) and "|" not in n[len(prefix):]
        ]
        if shapes:
            direct = [n for n in direct if self.nodes.get(n) != "transform"]
        if type:
            direct = [n for n in direct if self.nodes.get(n) == type]
        if noIntermediate:
            direct = [n for n in direct if not self.attrs.get(f"{n}.intermediateObject", False)]
        return direct or None

    def ls(self, *args, type=None, dag=False, shapes=False, long=False, allPaths=False,
           noIntermediate=False, defaultNodes=False, objectsOnly=False, recursive=False, **kwargs):
        if defaultNodes:
            return []
        if args and isinstance(args[0], str) and args[0].startswith("*."):
            attr = args[0][2:]
            found = [p.split(".", 1)[0] for p in self.attrs if p.endswith(f".{attr}")]
            return found
        if type is not None:
            kinds = {type} if isinstance(type, str) else set(type)
            return [n for n, k in self.nodes.items() if k in kinds]
        if dag and shapes:
            return [n for n, k in self.nodes.items() if n.startswith("|") and k != "transform"]
        if len(args) == 1 and isinstance(args[0], list):
            return list(args[0])
        return list(args)

    def sets(self, sg: str, *, query=False):
        return list(self.members.get(sg, ())) if query else None

    def listSets(self, *, type=1, object=None):
        return [sg for sg, mems in self.members.items() if object in mems]

    def currentTime(self, *, query=True):
        return self.current_frame

    def workspace(self, *, query=False, rootDirectory=False, fileRuleEntry=None, expandName=None):
        if query and rootDirectory:
            return self.workspace_root
        if fileRuleEntry:
            return "cache" if fileRuleEntry == "cache" else ""
        if expandName and self.workspace_root:
            return str(Path(self.workspace_root) / expandName)
        return ""

    def file(self, *, query=False, sceneName=False):
        return self.scene_name if (query and sceneName) else ""

    def pluginInfo(self, name: str, **_kwargs) -> bool:
        return False

    def colorManagementPrefs(self, *, query=False, renderingSpaceName=False):
        return "ACEScg" if renderingSpaceName else None


class FakeAssetPath:
    def __init__(self, path: str):
        self.path = str(path)
        self.resolvedPath = str(path)


class FakeAttr:
    def __init__(self, name: str, type_name: str = "float"):
        self.name = name
        self.type_name = type_name
        self.value = None
        self.source = None

    def Set(self, value, *_args) -> None:
        self.value = value

    def Get(self, *_args):
        return self.value

    def GetTypeName(self):
        return self.type_name

    def ConnectToSource(self, target) -> None:
        self.source = target

    def HasConnectedSource(self) -> bool:
        return self.source is not None

    def GetConnectedSource(self):
        return (self.source, "", None) if self.source is not None else None


class FakePrimvar(FakeAttr):
    def __init__(self, name: str, type_name: str, interp: str):
        super().__init__(f"primvars:{name}", type_name)
        self.interpolation = interp


class FakePath(str):
    @property
    def pathString(self) -> str:
        return str(self)

    def AppendChild(self, child: str) -> "FakePath":
        return FakePath(f"{self}/{child}")

    def GetPrim(self):
        return None


class FakePrim:
    def __init__(self, stage, path: str, type_name: str = ""):
        self.stage = stage
        self.path = FakePath(path)
        self.type_name = type_name
        self.attrs: dict[str, FakeAttr] = {}
        self.primvars: dict[str, FakePrimvar] = {}
        self.outputs: dict[str, FakeAttr] = {}
        self.field_rels: dict[str, FakePath] = {}
        self.bound_material = None

    def GetStage(self):
        return self.stage

    def GetPath(self) -> FakePath:
        return self.path

    def GetName(self) -> str:
        return self.path.rsplit("/", 1)[-1]

    def GetTypeName(self) -> str:
        return self.type_name

    def SetTypeName(self, type_name: str) -> None:
        self.type_name = type_name

    def IsA(self, cls) -> bool:
        names = getattr(cls, "_type_names", None)
        if names is not None:
            return self.type_name in names
        return self.type_name == getattr(cls, "_type_name", None)

    def GetAttributes(self):
        return list(self.attrs.values())

    def CreateAttribute(self, name: str, type_name="float", custom=False):
        return self.attrs.setdefault(name, FakeAttr(name, type_name))

    def HasAuthoredReferences(self) -> bool:
        return False

    def HasAuthoredPayloads(self) -> bool:
        return False

    def HasAPI(self, *_args) -> bool:
        return False


class FakeStage:
    def __init__(self):
        self.prims: dict[str, FakePrim] = {}

    def DefinePrim(self, path: str, type_name: str = "") -> FakePrim:
        prim = self.prims.get(str(path))
        if prim is None:
            prim = FakePrim(self, str(path), type_name)
            self.prims[str(path)] = prim
        elif type_name:
            prim.SetTypeName(type_name)
        return prim

    def GetPrimAtPath(self, path: str):
        return self.prims.get(str(path))

    def Traverse(self, *_args):
        return list(self.prims.values())


@contextmanager
def fake_maya(cmds: FakeCmds):
    import importlib.util

    maya = types.ModuleType("maya")
    maya.cmds = cmds
    maya_api = types.ModuleType("maya.api")
    maya_api.OpenMaya = types.ModuleType("maya.api.OpenMaya")
    spec = importlib.util.spec_from_file_location("cycles_textures", PROJECT / "maya_scripts" / "cycles_textures.py")
    resolver = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {
        "maya": maya, "maya.cmds": cmds, "maya.api": maya_api,
        "maya.api.OpenMaya": maya_api.OpenMaya, "cycles_textures": resolver,
    }):
        spec.loader.exec_module(resolver)
        yield resolver


@contextmanager
def fake_pxr():
    sdf = types.ModuleType("pxr.Sdf")
    sdf.AssetPath = FakeAssetPath
    sdf.Path = FakePath
    sdf.ValueTypeNames = types.SimpleNamespace(
        Float="float", Int="int", Bool="bool", String="string", Token="token", Asset="asset",
        Color3f="color3f", Float3="float3", Vector3f="vector3f", IntArray="int[]",
    )

    vt = types.ModuleType("pxr.Vt")
    vt.IntArray = lambda xs: list(xs)

    class _TimeCode:
        def __init__(self, val=None):
            self._val = val

        @classmethod
        def Default(cls):
            return cls(None)

        def IsDefault(self) -> bool:
            return self._val is None

        def GetValue(self) -> float:
            return float(self._val)

    usd = types.ModuleType("pxr.Usd")
    usd.TimeCode = _TimeCode
    usd.TraverseInstanceProxies = lambda: None
    usd.CollectionAPI = types.SimpleNamespace(Get=lambda *_: None)

    class _Scope:
        _type_name = "Scope"

        def __init__(self, prim):
            self._prim = prim

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "Scope"))

    class _Gprim:
        _type_names = {"Mesh", "BasisCurves", "Volume"}

    class _Mesh:
        _type_name = "Mesh"

        @classmethod
        def Define(cls, stage, path):
            return stage.DefinePrim(path, "Mesh")

    class _PrimvarsAPI:
        def __init__(self, prim):
            self._prim = prim

        def CreatePrimvar(self, name, type_name, interp):
            pv = FakePrimvar(name, type_name, interp)
            self._prim.primvars[name] = pv
            return pv

    usd_geom = types.ModuleType("pxr.UsdGeom")
    usd_geom.Scope = _Scope
    usd_geom.Gprim = _Gprim
    usd_geom.Mesh = _Mesh
    usd_geom.PrimvarsAPI = _PrimvarsAPI
    usd_geom.Tokens = types.SimpleNamespace(constant="constant", invisible="invisible")

    class _Shader:
        _type_name = "Shader"

        def __init__(self, prim):
            self._prim = prim

        def GetPrim(self):
            return self._prim

        def GetPath(self):
            return self._prim.GetPath()

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "Shader"))

        def CreateIdAttr(self, node_id):
            a = self._prim.CreateAttribute("info:id", "token")
            a.Set(node_id)
            return a

        def CreateInput(self, name, type_name):
            return self._prim.CreateAttribute(f"inputs:{name}", type_name)

        def CreateOutput(self, name, type_name):
            out = self._prim.outputs.setdefault(name, FakeAttr(f"outputs:{name}", type_name))
            out.owner = self._prim
            return out

    class _Material:
        _type_name = "Material"

        def __init__(self, prim):
            self._prim = prim

        def GetPrim(self):
            return self._prim

        def GetPath(self):
            return self._prim.GetPath()

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "Material"))

        def CreateSurfaceOutput(self, context=""):
            key = f"outputs:{context}:surface" if context else "outputs:surface"
            return self._prim.outputs.setdefault(key, FakeAttr(key, "token"))

        def GetSurfaceOutput(self, context=""):
            key = f"outputs:{context}:surface" if context else "outputs:surface"
            return self._prim.outputs.get(key)

        def CreateVolumeOutput(self, context=""):
            key = f"outputs:{context}:volume" if context else "outputs:volume"
            return self._prim.outputs.setdefault(key, FakeAttr(key, "token"))

        def GetVolumeOutput(self, context=""):
            key = f"outputs:{context}:volume" if context else "outputs:volume"
            return self._prim.outputs.get(key)

        def CreateDisplacementOutput(self, context=""):
            key = f"outputs:{context}:displacement" if context else "outputs:displacement"
            return self._prim.outputs.setdefault(key, FakeAttr(key, "token"))

    class _MaterialBindingAPI:
        def __init__(self, prim):
            self._prim = prim

        @classmethod
        def Apply(cls, prim):
            return cls(prim)

        def Bind(self, material):
            self._prim.bound_material = material if isinstance(material, _Material) else _Material(material.GetPrim())

        def GetMaterialBindSubsets(self):
            return []

        def ComputeBoundMaterial(self):
            return self._prim.bound_material, None

    usd_shade = types.ModuleType("pxr.UsdShade")
    usd_shade.Shader = _Shader
    usd_shade.Material = _Material
    usd_shade.MaterialBindingAPI = _MaterialBindingAPI

    class _Volume:
        _type_name = "Volume"

        def __init__(self, prim):
            self._prim = prim

        def __bool__(self):
            return self._prim is not None and self._prim.GetTypeName() == "Volume"

        def GetPrim(self):
            return self._prim

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "Volume"))

        def CreateFieldRelationship(self, name, path):
            self._prim.field_rels[str(name)] = FakePath(path)

        def GetFieldPaths(self):
            return dict(self._prim.field_rels)

    class _OpenVDBAsset:
        _type_name = "OpenVDBAsset"

        def __init__(self, prim):
            self._prim = prim

        def __bool__(self):
            return self._prim is not None and self._prim.GetTypeName() == "OpenVDBAsset"

        def GetPrim(self):
            return self._prim

        @classmethod
        def Define(cls, stage, path):
            return cls(stage.DefinePrim(path, "OpenVDBAsset"))

        def CreateFilePathAttr(self, value=None):
            a = self._prim.CreateAttribute("filePath", sdf.ValueTypeNames.Asset)
            if value is not None:
                a.Set(value)
            return a

        def GetFilePathAttr(self):
            return self._prim.attrs.get("filePath", FakeAttr("filePath", sdf.ValueTypeNames.Asset))

        def CreateFieldNameAttr(self, value=None):
            a = self._prim.CreateAttribute("fieldName", "token")
            if value is not None:
                a.Set(value)
            return a

        def GetFieldNameAttr(self):
            return self._prim.attrs.get("fieldName", FakeAttr("fieldName", "token"))

    usd_vol = types.ModuleType("pxr.UsdVol")
    usd_vol.Volume = _Volume
    usd_vol.OpenVDBAsset = _OpenVDBAsset

    usd_lux = types.ModuleType("pxr.UsdLux")
    usd_lux.LightAPI = lambda prim: None

    pxr_pkg = types.ModuleType("pxr")
    pxr_pkg.Sdf = sdf
    pxr_pkg.Vt = vt
    pxr_pkg.Usd = usd
    pxr_pkg.UsdGeom = usd_geom
    pxr_pkg.UsdShade = usd_shade
    pxr_pkg.UsdVol = usd_vol
    pxr_pkg.UsdLux = usd_lux

    saved = {k: sys.modules.get(k) for k in (
        "pxr", "pxr.Sdf", "pxr.Vt", "pxr.Usd", "pxr.UsdGeom", "pxr.UsdShade", "pxr.UsdVol", "pxr.UsdLux",
    )}
    sys.modules.update({
        "pxr": pxr_pkg, "pxr.Sdf": sdf, "pxr.Vt": vt, "pxr.Usd": usd,
        "pxr.UsdGeom": usd_geom, "pxr.UsdShade": usd_shade, "pxr.UsdVol": usd_vol, "pxr.UsdLux": usd_lux,
    })
    try:
        yield pxr_pkg
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


# ---------------------------------------------------------------------------
# 1. aiStandardVolume -> Principled Volume parameter mapping
# ---------------------------------------------------------------------------


def _cycles_coefficients(params: dict) -> tuple[tuple[float, ...], tuple[float, ...]]:
    d = float(params["density"])
    color = tuple(params["color"])
    abs_color = tuple(params["absorption_color"])
    sigma_s = tuple(d * c for c in color)
    sigma_a = tuple(d * max(1.0 - c, 0.0) * max(1.0 - math.sqrt(max(a, 0.0)), 0.0)
                    for c, a in zip(color, abs_color))
    return sigma_s, sigma_a


class TestStandardVolumeMapping(unittest.TestCase):
    def _map(self, **overrides) -> cm.VolumeInput:
        values = {**cm.AI_STANDARD_VOLUME_DEFAULTS, **overrides}
        return cm.standard_volume_to_principled(values.__getitem__)

    def test_defaults_match_arnold_standard_volume(self):
        vol = self._map()
        p = vol.params
        self.assertEqual(p["density_attribute"], "density")
        self.assertEqual(p["color_attribute"], "")
        self.assertEqual(p["temperature_attribute"], "")
        self.assertAlmostEqual(p["density"], 1.0, places=6)
        self.assertEqual(p["color"], (0.5, 0.5, 0.5))
        self.assertEqual(p["absorption_color"], (0.0, 0.0, 0.0))
        self.assertAlmostEqual(p["anisotropy"], 0.0, places=6)
        self.assertEqual(vol.emission_mode, "blackbody")
        self.assertEqual(vol.temperature_channel, "temperature")
        self.assertAlmostEqual(vol.temperature_scale, 5000.0, places=5)
        self.assertAlmostEqual(p["blackbody_intensity"], 1.0, places=6)
        self.assertEqual(p["blackbody_tint"], (1.0, 1.0, 1.0))
        self.assertEqual(vol.interpolation, "linear")

    def test_beer_lambert_colored_absorption_reproduces_exact_sigma(self):
        cases = [
            {"density": 1.2, "scatter": 0.6, "scatterColor": (0.9, 0.7, 0.4),
             "transparent": (0.8, 0.4, 0.1), "transparentDepth": 0.5, "transparentWeight": 1.0},
            {"density": 2.5, "scatter": 1.0, "scatterColor": (0.2, 0.5, 0.8),
             "transparent": (math.exp(-1.0),) * 3, "transparentDepth": 2.0, "transparentWeight": 0.75},
            {"density": 0.8, "scatter": 0.0, "scatterColor": (1.0, 1.0, 1.0),
             "transparent": (0.9, 0.5, 0.25), "transparentDepth": 1.0, "transparentWeight": 1.0},
            {"density": 1.5, "scatter": 1.0, "scatterColor": (1.0, 1.0, 1.0),
             "transparent": (0.5, 0.5, 0.5), "transparentDepth": 1.0, "transparentWeight": 1.0},
        ]
        for cfg in cases:
            with self.subTest(cfg=cfg):
                vol = self._map(**cfg)
                tau = [(-math.log(t) / cfg["transparentDepth"]) * cfg["transparentWeight"]
                       for t in cfg["transparent"]]
                expected_s = tuple(cfg["density"] * cfg["scatter"] * sc * t
                                   for sc, t in zip(cfg["scatterColor"], tau))
                expected_a = tuple(cfg["density"] * max(0.0, (1.0 - cfg["scatter"] * sc) * t)
                                   for sc, t in zip(cfg["scatterColor"], tau))
                got_s, got_a = _cycles_coefficients(vol.params)
                for gs, es in zip(got_s, expected_s):
                    self.assertAlmostEqual(gs, es, places=5)
                for ga, ea in zip(got_a, expected_a):
                    self.assertAlmostEqual(ga, ea, places=5)

    def test_anisotropy_clamping_and_channels(self):
        self.assertAlmostEqual(self._map(scatterAnisotropy=-1.5).params["anisotropy"], -0.99)
        self.assertAlmostEqual(self._map(scatterAnisotropy=1.2).params["anisotropy"], 0.99)
        self.assertAlmostEqual(self._map(scatterAnisotropy=0.45).params["anisotropy"], 0.45)

        vol = self._map(densityChannel="smoke", scatterColorChannel="Cd", interpolation="tricubic")
        self.assertEqual(vol.params["density_attribute"], "smoke")
        self.assertEqual(vol.params["color_attribute"], "Cd")
        self.assertEqual(vol.interpolation, "cubic")

    def test_emission_modes(self):
        none_vol = self._map(emissionMode=0, emission=2.0)
        self.assertEqual(none_vol.emission_mode, "none")
        self.assertEqual(none_vol.params["emission_strength"], 0.0)
        self.assertEqual(none_vol.params["blackbody_intensity"], 0.0)

        chan_vol = self._map(emissionMode="channel", emission=2.5,
                             emissionColor=(1.0, 0.4, 0.1), emissionChannel="heat")
        self.assertEqual(chan_vol.emission_mode, "channel")
        self.assertEqual(chan_vol.emission_channel, "heat")
        self.assertAlmostEqual(chan_vol.params["emission_strength"], 2.5)
        self.assertEqual(chan_vol.params["emission_color"], (1.0, 0.4, 0.1))
        self.assertEqual(chan_vol.params["blackbody_intensity"], 0.0)
        self.assertIn("heat", cm.volume_shader_channels(chan_vol))

        dens_vol = self._map(emissionMode=2, density=1.5, emission=3.0,
                             emissionColor=(0.2, 0.8, 1.0), densityChannel="fuel")
        self.assertEqual(dens_vol.emission_mode, "density")
        self.assertAlmostEqual(dens_vol.density_emission_scale, 4.5)
        self.assertIn("fuel", cm.volume_shader_channels(dens_vol))

        bb_vol = self._map(emissionMode=3, temperature=0.8, blackbodyKelvin=4000.0,
                           blackbodyIntensity=1.5, emission=2.0, emissionColor=(1.0, 0.9, 0.8),
                           temperatureChannel="temp")
        self.assertEqual(bb_vol.emission_mode, "blackbody")
        self.assertAlmostEqual(bb_vol.temperature_scale, 3200.0)
        self.assertAlmostEqual(bb_vol.params["blackbody_intensity"], 1.0)
        for got, exp in zip(bb_vol.params["blackbody_tint"], (3.0, 2.7, 2.4)):
            self.assertAlmostEqual(got, exp, places=6)
        self.assertEqual(bb_vol.temperature_channel, "temp")

    def test_unmapped_ai_standard_volume_warnings(self):
        cmds = FakeCmds()
        cmds.add("VolSG", "shadingEngine")
        cmds.add("SmokeVol", "aiStandardVolume",
                 interpolation=0,
                 emissionScaling=1,
                 blackbodyContrast=0.5,
                 scatterSecondaryAnisotropyMix=0.4,
                 scatterDiffusion=0.25,
                 transparentChannel="mask",
                 displacement=(0.1, 0.0, 0.0))
        cmds.wire("SmokeVol.outColor", "VolSG.volumeShader")
        cmds.add("|V", "transform")
        cmds.add("|V|VShape", "aiVolume")
        cmds.assign_sg("|V|VShape", "VolSG")

        with fake_maya(cmds):
            materials, warnings = cm.scene_materials(cmds)
        self.assertIn("VolSG", materials)
        mat = materials["VolSG"]
        self.assertFalse(mat.has_surface)
        self.assertIsNotNone(mat.volume)
        joined = "\n".join(warnings.get("VolSG", ()))
        for attr in (
            "SmokeVol.interpolation",
            "SmokeVol.emissionScaling",
            "SmokeVol.blackbodyContrast",
            "SmokeVol.scatterSecondaryAnisotropyMix",
            "SmokeVol.scatterDiffusion",
            "SmokeVol.transparentChannel",
            "SmokeVol.displacement",
        ):
            self.assertIn(attr, joined)

    def test_connected_unsupported_ai_standard_volume_controls_warn_once(self):
        cmds = FakeCmds()
        cmds.add("VolSG", "shadingEngine")
        cmds.add("SmokeVol", "aiStandardVolume")
        cmds.add("Driver", "floatConstant")
        cmds.wire("SmokeVol.outColor", "VolSG.volumeShader")
        for attr in (
            "emissionScaling",
            "blackbodyContrast",
            "scatterSecondaryAnisotropyMix",
            "scatterDiffusion",
            "displacement",
            "transparentChannel",
        ):
            cmds.wire("Driver.outFloat", f"SmokeVol.{attr}")
        cmds.add("|V", "transform")
        cmds.add("|V|VShape", "aiVolume")
        cmds.assign_sg("|V|VShape", "VolSG")

        with fake_maya(cmds):
            _, warnings = cm.scene_materials(cmds)
        sg_warnings = warnings.get("VolSG", [])
        self.assertEqual(len(sg_warnings), 6)
        joined = "\n".join(sg_warnings)
        for attr in (
            "SmokeVol.emissionScaling <- Driver.outFloat",
            "SmokeVol.blackbodyContrast <- Driver.outFloat",
            "SmokeVol.scatterSecondaryAnisotropyMix <- Driver.outFloat",
            "SmokeVol.scatterDiffusion <- Driver.outFloat",
            "SmokeVol.displacement <- Driver.outFloat",
            "SmokeVol.transparentChannel <- Driver.outFloat",
        ):
            self.assertIn(attr, joined)

    def test_default_ai_standard_volume_produces_no_warnings(self):
        cmds = FakeCmds()
        cmds.add("VolSG", "shadingEngine")
        cmds.add("SmokeVol", "aiStandardVolume")
        cmds.wire("SmokeVol.outColor", "VolSG.volumeShader")
        cmds.add("|V", "transform")
        cmds.add("|V|VShape", "aiVolume")
        cmds.assign_sg("|V|VShape", "VolSG")

        with fake_maya(cmds):
            _, warnings = cm.scene_materials(cmds)
        self.assertEqual(warnings, {})


# ---------------------------------------------------------------------------
# 2. VDB sequence / frame token expansion & path resolution
# ---------------------------------------------------------------------------


class TestVolumeFilenameAndSequence(unittest.TestCase):
    def test_token_expansion_patterns(self):
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.####.vdb", 24),
                         "/sim/smoke.0024.vdb")
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.###.vdb", 7),
                         "/sim/smoke.007.vdb")
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.<f>.vdb", 24),
                         "/sim/smoke.24.vdb")
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.<f4>.vdb", 24),
                         "/sim/smoke.0024.vdb")
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.<F5>.vdb", 12),
                         "/sim/smoke.00012.vdb")
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.%04d.vdb", 9),
                         "/sim/smoke.0009.vdb")
        self.assertEqual(cr.expand_volume_frame_tokens("/sim/smoke.####.vdb", -3),
                         "/sim/smoke.-0003.vdb")
        self.assertEqual(
            cr.expand_volume_frame_tokens("/sim/smoke.0001.vdb", 42, use_frame_extension=True),
            "/sim/smoke.0042.vdb",
        )
        self.assertEqual(
            cr.expand_volume_frame_tokens("/sim/smoke.1001.vdb", 9, use_frame_extension=True),
            "/sim/smoke.0009.vdb",
        )
        self.assertEqual(
            cr.expand_volume_frame_tokens("/sim/fire_50.vdb", 7, use_frame_extension=True),
            "/sim/fire_07.vdb",
        )
        self.assertEqual(
            cr.expand_volume_frame_tokens("/sim/smoke.1.vdb", 42, use_frame_extension=True),
            "/sim/smoke.42.vdb",
        )
        self.assertEqual(
            cr.expand_volume_frame_tokens("/sim/static_cloud.vdb", 42, use_frame_extension=False),
            "/sim/static_cloud.vdb",
        )

    def test_resolve_ai_volume_path_with_frame_offset_and_searchpath(self):
        with tempfile.TemporaryDirectory() as tmp:
            vdb_dir = Path(tmp) / "vdbs"
            vdb_dir.mkdir()
            f12 = vdb_dir / "plume.0012.vdb"
            f12.write_bytes(b"VDB")

            cmds = FakeCmds()
            cmds.current_frame = 10.0
            cmds.add("defaultArnoldRenderOptions", "aiOptions",
                     procedural_searchpath=str(vdb_dir), texture_searchpath="")
            cmds.add("|Plume", "transform")
            cmds.add("|Plume|PlumeShape", "aiVolume",
                     filename="plume.####.vdb",
                     useFrameExtension=True,
                     frame=10,
                     frameOffset=2)

            expanded, resolved = cr.resolve_ai_volume_path(cmds, "|Plume|PlumeShape")
            self.assertEqual(expanded, "plume.0012.vdb")
            self.assertEqual(resolved, str(f12.resolve()))

            # With useFrameExtension=False, explicit <f4> token still resolves against render frame + offset.
            cmds.attrs["|Plume|PlumeShape.useFrameExtension"] = False
            cmds.attrs["|Plume|PlumeShape.filename"] = "plume.<f4>.vdb"
            expanded2, resolved2 = cr.resolve_ai_volume_path(cmds, "|Plume|PlumeShape", frame=10.0)
            self.assertEqual(expanded2, "plume.0012.vdb")
            self.assertEqual(resolved2, str(f12.resolve()))

    def test_parse_ai_volume_grids(self):
        self.assertEqual(cr.parse_ai_volume_grids("density temperature"), ["density", "temperature"])
        self.assertEqual(cr.parse_ai_volume_grids("density, Cd, density"), ["density", "Cd"])
        self.assertEqual(cr.parse_ai_volume_grids("   ", ["density", "heat"]), ["density", "heat"])
        self.assertEqual(cr.parse_ai_volume_grids(""), ["density"])


# ---------------------------------------------------------------------------
# 3. USD Volume / OpenVDBAsset authoring, clay override, and non-volume invariance
# ---------------------------------------------------------------------------


class TestUsdVolumeAuthoring(unittest.TestCase):
    def test_velocity_color_set_point_mapping(self):
        values = [(2.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
        self.assertEqual(cr._velocity_vertex_values(values, "vertex", [], 3), values)
        self.assertEqual(cr._velocity_vertex_values([(2.0, 0.0, 0.0)], "constant", [], 3),
                         [(2.0, 0.0, 0.0)] * 3)
        self.assertIsNone(cr._velocity_vertex_values(values, "constant", [], 3))
        self.assertEqual(cr._velocity_vertex_values(values + values[:1], "faceVarying",
                                                    [0, 1, 2, 0], 3), values)
        self.assertIsNone(cr._velocity_vertex_values(values + [(3.0, 0.0, 0.0)],
                                                      "faceVarying", [0, 1, 2, 0], 3))

    def test_mesh_velocity_color_set_is_authored(self):
        with fake_pxr() as pxr:
            pxr.Gf = types.SimpleNamespace(Vec3f=lambda *v: tuple(v))
            pxr.Vt.Vec3fArray = list
            prim = FakeStage().DefinePrim("/Mesh", "Mesh")
            prim.attrs["points"] = FakeAttr("points")
            prim.attrs["points"].Set([(0, 0, 0), (1, 0, 0)])
            prim.attrs["indices"] = FakeAttr("indices")
            prim.attrs["indices"].Set([0, 1, 0])
            color = FakePrimvar("velocityPV", "color4f[]", "faceVarying")
            color.Set([(24, 0, 0, 1), (0, 24, 0, 1), (24, 0, 0, 1)])
            color.GetInterpolation = lambda: color.interpolation
            color.ComputeFlattened = lambda *_: color.Get()
            prim.primvars["velocityPV"] = color
            prim.attrs["velocities"] = FakeAttr("velocities")
            prim.attrs["velocities"].HasAuthoredValue = lambda: prim.attrs["velocities"].Get() is not None

            class Mesh:
                _type_name = "Mesh"

                def __init__(self, p):
                    self.p = p

                def GetVelocitiesAttr(self):
                    return self.p.attrs["velocities"]

                def GetPointsAttr(self):
                    return self.p.attrs["points"]

                def GetFaceVertexIndicesAttr(self):
                    return self.p.attrs["indices"]

                def CreateVelocitiesAttr(self):
                    return self.p.attrs["velocities"]

            pxr.UsdGeom.Mesh = Mesh
            pxr.UsdGeom.PrimvarsAPI.GetPrimvar = lambda self, name: self._prim.primvars.get(name)
            cmds = types.SimpleNamespace(ls=lambda **_: ["|Mesh|MeshShape"])
            with mock.patch.object(cr, "_stage_shape_prim", return_value=prim):
                self.assertEqual(cr._author_mesh_velocities(cmds, prim.stage, 24.0), [])
            self.assertEqual(prim.attrs["velocities"].Get(), [(24.0, 0.0, 0.0), (0.0, 24.0, 0.0)])

    def test_velocity_grids_and_frame_scale(self):
        with tempfile.TemporaryDirectory() as tmp, fake_pxr():
            vdb_path = Path(tmp) / "velocity_fog.vdb"
            vdb_path.write_bytes(b"VDB")
            for names, expected in (("vel", {"velocity": "vel"}),
                                    ("vel.x vel.y vel.z", {"velocity_x": "vel.x",
                                                            "velocity_y": "vel.y",
                                                            "velocity_z": "vel.z"})):
                cmds = FakeCmds()
                cmds.add("|Fog", "transform")
                cmds.add("|Fog|FogShape", "aiVolume", filename=str(vdb_path), grids="density",
                         velocityGrids=names, velocityScale=2.0, velocityFps=30.0)
                stage = FakeStage()
                stage.DefinePrim("/Fog", "Xform")
                with fake_maya(cmds):
                    self.assertEqual(cr.author_volume_shapes(cmds, stage, frame=1.0), [])
                prim = stage.GetPrimAtPath("/Fog")
                for rel, grid in expected.items():
                    field = stage.GetPrimAtPath(prim.field_rels[rel])
                    self.assertEqual(field.attrs["fieldName"].Get(), grid)
                self.assertEqual(prim.primvars[cr.VOLUME_VELOCITY_GRIDS_PRIMVAR].Get(), names)
                self.assertEqual(prim.primvars[cr.VOLUME_VELOCITY_FPS_PRIMVAR].Get(), 30.0)
                self.assertAlmostEqual(prim.primvars[cr.VOLUME_VELOCITY_SCALE_PRIMVAR].Get(), 2.0 / 30.0)

    def test_authors_usd_volume_fields_primvars_and_shader_network(self):
        with tempfile.TemporaryDirectory() as tmp, fake_pxr():
            vdb_path = Path(tmp) / "flame.vdb"
            vdb_path.write_bytes(b"VDB")

            cmds = FakeCmds()
            cmds.add("FlameSG", "shadingEngine")
            cmds.add("FlameShader", "aiStandardVolume",
                     density=0.8,
                     scatterColor=(0.4, 0.4, 0.4),
                     scatterAnisotropy=0.35,
                     emissionMode="blackbody",
                     temperature=1.0,
                     temperatureChannel="temperature",
                     blackbodyKelvin=3600.0,
                     blackbodyIntensity=1.2,
                     interpolation="tricubic")
            cmds.wire("FlameShader.outColor", "FlameSG.volumeShader")

            cmds.add("|Flame", "transform")
            cmds.add("|Flame|FlameShape", "aiVolume",
                     filename=str(vdb_path),
                     grids="density temperature",
                     stepSize=0.05,
                     stepScale=1.5,
                     volumePadding=0.12)
            cmds.assign_sg("|Flame|FlameShape", "FlameSG")

            stage = FakeStage()
            stage.DefinePrim("/Flame", "Xform")

            with fake_maya(cmds):
                materials, mat_warnings = cm.scene_materials(cmds)
                vol_warnings = cr.author_volume_shapes(
                    cmds, stage, materials=materials, material_warnings=mat_warnings, clay=False, frame=1.0,
                )
                networks = cm.author_networks(stage, materials)

            self.assertEqual(vol_warnings, [])
            self.assertEqual(mat_warnings, {})
            self.assertIn("FlameSG", networks)

            vol_prim = stage.GetPrimAtPath("/Flame")
            self.assertEqual(vol_prim.GetTypeName(), "Volume")
            self.assertAlmostEqual(vol_prim.primvars[cr.VOLUME_STEP_SIZE_PRIMVAR].Get(), 0.05)
            self.assertAlmostEqual(vol_prim.primvars[cr.VOLUME_STEP_SCALE_PRIMVAR].Get(), 1.5)
            self.assertAlmostEqual(vol_prim.primvars[cr.VOLUME_PADDING_PRIMVAR].Get(), 0.12)
            self.assertIs(vol_prim.primvars[cr.VOLUME_OBJECT_SPACE_PRIMVAR].Get(), False)
            self.assertEqual(set(vol_prim.field_rels.keys()), {"density", "temperature"})

            dens_field = stage.GetPrimAtPath(vol_prim.field_rels["density"])
            self.assertEqual(dens_field.GetTypeName(), "OpenVDBAsset")
            self.assertEqual(dens_field.attrs["fieldName"].Get(), "density")
            self.assertEqual(dens_field.attrs["filePath"].Get().path, str(vdb_path.resolve()))

            shader_prim = stage.GetPrimAtPath("/SilicaVolumeMaterials/FlameSG/CyclesPrincipledVolume")
            self.assertIsNotNone(shader_prim)
            self.assertEqual(shader_prim.attrs["info:id"].Get(), "cycles:principled_volume")
            self.assertEqual(shader_prim.attrs["inputs:silica:volume_interpolation"].Get(), "cubic")
            self.assertEqual(shader_prim.attrs["inputs:temperature_attribute"].Get(), "")
            self.assertIsNotNone(shader_prim.attrs["inputs:temperature"].source)

            temp_attr_prim = stage.GetPrimAtPath("/SilicaVolumeMaterials/FlameSG/VolumeTempAttr")
            self.assertEqual(temp_attr_prim.attrs["inputs:attribute"].Get(), "temperature")

            # Exported volume produces zero scene_warnings (both with stage and pre-export).
            with mock.patch.object(cr, "_visible_scene_paths", side_effect=list):
                self.assertEqual(cr.scene_warnings(cmds, stage=stage), [])
                self.assertEqual(cr.scene_warnings(cmds), [])
                cmds.attrs["|Flame|FlameShape.filename"] = "/nonexistent/missing_smoke.vdb"
                missing_warns = cr.scene_warnings(cmds)
                self.assertEqual(len(missing_warns), 1)
                self.assertIn("missing_smoke.vdb", missing_warns[0])

    def test_channel_emission_and_clay_override_preserve_volume(self):
        with tempfile.TemporaryDirectory() as tmp, fake_pxr():
            vdb_path = Path(tmp) / "colored_fog.vdb"
            vdb_path.write_bytes(b"VDB")

            cmds = FakeCmds()
            cmds.add("ColorSG", "shadingEngine")
            cmds.add("ColorVol", "aiStandardVolume",
                     scatterColorChannel="Cd",
                     emissionMode="channel",
                     emission=2.0,
                     emissionColor=(0.5, 1.0, 0.5),
                     emissionChannel="Cd")
            cmds.wire("ColorVol.outColor", "ColorSG.volumeShader")
            cmds.add("|Cloud", "transform")
            cmds.add("|Cloud|CloudShape", "aiVolume", filename=str(vdb_path), grids="density Cd")
            cmds.assign_sg("|Cloud|CloudShape", "ColorSG")

            stage = FakeStage()
            stage.DefinePrim("/Cloud", "Xform")
            stage.DefinePrim("/Box", "Mesh")

            with fake_maya(cmds):
                materials, mat_warnings = cm.scene_materials(cmds)
                cr.author_volume_shapes(cmds, stage, materials=materials, material_warnings=mat_warnings, clay=False)
                cm.author_networks(stage, materials)

            emit_attr = stage.GetPrimAtPath("/SilicaVolumeMaterials/ColorSG/VolumeEmitAttr")
            emit_tint = stage.GetPrimAtPath("/SilicaVolumeMaterials/ColorSG/VolumeEmitTint")
            self.assertIsNotNone(emit_attr)
            self.assertIsNotNone(emit_tint)
            self.assertEqual(emit_attr.attrs["inputs:attribute"].Get(), "Cd")

            # Clay override rebinds Mesh prims to SilicaClay while leaving Volume prims on their volume shader.
            clay_stage = FakeStage()
            clay_stage.DefinePrim("/Cloud", "Xform")
            clay_stage.DefinePrim("/Box", "Mesh")
            with fake_maya(cmds):
                clay_mats, _ = cm.scene_materials(cmds)
                cr.author_volume_shapes(cmds, clay_stage, materials=clay_mats, clay=True)
                cm.author_networks(clay_stage, clay_mats)
                rebound = cr._author_clay_override(clay_stage)
            self.assertEqual(rebound, 1)
            vol_mat = clay_stage.GetPrimAtPath("/Cloud").bound_material
            self.assertEqual(vol_mat.GetPrim().GetName(), "silica_volume_clay")
            self.assertIsNotNone(vol_mat.GetVolumeOutput("cycles"))
            self.assertTrue(vol_mat.GetVolumeOutput("cycles").HasConnectedSource())

    def test_scene_without_volumes_is_unchanged(self):
        with fake_pxr():
            cmds = FakeCmds()
            cmds.add("SurfSG", "shadingEngine")
            cmds.add("Surf", "aiStandardSurface")
            cmds.wire("Surf.outColor", "SurfSG.surfaceShader")
            cmds.add("|Cube", "transform")
            cmds.add("|Cube|CubeShape", "mesh")
            cmds.assign_sg("|Cube|CubeShape", "SurfSG")

            stage = FakeStage()
            stage.DefinePrim("/Cube", "Mesh")
            stage.DefinePrim("/Looks/SurfSG", "Material")

            with fake_maya(cmds):
                materials, warnings = cm.scene_materials(cmds)
                self.assertEqual(warnings, {})
                self.assertTrue(materials["SurfSG"].has_surface)
                self.assertIsNone(materials["SurfSG"].volume)

                vol_warnings = cr.author_volume_shapes(cmds, stage, materials=materials)
                self.assertEqual(vol_warnings, [])
                self.assertIsNone(stage.GetPrimAtPath("/SilicaVolumeMaterials"))

                cm.author_networks(stage, materials)
            mat_prim = stage.GetPrimAtPath("/Looks/SurfSG")
            self.assertIn("outputs:cycles:surface", mat_prim.outputs)
            self.assertNotIn("outputs:cycles:volume", mat_prim.outputs)

    def test_mesh_with_preview_surface_and_ai_standard_volume_keeps_surface_and_warns(self):
        with fake_pxr():
            cmds = FakeCmds()
            cmds.add("PreviewSG", "shadingEngine")
            cmds.add("PrevSurf", "usdPreviewSurface")
            cmds.add("MeshVol", "aiStandardVolume")
            cmds.wire("PrevSurf.outColor", "PreviewSG.surfaceShader")
            cmds.wire("MeshVol.outColor", "PreviewSG.volumeShader")
            cmds.add("|Cube", "transform")
            cmds.add("|Cube|CubeShape", "mesh")
            cmds.assign_sg("|Cube|CubeShape", "PreviewSG")

            stage = FakeStage()
            cube = stage.DefinePrim("/Cube", "Mesh")
            mat_prim = stage.DefinePrim("/Looks/PreviewSG", "Material")
            from pxr import UsdShade
            UsdShade.MaterialBindingAPI.Apply(cube).Bind(UsdShade.Material(mat_prim))

            with fake_maya(cmds):
                materials, _ = cm.scene_materials(cmds)
                self.assertNotIn("PreviewSG", materials)
                cr.author_volume_shapes(cmds, stage, materials=materials)
                cm.author_networks(stage, materials)

            self.assertNotIn("outputs:cycles:volume", mat_prim.outputs)
            self.assertNotIn("outputs:cycles:surface", mat_prim.outputs)

            with mock.patch.object(cr, "_visible_scene_paths", side_effect=list):
                pre_warnings = cr.scene_warnings(cmds)
                post_warnings = cr.scene_warnings(cmds, stage=stage)
            expected = (
                "volumeShader (1 shape, not rendered): Maya shadingEngine.volumeShader is connected on rendered "
                "non-volume geometry; Cycles renders the exported surface without the volume shader. "
                "Workaround: Assign aiStandardVolume to an aiVolume shape for volumetric rendering. "
                "Examples: |Cube|CubeShape (PreviewSG.volumeShader -> MeshVol.outColor)"
            )
            self.assertIn(expected, pre_warnings)
            self.assertIn(expected, post_warnings)

    def test_mesh_with_cycles_surface_and_ai_standard_volume_keeps_surface_only_and_warns(self):
        with fake_pxr():
            cmds = FakeCmds()
            cmds.add("SurfSG", "shadingEngine")
            cmds.add("Surf", "aiStandardSurface")
            cmds.add("MeshVol", "aiStandardVolume")
            cmds.wire("Surf.outColor", "SurfSG.surfaceShader")
            cmds.wire("MeshVol.outColor", "SurfSG.volumeShader")
            cmds.add("|Cube", "transform")
            cmds.add("|Cube|CubeShape", "mesh")
            cmds.assign_sg("|Cube|CubeShape", "SurfSG")

            stage = FakeStage()
            cube = stage.DefinePrim("/Cube", "Mesh")
            mat_prim = stage.DefinePrim("/Looks/SurfSG", "Material")
            from pxr import UsdShade
            UsdShade.MaterialBindingAPI.Apply(cube).Bind(UsdShade.Material(mat_prim))

            with fake_maya(cmds):
                materials, _ = cm.scene_materials(cmds)
                self.assertIn("SurfSG", materials)
                self.assertTrue(materials["SurfSG"].has_surface)
                self.assertIsNone(materials["SurfSG"].volume)
                cr.author_volume_shapes(cmds, stage, materials=materials)
                cm.author_networks(stage, materials)

            self.assertIn("outputs:cycles:surface", mat_prim.outputs)
            self.assertNotIn("outputs:cycles:volume", mat_prim.outputs)

            with mock.patch.object(cr, "_visible_scene_paths", side_effect=list):
                pre_warnings = cr.scene_warnings(cmds)
                post_warnings = cr.scene_warnings(cmds, stage=stage)
            expected = (
                "volumeShader (1 shape, not rendered): Maya shadingEngine.volumeShader is connected on rendered "
                "non-volume geometry; Cycles renders the exported surface without the volume shader. "
                "Workaround: Assign aiStandardVolume to an aiVolume shape for volumetric rendering. "
                "Examples: |Cube|CubeShape (SurfSG.volumeShader -> MeshVol.outColor)"
            )
            self.assertIn(expected, pre_warnings)
            self.assertIn(expected, post_warnings)

    def test_mixed_sg_with_mesh_and_ai_volume_splits_surface_and_volume(self):
        with tempfile.TemporaryDirectory() as tmp, fake_pxr():
            vdb_path = Path(tmp) / "cloud.vdb"
            vdb_path.write_bytes(b"VDB")

            for surf_kind in ("usdPreviewSurface", "aiStandardSurface"):
                with self.subTest(surface_shader=surf_kind):
                    cmds = FakeCmds()
                    cmds.add("MixedSG", "shadingEngine")
                    cmds.add("Surf", surf_kind)
                    cmds.add("VolShader", "aiStandardVolume", density=1.5, emissionMode=0)
                    cmds.wire("Surf.outColor", "MixedSG.surfaceShader")
                    cmds.wire("VolShader.outColor", "MixedSG.volumeShader")
                    cmds.add("|Cube", "transform")
                    cmds.add("|Cube|CubeShape", "mesh")
                    cmds.assign_sg("|Cube|CubeShape", "MixedSG")
                    cmds.add("|Cloud", "transform")
                    cmds.add("|Cloud|CloudShape", "aiVolume", filename=str(vdb_path), grids="density")
                    cmds.assign_sg("|Cloud|CloudShape", "MixedSG")

                    stage = FakeStage()
                    cube = stage.DefinePrim("/Cube", "Mesh")
                    mesh_mat = stage.DefinePrim("/Looks/MixedSG", "Material")
                    stage.DefinePrim("/Cloud", "Xform")
                    from pxr import UsdShade
                    UsdShade.MaterialBindingAPI.Apply(cube).Bind(UsdShade.Material(mesh_mat))

                    with fake_maya(cmds):
                        materials, mat_warnings = cm.scene_materials(cmds)
                        if surf_kind == "usdPreviewSurface":
                            self.assertNotIn("MixedSG", materials)
                        else:
                            self.assertTrue(materials["MixedSG"].has_surface)
                            self.assertIsNone(materials["MixedSG"].volume)
                        cr.author_volume_shapes(cmds, stage, materials=materials, material_warnings=mat_warnings)
                        cm.author_networks(stage, materials)

                    # Mesh keeps its surface without any Cycles volume output.
                    self.assertNotIn("outputs:cycles:volume", mesh_mat.outputs)
                    if surf_kind == "usdPreviewSurface":
                        self.assertNotIn("outputs:cycles:surface", mesh_mat.outputs)
                    else:
                        self.assertIn("outputs:cycles:surface", mesh_mat.outputs)

                    # aiVolume gets a dedicated volume-only Cycles material.
                    vol_prim = stage.GetPrimAtPath("/Cloud")
                    self.assertEqual(vol_prim.GetTypeName(), "Volume")
                    self.assertIsNotNone(vol_prim.bound_material)
                    vol_mat_prim = vol_prim.bound_material.GetPrim()
                    self.assertNotEqual(vol_mat_prim.GetPath(), mesh_mat.GetPath())
                    self.assertIn("outputs:cycles:volume", vol_mat_prim.outputs)
                    self.assertNotIn("outputs:cycles:surface", vol_mat_prim.outputs)

                    # scene_warnings warns for the mesh only, not for the aiVolume.
                    with mock.patch.object(cr, "_visible_scene_paths", side_effect=list):
                        stage_warnings = cr.scene_warnings(cmds, stage=stage)
                    self.assertEqual(stage_warnings, [
                        "volumeShader (1 shape, not rendered): Maya shadingEngine.volumeShader is connected on rendered "
                        "non-volume geometry; Cycles renders the exported surface without the volume shader. "
                        "Workaround: Assign aiStandardVolume to an aiVolume shape for volumetric rendering. "
                        "Examples: |Cube|CubeShape (MixedSG.volumeShader -> VolShader.outColor)",
                    ])

    def test_colliding_grid_names_produce_unique_fields_and_matching_shader_lookups(self):
        with tempfile.TemporaryDirectory() as tmp, fake_pxr():
            vdb_path = Path(tmp) / "collide.vdb"
            vdb_path.write_bytes(b"VDB")

            cmds = FakeCmds()
            cmds.add("ColSG", "shadingEngine")
            cmds.add("ColVol", "aiStandardVolume",
                     densityChannel="density",
                     scatterColorChannel="heat_x",
                     emissionMode="channel",
                     emission=2.0,
                     emissionChannel="heat.x")
            cmds.wire("ColVol.outColor", "ColSG.volumeShader")
            cmds.add("|V1", "transform")
            cmds.add("|V1|V1Shape", "aiVolume", filename=str(vdb_path), grids="density heat.x heat_x")
            cmds.assign_sg("|V1|V1Shape", "ColSG")
            # Second volume sharing the same shading group without the colliding `heat_x` grid.
            cmds.add("|V2", "transform")
            cmds.add("|V2|V2Shape", "aiVolume", filename=str(vdb_path), grids="density heat.x")
            cmds.assign_sg("|V2|V2Shape", "ColSG")

            stage = FakeStage()
            stage.DefinePrim("/V1", "Xform")
            stage.DefinePrim("/V2", "Xform")

            with fake_maya(cmds):
                materials, mat_warnings = cm.scene_materials(cmds)
                cr.author_volume_shapes(cmds, stage, materials=materials, material_warnings=mat_warnings)
                cm.author_networks(stage, materials)

            v1 = stage.GetPrimAtPath("/V1")
            self.assertEqual(len(v1.field_rels), 3)
            v1_by_grid = {
                stage.GetPrimAtPath(target).attrs["fieldName"].Get(): rel_name
                for rel_name, target in v1.field_rels.items()
            }
            self.assertEqual(set(v1_by_grid.keys()), {"density", "heat.x", "heat_x"})
            self.assertEqual(len(set(v1_by_grid.values())), 3)
            self.assertEqual(v1_by_grid["heat_x"], "heat_x")
            self.assertNotEqual(v1_by_grid["heat.x"], v1_by_grid["heat_x"])

            v1_mat_path = str(v1.bound_material.GetPrim().GetPath())
            v1_pv = stage.GetPrimAtPath(f"{v1_mat_path}/CyclesPrincipledVolume")
            v1_emit = stage.GetPrimAtPath(f"{v1_mat_path}/VolumeEmitAttr")
            self.assertEqual(v1_pv.attrs["inputs:density_attribute"].Get(), v1_by_grid["density"])
            self.assertEqual(v1_pv.attrs["inputs:color_attribute"].Get(), v1_by_grid["heat_x"])
            self.assertEqual(v1_emit.attrs["inputs:attribute"].Get(), v1_by_grid["heat.x"])

            # V2 maps heat.x -> heat_x (no collision on V2), so it gets a matching material.
            v2 = stage.GetPrimAtPath("/V2")
            v2_by_grid = {
                stage.GetPrimAtPath(target).attrs["fieldName"].Get(): rel_name
                for rel_name, target in v2.field_rels.items()
            }
            self.assertEqual(v2_by_grid["heat.x"], "heat_x")
            v2_mat_path = str(v2.bound_material.GetPrim().GetPath())
            self.assertNotEqual(v2_mat_path, v1_mat_path)
            v2_emit = stage.GetPrimAtPath(f"{v2_mat_path}/VolumeEmitAttr")
            self.assertEqual(v2_emit.attrs["inputs:attribute"].Get(), v2_by_grid["heat.x"])


# ---------------------------------------------------------------------------
# 4. Playblast VDB sequence detection & chunk splitting
# ---------------------------------------------------------------------------


class _TimeAwareFakeCmds(FakeCmds):
    def __init__(self):
        super().__init__()
        self.animated: dict[str, object] = {}

    def getAttr(self, plug: str, *, time=None):
        if time is not None and plug in self.animated:
            fn = self.animated[plug]
            return fn(time) if callable(fn) else fn
        return super().getAttr(plug)


class TestPlayblastVolumeChunks(unittest.TestCase):
    def test_chunk_has_varying_volumes_detection(self):
        # 1. Static VDB does not vary.
        cmds = _TimeAwareFakeCmds()
        cmds.add("|V", "transform")
        cmds.add("|V|VShape", "aiVolume", filename="/sim/static.vdb", useFrameExtension=False)
        self.assertFalse(sp.chunk_has_varying_volumes(cmds, (1, 2, 3, 4)))

        # 2. Explicit frame token varies across frames.
        cmds.attrs["|V|VShape.filename"] = "/sim/smoke.####.vdb"
        self.assertTrue(sp.chunk_has_varying_volumes(cmds, (1, 2, 3, 4)))
        self.assertFalse(sp.chunk_has_varying_volumes(cmds, (1,)))

        # 3. Hidden varying aiVolume is ignored.
        cmds.attrs["|V.visibility"] = False
        self.assertFalse(sp.chunk_has_varying_volumes(cmds, (1, 2, 3, 4)))
        cmds.attrs["|V.visibility"] = True

        # 4. useFrameExtension with static unconnected frame does not vary.
        cmds.attrs["|V|VShape.filename"] = "/sim/smoke.1001.vdb"
        cmds.attrs["|V|VShape.useFrameExtension"] = True
        cmds.attrs["|V|VShape.frame"] = 10
        self.assertFalse(sp.chunk_has_varying_volumes(cmds, (1, 2, 3, 4)))

        # 5. useFrameExtension with keyframed animCurve varies only on changing chunks.
        cmds.add("frameCurve", "animCurveTU")
        cmds.wire("frameCurve.output", "|V|VShape.frame")
        cmds.animated["|V|VShape.frame"] = lambda t: 10.0 if t <= 4 else float(t)
        self.assertFalse(sp.chunk_has_varying_volumes(cmds, (1, 2, 3, 4)))
        self.assertTrue(sp.chunk_has_varying_volumes(cmds, (5, 6, 7, 8)))

        # 6. useFrameExtension with Maya expression (even if getAttr(time=) stays static) varies.
        cmds2 = FakeCmds()
        cmds2.add("|E", "transform")
        cmds2.add("|E|EShape", "aiVolume", filename="/sim/fire.1001.vdb",
                  useFrameExtension=True, frame=1)
        cmds2.add("expr1", "expression")
        cmds2.wire("expr1.output[0]", "|E|EShape.frame")
        self.assertTrue(sp.chunk_has_varying_volumes(cmds2, (1, 2, 3, 4)))

    def test_split_varying_volume_chunks_splits_only_varying_chunks(self):
        cmds = _TimeAwareFakeCmds()
        cmds.add("|V", "transform")
        cmds.add("|V|VShape", "aiVolume", filename="/sim/smoke.1001.vdb",
                 useFrameExtension=True, frame=1)
        cmds.add("frameCurve", "animCurveTU")
        cmds.wire("frameCurve.output", "|V|VShape.frame")
        # Frames 1..8 hold frame 1 (static chunk); frames 9..12 advance per frame (varying chunk).
        cmds.animated["|V|VShape.frame"] = lambda t: 1.0 if t <= 8 else float(t)

        planned = sp.plan_chunks(1, 12, chunk_size=8)
        self.assertEqual([c.frames for c in planned], [(1, 2, 3, 4, 5, 6, 7, 8), (9, 10, 11, 12)])

        split = sp.split_varying_volume_chunks(cmds, planned)
        self.assertEqual(
            [c.frames for c in split],
            [(1, 2, 3, 4, 5, 6, 7, 8), (9,), (10,), (11,), (12,)],
        )
        self.assertEqual([c.index for c in split], [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
