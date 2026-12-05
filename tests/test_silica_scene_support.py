"""Unit tests for silica_scene_support (inventory, Scene Check report, and aggregated warnings)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))

import cycles_render
import silica_scene_support as support


class FakeMayaCmds:
    """Minimal pure-Python fake for maya.cmds supporting DAG shapes, connections, sets, and attrs."""

    def __init__(self):
        self.nodes: dict[str, str] = {}
        self.attrs: dict[str, object] = {}
        self.hidden: set[str] = set()
        self.sets_map: dict[str, list[str]] = {}
        # Directed edges: (src_plug, dst_plug)
        self.edges: list[tuple[str, str]] = []
        self.relatives: dict[str, list[str]] = {}
        self.extra_registered: set[str] = set()
        self.plugins_loaded: set[str] = set()

    def add(self, name: str, node_type: str, **attrs) -> str:
        self.nodes[name] = node_type
        for k, v in attrs.items():
            self.attrs[f"{name}.{k}"] = v
        return name

    def connect(self, src_plug: str, dst_plug: str) -> None:
        self.edges.append((src_plug, dst_plug))

    def assign(self, sg: str, *members: str) -> None:
        self.sets_map.setdefault(sg, []).extend(members)

    def allNodeTypes(self):
        return sorted(set(self.nodes.values()) | self.extra_registered)

    def listNodeTypes(self, classification: str):
        if classification == "light":
            return ["directionalLight", "pointLight", "spotLight", "areaLight",
                    "ambientLight", "volumeLight", "aiAreaLight", "aiSkyDomeLight"]
        return []

    def nodeType(self, name: str):
        if name in self.nodes:
            return self.nodes[name]
        # Allow short name lookup for DAG paths
        for full, kind in self.nodes.items():
            if full.rsplit("|", 1)[-1] == name:
                return kind
        raise RuntimeError(f"Unknown node: {name}")

    def objExists(self, target: str) -> bool:
        if "." in target:
            node, attr = target.split(".", 1)
            return target in self.attrs or any(
                s == target or d == target for s, d in self.edges
            ) or (node in self.nodes and attr in ("inMesh", "inputPoints", "create"))
        return target in self.nodes or target in self.sets_map

    def attributeQuery(self, attr: str, *, node: str, exists: bool = False, **_):
        if exists:
            plug = f"{node}.{attr}"
            if plug in self.attrs:
                return True
            return any(s == plug or d == plug for s, d in self.edges)
        return None

    def getAttr(self, plug: str, **_):
        if plug in self.attrs:
            return self.attrs[plug]
        raise RuntimeError(f"Missing attr: {plug}")

    def ls(self, *args, type=None, dag=False, shapes=False, long=False, allPaths=False,
           objectsOnly=False, defaultNodes=False, noIntermediate=False, **_):
        if defaultNodes:
            return []
        if args and isinstance(args[0], str) and args[0].startswith("*."):
            attr = args[0][2:]
            return sorted({p.split(".", 1)[0] for p in self.attrs if p.endswith(f".{attr}")})
        if type is not None:
            wanted = {type} if isinstance(type, str) else set(type)
            return sorted(n for n, k in self.nodes.items() if k in wanted)
        if dag and shapes:
            return sorted(n for n, k in self.nodes.items() if n.startswith("|") and k != "transform")
        if args:
            if isinstance(args[0], list):
                return list(args[0])
            return [a for a in args if a in self.nodes or a in self.sets_map]
        return sorted(self.nodes)

    def sets(self, name: str, *, query: bool = False, **_):
        if query:
            return list(self.sets_map.get(name, ()))
        return None

    def objectType(self, path: str, *, isAType: str):
        if isAType == "objectSet":
            return path in self.sets_map
        if isAType == "transform":
            return self.nodes.get(path, "transform") == "transform"
        return self.nodes.get(path) == isAType

    def listRelatives(self, node: str, *, parent: bool = False, shapes: bool = False,
                      type=None, fullPath: bool = False, **_):
        if parent:
            if "|" in node:
                p = node.rsplit("|", 1)[0]
                return [p] if p else []
            return []
        if node in self.relatives:
            children = self.relatives[node]
        else:
            prefix = node + "|"
            children = [n for n in self.nodes if n.startswith(prefix) and "|" not in n[len(prefix):]]
        if shapes:
            children = [c for c in children if self.nodes.get(c) != "transform"]
        if type is not None:
            wanted = {type} if isinstance(type, str) else set(type)
            children = [c for c in children if self.nodes.get(c) in wanted]
        return children

    def listConnections(self, target: str, *, source: bool = True, destination: bool = True,
                        plugs: bool = False, type=None, shapes: bool = False, **_):
        is_plug = "." in target
        wanted_types = None if type is None else ({type} if isinstance(type, str) else set(type))
        out = []
        for s, d in self.edges:
            s_node = s.split(".", 1)[0]
            d_node = d.split(".", 1)[0]
            if source:
                matched = (d == target) if is_plug else (d_node == target)
                if matched:
                    if wanted_types is None or self.nodes.get(s_node) in wanted_types:
                        out.append(s if plugs else s_node)
            if destination:
                matched = (s == target) if is_plug else (s_node == target)
                if matched:
                    if wanted_types is None or self.nodes.get(d_node) in wanted_types:
                        out.append(d if plugs else d_node)
        return out

    def connectionInfo(self, plug: str, *, sourceFromDestination: bool = False, **_):
        if sourceFromDestination:
            for s, d in self.edges:
                if d == plug:
                    return s
        return ""

    def pluginInfo(self, name: str, *, query: bool = False, loaded: bool = False, **_):
        return name in self.plugins_loaded

    def currentTime(self, *, query: bool = True):
        return 1.0

    def workspace(self, *, query: bool = False, rootDirectory: bool = False, **_):
        return ""

    def file(self, *, query: bool = False, sceneName: bool = False, **_):
        return ""

    def lightlink(self, **_):
        return []


class SceneSupportTests(unittest.TestCase):
    def setUp(self):
        self.cmds = FakeMayaCmds()
        patcher = mock.patch.object(
            cycles_render, "_visible_scene_paths",
            side_effect=lambda paths: sorted(set(paths) - self.cmds.hidden),
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def _by_key(self, inv: dict) -> dict[str, dict]:
        return {item["key"]: item for item in inv["items"]}

    def _by_kind(self, inv: dict) -> dict[str, dict]:
        return {item["kind"]: item for item in inv["items"]}

    # ------------------------------------------------------------------
    # Clean scene & non-renderable exclusions
    # ------------------------------------------------------------------

    def test_clean_scene_with_helpers_lights_and_cameras_has_no_warnings(self):
        self.cmds.add("|persp|perspShape", "camera")
        self.cmds.add("|Loc|LocShape", "locator")
        self.cmds.add("|Rig|Joint1", "joint")
        self.cmds.add("|Rig|FollShape", "follicle")
        self.cmds.add("|Rig|HairSysShape", "hairSystem")
        self.cmds.add("|Rig|NucleusShape", "nucleus")
        self.cmds.add("|Rig|AirFieldShape", "airField")
        self.cmds.add("|Rig|NoteShape", "annotationShape")
        self.cmds.add("|Light|KeyShape", "directionalLight")
        self.cmds.add("|Light|AreaShape", "aiAreaLight")
        self.cmds.add("|Geo|CubeShape", "mesh")
        self.cmds.add("initialShadingGroup", "shadingEngine")
        self.cmds.add("lambert1", "lambert")
        self.cmds.connect("lambert1.outColor", "initialShadingGroup.surfaceShader")
        self.cmds.assign("initialShadingGroup", "|Geo|CubeShape")
        # Unassigned initialParticleSE with particleCloud must not trigger warnings.
        self.cmds.add("initialParticleSE", "shadingEngine")
        self.cmds.add("particleCloud1", "particleCloud")
        self.cmds.connect("particleCloud1.outColor", "initialParticleSE.volumeShader")

        inv = support.scene_check(self.cmds)
        self.assertEqual(inv["warnings"], [])
        self.assertEqual(cycles_render.scene_warnings(self.cmds), [])
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["mesh"]["status"], support.RENDERED)
        self.assertEqual(kinds["lambert"]["status"], support.RENDERED)
        self.assertNotIn("camera", kinds)
        self.assertNotIn("locator", kinds)
        self.assertNotIn("directionalLight", kinds)
        self.assertNotIn("particleCloud", kinds)

    # ------------------------------------------------------------------
    # Shapes: Bifrost, Fluid, Subdiv, NURBS, Curves, Hair/XGen, Particles,
    # Instancer, MASH, Alembic, Volumes, Procedurals, USD Proxy, Unknown
    # ------------------------------------------------------------------

    def test_bifrost_graph_and_legacy_bifrost_warn_with_vdb_workaround(self):
        self.cmds.add("|Fx|BifGraphShape", "bifrostGraphShape")
        self.cmds.add("|Fx|LegacyBifShape", "bifrostShape")

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["bifrostGraphShape"]["status"], support.NOT_RENDERED)
        self.assertIn("aiVolume", kinds["bifrostGraphShape"]["workaround"])
        self.assertIn("VDB", kinds["bifrostGraphShape"]["workaround"])
        self.assertEqual(kinds["bifrostShape"]["status"], support.NOT_RENDERED)
        self.assertIn("aiVolume", kinds["bifrostShape"]["workaround"])

        warnings = cycles_render.scene_warnings(self.cmds)
        self.assertEqual(warnings, inv["warnings"])
        self.assertEqual(len(warnings), 2)
        self.assertTrue(any("bifrostGraphShape (1 shape, not rendered)" in w for w in warnings))
        self.assertTrue(any("bifrostShape (1 shape, not rendered)" in w for w in warnings))

    def test_fluid_shape_classification_and_workaround(self):
        self.cmds.add("|Fx|SmokeFluid|SmokeFluidShape", "fluidShape")
        inv = support.scene_check(self.cmds)
        item = self._by_kind(inv)["fluidShape"]
        self.assertEqual(item["status"], support.NOT_RENDERED)
        self.assertIn("aiVolume", item["workaround"])
        self.assertIn("OpenVDB", item["workaround"])
        self.assertEqual(len(inv["warnings"]), 1)
        self.assertIn("fluidShape (1 shape, not rendered)", inv["warnings"][0])

    def test_nurbs_surface_and_legacy_subdiv(self):
        self.cmds.add("|Geo|NurbsPatch|NurbsPatchShape", "nurbsSurface")
        self.cmds.add("|Geo|OldSubdiv|OldSubdivShape", "subdiv")

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["nurbsSurface"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertIn("HdsiNurbsApproximatingSceneIndex", kinds["nurbsSurface"]["reason"])
        self.assertIn("NURBS to Polygons", kinds["nurbsSurface"]["workaround"])
        self.assertEqual(kinds["subdiv"]["status"], support.NOT_RENDERED)
        self.assertIn("Subdiv to Polygons", kinds["subdiv"]["workaround"])
        self.assertEqual(len(inv["warnings"]), 2)

    def test_nurbs_curve_render_rules_and_bezier_curve(self):
        # Standalone curve without flags -> not rendered, NO warning (rig control).
        self.cmds.add("|Rig|Ctrl|CtrlShape", "nurbsCurve")
        # Standalone curve with aiRenderCurve=True -> rendered.
        self.cmds.add("|Hair|Wire|WireShape", "nurbsCurve", aiRenderCurve=True)
        # Standalone curve with silicaRenderCurve=True -> rendered.
        self.cmds.add("|Hair|Rope|RopeShape", "nurbsCurve", silicaRenderCurve=True)
        # Follicle guide curve -> not rendered, NO warning.
        self.cmds.add("|Hair|Guide|GuideShape", "nurbsCurve")
        self.cmds.add("|Hair|Foll1|Foll1Shape", "follicle")
        self.cmds.connect("|Hair|Guide|GuideShape.local", "|Hair|Foll1|Foll1Shape.startPosition")
        # Follicle output curve with NO visible pfxHair -> rendered.
        self.cmds.add("|Hair|OutNoPfx|OutNoPfxShape", "nurbsCurve")
        self.cmds.add("|Hair|Foll2|Foll2Shape", "follicle")
        self.cmds.add("|Hair|HSNoPfx|HSNoPfxShape", "hairSystem")
        self.cmds.connect("|Hair|Foll2|Foll2Shape.outCurve", "|Hair|OutNoPfx|OutNoPfxShape.create")
        self.cmds.connect("|Hair|Foll2|Foll2Shape.outHair", "|Hair|HSNoPfx|HSNoPfxShape.inputHair")
        # Follicle output curve WITH visible pfxHair -> superseded (not rendered, NO warning).
        self.cmds.add("|Hair|OutWithPfx|OutWithPfxShape", "nurbsCurve")
        self.cmds.add("|Hair|Foll3|Foll3Shape", "follicle")
        self.cmds.add("|Hair|HSWithPfx|HSWithPfxShape", "hairSystem")
        self.cmds.add("|Hair|Pfx1|Pfx1Shape", "pfxHair")
        self.cmds.connect("|Hair|Foll3|Foll3Shape.outCurve", "|Hair|OutWithPfx|OutWithPfxShape.create")
        self.cmds.connect("|Hair|Foll3|Foll3Shape.outHair", "|Hair|HSWithPfx|HSWithPfxShape.inputHair")
        self.cmds.connect("|Hair|HSWithPfx|HSWithPfxShape.outputRenderHairs", "|Hair|Pfx1|Pfx1Shape.renderHairs")
        # Bezier curve -> not rendered WITH warning.
        self.cmds.add("|Geo|Bez|BezShape", "bezierCurve")

        inv = support.scene_check(self.cmds)
        by_key = self._by_key(inv)
        self.assertEqual(by_key["shape:nurbsCurve:rendered"]["status"], support.RENDERED)
        self.assertEqual(
            by_key["shape:nurbsCurve:rendered"]["paths"],
            ["|Hair|OutNoPfx|OutNoPfxShape", "|Hair|Rope|RopeShape", "|Hair|Wire|WireShape"],
        )
        self.assertEqual(by_key["shape:nurbsCurve:skipped:standalone"]["status"], support.NOT_RENDERED)
        self.assertFalse(by_key["shape:nurbsCurve:skipped:standalone"]["warn"])
        self.assertEqual(by_key["shape:nurbsCurve:skipped:guide"]["status"], support.NOT_RENDERED)
        self.assertFalse(by_key["shape:nurbsCurve:skipped:guide"]["warn"])
        self.assertEqual(by_key["shape:nurbsCurve:skipped:output"]["status"], support.NOT_RENDERED)
        self.assertFalse(by_key["shape:nurbsCurve:skipped:output"]["warn"])
        self.assertEqual(by_key["shape:nurbsCurve:skipped:output"]["paths"], ["|Hair|OutWithPfx|OutWithPfxShape"])
        self.assertEqual(by_key["shape:bezierCurve"]["status"], support.NOT_RENDERED)
        self.assertTrue(by_key["shape:bezierCurve"]["warn"])
        # Only bezierCurve warns; rig controls, hair guides, and superseded output curves stay silent.
        self.assertEqual(len(inv["warnings"]), 1)
        self.assertIn("bezierCurve", inv["warnings"][0])

    def test_xgen_and_pfx_hair(self):
        self.cmds.add("|Groom|IGroom|IGroomShape", "xgmSplineDescription")
        self.cmds.add("|Groom|NHair|NHairShape", "pfxHair")
        self.cmds.add("|Groom|OldXGen|OldXGenShape", "xgmDescription")

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["xgmSplineDescription"]["status"], support.RENDERED)
        self.assertEqual(kinds["pfxHair"]["status"], support.RENDERED)
        self.assertEqual(kinds["xgmDescription"]["status"], support.NOT_RENDERED)
        self.assertIn("Interactive Groom", kinds["xgmDescription"]["workaround"])
        self.assertEqual(len(inv["warnings"]), 1)
        self.assertIn("xgmDescription", inv["warnings"][0])

    def test_particle_and_nparticle_per_render_type(self):
        self.cmds.add("|Fx|Pts|PtsShape", "particle", particleRenderType=3)       # Points
        self.cmds.add("|Fx|Sph|SphShape", "nParticle", particleRenderType=4)      # Spheres
        self.cmds.add("|Fx|Blob|BlobShape", "nParticle", particleRenderType=7)    # Blobby Surface
        self.cmds.add("|Fx|Cloud|CloudShape", "nParticle", particleRenderType=8)  # Cloud
        self.cmds.add("|Fx|Strk|StrkShape", "particle", particleRenderType=6)     # Streak
        self.cmds.add("|Fx|Num|NumShape", "nParticle", particleRenderType=2)      # Numeric (viewport only)

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["particle (Points)"]["status"], support.NOT_RENDERED)
        self.assertTrue(kinds["particle (Points)"]["warn"])
        self.assertEqual(kinds["nParticle (Spheres)"]["status"], support.NOT_RENDERED)
        self.assertTrue(kinds["nParticle (Spheres)"]["warn"])
        self.assertEqual(kinds["nParticle (Blobby Surface)"]["status"], support.NOT_RENDERED)
        self.assertIn("nParticle to Polygons", kinds["nParticle (Blobby Surface)"]["workaround"])
        self.assertEqual(kinds["nParticle (Cloud)"]["status"], support.NOT_RENDERED)
        self.assertIn("OpenVDB", kinds["nParticle (Cloud)"]["workaround"])
        self.assertEqual(kinds["particle (Streak)"]["status"], support.NOT_RENDERED)
        self.assertEqual(kinds["nParticle (Numeric)"]["status"], support.NOT_RENDERED)
        self.assertFalse(kinds["nParticle (Numeric)"]["warn"])
        # 5 warned particle types (Numeric does not warn)
        self.assertEqual(len(inv["warnings"]), 5)

    def test_mash_repro_instancer_orphan_waiter_and_alembic_mesh(self):
        # MASH Repro mesh
        self.cmds.add("MASH1", "MASH_Waiter")
        self.cmds.add("MASH1_Repro", "MASH_Repro")
        self.cmds.add("|MASH1_ReproMesh|MASH1_ReproMeshShape", "mesh")
        self.cmds.connect("MASH1.outputPoints", "MASH1_Repro.inputPoints")
        self.cmds.connect("MASH1_Repro.outputMesh", "|MASH1_ReproMesh|MASH1_ReproMeshShape.inMesh")

        # MASH Instancer
        self.cmds.add("MASH2", "MASH_Waiter")
        self.cmds.add("|MASH2_Instancer", "instancer")
        self.cmds.connect("MASH2.outputPoints", "|MASH2_Instancer.inputPoints")

        # Plain particle instancer
        self.cmds.add("|CrowdInstancer", "instancer")

        # Orphan MASH_Waiter (drives nothing visible)
        self.cmds.add("MASH3_Orphan", "MASH_Waiter")

        # AlembicNode-driven mesh
        self.cmds.add("AbcCache1", "AlembicNode")
        self.cmds.add("|AbcGeo|AbcGeoShape", "mesh")
        self.cmds.connect("AbcCache1.outPolyMesh", "|AbcGeo|AbcGeoShape.inMesh")

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["MASH_Repro (mesh)"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertEqual(kinds["instancer (MASH)"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertEqual(kinds["instancer"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertEqual(kinds["AlembicNode (mesh)"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertEqual(kinds["MASH_Waiter"]["status"], support.NOT_RENDERED)
        self.assertEqual(kinds["MASH_Waiter"]["paths"], ["MASH3_Orphan"])
        self.assertEqual(len(inv["warnings"]), 1)
        self.assertIn("MASH_Waiter (1 shape, not rendered)", inv["warnings"][0])

    def test_ai_volume_ai_standin_gpu_cache_and_maya_usd_proxy(self):
        with tempfile.TemporaryDirectory() as tmp:
            vdb = Path(tmp) / "smoke.vdb"
            vdb.write_bytes(b"VDB")

            self.cmds.add("|VolOk|VolOkShape", "aiVolume", filename=str(vdb))
            self.cmds.add("|VolMissing|VolMissingShape", "aiVolume", filename=str(Path(tmp) / "missing.vdb"))
            self.cmds.add("|VolEmpty|VolEmptyShape", "aiVolume", filename="  ")
            self.cmds.add("|StandIn|StandInShape", "aiStandIn", dso="/assets/tree.ass")
            self.cmds.add("|Gpu|GpuShape", "gpuCache", cacheFileName="/assets/prop.abc")
            self.cmds.add("|ProxyClean|ProxyCleanShape", "mayaUsdProxyShape", filePath="/assets/clean.usd")
            self.cmds.add("|ProxyDirty|ProxyDirtyShape", "mayaUsdProxyShape", filePath="/assets/dirty.usd")
            self.cmds.add("|ProxyAnon|ProxyAnonShape", "mayaUsdProxyShape", filePath="")

            with mock.patch.object(
                cycles_render, "_proxies_with_unsaved_edits",
                return_value=["|ProxyDirty|ProxyDirtyShape", "|ProxyAnon|ProxyAnonShape"],
            ):
                inv = support.scene_check(self.cmds)

        by_key = self._by_key(inv)
        self.assertEqual(by_key["shape:aiVolume:rendered"]["status"], support.RENDERED)
        self.assertEqual(by_key["shape:aiVolume"]["status"], support.NOT_RENDERED)
        self.assertTrue(by_key["shape:aiVolume"]["warn"])
        self.assertEqual(by_key["shape:aiVolume:empty"]["status"], support.NOT_RENDERED)
        self.assertFalse(by_key["shape:aiVolume:empty"]["warn"])
        self.assertEqual(by_key["shape:aiStandIn"]["status"], support.NOT_RENDERED)
        self.assertEqual(by_key["shape:gpuCache"]["status"], support.NOT_RENDERED)
        self.assertEqual(by_key["shape:mayaUsdProxyShape"]["status"], support.RENDERED)
        self.assertEqual(by_key["shape:mayaUsdProxyShape:unsaved"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertTrue(by_key["shape:mayaUsdProxyShape:unsaved"]["warn"])
        self.assertEqual(by_key["shape:mayaUsdProxyShape:anonymous"]["status"], support.NOT_RENDERED)
        self.assertTrue(by_key["shape:mayaUsdProxyShape:anonymous"]["warn"])
        # Verify "saved files" substring preserved for unsaved proxy check.
        self.assertTrue(any("saved files" in w and "ProxyDirtyShape" in w for w in inv["warnings"]))

    def test_generic_unknown_third_party_shape_is_not_rendered(self):
        self.cmds.add("|ThirdParty|Houdini1|Houdini1Shape", "houdiniAssetShape")
        self.cmds.add("|ThirdParty|Ornatrix1|Ornatrix1Shape", "OrnatrixHairShape")

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["houdiniAssetShape"]["status"], support.NOT_RENDERED)
        self.assertEqual(kinds["OrnatrixHairShape"]["status"], support.NOT_RENDERED)
        self.assertEqual(len(inv["warnings"]), 2)
        self.assertTrue(any("houdiniAssetShape (1 shape, not rendered)" in w for w in inv["warnings"]))
        self.assertTrue(any("OrnatrixHairShape (1 shape, not rendered)" in w for w in inv["warnings"]))

    # ------------------------------------------------------------------
    # Shaders: supported, baked, Arnold unsupported, unknown, overrides
    # ------------------------------------------------------------------

    def test_supported_shader_graph_with_infrastructure_has_no_warnings(self):
        self.cmds.add("|Geo|Hero|HeroShape", "mesh")
        self.cmds.add("HeroSG", "shadingEngine")
        self.cmds.assign("HeroSG", "|Geo|Hero|HeroShape")
        self.cmds.add("HeroMat", "aiStandardSurface")
        self.cmds.add("DiffFile", "file")
        self.cmds.add("Place2d", "place2dTexture")
        self.cmds.add("CC", "aiColorCorrect")
        self.cmds.add("Nrm", "aiNormalMap")
        self.cmds.add("Disp", "displacementShader")
        self.cmds.add("defaultColorMgtGlobals", "colorManagementGlobals")
        self.cmds.add("time1", "time")
        self.cmds.add("anim1", "animCurveTU")
        self.cmds.add("unit1", "unitConversion")
        self.cmds.connect("HeroMat.outColor", "HeroSG.surfaceShader")
        self.cmds.connect("Disp.displacement", "HeroSG.displacementShader")
        self.cmds.connect("CC.outColor", "HeroMat.baseColor")
        self.cmds.connect("DiffFile.outColor", "CC.input")
        self.cmds.connect("Place2d.outUV", "DiffFile.uvCoord")
        self.cmds.connect("defaultColorMgtGlobals.cmEnabled", "DiffFile.colorManagementEnabled")
        self.cmds.connect("time1.outTime", "DiffFile.frameExtension")
        self.cmds.connect("anim1.output", "unit1.input")
        self.cmds.connect("unit1.output", "HeroMat.specularRoughness")
        self.cmds.connect("Nrm.outValue", "HeroMat.normalCamera")

        inv = support.scene_check(self.cmds)
        self.assertEqual(inv["warnings"], [])
        kinds = self._by_kind(inv)
        for expected in ("aiStandardSurface", "file", "place2dTexture", "aiColorCorrect",
                         "aiNormalMap", "displacementShader"):
            self.assertEqual(kinds[expected]["status"], support.RENDERED, expected)
        for infra in ("colorManagementGlobals", "time", "animCurveTU", "unitConversion"):
            self.assertNotIn(infra, kinds)

    def test_translated_mtoa_utility_and_closure_shaders_are_rendered(self):
        for t in ("aiImage", "aiRampRgb", "aiTriplanar", "aiWireframe", "aiTwoSided", "aiLayerShader"):
            self.assertEqual(support._classify_shader_node(t, "surface")[0], support.RENDERED, t)
        for t in ("aiCarPaint", "aiToon", "aiShadowMatte", "aiMatte", "aiClipGeo"):
            self.assertEqual(support._classify_shader_node(t, "surface")[0], support.RENDERED_WITH_LIMITS, t)
        self.assertEqual(support._classify_shader_node("VRayMtl", "surface")[0], support.NOT_RENDERED)

    def test_two_sided_and_layer_shader_child_surfaces_produce_no_warnings(self):
        # aiTwoSided wrapping two aiStandardSurface shaders
        m1 = self.cmds.add("|Geo|Card|CardShape", "mesh")
        sg1 = self.cmds.add("TwoSidedSG", "shadingEngine")
        ts = self.cmds.add("TwoSidedMat", "aiTwoSided")
        front = self.cmds.add("FrontSurf", "aiStandardSurface")
        back = self.cmds.add("BackSurf", "aiStandardSurface")
        self.cmds.connect("TwoSidedMat.outColor", "TwoSidedSG.surfaceShader")
        self.cmds.connect("FrontSurf.outColor", "TwoSidedMat.front")
        self.cmds.connect("BackSurf.outColor", "TwoSidedMat.back")
        self.cmds.assign(sg1, m1)

        # aiLayerShader wrapping two aiStandardSurface shaders
        m2 = self.cmds.add("|Geo|Panel|PanelShape", "mesh")
        sg2 = self.cmds.add("LayerSG", "shadingEngine")
        ls = self.cmds.add("LayerMat", "aiLayerShader")
        l1 = self.cmds.add("LayerSurf1", "aiStandardSurface")
        l2 = self.cmds.add("LayerSurf2", "aiStandardSurface")
        self.cmds.connect("LayerMat.outColor", "LayerSG.surfaceShader")
        self.cmds.connect("LayerSurf1.outColor", "LayerMat.input1")
        self.cmds.connect("LayerSurf2.outColor", "LayerMat.input2")
        self.cmds.assign(sg2, m2)

        inv = support.scene_check(self.cmds)
        self.assertEqual(inv["warnings"], [])
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["aiTwoSided"]["status"], support.RENDERED)
        self.assertEqual(kinds["aiLayerShader"]["status"], support.RENDERED)
        self.assertEqual(kinds["aiStandardSurface"]["status"], support.RENDERED)
        self.assertFalse(kinds["aiStandardSurface"]["warn"])
        self.assertEqual(len(kinds["aiStandardSurface"]["paths"]), 4)

    def test_all_brief_unsupported_arnold_shaders_and_unknown_shader(self):
        # Surface shaders with no translator
        unsupported_surface = ("VRayMtl", "RedshiftMaterial")
        # Upstream utility/texture nodes with no translator
        unsupported_upstream = (
            "studioNoiseTexture", "customStudioShaderNode",
        )

        for idx, stype in enumerate(unsupported_surface):
            shape = self.cmds.add(f"|Geo|S{idx}|S{idx}Shape", "mesh")
            sg = self.cmds.add(f"SG_{stype}", "shadingEngine")
            sh = self.cmds.add(f"node_{stype}", stype)
            self.cmds.connect(f"{sh}.outColor", f"{sg}.surfaceShader")
            self.cmds.assign(sg, shape)

        # Attach all unsupported upstream nodes into one aiStandardSurface network
        hero = self.cmds.add("|Geo|Upstream|UpstreamShape", "mesh")
        usg = self.cmds.add("UpstreamSG", "shadingEngine")
        base = self.cmds.add("BaseSurf", "aiStandardSurface")
        self.cmds.connect("BaseSurf.outColor", "UpstreamSG.surfaceShader")
        self.cmds.assign(usg, hero)
        for idx, utype in enumerate(unsupported_upstream):
            unode = self.cmds.add(f"up_{utype}", utype)
            self.cmds.connect(f"{unode}.outColor", f"{base}.input{idx}")

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        for ntype in (*unsupported_surface, *unsupported_upstream):
            self.assertIn(ntype, kinds, ntype)
            self.assertEqual(kinds[ntype]["status"], support.NOT_RENDERED, ntype)
            self.assertTrue(kinds[ntype]["warn"], ntype)
            self.assertTrue(
                kinds[ntype]["reason"].startswith(f"not translated: {ntype}"),
                (ntype, kinds[ntype]["reason"]),
            )
            self.assertTrue(kinds[ntype]["workaround"], ntype)
            self.assertTrue(
                any(f"{ntype} (1 shader, not rendered): not translated: {ntype}" in w for w in inv["warnings"]),
                (ntype, inv["warnings"]),
            )

    def test_baked_procedurals_shadow_catcher_and_ai_surface_override(self):
        shape = self.cmds.add("|Geo|Ground|GroundShape", "mesh")
        sg = self.cmds.add("GroundSG", "shadingEngine")
        surf = self.cmds.add("GroundMat", "aiStandardSurface")
        noise = self.cmds.add("Noise1", "noise")
        marble = self.cmds.add("Marble1", "marble")
        override = self.cmds.add("OverrideMat", "aiStandardSurface")
        self.cmds.connect("GroundMat.outColor", "GroundSG.surfaceShader")
        self.cmds.connect("OverrideMat.outColor", "GroundSG.aiSurfaceShader")
        self.cmds.connect("Noise1.outColor", "GroundMat.baseColor")
        self.cmds.connect("Marble1.outColor", "GroundMat.specularRoughness")
        self.cmds.assign(sg, shape)

        catcher_mesh = self.cmds.add("|Geo|Catcher|CatcherShape", "mesh")
        csg = self.cmds.add("CatcherSG", "shadingEngine")
        cmat = self.cmds.add("CatcherMat", "aiShadowMatte")
        self.cmds.connect("CatcherMat.outColor", "CatcherSG.surfaceShader")
        self.cmds.assign(csg, catcher_mesh)

        inv = support.scene_check(self.cmds)
        kinds = self._by_kind(inv)
        self.assertEqual(kinds["noise"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertFalse(kinds["noise"]["warn"])
        self.assertEqual(kinds["marble"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertFalse(kinds["marble"]["warn"])
        self.assertEqual(kinds["aiShadowMatte"]["status"], support.RENDERED_WITH_LIMITS)
        self.assertFalse(kinds["aiShadowMatte"]["warn"])
        self.assertEqual(kinds["aiSurfaceShader"]["status"], support.NOT_RENDERED)
        self.assertTrue(kinds["aiSurfaceShader"]["warn"])
        self.assertEqual(len(inv["warnings"]), 1)
        self.assertIn("aiSurfaceShader", inv["warnings"][0])

    def test_unsupported_volume_and_displacement_shaders(self):
        with tempfile.TemporaryDirectory() as tmp:
            vdb = Path(tmp) / "cloud.vdb"
            vdb.write_bytes(b"VDB")

            vol = self.cmds.add("|Vol|VolShape", "aiVolume", filename=str(vdb))
            vsg = self.cmds.add("VolSG", "shadingEngine")
            fog = self.cmds.add("Fog1", "volumeFog")
            self.cmds.connect("Fog1.outColor", "VolSG.volumeShader")
            self.cmds.assign(vsg, vol)

            mesh = self.cmds.add("|Geo|Rock|RockShape", "mesh")
            msg = self.cmds.add("RockSG", "shadingEngine")
            mat = self.cmds.add("RockMat", "standardSurface")
            bad_disp = self.cmds.add("BadDisp", "aiCustomDisp")
            self.cmds.connect("RockMat.outColor", "RockSG.surfaceShader")
            self.cmds.connect("BadDisp.outValue", "RockSG.displacementShader")
            self.cmds.assign(msg, mesh)

            inv = support.scene_check(self.cmds)

        kinds = self._by_kind(inv)
        self.assertEqual(kinds["volumeFog"]["status"], support.NOT_RENDERED)
        self.assertIn("not translated: volumeFog", kinds["volumeFog"]["reason"])
        self.assertEqual(kinds["aiCustomDisp"]["status"], support.NOT_RENDERED)
        self.assertIn("not translated: aiCustomDisp", kinds["aiCustomDisp"]["reason"])
        self.assertEqual(len(inv["warnings"]), 2)

    # ------------------------------------------------------------------
    # Aggregation (count + max 5 examples) and Scene Check text report
    # ------------------------------------------------------------------

    def test_aggregation_one_warning_per_kind_with_count_and_five_examples(self):
        for i in range(1, 9):
            self.cmds.add(f"|Fx|Bif{i:02d}|Bif{i:02d}Shape", "bifrostShape")
        for i in range(1, 8):
            shape = self.cmds.add(f"|Geo|M{i:02d}|M{i:02d}Shape", "mesh")
            sg = self.cmds.add(f"SG{i:02d}", "shadingEngine")
            surf = self.cmds.add(f"Surf{i:02d}", "aiStandardSurface")
            tri = self.cmds.add(f"Tri{i:02d}", "customStudioShaderNode")
            self.cmds.connect(f"{surf}.outColor", f"{sg}.surfaceShader")
            self.cmds.connect(f"{tri}.outColor", f"{surf}.baseColor")
            self.cmds.assign(sg, shape)

        inv = support.scene_check(self.cmds)
        warnings = cycles_render.scene_warnings(self.cmds)
        self.assertEqual(warnings, inv["warnings"])
        # Exactly TWO warnings total (one for 8 legacy bifrostShape, one for 7 unknown shader nodes), NOT 15!
        self.assertEqual(len(warnings), 2)

        bif_warn = next(w for w in warnings if w.startswith("bifrostShape "))
        self.assertIn("bifrostShape (8 shapes, not rendered)", bif_warn)
        self.assertIn("|Fx|Bif01|Bif01Shape", bif_warn)
        self.assertIn("|Fx|Bif05|Bif05Shape", bif_warn)
        self.assertNotIn("|Fx|Bif06|Bif06Shape", bif_warn)
        self.assertIn("(+3 more)", bif_warn)

        tri_warn = next(w for w in warnings if w.startswith("customStudioShaderNode "))
        self.assertIn("customStudioShaderNode (7 shaders, not rendered)", tri_warn)
        self.assertIn("not translated: customStudioShaderNode", tri_warn)
        self.assertIn("Tri01", tri_warn)
        self.assertIn("Tri05", tri_warn)
        self.assertNotIn("Tri06", tri_warn)
        self.assertIn("(+2 more)", tri_warn)

        # Scene Check text report contains summary, sections, workarounds, and examples
        report = inv["report"]
        self.assertIn("Moldavite Scene Check", report)
        self.assertIn("[NOT RENDERED]", report)
        self.assertIn("[RENDERED]", report)
        self.assertIn("bifrostShape (8 shapes)", report)
        self.assertIn("customStudioShaderNode (7 shaders)", report)
        self.assertIn("Workaround:", report)
        self.assertEqual(inv["summary"]["warning_kinds"], 2)

    def test_silica_mtlx_file_and_vdb_locator_warnings(self):
        self.cmds.add("|VdbLoc", "transform", silicaVdbFile="smoke.vdb")
        self.cmds.add("|VdbLoc|VdbLocShape", "locator")
        self.cmds.add("|Geo|Box|BoxShape", "mesh")
        self.cmds.add("BoxSG", "shadingEngine")
        self.cmds.add("StdMtl", "openPBRSurface", silicaMtlxFile="look.mtlx")
        self.cmds.connect("StdMtl.outColor", "BoxSG.surfaceShader")
        self.cmds.assign("BoxSG", "|Geo|Box|BoxShape")

        inv = support.scene_check(self.cmds)
        joined = " | ".join(inv["warnings"])
        self.assertIn("OpenVDB", joined)
        self.assertIn("smoke.vdb", joined)
        self.assertIn("MaterialX", joined)
        self.assertIn("look.mtlx", joined)
        self.assertEqual(len(inv["warnings"]), 2)


    def test_nurbs_curve_check_never_calls_getattr_on_create_plug(self):
        # Maya prints "Error: The data is not a numeric or string value" to stderr
        # if getAttr is called on a nurbsCurve's geometry `.create` plug.
        self.cmds.add("|Rig|Ctrl|CtrlShape", "nurbsCurve")
        self.cmds.add("makeNurbCircle1", "makeNurbCircle")
        self.cmds.connect("makeNurbCircle1.outputCurve", "|Rig|Ctrl|CtrlShape.create")
        orig_get_attr = self.cmds.getAttr
        seen_plugs = []

        def tracked_get_attr(plug, **kw):
            seen_plugs.append(plug)
            return orig_get_attr(plug, **kw)

        with mock.patch.object(self.cmds, "getAttr", side_effect=tracked_get_attr):
            inv = support.scene_check(self.cmds)

        self.assertFalse(any(p.endswith(".create") for p in seen_plugs), seen_plugs)
        self.assertEqual(inv["warnings"], [])


if __name__ == "__main__":
    unittest.main()
