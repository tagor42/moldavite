"""Cycles scene warnings with Maya commands and the composed stage mocked."""

import sys
import unittest
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
import cycles_render


LIGHT = "|Lighting|Key|KeyShape"
RECEIVER = "|Set|Receiver|ReceiverShape"
BLOCKER = "|Set|Blocker|BlockerShape"
DEFAULTS = {  # attribute: (default, a non-default value)
    "lightSamplesSqrt": (1, 2), "adaptiveLightSampling": (False, True), "lightSamplingQuality": (0.5, 0.7),
    "bsdfSamplesSqrt": (1, 3), "minAdaptiveSamples": (16, 24), "maxVolumeDepth": (2, 3), "maxPresenceDepth": (16, 6),
    "proceduralBakeRes": (1, 2), "convertUnlitUsdEmissive": (False, True), "enableCheckpoint": (False, True),
    "checkpointInterval": (5.0, 2.5), "resumeSampleRender": (False, True), "roughnessClamping": (0.0, 0.2),
}


class SceneWarningsTests(unittest.TestCase):
    def setUp(self):
        self.cmds = mock.Mock()
        self.dag = {RECEIVER: "mesh", BLOCKER: "mesh", LIGHT: "directionalLight"}
        self.registered = {"mesh", "fluidShape", "directionalLight"}
        self.hidden = set()
        self.attrs = {}
        self.sets = {"defaultLightSet": [LIGHT.rsplit("|", 1)[0]],
                     "initialShadingGroup": [RECEIVER, BLOCKER]}
        self.groups = ["initialShadingGroup"]
        self.volume_shaders = {}
        self.linkers = {"lightLinker1": []}
        self.add_rule("link", 0, "defaultLightSet", "initialShadingGroup")
        self.add_rule("shadowLink", 0, "defaultLightSet", "initialShadingGroup")
        self.cmds.ls.side_effect = self.ls
        self.cmds.nodeType.side_effect = self.dag.__getitem__
        self.cmds.allNodeTypes.side_effect = lambda: self.registered
        self.cmds.pluginInfo.side_effect = lambda name, **_: name == "mtoa" and "aiVolume" in self.registered
        self.cmds.attributeQuery.side_effect = lambda attr, node, **_: f"{node}.{attr}" in self.attrs
        self.cmds.getAttr.side_effect = lambda plug, **_: self.attrs[plug]
        self.cmds.objExists.side_effect = lambda node: any(plug.startswith(f"{node}.") for plug in self.attrs)
        self.cmds.sets.side_effect = lambda node, **_: self.sets[node]
        self.cmds.objectType.side_effect = lambda path, isAType: (
            path in self.sets if isAType == "objectSet" else
            (self.dag.get(path, "transform") == "transform") == (isAType == "transform"))
        self.cmds.connectionInfo.side_effect = lambda plug, **_: self.volume_shaders.get(plug, "")
        self.cmds.listConnections.side_effect = lambda node, **_: self.linkers.get(node, [])
        self.cmds.listRelatives.return_value = []
        self.cmds.lightlink.return_value = ["Receiver", BLOCKER]
        visible = mock.patch.object(cycles_render, "_visible_scene_paths",
                                    side_effect=lambda paths: sorted(set(paths) - self.hidden))
        visible.start()
        self.addCleanup(visible.stop)

    def ls(self, names=None, *, type=None, dag=False, shapes=False, defaultNodes=False, **_):
        if defaultNodes:
            return []
        if type == "shadingEngine":
            return self.groups
        if type == "lightLinker":
            return list(self.linkers)
        if type:
            types = [type] if isinstance(type, str) else type
            assert set(types) <= self.registered, types
            return [path for path, kind in self.dag.items() if kind in types]
        if names is None:
            return [path for path in self.dag if path.startswith("|")]
        if isinstance(names, list):
            return names
        if names.startswith("*."):
            attr = names[2:]
            return [plug.rsplit(".", 1)[0] for plug in self.attrs if plug.endswith(f".{attr}")]
        if dag:
            return [path for path, kind in self.dag.items()
                    if path.startswith(f"{names}|") and (not shapes or kind != "transform")]
        if names.startswith("|") or names in self.sets:
            return [names]
        return sorted({part for path in self.dag for part in self.parents(path) if part.split("|")[-1] == names})

    @staticmethod
    def parents(path):
        pieces = path.split("|")[1:]
        return ["|" + "|".join(pieces[:i]) for i in range(1, len(pieces) + 1)]

    def add_rule(self, relation, index, light, obj, linker="lightLinker1"):
        light_plug, object_plug = {
            "link": ("light", "object"), "ignore": ("lightIgnored", "objectIgnored"),
            "shadowLink": ("shadowLight", "shadowObject"), "shadowIgnore": ("shadowLightIgnored", "shadowObjectIgnored"),
        }[relation]
        end = f"{linker}.{relation}[{index}]"
        self.linkers.setdefault(linker, []).extend([f"{end}.{object_plug}", f"{obj}.message",
                                                    f"{end}.{light_plug}", f"{light}.message"])

    def warnings(self, **kwargs):
        return cycles_render.scene_warnings(self.cmds, lights=[LIGHT], **kwargs)

    def test_defaults_and_unloaded_mtoa(self):
        self.attrs.update({f"silicaGlobals.{attr}": defaults[0] for attr, defaults in DEFAULTS.items()})
        self.assertEqual(self.warnings(), [])
        self.cmds.lightlink.assert_not_called()
        self.assertFalse(any("aiVolume" in str(call) or "aiStandIn" in str(call)
                             for call in self.cmds.ls.call_args_list))

    def test_visible_volume_sources(self):
        self.registered.add("aiVolume")
        self.dag.update({"|Assets|Smoke": "transform", "|Assets|Air|AirShape": "aiVolume",
                         "|Assets|Fluid|FluidShape": "fluidShape",
                         "|Assets|HiddenFluid|HiddenFluidShape": "fluidShape"})
        self.hidden.add("|Assets|HiddenFluid|HiddenFluidShape")
        self.attrs.update({"|Assets|Smoke.silicaVdbFile": "smoke.vdb",
                           "|Assets|Air|AirShape.filename": "air.vdb",
                           "|Assets|Air|AirShape.grids": "density heat"})
        self.assertEqual(self.warnings(), [
            "aiVolume (1 shape, not rendered): aiVolume has no resolved USD OpenVDB volume; Cycles omits it. "
            "Workaround: Fix aiVolume.filename (and frame token/offset) so it points to an existing .vdb file. "
            "Examples: |Assets|Air|AirShape (air.vdb)",
            "fluidShape (1 shape, not rendered): Maya fluidShape volumetric container is not exported to USD OpenVDB; "
            "Cycles omits the fluid volume (any separate polygon output mesh still renders). "
            "Workaround: Cache the fluid to OpenVDB (.vdb) and load it with aiVolume, or convert it to polygons "
            "(Modify > Convert > Fluid to Polygons). Examples: |Assets|Fluid|FluidShape",
            "silicaVdbFile (1 shape, not rendered): Moldavite OpenVDB locator (silicaVdbFile) has no USD OpenVDB volume "
            "on stage; Cycles omits it. Workaround: Load the OpenVDB (.vdb) file with an Arnold aiVolume node instead. "
            "Examples: |Assets|Smoke (smoke.vdb)",
        ])

    def test_empty_volume_and_procedural_paths(self):
        self.registered.update({"aiVolume", "aiStandIn", "gpuCache"})
        self.dag.update({"|Vdb": "transform", "|V|VShape": "aiVolume", "|StandIn|StandInShape": "aiStandIn",
                         "|Cache|CacheShape": "gpuCache"})
        self.attrs.update({"|Vdb.silicaVdbFile": "", "|V|VShape.filename": "  ", "|V|VShape.grids": "density",
                           "|StandIn|StandInShape.dso": "", "|Cache|CacheShape.cacheFileName": " "})
        self.assertEqual(self.warnings(), [])

    def test_silica_volume_locator_with_hidden_shape(self):
        self.dag["|Vdb"] = "transform"
        self.attrs["|Vdb.silicaVdbFile"] = "density.vdb"
        self.cmds.listRelatives.return_value = ["|Vdb|VdbShape"]
        self.hidden.add("|Vdb|VdbShape")
        self.assertEqual(self.warnings(), [])

    def test_active_volume_shader_on_rendered_shape_once(self):
        self.groups.extend(["EmptySG", "HiddenSG", "SmokeSG"])
        hidden = "|Hidden|HiddenShape"
        self.hidden.add(hidden)
        self.dag[hidden] = "mesh"
        self.sets.update({"EmptySG": [], "HiddenSG": [hidden], "SmokeSG": [RECEIVER, f"{RECEIVER}.f[0]", "Receiver"]})
        self.volume_shaders.update({f"{sg}.volumeShader": "smoke.outColor" for sg in self.groups[1:]})
        self.assertEqual(self.warnings(), [
            "volumeShader (1 shape, not rendered): Maya shadingEngine.volumeShader is connected on rendered "
            "non-volume geometry; Cycles renders the exported surface without the volume shader. "
            "Workaround: Assign aiStandardVolume to an aiVolume shape for volumetric rendering. "
            f"Examples: {RECEIVER} (SmokeSG.volumeShader -> smoke.outColor)",
        ])

    def test_procedurals_one_warning_each(self):
        """A dropped stand-in gets one warning: its linking override goes with it (MtoA turns it on by default)."""
        self.registered.update({"aiStandIn", "gpuCache", "pgYetiMaya"})
        standin = "|Assets|Tree|TreeShape"
        cache = "|Assets|Cache|CacheShape"
        fur = "|Assets|Fur|FurShape"
        self.dag.update({standin: "aiStandIn", cache: "gpuCache", fur: "pgYetiMaya"})
        self.attrs.update({f"{standin}.dso": "tree.ass", f"{standin}.overrideLightLinking": True,
                           f"{cache}.cacheFileName": "cache.abc"})
        self.assertEqual(self.warnings(), [
            "aiStandIn (1 shape, not rendered): Arnold aiStandIn procedural has no renderable USD representation "
            "in MayaUSD or Moldavite; Cycles omits it. Workaround: Convert .ass / .abc assets to USD and load them with "
            f"mayaUsdProxyShape, or import geometry into Maya. Examples: {standin} (tree.ass)",
            "gpuCache (1 shape, not rendered): Maya gpuCache procedural has no renderable USD representation in "
            "MayaUSD or Moldavite; Cycles omits it. Workaround: Import the Alembic cache as Maya meshes "
            "(Cache > Alembic Cache > Import Alembic) or convert to USD and load with mayaUsdProxyShape. "
            f"Examples: {cache} (cache.abc)",
            "pgYetiMaya (1 shape, not rendered): pgYetiMaya procedural has no renderable USD representation in "
            "MayaUSD or Moldavite; Cycles omits it. Workaround: Export to USD and load with mayaUsdProxyShape, or "
            f"convert to Maya polygon meshes / curves. Examples: {fur}",
        ])

    def test_supported_usd_volume_or_translated_procedural(self):
        volume = "|Assets|Smoke"
        cached = "|Assets|Cache|CacheShape"
        self.registered.add("gpuCache")
        self.dag.clear()
        self.dag.update({volume: "transform", cached: "gpuCache"})
        self.attrs.update({f"{volume}.silicaVdbFile": "smoke.vdb", f"{cached}.cacheFileName": "cache.abc"})
        stage = mock.Mock()
        prims = {volume: mock.Mock(), cached: mock.Mock()}
        prims[volume].GetTypeName.return_value = "Volume"
        prims[cached].GetTypeName.return_value = "Mesh"
        pxr = SimpleNamespace(Usd=mock.Mock(), UsdVol=mock.Mock())
        pxr.UsdVol.Volume.return_value.GetFieldPaths.return_value = {"density": "/Smoke/Density"}
        pxr.UsdVol.OpenVDBAsset.return_value.GetFilePathAttr.return_value.Get.return_value = SimpleNamespace(path="smoke.vdb")
        pxr.UsdVol.OpenVDBAsset.return_value.GetFieldNameAttr.return_value.Get.return_value = "density"
        with (mock.patch.dict(sys.modules, {"pxr": pxr}),
              mock.patch.object(cycles_render, "_stage_shape_prim", side_effect=lambda cmds, stage, path: prims[path]),
              mock.patch.object(cycles_render, "_stage_link_warnings", return_value=[])):
            self.assertEqual(cycles_render.scene_warnings(self.cmds, stage=stage), [])

    def closure(self, lights=(LIGHT,), shapes=(RECEIVER, BLOCKER), **kwargs):
        return cycles_render.link_closure(self.cmds, lights, shapes, **kwargs)

    def shadows(self, lights=(LIGHT,), shapes=(RECEIVER, BLOCKER), **kwargs):
        return cycles_render.shadow_link_closure(self.cmds, lights, shapes, **kwargs)

    def test_default_light_set_members_receive_every_shape(self):
        self.assertEqual(self.closure(), {LIGHT: {RECEIVER, BLOCKER}})
        self.cmds.lightlink.assert_not_called()

    def test_default_links_with_strands_and_volume_leave_collections_unauthored(self):
        strand, volume = "|Strand|StrandShape", "|Vdb"
        self.dag.update({strand: "nurbsCurve", volume: "transform"})
        geometry = {RECEIVER: "Mesh", BLOCKER: "Mesh", strand: "BasisCurves", volume: "Volume"}
        warnings = []
        closure = self.closure(shapes=geometry, enable_shadows=True, warnings=warnings)
        self.assertEqual(closure, {LIGHT: set(geometry)})
        self.assertEqual(warnings, [])
        self.cmds.lightlink.assert_not_called()

        export_warnings, stage, collection = self.export_light_links(geometry, closure)
        self.assertEqual(export_warnings, [])
        stage.Traverse.assert_not_called()
        self.assertEqual(collection.mock_calls, [])

    def test_restricted_light_keeps_strands_as_implicit_shadow_blockers(self):
        strand, other_light = "|Strand|StrandShape", "|Lighting|Fill|FillShape"
        self.dag.update({strand: "nurbsCurve", other_light: "pointLight"})
        self.add_rule("ignore", 1, LIGHT, BLOCKER)
        self.add_rule("shadowIgnore", 1, LIGHT, BLOCKER)
        self.cmds.lightlink.return_value = []
        warnings = []
        closure = self.closure(lights=(LIGHT, other_light), shapes=(RECEIVER, BLOCKER, strand),
                               enable_shadows=True, warnings=warnings)
        self.assertEqual(closure, {LIGHT: {RECEIVER, strand}, other_light: set()})
        self.assertEqual(warnings, [])
        # Mode 2 as illumination: a light outside defaultLightSet does not light the strand (Maya cannot link
        # it), so the strand does not block it either; mode 1 gives the same.
        for mode in (2, 1):
            self.attrs["defaultArnoldRenderOptions.shadowLinking"] = mode
            self.assertEqual(self.shadows(lights=(LIGHT, other_light), shapes=(RECEIVER, BLOCKER, strand)),
                             {LIGHT: {RECEIVER, strand}, other_light: set()}, mode)

    def test_restricted_light_includes_each_dag_instance_prim(self):
        trees = ("|Tree|TreeShape", "|Forest|TreeInst1|TreeShape", "|Forest|TreeInst2|TreeShape")
        unlinked = "|Forest|Other|TreeShape"
        self.dag.update(dict.fromkeys((*trees, unlinked), "mesh"))
        self.cmds.listRelatives.side_effect = lambda parent, **_: [
            path for path in self.dag if path.rsplit("|", 1)[0] == parent
        ]
        self.sets["initialShadingGroup"].append("Tree|TreeShape")
        self.add_rule("ignore", 1, LIGHT, "Set")
        self.cmds.lightlink.return_value = ["TreeInst1|TreeShape", trees[2]]
        geometry = dict.fromkeys((RECEIVER, BLOCKER, *trees, unlinked), "Mesh")
        closure = self.closure(shapes=geometry)
        self.assertEqual(closure, {LIGHT: set(trees)})

        warnings, _, collection = self.export_light_links(geometry, closure)
        self.assertEqual(warnings, [])
        collection.CreateIncludeRootAttr.assert_called_once_with(False)
        collection.CreateIncludesRel.return_value.SetTargets.assert_called_once_with([
            PurePosixPath("/Forest/TreeInst1"), PurePosixPath("/Forest/TreeInst2"), PurePosixPath("/Tree"),
        ])

    def test_light_ignore_overrides_default_set_and_query(self):
        self.add_rule("ignore", 3, LIGHT, "Receiver")
        self.assertEqual(self.closure(), {LIGHT: {BLOCKER}})
        self.assertEqual(self.warnings(), [])

    def test_link_and_ignore_resolve_nested_sets_and_components(self):
        self.sets.update({"defaultLightSet": [], "KeyLights": ["NestedLights"], "NestedLights": [LIGHT],
                          "FilmSet": ["Set"], "Mask": [f"{RECEIVER}.f[0]"]})
        self.add_rule("link", 4, "KeyLights", "FilmSet", linker="referencedLinker")
        self.add_rule("ignore", 8, "KeyLights", "Mask", linker="referencedLinker")
        self.cmds.lightlink.return_value = ["FilmSet"]
        self.assertEqual(self.closure(), {LIGHT: {BLOCKER}})
        self.assertEqual(self.warnings(enable_shadows=False), [
            f"Component light links were widened to whole shapes ({RECEIVER}.f[0])",
        ])

    def test_face_include_widens_to_the_receiver_shape(self):
        self.sets.update({"defaultLightSet": [], "FaceSet": [f"{RECEIVER}.f[4]"]})
        self.add_rule("link", 1, LIGHT, "FaceSet")
        self.cmds.lightlink.return_value = []
        self.assertEqual(self.closure(), {LIGHT: {RECEIVER}})
        self.assertEqual(self.warnings(enable_shadows=False), [
            f"Component light links were widened to whole shapes ({RECEIVER}.f[4])",
        ])

    def test_empty_illumination_after_removing_default_membership(self):
        self.sets["defaultLightSet"] = []
        self.cmds.lightlink.return_value = None
        self.assertEqual(self.closure(), {LIGHT: set()})
        self.assertEqual(self.warnings(enable_shadows=False), [])

    def test_nondefault_light_explicitly_linked_to_every_shape(self):
        self.sets["defaultLightSet"] = []
        self.add_rule("link", 3, LIGHT, "initialShadingGroup")
        self.add_rule("shadowLink", 7, LIGHT, "initialShadingGroup")
        self.cmds.lightlink.return_value = []
        self.assertEqual(self.warnings(), [])

    def test_shadow_only_and_non_casting_blocker(self):
        self.sets["Blockers"] = ["Blocker"]
        self.add_rule("shadowIgnore", 5, LIGHT, "Blockers")
        self.assertEqual(self.shadows(), {LIGHT: {RECEIVER}})
        self.assertEqual(self.shadows(enable_shadows=False), {LIGHT: set()})
        self.assertEqual(self.warnings(), [])
        self.attrs[f"{BLOCKER}.castsShadows"] = False
        self.assertEqual(self.shadows(), {LIGHT: {RECEIVER}})
        self.attrs[f"{RECEIVER}.castsShadows"] = False
        self.assertEqual(self.shadows(), {LIGHT: set()})

    def test_mtoa_none_ignores_links_and_follows_disabled_illumination(self):
        self.registered.add("aiVolume")
        self.add_rule("ignore", 1, LIGHT, RECEIVER)
        self.add_rule("shadowIgnore", 1, LIGHT, BLOCKER)
        self.attrs.update({"defaultArnoldRenderOptions.lightLinking": 0, "defaultArnoldRenderOptions.shadowLinking": 0})
        self.assertEqual(self.closure(), {LIGHT: {RECEIVER, BLOCKER}})
        self.assertEqual(self.shadows(), {LIGHT: {RECEIVER, BLOCKER}})
        self.attrs["defaultArnoldRenderOptions.shadowLinking"] = 1
        self.assertEqual(self.shadows(), {LIGHT: {RECEIVER, BLOCKER}})
        self.cmds.lightlink.assert_not_called()
        self.attrs["defaultArnoldRenderOptions.shadowLinking"] = 2
        self.assertEqual(self.shadows(), {LIGHT: {RECEIVER}})

    def test_mtoa_shadows_follow_light_links(self):
        self.registered.add("aiVolume")
        self.attrs.update({"defaultArnoldRenderOptions.lightLinking": 1, "defaultArnoldRenderOptions.shadowLinking": 1})
        self.add_rule("ignore", 1, LIGHT, RECEIVER)
        self.add_rule("shadowIgnore", 1, LIGHT, BLOCKER)
        self.assertEqual(self.shadows(), {LIGHT: {BLOCKER}})
        self.attrs[f"{BLOCKER}.castsShadows"] = False
        self.assertEqual(self.shadows(), {LIGHT: set()})

    def test_maya_shadow_defaults_and_emissive_meshes(self):
        mesh_light = "|MeshLight|MeshLightShape"
        ordinary_mesh = "|Emissive|EmissiveShape"
        unlinked = "|Lighting|Unlinked|UnlinkedShape"
        non_casting = "|Lighting|Disabled|DisabledShape"
        self.dag.update({mesh_light: "mesh", ordinary_mesh: "mesh",
                         unlinked: "pointLight", non_casting: "pointLight"})
        self.attrs[f"{non_casting}.aiCastShadows"] = False
        self.add_rule("shadowIgnore", 1, ordinary_mesh, RECEIVER)
        self.add_rule("shadowLink", 2, mesh_light, BLOCKER)
        self.add_rule("shadowIgnore", 3, non_casting, RECEIVER)
        lights = (LIGHT, mesh_light, ordinary_mesh, unlinked, non_casting)
        self.assertEqual(self.shadows(lights=lights, emissive_meshes={ordinary_mesh}), {
            LIGHT: {RECEIVER, BLOCKER}, mesh_light: {BLOCKER}, ordinary_mesh: {BLOCKER},
            # A light with aiCastShadows off gets its restriction like any other (here: outside defaultLightSet,
            # no shadow rows, so no blockers); its own flag turns its shadows off. The restriction then does not
            # depend on an animated aiCastShadows.
            unlinked: set(), non_casting: set(),
        })
        self.linkers["lightLinker1"] = []
        self.add_rule("shadowIgnore", 1, LIGHT, BLOCKER)
        self.assertEqual(self.shadows(lights=(LIGHT, unlinked)), {LIGHT: {RECEIVER}, unlinked: set()})

    def test_point_instancer_links_resolve_source_rows_with_the_source_hidden(self):
        crowd = "|Crowd"
        particles = "|Positions|PositionsShape"
        prototype = "/Crowd/Prototypes/Receiver_0"
        self.dag.update({crowd: "instancer", particles: "particle"})
        self.sets["initialParticleSE"] = [particles]
        self.add_rule("link", 1, "defaultLightSet", "initialParticleSE")
        self.add_rule("shadowLink", 1, "defaultLightSet", "initialParticleSE")
        self.add_rule("ignore", 1, LIGHT, crowd)
        self.add_rule("shadowIgnore", 1, LIGHT, crowd)
        self.add_rule("ignore", 2, LIGHT, particles)
        self.add_rule("shadowIgnore", 2, LIGHT, particles)
        args = {"shapes": (BLOCKER, particles), "prototype_sources": {prototype: {RECEIVER}}}
        self.assertEqual(self.closure(**args), {LIGHT: {BLOCKER, prototype}})
        self.assertEqual(self.shadows(**args), {LIGHT: {BLOCKER, prototype}})
        self.cmds.lightlink.assert_not_called()
        self.add_rule("ignore", 3, LIGHT, "Receiver")
        self.add_rule("shadowIgnore", 3, LIGHT, RECEIVER)
        self.assertEqual(self.closure(**args), {LIGHT: {BLOCKER}})
        self.assertEqual(self.shadows(**args), {LIGHT: {BLOCKER}})

    def test_prototype_blockers_resolve_casts_shadows_on_the_source(self):
        prototype = "/Crowd/Prototypes/Receiver_0"
        args = {"shapes": (BLOCKER,), "prototype_sources": {prototype: {RECEIVER}}}
        self.registered.add("aiVolume")
        self.attrs[f"{RECEIVER}.castsShadows"] = False
        for mode in (0, 1, 2):
            with self.subTest(mode=mode):
                self.attrs["defaultArnoldRenderOptions.shadowLinking"] = mode
                self.assertEqual(self.closure(**args), {LIGHT: {BLOCKER, prototype}})
                self.assertEqual(self.shadows(**args), {LIGHT: {BLOCKER}})

    def test_settings_cycles_ignores_do_not_warn_per_render(self):
        # Their controls left Render Settings with MoonRay; silica_maya names them once when it migrates the scene.
        self.assertEqual(set(DEFAULTS), set(cycles_render.IGNORED_SETTINGS))
        for attr, (default, value) in DEFAULTS.items():
            with self.subTest(attr=attr):
                self.assertEqual(cycles_render.IGNORED_SETTINGS[attr], default)
                self.attrs = {f"silicaGlobals.{attr}": value}
                self.cmds.getAttr.side_effect = lambda plug, **_: self.attrs[plug]
                self.assertEqual(self.warnings(), [])
                self.assertEqual(cycles_render.ignored_settings(self.cmds, "silicaGlobals"), [f"{attr}={value!r}"])
                self.attrs = {f"silicaGlobals.{attr}": default}
                self.cmds.getAttr.side_effect = lambda plug, **_: self.attrs[plug]
                self.assertEqual(cycles_render.ignored_settings(self.cmds, "silicaGlobals"), [])

    def test_default_links_use_one_shape_listing_and_skip_lightlink(self):
        for index in range(30):
            path = f"|Set|N{index}|N{index}Shape"
            self.dag[path] = "mesh"
            self.sets["initialShadingGroup"].append(path)
        self.cmds.ls.reset_mock()
        self.assertEqual(self.warnings(), [])
        self.cmds.lightlink.assert_not_called()
        shape_lists = [call for call in self.cmds.ls.call_args_list
                       if call.kwargs.get("shapes") and "type" not in call.kwargs and not call.args]
        self.assertEqual(shape_lists, [mock.call(dag=True, shapes=True, long=True, allPaths=True)])
        self.assertLessEqual(self.cmds.ls.call_count, 12)

    def test_default_rows_to_new_shading_groups_share_one_set_per_relation(self):
        """Maya adds a defaultLightSet row for each new shading group: such rows still skip the per-light walk,
        and every light shares one set (finding 7: 5,000 meshes x 200 lights)."""
        extra, fill = "|Set|Extra|ExtraShape", "|Lighting|Fill|FillShape"
        self.dag.update({extra: "mesh", fill: "pointLight"})
        self.sets["defaultLightSet"].append(fill.rsplit("|", 1)[0])
        self.sets["initialShadingGroup"] = [RECEIVER]
        self.sets["blinn1SG"] = [BLOCKER, extra]
        self.groups.append("blinn1SG")
        self.add_rule("link", 1, "defaultLightSet", "blinn1SG")
        self.add_rule("shadowLink", 1, "defaultLightSet", "blinn1SG")
        lights, shapes = (LIGHT, fill), (RECEIVER, BLOCKER, extra)
        closure = self.closure(lights=lights, shapes=shapes)
        self.assertEqual(closure, dict.fromkeys(lights, set(shapes)))
        self.assertIs(closure[LIGHT], closure[fill])
        shadows = self.shadows(lights=lights, shapes=shapes)  # MtoA unloaded: Maya's shadow links (mode 2)
        self.assertEqual(shadows, dict.fromkeys(lights, set(shapes)))
        self.assertIs(shadows[LIGHT], shadows[fill])
        self.cmds.lightlink.assert_not_called()
        self.registered.add("aiVolume")  # MtoA loaded: Follows Light Linking reuses the illumination sets
        self.attrs.update({"defaultArnoldRenderOptions.lightLinking": 1, "defaultArnoldRenderOptions.shadowLinking": 1})
        reused = self.shadows(lights=lights, shapes=shapes, illumination=closure)
        self.assertEqual(reused, dict.fromkeys(lights, set(shapes)))
        self.assertIs(reused[LIGHT], reused[fill])

    def test_default_rows_fast_path_keeps_every_exclusion(self):
        extra = "|Set|Extra|ExtraShape"
        self.dag[extra] = "mesh"
        self.cmds.lightlink.return_value = [RECEIVER, BLOCKER]
        shapes = (RECEIVER, BLOCKER, extra)
        # A shape no row reaches: still queried, still excluded from illumination and (mode 2) shadows.
        self.assertEqual(self.closure(shapes=shapes), {LIGHT: {RECEIVER, BLOCKER}})
        self.assertEqual(self.shadows(shapes=shapes), {LIGHT: {RECEIVER, BLOCKER}})
        # A shadow ignore row takes the walk.
        self.sets["initialShadingGroup"].append(extra)
        self.add_rule("shadowIgnore", 0, LIGHT, BLOCKER)
        self.assertEqual(self.shadows(shapes=shapes), {LIGHT: {RECEIVER, extra}})
        # No shadow rows at all: every default light keeps every blocker (MtoA's rule), as the walk gives.
        self.linkers = {"lightLinker1": []}
        self.add_rule("link", 0, "defaultLightSet", "initialShadingGroup")
        self.assertEqual(self.shadows(shapes=shapes), {LIGHT: set(shapes)})

    def test_shape_outside_the_default_groups_is_still_excluded(self):
        orphan = "|Set|Orphan|OrphanShape"
        self.dag[orphan] = "mesh"
        self.cmds.lightlink.return_value = [RECEIVER, BLOCKER]
        self.assertEqual(self.closure(shapes=(RECEIVER, BLOCKER, orphan)), {LIGHT: {RECEIVER, BLOCKER}})
        self.cmds.lightlink.assert_called_once_with(query=True, light=LIGHT, sets=False, shapes=True,
                                                    transforms=False, hierarchy=False)

    def test_default_member_skips_lightlink_while_create_node_light_is_queried(self):
        other = "|Lighting|Extra|ExtraShape"
        self.dag[other] = "pointLight"
        self.cmds.lightlink.return_value = []
        self.assertEqual(self.closure(lights=(LIGHT, other)), {LIGHT: {BLOCKER, RECEIVER}, other: set()})
        self.cmds.lightlink.assert_called_once_with(query=True, light=other, sets=False, shapes=True,
                                                    transforms=False, hierarchy=False)

    def test_author_light_collections_on_exported_paths(self):
        try:
            from pxr import Sdf, Usd, UsdGeom, UsdLux
        except ImportError:
            self.skipTest("OpenUSD Python bindings unavailable")

        curve = "|Set|ns:Multiple|CurveShape"
        self.dag[curve] = "nurbsCurve"
        self.dag["|Set|ns:Multiple|OtherShape"] = "mesh"
        self.cmds.listRelatives.side_effect = self.relatives
        stage = Usd.Stage.CreateInMemory()
        paths = {RECEIVER: Sdf.Path("/Set/Receiver"), BLOCKER: Sdf.Path("/Set/Blocker"),
                 curve: Sdf.Path("/Set/ns_Multiple/CurveShape")}
        for shape, path in paths.items():
            self.assertEqual(cycles_render._usd_path_of(self.cmds, shape), str(path))
            schema = UsdGeom.BasisCurves if shape == curve else UsdGeom.Mesh
            schema.Define(stage, path)
        key = UsdLux.DistantLight.Define(stage, "/Key").GetPrim()
        dome = UsdLux.DomeLight.Define(stage, "/Dome").GetPrim()
        rim = UsdLux.SphereLight.Define(stage, "/Rim").GetPrim()
        full = UsdLux.RectLight.Define(stage, "/Full").GetPrim()
        mesh = UsdGeom.Mesh.Define(stage, "/MeshEmitter").GetPrim()
        fallback = UsdLux.DistantLight.Define(stage, "/NoFallbackSky")
        fallback.CreateIntensityAttr(0.0)
        shapes = set(paths)
        # Use a second stage receiver to exercise the shorter exclusion form despite the mesh emitter.
        extra = "|Set|Extra|ExtraShape"
        self.dag[extra] = "mesh"
        shapes.add(extra)
        paths[extra] = Sdf.Path(cycles_render._usd_path_of(self.cmds, extra))
        UsdGeom.Mesh.Define(stage, paths[extra])
        emitters = {LIGHT: key.GetPath(), "dome": dome.GetPath(), "rim": rim.GetPath(),
                    "full": full.GetPath(), "mesh": mesh.GetPath()}
        closure = {LIGHT: {RECEIVER}, "dome": shapes - {BLOCKER}, "rim": set(),
                   "full": shapes, "mesh": {curve}}
        cycles_render.author_light_collections(self.cmds, stage, closure, emitters, shapes, shadow_closure=closure)

        cases = (
            (UsdLux.LightAPI(key).GetLightLinkCollectionAPI(), False, [paths[RECEIVER]], []),
            (UsdLux.LightAPI(dome).GetLightLinkCollectionAPI(), True, [], [paths[BLOCKER], mesh.GetPath()]),
            (UsdLux.LightAPI(rim).GetLightLinkCollectionAPI(), False, [], []),
            (Usd.CollectionAPI.Get(mesh, "lightLink"), False, [paths[curve]], []),
            (UsdLux.LightAPI(key).GetShadowLinkCollectionAPI(), False, [paths[RECEIVER], mesh.GetPath()], []),
            (UsdLux.LightAPI(dome).GetShadowLinkCollectionAPI(), True, [], [paths[BLOCKER]]),
            (Usd.CollectionAPI.Get(mesh, "shadowLink"), False, [paths[curve], mesh.GetPath()], []),
        )
        for collection, include_root, includes, excludes in cases:
            with self.subTest(collection=collection.GetPrim().GetPath()):
                self.assertEqual(collection.GetIncludeRootAttr().Get(), include_root)
                self.assertEqual(collection.GetIncludesRel().GetTargets(), sorted(includes))
                self.assertEqual(collection.GetExcludesRel().GetTargets(), sorted(excludes))
                query = collection.ComputeMembershipQuery()
                for path in (*paths.values(), mesh.GetPath()):
                    self.assertEqual(query.IsPathIncluded(path), path not in excludes if include_root else path in includes)
        for prim in (full, fallback.GetPrim()):
            self.assertFalse(UsdLux.LightAPI(prim).GetLightLinkCollectionAPI()
                             .GetIncludeRootAttr().HasAuthoredValueOpinion())
            self.assertFalse(UsdLux.LightAPI(prim).GetShadowLinkCollectionAPI()
                             .GetIncludeRootAttr().HasAuthoredValueOpinion())
        self.assertEqual(cycles_render._stage_link_warnings(stage, True, None), [])

    def relatives(self, parent, shapes=False, **_):
        """Direct children in the fake DAG."""
        return [path for path, kind in self.dag.items()
                if path.rsplit("|", 1)[0] == parent and (kind != "transform" or not shapes)]

    def point_instancer_stage(self, input_shapes, rendered_shapes):
        try:
            from pxr import Usd, UsdGeom, UsdLux
        except ImportError:
            self.skipTest("OpenUSD Python bindings unavailable")

        stage = Usd.Stage.CreateInMemory()
        light = UsdLux.LightAPI(UsdLux.DistantLight.Define(stage, "/Key").GetPrim())
        instancer = UsdGeom.PointInstancer.Define(stage, "/Crowd")
        self.dag["|Crowd"] = "instancer"
        self.cmds.listRelatives.side_effect = self.relatives
        inputs = [shape.rsplit("|", 1)[0] for shape in input_shapes]
        # Maya's instancer: input objects on inputHierarchy[i] (instancer -q -object gave False in Maya 2027).
        self.attrs["|Crowd.inputHierarchy"] = list(range(len(inputs)))
        for index, source in enumerate(inputs):
            self.linkers[f"|Crowd.inputHierarchy[{index}]"] = [source]
        targets = [UsdGeom.Mesh.Define(stage, f"/Crowd/Prototypes/{source.rsplit('|', 1)[-1]}_{i}").GetPath()
                   for i, source in enumerate(inputs)]
        instancer.CreatePrototypesRel().SetTargets(targets)
        instancer.CreateProtoIndicesAttr(list(range(len(targets))))
        instancer.CreatePositionsAttr([(float(i), 0, 0) for i in range(len(targets))])
        for shape in rendered_shapes:
            UsdGeom.Mesh.Define(stage, cycles_render._usd_path_of(self.cmds, shape))
        sources = cycles_render._point_instancer_link_sources(self.cmds, "|Crowd", instancer.GetPrim())
        self.assertEqual(sources, {str(path): {shape} for path, shape in zip(targets, input_shapes)})
        return stage, light, targets, sources

    def test_prototypes_take_their_source_material(self):
        # MayaUSD leaves the prototype copy unbound; Cycles then used its default surface (2x too bright).
        try:
            from pxr import UsdShade
        except ImportError:
            self.skipTest("OpenUSD Python bindings unavailable")

        for visible in (True, False):
            with self.subTest(visible=visible):
                stage, _, (prototype,), sources = self.point_instancer_stage([RECEIVER], {RECEIVER} if visible else set())
                material = UsdShade.Material.Define(stage, "/Materials/initialShadingGroup")
                if visible:  # the exported source carries MayaUSD's binding
                    UsdShade.MaterialBindingAPI.Apply(
                        stage.GetPrimAtPath(cycles_render._usd_path_of(self.cmds, RECEIVER))).Bind(material)
                links = self.cmds.listConnections.side_effect
                self.cmds.listConnections.side_effect = (
                    lambda plug, **kwargs: ["initialShadingGroup"] if plug.endswith(".instObjGroups")
                    else links(plug, **kwargs))
                self.assertEqual(cycles_render._bind_prototype_materials(self.cmds, stage, sources), [])
                bound = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(prototype)).GetDirectBinding().GetMaterial()
                self.assertEqual(bound.GetPath(), material.GetPath())
                self.cmds.listConnections.side_effect = links

    def test_compound_prototypes_map_and_bind_each_source_shape(self):
        # One instancer input with two shapes (a referenced asset: namespaced). MayaUSD writes an Xform
        # prototype with one mesh per shape, ':' as '_'. Each mesh maps to its own source shape (its own links
        # and castsShadows) and takes that shape's material.
        try:
            from pxr import Usd, UsdGeom, UsdShade
        except ImportError:
            self.skipTest("OpenUSD Python bindings unavailable")
        for namespace in ("", "asset:"):
            with self.subTest(namespace=namespace):
                source = f"|{namespace}Lamp"
                shapes = {f"{source}|{namespace}BaseShape": "BaseSG", f"{source}|{namespace}ShadeShape": "ShadeSG"}
                self.dag.update({source: "transform", **dict.fromkeys(shapes, "mesh"), "|Crowd": "instancer"})
                self.cmds.listRelatives.side_effect = self.relatives
                self.attrs["|Crowd.inputHierarchy"] = [0]
                self.linkers["|Crowd.inputHierarchy[0]"] = [source]
                stage = Usd.Stage.CreateInMemory()
                instancer = UsdGeom.PointInstancer.Define(stage, "/Crowd")
                root = UsdGeom.Xform.Define(stage, f"/Crowd/Prototypes/{namespace.replace(':', '_')}Lamp_0").GetPath()
                instancer.CreatePrototypesRel().SetTargets([root])
                meshes = {shape: UsdGeom.Mesh.Define(stage, root.AppendChild(
                    shape.rsplit("|", 1)[-1].replace(":", "_"))).GetPath() for shape in shapes}
                UsdGeom.Mesh.Define(stage, root.AppendChild("Extra"))  # no Maya source
                sources = cycles_render._point_instancer_link_sources(self.cmds, "|Crowd", instancer.GetPrim())
                self.assertEqual(sources, {str(path): {shape} for shape, path in meshes.items()})
                materials = {sg: UsdShade.Material.Define(stage, f"/Materials/{sg}") for sg in shapes.values()}
                links = self.cmds.listConnections.side_effect
                self.cmds.listConnections.side_effect = (
                    lambda plug, **kwargs: [shapes[plug.split(".")[0]]] if plug.endswith(".instObjGroups")
                    else links(plug, **kwargs))
                try:
                    warnings = cycles_render._bind_prototype_materials(self.cmds, stage, sources)
                finally:
                    self.cmds.listConnections.side_effect = links
                for shape, path in meshes.items():
                    bound = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(path)).GetDirectBinding()
                    self.assertEqual(bound.GetMaterialPath(), materials[shapes[shape]].GetPath())
                self.assertEqual(len(warnings), 1)
                self.assertIn(str(root.AppendChild("Extra")), warnings[0])
                for shape in shapes:
                    del self.dag[shape]

    def test_prototype_with_own_mesh_and_child_keeps_per_mesh_binding_flags_and_links(self):
        try:
            from pxr import Usd, UsdGeom, UsdLux, UsdShade
        except ImportError:
            self.skipTest("OpenUSD Python bindings unavailable")
        from cycles_materials import _bound_material

        base = "|SrcLamp|SrcLampShape"
        shade = "|SrcLamp|SrcLampShade|SrcLampShadeShape"
        self.dag.update({"|SrcLamp": "transform", base: "mesh", "|SrcLamp|SrcLampShade": "transform",
                         shade: "mesh", "|Crowd": "instancer"})
        self.cmds.listRelatives.side_effect = self.relatives
        self.attrs.update({"|Crowd.inputHierarchy": [0], f"{base}.castsShadows": False})
        self.linkers["|Crowd.inputHierarchy[0]"] = ["|SrcLamp"]
        self.linkers[f"{shade}.instObjGroups"] = ["ShadeSG"]
        self.sets["ShadeSG"] = [shade]
        self.add_rule("ignore", 1, LIGHT, base)
        self.add_rule("link", 2, "defaultLightSet", "ShadeSG")

        stage = Usd.Stage.CreateInMemory()
        instancer = UsdGeom.PointInstancer.Define(stage, "/Crowd")
        root = UsdGeom.Xform.Define(stage, "/Crowd/Prototypes/SrcLamp_0").GetPrim()
        instancer.CreatePrototypesRel().SetTargets([root.GetPath()])
        base_mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild("SrcLampShape")).GetPrim()
        shade_mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild("SrcLampShade")).GetPrim()
        base_source = UsdGeom.Mesh.Define(stage, "/SrcLamp/SrcLampShape").GetPrim()
        base_material = UsdShade.Material.Define(stage, "/Materials/BaseSG")
        shade_material = UsdShade.Material.Define(stage, "/Materials/ShadeSG")
        UsdShade.MaterialBindingAPI.Apply(base_source).Bind(base_material)
        exported, material = _bound_material(self.cmds, stage, ["|SrcLamp"])
        self.assertTrue(exported)
        self.assertEqual(material.GetPath(), base_material.GetPath())
        self.assertEqual(_bound_material(self.cmds, stage, [shade]), (False, None))

        sources = cycles_render._point_instancer_link_sources(self.cmds, "|Crowd", instancer.GetPrim())
        self.assertEqual(sources, {str(base_mesh.GetPath()): {base}, str(shade_mesh.GetPath()): {shade}})
        self.assertEqual(cycles_render._bind_prototype_materials(self.cmds, stage, sources), [])
        for mesh, material in ((base_mesh, base_material), (shade_mesh, shade_material)):
            self.assertEqual(UsdShade.MaterialBindingAPI(mesh).GetDirectBinding().GetMaterialPath(), material.GetPath())

        maya_scene = SimpleNamespace(is_mesh_light=lambda *_: False, render_stats=lambda _: {},
                                     is_shadow_catcher_shader=lambda _: False, is_holdout=lambda *_: False)
        with (mock.patch.dict(sys.modules, {"maya_scene": maya_scene}),
              mock.patch.object(cycles_render, "_face_shaders", return_value=["lambert1"])):
            cycles_render._author_object_flags(self.cmds, stage, prototype_sources=sources)
        flag = "primvars:" + cycles_render.VISIBILITY_PRIMVAR.format("shadow")
        self.assertIs(base_mesh.GetAttribute(flag).Get(), False)
        self.assertFalse(root.HasAttribute(flag))
        self.assertFalse(shade_mesh.HasAttribute(flag))

        key = UsdLux.DistantLight.Define(stage, "/Key")
        closure = self.closure(shapes={base}, prototype_sources=sources)
        cycles_render.author_light_collections(self.cmds, stage, closure, {LIGHT: key.GetPath()}, {base},
                                              prototype_sources=sources)
        query = UsdLux.LightAPI(key.GetPrim()).GetLightLinkCollectionAPI().ComputeMembershipQuery()
        self.assertFalse(query.IsPathIncluded(base_mesh.GetPath()))
        self.assertFalse(query.IsPathIncluded(root.GetPath()))
        self.assertTrue(query.IsPathIncluded(shade_mesh.GetPath()))

    def test_export_single_prototype_links_with_visible_and_hidden_sources(self):
        default_rows = self.linkers["lightLinker1"].copy()
        for linked, visible in ((True, True), (False, True), (False, False)):
            with self.subTest(linked=linked, visible=visible):
                shapes = {RECEIVER, BLOCKER} if visible else {BLOCKER}
                self.linkers["lightLinker1"] = default_rows.copy()
                stage, key, (prototype,), sources = self.point_instancer_stage([RECEIVER], shapes)
                if not linked:
                    self.add_rule("ignore", 1, LIGHT, "Receiver")
                    self.add_rule("shadowIgnore", 1, LIGHT, RECEIVER)
                closure = self.closure(shapes=shapes, prototype_sources=sources)
                shadows = self.shadows(shapes=shapes, prototype_sources=sources)
                expected = {LIGHT: shapes | {str(prototype)} if linked else {BLOCKER}}
                self.assertEqual(closure, expected)
                self.assertEqual(shadows, expected)
                cycles_render.author_light_collections(self.cmds, stage, closure, {LIGHT: key.GetPrim().GetPath()}, shapes,
                                                      prototype_sources=sources, shadow_closure=shadows)
                for collection in (key.GetLightLinkCollectionAPI(), key.GetShadowLinkCollectionAPI()):
                    self.assertEqual(collection.GetIncludeRootAttr().HasAuthoredValueOpinion(), not linked)
                    query = collection.ComputeMembershipQuery()
                    self.assertEqual(query.IsPathIncluded(prototype), linked)
                    self.assertTrue(query.IsPathIncluded(cycles_render._usd_path_of(self.cmds, BLOCKER)))

    def test_export_two_prototypes_keeps_only_the_linked_one_for_each_shadow_mode(self):
        ground = "|Ground|GroundShape"
        self.dag[ground] = "mesh"
        self.sets["initialShadingGroup"].append(ground)
        self.registered.add("aiVolume")
        self.add_rule("ignore", 1, LIGHT, RECEIVER)
        self.add_rule("shadowIgnore", 1, LIGHT, BLOCKER)
        for mode in (1, 2):
            with self.subTest(mode=mode):
                self.attrs["defaultArnoldRenderOptions.shadowLinking"] = mode
                stage, key, (receiver, blocker), sources = self.point_instancer_stage([RECEIVER, BLOCKER], {ground})
                closure = self.closure(shapes={ground}, prototype_sources=sources)
                shadows = self.shadows(shapes={ground}, prototype_sources=sources)
                # The export reuses the illumination closure (mode 1) and the castsShadows read: same result.
                casting = cycles_render._shadow_blockers(self.cmds, {ground, RECEIVER, BLOCKER})
                self.assertEqual(self.shadows(shapes={ground}, prototype_sources=sources, illumination=closure,
                                              casting=casting), shadows)
                self.assertEqual(closure, {LIGHT: {ground, str(blocker)}})
                self.assertEqual(shadows, {LIGHT: {ground, str(blocker if mode == 1 else receiver)}})
                cycles_render.author_light_collections(self.cmds, stage, closure, {LIGHT: key.GetPrim().GetPath()}, {ground},
                                                      prototype_sources=sources, shadow_closure=shadows)
                for collection, excluded in ((key.GetLightLinkCollectionAPI(), receiver),
                                             (key.GetShadowLinkCollectionAPI(), receiver if mode == 1 else blocker)):
                    # An excluded prototype forces explicit includes: a root-based collection would hold the
                    # instancer, and hdCycles adds the instancer's categories to every instance.
                    self.assertFalse(collection.GetIncludeRootAttr().Get())
                    self.assertEqual(collection.GetExcludesRel().GetTargets(), [])
                    self.assertNotIn(excluded, collection.GetIncludesRel().GetTargets())
                    self.assertNotIn(excluded.GetParentPath().GetParentPath(), collection.GetIncludesRel().GetTargets())
                    query = collection.ComputeMembershipQuery()
                    for path in (receiver, blocker):
                        self.assertEqual(query.IsPathIncluded(path), path != excluded)

    def test_follows_light_linking_reuse_skips_prototypes_with_several_sources(self):
        """Two Maya sources sharing one prototype path (names that collide after sanitizing): one is lit but casts
        no shadow, the other casts but is unlit. The walk drops the prototype; the reuse must not keep it."""
        ground = "|Ground|GroundShape"
        self.dag[ground] = "mesh"
        self.sets["initialShadingGroup"].append(ground)
        self.registered.add("aiVolume")
        self.attrs.update({"defaultArnoldRenderOptions.lightLinking": 1, "defaultArnoldRenderOptions.shadowLinking": 1,
                           f"{RECEIVER}.castsShadows": False})
        self.add_rule("ignore", 1, LIGHT, BLOCKER)
        prototype = "/Crowd/Prototypes/Panel_0"
        sources = {prototype: {RECEIVER, BLOCKER}}
        closure = self.closure(shapes={ground}, prototype_sources=sources)
        self.assertEqual(closure, {LIGHT: {ground, prototype}})
        walk = self.shadows(shapes={ground}, prototype_sources=sources)
        self.assertEqual(walk, {LIGHT: {ground}})
        casting = cycles_render._shadow_blockers(self.cmds, {ground, RECEIVER, BLOCKER})
        self.assertEqual(self.shadows(shapes={ground}, prototype_sources=sources, illumination=closure,
                                      casting=casting), walk)

    def test_instancers_sharing_a_source_list_its_shapes_once(self):
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("OpenUSD Python bindings unavailable")
        source, shape = "|Src", "|Src|SrcShape"
        self.dag.update({source: "transform", shape: "mesh", "|CrowdA": "instancer", "|CrowdB": "instancer"})
        self.cmds.listRelatives.side_effect = self.relatives
        stage = Usd.Stage.CreateInMemory()
        cache, found = {}, {}
        for name in ("CrowdA", "CrowdB"):
            self.attrs[f"|{name}.inputHierarchy"] = [0]
            self.linkers[f"|{name}.inputHierarchy[0]"] = [source]
            instancer = UsdGeom.PointInstancer.Define(stage, f"/{name}")
            mesh = UsdGeom.Mesh.Define(stage, f"/{name}/Prototypes/Src_0")
            instancer.CreatePrototypesRel().SetTargets([mesh.GetPath()])
            found.update(cycles_render._point_instancer_link_sources(self.cmds, f"|{name}", instancer.GetPrim(), cache))
        self.assertEqual(found, {"/CrowdA/Prototypes/Src_0": {shape}, "/CrowdB/Prototypes/Src_0": {shape}})
        listings = [call for call in self.cmds.ls.call_args_list if call.args == (source,) and call.kwargs.get("dag")]
        self.assertEqual(len(listings), 1)

    def test_export_prototype_of_noncasting_source_has_shadow_visibility_off(self):
        stage, _, (prototype,), sources = self.point_instancer_stage([RECEIVER], set())
        self.attrs[f"{RECEIVER}.castsShadows"] = False
        with mock.patch.dict(sys.modules, {"maya_scene": SimpleNamespace(is_mesh_light=lambda *_: False)}):
            self.assertEqual(cycles_render._author_object_flags(self.cmds, stage, prototype_sources=sources), (1, []))
        prim = stage.GetPrimAtPath(prototype)
        self.assertIs(prim.GetAttribute("primvars:cycles:visibility:shadow").Get(), False)

    def export_light_links(self, geometry, closure, *, prototype_sources=None, shadow_closure=None, casts=True):
        class UsdPath(PurePosixPath):
            def GetPrefixes(self):
                return (self, *self.parents)

        usd = mock.Mock()
        lux = mock.Mock()
        self.light_api = lux.LightAPI.return_value
        lux.ShadowAPI.return_value.GetShadowEnableAttr.return_value.Get.return_value = casts
        stage = mock.Mock()
        prims = {}
        for maya_path, kind in geometry.items():
            path = UsdPath(maya_path if maya_path.startswith("/") else cycles_render._usd_path_of(self.cmds, maya_path))
            prims[path] = mock.Mock(GetTypeName=mock.Mock(return_value=kind), GetPath=mock.Mock(return_value=path))
        stage.Traverse.return_value = list(prims.values())
        emitters = {light: UsdPath("/" + light.rsplit("|", 1)[-1]) for light in closure}
        light_prims = {path: mock.Mock(GetTypeName=mock.Mock(return_value="SphereLight")) for path in emitters.values()}
        stage.GetPrimAtPath.side_effect = (prims | light_prims).get
        warnings = []
        pxr = SimpleNamespace(Sdf=SimpleNamespace(Path=UsdPath), Usd=usd, UsdLux=lux)
        shapes = {path for path, kind in geometry.items() if kind != "PointInstancer" and not path.startswith("/")}
        with mock.patch.dict(sys.modules, {"pxr": pxr}):
            cycles_render.author_light_collections(self.cmds, stage, closure, emitters, shapes,
                                                  prototype_sources=prototype_sources,
                                                  shadow_closure=shadow_closure, warnings=warnings)
        return warnings, stage, lux.LightAPI.return_value.GetLightLinkCollectionAPI.return_value

    def test_export_overflow_keeps_larger_combinations_then_first_usd_paths(self):
        prototype = "/ZCrowd/Prototypes/Receiver_0"
        singletons = {f"|R{i:03}": {f"Key{i:03}"} for i in range(63)} | {prototype: {"Key063"}}
        popular = {"|ZOne": {"ZKey", "Accent"}, "|ZTwo": {"ZKey", "Accent"}}
        # /AEmpty is lit by no restricted light: it shares set 0 with the overflow, so it is named as relit.
        for count, expected in ((62, []), (64, [
            f"Cycles light linking exceeds 63 receiver sets. All lights illuminate: /R062, {prototype}. "
            "Objects no restricted light illuminates are lit by every light too: /AEmpty",
        ])):
            with self.subTest(count=count):
                by_receiver = {"|AEmpty": set(), **dict(list(singletons.items())[:count]), **popular}
                shapes = set(by_receiver)
                closure = {light: {shape for shape, lights in by_receiver.items() if light in lights}
                           for light in sorted(set().union(*by_receiver.values()), reverse=True)}
                closure["Unrestricted"] = shapes
                geometry = dict.fromkeys(shapes, "Mesh")
                sources = {}
                if prototype in shapes:
                    geometry["|ZCrowd"] = "PointInstancer"
                    sources[prototype] = {RECEIVER}
                warnings, _, _ = self.export_light_links(geometry, closure, prototype_sources=sources)
                self.assertEqual(warnings, expected)

    def test_shadow_overflow_ranks_empty_combination_and_reserves_universal_set(self):
        prototype = "/ZCrowd/Prototypes/Receiver_0"
        singletons = {f"|R{i:03}": {f"Key{i:03}"} for i in range(63)} | {prototype: {"Key063"}}
        popular = {"|ZOne": {"ZKey", "Accent"}, "|ZTwo": {"ZKey", "Accent"}}
        restricted = set().union(*singletons.values(), *popular.values())
        by_blocker = {"|AEmpty": set(), "|Always": restricted, **singletons, **popular}
        blockers = set(by_blocker)
        shadows = {light: {shape for shape, lights in by_blocker.items() if light in lights}
                   for light in restricted}
        shadows["Unrestricted"] = blockers
        geometry = dict.fromkeys(blockers, "Mesh") | {"|ZCrowd": "PointInstancer"}
        warnings, _, _ = self.export_light_links(geometry, dict.fromkeys(shadows, blockers),
                                                 prototype_sources={prototype: {RECEIVER}}, shadow_closure=shadows)
        self.assertEqual(warnings, [
            "Cycles shadow linking exceeds 63 blocker sets. Blockers cast shadows from all lights: "
            f"/R061, /R062, {prototype}",
        ])
        # Lights that cast no shadow now get no blocker set in hdCycles (finding C): no overflow to report.
        warnings, _, _ = self.export_light_links(geometry, dict.fromkeys(shadows, blockers), casts=False,
                                                 prototype_sources={prototype: {RECEIVER}}, shadow_closure=shadows)
        self.assertEqual(warnings, [])

    def test_export_explicitly_includes_only_the_linked_prototype_in_both_collections(self):
        crowd, prototype = "|Set|Crowd", "/Set/Crowd/Prototypes/Source_0"
        child = prototype + "/SourceShape"
        geometry = {crowd: "PointInstancer", RECEIVER: "Mesh", BLOCKER: "Mesh"}
        restricted = {"Key": {prototype}, "Full": {RECEIVER, BLOCKER, prototype}}
        for prototype_geometry in ({prototype: "Mesh"}, {prototype: "Xform", child: "Mesh"}):
            with self.subTest(geometry=prototype_geometry):
                warnings, stage, illumination = self.export_light_links(
                    geometry | prototype_geometry, restricted, prototype_sources={prototype: {RECEIVER}},
                    shadow_closure=restricted)
                self.assertEqual(warnings, [])
                # Two collections, plus the shadow overflow check reading whether the light casts now.
                self.assertEqual(stage.GetPrimAtPath.call_args_list, [mock.call(PurePosixPath("/Key"))] * 3)
                for collection in (illumination, self.light_api.GetShadowLinkCollectionAPI.return_value):
                    collection.CreateIncludeRootAttr.assert_called_once_with(False)
                    collection.CreateIncludesRel.return_value.SetTargets.assert_called_once_with(
                        sorted(PurePosixPath(path) for path in prototype_geometry))

    def test_export_warns_about_linked_volumes(self):
        light = mock.Mock()
        light.GetTypeName.return_value = "SphereLight"
        volume = mock.Mock()
        volume.GetTypeName.return_value = "Volume"
        volume.GetPath.return_value = "/Set/Volume"
        stage = mock.Mock()
        stage.Traverse.return_value = [light, volume]
        pxr = SimpleNamespace(Usd=mock.Mock(), UsdGeom=mock.Mock(), UsdLux=mock.Mock())
        collection = pxr.UsdLux.LightAPI.return_value.GetLightLinkCollectionAPI.return_value
        collection.GetIncludeRootAttr.return_value.Get.return_value = True
        collection.GetIncludesRel.return_value.HasAuthoredTargets.return_value = False
        collection.GetExcludesRel.return_value.HasAuthoredTargets.return_value = False
        collection.GetMembershipExpressionAttr.return_value.HasAuthoredValueOpinion.return_value = False
        with mock.patch.dict(sys.modules, {"pxr": pxr}):
            self.assertEqual(cycles_render._stage_link_warnings(stage, False, None), [])
            collection.GetIncludeRootAttr.return_value.Get.return_value = False
            self.assertEqual(cycles_render._stage_link_warnings(stage, False, None), [
                "Overlapping volumes use the bottom of the volume stack for Cycles light linking. "
                "Affected volumes (/Set/Volume)",
            ])

    def test_usd_proxy_shadow_collections_do_not_warn(self):
        light = mock.Mock()
        light.GetTypeName.return_value = "SphereLight"
        light.GetPath.return_value = "/Asset/Light"
        mesh = mock.Mock()
        mesh.GetTypeName.return_value = "Mesh"
        mesh.GetPath.return_value = "/Asset/Mesh"
        mesh.HasAPI.return_value = False
        volume = mock.Mock()
        volume.GetTypeName.return_value = "Volume"
        volume.GetPath.return_value = "/Asset/Volume"
        lux_api = mock.Mock()
        light_collection = lux_api.GetLightLinkCollectionAPI.return_value
        shadow_collection = lux_api.GetShadowLinkCollectionAPI.return_value
        for collection in (light_collection, shadow_collection):
            collection.GetIncludesRel.return_value.HasAuthoredTargets.return_value = False
            collection.GetExcludesRel.return_value.HasAuthoredTargets.return_value = False
            collection.GetMembershipExpressionAttr.return_value.HasAuthoredValueOpinion.return_value = False
        light_collection.GetIncludeRootAttr.return_value.Get.return_value = True
        shadow_collection.GetIncludeRootAttr.return_value.Get.return_value = False
        stage = mock.Mock()
        stage.Traverse.return_value = [light, mesh, volume]
        pxr = SimpleNamespace(Usd=mock.Mock(), UsdGeom=mock.Mock(), UsdLux=mock.Mock())
        pxr.UsdLux.LightAPI.side_effect = lambda prim: lux_api if prim is light else None
        with mock.patch.dict(sys.modules, {"pxr": pxr}):
            self.assertEqual(cycles_render._stage_link_warnings(stage, True, None), [])
            self.assertEqual(cycles_render._stage_link_warnings(stage, False, None), [])


if __name__ == "__main__":
    unittest.main()
