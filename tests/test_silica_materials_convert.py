"""Plain-Python coverage for both legacy conversion targets and production texture names."""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from unittest import mock

from test_cycles_material_warnings import Graph, cm, fake_resolver

import silica_materials_convert as convert
from legacy_shaders import TextureLink, legacy_to_standard

# Parameters where the OpenPBR coat differs from the Standard Surface one the legacy shaders keep.
OPENPBR_COAT = ("_coat_tint_angle", "specular_ior_level", "_coat_specular_px")


def without(params, keys):
    return {key: value for key, value in params.items() if key not in keys}


class MayaGraph(Graph):
    def __init__(self):
        super().__init__()
        self.selection = []
        self.undo_calls = []
        self.locked = set()
        self.referenced = set()
        self.scene = ""
        self.relatives = {}
        self.spaces = ["sRGB", "Raw", "Linear Rec.709 (sRGB)"]

    def add(self, name, kind, **attrs):
        if kind == "file":
            attrs = {"outColor": (0.2, 0.4, 0.6), "outColorR": 0.2, "outAlpha": 0.5,
                     "fileHasAlpha": False, "ignoreColorSpaceFileRules": False, **attrs}
        elif kind in convert.STANDARD_TYPES:
            attrs = {"subsurfaceType": 1, **attrs}  # Maya's default: randomwalk
        super().add(name, kind, **attrs)
        compounds = {}
        if kind == "reverse":
            compounds["input"] = ("inputX", "inputY", "inputZ")
        elif kind in convert.STANDARD_TYPES:
            compounds["opacity"] = ("opacityR", "opacityG", "opacityB")
        elif kind in cm._LEGACY_TYPES:
            compounds["transparency"] = ("transparencyR", "transparencyG", "transparencyB")
        for parent, children in compounds.items():
            values = self.attrs[f"{name}.{parent}"]
            for child, value in zip(children, values):
                self.parents[name, child] = parent
                self.attrs[f"{name}.{child}"] = value
        return name

    def ls(self, node=None, *, materials=False, selection=False, **kwargs):
        if materials:
            return [name for name, kind in self.nodes.items()
                    if kind in convert.LEGACY_TYPES | convert.STANDARD_TYPES | {"openPBRSurface", "surfaceShader"}]
        if selection:
            return self.selection
        if isinstance(node, list):
            return node
        return super().ls(node, **kwargs)

    def assigned(self, shader, sg=None):
        self.add(f"|{shader}Mesh", "transform")
        return super().assigned(shader, sg)

    def image(self, name, **attrs):
        return super().file(name, **attrs)

    def listRelatives(self, node, **kwargs):
        return self.relatives.get(node, [])

    def attributeQuery(self, attr, *, node, listChildren=False, **kwargs):
        if listChildren:
            return [child for (owner, child), parent in self.parents.items() if (owner, parent) == (node, attr)]
        return super().attributeQuery(attr, node=node, **kwargs)

    def connectionInfo(self, plug, *, isExactDestination=False, sourceFromDestination=False):
        return plug in self.edges if isExactDestination else self.edges.get(plug)

    def getAttr(self, plug, type=False, multiIndices=False):
        value = self.attrs.get(plug, 0.0)
        if type:
            return "float3" if isinstance(value, tuple) else "float"
        return [value] if isinstance(value, tuple) else value

    def setAttr(self, plug, *values, **kwargs):
        self.attrs[plug] = values[0] if len(values) == 1 else values

    def getClassification(self, kind, satisfies):
        return kind == "noise" and satisfies == "texture"

    def connectAttr(self, source, dest, force=False):
        if dest in self.locked:
            raise RuntimeError(f"locked {dest}")
        if dest in self.edges and not force:
            raise RuntimeError(f"connection already exists at {dest}")
        self.wire(source, dest)

    def addAttr(self, node, longName, **kwargs):
        self.attrs[f"{node}.{longName}"] = ""

    def createNode(self, kind, name, skipSelect=False):
        attrs = {}
        if kind == "openPBRSurface":
            attrs = {"thinFilmThickness": 0.0, "geometryThinWalled": False, "outColor": (0., 0., 0.),
                     "normalCamera": (0., 0., 1.)}
        elif kind == "standardSurface":
            attrs = {"outColor": (0., 0., 0.), "normalCamera": (0., 0., 1.),
                     "coatAffectColor": 1.0, "coatAffectRoughness": 1.0}
        elif kind == "file":
            attrs = {"colorSpace": "sRGB"}
        elif kind == "vectorProduct":
            attrs = {"input2": (0., 0., 0.)}
        elif kind == "reverse":
            attrs = {"input": (0., 0., 0.), "output": (1., 1., 1.)}
        return self.add(name, kind, **attrs)

    def shadingNode(self, kind, *, name, **kwargs):
        return self.createNode(kind, name)

    def duplicate(self, node, *, inputConnections, name):
        attrs = {plug.split(".", 1)[1]: value for plug, value in self.attrs.items() if plug.startswith(f"{node}.")}
        self.add(name, self.nodes[node], **attrs)
        for dest, source in list(self.edges.items()):
            if dest.startswith(f"{node}."):
                self.wire(source, f"{name}.{dest.split('.', 1)[1]}")
        return [name]

    def delete(self, nodes):
        for node in nodes:
            del self.nodes[node]
            self.attrs = {plug: value for plug, value in self.attrs.items() if not plug.startswith(f"{node}.")}
            self.edges = {dest: src for dest, src in self.edges.items()
                          if not dest.startswith(f"{node}.") and not src.startswith(f"{node}.")}

    def colorManagementPrefs(self, **kwargs):
        return self.spaces

    def referenceQuery(self, shader, **kwargs):
        return shader in self.referenced

    def file(self, **kwargs):
        return self.scene

    def undoInfo(self, **kwargs):
        self.undo_calls.append(kwargs)


class TextureNames(unittest.TestCase):
    def test_spider_man_fbx_materials_match_loose_texture_families(self):
        names = {
            "blue": "FBXASC0502_blue_0FBXASC0461_50_20_ncl1_2",
            "head": "FBXASC0502_head_0FBXASC0461_40_20_ncl1_2",
            "red": "FBXASC0502_red_0FBXASC0461_55_20_ncl1_2",
            "eye": "FBXASC0504_eye_0FBXASC0462_0_0_ncl1_2",
            "lens": "FBXASC0504_lens_0FBXASC0463_0_0_ncl1_2",
            "eyeshutter": "FBXASC0504_eyeshutter_0FBXASC0462_0_0_ncl1_2",
            "rubber": "FBXASC0504_rubber_0FBXASC0462_0_0_ncl1_2",
            "webshooter": "FBXASC0504_webshooter_0FBXASC0462_0_0_ncl1_2",
            "eyeen": "FBXASC0507_eyeen_1_0_0_ncl1_2",
            "webshooterenvred": "FBXASC0507_webshooterenvred_1_0_0_ncl1_2",
            "webshooterenvsilv": "FBXASC0507_webshooterenvsilv_1_0_0_ncl1_2",
        }
        self.assertEqual(convert._decode_fbx_name(names["blue"]), "22_blue_0.1_50_20_ncl1_2")
        self.assertEqual(convert._decode_fbx_name("FBXASC050FBXASC046"), "2.")

        families = {"blue": "Blue", "red": "Red", "head": "Head", "lens": "Lenses", "eyeshutter": "Eyeshutter"}
        files = [f"SMC_{family}_{role}.tga" for family in families.values() for role in ("D", "N", "S", "AO")]
        files += ["SMC_Eyes_D.tga", "SMC_Eyetile_D.tga", "SMC_Eyetile_N.tga", "SMC_Eyetile_S.tga",
                  "SMC_MN.TGA", "SMC_MNMask.tga", "Gen_N.tga", "Gen_AO.tga", "Gen_Red_Env.TGA", "Gen_Silver_Env.tga"]
        paths = [Path("/maps/hero") / file for file in files]
        matches, issues = convert.match_loose_textures(dict.fromkeys(names.values(), []), paths)
        for material, family in families.items():
            with self.subTest(material=material):
                records = matches[names[material]]
                self.assertEqual({Path(item["path"]).name for item in records if item["status"] == "matched"},
                                 {f"SMC_{family}_{role}.tga" for role in ("D", "N", "S")})
                self.assertEqual({Path(item["path"]).name for item in records if item["status"] == "recorded"},
                                 {f"SMC_{family}_AO.tga"})
        self.assertIn("singular/plural", matches[names["lens"]][0]["rule"])
        self.assertEqual([Path(item["path"]).name for item in matches[names["eye"]]], ["SMC_Eyes_D.tga"])
        self.assertTrue(all(not matches[names[part]] for part in names.keys() - (families.keys() | {"eye"})))
        self.assertEqual({Path(item["path"]).name for item in issues}, set(files) - {
            Path(item["path"]).name for records in matches.values() for item in records
        })

        # A second equally plausible eye material makes the plural match ambiguous.
        variant = names["eye"].replace("_ncl1_2", "_ncl1_3")
        matches, issues = convert.match_loose_textures(dict.fromkeys([*names.values(), variant], []), paths)
        self.assertFalse(matches[names["eye"]])
        self.assertFalse(matches[variant])
        eye_issue = next(item for item in issues if Path(item["path"]).name == "SMC_Eyes_D.tga")
        self.assertEqual(eye_issue["reason"], "ambiguous material ownership")
        self.assertEqual(eye_issue["materials"], [names["eye"], variant])

    def test_fbx_token_sets_prefer_exact_and_report_tied_prefixes_across_roles(self):
        blue = "FBXASC0502_blue_0FBXASC0461_50_20_ncl1_2"
        trim = "FBXASC0502_blue_trim_0FBXASC0461_50_20_ncl1_2"
        names = {blue: [], trim: []}
        paths = [Path("/maps") / file for file in ("SMC_Blue_D.tga", "SMC_Red_D.tga")]
        matches, _ = convert.match_loose_textures(names, paths)
        self.assertEqual([Path(item["path"]).name for item in matches[blue]], ["SMC_Blue_D.tga"])
        self.assertFalse(matches[trim])

        matches, issues = convert.match_loose_textures(names, [*paths, Path("/maps/Blue_N.tga")])
        self.assertFalse(any(matches.values()))
        tied = [item for item in issues if item["reason"] == "ambiguous texture prefixes"]
        self.assertEqual({Path(item["path"]).name for item in tied}, {"SMC_Blue_D.tga", "Blue_N.tga"})
        self.assertTrue(all(item["material"] == blue and item["prefixes"] == ["blue", "smc_blue"] for item in tied))

    def test_character_texture_sets_keep_their_texture_families(self):
        cases = (
            ("MAT_HR_HERO_Tactical", ("T_HR_HERO_Tactical_DIF.tga", "T_HR_HERO_Tactical_N.tga"),
             "T_HR_HERO_TacticalExtras_S.tga"),
            ("d1", ("d1.png", "n1.png"), "n2.png"),
            ("StakeFigure_BodyMat", ("T_StakeFigure_Body_D.png", "T_StakeFigure_Body_N.png"),
             "T_StakeFigure_Bodyguard_S.png"),
            ("HB_mat", ("HB_D.png", "HB_N.png"), "HBExtra_S.png"),
        )
        for material, expected, unrelated in cases:
            with self.subTest(material=material):
                paths = [Path("/maps") / file for file in (*expected, unrelated)]
                matches, issues = convert.match_loose_textures({material: []}, paths)
                self.assertEqual({Path(item["path"]).name for item in matches[material] if item["status"] == "matched"},
                                 set(expected))
                self.assertEqual([Path(item["path"]).name for item in issues], [unrelated])

    def test_dotfiles_do_not_compete_or_appear_in_reports(self):
        files = ["HB_D.tga", "._HB_D.tga", ".HB_N.tga", ".unknown.tga", ".HB_D.tx"]
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / file for file in files]
            for path in paths:
                path.touch()
            matches, issues = convert.match_loose_textures({"HB": []}, paths)
            self.assertEqual([Path(item["path"]).name for item in matches["HB"]], ["HB_D.tga"])
            self.assertEqual(issues, [])

            g = MayaGraph()
            g.assigned(g.add("HB", "lambert"))
            report = convert.convert_to_openpbr("all", match_loose=True, extra_texture_folder=folder,
                                                cmds=g, print_lines=False)
            self.assertEqual(report["unmatched_textures"], [])
            self.assertEqual([Path(item["path"]).name for item in report["materials"][0]["textures"]], ["HB_D.tga"])

    def test_production_names_and_roles(self):
        material_names = {
            "asset:SMCFBXASC095Blue_mat003": [],
            "T_HR_HERO_TacticalSG": [],
            "StakeFigure_BodyMat": [],
            "randomShader": [("mesh", "|asset|HBShape")],
            "d1_mat": [],
        }
        files = [
            "SMC_Blue_D.tga", "SMC_Blue_N.tga", "SMC_Blue_S.tga", "SMC_Blue_AO.tga", "Gen_N.tga",
            "T_HR_HERO_Tactical_DIF.tga", "T_HR_HERO_Tactical_MSK.tga", "T_StakeFigure_Body_D.png",
            "T_StakeFigure_Body_N.png", "HB_D.png", "HB_N.png", "d1.png", "n1.png", "n2.png",
        ]
        matches, issues = convert.match_loose_textures(material_names, [Path("/maps") / file for file in files])

        def roles(material):
            return {item["role"]: (Path(item["path"]).name, item["status"]) for item in matches[material]}

        self.assertEqual(roles("asset:SMCFBXASC095Blue_mat003"),
                         {"base colour": ("SMC_Blue_D.tga", "matched"), "normal": ("SMC_Blue_N.tga", "matched"),
                          "specular": ("SMC_Blue_S.tga", "matched"), "AO": ("SMC_Blue_AO.tga", "recorded")})
        self.assertEqual(roles("T_HR_HERO_TacticalSG"),
                         {"base colour": ("T_HR_HERO_Tactical_DIF.tga", "matched"),
                          "mask": ("T_HR_HERO_Tactical_MSK.tga", "recorded"), "normal": ("Gen_N.tga", "matched")})
        self.assertEqual(roles("StakeFigure_BodyMat")["normal"], ("T_StakeFigure_Body_N.png", "matched"))
        self.assertEqual(roles("randomShader")["base colour"], ("HB_D.png", "matched"))
        self.assertIn("mesh", matches["randomShader"][0]["rule"])
        self.assertEqual(roles("d1_mat"), {"base colour": ("d1.png", "matched"), "normal": ("n1.png", "matched")})
        self.assertTrue(any(issue["path"].endswith("n2.png") for issue in issues))

    def test_longest_prefix_ties_same_base_and_existing_owners(self):
        names = {"Metal_Mat": [], "Metal_Plate_Mat": [], "other": [("mesh", "Metal Plate")]}
        files = [Path("/a/MeTaL-PLATE . roughness (1).PNG"), Path("/a/Metal_plate_G.png")]
        matches, _ = convert.match_loose_textures(names, files)
        self.assertFalse(matches["Metal_Mat"])
        self.assertFalse(matches["Metal_Plate_Mat"])
        by_role = {record["role"]: record["status"] for record in matches["other"]}
        self.assertEqual(by_role, {"roughness": "matched", "gloss": "skipped"})
        shared = Path("/a/Plate_M.png")
        names = {"A": [("mesh", "Plate")], "B": [("mesh", "Plate")]}
        matches, issues = convert.match_loose_textures(names, [shared])
        self.assertFalse(any(matches.values()))
        self.assertEqual(issues[0]["reason"], "ambiguous material ownership")
        names = {"A_mat1": [("mesh", "Plate")], "A_mat2": [("mesh", "Plate")]}
        matches, _ = convert.match_loose_textures(names, [shared])
        self.assertTrue(all(records[0]["status"] == "matched" for records in matches.values()))
        matches, issues = convert.match_loose_textures(names, [shared], existing_owners={shared: {"B"}})
        self.assertFalse(any(matches.values()))
        self.assertTrue(all("already used" in issue["reason"] for issue in issues))

    def test_ambiguous_files_and_generic_normal(self):
        names = {"HB": [], "SMC_Blue": []}
        files = list(map(Path, ["/a/HB_D.png", "/b/HB_D.png", "/a/SMC_Blue_D.tga",
                                "/a/HB_M.png", "/a/Gen_N.tga", "/a/hb_Env.tga"]))
        matches, issues = convert.match_loose_textures(names, files)
        self.assertEqual([record["status"] for record in matches["HB"] if record["target"] == "baseColor"],
                         ["skipped", "skipped"])
        self.assertFalse(any(record["role"] == "normal" for records in matches.values() for record in records))
        self.assertTrue(any("Gen_N has no unique" in issue["reason"] for issue in issues))
        self.assertTrue(any("no recognized" in issue["reason"] for issue in issues))

    def test_roughness_and_gloss_respect_match_specificity(self):
        files = list(map(Path, ["/a/Blue_R.png", "/a/Blue_Plate01_G.png", "/a/Blue_Plate01_D.png"]))
        matches, _ = convert.match_loose_textures(
            {"Blue_Plate01_mat": []}, files,
        )
        self.assertEqual({record["role"]: record["status"] for record in matches["Blue_Plate01_mat"]},
                         {"base colour": "matched", "gloss": "matched", "roughness": "skipped"})
        matches, _ = convert.match_loose_textures({"Blue_Plate01": []}, files)
        self.assertEqual({record["role"]: record["status"] for record in matches["Blue_Plate01"]},
                         {"base colour": "matched", "gloss": "matched", "roughness": "skipped"})

    def test_exact_and_numbered_matches_are_directional_per_input(self):
        names = {"Alice": [], "Alice2": []}
        files = list(map(Path, ["/a/Alice_D.png", "/a/Alice2_N.png"]))
        matches, _ = convert.match_loose_textures(names, files)
        self.assertEqual([(m["role"], m["status"]) for m in matches["Alice"]], [("base colour", "matched")])
        self.assertIn("exact full name", matches["Alice"][0]["rule"])
        by_role = {m["role"]: m for m in matches["Alice2"]}
        self.assertIn("exact full name", by_role["normal"]["rule"])
        self.assertIn("stripped base fallback", by_role["base colour"]["rule"])
        self.assertEqual(by_role["base colour"]["status"], "matched")

        own = Path("/a/Alice2_D.exr")
        matches, _ = convert.match_loose_textures(names, [*files, own])
        base = [m for m in matches["Alice2"] if m["role"] == "base colour"]
        self.assertEqual([(Path(m["path"]).name, m["status"]) for m in base],
                         [("Alice2_D.exr", "matched"), ("Alice_D.png", "skipped")])
        matches, _ = convert.match_loose_textures(names, files, occupied={"Alice2": {"baseColor"}})
        self.assertEqual(next(m for m in matches["Alice2"] if m["target"] == "baseColor")["reason"],
                         "input already connected")

    def test_connected_colour_alias_and_shared_gen_normal(self):
        names = {"Alice": [("existing base colour", "Bob")], "Bob_Body": [], "Gen2": [], "Gen_01": []}
        self.assertEqual(convert.classify_texture("Bob_D.png.tx").prefix, ("bob",))
        files = list(map(Path, ["/a/Bob_N.png", "/b/Alice_D.png", "/b/Gen_N.tga"]))
        matches, _ = convert.match_loose_textures(names, files)
        self.assertIn("existing base colour Bob, exact", next(
            m["rule"] for m in matches["Alice"] if m["role"] == "normal"))
        self.assertFalse(matches["Bob_Body"])
        # Without an exact normal on Alice, the shared Gen_N wins in the source folder.
        matches, _ = convert.match_loose_textures(names, files[1:])
        self.assertIn("unique Gen_N", matches["Alice"][-1]["rule"])
        self.assertFalse(matches["Gen2"])
        self.assertFalse(matches["Gen_01"])
        matches, _ = convert.match_loose_textures({**names, "Gen": []}, files[1:])
        self.assertIn("exact full name", matches["Gen"][0]["rule"])
        self.assertIn("stripped base fallback", matches["Gen2"][0]["rule"])
        self.assertIn("stripped base fallback", matches["Gen_01"][0]["rule"])
        self.assertEqual([m["role"] for m in matches["Alice"]], ["base colour"])

    def test_udim_and_texture_caches(self):
        names = {"Alice": []}
        files = list(map(Path, ["/a/Alice_D.1004.exr", "/a/Alice_D.1002.exr",
                                "/a/Alice_N_1010.png", "/a/Alice_N_1011.png",
                                "/a/Alice_N_2000.png", "/a/Alice_D.1001.tx", "/a/Alice_G.tex"]))
        matches, issues = convert.match_loose_textures(names, files)
        roles = {m["role"]: m for m in matches["Alice"]}
        for role, tiles, name in (("base colour", [1002, 1004], "Alice_D.1002.exr"),
                                  ("normal", [1010, 1011], "Alice_N_1010.png")):
            self.assertEqual(Path(roles[role]["path"]).name, name)
            self.assertEqual(roles[role]["udim_tiles"], tiles)
            self.assertEqual(roles[role]["uvTilingMode"], 3)
        self.assertEqual({Path(i["path"]).name for i in issues if i["role"] == "cache"},
                         {"Alice_D.1001.tx", "Alice_G.tex"})
        self.assertIn("no recognized texture suffix", {i["reason"] for i in issues})


class Conversion(unittest.TestCase):
    def setUp(self):
        self.cmds = MayaGraph()

    def plan(self, shader, kind, **attrs):
        self.cmds.add(shader, kind, **attrs)
        return convert._plan(self.cmds, shader, kind)[0]

    def test_legacy_constants(self):
        g = self.cmds
        common = dict(color=(.2, .3, .4), diffuse=.6, transparency=(.1, .2, .6), incandescence=(.1, .2, .3))
        glossy = dict(common, specularColor=(.2, .4, .8), reflectivity=.8, reflectedColor=(.3, .2, .1))
        for kind, attrs, roughness, specular in (
            ("lambert", {}, .8, 0.), ("lambert", common, .8, 0.),
            ("phong", {}, .28355819, 1.), ("phong", dict(glossy, cosinePower=30.), .24269986, 1.),
            ("phong", dict(glossy, cosinePower=10000.), .01483568, 1.),
            ("blinn", {}, .3, .7), ("blinn", dict(glossy, eccentricity=.98, specularRollOff=.3), .98, .3),
            ("phongE", {}, .5, 1.), ("phongE", dict(glossy, roughness=.9, highlightSize=.1, whiteness=(1, 1, 1)), .9, 1.),
        ):
            with self.subTest(kind=kind, attrs=attrs), fake_resolver(g):
                name = g.add(f"{kind}{len(g.nodes)}", kind, **attrs)
                g.assigned(name)
                diffuse_only = kind == "lambert"
                expected = dict(
                    baseColor=attrs.get("color", (.5,) * 3), baseWeight=attrs.get("diffuse", .8), baseMetalness=0.,
                    specularWeight=specular, specularRoughness=roughness, specularIOR=1.5 if diffuse_only else 3.,
                    specularColor=(1.,) * 3 if diffuse_only else attrs.get("specularColor", (.5,) * 3),
                    coatWeight=0. if diffuse_only else attrs.get("reflectivity", .5),
                    coatColor=(1.,) * 3 if diffuse_only else attrs.get("reflectedColor", (0.,) * 3),
                    coatRoughness=.1 if diffuse_only else 0., coatIOR=1.5 if diffuse_only else 3.,
                    emissionLuminance=0. if diffuse_only else 1.,
                    emissionColor=(0.,) * 3 if diffuse_only else attrs.get("incandescence", (0.,) * 3),
                    geometryOpacity=.7 if attrs else 1.,
                )
                bindings, _, _ = convert._plan(g, name, kind)
                values = {key: binding.value for key, binding in bindings.items()}
                for key, value in expected.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(values[key], value, places=6, msg=key)
                    else:
                        self.assertEqual(values[key], value, key)
                legacy = cm.read_material(g, name)
                expected_params = cm.openpbr_to_principled((values | expected).__getitem__, standard_coat=True)
                for key, value in expected_params.items():
                    if isinstance(value, float):
                        self.assertAlmostEqual(legacy.params[key], value, places=6, msg=key)
                    else:
                        self.assertEqual(legacy.params[key], value, key)
                g.selection = [name]
                entry, = convert.convert_to_openpbr(cmds=g, print_lines=False)["materials"]
                converted = cm.read_material(g, entry["new_shader"])
                # Arnold renders the legacy shader as a Standard Surface and the converted one as OpenPBR, whose
                # coat tints by angle and takes the base specular IOR relative to the coat IOR.
                self.assertEqual(without(legacy.params, OPENPBR_COAT), without(converted.params, OPENPBR_COAT))
                self.assertEqual(legacy.params["_coat_tint_angle"], cm.COAT_TINT_ANGLE["standard"])
                self.assertEqual(converted.params["_coat_tint_angle"], cm.COAT_TINT_ANGLE["openpbr"])

                g.wire(f"{name}.outColor", f"{name}SG.surfaceShader")
                report = convert.convert_legacy_materials(cmds=g, print_lines=False)
                self.assertEqual(report["target"], "standardSurface")
                entry, = report["materials"]
                shader = entry["new_shader"]
                self.assertEqual(shader, f"{name}_standard")
                self.assertEqual(g.nodeType(shader), "standardSurface")
                self.assertEqual(g.getAttr(f"{shader}.opacity")[0],
                                 tuple(1.0 - c for c in attrs.get("transparency", (0.,) * 3)))
                self.assertEqual(g.getAttr(f"{shader}.coatAffectColor"), 0.)
                self.assertEqual(g.getAttr(f"{shader}.coatAffectRoughness"), 0.)
                for attr, value in {"base": expected["baseWeight"], "specular": specular,
                                    "coat": expected["coatWeight"], "emission": expected["emissionLuminance"]}.items():
                    self.assertEqual(g.getAttr(f"{shader}.{attr}"), value)
                # Subsurface is off here: Arnold standard_surface and OpenPBR read the radius differently
                # (cm.SSS_TYPES vs cm.OPENPBR_SSS), which only matters once the weight is above 0.
                no_radius = lambda params: without(params, ("subsurface_scale",))
                self.assertEqual(no_radius(cm.standard_to_principled(cm._plain_get(g, shader))),
                                 no_radius(legacy.params))
                self.assertEqual(no_radius(cm.read_material(g, shader).params), no_radius(legacy.params))

    def test_mtoa_sweep(self):
        sweep = json.loads(Path(__file__).with_name("mtoa_legacy_sweep.json").read_text())
        for case in sweep["cases"]:
            with self.subTest(case=case["name"]):
                kind, name = case["type"], case["name"]
                attrs = {key: TextureLink(value) if isinstance(value, str) else value
                         for key, value in case["attrs"].items()}
                expected = sweep["default_nodes"][kind] | case["arnold_overrides"]
                actual = legacy_to_standard(kind, attrs)
                self.assertEqual(actual.keys(), expected.keys())
                for key, value in expected.items():
                    sample = actual[key]
                    if isinstance(value, str):
                        alias, *output = value.split(".")
                        self.assertTrue(alias.startswith(f"{name}_") and alias.endswith("_file"), value)
                        attr = alias[len(name) + 1:-len("_file")]
                        self.assertIn(attr, attrs)
                        self.assertEqual(sample, TextureLink("tex:outAlpha" if output == ["a"] else "tex:outColor"))
                    elif isinstance(value, list):
                        for a, b in zip(sample, value, strict=True):
                            self.assertAlmostEqual(a, b, delta=1e-6, msg=key)
                    else:
                        self.assertAlmostEqual(sample, value, delta=1e-6, msg=key)

    def test_legacy_textures_match_converted_inputs(self):
        for kind, transparency, target in product(cm._LEGACY_TYPES, ("outColor", "outAlpha", "outColorR"),
                                                   ("standardSurface", "openPBRSurface")):
            with self.subTest(kind=kind, transparency=transparency, target=target):
                g = MayaGraph()
                shader = g.add("Legacy", kind)
                g.assigned(shader)
                g.image("Color", colorSpace="sRGB", fileHasAlpha=True)
                g.image("Specular", colorSpace="sRGB")
                g.image("Linear", colorSpace="ACEScg")
                g.image("Emission", colorSpace="Raw")
                g.image("Normal")
                g.add("Bump", "bump2d", bumpInterp=1, bumpDepth=.75)
                g.wire("Normal.outAlpha", "Bump.bumpValue")
                g.wire("Bump.outNormal", "Legacy.normalCamera")
                cases = {"color": ("Color.outColor", "base_color", cm.DATA, "color", ()),
                         "transparency": (f"Color.{transparency}", "alpha", cm.DATA,
                                          {"outColor": "color", "outAlpha": "alpha", "outColorR": "r"}[transparency],
                                          ("mean", "invert") if transparency == "outColor" else ("invert",))}
                if kind != "lambert":
                    cases.update(specularColor=("Specular.outColor", "specular_tint", cm.SRGB, "color", ()),
                                 reflectedColor=("Linear.outColor", "coat_tint", cm.DATA, "color", ()),
                                 reflectivity=("Color.outAlpha", "coat_weight", cm.DATA, "alpha", ()),
                                 incandescence=("Emission.outColor", "emission_color", cm.DATA, "color", ()))
                else:
                    g.wire("Color.outColor", "Legacy.incandescence")
                for attr, (source, *_) in cases.items():
                    g.wire(source, f"Legacy.{attr}")
                with fake_resolver(g):
                    legacy = cm.read_material(g, shader)
                    report = convert.convert_legacy_materials(target, "all", cmds=g, print_lines=False)
                    entry, = report["materials"]
                    self.assertEqual(entry["status"], "converted", entry.get("reason"))
                    new = entry["new_shader"]
                    converted = cm.read_material(g, new)
                expected = {socket: cm.TextureInput(f"/maps/{source.split('.')[0]}.exr", space, output,
                                                   scalar_operations=operations)
                            for source, socket, space, output, operations in cases.values()}
                for material in (legacy, converted):
                    self.assertTrue(all(texture.signal is not None for texture in material.textures.values()))
                    textures = dict(material.textures)
                    wanted = expected
                    if material is converted and target == "standardSurface":
                        # The converter's reverse node on opacity is translated natively (batch B):
                        # mean(1 - transparency) instead of the legacy invert of the image's mean.
                        alpha = textures.pop("alpha")
                        wanted = {key: value for key, value in expected.items() if key != "alpha"}
                        self.assertEqual((alpha.path, alpha.scalar_operations), ("", ("mean",)))
                        self.assertEqual(alpha.signal.node.id, "cycles:vector_math")
                    self.assertEqual({socket: replace(texture, signal=None)
                                      for socket, texture in textures.items()}, wanted)
                # The radius factor differs per model, weight is 0. The legacy shader keeps the Standard Surface
                # coat (Arnold renders it through standard_surface); the OpenPBR conversion has OpenPBR's.
                ignored = set(expected) | {"subsurface_scale"}
                if target == "openPBRSurface":
                    ignored |= set(OPENPBR_COAT)
                self.assertEqual({key: value for key, value in converted.params.items() if key not in ignored},
                                 {key: value for key, value in legacy.params.items() if key not in ignored})
                self.assertEqual(legacy.base_chain, [("multiply", (.8,) * 3)])
                self.assertEqual(converted.base_chain, legacy.base_chain)
                self.assertEqual(replace(legacy.normal_map, signal=None), cm.TextureInput("/maps/Normal.exr", cm.DATA))
                self.assertEqual(converted.normal_map, legacy.normal_map)
                self.assertEqual(converted.normal_strength, 1.)
                self.assertEqual(g.edges[f"{new}.baseColor"], "Color.outColor")
                if target == "standardSurface":
                    reverse, output = g.edges[f"{new}.opacity"].split(".")
                    self.assertEqual((g.nodeType(reverse), output), ("reverse", "output"))
                    inputs = ("input",) if transparency == "outColor" else ("inputX", "inputY", "inputZ")
                    for attr in inputs:
                        file, channel = g.edges[f"{reverse}.{attr}"].split(".")
                        self.assertNotEqual(file, "Color")
                        self.assertEqual((g.getAttr(f"{file}.colorSpace"), channel), ("Raw", transparency))
                    self.assertEqual(g.getAttr("Color.colorSpace"), "sRGB")

    def test_legacy_file_parent_transparency_converts_to_the_image_alpha_without_inversion(self):
        # MtoA exports file.outTransparency -> transparency as opacity = file.a.
        for kind, target in product(cm._LEGACY_TYPES, ("standardSurface", "openPBRSurface")):
            with self.subTest(kind=kind, target=target):
                g = MayaGraph()
                g.assigned(g.add("Legacy", kind))
                g.image("Mask", fileHasAlpha=True)
                g.wire("Mask.outTransparency", "Legacy.transparency")
                with fake_resolver(g):
                    entry, = convert.convert_legacy_materials(target, "all", cmds=g, print_lines=False)["materials"]
                    self.assertEqual(entry["status"], "converted", entry.get("reason"))
                    new = entry["new_shader"]
                    converted = cm.read_material(g, new)
                opacity = "opacity" if target == "standardSurface" else "geometryOpacity"
                sources = {src for dest, src in g.edges.items() if dest.startswith(f"{new}.{opacity}")}
                self.assertEqual(sources, {"Mask.outAlpha"})
                alpha = converted.textures["alpha"]
                self.assertEqual((alpha.output, alpha.scalar_operations), ("alpha", ()))

    def test_openpbr_coat_note_for_nonzero_or_driven_weight(self):
        for weight, textured, target in product((0., .5), (False, True), ("standardSurface", "openPBRSurface")):
            with self.subTest(weight=weight, textured=textured, target=target):
                g = MayaGraph()
                g.assigned(g.add("Legacy", "phong", reflectivity=weight))
                if textured:
                    g.image("Mask")
                    g.wire("Mask.outColorR", "Legacy.reflectivity")
                entry, = convert.convert_legacy_materials(target, "all", cmds=g, print_lines=False)["materials"]
                self.assertEqual(entry["status"], "converted")
                self.assertEqual(any("weaker base highlight" in note and "coat-relative specular IOR" in note
                                     for note in entry["notes"]), target == "openPBRSurface" and (textured or weight > 0))

    def test_standard_conversion_preserves_partial_transparency_in_maya(self):
        g = self.cmds
        g.assigned(g.add("Legacy", "lambert", transparency=(.25, .5, .75)))
        g.image("Mask")
        g.wire("Mask.outColorR", "Legacy.transparencyG")
        entry, = convert.convert_legacy_materials(scope="all", cmds=g, print_lines=False)["materials"]
        new = entry["new_shader"]
        reverse, output = g.edges[f"{new}.opacity"].split(".")
        self.assertEqual(output, "output")
        self.assertEqual(g.getAttr(f"{reverse}.input")[0], (.25, .5, .75))
        self.assertEqual(g.edges[f"{reverse}.inputY"], "Mask.outColorR")
        with fake_resolver(g):
            # Since batch B the reverse node is translated: alpha = mean(1 - (0.25, Mask.r, 0.75)).
            alpha = cm.read_material(g, new).textures["alpha"]
            self.assertEqual(alpha.scalar_operations, ("mean",))
            self.assertEqual(alpha.signal.node.id, "cycles:vector_math")

    def test_layered_and_mix_phong(self):
        for kind in ("layeredShader", "aiMixShader"):
            with self.subTest(kind=kind):
                g = MayaGraph()
                g.add("Lower", "phong", specularColor=(0., .5, 1.), reflectivity=.2)
                g.add("Upper", "phong", specularColor=(1., .5, 0.), reflectivity=.8, reflectedColor=(.8, .4, .2))
                g.add("Surface", kind, mix=.25, inputs=[0, 1], **{"inputs[0].transparency": (.75,) * 3})
                low, high = ("shader1", "shader2") if kind == "aiMixShader" else ("inputs[1].color", "inputs[0].color")
                g.wire("Lower.outColor", f"Surface.{low}")
                g.wire("Upper.outColor", f"Surface.{high}")
                with fake_resolver(g):
                    cycles = cm.read_material(g, "Surface")
                    g.image("Tint", colorSpace="sRGB")
                    g.wire("Tint.outColor", "Upper.reflectedColor")
                    textured = cm.read_material(g, "Surface")
                    g.image("Mask", fileHasAlpha=True)
                    g.wire("Mask.outAlpha", f"Surface.{('mix' if kind == 'aiMixShader' else 'inputs[0].transparency')}")
                    masked = cm.read_material(g, "Surface")
                self.assertAlmostEqual(cycles.params["roughness"], .28355819)
                self.assertEqual(cycles.params["ior"], 3.)
                self.assertAlmostEqual(cycles.params["coat_weight"], .35)
                self.assertEqual(cycles.params["specular_tint"], (.25, .5, .75))
                self.assertEqual(cycles.params["coat_tint"], (.2, .1, .05))
                self.assertEqual(cycles.params["coat_ior"], 3.)
                coat_tint = textured.textures["coat_tint"]
                self.assertEqual(replace(coat_tint, top=replace(coat_tint.top, signal=None)),
                                 cm.TextureMix((0.,) * 3, cm.TextureInput("/maps/Tint.exr", cm.SRGB), .25))
                mask = cm.TextureInput("/maps/Mask.exr", cm.DATA, "alpha",
                                       scalar_operations=("invert",) if kind == "layeredShader" else ())
                coat, specular = (masked.textures[socket] for socket in ("coat_weight", "specular_tint"))
                self.assertIs(coat.factor.signal, specular.factor.signal)
                self.assertEqual(replace(coat, factor=replace(coat.factor, signal=None)), cm.TextureMix(.2, .8, mask))
                self.assertEqual(replace(specular, factor=replace(specular.factor, signal=None)),
                                 cm.TextureMix((0., .5, 1.), (1., .5, 0.), mask))

    def test_preview_stingray_and_standard_values(self):
        g = self.cmds
        bindings = self.plan("Preview", "usdPreviewSurface", diffuseColor=(.6, .2, .4), metallic=.7, roughness=.3,
                             ior=1.6, opacity=.3, clearcoat=.2, clearcoatRoughness=.1, emissiveColor=(.2, 0., 0.),
                             useSpecularWorkflow=1, specularColor=(.3, .3, .3))
        for attr, value in {"baseColor": (.6, .2, .4), "baseMetalness": .7, "specularRoughness": .3,
                            "specularIOR": 1.6, "geometryOpacity": .3, "coatWeight": 0.,
                            "coatRoughness": .1, "emissionLuminance": 0.,
                            "specularColor": (1., 1., 1.), "specularWeight": 1.}.items():
            self.assertEqual(bindings[attr].value, value)
        g.add("Pbs", "StingrayPBS", base_color=(.1, .2, .3), TEX_color_map=(1., 1., 1.), use_color_map=False,
              TEX_metallic_map=(.3, .3, .3), metallic=.9, roughness=.2, emissive=(.1, .2, .3), emissive_intensity=25.)
        g.image("Paint")
        g.wire("Paint.outColor", "Pbs.TEX_color_map")
        g.wire("Paint.outColor", "Pbs.TEX_metallic_map")
        bindings, occupied, notes = convert._plan(g, "Pbs", "StingrayPBS")
        self.assertEqual(bindings["baseColor"].value, (.1, .2, .3))
        self.assertEqual(bindings["baseMetalness"].source, "Paint.outColor")
        self.assertEqual(bindings["baseMetalness"].operations, ("mean",))
        self.assertIn("baseMetalness", occupied)
        self.assertIn("disabled by use_color_map", notes[0])
        self.assertEqual(bindings["emissionLuminance"].value, 25000)
        for kind in convert.STANDARD_TYPES:
            bindings = self.plan(kind, kind, base=.3, metalness=.4, specular=.6, opacity=(1., .5, 0.),
                                 thinFilmThickness=400., subsurfaceScale=.7, subsurfaceRadius=(.2, .3, .4))
            for attr, value in {"baseWeight": .3, "baseMetalness": .4, "specularWeight": .6,
                                "geometryOpacity": .5, "thinFilmThickness": .4, "thinFilmWeight": 1.,
                                "subsurfaceRadius": .7, "subsurfaceRadiusScale": (.2, .3, .4)}.items():
                self.assertEqual(bindings[attr].value, value)

    def test_preview_keeps_assignment_when_native_path_cannot_match_data_connections(self):
        g = self.cmds
        g.add("Preview", "usdPreviewSurface", metallic=.6)
        g.assigned("Preview")
        g.image("Channels")
        g.wire("Channels.outColorR", "Preview.metallic")
        report = convert.convert_to_openpbr("all", cmds=g, print_lines=False)
        self.assertEqual(report["converted"], 0)
        self.assertIn("hdCycles Preview Surface connection", report["materials"][0]["reason"])
        self.assertEqual(g.edges["PreviewSG.surfaceShader"], "Preview.outColor")

    def test_preview_default_values_match_unauthored_cycles_sockets(self):
        g = self.cmds
        g.defaults["Preview", "diffuseColor"] = [.18, .18, .18]
        g.defaults["Preview", "clearcoatRoughness"] = [.01]
        bindings = self.plan("Preview", "usdPreviewSurface", diffuseColor=(.18, .18, .18), clearcoatRoughness=.01)
        self.assertEqual(bindings["baseColor"].value, (.8, .8, .8))
        self.assertEqual(bindings["coatRoughness"].value, .03)
        self.assertEqual(bindings["specularWeight"].value, 1.0)

    def test_existing_colour_spaces_and_raw_data_fork(self):
        g = self.cmds
        for index, space in enumerate(("Raw", "ACEScg", "scene-linear Rec.709-sRGB", "sRGB")):
            name = f"Hero{index}"
            g.add(name, "phong", cosinePower=20., reflectivity=.5, specularColor=(0., 0., 0.))
            g.assigned(name)
            g.image(f"Image{index}", colorSpace=space)
            g.wire(f"Image{index}.outColor", f"{name}.color")
            g.wire(f"Image{index}.outColor", f"{name}.specularColor")
            g.wire(f"Image{index}.outColorR", f"{name}.reflectivity")
        g.add("Bump", "bump2d", bumpInterp=1)
        g.wire("Image3.outAlpha", "Bump.bumpValue")
        g.wire("Bump.outNormal", "Hero3.normalCamera")
        report = convert.convert_to_openpbr("all", cmds=g, print_lines=False)
        self.assertEqual(report["converted"], 4)
        for index, space in enumerate(("Raw", "ACEScg", "scene-linear Rec.709-sRGB", "sRGB")):
            original = f"Image{index}"
            shader = f"Hero{index}_openPBR"
            self.assertEqual(g.getAttr(f"{original}.colorSpace"), space)
            self.assertEqual(g.edges[f"{shader}.baseColor"], f"{original}.outColor")
            self.assertEqual(g.edges[f"{shader}.specularColor"], f"{original}.outColor")
            self.assertEqual(g.getAttr(f"{shader}.specularWeight"), 1.0)
            fork = g.edges[f"{shader}.coatWeight"].split(".")[0]
            self.assertEqual(fork == original, space == "Raw")
            self.assertEqual(g.getAttr(f"{fork}.colorSpace"), "Raw")
        bump_copy = g.edges["Hero3_openPBR.normalCamera"].split(".")[0]
        self.assertNotEqual(bump_copy, "Bump")
        self.assertEqual(g.edges["Bump.bumpValue"], "Image3.outAlpha")
        self.assertEqual(g.edges[f"{bump_copy}.bumpValue"].split(".")[0], fork)

    def test_loose_file_spaces_udim_and_specular(self):
        g = self.cmds
        g.add("Hero", "phong", specularColor=(.5, .5, .5), cosinePower=20.)
        g.assigned("Hero")
        with tempfile.TemporaryDirectory() as folder:
            for filename in ("Hero_D.1004.exr", "Hero_D.1002.exr", "Hero_Spec.psd", "Hero_G.hdr", "Hero_N.tx"):
                (Path(folder) / filename).touch()
            report = convert.convert_to_openpbr("all", match_loose=True, extra_texture_folder=folder,
                                                cmds=g, print_lines=False)
        self.assertEqual(report["converted"], 1)
        by_role = {r["role"]: r for r in report["materials"][0]["textures"]}
        base, spec, gloss = (g.edges[f"Hero_openPBR.{attr}"].split(".")[0] for attr in
                             ("baseColor", "specularColor", "specularRoughness"))
        gloss_file = g.edges[f"{gloss}.inputX"].split(".")[0]
        self.assertEqual(g.getAttr(f"{base}.uvTilingMode"), 3)
        self.assertEqual(Path(g.getAttr(f"{base}.fileTextureName")).name, "Hero_D.1002.exr")
        self.assertEqual(g.getAttr(f"{base}.colorSpace"), "Linear Rec.709 (sRGB)")
        self.assertEqual(by_role["base colour"]["udim_tiles"], [1002, 1004])
        self.assertEqual(g.getAttr(f"{spec}.colorSpace"), "sRGB")
        self.assertEqual(g.getAttr("Hero_openPBR.specularWeight"), 1.0)
        self.assertEqual(g.getAttr(f"{gloss_file}.colorSpace"), "Raw")
        self.assertEqual(report["unmatched_textures"][0]["reason"], "skipped generated texture cache")

    def test_standard_loose_opacity_and_emission(self):
        g = self.cmds
        g.assigned(g.add("Hero", "lambert"))
        with tempfile.TemporaryDirectory() as folder, fake_resolver(g):
            folder = Path(folder).resolve()
            opacity = folder / "Hero_A.png"
            emission = folder / "Hero_E.png"
            opacity.touch()
            emission.touch()
            report = convert.convert_legacy_materials(scope="all", match_loose=True, extra_texture_folder=folder,
                                                      cmds=g, print_lines=False)
            entry, = report["materials"]
            self.assertEqual(entry["status"], "converted", entry.get("reason"))
            material = cm.read_material(g, entry["new_shader"])
        self.assertEqual(replace(material.textures["alpha"], signal=None), cm.TextureInput(str(opacity), cm.DATA, "r"))
        self.assertEqual(replace(material.textures["emission_color"], signal=None), cm.TextureInput(str(emission), cm.SRGB))
        self.assertEqual(material.params["emission_strength"], 1.)
        self.assertEqual(set(entry["inputs"]["opacity"]["connections"]), {"opacityR", "opacityG", "opacityB"})

    def test_scene_conversion_report_and_one_chunk(self):
        g = self.cmds
        g.add("Legacy", "phong", normalCamera=(0., 0., 1.), cosinePower=18., reflectivity=.2)
        g.add("HB_mat", "lambert")
        g.add("Modern", "standardSurface")
        g.add("Unsupported", "surfaceShader")
        for shader in ("Legacy", "HB_mat", "Modern", "Unsupported"):
            g.assigned(shader)
        g.assigned("Legacy", "LegacySG2")
        g.add("Bump", "bump2d", bumpInterp=1)
        g.image("Paint", colorSpace="sRGB")
        g.image("Mask", colorSpace="sRGB")
        g.image("Transparent")
        g.wire("Bump.outNormal", "Legacy.normalCamera")
        g.wire("Paint.outColor", "Legacy.color")
        g.wire("Mask.outAlpha", "Legacy.reflectivity")
        g.wire("Transparent.outColor", "Legacy.transparency")
        g.wire("Displace.displacement", "LegacySG.displacementShader")

        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()) as printed:
            root = Path(root)
            g.scene = str(root / "scene.ma")
            extra = root / "loose"
            extra.mkdir()
            for name in ("HB_D.png", "HB_D.tx", "HB_AO.png", "HB_MSK.png", "Unknown_E.png"):
                (root / name).touch()
            (extra / "HB_N.png").touch()
            (extra / "HB_G.png").touch()
            report = convert.convert_to_openpbr("all", match_loose=True, extra_texture_folder=extra, cmds=g)
            json.dumps(report)
            self.assertIn("Unknown_E.png", printed.getvalue())
            self.assertIn("Converted 2 material(s)", printed.getvalue())
        by_name = {entry["material"]: entry for entry in report["materials"]}
        self.assertEqual(report["converted"], 2)
        self.assertEqual(by_name["Modern"]["reason"], "Standard Surface conversion is disabled")
        self.assertEqual(by_name["Unsupported"]["reason"], "unsupported shader type")
        self.assertEqual(g.edges["LegacySG.surfaceShader"], "Legacy_openPBR.outColor")
        self.assertEqual(g.edges["LegacySG2.surfaceShader"], "Legacy_openPBR.outColor")
        self.assertEqual(g.edges["LegacySG.displacementShader"], "Displace.displacement")
        self.assertEqual(g.edges["Legacy_openPBR.baseColor"], "Paint.outColor")
        self.assertEqual(g.edges["Legacy_openPBR.normalCamera"], "Bump.outNormal")
        self.assertEqual(g.edges["Legacy.color"], "Paint.outColor")
        mask_node = g.edges["Legacy_openPBR.coatWeight"].split(".")[0]
        self.assertEqual(g.getAttr(f"{mask_node}.colorSpace"), "Raw")
        self.assertEqual(g.getAttr("Mask.colorSpace"), "sRGB")
        alpha_src = g.edges["Legacy_openPBR.geometryOpacity"]
        node, attr, operations = convert.scalar_texture_source(g, alpha_src)
        self.assertEqual(operations, ("mean", "invert"))
        self.assertEqual(g.edges[f"{node}.{attr}"], "Transparent.outColor")
        self.assertEqual(by_name["Legacy"]["inputs"]["geometryOpacity"]["operations"], ["mean", "invert"])
        self.assertEqual(convert.scalar_texture_source(g, g.edges["HB_mat_openPBR.specularRoughness"])[2], ("invert",))
        records = {record["role"]: record for record in by_name["HB_mat"]["textures"]}
        self.assertEqual(records["normal"]["normal_convention"], "OpenGL")
        self.assertEqual(records["AO"]["status"], "recorded")
        self.assertEqual(records["mask"]["status"], "recorded")
        self.assertEqual(g.undo_calls, [{"openChunk": True, "chunkName": "Moldavite Convert to OpenPBR"}, {"closeChunk": True}])

    def test_cycles_reads_converted_scalar_graph(self):
        g = self.cmds
        g.add("Transparent", "lambert")
        g.assigned("Transparent")
        g.image("OpacityMap")
        g.wire("OpacityMap.outColor", "Transparent.transparency")
        report = convert.convert_to_openpbr("all", cmds=g, print_lines=False)
        shader = report["materials"][0]["new_shader"]
        resolve = mock.Mock(return_value={"path": "/maps/OpacityMap.exr", "is_srgb": False})
        resolver = types.SimpleNamespace(_resolve_source=lambda *_: None, _find_connected_tex_info=resolve,
                                     _find_connected_normal_info=lambda *args, **kwargs: None)
        with mock.patch.dict(sys.modules, cycles_textures=resolver):
            texture = cm.read_material(g, shader).textures["alpha"]
        self.assertEqual(resolve.call_args.args[1], "input1")
        self.assertEqual(texture.output, "color")
        self.assertEqual(texture.scalar_operations, ("mean", "invert"))

        net = mock.Mock()
        net.node.side_effect = lambda name, _: name
        result = cm._Network.scalar_operations(net, "alpha", "Image", texture.output, texture.scalar_operations)
        self.assertEqual(result, ("Invert_alpha", "value"))
        net.connect.assert_any_call("Invert_alpha", "value2", "Mean_alpha", "value")
        net.set.assert_any_call("Invert_alpha", "value1", 1.0)

    def test_selection_and_rollback(self):
        g = self.cmds
        for shader in ("First", "Second"):
            g.add(shader, "lambert")
            g.assigned(shader)
        g.assigned("First", "FirstLockedSG")
        g.locked.add("FirstLockedSG.surfaceShader")
        g.selection = ["|FirstMesh"]
        report = convert.convert_to_openpbr(cmds=g, print_lines=False)
        self.assertEqual(report["converted"], 0)
        self.assertEqual([entry["material"] for entry in report["materials"]], ["First"])
        self.assertEqual(report["materials"][0]["status"], "failed")
        self.assertEqual(g.edges["FirstSG.surfaceShader"], "First.outColor")
        self.assertNotIn("First_openPBR", g.nodes)
        self.assertEqual(g.undo_calls[-1], {"closeChunk": True})

    def test_opt_in_standard_and_disabled_loose_matching(self):
        g = self.cmds
        g.add("Modern", "aiStandardSurface")
        g.assigned("Modern")
        g.selection = ["Modern"]
        report = convert.convert_to_openpbr(include_standard=True, cmds=g, print_lines=False)
        self.assertEqual(report["converted"], 1)
        self.assertEqual(report["searched_folders"], [])


if __name__ == "__main__":
    unittest.main()
