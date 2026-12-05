"""Moldavite Studio Library — Calibrated OpenPBR Material Presets & Studio Light Rigs."""

from __future__ import annotations

from typing import Any

import arnold_lights

# 10 physically calibrated OpenPBR / StandardSurface material presets
MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "gold_24k": {
        "label": "24K Gold (Polished)",
        "category": "Metals",
        "swatch": "#d9a738",
        "attrs": {
            "baseColor": (1.0, 0.78, 0.34),
            "baseMetalness": 1.0,
            "specularRoughness": 0.14,
            "specularIOR": 1.5,
        },
    },
    "brushed_aluminum": {
        "label": "Brushed Aluminum",
        "category": "Metals",
        "swatch": "#b8c0c8",
        "attrs": {
            "baseColor": (0.86, 0.88, 0.90),
            "baseMetalness": 1.0,
            "specularRoughness": 0.28,
            "specularRoughnessAnisotropy": 0.45,
        },
    },
    "car_paint_metallic": {
        "label": "Car Paint Metallic (Crimson)",
        "category": "Automotive",
        "swatch": "#9c1622",
        "attrs": {
            "baseColor": (0.52, 0.04, 0.07),
            "baseMetalness": 0.65,
            "specularRoughness": 0.32,
            "coatWeight": 1.0,
            "coatRoughness": 0.04,
            "coatIOR": 1.55,
        },
    },
    "clear_crystal_glass": {
        "label": "Clear Crystal Glass",
        "category": "Glass & Liquids",
        "swatch": "#bfe6f5",
        "attrs": {
            "baseColor": (0.98, 0.99, 1.0),
            "baseWeight": 0.0,
            "specularRoughness": 0.02,
            "specularIOR": 1.52,
            "transmissionWeight": 1.0,
            "transmissionColor": (0.97, 0.99, 1.0),
        },
    },
    "frosted_glass": {
        "label": "Frosted Architectural Glass",
        "category": "Glass & Liquids",
        "swatch": "#d5e4ea",
        "attrs": {
            "baseColor": (0.95, 0.97, 0.99),
            "baseWeight": 0.0,
            "specularRoughness": 0.32,
            "specularIOR": 1.50,
            "transmissionWeight": 0.95,
            "transmissionColor": (0.92, 0.96, 0.98),
        },
    },
    "realistic_skin_sss": {
        "label": "Realistic Skin (Subsurface)",
        "category": "Organic",
        "swatch": "#d89c7c",
        "attrs": {
            "baseColor": (0.76, 0.50, 0.39),
            "specularRoughness": 0.38,
            "specularIOR": 1.40,
            "subsurfaceWeight": 0.65,
            "subsurfaceColor": (0.85, 0.32, 0.22),
            "subsurfaceRadiusScale": (0.8, 0.8, 0.8),
        },
    },
    "velvet_fabric": {
        "label": "Royal Velvet Fabric",
        "category": "Fabrics",
        "swatch": "#284c72",
        "attrs": {
            "baseColor": (0.08, 0.18, 0.34),
            "specularRoughness": 0.72,
            "fuzzWeight": 0.85,
            "fuzzColor": (0.35, 0.55, 0.85),
            "fuzzRoughness": 0.55,
        },
    },
    "polished_marble": {
        "label": "Polished Carrara Marble",
        "category": "Architectural",
        "swatch": "#e4e2dc",
        "attrs": {
            "baseColor": (0.86, 0.85, 0.82),
            "specularRoughness": 0.12,
            "specularIOR": 1.50,
            "coatWeight": 0.35,
            "coatRoughness": 0.08,
        },
    },
    "matte_concrete": {
        "label": "Architectural Concrete",
        "category": "Architectural",
        "swatch": "#808280",
        "attrs": {
            "baseColor": (0.42, 0.43, 0.41),
            "specularRoughness": 0.78,
            "specularWeight": 0.35,
            "specularIOR": 1.45,
        },
    },
    "clear_water": {
        "label": "Clear Pool Water",
        "category": "Glass & Liquids",
        "swatch": "#4db4d4",
        "attrs": {
            "baseColor": (0.85, 0.96, 1.0),
            "baseWeight": 0.0,
            "specularRoughness": 0.015,
            "specularIOR": 1.333,
            "transmissionWeight": 1.0,
            "transmissionColor": (0.82, 0.96, 0.99),
        },
    },
}


LIGHT_RIG_PRESETS: dict[str, dict[str, str]] = {
    "three_point_product": {
        "label": "3-Point Product Studio",
        "description": "Calibrated Key (5200K), Cool Fill (7200K), and Crisp Rim area lights with LPE Light Groups.",
    },
    "outdoor_physical_sky": {
        "label": "Outdoor Physical Sky & Sun",
        "description": "32-bit HDR Rayleigh/Mie sky dome paired with a warm golden-hour Directional Sun.",
    },
    "dramatic_rim_portrait": {
        "label": "Dramatic Rim Portrait",
        "description": "High-contrast warm side key with dual cool/magenta rim lights for hero characters.",
    },
    "softbox_hdri_dome": {
        "label": "Softbox Product HDRI Dome",
        "description": "Procedural 32-bit HDR studio dome with overhead softbox, warm key, cool fill, and rim strip.",
    },
    "warm_rim_hdri_dome": {
        "label": "Warm Rim Portrait HDRI Dome",
        "description": "Moody dark studio 32-bit HDR dome with amber key strip and crisp cyan rim light.",
    },
    "cyber_neon_hdri_dome": {
        "label": "Cyber Neon Studio HDRI Dome",
        "description": "Deep midnight 32-bit HDR dome with vibrant cyan and magenta vertical neon light strips.",
    },
}


_SHADER_ATTR_ALIASES = {
    "baseWeight": ("baseWeight", "base"),
    "baseMetalness": ("baseMetalness", "metalness"),
    "specularWeight": ("specularWeight", "specular"),
    "specularRoughnessAnisotropy": ("specularRoughnessAnisotropy", "specularAnisotropy"),
    "fuzzWeight": ("fuzzWeight", "sheen"),
    "fuzzColor": ("fuzzColor", "sheenColor"),
    "fuzzRoughness": ("fuzzRoughness", "sheenRoughness"),
    "transmissionWeight": ("transmissionWeight", "transmission"),
    "coatWeight": ("coatWeight", "coat"),
    "subsurfaceWeight": ("subsurfaceWeight", "subsurface"),
    "subsurfaceRadiusScale": ("subsurfaceRadiusScale", "subsurfaceScale"),
}


def resolve_shader_attr(cmds, shader: str, key: str) -> str | None:
    """Return the first preset attribute alias that exists on the shader."""
    return next((attr for attr in _SHADER_ATTR_ALIASES.get(key, (key,))
                 if cmds.attributeQuery(attr, node=shader, exists=True)), None)


def _set_shader_attr(shader: str, attr: str, value: Any) -> None:
    from maya import cmds

    resolved = resolve_shader_attr(cmds, shader, attr)
    if resolved is None:
        return
    plug = f"{shader}.{resolved}"
    target_type = cmds.getAttr(plug, type=True)
    components = tuple(map(float, value)) if isinstance(value, (tuple, list)) else (float(value),)
    if target_type in ("float3", "double3"):
        cmds.setAttr(plug, *(components * 3 if len(components) == 1 else components), type=target_type)
    else:
        if any(component != components[0] for component in components[1:]):
            raise ValueError(f"Cannot write non-uniform components {value!r} to scalar {plug}")
        cmds.setAttr(plug, components[0])


def create_material_preset(preset_key: str, assign_to_selection: bool = True) -> tuple[str, str]:
    """Creates a calibrated OpenPBR material preset and optionally assigns it to the current Maya selection."""
    from maya import cmds

    spec = MATERIAL_PRESETS.get(preset_key)
    if not spec:
        raise ValueError(f"Unknown material preset: {preset_key}")
    sel = cmds.ls(selection=True, long=True) or [] if assign_to_selection else []
    node_type = "openPBRSurface"
    try:
        shader = cmds.shadingNode(node_type, asShader=True, name=f"SILICA_{preset_key}_Mat")
    except Exception:
        shader = cmds.shadingNode("standardSurface", asShader=True, name=f"SILICA_{preset_key}_Mat")
    for attr, val in spec["attrs"].items():
        _set_shader_attr(shader, attr, val)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{shader}_SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader", force=True)
    if sel:
        cmds.sets(sel, edit=True, forceElement=sg)
        cmds.select(sel, replace=True)
    else:
        cmds.select(shader, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(
            amg=f"Moldavite Material created: <hl>{spec['label']}</hl>",
            pos="midCenterTop",
            fade=True,
        )
    return shader, sg


def create_light_rig(rig_key: str) -> str:
    """Creates one of the calibrated Moldavite Studio Light Rigs."""
    import tempfile
    from pathlib import Path
    from maya import cmds
    import silica_maya as silica

    if rig_key == "outdoor_physical_sky":
        res = silica.create_physical_sky_sun(elevation=28.0, azimuth=42.0, turbidity=2.5, sun_intensity=1.0, sky_intensity=1.0)
        return res["rig"]

    hdri_preset_map = {
        "softbox_hdri_dome": "softbox_studio",
        "warm_rim_hdri_dome": "warm_rim_portrait",
        "cyber_neon_hdri_dome": "cyber_neon_studio",
    }
    if rig_key in hdri_preset_map:
        preset_name = hdri_preset_map[rig_key]
        proj_root = Path(cmds.workspace(q=True, rootDirectory=True) or tempfile.gettempdir())
        hdri_dir = proj_root / "sourceimages" / "silica_hdri"
        try:
            hdri_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            hdri_dir = Path(tempfile.gettempdir()) / "silica_hdri"
            hdri_dir.mkdir(parents=True, exist_ok=True)
        oiiotool = silica._find_tool("oiiotool", ["/Applications/Autodesk/Arnold/mtoa/2027/bin/oiiotool"])
        ext = ".exr" if oiiotool else ".pfm"
        hdri_path = silica.pipeline.generate_studio_hdri_pfm(
            hdri_dir / f"{preset_name}{ext}",
            preset=preset_name,
            width=512,
            height=256,
            oiiotool=oiiotool,
        )
        dome = silica.create_hdri_skydome(str(hdri_path))
        if dome and not cmds.about(batch=True):
            cmds.inViewMessage(
                amg=f"Moldavite HDRI Dome created: <hl>{LIGHT_RIG_PRESETS[rig_key]['label']}</hl>",
                pos="midCenterTop",
                fade=True,
            )
        return dome or ""

    def _area(name: str, intensity: float, color: tuple[float, float, float], pos, rot, scale, group: str) -> str:
        tr, sh = silica._create_area_light(name)
        cmds.setAttr(f"{sh}.intensity", float(intensity))
        arnold_lights.set_light_exposure(cmds, sh, arnold_lights.LEGACY_EXPOSURE["areaLight"])
        cmds.setAttr(f"{sh}.color", *color, type="double3")
        cmds.setAttr(f"{sh}.useRayTraceShadows", True)
        cmds.addAttr(sh, longName="silicaLightGroup", dataType="string")
        cmds.setAttr(f"{sh}.silicaLightGroup", group, type="string")
        cmds.setAttr(f"{tr}.translate", *pos, type="double3")
        cmds.setAttr(f"{tr}.rotate", *rot, type="double3")
        cmds.setAttr(f"{tr}.scale", *scale, type="double3")
        return tr

    if rig_key == "three_point_product":
        lights = [
            _area("SILICA_Studio_Key", 4.5, (1.0, 0.96, 0.90), (260, 260, 260), (-35, 45, 0), (90, 90, 1), "key"),
            _area("SILICA_Studio_Fill", 1.8, (0.82, 0.90, 1.0), (-280, 180, 220), (-22, -52, 0), (130, 110, 1), "fill"),
            _area("SILICA_Studio_Rim", 3.2, (0.92, 0.96, 1.0), (0, 240, -300), (-32, 180, 0), (160, 50, 1), "rim"),
        ]
        rig = cmds.group(lights, name="Silica_3PointStudio_Rig")
    elif rig_key == "dramatic_rim_portrait":
        lights = [
            _area("SILICA_Hero_Key", 5.2, (1.0, 0.88, 0.74), (240, 220, 180), (-28, 55, 0), (65, 85, 1), "key"),
            _area("SILICA_Hero_RimCool", 4.8, (0.55, 0.78, 1.0), (-220, 210, -240), (-24, -135, 0), (75, 110, 1), "rim_cool"),
            _area("SILICA_Hero_RimWarm", 3.6, (1.0, 0.62, 0.42), (220, 190, -240), (-20, 135, 0), (70, 100, 1), "rim_warm"),
        ]
        rig = cmds.group(lights, name="Silica_DramaticRim_Rig")
    else:
        raise ValueError(f"Unknown light rig preset: {rig_key}")

    cmds.select(rig, replace=True)
    if not cmds.about(batch=True):
        cmds.inViewMessage(
            amg=f"Moldavite Light Rig created: <hl>{LIGHT_RIG_PRESETS[rig_key]['label']}</hl>",
            pos="midCenterTop",
            fade=True,
        )
    return rig


_LIBRARY_INSTANCE = None


def show_library_dialog():
    """Opens the PySide6 Moldavite Studio Material & Light Library dialog."""
    global _LIBRARY_INSTANCE
    from PySide6 import QtCore, QtGui, QtWidgets
    import silica_render_view as rv

    if _LIBRARY_INSTANCE is None:
        class SilicaLibraryDialog(QtWidgets.QDialog):
            def __init__(self, parent=None):
                super().__init__(parent or rv._maya_main_window())
                self.setObjectName("SilicaStudioLibraryDialog")
                self.setWindowTitle("Moldavite — Studio Material & Light Library")
                self.resize(580, 480)
                root = QtWidgets.QVBoxLayout(self)

                tabs = QtWidgets.QTabWidget()

                # Materials tab
                mat_w = QtWidgets.QWidget()
                mat_v = QtWidgets.QVBoxLayout(mat_w)
                self._chk_assign = QtWidgets.QCheckBox("Assign created material to currently selected objects")
                self._chk_assign.setChecked(True)
                mat_v.addWidget(self._chk_assign)

                scroll = QtWidgets.QScrollArea()
                scroll.setWidgetResizable(True)
                grid_w = QtWidgets.QWidget()
                grid = QtWidgets.QGridLayout(grid_w)
                grid.setSpacing(8)
                for idx, (key, spec) in enumerate(MATERIAL_PRESETS.items()):
                    btn = QtWidgets.QPushButton(f"{spec['label']}\n[{spec['category']}]")
                    btn.setMinimumHeight(56)
                    pm = QtGui.QPixmap(28, 28)
                    pm.fill(QtGui.QColor(spec["swatch"]))
                    btn.setIcon(QtGui.QIcon(pm))
                    btn.setIconSize(QtCore.QSize(28, 28))
                    btn.clicked.connect(lambda _=False, k=key: create_material_preset(k, self._chk_assign.isChecked()))
                    grid.addWidget(btn, idx // 2, idx % 2)
                scroll.setWidget(grid_w)
                mat_v.addWidget(scroll, 1)
                tabs.addTab(mat_w, "OpenPBR Materials (10)")

                # Light Rigs tab (scrollable for 6 presets)
                rig_scroll = QtWidgets.QScrollArea()
                rig_scroll.setWidgetResizable(True)
                rig_w = QtWidgets.QWidget()
                rig_v = QtWidgets.QVBoxLayout(rig_w)
                rig_v.setSpacing(8)
                for key, spec in LIGHT_RIG_PRESETS.items():
                    # Qt takes a single "&" in a group box title as a mnemonic and does not draw it.
                    box = QtWidgets.QGroupBox(spec["label"].replace("&", "&&"))
                    bv = QtWidgets.QHBoxLayout(box)
                    lbl = QtWidgets.QLabel(spec["description"])
                    lbl.setWordWrap(True)
                    btn = QtWidgets.QPushButton("Create Rig")
                    btn.setFixedWidth(110)
                    btn.clicked.connect(lambda _=False, k=key: create_light_rig(k))
                    bv.addWidget(lbl, 1)
                    bv.addWidget(btn)
                    rig_v.addWidget(box)
                rig_v.addStretch(1)
                rig_scroll.setWidget(rig_w)
                tabs.addTab(rig_scroll, f"Studio Light Rigs ({len(LIGHT_RIG_PRESETS)})")

                root.addWidget(tabs, 1)

        _LIBRARY_INSTANCE = SilicaLibraryDialog()

    _LIBRARY_INSTANCE.show()
    _LIBRARY_INSTANCE.raise_()
    _LIBRARY_INSTANCE.activateWindow()
    return _LIBRARY_INSTANCE
