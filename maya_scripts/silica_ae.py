"""Moldavite Maya Attribute Editor (AETemplateCustomContent) Integration.

Injects a clean, collapsible 'Moldavite' section into Maya's native Attribute Editor
for lights, meshes, shaders, curves, cameras, displacement shaders, and VDB volume
locators using Maya's editorTemplate + callCustom (new/replace) protocol so controls
stay inside the AE scroll layout and rebind cleanly when switching nodes.
"""

from __future__ import annotations

from arnold_lights import LEGACY_EXPOSURE

AE_CALLBACK_OWNER = "silicaAE"

LIGHT_NODE_TYPES = {
    "directionalLight", "pointLight", "spotLight", "areaLight", "ambientLight",
    "aiAreaLight", "aiSkyDomeLight", "aiMeshLight",
}
SHADER_NODE_TYPES = {
    "openPBRSurface", "standardSurface", "aiStandardSurface", "lambert", "blinn", "phong",
}
SUPPORTED_AE_TYPES = (
    LIGHT_NODE_TYPES | SHADER_NODE_TYPES
    | {"mesh", "nurbsCurve", "transform", "camera", "displacementShader"}
)

# Per-node-type state for callCustom new/replace reuse.
_AE_STATE: dict[str, dict] = {}


def _ensure_attr(node: str, attr: str, kind: str, default=None) -> str:
    from maya import cmds

    if not cmds.attributeQuery(attr, node=node, exists=True):
        if kind == "string":
            cmds.addAttr(node, longName=attr, dataType="string")
            if default is not None:
                cmds.setAttr(f"{node}.{attr}", str(default), type="string")
        elif kind == "bool":
            cmds.addAttr(node, longName=attr, attributeType="bool", defaultValue=bool(default))
        else:
            cmds.addAttr(node, longName=attr, attributeType="double", defaultValue=float(default or 0.0))
    import silica_compat

    return silica_compat.writable_plug(cmds, node, attr)  # a referenced node from before the rename: its old attribute


def _browse_and_set(ntype: str, attr: str, caption: str, file_filter: str) -> None:
    from maya import cmds

    node = (_AE_STATE.get(ntype) or {}).get("node")
    if not node or not cmds.objExists(node):
        return
    picked = cmds.fileDialog2(caption=caption, fileFilter=file_filter, fileMode=1)
    if picked:
        plug = _ensure_attr(node, attr, "string", "")
        cmds.setAttr(plug, str(picked[0]), type="string")


def _node_from_plug(plug_name: str) -> str:
    return (plug_name or "").split(".", 1)[0]


def _rebind_control(cmds, ctrl: str, kind: str, plug: str) -> None:
    if not ctrl:
        return
    if kind == "slider":
        if cmds.attrFieldSliderGrp(ctrl, exists=True):
            cmds.attrFieldSliderGrp(ctrl, edit=True, attribute=plug)
    else:
        if cmds.attrControlGrp(ctrl, exists=True):
            cmds.attrControlGrp(ctrl, edit=True, attribute=plug)


def _node_plugs(cmds, node_name: str, ntype: str) -> dict[str, str]:
    """Ensure and return the Moldavite attribute plugs for ``node_name``."""
    plugs: dict[str, str] = {}
    if ntype in LIGHT_NODE_TYPES:
        plugs["light_group"] = _ensure_attr(node_name, "silicaLightGroup", "string", "")
        if ntype in ("spotLight", "pointLight"):
            plugs["ies_profile"] = _ensure_attr(node_name, "silicaIesProfile", "string", "")
        elif ntype == "ambientLight":
            plugs["hdri_texture"] = _ensure_attr(node_name, "silicaHdriTexture", "string", "")
        elif ntype in ("areaLight", "aiAreaLight"):
            plugs["light_shape"] = _ensure_attr(node_name, "silicaLightShape", "string", "rect")
    elif ntype == "mesh":
        import silica_maya

        silica_maya.ensure_light_units_current()  # before adding mesh light attributes
        plugs["holdout"] = _ensure_attr(node_name, "silicaHoldout", "bool", False)
        plugs["mesh_light"] = _ensure_attr(node_name, "silicaMeshLight", "bool", False)
        plugs["light_intensity"] = _ensure_attr(node_name, "silicaLightIntensity", "double", 2.0)
        plugs["light_exposure"] = _ensure_attr(
            node_name, "silicaLightExposure", "double", LEGACY_EXPOSURE["meshLight"]
        )
        plugs["light_normalize"] = _ensure_attr(node_name, "silicaLightNormalize", "bool", True)
        plugs["light_visible"] = _ensure_attr(node_name, "silicaLightVisibleInCamera", "bool", True)
    elif ntype in SHADER_NODE_TYPES:
        plugs["shadow_catcher"] = _ensure_attr(node_name, "silicaShadowCatcher", "bool", False)
        plugs["mtlx_file"] = _ensure_attr(node_name, "silicaMtlxFile", "string", "")
    elif ntype == "nurbsCurve":
        plugs["render_curve"] = _ensure_attr(node_name, "silicaRenderCurve", "bool", False)
        plugs["curve_radius"] = _ensure_attr(node_name, "silicaCurveRadius", "double", 0.04)
        plugs["curve_taper"] = _ensure_attr(node_name, "silicaCurveTaper", "double", 0.3)
    elif ntype == "camera":
        plugs["bokeh"] = _ensure_attr(node_name, "silicaBokeh", "bool", False)
        plugs["bokeh_sides"] = _ensure_attr(node_name, "silicaBokehSides", "double", 6.0)
        plugs["bokeh_angle"] = _ensure_attr(node_name, "silicaBokehAngle", "double", 0.0)
        plugs["bokeh_weight"] = _ensure_attr(node_name, "silicaBokehWeightStrength", "double", 0.0)
    elif ntype == "displacementShader":
        plugs["vector_disp"] = _ensure_attr(node_name, "silicaVectorDisplacement", "bool", False)
    elif ntype == "transform":
        if cmds.attributeQuery("silicaVdbFile", node=node_name, exists=True):
            plugs["vdb_file"] = f"{node_name}.silicaVdbFile"
            if cmds.attributeQuery("silicaVdbDensityGrid", node=node_name, exists=True):
                plugs["vdb_grid"] = f"{node_name}.silicaVdbDensityGrid"
            if cmds.attributeQuery("silicaVdbDensity", node=node_name, exists=True):
                plugs["vdb_density"] = f"{node_name}.silicaVdbDensity"
    return plugs


def _ae_custom_new(plug_name: str) -> None:
    """editorTemplate -callCustom create callback: builds controls once per node type."""
    from maya import cmds

    node_name = _node_from_plug(plug_name)
    if not node_name or not cmds.objExists(node_name):
        return
    ntype = cmds.nodeType(node_name)
    if ntype not in SUPPORTED_AE_TYPES:
        return

    cmds.setUITemplate("attributeEditorTemplate", pushTemplate=True)
    try:
        col = cmds.columnLayout(adjustableColumn=True, rowSpacing=4)
        controls: dict[str, tuple[str, str]] = {}
        plugs = _node_plugs(cmds, node_name, ntype)

        if ntype in LIGHT_NODE_TYPES:
            controls["light_group"] = (
                "ctrl",
                cmds.attrControlGrp(label="Light Group (LPE)", attribute=plugs["light_group"]),
            )
            if ntype in ("spotLight", "pointLight"):
                controls["ies_profile"] = (
                    "ctrl",
                    cmds.attrControlGrp(label="IES Profile (.ies)", attribute=plugs["ies_profile"]),
                )
                cmds.button(
                    label="Browse IES Profile...",
                    command=lambda *_, nt=ntype: _browse_and_set(
                        nt, "silicaIesProfile", "Select IES Light Profile",
                        "IES Profiles (*.ies);;All Files (*.*)",
                    ),
                )
            elif ntype == "ambientLight":
                controls["hdri_texture"] = (
                    "ctrl",
                    cmds.attrControlGrp(label="HDRI Override Map", attribute=plugs["hdri_texture"]),
                )
            elif ntype in ("areaLight", "aiAreaLight"):
                controls["light_shape"] = (
                    "ctrl",
                    cmds.attrControlGrp(
                        label="Light Shape (rect/disk/cylinder/portal)", attribute=plugs["light_shape"]
                    ),
                )

        elif ntype == "mesh":
            controls["holdout"] = (
                "ctrl",
                cmds.attrControlGrp(label="Holdout / Matte", attribute=plugs["holdout"]),
            )
            controls["mesh_light"] = (
                "ctrl",
                cmds.attrControlGrp(label="Convert to MeshLight", attribute=plugs["mesh_light"]),
            )
            controls["light_intensity"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="MeshLight Intensity", attribute=plugs["light_intensity"],
                    sliderMinValue=0.0, sliderMaxValue=50.0, fieldMinValue=0.0, fieldMaxValue=1.0e9,
                ),
            )
            controls["light_exposure"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="MeshLight Exposure", attribute=plugs["light_exposure"],
                    sliderMinValue=-10.0, sliderMaxValue=20.0, fieldMinValue=-100.0, fieldMaxValue=100.0,
                ),
            )
            controls["light_normalize"] = (
                "ctrl",
                cmds.attrControlGrp(label="MeshLight Normalize", attribute=plugs["light_normalize"]),
            )
            controls["light_visible"] = (
                "ctrl",
                cmds.attrControlGrp(label="MeshLight Visible in Camera", attribute=plugs["light_visible"]),
            )

        elif ntype in SHADER_NODE_TYPES:
            controls["shadow_catcher"] = (
                "ctrl",
                cmds.attrControlGrp(label="Shadow Catcher", attribute=plugs["shadow_catcher"]),
            )
            controls["mtlx_file"] = (
                "ctrl",
                cmds.attrControlGrp(label="MaterialX (.mtlx) Override", attribute=plugs["mtlx_file"]),
            )
            cmds.button(
                label="Browse MaterialX (.mtlx)...",
                command=lambda *_, nt=ntype: _browse_and_set(
                    nt, "silicaMtlxFile", "Select MaterialX File",
                    "MaterialX (*.mtlx);;All Files (*.*)",
                ),
            )

        elif ntype == "nurbsCurve":
            controls["render_curve"] = (
                "ctrl",
                cmds.attrControlGrp(label="Render in Moldavite", attribute=plugs["render_curve"]),
            )
            controls["curve_radius"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="Curve Root Radius", attribute=plugs["curve_radius"], min=0.002, max=2.0,
                ),
            )
            controls["curve_taper"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="Tip Taper Ratio", attribute=plugs["curve_taper"], min=0.05, max=1.0,
                ),
            )

        elif ntype == "camera":
            controls["bokeh"] = (
                "ctrl",
                cmds.attrControlGrp(label="Enable Physical Bokeh Polygon", attribute=plugs["bokeh"]),
            )
            controls["bokeh_sides"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="Bokeh Aperture Blades", attribute=plugs["bokeh_sides"], min=0.0, max=16.0,
                ),
            )
            controls["bokeh_angle"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="Bokeh Rotation Angle", attribute=plugs["bokeh_angle"], min=0.0, max=360.0,
                ),
            )
            controls["bokeh_weight"] = (
                "slider",
                cmds.attrFieldSliderGrp(
                    label="Bokeh Edge Ring Strength", attribute=plugs["bokeh_weight"], min=0.0, max=1.0,
                ),
            )

        elif ntype == "displacementShader":
            controls["vector_disp"] = (
                "ctrl",
                cmds.attrControlGrp(label="Use 3D Vector Displacement", attribute=plugs["vector_disp"]),
            )

        elif ntype == "transform":
            _populate_vdb_controls(cmds, col, plugs, controls)

        cmds.setParent("..")
        _AE_STATE[ntype] = {"node": node_name, "layout": col, "controls": controls}
    finally:
        cmds.setUITemplate(popTemplate=True)


def _populate_vdb_controls(cmds, col: str, plugs: dict[str, str], controls: dict[str, tuple[str, str]]) -> None:
    """Build or toggle VDB locator controls on a transform AE layout."""
    has_vdb = "vdb_file" in plugs
    if cmds.columnLayout(col, exists=True):
        cmds.columnLayout(col, edit=True, visible=has_vdb, manage=has_vdb)
    if not has_vdb:
        return
    if "vdb_file" not in controls:
        prev = cmds.setParent(query=True)
        cmds.setParent(col)
        try:
            controls["vdb_file"] = (
                "ctrl",
                cmds.attrControlGrp(label="OpenVDB File (.vdb)", attribute=plugs["vdb_file"]),
            )
            if "vdb_grid" in plugs:
                controls["vdb_grid"] = (
                    "ctrl",
                    cmds.attrControlGrp(label="Density Grid", attribute=plugs["vdb_grid"]),
                )
            if "vdb_density" in plugs:
                controls["vdb_density"] = (
                    "slider",
                    cmds.attrFieldSliderGrp(
                        label="Density Multiplier", attribute=plugs["vdb_density"], min=0.0, max=10.0,
                    ),
                )
        finally:
            if prev:
                cmds.setParent(prev)
    else:
        for key in ("vdb_file", "vdb_grid", "vdb_density"):
            if key in plugs and key in controls:
                kind, ctrl = controls[key]
                _rebind_control(cmds, ctrl, kind, plugs[key])


def _ae_custom_replace(plug_name: str) -> None:
    """editorTemplate -callCustom replace callback: rebinds existing controls to the new node."""
    from maya import cmds

    node_name = _node_from_plug(plug_name)
    if not node_name or not cmds.objExists(node_name):
        return
    ntype = cmds.nodeType(node_name)
    if ntype not in SUPPORTED_AE_TYPES:
        return
    state = _AE_STATE.get(ntype)
    if not state or not cmds.columnLayout(state["layout"], exists=True):
        _ae_custom_new(plug_name)
        return

    state["node"] = node_name
    plugs = _node_plugs(cmds, node_name, ntype)
    if ntype == "transform":
        cmds.setUITemplate("attributeEditorTemplate", pushTemplate=True)
        try:
            _populate_vdb_controls(cmds, state["layout"], plugs, state["controls"])
        finally:
            cmds.setUITemplate(popTemplate=True)
        return

    for key, plug in plugs.items():
        entry = state["controls"].get(key)
        if entry:
            kind, ctrl = entry
            _rebind_control(cmds, ctrl, kind, plug)


def _build_ae_section(node_name: str) -> None:
    """Callback invoked by Maya's AETemplateCustomContent hook.

    Must issue only editorTemplate commands so Maya places the Moldavite section in its
    normal Attribute Editor flow and reuses controls cleanly across node selections.
    """
    from maya import cmds

    if not node_name or not cmds.objExists(node_name):
        return
    ntype = cmds.nodeType(node_name)
    if ntype not in SUPPORTED_AE_TYPES:
        return

    cmds.editorTemplate(beginLayout="Moldavite", collapse=(ntype == "transform"))
    cmds.editorTemplate("message", callCustom=[_ae_custom_new, _ae_custom_replace])
    cmds.editorTemplate(endLayout=True)


def register_ae_templates() -> None:
    """Registers Moldavite Attribute Editor custom content callbacks in interactive Maya."""
    from maya import cmds

    if cmds.about(batch=True):
        return
    try:
        cmds.callbacks(clearCallbacks=True, owner=AE_CALLBACK_OWNER)
    except Exception:
        pass
    cmds.callbacks(
        addCallback=_build_ae_section,
        hook="AETemplateCustomContent",
        owner=AE_CALLBACK_OWNER,
    )
