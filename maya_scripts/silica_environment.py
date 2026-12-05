"""Moldavite Environment Light (Dome/Sky) and Directional Sun controls.

Creates and edits the standard Maya/Arnold nodes (aiSkyDomeLight or Moldavite HDRI ambientLight,
file texture, optional aiPhysicalSky, and directionalLight) that maya_usd_lights.py translates
directly to UsdLux DomeLight and DistantLight prims for Cycles.
"""

from __future__ import annotations

from pathlib import Path

ENV_WINDOW_NAME = "SilicaEnvironmentWindow"
DEFAULT_DOME_NAME = "Silica_EnvDome"
DEFAULT_SUN_NAME = "Silica_SunLight"
DEFAULT_FILE_NAME = "Silica_EnvHDRI_File"
DEFAULT_SKY_NAME = "Silica_EnvPhysicalSky"


def _has_node_type(cmds, node_type: str) -> bool:
    try:
        return node_type in set(cmds.allNodeTypes() or ())
    except Exception:
        return False


def _shape_of(cmds, node: str) -> str:
    if not node or not cmds.objExists(node):
        return ""
    if cmds.objectType(node, isAType="transform"):
        shapes = cmds.listRelatives(node, shapes=True, fullPath=True, noIntermediate=True) or []
        return shapes[0] if shapes else ""
    return (cmds.ls(node, long=True) or [node])[0]


def _transform_of(cmds, node: str) -> str:
    if not node or not cmds.objExists(node):
        return ""
    if cmds.objectType(node, isAType="transform"):
        return (cmds.ls(node, long=True) or [node])[0]
    parents = cmds.listRelatives(node, parent=True, fullPath=True) or []
    return parents[0] if parents else ""


def find_dome_light(cmds) -> tuple[str, str] | tuple[None, None]:
    """Return (transform, shape) for the scene's active dome light, or (None, None)."""
    if _has_node_type(cmds, "aiSkyDomeLight"):
        shapes = cmds.ls(type="aiSkyDomeLight", long=True) or []
        if shapes:
            return _transform_of(cmds, shapes[0]), shapes[0]
    for shape in cmds.ls(type="ambientLight", long=True) or []:
        drivers = cmds.listConnections(f"{shape}.color", source=True, destination=False) or []
        has_driver = any(cmds.nodeType(d) in ("file", "aiPhysicalSky") for d in drivers)
        has_legacy = (
            cmds.attributeQuery("silicaHdriTexture", node=shape, exists=True)
            and bool((cmds.getAttr(f"{shape}.silicaHdriTexture") or "").strip())
        )
        if has_driver or has_legacy:
            return _transform_of(cmds, shape), shape
    return None, None


def find_sun_light(cmds) -> tuple[str, str] | tuple[None, None]:
    """Return (transform, shape) for the scene's directional sun light, or (None, None)."""
    shapes = cmds.ls(type="directionalLight", long=True) or []
    if not shapes:
        return None, None
    for shape in shapes:
        tr = _transform_of(cmds, shape)
        if "sun" in tr.lower():
            return tr, shape
    return _transform_of(cmds, shapes[0]), shapes[0]


def ensure_dome_light(cmds, *, prefer_arnold: bool = True) -> tuple[str, str]:
    """Find or create the scene's dome light (aiSkyDomeLight when MtoA is loaded, else ambientLight)."""
    tr, shape = find_dome_light(cmds)
    if tr and shape:
        return tr, shape
    if prefer_arnold and _has_node_type(cmds, "aiSkyDomeLight"):
        tr = cmds.createNode("transform", name=DEFAULT_DOME_NAME)
        shape = cmds.createNode("aiSkyDomeLight", name=f"{DEFAULT_DOME_NAME}Shape", parent=tr)
        tr = (cmds.ls(tr, long=True) or [tr])[0]
        shape = (cmds.ls(shape, long=True) or [shape])[0]
        return tr, shape
    shape = cmds.ambientLight(name=DEFAULT_DOME_NAME, intensity=1.0)
    shape = (cmds.ls(shape, long=True) or [shape])[0]
    tr = _transform_of(cmds, shape)
    if not cmds.attributeQuery("exposure", node=shape, exists=True):
        cmds.addAttr(shape, longName="exposure", attributeType="double", defaultValue=0.0)
    if not cmds.attributeQuery("cameraVisibility", node=shape, exists=True):
        cmds.addAttr(shape, longName="cameraVisibility", attributeType="bool", defaultValue=True)
    return tr, shape


def ensure_sun_light(cmds) -> tuple[str, str]:
    """Find or create the scene's directional sun light."""
    tr, shape = find_sun_light(cmds)
    if tr and shape:
        return tr, shape
    shape = cmds.directionalLight(name=DEFAULT_SUN_NAME, intensity=2.5)
    shape = (cmds.ls(shape, long=True) or [shape])[0]
    tr = _transform_of(cmds, shape)
    cmds.setAttr(f"{shape}.useRayTraceShadows", True)
    for attr in ("lightAngle", "aiAngle"):
        if cmds.attributeQuery(attr, node=shape, exists=True):
            cmds.setAttr(f"{shape}.{attr}", 0.53)
    cmds.setAttr(f"{tr}.rotateX", -35.0)
    cmds.setAttr(f"{tr}.rotateY", 45.0)
    return tr, shape


def _disconnect_color_drivers(cmds, shape: str) -> None:
    conns = cmds.listConnections(f"{shape}.color", source=True, destination=False, plugs=True) or []
    for src in conns:
        try:
            cmds.disconnectAttr(src, f"{shape}.color")
        except Exception:
            pass


def _linked_physical_sky(cmds, shape: str) -> str | None:
    if not shape or not cmds.objExists(shape):
        return None
    drivers = cmds.listConnections(f"{shape}.color", source=True, destination=False) or []
    for d in drivers:
        if cmds.nodeType(d) == "aiPhysicalSky":
            return d
    return None


def _linked_file_node(cmds, shape: str) -> str | None:
    if not shape or not cmds.objExists(shape):
        return None
    drivers = cmds.listConnections(f"{shape}.color", source=True, destination=False) or []
    for d in drivers:
        if cmds.nodeType(d) == "file":
            return d
    return None


def configure_dome_light(
    cmds,
    *,
    intensity: float | None = None,
    exposure: float | None = None,
    color: tuple[float, float, float] | None = None,
    rotation: float | None = None,
    hdr_file: str | None = None,
    camera_visible: bool | None = None,
    reflection_visible: bool | None = None,
    transmission_visible: bool | None = None,
    use_physical_sky: bool | None = None,
    sky_turbidity: float | None = None,
    sky_elevation: float | None = None,
    sky_azimuth: float | None = None,
) -> dict:
    """Create or update the scene dome light with the exact Maya/Arnold attributes maya_usd_lights reads."""
    tr, shape = ensure_dome_light(cmds)
    kind = cmds.nodeType(shape)

    if intensity is not None:
        cmds.setAttr(f"{shape}.intensity", float(intensity))
    if exposure is not None:
        exp_attr = "aiExposure" if cmds.attributeQuery("aiExposure", node=shape, exists=True) else "exposure"
        if not cmds.attributeQuery(exp_attr, node=shape, exists=True):
            cmds.addAttr(shape, longName=exp_attr, attributeType="double", defaultValue=0.0)
        cmds.setAttr(f"{shape}.{exp_attr}", float(exposure))
    if rotation is not None:
        cmds.setAttr(f"{tr}.rotateY", float(rotation))

    if use_physical_sky is True:
        if not _has_node_type(cmds, "aiPhysicalSky"):
            raise RuntimeError("aiPhysicalSky requires the MtoA plug-in to be loaded.")
        sky = _linked_physical_sky(cmds, shape)
        if not sky:
            _disconnect_color_drivers(cmds, shape)
            sky = cmds.shadingNode("aiPhysicalSky", asTexture=True, name=DEFAULT_SKY_NAME)
            cmds.connectAttr(f"{sky}.outColor", f"{shape}.color", force=True)
        if sky_turbidity is not None and cmds.attributeQuery("turbidity", node=sky, exists=True):
            cmds.setAttr(f"{sky}.turbidity", float(sky_turbidity))
        if sky_elevation is not None and cmds.attributeQuery("elevation", node=sky, exists=True):
            cmds.setAttr(f"{sky}.elevation", float(sky_elevation))
        if sky_azimuth is not None and cmds.attributeQuery("azimuth", node=sky, exists=True):
            cmds.setAttr(f"{sky}.azimuth", float(sky_azimuth))
    elif use_physical_sky is False:
        sky = _linked_physical_sky(cmds, shape)
        if sky:
            _disconnect_color_drivers(cmds, shape)

    if hdr_file is not None:
        cleaned = str(hdr_file).strip()
        if cleaned:
            fnode = _linked_file_node(cmds, shape)
            if not fnode:
                _disconnect_color_drivers(cmds, shape)
                fnode = cmds.shadingNode("file", asTexture=True, isColorManaged=True, name=DEFAULT_FILE_NAME)
                cmds.connectAttr(f"{fnode}.outColor", f"{shape}.color", force=True)
            cmds.setAttr(f"{fnode}.fileTextureName", cleaned, type="string")
        else:
            if _linked_file_node(cmds, shape):
                _disconnect_color_drivers(cmds, shape)

    if color is not None and not _linked_file_node(cmds, shape) and not _linked_physical_sky(cmds, shape):
        cmds.setAttr(f"{shape}.color", float(color[0]), float(color[1]), float(color[2]), type="double3")

    if camera_visible is not None:
        if kind == "aiSkyDomeLight" and cmds.attributeQuery("camera", node=shape, exists=True):
            cmds.setAttr(f"{shape}.camera", 1.0 if camera_visible else 0.0)
        else:
            if not cmds.attributeQuery("cameraVisibility", node=shape, exists=True):
                cmds.addAttr(shape, longName="cameraVisibility", attributeType="bool", defaultValue=True)
            cmds.setAttr(f"{shape}.cameraVisibility", bool(camera_visible))

    if reflection_visible is not None and cmds.attributeQuery("aiSpecular", node=shape, exists=True):
        cmds.setAttr(f"{shape}.aiSpecular", 1.0 if reflection_visible else 0.0)

    if transmission_visible is not None:
        for attr in ("transmission", "aiTransmission"):
            if cmds.attributeQuery(attr, node=shape, exists=True):
                cmds.setAttr(f"{shape}.{attr}", 1.0 if transmission_visible else 0.0)
                break

    return read_environment_state(cmds)


def configure_sun_light(
    cmds,
    *,
    elevation: float | None = None,
    azimuth: float | None = None,
    intensity: float | None = None,
    exposure: float | None = None,
    color: tuple[float, float, float] | None = None,
    use_color_temperature: bool | None = None,
    color_temperature: float | None = None,
    angle: float | None = None,
    sync_physical_sky: bool = True,
) -> dict:
    """Create or update the scene directional sun light (and sync a linked aiPhysicalSky if present)."""
    tr, shape = ensure_sun_light(cmds)

    if elevation is not None:
        cmds.setAttr(f"{tr}.rotateX", -float(elevation))
    if azimuth is not None:
        cmds.setAttr(f"{tr}.rotateY", 90.0 - float(azimuth))
    if intensity is not None:
        cmds.setAttr(f"{shape}.intensity", float(intensity))
    if exposure is not None:
        import arnold_lights

        arnold_lights.set_light_exposure(cmds, shape, float(exposure))
    if color is not None:
        cmds.setAttr(f"{shape}.color", float(color[0]), float(color[1]), float(color[2]), type="double3")
    if use_color_temperature is not None and cmds.attributeQuery("aiUseColorTemperature", node=shape, exists=True):
        cmds.setAttr(f"{shape}.aiUseColorTemperature", bool(use_color_temperature))
    if color_temperature is not None and cmds.attributeQuery("aiColorTemperature", node=shape, exists=True):
        cmds.setAttr(f"{shape}.aiColorTemperature", float(color_temperature))
    if angle is not None:
        val = max(0.0, float(angle))
        for attr in ("lightAngle", "aiAngle"):
            if cmds.attributeQuery(attr, node=shape, exists=True):
                cmds.setAttr(f"{shape}.{attr}", val)

    if sync_physical_sky and (elevation is not None or azimuth is not None):
        _dome_tr, dome_shape = find_dome_light(cmds)
        sky = _linked_physical_sky(cmds, dome_shape) if dome_shape else None
        if sky:
            if elevation is not None and cmds.attributeQuery("elevation", node=sky, exists=True):
                cmds.setAttr(f"{sky}.elevation", float(elevation))
            if azimuth is not None and cmds.attributeQuery("azimuth", node=sky, exists=True):
                cmds.setAttr(f"{sky}.azimuth", float(azimuth))

    return read_environment_state(cmds)


def read_environment_state(cmds) -> dict:
    """Read current dome and sun node state from the active Maya scene."""
    dome_tr, dome_shape = find_dome_light(cmds)
    sun_tr, sun_shape = find_sun_light(cmds)

    dome: dict = {"exists": False}
    if dome_tr and dome_shape:
        kind = cmds.nodeType(dome_shape)
        exp_attr = "aiExposure" if cmds.attributeQuery("aiExposure", node=dome_shape, exists=True) else "exposure"
        exposure = float(cmds.getAttr(f"{dome_shape}.{exp_attr}")) if cmds.attributeQuery(exp_attr, node=dome_shape, exists=True) else 0.0
        fnode = _linked_file_node(cmds, dome_shape)
        sky = _linked_physical_sky(cmds, dome_shape)
        hdr = (cmds.getAttr(f"{fnode}.fileTextureName") or "").strip() if fnode else ""
        if kind == "aiSkyDomeLight" and cmds.attributeQuery("camera", node=dome_shape, exists=True):
            cam_vis = float(cmds.getAttr(f"{dome_shape}.camera")) > 0.0
        elif cmds.attributeQuery("cameraVisibility", node=dome_shape, exists=True):
            cam_vis = bool(cmds.getAttr(f"{dome_shape}.cameraVisibility"))
        else:
            cam_vis = True
        refl_vis = (
            float(cmds.getAttr(f"{dome_shape}.aiSpecular")) > 0.0
            if cmds.attributeQuery("aiSpecular", node=dome_shape, exists=True)
            else True
        )
        trans_attr = next(
            (a for a in ("transmission", "aiTransmission") if cmds.attributeQuery(a, node=dome_shape, exists=True)),
            None,
        )
        trans_vis = float(cmds.getAttr(f"{dome_shape}.{trans_attr}")) > 0.0 if trans_attr else True
        raw_col = cmds.getAttr(f"{dome_shape}.color")
        col = tuple(raw_col[0]) if isinstance(raw_col, list) and raw_col else (1.0, 1.0, 1.0)
        dome = {
            "exists": True,
            "transform": dome_tr,
            "shape": dome_shape,
            "kind": kind,
            "intensity": float(cmds.getAttr(f"{dome_shape}.intensity")),
            "exposure": exposure,
            "color": tuple(float(c) for c in col[:3]),
            "rotation": float(cmds.getAttr(f"{dome_tr}.rotateY")),
            "hdr_file": hdr,
            "camera_visible": cam_vis,
            "reflection_visible": refl_vis,
            "transmission_visible": trans_vis,
            "physical_sky": sky or "",
            "sky_turbidity": (
                float(cmds.getAttr(f"{sky}.turbidity"))
                if sky and cmds.attributeQuery("turbidity", node=sky, exists=True)
                else 3.0
            ),
        }

    sun: dict = {"exists": False}
    if sun_tr and sun_shape:
        rx = float(cmds.getAttr(f"{sun_tr}.rotateX"))
        ry = float(cmds.getAttr(f"{sun_tr}.rotateY"))
        raw_col = cmds.getAttr(f"{sun_shape}.color")
        col = tuple(raw_col[0]) if isinstance(raw_col, list) and raw_col else (1.0, 1.0, 1.0)
        angle_attr = "aiAngle" if cmds.attributeQuery("aiAngle", node=sun_shape, exists=True) else "lightAngle"
        angle = float(cmds.getAttr(f"{sun_shape}.{angle_attr}")) if cmds.attributeQuery(angle_attr, node=sun_shape, exists=True) else 0.53
        use_temp = (
            bool(cmds.getAttr(f"{sun_shape}.aiUseColorTemperature"))
            if cmds.attributeQuery("aiUseColorTemperature", node=sun_shape, exists=True)
            else False
        )
        temp = (
            float(cmds.getAttr(f"{sun_shape}.aiColorTemperature"))
            if cmds.attributeQuery("aiColorTemperature", node=sun_shape, exists=True)
            else 5500.0
        )
        exp_attr = "aiExposure" if cmds.attributeQuery("aiExposure", node=sun_shape, exists=True) else "exposure"
        exposure = float(cmds.getAttr(f"{sun_shape}.{exp_attr}")) if cmds.attributeQuery(exp_attr, node=sun_shape, exists=True) else 0.0
        sun = {
            "exists": True,
            "transform": sun_tr,
            "shape": sun_shape,
            "elevation": -rx,
            "azimuth": 90.0 - ry,
            "intensity": float(cmds.getAttr(f"{sun_shape}.intensity")),
            "exposure": exposure,
            "color": tuple(float(c) for c in col[:3]),
            "use_color_temperature": use_temp,
            "color_temperature": temp,
            "angle": angle,
        }

    return {"dome": dome, "sun": sun}


def show_environment_window(*_args) -> str:
    """Open the interactive Moldavite Environment & Sun window (no fixed small row heights)."""
    from maya import cmds

    if cmds.window(ENV_WINDOW_NAME, exists=True):
        cmds.deleteUI(ENV_WINDOW_NAME)

    state = read_environment_state(cmds)
    dome = state["dome"]
    sun = state["sun"]

    win = cmds.window(ENV_WINDOW_NAME, title="Moldavite — Environment & Sun", sizeable=True, widthHeight=(460, 580))
    cmds.setUITemplate("attributeEditorTemplate", pushTemplate=True)
    try:
        sc = cmds.scrollLayout(horizontalScrollBarThickness=0, childResizable=True)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=8, columnAttach=("both", 10), parent=sc)

        # --- Dome / Sky section ---
        cmds.frameLayout(label="Environment Dome / Sky", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)

        dome_status = dome["transform"].split("|")[-1] if dome["exists"] else "None (click Create or adjust a control)"
        dome_lbl = cmds.text(label=f"Active Dome: {dome_status}", align="left")
        dome_int = cmds.floatSliderGrp(
            label="Intensity", field=True, minValue=0.0, maxValue=10.0, fieldMaxValue=1000.0,
            value=dome.get("intensity", 1.0),
        )
        dome_exp = cmds.floatSliderGrp(
            label="Exposure (EV)", field=True, minValue=-8.0, maxValue=8.0, fieldMinValue=-20.0, fieldMaxValue=20.0,
            value=dome.get("exposure", 0.0),
        )
        dome_col = cmds.colorSliderGrp(label="Tint / Color", rgb=dome.get("color", (1.0, 1.0, 1.0)))
        dome_rot = cmds.floatSliderGrp(
            label="Rotation (Y deg)", field=True, minValue=-180.0, maxValue=180.0, fieldMinValue=-360.0, fieldMaxValue=360.0,
            value=dome.get("rotation", 0.0),
        )
        dome_hdr = cmds.textFieldGrp(label="HDRI / EXR File", text=dome.get("hdr_file", ""))
        dome_cam = cmds.checkBoxGrp(label="Visible in Camera", value1=dome.get("camera_visible", True))
        dome_refl = cmds.checkBoxGrp(label="Visible in Reflections", value1=dome.get("reflection_visible", True))
        dome_trans = cmds.checkBoxGrp(label="Visible in Transmission", value1=dome.get("transmission_visible", True))
        dome_psky = cmds.checkBoxGrp(
            label="Link aiPhysicalSky",
            value1=bool(dome.get("physical_sky")),
            enable=_has_node_type(cmds, "aiPhysicalSky"),
        )

        def _apply_dome(*_):
            res = configure_dome_light(
                cmds,
                intensity=cmds.floatSliderGrp(dome_int, q=True, value=True),
                exposure=cmds.floatSliderGrp(dome_exp, q=True, value=True),
                color=tuple(cmds.colorSliderGrp(dome_col, q=True, rgb=True)),
                rotation=cmds.floatSliderGrp(dome_rot, q=True, value=True),
                hdr_file=cmds.textFieldGrp(dome_hdr, q=True, text=True),
                camera_visible=cmds.checkBoxGrp(dome_cam, q=True, value1=True),
                reflection_visible=cmds.checkBoxGrp(dome_refl, q=True, value1=True),
                transmission_visible=cmds.checkBoxGrp(dome_trans, q=True, value1=True),
                use_physical_sky=cmds.checkBoxGrp(dome_psky, q=True, value1=True) if _has_node_type(cmds, "aiPhysicalSky") else None,
            )
            cmds.text(dome_lbl, e=True, label=f"Active Dome: {res['dome']['transform'].split('|')[-1]}")

        def _browse_hdr(*_):
            picked = cmds.fileDialog2(
                caption="Select HDRI / EXR Map",
                fileFilter="HDRI Images (*.exr *.hdr *.tx *.png *.jpg);;All Files (*.*)",
                fileMode=1,
            )
            if picked:
                cmds.textFieldGrp(dome_hdr, e=True, text=str(picked[0]))
                cmds.checkBoxGrp(dome_psky, e=True, value1=False)
                _apply_dome()

        for ctrl in (dome_int, dome_exp, dome_rot):
            cmds.floatSliderGrp(ctrl, e=True, changeCommand=_apply_dome)
        cmds.colorSliderGrp(dome_col, e=True, changeCommand=_apply_dome)
        cmds.textFieldGrp(dome_hdr, e=True, changeCommand=_apply_dome)
        for cb in (dome_cam, dome_refl, dome_trans, dome_psky):
            cmds.checkBoxGrp(cb, e=True, changeCommand=_apply_dome)

        import silica_maya

        silica_maya._button_row([
            {"label": "Create / Select Dome", "command": lambda *_: (ensure_dome_light(cmds), show_environment_window())},
            {"label": "Browse HDRI...", "command": _browse_hdr},
            {"label": "Clear HDRI", "command": lambda *_: (cmds.textFieldGrp(dome_hdr, e=True, text=""), _apply_dome())},
        ])
        cmds.setParent("..")
        cmds.setParent("..")

        # --- Directional Sun section ---
        cmds.frameLayout(label="Directional Sun", collapsable=True, collapse=False, marginWidth=8, marginHeight=6)
        cmds.columnLayout(adjustableColumn=True, rowSpacing=5)

        sun_status = sun["transform"].split("|")[-1] if sun["exists"] else "None (click Create or adjust a control)"
        sun_lbl = cmds.text(label=f"Active Sun: {sun_status}", align="left")
        sun_elev = cmds.floatSliderGrp(
            label="Elevation (deg)", field=True, minValue=0.0, maxValue=90.0, value=sun.get("elevation", 35.0),
        )
        sun_azim = cmds.floatSliderGrp(
            label="Azimuth (deg)", field=True, minValue=-180.0, maxValue=180.0, fieldMinValue=-360.0, fieldMaxValue=360.0,
            value=sun.get("azimuth", 45.0),
        )
        sun_int = cmds.floatSliderGrp(
            label="Intensity", field=True, minValue=0.0, maxValue=20.0, fieldMaxValue=1000.0,
            value=sun.get("intensity", 2.5),
        )
        sun_col = cmds.colorSliderGrp(label="Color", rgb=sun.get("color", (1.0, 1.0, 1.0)))
        sun_use_temp = cmds.checkBoxGrp(label="Use Color Temperature", value1=sun.get("use_color_temperature", False))
        sun_temp = cmds.floatSliderGrp(
            label="Temperature (K)", field=True, minValue=1500.0, maxValue=15000.0,
            value=sun.get("color_temperature", 5500.0),
        )
        sun_angle = cmds.floatSliderGrp(
            label="Angular Size (deg)", field=True, minValue=0.0, maxValue=15.0, fieldMaxValue=90.0,
            value=sun.get("angle", 0.53),
        )

        def _apply_sun(*_):
            res = configure_sun_light(
                cmds,
                elevation=cmds.floatSliderGrp(sun_elev, q=True, value=True),
                azimuth=cmds.floatSliderGrp(sun_azim, q=True, value=True),
                intensity=cmds.floatSliderGrp(sun_int, q=True, value=True),
                color=tuple(cmds.colorSliderGrp(sun_col, q=True, rgb=True)),
                use_color_temperature=cmds.checkBoxGrp(sun_use_temp, q=True, value1=True),
                color_temperature=cmds.floatSliderGrp(sun_temp, q=True, value=True),
                angle=cmds.floatSliderGrp(sun_angle, q=True, value=True),
                sync_physical_sky=True,
            )
            cmds.text(sun_lbl, e=True, label=f"Active Sun: {res['sun']['transform'].split('|')[-1]}")

        for ctrl in (sun_elev, sun_azim, sun_int, sun_temp, sun_angle):
            cmds.floatSliderGrp(ctrl, e=True, changeCommand=_apply_sun)
        cmds.colorSliderGrp(sun_col, e=True, changeCommand=_apply_sun)
        cmds.checkBoxGrp(sun_use_temp, e=True, changeCommand=_apply_sun)

        silica_maya._button_row([
            {"label": "Create / Select Sun", "command": lambda *_: (ensure_sun_light(cmds), show_environment_window())},
            {"label": "Refresh", "command": lambda *_: show_environment_window()},
        ])
        cmds.setParent("..")
        cmds.setParent("..")
    finally:
        cmds.setUITemplate(popTemplate=True)

    cmds.showWindow(win)
    return win
