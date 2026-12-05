"""Moldavite — One-Click V-Ray & Arnold Scene Converter for Maya 2027.

Converts V-Ray (VRayMtl, VRayLightRectShape, VRayLightDomeShape, VRayLightSphereShape)
materials and lights and Arnold aiStandardSurface materials into native Maya 2027
OpenPBRSurface shaders and Maya lights while preserving connected texture networks and
ShadingGroup assignments. Arnold lights are left as they are: the exporter renders Maya and
Arnold lights with Arnold's meaning (arnold_lights.py), so converting them would only change it.
"""

from __future__ import annotations


def map_vray_mtl_params(src: dict) -> dict:
    """Maps VRayMtl scalar/color attributes to calibrated Maya 2027 openPBRSurface parameters."""
    diffuse = tuple(float(c) for c in src.get("color", (0.5, 0.5, 0.5))[:3])
    metalness = max(0.0, min(1.0, float(src.get("metalness", 0.0))))
    use_rough = bool(src.get("useRoughness", False))
    gloss = max(0.0, min(1.0, float(src.get("reflectionGlossiness", 0.8))))
    roughness = max(0.01, min(1.0, gloss if use_rough else (1.0 - gloss)))
    refl_col = tuple(float(c) for c in src.get("reflectionColor", (0.0, 0.0, 0.0))[:3])
    spec_weight = max(0.0, min(1.0, max(refl_col)))
    if metalness > 0.05:
        spec_weight = max(spec_weight, 1.0)
    refr_col = tuple(float(c) for c in src.get("refractionColor", (0.0, 0.0, 0.0))[:3])
    transmission = max(0.0, min(1.0, sum(refr_col) / 3.0))
    ior = max(1.01, float(src.get("refractionIOR", 1.5)))
    coat = max(0.0, min(1.0, float(src.get("coatAmount", 0.0))))
    coat_gloss = max(0.0, min(1.0, float(src.get("coatGlossiness", 0.9))))
    coat_rough = max(0.01, min(1.0, 1.0 - coat_gloss))
    illum = tuple(float(c) for c in src.get("illumColor", (0.0, 0.0, 0.0))[:3])
    em_lum = max(0.0, max(illum))
    op_col = tuple(float(c) for c in src.get("opacityMap", (1.0, 1.0, 1.0))[:3])
    opacity = max(0.0, min(1.0, sum(op_col) / 3.0))
    return {
        "baseColor": diffuse,
        "baseMetalness": metalness,
        "specularWeight": spec_weight,
        "specularRoughness": roughness,
        "specularIOR": ior,
        "transmissionWeight": transmission,
        "transmissionColor": refr_col if transmission > 0.01 else (1.0, 1.0, 1.0),
        "coatWeight": coat,
        "coatRoughness": coat_rough,
        "emissionColor": illum if em_lum > 0.001 else (1.0, 1.0, 1.0),
        "emissionLuminance": em_lum,
        "geometryOpacity": opacity,
    }


def map_arnold_surface_params(src: dict) -> dict:
    """Maps Arnold aiStandardSurface attributes to calibrated Maya 2027 openPBRSurface parameters."""
    bc = tuple(float(c) for c in src.get("baseColor", (0.8, 0.8, 0.8))[:3])
    bw = max(0.0, min(1.0, float(src.get("base", 1.0))))
    op = tuple(float(c) for c in src.get("opacity", (1.0, 1.0, 1.0))[:3])
    return {
        "baseWeight": bw,
        "baseColor": bc,
        "baseMetalness": max(0.0, min(1.0, float(src.get("metalness", 0.0)))),
        "specularWeight": max(0.0, min(1.0, float(src.get("specular", 1.0)))),
        "specularRoughness": max(0.01, min(1.0, float(src.get("specularRoughness", 0.2)))),
        "specularIOR": max(1.01, float(src.get("specularIOR", 1.5))),
        "coatWeight": max(0.0, min(1.0, float(src.get("coat", 0.0)))),
        "coatRoughness": max(0.01, min(1.0, float(src.get("coatRoughness", 0.1)))),
        "transmissionWeight": max(0.0, min(1.0, float(src.get("transmission", 0.0)))),
        "subsurfaceWeight": max(0.0, min(1.0, float(src.get("subsurface", 0.0)))),
        "emissionLuminance": max(0.0, float(src.get("emission", 0.0))),
        "emissionColor": tuple(float(c) for c in src.get("emissionColor", (1.0, 1.0, 1.0))[:3]),
        "geometryOpacity": max(0.0, min(1.0, sum(op) / 3.0)),
    }


def _safe_get(node: str, attr: str, default):
    from maya import cmds

    if not cmds.attributeQuery(attr, node=node, exists=True):
        return default
    try:
        val = cmds.getAttr(f"{node}.{attr}")
        if isinstance(val, list) and val and isinstance(val[0], tuple):
            return val[0]
        return val
    except Exception:
        return default


def _rewire_input(src_node: str, src_attr: str, dst_node: str, dst_attr: str) -> bool:
    from maya import cmds

    if not (cmds.attributeQuery(src_attr, node=src_node, exists=True) and cmds.attributeQuery(dst_attr, node=dst_node, exists=True)):
        return False
    conns = cmds.listConnections(f"{src_node}.{src_attr}", source=True, destination=False, plugs=True) or []
    if not conns:
        return False
    try:
        cmds.connectAttr(conns[0], f"{dst_node}.{dst_attr}", force=True)
        return True
    except Exception:
        return False


def _replace_shader_on_sgs(old_shader: str, new_shader: str) -> int:
    from maya import cmds

    sgs = cmds.listConnections(f"{old_shader}.outColor", source=False, destination=True, type="shadingEngine") or []
    count = 0
    for sg in set(sgs):
        try:
            cmds.connectAttr(f"{new_shader}.outColor", f"{sg}.surfaceShader", force=True)
            count += 1
        except Exception:
            pass
    return count


def _convert_materials() -> int:
    from maya import cmds

    converted = 0
    registered = set(cmds.allNodeTypes())

    if "VRayMtl" in registered:
        for node in cmds.ls(type="VRayMtl") or []:
            if cmds.referenceQuery(node, isNodeReferenced=True):
                continue
            params = map_vray_mtl_params({
                "color": _safe_get(node, "color", (0.5, 0.5, 0.5)),
                "metalness": _safe_get(node, "metalness", 0.0),
                "useRoughness": _safe_get(node, "useRoughness", False),
                "reflectionGlossiness": _safe_get(node, "reflectionGlossiness", 0.8),
                "reflectionColor": _safe_get(node, "reflectionColor", (0.0, 0.0, 0.0)),
                "refractionColor": _safe_get(node, "refractionColor", (0.0, 0.0, 0.0)),
                "refractionIOR": _safe_get(node, "refractionIOR", 1.5),
                "coatAmount": _safe_get(node, "coatAmount", 0.0),
                "coatGlossiness": _safe_get(node, "coatGlossiness", 0.9),
                "illumColor": _safe_get(node, "illumColor", (0.0, 0.0, 0.0)),
                "opacityMap": _safe_get(node, "opacityMap", (1.0, 1.0, 1.0)),
            })
            new_sh = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{node}_OpenPBR")
            for k, v in params.items():
                if cmds.attributeQuery(k, node=new_sh, exists=True):
                    if isinstance(v, tuple):
                        cmds.setAttr(f"{new_sh}.{k}", v[0], v[1], v[2], type="double3")
                    else:
                        cmds.setAttr(f"{new_sh}.{k}", v)
            _rewire_input(node, "color", new_sh, "baseColor")
            _rewire_input(node, "metalness", new_sh, "baseMetalness")
            _rewire_input(node, "bumpMap", new_sh, "normalCamera")
            _replace_shader_on_sgs(node, new_sh)
            converted += 1

    if "aiStandardSurface" in registered:
        for node in cmds.ls(type="aiStandardSurface") or []:
            if cmds.referenceQuery(node, isNodeReferenced=True):
                continue
            params = map_arnold_surface_params({
                "base": _safe_get(node, "base", 1.0),
                "baseColor": _safe_get(node, "baseColor", (0.8, 0.8, 0.8)),
                "metalness": _safe_get(node, "metalness", 0.0),
                "specular": _safe_get(node, "specular", 1.0),
                "specularRoughness": _safe_get(node, "specularRoughness", 0.2),
                "specularIOR": _safe_get(node, "specularIOR", 1.5),
                "coat": _safe_get(node, "coat", 0.0),
                "coatRoughness": _safe_get(node, "coatRoughness", 0.1),
                "transmission": _safe_get(node, "transmission", 0.0),
                "subsurface": _safe_get(node, "subsurface", 0.0),
                "emission": _safe_get(node, "emission", 0.0),
                "emissionColor": _safe_get(node, "emissionColor", (1.0, 1.0, 1.0)),
                "opacity": _safe_get(node, "opacity", (1.0, 1.0, 1.0)),
            })
            new_sh = cmds.shadingNode("openPBRSurface", asShader=True, name=f"{node}_OpenPBR")
            for k, v in params.items():
                if cmds.attributeQuery(k, node=new_sh, exists=True):
                    if isinstance(v, tuple):
                        cmds.setAttr(f"{new_sh}.{k}", v[0], v[1], v[2], type="double3")
                    else:
                        cmds.setAttr(f"{new_sh}.{k}", v)
            _rewire_input(node, "baseColor", new_sh, "baseColor")
            _rewire_input(node, "metalness", new_sh, "baseMetalness")
            _rewire_input(node, "specularRoughness", new_sh, "specularRoughness")
            _rewire_input(node, "normalCamera", new_sh, "normalCamera")
            _replace_shader_on_sgs(node, new_sh)
            converted += 1

    return converted


def _convert_lights() -> int:
    from maya import cmds
    from arnold_lights import set_light_exposure
    from silica_maya import _create_area_light

    converted = 0
    registered = set(cmds.allNodeTypes())

    for ltype in ("VRayLightRectShape",):
        if ltype not in registered:
            continue
        for shape in cmds.ls(type=ltype, long=True) or []:
            tr = (cmds.listRelatives(shape, parent=True, fullPath=True) or [None])[0]
            if not tr:
                continue
            mat = cmds.xform(tr, q=True, worldSpace=True, matrix=True)
            col = _safe_get(shape, "lightColor", _safe_get(shape, "color", (1.0, 1.0, 1.0)))
            intensity = float(_safe_get(shape, "intensityMult", _safe_get(shape, "intensity", 2.0)))
            exposure = float(_safe_get(shape, "aiExposure", _safe_get(shape, "exposure", 0.0)))
            new_tr, new_sh = _create_area_light(f"{tr.split('|')[-1]}_OMR")
            cmds.xform(new_tr, worldSpace=True, matrix=mat)
            cmds.setAttr(f"{new_sh}.color", col[0], col[1], col[2], type="double3")
            cmds.setAttr(f"{new_sh}.intensity", max(0.01, intensity))
            set_light_exposure(cmds, new_sh, exposure)
            _rewire_input(shape, "color", new_sh, "color")
            cmds.setAttr(f"{tr}.visibility", False)
            converted += 1

    for ltype in ("VRayLightDomeShape",):
        if ltype not in registered:
            continue
        for shape in cmds.ls(type=ltype, long=True) or []:
            tr = (cmds.listRelatives(shape, parent=True, fullPath=True) or [None])[0]
            if not tr:
                continue
            mat = cmds.xform(tr, q=True, worldSpace=True, matrix=True)
            col = _safe_get(shape, "lightColor", _safe_get(shape, "color", (1.0, 1.0, 1.0)))
            intensity = float(_safe_get(shape, "intensityMult", _safe_get(shape, "intensity", 1.0)))
            new_sh = cmds.ambientLight(name=f"{tr.split('|')[-1]}_OMRDome", intensity=max(0.01, intensity))
            new_tr = cmds.listRelatives(new_sh, parent=True, fullPath=True)[0]
            cmds.xform(new_tr, worldSpace=True, matrix=mat)
            cmds.setAttr(f"{new_sh}.color", col[0], col[1], col[2], type="double3")
            if not _rewire_input(shape, "domeTex", new_sh, "color"):
                _rewire_input(shape, "color", new_sh, "color")
            cmds.setAttr(f"{tr}.visibility", False)
            converted += 1

    if "VRayLightSphereShape" in registered:
        for shape in cmds.ls(type="VRayLightSphereShape", long=True) or []:
            tr = (cmds.listRelatives(shape, parent=True, fullPath=True) or [None])[0]
            if not tr:
                continue
            pos = cmds.xform(tr, q=True, worldSpace=True, translation=True)
            col = _safe_get(shape, "lightColor", (1.0, 1.0, 1.0))
            intensity = float(_safe_get(shape, "intensityMult", 2.0))
            rad = float(_safe_get(shape, "sphereRadius", 0.5))
            new_sh = cmds.pointLight(name=f"{tr.split('|')[-1]}_OMRSphere", intensity=max(0.01, intensity))
            new_tr = cmds.listRelatives(new_sh, parent=True, fullPath=True)[0]
            cmds.xform(new_tr, worldSpace=True, translation=pos)
            cmds.setAttr(f"{new_sh}.color", col[0], col[1], col[2], type="double3")
            if cmds.attributeQuery("lightRadius", node=new_sh, exists=True):
                cmds.setAttr(f"{new_sh}.lightRadius", max(0.05, rad))
            cmds.setAttr(f"{tr}.visibility", False)
            converted += 1

    return converted


def convert_scene_to_silica() -> dict:
    """Converts V-Ray and Arnold shaders/lights in the active Maya scene to native OpenPBR + Moldavite lights."""
    from maya import cmds

    mats = _convert_materials()
    lights = _convert_lights()
    if not cmds.about(batch=True):
        cmds.inViewMessage(
            amg=f"Moldavite Converter: <hl>{mats} shaders</hl>, <hl>{lights} lights</hl> converted.",
            pos="midCenterTop",
            fade=True,
        )
    return {"materials_converted": mats, "lights_converted": lights}


convert_scene_to_openmoonray = convert_scene_to_silica  # old name
