"""Shared golden scene builders for Maya.

The original fixtures were lit before exporter light units matched Arnold. Their cached
exposure offsets preserve the radiance those fixtures were designed with.
"""

from __future__ import annotations

import subprocess

# Stops = log2(old radiance / corrected radiance), with the old scene scale of 0.01.
LEGACY_EXPOSURE = {
    "areaLight": 9.636216250077132,            # log2(1e4 * 0.25 / pi)
    "areaLight_quadratic": 7.984720120604812,  # log2(1e4 / (4 * pi**2))
    "aiAreaLight": 9.636216250077132,          # log2(1e4 * 0.25 / pi)
    "pointLight": 9.636216250077132,           # log2(1e4 / (4 * pi))
    "spotLight": 11.636216250077132,           # log2(1e4 / pi)
    "directionalLight": 1.6514961294723187,    # log2(pi)
    "meshLight": 11.636216250077132,           # log2(1e4 / pi)
}



def render_curve(cmds, curve):
    """Mark a test curve to render: Moldavite, like Arnold, skips standalone curves (rig controls)
    unless aiRenderCurve or silicaRenderCurve is on."""
    shape = (cmds.listRelatives(curve, shapes=True, fullPath=True) or [curve])[0]
    if not cmds.attributeQuery("silicaRenderCurve", node=shape, exists=True):
        cmds.addAttr(shape, longName="silicaRenderCurve", attributeType="bool", defaultValue=True)
    cmds.setAttr(f"{shape}.silicaRenderCurve", True)

def _camera(cmds, name="GoldenCam", pos=(0.0, 1.2, 8.0), rot=(-8.0, 0.0, 0.0), focal=35.0):
    cam, _ = cmds.camera(name=name, focalLength=focal)
    cmds.move(*pos, cam)
    cmds.rotate(*rot, cam)
    return cam


def _openpbr(cmds, name, color, metal=0.0, rough=0.4, transmission=0.0, sss=0.0, coat=0.0, emission=0.0):
    shader = cmds.shadingNode("openPBRSurface", asShader=True, name=name)
    sg = cmds.sets(renderable=True, noSurfaceShader=True, empty=True, name=f"{name}SG")
    cmds.connectAttr(f"{shader}.outColor", f"{sg}.surfaceShader")
    cmds.setAttr(f"{shader}.baseColor", *color, type="double3")
    cmds.setAttr(f"{shader}.baseMetalness", metal)
    cmds.setAttr(f"{shader}.specularRoughness", rough)
    cmds.setAttr(f"{shader}.transmissionWeight", transmission)
    cmds.setAttr(f"{shader}.subsurfaceWeight", sss)
    cmds.setAttr(f"{shader}.coatWeight", coat)
    if emission:
        cmds.setAttr(f"{shader}.emissionLuminance", emission)
    return sg


def _assign(cmds, sg, *objects):
    cmds.sets(*objects, edit=True, forceElement=sg)


def _ground(cmds, silica):
    floor = cmds.polyPlane(name="Ground", width=20, height=20)[0]
    cmds.move(0, -1, 0, floor)
    _assign(cmds, _openpbr(cmds, "GroundMtl", (0.5, 0.5, 0.5), rough=0.8), floor)
    return floor


def _legacy_exposure(cmds, light, kind):
    """Give a test light the exposure that keeps its pre-fix look (see the module docstring)."""
    import arnold_lights

    shape = light if cmds.nodeType(light) == kind else (cmds.listRelatives(light, shapes=True) or [light])[0]
    arnold_lights.set_light_exposure(cmds, shape, LEGACY_EXPOSURE[kind])


def _area_light(cmds, name, pos, rot, intensity, scale=1.5):
    light = cmds.shadingNode("areaLight", asLight=True, name=name)
    tr = (cmds.listRelatives(light, parent=True) or [light])[0]
    cmds.setAttr(f"{light}.intensity" if cmds.objExists(f"{light}.intensity") else f"{tr}.intensity", intensity)
    _legacy_exposure(cmds, tr, "areaLight")
    cmds.move(*pos, tr)
    cmds.rotate(*rot, tr)
    cmds.scale(scale, scale, scale, tr)
    return tr


def scene_materials(cmds, silica, root):
    _ground(cmds, silica)
    specs = [
        ("Plastic", (0.8, 0.1, 0.1), dict(rough=0.35)),
        ("Gold", (1.0, 0.75, 0.3), dict(metal=1.0, rough=0.2)),
        ("Glass", (1.0, 1.0, 1.0), dict(transmission=1.0, rough=0.0)),
        ("Skin", (0.85, 0.6, 0.5), dict(sss=0.8, rough=0.5)),
        ("Coat", (0.1, 0.2, 0.7), dict(coat=1.0, rough=0.6)),
    ]
    for i, (name, color, kw) in enumerate(specs):
        sphere = cmds.polySphere(name=name, radius=0.7, sx=32, sy=24)[0]
        cmds.move(-3.2 + i * 1.6, -0.3, 0, sphere)
        _assign(cmds, _openpbr(cmds, f"{name}Mtl", color, **kw), sphere)
    _area_light(cmds, "Key", (2.0, 4.0, 4.0), (-45, 25, 0), 0.5)
    _legacy_exposure(cmds, cmds.directionalLight(name="Sun", intensity=0.3), "directionalLight")
    return _camera(cmds)


def scene_lights(cmds, silica, root):
    _ground(cmds, silica)
    wall = cmds.polyPlane(name="Wall", width=20, height=8)[0]
    cmds.rotate(90, 0, 0, wall)
    cmds.move(0, 3, -3, wall)
    _assign(cmds, _openpbr(cmds, "WallMtl", (0.7, 0.7, 0.7), rough=0.9), wall)
    cube = cmds.polyCube(name="Block", width=1.2, height=1.2, depth=1.2)[0]
    cmds.move(0, -0.4, 0, cube)
    _assign(cmds, _openpbr(cmds, "BlockMtl", (0.6, 0.6, 0.6), rough=0.5), cube)
    spot = cmds.spotLight(name="Spot", intensity=0.25, coneAngle=35, penumbra=8)
    _legacy_exposure(cmds, spot, "spotLight")
    spot_tr = cmds.listRelatives(spot, parent=True)[0]
    cmds.move(-2.5, 3.5, 2.5, spot_tr)
    cmds.rotate(-50, -40, 0, spot_tr)
    point = cmds.pointLight(name="Point", intensity=0.4, rgb=(1.0, 0.6, 0.3))
    _legacy_exposure(cmds, point, "pointLight")
    cmds.move(4.5, 0.5, 2.0, cmds.listRelatives(point, parent=True)[0])  # outside the frame
    _area_light(cmds, "Rect", (0.0, 4.5, 3.0), (-70, 0, 0), 0.3, scale=1.0)
    return _camera(cmds)


def scene_textures(cmds, silica, root):
    tex = root / "checker.png"
    oiiotool = silica._find_tool("oiiotool")
    subprocess.run([oiiotool, "--pattern", "checker:width=32:height=32:color1=0.9,0.85,0.2:color2=0.1,0.2,0.6",
                    "256x256", "3", "-d", "uint8", "-o", str(tex)], check=True, capture_output=True)
    plane = cmds.polyPlane(name="TexPlane", width=6, height=4)[0]
    cmds.rotate(80, 0, 0, plane)
    cmds.move(0, 0.8, 0, plane)
    sg = _openpbr(cmds, "TexMtl", (1, 1, 1), rough=0.6)
    shader = cmds.listConnections(f"{sg}.surfaceShader")[0]
    file_node = cmds.shadingNode("file", asTexture=True, name="Checker")
    place = cmds.shadingNode("place2dTexture", asUtility=True, name="CheckerPlace")
    cmds.connectAttr(f"{place}.outUV", f"{file_node}.uvCoord")
    cmds.setAttr(f"{place}.repeatU", 2.0)
    cmds.setAttr(f"{file_node}.fileTextureName", str(tex), type="string")
    cmds.connectAttr(f"{file_node}.outColor", f"{shader}.baseColor", force=True)
    _assign(cmds, sg, plane)
    _area_light(cmds, "Key", (0.0, 3.0, 5.0), (-30, 0, 0), 0.3)
    return _camera(cmds, pos=(0.0, 0.8, 6.0), rot=(0.0, 0.0, 0.0))


def scene_motion_dof(cmds, silica, root):
    _ground(cmds, silica)
    cube = cmds.polyCube(name="Mover", width=0.8, height=0.8, depth=0.8)[0]
    _assign(cmds, _openpbr(cmds, "MoverMtl", (0.9, 0.3, 0.1), rough=0.4), cube)
    cmds.setKeyframe(cube, attribute="translateX", time=0, value=-6.0)
    cmds.setKeyframe(cube, attribute="translateX", time=1, value=-2.0)
    cmds.setKeyframe(cube, attribute="translateX", time=2, value=2.0)
    cmds.keyTangent(cube, attribute="translateX", inTangentType="linear", outTangentType="linear")
    for i in range(5):
        post = cmds.polyCylinder(name=f"Post{i}", radius=0.15, height=2.0)[0]
        cmds.move(-3 + i * 1.5, 0, -1.5 - i * 1.2, post)
    _area_light(cmds, "Key", (2.0, 4.0, 4.0), (-45, 25, 0), 0.5)
    cam = _camera(cmds)
    shape = cmds.listRelatives(cam, shapes=True)[0]
    cmds.setAttr(f"{shape}.depthOfField", True)
    cmds.setAttr(f"{shape}.focusDistance", 8.0)
    cmds.setAttr(f"{shape}.fStop", 1.4)
    cmds.currentTime(1, edit=True)
    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.motionBlurShutter", 0.5)
    return cam


def scene_instancing_curves(cmds, silica, root):
    _ground(cmds, silica)
    base = cmds.polyCone(name="Tree", radius=0.4, height=1.4)[0]
    _assign(cmds, _openpbr(cmds, "TreeMtl", (0.15, 0.5, 0.2), rough=0.7), base)
    cmds.move(-2.5, -0.3, 0, base)
    for i in range(1, 6):
        inst = cmds.instance(base, name=f"TreeInst{i}")[0]
        cmds.move(-2.5 + i * 1.0, -0.3, -0.4 * i, inst)
    for i in range(12):
        x = -1.5 + i * 0.25
        strand = cmds.curve(name=f"Strand{i}", degree=3, point=[(x, -1, 1.5), (x + 0.1, -0.3, 1.5), (x - 0.1, 0.3, 1.6), (x, 0.9, 1.7)])
        render_curve(cmds, strand)
    _area_light(cmds, "Key", (2.0, 4.0, 4.0), (-45, 25, 0), 0.5)
    return _camera(cmds)


SCENES = {
    "materials": (scene_materials, {}),
    "lights": (scene_lights, {}),
    "textures": (scene_textures, {}),
    "motion_dof": (scene_motion_dof, {"enable_motion_blur": True}),
    "instancing_curves": (scene_instancing_curves, {}),
}


def scene_silica_dome(cmds, silica, root):
    from verify_cycles_silica_dome import build_scene, write_hdr

    texture = root / "sky.exr"
    write_hdr(silica._find_tool("oiiotool"), texture)
    camera, *_ = build_scene(cmds, silica, texture, new_scene=False)
    return camera


CYCLES_SCENES = {**SCENES, "silica_dome": (scene_silica_dome, {})}
