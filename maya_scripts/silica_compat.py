"""Scenes, prefs and scripts from before the plugin was renamed from OpenMoonRay to Moldavite (21 Nov 2026).

What a scene saved by OpenMoonRay carries, and what migrate_scene() does with it:
- the settings node "openMoonRayGlobals" -> renamed to "silicaGlobals" (its attributes keep their names);
- defaultRenderGlobals.currentRenderer "openMoonRay" -> "silica";
- the plugin's dynamic attributes "moonray<Name>" on lights, meshes, curves, shaders, cameras, file
  nodes and VDB locators -> "silica<Name>". On a node of the scene itself the attribute is renamed.
  Maya does not rename attributes of referenced nodes, so there the new attribute is added and the
  old one connected into it: the readers see the new name and the value still follows the
  referenced file. That connection is made each time the scene opens and is not saved into it (the
  migration runs without undo, so Maya records no reference edits), so nothing breaks once the referenced
  file is saved with Moldavite, which migrates it for good.

The migration is idempotent, stays off the undo queue and runs from silica_maya.ensure_globals_node
(the first time in a Maya session, and for any scene that still has the old settings node) and
after every scene open, import and reference load (scene callbacks, batch included). Writers use
writable_plug(): on a referenced node the new attribute is driven by the old one, so values are set
on the old attribute (a reference edit, as before the rename).

Old Python module names (openmoonray_maya, ...) are kept as aliases of the new modules, so shelf
buttons and scripts saved before the rename keep working; `Render -r openMoonRay` keeps working
through rendererDesc/openMoonRayRenderer.xml.
"""

from __future__ import annotations

NODE = "silicaGlobals"
LEGACY_NODE = "openMoonRayGlobals"
RENDERER = "silica"
LEGACY_RENDERER = "openMoonRay"
LEGACY_SHELF = "OpenMoonRay"

# The plugin's dynamic scene attributes (new name -> old name). Compound colours list their
# children separately; the parent comes first.
_NAMES = (
    "MeshLight", "LightGroup", "LightIntensity", "LightExposure", "LightNormalize", "LightVisibleInCamera",
    "LightColor", "LightColorR", "LightColorG", "LightColorB", "LightShape", "IesProfile", "HdriTexture",
    "MtlxFile", "ShadowCatcher", "Holdout", "CurveRadius", "CurveTaper", "CurveTipRadius", "CurveShader",
    "RenderCurve",  # added after the rename: no OpenMoonRay scene carries it, listed for the name check
    "VdbFile", "VdbDensityGrid", "VdbDensity", "VdbColor", "VdbColorR", "VdbColorG", "VdbColorB",
    "Bokeh", "BokehSides", "BokehAngle", "BokehWeightStrength", "VectorDisplacement", "OrigTexture",
)
ATTRIBUTES = {f"silica{name}": f"moonray{name}" for name in _NAMES}
_COMPOUNDS = {"LightColor", "VdbColor"}
_CHILD = {f"moonray{c}{axis}" for c in _COMPOUNDS for axis in "RGB"}
_LEGACY_CURVE_STYLE = tuple(f"moonray{name}" for name in ("CurveRadius", "CurveTaper", "CurveTipRadius", "CurveShader"))


def legacy_attribute(name: str) -> str | None:
    """The OpenMoonRay name of a Moldavite scene attribute, or None."""
    return ATTRIBUTES.get(name)


def writable_plug(cmds, node: str, attr: str) -> str:
    """The plug to set for a plugin attribute: node.attr, or the old attribute that drives it on a
    referenced node (a connected plug cannot be set)."""
    plug = f"{node}.{attr}"
    legacy = ATTRIBUTES.get(attr)
    if not legacy or not cmds.attributeQuery(attr, node=node, exists=True):
        return plug
    for source in cmds.listConnections(plug, source=True, destination=False, plugs=True) or []:
        owner, _, name = source.rpartition(".")
        if name == legacy and cmds.ls(owner, long=True) == cmds.ls(node, long=True):
            return source
    return plug


def _referenced(cmds, node: str) -> bool:
    try:
        return bool(cmds.referenceQuery(node, isNodeReferenced=True))
    except RuntimeError:
        return False


def _connect_legacy(cmds, node: str, old: str, new: str) -> None:
    """Add `new` to a referenced node with the type of `old` and drive it from `old`."""
    plug = f"{node}.{old}"
    kind = cmds.getAttr(plug, type=True)
    if kind == "float3":
        cmds.addAttr(node, longName=new, attributeType="float3", usedAsColor=True)
        for axis in "RGB":
            cmds.addAttr(node, longName=f"{new}{axis}", attributeType="float", parent=new)
    elif kind == "string":
        cmds.addAttr(node, longName=new, dataType="string")
    elif kind in ("bool", "double", "float", "long", "short", "enum", "byte"):
        cmds.addAttr(node, longName=new, attributeType="double" if kind == "float" else kind)
    else:
        raise RuntimeError(f"{plug}: attribute type {kind} is not migrated")
    cmds.connectAttr(plug, f"{node}.{new}", force=True)


def migrate_scene(cmds, verbose: bool = True) -> dict:
    """Move the open scene from the OpenMoonRay names to the Moldavite names (see the module doc).
    Returns {"node": bool, "renderer": bool, "renamed": n, "connected": n, "curves": n, "skipped": [...]}."""
    undo = cmds.undoInfo(q=True, stateWithoutFlush=True)
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        return _migrate(cmds, verbose)
    finally:
        cmds.undoInfo(stateWithoutFlush=undo)


def _migrate(cmds, verbose: bool) -> dict:
    report = {"node": False, "renderer": False, "renamed": 0, "connected": 0, "curves": 0, "skipped": []}
    # OpenMoonRay rendered every standalone curve; Moldavite renders one only when asked (silicaRenderCurve,
    # aiRenderCurve) so rig controls stay out. Curves the old scene styled for rendering keep rendering.
    styled = set()
    for old in _LEGACY_CURVE_STYLE:
        for node in cmds.ls(f"*.{old}", objectsOnly=True, recursive=True, long=True) or []:
            # cmds.curve returns the transform: the style can sit there as well as on the shape.
            kind = cmds.nodeType(node)
            if kind == "nurbsCurve" or (kind == "transform" and cmds.listRelatives(node, shapes=True, type="nurbsCurve")):
                styled.add(node)
    styled = sorted(styled)
    if cmds.objExists(LEGACY_NODE) and not cmds.objExists(NODE):
        if _referenced(cmds, LEGACY_NODE):
            report["skipped"].append(f"{LEGACY_NODE} (referenced)")
        else:
            locked = bool((cmds.lockNode(LEGACY_NODE, q=True, lock=True) or [False])[0])
            try:
                if locked:
                    cmds.lockNode(LEGACY_NODE, lock=False)
                cmds.rename(LEGACY_NODE, NODE)
                report["node"] = True
            except RuntimeError as exc:
                report["skipped"].append(f"{LEGACY_NODE}: {exc}".strip())
            finally:
                node = NODE if report["node"] else LEGACY_NODE
                if locked and cmds.objExists(node):
                    cmds.lockNode(node, lock=True)
    try:
        if cmds.getAttr("defaultRenderGlobals.currentRenderer") == LEGACY_RENDERER:
            cmds.setAttr("defaultRenderGlobals.currentRenderer", RENDERER, type="string")
            report["renderer"] = True
    except (RuntimeError, ValueError):
        pass
    # Parents come before their colour children: a referenced compound is added with its children.
    for new, old in ATTRIBUTES.items():
        for node in sorted(set(cmds.ls(f"*.{old}", objectsOnly=True, recursive=True) or [])):
            if cmds.attributeQuery(new, node=node, exists=True):
                continue
            try:
                if _referenced(cmds, node):
                    if old in _CHILD:
                        continue  # its compound parent is connected as a whole
                    _connect_legacy(cmds, node, old, new)
                    report["connected"] += 1
                else:
                    cmds.renameAttr(f"{node}.{old}", new)  # long and short name; colour children are their own entries
                    report["renamed"] += 1
            except RuntimeError as exc:
                report["skipped"].append(f"{node}.{old}: {exc}".strip())
    for node in styled:
        if cmds.attributeQuery("silicaRenderCurve", node=node, exists=True):
            continue
        try:
            cmds.addAttr(node, longName="silicaRenderCurve", attributeType="bool", defaultValue=True)
            cmds.setAttr(f"{node}.silicaRenderCurve", True)
            report["curves"] += 1
        except RuntimeError as exc:
            report["skipped"].append(f"{node}.silicaRenderCurve: {exc}".strip())
    if verbose and (report["node"] or report["renderer"] or report["renamed"] or report["connected"]
                    or report["curves"] or report["skipped"]):
        parts = []
        if report["node"]:
            parts.append(f"{LEGACY_NODE} -> {NODE}")
        if report["renderer"]:
            parts.append(f"renderer {LEGACY_RENDERER} -> {RENDERER}")
        if report["renamed"]:
            parts.append(f"{report['renamed']} attribute(s) renamed")
        if report["connected"]:
            parts.append(f"{report['connected']} on referenced nodes connected (save those files once with Moldavite)")
        if report["curves"]:
            parts.append(f"{report['curves']} styled curve(s) keep rendering (silicaRenderCurve on)")
        if report["skipped"]:
            parts.append(f"not migrated: {report['skipped']}")
        print("[Moldavite] Scene moved from the OpenMoonRay names: " + "; ".join(parts))
    return report


def retire_legacy_shelf(cmds, mel) -> bool:
    """Remove the shelf Maya saved under the old name (its buttons point at the old icon paths), as
    Maya's deleteShelfTab does but without its confirmation dialog: the shelf optionVars are shifted,
    the tab deleted and shelf_OpenMoonRay.mel renamed to .deleted. GUI only; returns whether it ran."""
    import os

    if cmds.about(batch=True):
        return False
    top = mel.eval("global string $gShelfTopLevel; $tmp = $gShelfTopLevel;")
    if not top or not cmds.shelfLayout(f"{top}|{LEGACY_SHELF}", exists=True):
        return False
    count = cmds.shelfTabLayout(top, q=True, numberOfChildren=True)
    index = next((i for i in range(1, count + 1)
                  if cmds.optionVar(q=f"shelfName{i}") == LEGACY_SHELF), None)
    if index is not None:
        for i in range(index, count):
            nxt = i + 1
            cmds.optionVar(iv=(f"shelfLoad{i}", cmds.optionVar(q=f"shelfLoad{nxt}")),
                           sv=(f"shelfName{i}", cmds.optionVar(q=f"shelfName{nxt}")))
            cmds.optionVar(sv=(f"shelfAlign{i}", cmds.optionVar(q=f"shelfAlign{nxt}")
                               if cmds.optionVar(exists=f"shelfAlign{nxt}") else "left"))
            cmds.optionVar(sv=(f"shelfFile{i}", cmds.optionVar(q=f"shelfFile{nxt}")))
        for key in ("shelfLoad", "shelfName", "shelfAlign", "shelfFile"):
            cmds.optionVar(remove=f"{key}{count}")
    cmds.deleteUI(f"{top}|{LEGACY_SHELF}", layout=True)
    for folder in (cmds.internalVar(userShelfDir=True) or "").split(os.pathsep):
        path = os.path.join(folder, f"shelf_{LEGACY_SHELF}.mel")
        if os.path.isfile(path):
            os.replace(path, path + ".deleted")
    return True
