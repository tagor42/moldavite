"""Viewport 2.0's texture size limit while Moldavite's Cycles viewport is on (silica_viewport).

Why: a Moldavite viewport panel shows Textured (silica_viewport.PANEL_FLAGS: MayaHydra 0.8.3 leaves file
textures and UVs out otherwise), so Viewport 2.0 loads every file texture of the scene at the size
its limit allows (a large city scene: 81 textures of 4096x4096 RGBA8 with mips, 6.9 GB), although
nothing draws them under the Hydra override. Cycles reads the texture files itself, so the image
does not change (measured: mean absolute difference 0.012, noise). A scene copy with the limit
Custom at 128 px went from a 30 GB to a 22.5 GB peak.

What: while at least one panel shows Moldavite's Cycles viewport, hardwareRenderingGlobals (Render
Settings > Viewport 2.0 > Texture Max Resolution) is set to Custom at N pixels. N is the
environment variable SILICA_VP_VP2_TEXTURE_MAX: unset gives 128, 0 leaves Maya's setting alone,
anything else that is not a whole number >= 1 gives 128 with a printed warning. The scene's own
enableTextureMaxRes / textureMaxResMode / textureMaxResolution are remembered before the first
change and put back when the last Moldavite panel leaves the Cycles viewport, also through the panel's
own Renderer menu (silica_viewport watches Maya's render-override-changed message). Other Viewport
2.0 panels show low-resolution textures meanwhile.

The user's scene file never carries Moldavite's values: they go back just before a save
(kBeforeSave) and are applied again after it (kAfterSave) when a panel still shows the viewport.
File > New / Open put the values back and forget them (the new scene has its own); silica_viewport
applies the limit again when the viewport is back. The change never dirties the scene or the undo queue:
the attributes are set with undo recording off, and a scene that was unmodified is marked
unmodified again. A value the user changed while the limit was applied is left as it is.
"""

from __future__ import annotations

import os

from maya import cmds

ENV = "SILICA_VP_VP2_TEXTURE_MAX"
DEFAULT_MAX = 128
NODE = "hardwareRenderingGlobals"
# Attribute, the value Moldavite sets (the size is filled in), in the order they are set.
ENABLE, MODE, SIZE = "enableTextureMaxRes", "textureMaxResMode", "textureMaxResolution"
ATTRS = (ENABLE, MODE, SIZE)
CUSTOM = 1  # textureMaxResMode: 0 Automatic, 1 Custom
MAX_PIXELS = 16384

# saved: the scene's own values (None: nothing remembered); applied: Moldavite's values are set now;
# ours: the (enable, mode, size) tuple Moldavite set; warned: the invalid-variable warning was printed.
_STATE: dict = {"saved": None, "applied": False, "ours": None, "warned": False}


def parse_limit(text: str) -> tuple[int, bool]:
    """(pixels, valid) for the environment variable's text: empty is the default, 0 is "leave Maya
    alone", a whole number from 1 to MAX_PIXELS is that size; anything else is the default and
    not valid."""
    value = text.strip()
    if not value:
        return DEFAULT_MAX, True
    try:
        number = int(value)
    except ValueError:
        return DEFAULT_MAX, False
    if number < 0 or number > MAX_PIXELS:
        return DEFAULT_MAX, False
    return number, True


def limit() -> int:
    """Pixels from SILICA_VP_VP2_TEXTURE_MAX (0: leave Maya's setting alone)."""
    text = os.environ.get(ENV, "")
    number, valid = parse_limit(text)
    if not valid and not _STATE["warned"]:
        _STATE["warned"] = True
        print(f"[Moldavite] {ENV}='{text}' is not a whole number from 0 to {MAX_PIXELS}; "
              f"using {DEFAULT_MAX}")
    return number


def _present() -> bool:
    return bool(cmds.objExists(NODE)) and all(cmds.attributeQuery(a, node=NODE, exists=True) for a in ATTRS)


def _read() -> tuple:
    return (bool(cmds.getAttr(f"{NODE}.{ENABLE}")), int(cmds.getAttr(f"{NODE}.{MODE}")),
            int(cmds.getAttr(f"{NODE}.{SIZE}")))


def _write(values: tuple) -> None:
    """Set the three attributes without touching the undo queue or the scene's modified flag."""
    modified = bool(cmds.file(q=True, modified=True))
    undo = bool(cmds.undoInfo(q=True, stateWithoutFlush=True))
    cmds.undoInfo(stateWithoutFlush=False)
    try:
        cmds.setAttr(f"{NODE}.{ENABLE}", bool(values[0]))
        cmds.setAttr(f"{NODE}.{MODE}", int(values[1]))
        cmds.setAttr(f"{NODE}.{SIZE}", int(values[2]))
    finally:
        cmds.undoInfo(stateWithoutFlush=undo)
        if not modified:
            cmds.file(modified=False)


def apply(panels_show_cycles: bool) -> bool:
    """Set the limit when a panel shows Moldavite's viewport (panels_show_cycles) and the setting is
    on. Remembers the scene's own values on the first change only. True when the limit is set."""
    if not panels_show_cycles:
        return False
    pixels = limit()
    if pixels == 0 or not _present():
        return False
    if _STATE["saved"] is None:
        _STATE["saved"] = _read()
    if _STATE["applied"]:
        return True
    ours = (True, CUSTOM, pixels)
    _write(ours)
    _STATE["applied"], _STATE["ours"] = True, ours
    return True


def _put_back() -> None:
    """The scene's own values, unless the user changed Moldavite's meanwhile."""
    if _STATE["applied"] and _STATE["saved"] is not None:
        try:
            if _present() and _read() == _STATE["ours"]:
                _write(_STATE["saved"])
        except Exception as exc:  # a callback must not raise into Maya
            print(f"[Moldavite] Viewport 2.0 texture limit could not be put back: {exc}")
    _STATE["applied"], _STATE["ours"] = False, None


def release() -> None:
    """The last Moldavite panel left the Cycles viewport (or the plugin unloads): the scene's values
    go back and nothing stays remembered."""
    _put_back()
    _STATE["saved"] = None


def forget() -> None:
    """Before File > New / Open: nothing stays remembered, so the next scene's own values are the
    ones saved. Moldavite's values go back first, so a File > Open that fails or is cancelled leaves
    the scene that stays open with its own."""
    release()


def before_save() -> None:
    """kBeforeSave: the scene file gets the scene's own values."""
    _put_back()


def after_save(panels_show_cycles: bool) -> None:
    """kAfterSave: Moldavite's values again, when a panel still shows the viewport."""
    try:
        if panels_show_cycles:
            apply(True)
        else:
            _STATE["saved"] = None
    except Exception as exc:  # a callback must not raise into Maya
        print(f"[Moldavite] Viewport 2.0 texture limit could not be applied after the save: {exc}")
