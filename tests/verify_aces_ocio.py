"""ACES output transform and colour-settings migration test (mayapy, no render).

1. Inside Maya the "aces" display transform is the exact OCIO ACES 1.0 SDR-video transform.
2. Hill's fit (used where OCIO is missing) stays within 0.03 of it in display values over a
   sweep of greys and saturated colours.
3. Scenes saved before the change: an untouched exposure 0.65 with the ACES mode becomes 1.0,
   a user-chosen value is kept, and the tone-map menu offers Filmic (Narkowicz).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def verify() -> None:
    from maya import cmds
    import PyOpenColorIO as ocio
    import silica_maya as silica
    import silica_pipeline as pipeline

    assert pipeline.aces_backend() == "ocio", "PyOpenColorIO is expected inside mayapy"

    greys = np.geomspace(1e-3, 64.0, 48, dtype=np.float32)
    colours = [(4.0, 0.5, 0.1), (0.05, 0.6, 0.02), (0.1, 0.2, 2.5), (8.0, 8.0, 0.2), (0.9, 0.05, 0.6)]
    samples = np.concatenate([np.repeat(greys[:, None], 3, axis=1), np.array(colours, dtype=np.float32)])
    image = samples[None, :, :]

    config = ocio.Config.CreateFromBuiltinConfig(pipeline.ACES_OCIO_CONFIG)
    transform = ocio.DisplayViewTransform(src=pipeline.ACES_OCIO_INPUT, display=pipeline.ACES_OCIO_DISPLAY,
                                          view=pipeline.ACES_OCIO_VIEW)
    expected = image.copy()
    config.getProcessor(transform).getDefaultCPUProcessor().applyRGB(expected)
    expected = np.clip(expected, 0.0, 1.0)

    got = pipeline.tonemap_display_np(image, "aces", 2.2)
    assert np.allclose(got, expected, atol=1e-6), "aces did not use the OCIO transform"
    fit = np.clip(pipeline.srgb_encode_np(pipeline.aces_fit_np(image)), 0.0, 1.0)
    fit_err = float(np.abs(fit - expected).max())
    assert fit_err < 0.03, f"ACES fit drifts {fit_err:.4f} from OCIO"

    old = np.clip(pipeline.srgb_encode_np(np.clip(
        (lambda x: (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))(image * 0.65), 0, 1)), 0, 1)
    old_err = float(np.abs(old - expected).max())

    # Migration of a scene saved with the old defaults
    node = silica.GLOBALS_NODE
    cmds.createNode("script", name=node)
    cmds.addAttr(node, longName="tonemapMode", attributeType="enum", enumName="ACES Filmic:Linear sRGB:Reinhard")
    cmds.addAttr(node, longName="exposure", attributeType="double", defaultValue=0.65)
    silica.ensure_globals_node()
    assert abs(cmds.getAttr(f"{node}.exposure") - 1.0) < 1e-9, cmds.getAttr(f"{node}.exposure")
    assert cmds.addAttr(f"{node}.tonemapMode", q=True, enumName=True) == silica._TONEMAP_ENUM
    cmds.setAttr(f"{node}.tonemapMode", 3)
    assert silica.read_render_settings()["tonemap"] == "filmic"
    cmds.setAttr(f"{node}.exposure", 0.65)
    silica.ensure_globals_node()  # already migrated: a value set later must stay
    assert abs(cmds.getAttr(f"{node}.exposure") - 0.65) < 1e-9

    cmds.file(new=True, force=True)
    cmds.createNode("script", name=node)
    cmds.addAttr(node, longName="tonemapMode", attributeType="enum", enumName="ACES Filmic:Linear sRGB:Reinhard")
    cmds.addAttr(node, longName="exposure", attributeType="double", defaultValue=0.65)
    cmds.setAttr(f"{node}.exposure", 0.9)
    silica.ensure_globals_node()
    assert abs(cmds.getAttr(f"{node}.exposure") - 0.9) < 1e-9, "a user-chosen exposure was changed"

    print(f"PASS ACES (OCIO exact; fit max error {fit_err:.4f}; previous curve differed by {old_err:.4f})")


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-aces-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify()
        finally:
            maya.standalone.uninitialize()
