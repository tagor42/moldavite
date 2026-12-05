"""Verify distinct Cycles object mattes for Maya DAG instances and a NURBS curve."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_cycles_final_frame import manifest, read

WIDTH, HEIGHT = 320, 180


def verify(root: Path) -> None:
    from maya import cmds
    import silica_maya as silica

    # 1. DAG Instances (two transforms sharing one mesh shape)
    dag_a = cmds.polyCube(name="DagCubeA", w=1.0, h=1.0, d=1.0)[0]
    cmds.move(-3.2, 0.0, 0.0, dag_a)
    dag_b = cmds.instance(dag_a, name="DagCubeB")[0]
    cmds.move(-1.4, 0.0, 0.0, dag_b)

    # A separate curve uses its own matte ID. Curve (hair/fur strand)
    crv = cmds.curve(
        name="HairStrand",
        d=3,
        p=[(3.5, -1.3, 0.0), (3.8, -0.4, 0.0), (3.3, 0.5, 0.0), (3.6, 1.3, 0.0)],
    )
    crv_sh = cmds.listRelatives(crv, shapes=True, fullPath=True)[0]
    cmds.addAttr(crv_sh, longName="silicaCurveRadius", attributeType="double", defaultValue=0.28)
    cmds.addAttr(crv_sh, longName="silicaRenderCurve", attributeType="bool", defaultValue=True)

    camera, _ = cmds.camera(name="CryptoCam")
    cmds.setAttr(camera + ".translateZ", 12.0)
    cmds.directionalLight(name="KeyLight", intensity=1.5)

    g = silica.ensure_globals_node()
    for aov in ("Albedo", "Normal", "Depth"):
        cmds.setAttr(f"{g}.aov{aov}", False)
    cmds.setAttr(f"{g}.aovCryptomatte", True)
    cmds.currentTime(1, edit=True)

    out_exr = silica.render_frame(
        str(root / "crypto_ic.exr"),
        width=WIDTH,
        height=HEIGHT,
        spp=4,
        camera=camera,
        denoise_png=False,
        adaptive=False,
        export_aovs=True,
        exec_mode=os.environ.get("SILICA_TEST_EXEC_MODE", "metal"),
    )
    assert out_exr.exists() and out_exr.stat().st_size > 0
    crypto_exr = root / "aovs" / "crypto_ic.cryptomatte.exr"
    assert crypto_exr.exists() and crypto_exr.stat().st_size > 0

    tool = silica._find_tool("oiiotool")
    assert tool
    names = manifest(tool, crypto_exr)
    expected = [next(name for name in names if name.endswith(f"/{obj}"))
                for obj in ("DagCubeA", "DagCubeB", "HairStrand")]
    assert len({names[name] for name in expected}) == 3, names
    rank = read(tool, crypto_exr, "Cryptomatte00.R,Cryptomatte00.G,Cryptomatte00.B")
    ids = rank[:, :, 0].astype(np.float32).view(np.uint32)
    counts = {}
    for name in expected:
        bits = int(names[name], 16)
        if ((bits >> 23) & 0xFF) in (0, 255):
            bits ^= 1 << 23
        counts[name] = int(np.count_nonzero((ids == bits) & (rank[:, :, 1] > 0)))
        assert counts[name] >= 30, (name, counts)
    print("PASS distinct DAG and curve Cryptomatte IDs", counts)


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-crypto-ic-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
