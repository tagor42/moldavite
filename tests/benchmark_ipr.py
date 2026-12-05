"""Measure first Progressive preview in mayapy against a Maya scene supplied on the command line."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera", default="persp")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    import maya.standalone

    with TemporaryDirectory(prefix="silica-ipr-bench-") as directory:
        root = Path(directory)
        os.environ["MAYA_APP_DIR"] = str(root / "prefs")
        maya.standalone.initialize()
        try:
            from maya import cmds
            import cycles_render
            import silica_maya as silica
            from silica_render_view import _RenderWorker

            cmds.file(str(args.scene.resolve()), open=True, force=True, executeScriptNodes=False)
            settings = silica.read_render_settings()
            frames = []
            for n in range(args.samples):
                started = time.monotonic()
                _, env, meta = cycles_render.prepare_cycles_job(
                    str(root / f"test-{n:02d}.exr"),
                    camera=args.camera, spp=9, exec_mode="xpu", denoise_png=False,
                    export_aovs=False, adaptive=False,
                )
                exported = time.monotonic()
                worker = _RenderWorker(env, meta, progressive=True)
                errors = []

                def capture(state):
                    image = state["preview_image"]
                    frames.append({
                        "width": image.width(), "height": image.height(),
                        "export_s": round(exported - started, 4),
                        "first_preview_s": round(time.monotonic() - started, 4),
                    })
                    worker.cancel()

                worker.preview_ready.connect(capture)
                worker.failed.connect(errors.append)
                worker.run()
                if len(frames) != n + 1 or errors:
                    raise RuntimeError(errors or "Progressive render did not deliver a preview.")
            result = {
                "camera": args.camera,
                "final_size": [settings["width"], settings["height"]],
                "preview_spp": 1,
                "frames": frames,
                "median_first_preview_s": statistics.median(frame["first_preview_s"] for frame in frames),
            }
            args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        finally:
            maya.standalone.uninitialize()


if __name__ == "__main__":
    main()
