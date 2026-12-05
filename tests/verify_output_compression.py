"""Maya 2027 mayapy regression for output formats and sequence resume."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory



def wait_for_job(job: dict) -> dict:
    for _ in range(150):
        status = json.loads(Path(job["status_path"]).read_text())
        if status["state"] in ("completed", "error"):
            assert status["state"] == "completed", status
            return status
        time.sleep(0.2)
    raise AssertionError(f"Render queue timed out: {job['log_path']}")


def assert_video(path, frames: int, codec: str) -> None:
    """Check the encoded video by its stream info rather than its byte size.

    Byte size depends on image content (a dark frame compresses to almost nothing), so the
    previous size thresholds broke when the display transform changed.
    """
    import json
    import silica_maya as silica

    assert path and Path(path).is_file(), path
    ffprobe = silica._find_tool("ffprobe")
    assert ffprobe, "ffprobe not found"
    info = json.loads(subprocess.check_output([
        ffprobe, "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,nb_read_frames,width,height", "-of", "json", str(path),
    ], text=True))["streams"][0]
    assert info["codec_name"] == codec and int(info["nb_read_frames"]) == frames, info


def verify(root: Path) -> None:
    from maya import cmds
    import silica_maya as silica

    cmds.polyPlane(name="floor", width=16, height=16)
    s = cmds.polySphere(name="hero", radius=1.2)[0]
    cmds.move(0, 1.2, 0, s)
    cmds.directionalLight(name="key", intensity=1.8)
    cam, _ = cmds.camera(name="OutCam")
    cmds.setAttr(cam + ".translate", 0.0, 2.5, 8.0)
    cmds.setAttr(cam + ".rotate", -14.0, 0.0, 0.0)

    g = silica.ensure_globals_node()
    cmds.setAttr(f"{g}.exportAovs", False)
    cmds.currentTime(1, edit=True)

    # 1. PNG vs JPEG %80 vs JPEG %20 size comparison
    png_exr = silica.render_frame(
        str(root / "cmp_png.exr"), width=640, height=360, spp=4, camera=cam,
        denoise_png=False, write_preview=True, image_format="png", image_quality=90, keep_exr=True,
    )
    png_sz = png_exr.with_suffix(".png").stat().st_size

    jpg80 = silica.render_frame(
        str(root / "cmp_jpg80.exr"), width=640, height=360, spp=4, camera=cam,
        denoise_png=False, image_format="jpg", image_quality=80, keep_exr=False,
    )
    assert jpg80 == root / "cmp_jpg80.jpg"
    assert not jpg80.with_suffix(".exr").exists(), "keep_exr=False should remove .exr after JPEG write"
    jpg80_sz = jpg80.stat().st_size

    jpg20_exr = silica.render_frame(
        str(root / "cmp_jpg20.exr"), width=640, height=360, spp=4, camera=cam,
        denoise_png=False, write_preview=True, image_format="jpg", image_quality=20, keep_exr=False,
    )
    jpg20_sz = jpg20_exr.with_suffix(".jpg").stat().st_size

    tiff_exr = silica.render_frame(
        str(root / "cmp_tiff.exr"), width=640, height=360, spp=4, camera=cam,
        denoise_png=False, write_preview=True, image_format="tiff", image_quality=90, keep_exr=False,
    )
    tiff_sz = tiff_exr.with_suffix(".tif").stat().st_size

    assert 1000 < jpg20_sz < jpg80_sz < png_sz, (jpg20_sz, jpg80_sz, png_sz)
    assert tiff_sz > 1000, tiff_sz

    # 2. JPEG 80 preset followed by H.264 and H.265 encoding
    seq_dir = root / "seq_jpg80"
    silica.apply_output_preset("jpeg80")
    cmds.setAttr(f"{g}.outputDir", str(seq_dir), type="string")
    cmds.setAttr(f"{g}.outputName", "shot", type="string")
    cmds.setAttr("defaultResolution.width", 320)
    cmds.setAttr("defaultResolution.height", 180)
    cmds.setAttr("defaultRenderGlobals.startFrame", 1)
    cmds.setAttr("defaultRenderGlobals.endFrame", 3)
    silica.apply_quality_preset(0)
    cmds.setAttr(f"{g}.enableDenoise", False)

    seq_res = silica.render_sequence_from_settings(background=False)
    assert seq_res["frames_rendered_now"] == 3 and seq_res["video_path"] is None
    assert len(list(seq_dir.glob("shot.*.jpg"))) == 3
    assert len(list(seq_dir.glob("shot.*.exr"))) == 0, "keepExr=False should keep folder free of EXRs"

    # Convert existing JPEG %80 sequence to H.264 (CRF 22)
    cmds.setAttr(f"{g}.videoFormat", 0)  # H.264
    cmds.setAttr(f"{g}.videoCrf", 22)
    h264_mp4 = silica.encode_existing_sequence_from_settings()
    assert_video(h264_mp4, 3, "h264")

    # Convert same JPEG %80 sequence to H.265 / HEVC (CRF 24)
    cmds.setAttr(f"{g}.videoFormat", 3)  # H.265
    cmds.setAttr(f"{g}.videoCrf", 24)
    cmds.setAttr(f"{g}.outputName", "shot", type="string")
    h265_mp4 = silica.encode_existing_sequence_from_settings()
    assert_video(h265_mp4, 3, "hevc")

    # 3. Background queue with JPEG %80 + H.264 + keep_exr=False
    q_dir = root / "queue_jpg80"
    job = silica.submit_background_sequence(
        str(q_dir), name="qshot", start_frame=1, end_frame=2, width=320, height=180, spp=4,
        camera=cam, denoise=False, export_aovs=False, make_video=True, video_codec="h264",
        image_format="jpg", image_quality=80, keep_exr=False, video_crf=22, video_preset="fast",
    )
    st = wait_for_job(job)
    assert st["frames_completed"] == 2, st
    assert len(list(q_dir.glob("qshot.*.jpg"))) == 2
    assert len(list(q_dir.glob("qshot.*.exr"))) == 0
    assert_video(st["video_path"], 2, "h264")

    # Rebuild just the missing JPEG and multipart EXR using the retained beauty and AOV.
    cmds.setAttr(f"{g}.multilayerExr", True)
    cmds.setAttr(f"{g}.aovAlbedo", False)
    cmds.setAttr(f"{g}.aovDepth", False)
    cmds.setAttr(f"{g}.aovNormal", True)
    seq = dict(
        output_dir=str(q_dir), name="resumeshot", start_frame=1, end_frame=2,
        width=160, height=90, spp=4, camera=cam, denoise=False, make_video=False,
        image_format="jpg", keep_exr=True,
    )
    cmds.currentTime(7, edit=True)
    cmds.file(rename=str(root / "resume_scene.ma"))
    cmds.file(save=True, type="mayaAscii")
    first = silica.submit_background_sequence(**seq)
    assert first["frames_exported"] == 2 and wait_for_job(first)["frames_completed"] == 2
    exr = q_dir / "resumeshot.0001.exr"
    img = exr.with_suffix(".jpg")
    multilayer = exr.with_suffix(".multilayer.exr")
    original_mtime = exr.stat().st_mtime_ns
    img.unlink()
    multilayer.unlink()
    resume = silica.submit_background_sequence(**seq)
    assert wait_for_job(resume)["frames_completed"] == 2
    assert img.stat().st_size > 0 and multilayer.stat().st_size > 0
    assert exr.stat().st_mtime_ns == original_mtime and cmds.currentTime(q=True) == 7

    previous_image = img.read_bytes()
    changed_image = silica.submit_background_sequence(**seq, exposure=0.2)
    assert wait_for_job(changed_image)["frames_completed"] == 2
    assert img.read_bytes() != previous_image and exr.stat().st_mtime_ns == original_mtime

    resized = silica.submit_background_sequence(**{**seq, "width": 192})
    assert wait_for_job(resized)["frames_completed"] == 2
    oiiotool = silica._find_tool("oiiotool")
    dimensions = subprocess.check_output([oiiotool, "--info", str(exr)], text=True)
    assert "192 x" in dimensions, dimensions

    # Unsaved edits must reach the USD stage even if scene path and render settings match.
    before_edit = exr.read_bytes()
    cmds.setAttr(f"{s}.translateX", 1.5)
    edited = silica.submit_background_sequence(**{**seq, "width": 192})
    assert wait_for_job(edited)["frames_completed"] == 2
    assert before_edit != exr.read_bytes()
    cmds.file(save=True, type="mayaAscii")

    # The stock JPEG-only setting creates an image without denoise, video or a retained beauty EXR.
    seq.update(name="jpegonly", end_frame=1, keep_exr=False)
    wait_for_job(silica.submit_background_sequence(**seq))
    assert (q_dir / "jpegonly.0001.jpg").stat().st_size > 0
    assert (q_dir / "jpegonly.0001.multilayer.exr").stat().st_size > 0
    assert not (q_dir / "jpegonly.0001.exr").exists()
    jpeg = q_dir / "jpegonly.0001.jpg"
    jpeg_mtime = jpeg.stat().st_mtime_ns
    resume = silica.submit_background_sequence(**seq)
    assert wait_for_job(resume)["frames_completed"] == 1 and jpeg.stat().st_mtime_ns == jpeg_mtime
    (q_dir / "aovs/jpegonly.0001.normal.exr").write_bytes(b"")
    repair = silica.submit_background_sequence(**seq)
    assert wait_for_job(repair)["frames_completed"] == 1 and jpeg.stat().st_mtime_ns != jpeg_mtime

    seq.update(name="exronly", image_format="exr", denoise=True, export_aovs=False)
    wait_for_job(silica.submit_background_sequence(**seq))
    assert (q_dir / "exronly.0001.exr").stat().st_size > 0
    assert not (q_dir / "exronly.0001.png").exists()

    print(
        f"PASS output compression: PNG={png_sz//1024}KB, JPEG80={jpg80_sz//1024}KB, "
        f"JPEG20={jpg20_sz//1024}KB, TIFF={tiff_sz//1024}KB, H264/H265 + queue OK"
    )


if __name__ == "__main__":
    import maya.standalone

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))
    with TemporaryDirectory(prefix="silica-outcmp-") as tmp:
        os.environ["MAYA_APP_DIR"] = str(Path(tmp) / "prefs")
        maya.standalone.initialize(name="python")
        try:
            verify(Path(tmp))
        finally:
            maya.standalone.uninitialize()
