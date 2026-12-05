from importlib import import_module
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import MethodType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "maya_scripts"))


class FakeImage:
    Format_RGB888 = "RGB"
    Format_RGBA8888 = "RGBA"
    Format_Alpha8 = "A"

    def __init__(self, pixels, width, height, stride, fmt):
        self.pixels = pixels
        self.format = fmt
        self.width = lambda: width
        self.height = lambda: height
        aligned = (stride + 3) & ~3
        self.bytesPerLine = lambda: aligned
        self._buffer = b"".join(pixels[y * stride:(y + 1) * stride] + bytes(aligned - stride)
                               for y in range(height))
        self.save = mock.Mock()

    def constBits(self):
        return memoryview(self._buffer)

    def convertToFormat(self, fmt):
        if self.format == self.Format_RGBA8888 and fmt == self.Format_Alpha8:
            return FakeImage(self.pixels[3::4], self.width(), self.height(), self.width(), fmt)
        if self.format == self.Format_RGBA8888 and fmt == self.Format_RGB888:
            rgb = bytes(value for index, value in enumerate(self.pixels) if index % 4 != 3)
            return FakeImage(rgb, self.width(), self.height(), self.width() * 3, fmt)
        assert fmt == self.format, (fmt, self.format)
        return self

    def hasAlphaChannel(self):
        return self.format == self.Format_RGBA8888

    def setAlphaChannel(self, alpha):
        assert self.format == self.Format_RGB888 and alpha.format == self.Format_Alpha8
        rgba = b"".join(self.pixels[i * 3:i * 3 + 3] + bytes([a]) for i, a in enumerate(alpha.pixels))
        self.__init__(rgba, self.width(), self.height(), self.width() * 4, self.Format_RGBA8888)

    def copy(self):
        return self

    def scaled(self, *_args):
        return self

    def isNull(self):
        return False


class FrameBufferAlphaTest(unittest.TestCase):
    def setUp(self):
        qt = SimpleNamespace(
            QtCore=SimpleNamespace(QThread=object, Signal=lambda *_: None),
            QtGui=SimpleNamespace(QImage=FakeImage),
            QtWidgets=SimpleNamespace(QGraphicsView=object, QWidget=object, QMainWindow=object, QDialog=object,
                                      QFileDialog=mock.Mock()),
        )
        self.enterContext(mock.patch.dict(sys.modules, {"maya": SimpleNamespace(cmds=None), "PySide6": qt}))
        self.view = import_module("silica_render_view")
        self.enterContext(mock.patch.multiple(self.view, _np=np, QtGui=qt.QtGui, QtWidgets=qt.QtWidgets))
        self.dialog = qt.QtWidgets.QFileDialog
        self.associated = np.array([[[0.0625, 0.125, 0.1875], [100, 100, 100], [200, 200, 200]]], dtype=np.float32)
        self.alpha = np.array([[0.5, 3e-40, np.nan]], dtype=np.float32)
        self.fb = SimpleNamespace(
            _active_aov="Beauty", _channel="RGB", _transparent_bg=False, _info={"transparent_background": True},
            _hdr_data=(3, 1, self.associated, self.alpha), _ev=1.0, _tonemap_view="Linear sRGB",
            _light_mix_active=False, _region=None, _history=[], _aov_images={}, _orig_image=None,
            _quad_aov_mode=False, _ab_enabled=False, _aov_combo=mock.Mock(), _hist_list=mock.Mock(),
            _bloom=0, _bloom_threshold=1, _bloom_radius=4, _glare_type="fog_glow", _vignette=0,
            _wb_kelvin=6500, _highlight_burn=0, _depth_data=None, _fog_strength=0, _fog_start=50, _fog_end=1500,
            _contrast=0, _saturation=1, _sharpen=0, _shadows=0, _midtones=0, _highlights=0,
            _chroma_aberration=0, _film_grain=0, _tone_curve_points=((0, 0), (1, 1)), _cube_lut=None,
            _render_stamp_enabled=False, _clipping_warning=False, _view=mock.Mock(), _info_lbl=mock.Mock(),
        )
        for name in ("_tonemap_hdr_to_qimage", "_paint_render_stamp", "_finalize_display", "_on_save_as",
                     "_apply_display_adjustments", "_on_channel_changed", "_on_history_selected", "load_render"):
            setattr(self.fb, name, MethodType(getattr(self.view.SilicaFrameBuffer, name), self.fb))

    def test_finalize_keeps_the_written_still_colour_and_attaches_alpha(self):
        # The default view passes the written still: its RGB is already the render's straight display colour
        # (its own tonemap, exposure, gamma, Post-FX), so it is kept, not re-tonemapped by the view menu.
        base = FakeImage(bytes([77, 77, 77, 200, 10, 10, 255, 255, 255]), 3, 1, 9, FakeImage.Format_RGB888)
        self.fb._finalize_display(base, fit=True)
        self.assertEqual(self.fb._last_rgba_image.pixels, bytes((77, 77, 77, 128)) + bytes(8))
        self.assertEqual(self.fb._last_displayed_image.pixels, bytes((63, 63, 63, 48, 48, 48, 48, 48, 48)))

    def test_finalize_tonemaps_straight_hdr_and_composites_over_checker(self):
        self.fb._finalize_display(None, fit=True)
        self.assertEqual(self.fb._last_rgba_image.format, FakeImage.Format_RGBA8888)
        self.assertEqual(self.fb._last_rgba_image.pixels, bytes((137, 188, 225, 128)) + bytes(8))
        self.assertEqual(self.fb._last_displayed_image.pixels, bytes((93, 118, 137, 48, 48, 48, 48, 48, 48)))
        self.fb._view.set_image.assert_called_once_with(self.fb._last_displayed_image, fit=True)

    def test_finalize_preserves_the_provided_image_when_alpha_is_disabled(self):
        base = FakeImage(bytes([255] * 9), 3, 1, 9, FakeImage.Format_RGB888)
        for aov, channel, transparent in (("Depth", "RGB", True), ("Beauty", "R", True), ("Beauty", "RGB", False)):
            with self.subTest(aov=aov, channel=channel, transparent=transparent):
                self.fb._active_aov = aov
                self.fb._channel = channel
                self.fb._info["transparent_background"] = transparent
                self.fb._finalize_display(base)
                self.assertIs(self.fb._last_displayed_image, base)
                self.assertIsNone(self.fb._last_rgba_image)

    def test_light_mixer_updates_checker_and_the_rgba_used_by_save_image(self):
        self.fb._ev = 0
        self.fb._finalize_display()
        before = self.fb._last_rgba_image
        mixer = SimpleNamespace(
            _dims=(3, 1), _base=self.associated, _base_alpha=self.alpha, _layers={"Key": self.associated},
            _controls={"Key": (SimpleNamespace(isChecked=lambda: True), SimpleNamespace(value=lambda: 10), mock.Mock())},
        )
        with mock.patch.object(self.view, "_RENDER_VIEW_INSTANCE", self.fb):
            self.view.SilicaLightMixerDialog._remix(mixer)

        mixed = self.fb._last_rgba_image
        self.assertNotEqual(mixed.pixels, before.pixels)
        self.assertEqual(mixed.pixels, bytes((137, 188, 225, 128)) + bytes(8))
        self.assertEqual(self.fb._last_displayed_image.pixels[:3], bytes((93, 118, 137)))
        self.fb._view.set_image.assert_called_with(self.fb._last_displayed_image, fit=False)

        self.dialog.getSaveFileName.return_value = ("mixed.png", "PNG Lossless (*.png)")
        self.fb._on_save_as()
        mixed.save.assert_called_once_with("mixed.png", "PNG")
        before.save.assert_not_called()

    def test_history_still_saves_its_own_alpha_after_exr_is_removed(self):
        self.fb._ev = 0
        self.fb._tonemap_view = self.view._DEFAULT_TONEMAP_LABEL
        self.fb._display_exr_path = self.view.SilicaFrameBuffer._display_exr_path
        self.fb._load_hdr_exr = mock.Mock(side_effect=lambda path: self.hdr if Path(path).exists() else None)
        self.hdr = self.fb._hdr_data
        self.fb._load_depth_exr = mock.Mock(return_value=None)
        self.fb._update_info_label = mock.Mock()
        still = FakeImage(bytes((60, 90, 120, 128)) * 3, 3, 1, 12, FakeImage.Format_RGBA8888)
        with TemporaryDirectory() as temporary:
            exr = Path(temporary) / "render.exr"
            exr.touch()
            png = exr.with_suffix(".png")
            png.touch()
            with mock.patch.multiple(self.view.QtGui, QImage=mock.Mock(return_value=still), QPixmap=mock.Mock(),
                                     QIcon=mock.Mock(), create=True), \
                    mock.patch.object(self.view.QtCore, "Qt", mock.Mock(), create=True), \
                    mock.patch.object(self.view.QtWidgets, "QListWidgetItem", mock.Mock(), create=True):
                # Save the loaded still to history while the EXR is available.
                self.fb.load_render(png, {"exr": str(exr)})
            exr.unlink()
            self.fb._on_history_selected(0)

        self.dialog.getSaveFileName.return_value = ("history.png", "PNG Lossless (*.png)")
        self.fb._on_save_as()
        still.save.assert_called_once_with("history.png", "PNG")
        self.assertIsNone(self.fb._hdr_data)
        self.assertEqual(self.fb._last_displayed_image.pixels, still.pixels)

        self.fb._ev = -1
        self.fb._apply_display_adjustments()
        adjusted = self.fb._last_displayed_image
        self.assertEqual(adjusted.pixels, bytes((30, 45, 60, 128)) * 3)
        self.fb._on_save_as()
        adjusted.save.assert_called_once_with("history.png", "PNG")

    def test_light_mixer_save_image_survives_alpha_channel_round_trip(self):
        self.fb._ev = 0
        self.fb._tonemap_view = self.view._DEFAULT_TONEMAP_LABEL
        self.fb._orig_image = FakeImage(bytes((77, 77, 77)) * 3, 3, 1, 9, FakeImage.Format_RGB888)
        alpha = np.full((1, 3), 0.5, dtype=np.float32)
        mixer = SimpleNamespace(
            _dims=(3, 1), _base=self.associated, _base_alpha=alpha, _layers={"Key": self.associated},
            _controls={"Key": (SimpleNamespace(isChecked=lambda: True), SimpleNamespace(value=lambda: 10), mock.Mock())},
        )
        with mock.patch.object(self.view, "_RENDER_VIEW_INSTANCE", self.fb):
            self.view.SilicaLightMixerDialog._remix(mixer)
        mixed = self.fb._last_rgba_image.pixels
        self.fb._on_channel_changed("A")
        self.assertEqual(self.fb._last_displayed_image.pixels, bytes((128, 128, 128)) * 3)
        self.fb._on_channel_changed("RGB")
        self.assertEqual(self.fb._last_rgba_image.pixels, mixed)
        self.dialog.getSaveFileName.return_value = ("mixed.png", "PNG Lossless (*.png)")
        self.fb._on_save_as()
        self.fb._last_rgba_image.save.assert_called_once_with("mixed.png", "PNG")
