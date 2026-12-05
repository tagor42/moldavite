"""Camera export with stand-ins for Maya and USD."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "maya_scripts"))
import cycles_render  # noqa: E402
import silica_viewport_overrides as viewport  # noqa: E402


def axes(x, y, z):
    # A 90-degree rotation about Y, with scale in the camera's local axes.
    return ((0, 0, -x), (0, y, 0), (z, 0, 0))


class CameraScaleTests(unittest.TestCase):
    def test_uniform_and_non_uniform_scale(self):
        scale = cycles_render.camera_transform_scale
        self.assertEqual(scale(axes(1, 1, 1)), (1.0, False, None))
        self.assertEqual(scale(axes(100, 100, 100)), (100.0, True, None))
        z, bake, warning = scale(axes(2, 3, 4))
        self.assertEqual((z, bake), (4.0, True))
        self.assertIn("camera-local Z", warning)
        z, bake, warning = scale(((1, 0, 0), (0, 1, 0), (0.6, 0, 0.8)))
        self.assertEqual((z, bake), (1.0, True))
        self.assertIn("shear", warning)


class ExportCameraTests(unittest.TestCase):
    def setUp(self):
        self.camera = mock.Mock()
        self.camera.GetPath.return_value = "/Group/Camera"
        self.camera.GetPrim().GetChildren.return_value = []
        self.matrix = mock.Mock()
        self.matrix.GetRow3.side_effect = axes(100, 100, 100).__getitem__
        self.camera.ComputeLocalToWorldTransform.return_value = self.matrix
        self.op = self.camera.MakeMatrixXform.return_value
        self.attrs = {}
        for name, value in {"FocalLength": 0.35, "HorizontalAperture": 0.08, "VerticalAperture": 0.06,
                            "HorizontalApertureOffset": 0.0, "VerticalApertureOffset": 0.0,
                            "ClippingRange": (0.1, 1.0), "FocusDistance": 0.4, "FStop": 2.0}.items():
            attr = mock.Mock()
            attr.Get.return_value = value
            attr.GetNumTimeSamples.return_value = 1
            getattr(self.camera, f"Get{name}Attr").return_value = attr
            getattr(self.camera, f"Create{name}Attr").return_value = attr
            self.attrs[name] = attr
        self.om = types.SimpleNamespace(MSelectionList=mock.Mock(), MFnCamera=lambda _dag: self.fn)
        self.fn = types.SimpleNamespace(orthoWidth=0.008)
        modules = {
            "pxr": types.SimpleNamespace(Gf=types.SimpleNamespace(Vec2f=lambda *v: v),
                                         Usd=types.SimpleNamespace(TimeCode=mock.Mock(side_effect=float)),
                                         UsdGeom=types.SimpleNamespace(Camera=lambda _prim: self.camera)),
            "maya": types.SimpleNamespace(api=types.SimpleNamespace(OpenMaya=self.om)),
            "maya.api": types.SimpleNamespace(OpenMaya=self.om),
            "maya.api.OpenMaya": self.om,
        }
        with_modules = mock.patch.dict(sys.modules, modules)
        with_modules.start()
        self.addCleanup(with_modules.stop)

    def fit(self, *, ortho=False, dof=True, motion_times=()):
        cmds = types.SimpleNamespace(getAttr=lambda _attr: ortho)
        window = (-0.3, 0.5, -0.2, 0.2) if not ortho else (-0.004, 0.004, -0.002, 0.002)
        with mock.patch.object(cycles_render, "film_window", return_value=window):
            return cycles_render._fit_camera(cmds, mock.Mock(), "|Group|Camera|CameraShape", "/Group/Camera",
                                             80, 40, dof, time=12.0, motion_times=motion_times)

    def authored(self, name):
        attr = self.attrs[name]
        attr.Clear.assert_called_once_with()
        return attr.Set.call_args.args[0]

    def test_perspective_bakes_distances_lens_and_world_motion_samples(self):
        endpoint = mock.Mock()
        endpoint.GetRow3.side_effect = axes(200, 200, 200).__getitem__
        samples = {11.75: endpoint, 12.0: self.matrix, 12.25: endpoint}
        self.camera.ComputeLocalToWorldTransform.side_effect = samples.__getitem__
        self.assertEqual(self.fit(motion_times=tuple(samples)), ("/Group/Camera", None))
        self.camera.SetResetXformStack.assert_called_once_with(True)
        self.matrix.GetOrthonormalized.assert_called_once_with(False)
        self.assertEqual(self.op.Set.call_args_list, [mock.call(endpoint.GetOrthonormalized.return_value, 11.75),
                                                     mock.call(self.matrix.GetOrthonormalized.return_value, 12.0),
                                                     mock.call(endpoint.GetOrthonormalized.return_value, 12.25)])
        self.assertEqual(self.authored("ClippingRange"), (10.0, 100.0))
        self.assertEqual(self.authored("FocusDistance"), 40.0)
        focal = self.authored("FocalLength")
        self.assertEqual(focal, 35.0)
        self.assertAlmostEqual(self.authored("HorizontalAperture") / focal, 0.8)
        self.assertAlmostEqual(self.authored("VerticalAperture") / focal, 0.4)
        self.assertAlmostEqual(self.authored("HorizontalApertureOffset") / focal, 0.1)
        self.attrs["FStop"].Set.assert_not_called()

    def test_ortho_scales_width_and_dof_radius(self):
        self.fit(ortho=True)
        self.assertEqual(self.authored("HorizontalAperture"), 8.0)
        self.assertEqual(self.authored("VerticalAperture"), 4.0)
        self.assertEqual(self.authored("FStop"), 0.02)
        self.attrs["FocalLength"].Set.assert_not_called()

    def test_non_uniform_warning_and_dof_disabled(self):
        self.matrix.GetRow3.side_effect = axes(2, 3, 4).__getitem__
        _, warning = self.fit(dof=False)
        self.assertIn("non-uniform", warning)
        self.assertEqual(self.authored("ClippingRange"), (0.4, 4.0))
        self.assertEqual(self.authored("FStop"), 0.0)

    def test_unit_scale_keeps_mayausds_transform_and_distances(self):
        self.matrix.GetRow3.side_effect = axes(1, 1, 1).__getitem__
        self.fit()
        self.camera.MakeMatrixXform.assert_not_called()
        for name in ("ClippingRange", "FocusDistance", "FocalLength"):
            self.attrs[name].Set.assert_not_called()


class ViewportCameraScaleTests(unittest.TestCase):
    def test_camera_lens_bakes_world_scale_into_the_hydra_override(self):
        rows = axes(100, 100, 100)
        dag = types.SimpleNamespace(inclusiveMatrix=lambda: types.SimpleNamespace(getElement=lambda i, j: rows[i][j]))
        lens = mock.Mock(isDepthOfField=True, focalLength=0.35, nearClippingPlane=0.1, farClippingPlane=1.0,
                         focusDistance=0.4, fStop=2.0, preScale=1.0, postScale=1.0,
                         horizontalFilmAperture=0.01417, verticalFilmAperture=0.00945)
        lens.isOrtho.return_value = False
        lens.getViewingFrustum.return_value = (-0.04, 0.04, -0.02, 0.02)
        node = mock.Mock()
        node.findPlug.return_value.asDouble.return_value = 0.0
        selection = mock.Mock()
        selection.getDagPath.return_value = dag
        om = types.SimpleNamespace(MSelectionList=lambda: selection, MFnCamera=lambda _dag: lens,
                                   MFnDependencyNode=lambda _obj: node)
        with mock.patch.dict(sys.modules, {"maya": types.SimpleNamespace(api=types.SimpleNamespace(OpenMaya=om)),
                                           "maya.api": types.SimpleNamespace(OpenMaya=om), "maya.api.OpenMaya": om}):
            override = viewport.camera_lens("|Group|Cam|CamShape")
        self.assertTrue(override["strip_scale"])
        params = override["params"]
        self.assertEqual(params["clippingRange"], [10.0, 100.0])
        self.assertEqual(params["focusDistance"], 40.0)
        self.assertEqual(params["focalLength"], 3.5)
        self.assertAlmostEqual(params["horizontalAperture"] / params["focalLength"], 0.8)
        self.assertEqual(params["fStop"], 2.0)
