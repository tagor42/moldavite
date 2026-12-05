"""Moldavite — PySide6 Studio Light Manager & Scene Doctor Dialogs for Maya 2027.

Light Manager provides a single-window console for all scene lights (Rect, Disk,
Cylinder, Portal, Distant, Point, Spot, HDRI EnvLight, MeshLight) with live Solo,
Mute, Intensity, Exposure, Color swatch, and LPE Light Group controls.

Scene Doctor audits the active scene for missing textures, unconverted PNG/JPG maps,
excessive ray depth, and lighting/camera issues with one-click safe auto-fixes.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from maya import cmds

import arnold_lights

try:
    from maya import OpenMayaUI as omui
    from shiboken6 import wrapInstance
except Exception:
    omui = None
    wrapInstance = None

_LIGHT_MGR_INSTANCE: "SilicaLightManagerDialog | None" = None
_SCENE_DOC_INSTANCE: "SilicaSceneDoctorDialog | None" = None


def _maya_main_window() -> QtWidgets.QWidget | None:
    if omui is None or wrapInstance is None:
        return None
    ptr = omui.MQtUtil.mainWindow()
    return wrapInstance(int(ptr), QtWidgets.QWidget) if ptr else None


def _discover_scene_lights() -> list[dict]:
    """Lists all supported Maya + Moldavite lights in the current scene."""
    types = ["directionalLight", "pointLight", "spotLight", "areaLight", "ambientLight"]
    registered = set(cmds.allNodeTypes())
    for extra in ("aiAreaLight", "aiSkyDomeLight", *arnold_lights.MESH_LIGHTS):
        if extra in registered:
            types.append(extra)

    items: list[dict] = []
    for lt in types:
        for shape in cmds.ls(type=lt, long=True) or []:
            tr = (cmds.listRelatives(shape, parent=True, fullPath=True) or [shape])[0]
            kind = lt
            if lt in ("areaLight", "aiAreaLight") and cmds.attributeQuery("silicaLightShape", node=shape, exists=True):
                sub = (cmds.getAttr(f"{shape}.silicaLightShape") or "rect").strip().lower()
                kind = f"{sub.capitalize()}Light"
            elif lt in ("ambientLight", "aiSkyDomeLight"):
                kind = "HDRI / EnvLight"
            elif lt in arnold_lights.MESH_LIGHTS:
                kind = "MeshLight (aiMeshLight)"
            col = (1.0, 1.0, 1.0)
            if cmds.attributeQuery("color", node=shape, exists=True):
                raw_c = cmds.getAttr(f"{shape}.color")
                if isinstance(raw_c, list) and raw_c and isinstance(raw_c[0], tuple):
                    col = tuple(float(c) for c in raw_c[0][:3])
            intensity = float(cmds.getAttr(f"{shape}.intensity")) if cmds.attributeQuery("intensity", node=shape, exists=True) else 1.0
            # What the exporters render: aiExposure plus a custom exposure (arnold_lights.light_exposure).
            exposure = arnold_lights.light_exposure(lt, arnold_lights.read_light_attrs(cmds, shape))
            # The group the exporters use: silicaLightGroup, else Arnold's aiAov.
            lg = arnold_lights.light_group_name(cmds, shape, tr if tr != shape else "")
            vis = bool(cmds.getAttr(f"{tr}.visibility")) if cmds.attributeQuery("visibility", node=tr, exists=True) else True
            items.append({
                "name": tr.split("|")[-1],
                "transform": tr,
                "shape": shape,
                "kind": kind,
                "visible": vis,
                "intensity": intensity,
                "exposure": exposure,
                "color": col,
                "light_group": lg,
            })
    return items


class SilicaLightManagerDialog(QtWidgets.QDialog):
    """Studio Light Manager with live Solo, Mute, Intensity, Exposure, Color, and LPE Light Group controls."""

    def __init__(self, parent=None):
        super().__init__(parent or _maya_main_window())
        self.setObjectName("SilicaLightManagerDialog")
        self.setWindowTitle("Moldavite — Studio Light Manager")
        self.resize(840, 420)
        self._lights: list[dict] = []
        self._solo_target: str | None = None
        self._pre_solo_vis: dict[str, bool] = {}

        root = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QHBoxLayout()
        self._summary_lbl = QtWidgets.QLabel("Lights: 0")
        btn_ref = QtWidgets.QPushButton("Refresh")
        btn_ref.clicked.connect(self.refresh)
        btn_unsolo = QtWidgets.QPushButton("Clear Solo")
        btn_unsolo.clicked.connect(self._clear_solo)
        top.addWidget(self._summary_lbl, 1)
        top.addWidget(btn_unsolo)
        top.addWidget(btn_ref)
        root.addLayout(top)

        self._table = QtWidgets.QTableWidget(0, 8)
        self._table.setHorizontalHeaderLabels([
            "On", "Solo", "Light Name", "Type", "Intensity", "Exposure", "Color", "Light Group (LPE)",
        ])
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.verticalHeader().setVisible(False)
        root.addWidget(self._table, 1)
        self.refresh()

    def _clear_solo(self) -> None:
        if self._solo_target is None:
            return
        for tr, vis in self._pre_solo_vis.items():
            if cmds.objExists(tr):
                try:
                    cmds.setAttr(f"{tr}.visibility", vis)
                except Exception:
                    pass
        self._solo_target = None
        self._pre_solo_vis.clear()
        self.refresh()

    def _toggle_solo(self, tr: str, checked: bool) -> None:
        if checked:
            if self._solo_target is None:
                self._pre_solo_vis = {
                    item["transform"]: bool(cmds.getAttr(f"{item['transform']}.visibility"))
                    for item in self._lights if cmds.objExists(item["transform"])
                }
            self._solo_target = tr
            for item in self._lights:
                t = item["transform"]
                if cmds.objExists(t):
                    try:
                        cmds.setAttr(f"{t}.visibility", t == tr)
                    except Exception:
                        pass
            self.refresh()
        else:
            self._clear_solo()

    def _set_vis(self, tr: str, state: int) -> None:
        if cmds.objExists(tr):
            try:
                cmds.setAttr(f"{tr}.visibility", bool(state))
            except Exception:
                pass

    def _set_intensity(self, shape: str, val: float) -> None:
        if cmds.objExists(shape) and cmds.attributeQuery("intensity", node=shape, exists=True):
            cmds.setAttr(f"{shape}.intensity", float(val))

    def _set_exposure(self, shape: str, val: float) -> None:
        if not cmds.objExists(shape):
            return
        arnold_lights.set_total_exposure(cmds, shape, float(val))

    def _pick_color(self, shape: str, btn: QtWidgets.QPushButton) -> None:
        if not cmds.objExists(shape):
            return
        cur = cmds.getAttr(f"{shape}.color")[0]
        qc = QtWidgets.QColorDialog.getColor(
            QtGui.QColor.fromRgbF(min(1.0, max(0.0, cur[0])), min(1.0, max(0.0, cur[1])), min(1.0, max(0.0, cur[2]))),
            self, "Pick Light Color",
        )
        if qc.isValid():
            cmds.setAttr(f"{shape}.color", qc.redF(), qc.greenF(), qc.blueF(), type="double3")
            btn.setStyleSheet(f"background-color: {qc.name()}; border: 1px solid #555;")

    def _set_group(self, shape: str, text: str) -> None:
        if not cmds.objExists(shape):
            return
        if not cmds.attributeQuery("silicaLightGroup", node=shape, exists=True):
            cmds.addAttr(shape, longName="silicaLightGroup", dataType="string")
        import silica_compat

        cmds.setAttr(silica_compat.writable_plug(cmds, shape, "silicaLightGroup"), text.strip(), type="string")

    def refresh(self) -> None:
        self._lights = _discover_scene_lights()
        self._summary_lbl.setText(f"Scene Lights: {len(self._lights)}")
        self._table.setRowCount(len(self._lights))
        for r, item in enumerate(self._lights):
            tr = item["transform"]
            sh = item["shape"]

            chk = QtWidgets.QCheckBox()
            chk.setChecked(item["visible"])
            chk.stateChanged.connect(lambda st, t=tr: self._set_vis(t, st))
            self._table.setCellWidget(r, 0, chk)

            btn_s = QtWidgets.QPushButton("S")
            btn_s.setCheckable(True)
            btn_s.setFixedWidth(28)
            btn_s.setChecked(self._solo_target == tr)
            btn_s.setStyleSheet("QPushButton:checked { background-color: #c98a1a; color: white; font-weight: bold; }")
            btn_s.toggled.connect(lambda ch, t=tr: self._toggle_solo(t, ch))
            self._table.setCellWidget(r, 1, btn_s)

            name_btn = QtWidgets.QPushButton(item["name"])
            name_btn.setFlat(True)
            name_btn.setStyleSheet("text-align: left; padding-left: 4px;")
            name_btn.clicked.connect(lambda _=False, t=tr: cmds.select(t, replace=True) if cmds.objExists(t) else None)
            self._table.setCellWidget(r, 2, name_btn)

            self._table.setItem(r, 3, QtWidgets.QTableWidgetItem(item["kind"]))

            sp_int = QtWidgets.QDoubleSpinBox()
            sp_int.setRange(0.0, 10000.0)
            sp_int.setDecimals(2)
            sp_int.setSingleStep(0.5)
            sp_int.setValue(item["intensity"])
            sp_int.valueChanged.connect(lambda v, s=sh: self._set_intensity(s, v))
            self._table.setCellWidget(r, 4, sp_int)

            sp_exp = QtWidgets.QDoubleSpinBox()
            sp_exp.setRange(-10.0, 20.0)
            sp_exp.setDecimals(2)
            sp_exp.setSingleStep(0.25)
            sp_exp.setValue(item["exposure"])
            sp_exp.valueChanged.connect(lambda v, s=sh: self._set_exposure(s, v))
            self._table.setCellWidget(r, 5, sp_exp)

            c = item["color"]
            qc = QtGui.QColor.fromRgbF(min(1.0, max(0.0, c[0])), min(1.0, max(0.0, c[1])), min(1.0, max(0.0, c[2])))
            col_btn = QtWidgets.QPushButton("")
            col_btn.setFixedWidth(44)
            col_btn.setStyleSheet(f"background-color: {qc.name()}; border: 1px solid #555;")
            col_btn.clicked.connect(lambda _=False, s=sh, b=col_btn: self._pick_color(s, b))
            self._table.setCellWidget(r, 6, col_btn)

            lg_edit = QtWidgets.QLineEdit(item["light_group"])
            lg_edit.setPlaceholderText("e.g. key, rim")
            lg_edit.editingFinished.connect(lambda s=sh, e=lg_edit: self._set_group(s, e.text()))
            self._table.setCellWidget(r, 7, lg_edit)

        self._table.resizeColumnsToContents()


class SilicaSceneDoctorDialog(QtWidgets.QDialog):
    """Scene Check & Doctor dialog showing block/warn/info findings with safe reversible quick-fix buttons."""

    def __init__(self, parent=None):
        super().__init__(parent or _maya_main_window())
        self.setObjectName("SilicaSceneDoctorDialog")
        self.setWindowTitle("Moldavite — Scene Check & Doctor")
        self.resize(820, 420)
        root = QtWidgets.QVBoxLayout(self)
        self._summary_lbl = QtWidgets.QLabel("Scene Check ready.")
        root.addWidget(self._summary_lbl)
        self._table = QtWidgets.QTableWidget(0, 4)
        self._table.setHorizontalHeaderLabels(["Level", "Node", "Details / What Moldavite Does Instead", "Quick Fix"])
        self._table.horizontalHeader().setStretchLastSection(False)
        self._table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self._table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        root.addWidget(self._table, 1)

        row = QtWidgets.QHBoxLayout()
        btn_scan = QtWidgets.QPushButton("Rescan Scene")
        btn_scan.clicked.connect(lambda: self.refresh(auto_fix=False))
        btn_fix = QtWidgets.QPushButton("Auto-Fix Safe Issues")
        btn_fix.setStyleSheet("QPushButton { background-color: #2f7d4a; color: white; font-weight: bold; padding: 5px 12px; }")
        btn_fix.clicked.connect(lambda: self.refresh(auto_fix=True))
        row.addWidget(btn_scan)
        row.addWidget(btn_fix)
        row.addStretch(1)
        root.addLayout(row)
        self.refresh(auto_fix=False)

    def _run_quick_fix(self, fix: dict) -> None:
        import silica_scene_support as ss

        action = fix.get("action")
        if action == "retarget_texture":
            fnode = fix.get("node", "")
            picked = cmds.fileDialog2(
                caption=f"Retarget Texture for {fnode}",
                fileMode=1,
            )
            if picked:
                ss.quick_fix_retarget_texture(cmds, fnode, picked[0])
                self.refresh(auto_fix=False)
        elif action == "pick_render_camera":
            cams = [
                (cmds.listRelatives(c, parent=True, fullPath=True) or [c])[0]
                for c in (cmds.ls(type="camera", long=True) or [])
            ]
            if not cams:
                QtWidgets.QMessageBox.warning(self, "Pick Render Camera", "No cameras exist in the scene.")
                return
            chosen, ok = QtWidgets.QInputDialog.getItem(
                self, "Pick Render Camera", "Select renderable camera:", cams, 0, False,
            )
            if ok and chosen:
                ss.quick_fix_pick_camera(cmds, chosen)
                self.refresh(auto_fix=False)

    def refresh(self, auto_fix: bool = False) -> None:
        import silica_maya as silica
        import silica_scene_support as ss

        if auto_fix:
            silica.run_scene_doctor(auto_fix=True)
        cfg = silica.read_render_settings()
        cam = silica.resolve_render_camera()
        gate = ss.pre_render_scene_check(cmds, camera=cam, output_path=cfg.get("output_dir"), mode="final")
        self._summary_lbl.setText(
            f"Scene Check ({gate['elapsed_sec']:.2f}s): "
            f"{len(gate['blocks'])} block, {len(gate['warns'])} warn, {len(gate['infos'])} info"
        )
        findings = gate["findings"]
        self._table.setRowCount(len(findings))
        for r, item in enumerate(findings):
            lvl = item["level"].upper()
            l_item = QtWidgets.QTableWidgetItem(lvl)
            if lvl == "INFO":
                l_item.setForeground(QtGui.QColor("#4cd964"))
            elif lvl == "WARN":
                l_item.setForeground(QtGui.QColor("#f5a623"))
            else:
                l_item.setForeground(QtGui.QColor("#ff5252"))
            self._table.setItem(r, 0, l_item)
            self._table.setItem(r, 1, QtWidgets.QTableWidgetItem(item["node"]))
            detail = item["message"]
            if item.get("instead") and lvl != "INFO":
                detail += f" — Instead: {item['instead']}"
            self._table.setItem(r, 2, QtWidgets.QTableWidgetItem(detail))
            fix = item.get("fix")
            if fix:
                btn = QtWidgets.QPushButton(fix.get("label", "Fix"))
                btn.clicked.connect(lambda _=False, f=fix: self._run_quick_fix(f))
                self._table.setCellWidget(r, 3, btn)
            else:
                self._table.setItem(r, 3, QtWidgets.QTableWidgetItem(""))
        self._table.resizeColumnToContents(0)
        self._table.resizeColumnToContents(1)
        self._table.resizeColumnToContents(3)


def show_light_manager() -> SilicaLightManagerDialog:
    global _LIGHT_MGR_INSTANCE
    if _LIGHT_MGR_INSTANCE is None:
        _LIGHT_MGR_INSTANCE = SilicaLightManagerDialog()
    _LIGHT_MGR_INSTANCE.refresh()
    _LIGHT_MGR_INSTANCE.show()
    _LIGHT_MGR_INSTANCE.raise_()
    return _LIGHT_MGR_INSTANCE


def show_scene_doctor() -> SilicaSceneDoctorDialog:
    global _SCENE_DOC_INSTANCE
    if _SCENE_DOC_INSTANCE is None:
        _SCENE_DOC_INSTANCE = SilicaSceneDoctorDialog()
    _SCENE_DOC_INSTANCE.refresh(auto_fix=False)
    _SCENE_DOC_INSTANCE.show()
    _SCENE_DOC_INSTANCE.raise_()
    return _SCENE_DOC_INSTANCE
