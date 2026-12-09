"""Main window with the three tabs: Labeling, Training, Inference."""
from __future__ import annotations

import os

from .qt import QtCore, QtGui, QtWidgets, Qt, QAction, exec_
from ..core.settings import Settings, detect_repo_root, _looks_like_repo
from .labeling_tab import LabelingTab
from .training_tab import TrainingTab
from .inference_tab import InferenceTab
from .widgets import info_box, PathPicker


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle("Settings")
        self.resize(640, 260)
        form = QtWidgets.QFormLayout(self)
        self.repo = PathPicker("dir", "Folder containing model/, dataloader/, utils/ (the HVS training repository)")
        self.repo.setText(settings.get("repo_root", ""))
        form.addRow("Repository root", self.repo)
        self.python = PathPicker("file", "Leave empty to use the interpreter running this tool", "Python (python*)")
        self.python.setText(settings.get("python_executable", ""))
        form.addRow("Python for training", self.python)
        self.ann_name = QtWidgets.QLineEdit(settings.get("annotation_filename", "annotations.json"))
        form.addRow("Annotation file name", self.ann_name)
        self.pretty = QtWidgets.QCheckBox("Write indented (human readable) JSON - larger files")
        self.pretty.setChecked(bool(settings.get("pretty_json", False)))
        form.addRow("", self.pretty)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        form.addRow(self.status)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        self.repo.changed.connect(self._check)
        self._check()

    def _check(self):
        p = self.repo.text()
        if p and _looks_like_repo(p):
            self.status.setText("✔ Repository found (model/obj.py, utils/ present)")
            self.status.setStyleSheet("color: #2a2;")
        else:
            self.status.setText("✖ Repository not found - training / inference need the HVS repository "
                                "(folder with model/, dataloader/, utils/).")
            self.status.setStyleSheet("color: #c33;")

    def apply(self):
        self.settings.set("repo_root", self.repo.text())
        self.settings.set("python_executable", self.python.text())
        self.settings.set("annotation_filename", self.ann_name.text().strip() or "annotations.json")
        self.settings.set("pretty_json", self.pretty.isChecked())


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings: Settings | None = None):
        super().__init__()
        self.settings = settings or Settings()
        self.setWindowTitle("QibVision - Labeling / Training / Inference")
        self.resize(1500, 920)

        self.tabs = QtWidgets.QTabWidget()
        self.setCentralWidget(self.tabs)
        self.labeling = LabelingTab(self.settings)
        self.training = TrainingTab(self.settings)
        self.inference = InferenceTab(self.settings)
        self.tabs.addTab(self.labeling, "1. Labeling")
        self.tabs.addTab(self.training, "2. Training")
        self.tabs.addTab(self.inference, "3. Inference")

        self.status = self.statusBar()
        self.labeling.statusMessage.connect(self.status.showMessage)
        self.training.statusMessage.connect(self.status.showMessage)
        self.inference.statusMessage.connect(self.status.showMessage)
        self.labeling.folderOpened.connect(self.training.on_labeling_folder)
        self.labeling.folderOpened.connect(self.inference.on_labeling_folder)
        self.labeling.folderOpened.connect(
            lambda _f: self.inference.set_labeling_categories(self.labeling.store.categories))
        self.inference.openInLabeling.connect(self._open_in_labeling)
        self.training.modelTrained.connect(self.inference.suggest_model)

        self._build_menu()
        if not self.settings.get("repo_root"):
            QtCore.QTimer.singleShot(400, self._warn_repo)

    def _build_menu(self):
        m_file = self.menuBar().addMenu("&File")
        a_open = QAction("Open image folder…", self)
        a_open.triggered.connect(self.labeling.open_folder_dialog)
        m_file.addAction(a_open)
        self.recent_menu = m_file.addMenu("Recent folders")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        a_save = QAction("Save labels", self)
        a_save.triggered.connect(self.labeling.save)
        m_file.addAction(a_save)
        m_file.addSeparator()
        a_settings = QAction("Settings…", self)
        a_settings.triggered.connect(self.open_settings)
        m_file.addAction(a_settings)
        m_file.addSeparator()
        a_quit = QAction("Quit", self)
        a_quit.triggered.connect(self.close)
        m_file.addAction(a_quit)

        m_help = self.menuBar().addMenu("&Help")
        a_about = QAction("About QibVision", self)
        a_about.triggered.connect(self.show_about)
        m_help.addAction(a_about)

    def show_about(self):
        from .. import __version__, APP_URL
        from ..app import asset_path

        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("About QibVision")
        lay = QtWidgets.QHBoxLayout()
        icon = QtWidgets.QLabel()
        pm = QtGui.QPixmap(asset_path("icon_128.png"))
        if not pm.isNull():
            icon.setPixmap(pm)
        icon.setAlignment(Qt.AlignTop)
        lay.addWidget(icon)
        text = QtWidgets.QLabel(
            f"<h2 style='margin-bottom:2px'>QibVision <span style='font-size:11px;color:#888'>v{__version__}</span></h2>"
            f"<p><b>Labeling · Training · Inference</b> for AOI / visual inspection datasets.</p>"
            f"<p>Segmentation, object detection and classification labeling with ROI, model training "
            f"(hvs_seg PID, hvs_obj, hvs_cls ConvNeXtV2) and inference in one tool.<br>"
            f"Annotation format: COCO-style JSON with compressed RLE masks, per-image ROI and category colours "
            f"(DeepInsight / VSMVVM export compatible).</p>"
            f"<p>A <b>QibCode</b> application &nbsp;·&nbsp; <a href='{APP_URL}'>{APP_URL.replace('https://', '')}</a></p>"
            f"<p style='color:#888;font-size:11px'>© QibCode. For the author's personal use.</p>")
        text.setOpenExternalLinks(True)
        text.setWordWrap(True)
        text.setMinimumWidth(420)
        lay.addWidget(text, 1)
        btn = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok)
        btn.accepted.connect(dlg.accept)
        v = QtWidgets.QVBoxLayout(dlg)
        v.addLayout(lay)
        v.addWidget(btn)
        exec_(dlg)

    def _fill_recent(self):
        self.recent_menu.clear()
        for p in self.settings.get("recent_folders", []):
            a = QAction(p, self)
            a.triggered.connect(lambda _c=False, p=p: self.labeling.open_folder(p))
            self.recent_menu.addAction(a)

    def _warn_repo(self):
        self.status.showMessage("Repository root not set - open File > Settings to point the tool at the HVS "
                                "repository (needed for training and inference)", 15000)

    def open_settings(self):
        dlg = SettingsDialog(self.settings, self)
        if exec_(dlg):
            dlg.apply()
            self.training.on_settings_changed()
            self.inference.on_settings_changed()

    def _open_in_labeling(self, folder: str, json_path: str):
        self.tabs.setCurrentWidget(self.labeling)
        ann_name = self.settings.get("annotation_filename", "annotations.json")
        target = os.path.join(folder, ann_name)
        self.labeling.open_folder(folder, json_path=json_path)
        if self.labeling.store.image_dir != os.path.abspath(folder):
            return
        if os.path.isfile(target):
            from .widgets import ask_yes_no
            if not ask_yes_no(self, "Existing labels",
                              f"{ann_name} already exists in this folder.\n\nSave corrected predictions over it "
                              f"(Yes), or keep saving to predictions.json (No)?", default_yes=False):
                return
        self.labeling.store.json_path = target
        self.labeling.store.modified = True
        self.labeling._update_json_label({"json": json_path})
        self.status.showMessage(f"Predictions loaded as labels - review them and press Save to write {ann_name}", 10000)

    def closeEvent(self, event):
        if not self.labeling.close_requested():
            event.ignore()
            return
        if not self.training.close_requested():
            event.ignore()
            return
        event.accept()
