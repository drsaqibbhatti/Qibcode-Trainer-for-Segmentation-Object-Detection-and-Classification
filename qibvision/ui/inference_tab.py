"""Inference tab: load a trained model, run it on images / folders, preview and export predictions."""
from __future__ import annotations

import csv
import json
import os
import time
import traceback

import cv2
import numpy as np

from .qt import QtCore, QtGui, QtWidgets, Qt, Signal, QThread, QColor
from ..core.annotations import (AnnotationStore, ImageRecord, Category, DEFAULT_COLORS, scan_images,
                                read_image_size, discover_annotation_files, hex_to_rgb)
from ..core.settings import Settings
from ..engine.datasets import read_image_bgr
from .canvas import LabelCanvas, TOOL_PAN
from .document import ImageDocument, MODE_SEG, MODE_DET, MODE_CLS
from .widgets import PathPicker, hline, info_box, error_box, ask_yes_no, color_icon

TASK_TO_MODE = {"segmentation": MODE_SEG, "detection": MODE_DET, "classification": MODE_CLS}


class InferenceWorker(QThread):
    progress = Signal(int, int)                 # done, total
    result = Signal(int, object)                # index, result dict
    failed = Signal(str)
    finished_all = Signal(float)

    def __init__(self, predictor, store: AnnotationStore, params: dict, parent=None):
        super().__init__(parent)
        self.predictor = predictor
        self.store = store
        self.params = params
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        t0 = time.time()
        total = len(self.store.images)
        overlay_dir = self.params.get("overlay_dir")
        try:
            for i, rec in enumerate(self.store.images):
                if self._stop:
                    break
                if rec.path is None:
                    continue
                try:
                    img = read_image_bgr(rec.path)
                    if rec.width != img.shape[1] or rec.height != img.shape[0]:
                        rec.width, rec.height = int(img.shape[1]), int(img.shape[0])
                    roi = rec.effective_roi() if self.params.get("use_roi", True) else None
                    pred = self.predictor.predict(img, roi)
                    res = self._to_result(pred, rec)
                    if overlay_dir:
                        self._save_overlay(img, rec, res, overlay_dir)
                except Exception as ex:
                    res = {"error": f"{type(ex).__name__}: {ex}", "annotations": [], "class_id": None}
                self.result.emit(i, res)
                self.progress.emit(i + 1, total)
        except Exception as ex:
            self.failed.emit(f"{type(ex).__name__}: {ex}\n{traceback.format_exc()}")
        self.finished_all.emit(time.time() - t0)

    def _to_result(self, pred: dict, rec: ImageRecord) -> dict:
        from ..engine.inference import result_from_prediction

        return result_from_prediction(self.predictor, pred, rec.width, rec.height, self.params["name_to_id"],
                                      self.params["id_to_name"], self.params)

    def _save_overlay(self, img: np.ndarray, rec: ImageRecord, res: dict, overlay_dir: str):
        from ..engine.inference import draw_result_overlay

        ov = draw_result_overlay(img, rec, res, self.params["id_to_name"], self.params["id_to_color"])
        os.makedirs(overlay_dir, exist_ok=True)
        cv2.imwrite(os.path.join(overlay_dir, os.path.splitext(rec.basename)[0] + ".jpg"), ov)


class InferenceTab(QtWidgets.QWidget):
    statusMessage = Signal(str)
    openInLabeling = Signal(str, str)   # folder, json path

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.predictor = None
        self.store: AnnotationStore | None = None
        self.worker: InferenceWorker | None = None
        self.results: dict[int, dict] = {}
        self._labeling_folder: str | None = None
        self._labeling_categories: list[Category] = []
        self._build_ui()

    # ================================================================== UI
    def _build_ui(self):
        root = QtWidgets.QHBoxLayout(self)
        splitter = QtWidgets.QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        left_scroll = QtWidgets.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left = QtWidgets.QWidget()
        left_scroll.setWidget(left)
        ll = QtWidgets.QVBoxLayout(left)

        mg = QtWidgets.QGroupBox("Model")
        ml = QtWidgets.QVBoxLayout(mg)
        self.model_path = PathPicker("file", "Trained model (.pth) - metadata is read from model_info.json next to it",
                                     "Model (*.pth *.pt);;All files (*)")
        ml.addWidget(self.model_path)
        row = QtWidgets.QHBoxLayout()
        self.load_btn = QtWidgets.QPushButton("Load model")
        self.load_btn.clicked.connect(self.load_model)
        row.addWidget(self.load_btn)
        row.addWidget(QtWidgets.QLabel("Device"))
        self.device = QtWidgets.QComboBox()
        self.device.addItems(["auto", "cuda", "cpu"])
        row.addWidget(self.device)
        self.recent_btn = QtWidgets.QToolButton()
        self.recent_btn.setText("Recent ▾")
        self.recent_menu = QtWidgets.QMenu(self.recent_btn)
        self.recent_btn.setMenu(self.recent_menu)
        self.recent_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        row.addWidget(self.recent_btn)
        row.addStretch(1)
        ml.addLayout(row)
        self.model_info_label = QtWidgets.QLabel("No model loaded")
        self.model_info_label.setWordWrap(True)
        self.model_info_label.setStyleSheet("color:#888;")
        ml.addWidget(self.model_info_label)
        self.override_group = QtWidgets.QGroupBox("Manual model info (only if metadata files are missing)")
        self.override_group.setCheckable(True)
        self.override_group.setChecked(False)
        og = QtWidgets.QFormLayout(self.override_group)
        self.ov_task = QtWidgets.QComboBox()
        self.ov_task.addItems(["segmentation", "detection", "classification"])
        og.addRow("Task", self.ov_task)
        self.ov_classes = QtWidgets.QLineEdit()
        self.ov_classes.setPlaceholderText("Class names in model order, comma separated (seg softmax: without Background)")
        og.addRow("Classes", self.ov_classes)
        self.ov_w = QtWidgets.QSpinBox()
        self.ov_w.setRange(0, 8192)
        self.ov_h = QtWidgets.QSpinBox()
        self.ov_h.setRange(0, 8192)
        wh = QtWidgets.QHBoxLayout()
        wh.addWidget(self.ov_w)
        wh.addWidget(QtWidgets.QLabel("x"))
        wh.addWidget(self.ov_h)
        og.addRow("Input W x H", wh)
        self.ov_softmax = QtWidgets.QCheckBox("Softmax (segmentation)")
        self.ov_softmax.setChecked(True)
        og.addRow(self.ov_softmax)
        self.ov_variant = QtWidgets.QComboBox()
        self.ov_variant.addItems(["nano", "small", "medium", "large"])
        og.addRow("Model size", self.ov_variant)
        ml.addWidget(self.override_group)
        ll.addWidget(mg)

        sg = QtWidgets.QGroupBox("Images")
        sl = QtWidgets.QVBoxLayout(sg)
        self.src_folder_rb = QtWidgets.QRadioButton("Folder")
        self.src_folder_rb.setChecked(True)
        self.src_image_rb = QtWidgets.QRadioButton("Single image")
        rrow = QtWidgets.QHBoxLayout()
        rrow.addWidget(self.src_folder_rb)
        rrow.addWidget(self.src_image_rb)
        rrow.addStretch(1)
        sl.addLayout(rrow)
        self.folder_picker = PathPicker("dir", "Folder with images")
        sl.addWidget(self.folder_picker)
        self.image_picker = PathPicker("file", "Single image file", "Images (*.bmp *.png *.jpg *.jpeg *.tif *.tiff)")
        sl.addWidget(self.image_picker)
        self.use_labeling_btn = QtWidgets.QPushButton("Use folder opened in Labeling tab")
        self.use_labeling_btn.setEnabled(False)
        self.use_labeling_btn.clicked.connect(self._use_labeling_folder)
        sl.addWidget(self.use_labeling_btn)
        self.recursive_cb = QtWidgets.QCheckBox("Include subfolders")
        sl.addWidget(self.recursive_cb)
        self.use_roi_cb = QtWidgets.QCheckBox("Use per-image ROI from annotations.json in the folder (if present)")
        self.use_roi_cb.setChecked(True)
        sl.addWidget(self.use_roi_cb)
        self.overlay_cb = QtWidgets.QCheckBox("Also save overlay images to <folder>/predictions_overlay")
        sl.addWidget(self.overlay_cb)
        ll.addWidget(sg)

        self.thr_group = QtWidgets.QGroupBox("Thresholds")
        tl = QtWidgets.QVBoxLayout(self.thr_group)
        self.thr_table = QtWidgets.QTableWidget(0, 2)
        self.thr_table.setHorizontalHeaderLabels(["Class", "Threshold"])
        self.thr_table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.thr_table.setMaximumHeight(160)
        tl.addWidget(self.thr_table)
        frow = QtWidgets.QHBoxLayout()
        self.min_area_label = QtWidgets.QLabel("Min. instance area (px)")
        frow.addWidget(self.min_area_label)
        self.min_area = QtWidgets.QSpinBox()
        self.min_area.setRange(0, 1000000)
        self.min_area.setValue(4)
        frow.addWidget(self.min_area)
        self.conf_label = QtWidgets.QLabel("Confidence threshold")
        frow.addWidget(self.conf_label)
        self.conf = QtWidgets.QDoubleSpinBox()
        self.conf.setRange(0.0, 1.0)
        self.conf.setSingleStep(0.05)
        self.conf.setValue(0.25)
        frow.addWidget(self.conf)
        self.nms_label = QtWidgets.QLabel("NMS IoU")
        frow.addWidget(self.nms_label)
        self.nms = QtWidgets.QDoubleSpinBox()
        self.nms.setRange(0.0, 1.0)
        self.nms.setSingleStep(0.05)
        self.nms.setValue(0.45)
        frow.addWidget(self.nms)
        frow.addStretch(1)
        tl.addLayout(frow)
        ll.addWidget(self.thr_group)

        brow = QtWidgets.QHBoxLayout()
        self.run_btn = QtWidgets.QPushButton("▶ Run inference")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.run_btn.clicked.connect(self.run)
        self.stop_btn = QtWidgets.QPushButton("■ Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        brow.addWidget(self.run_btn)
        brow.addWidget(self.stop_btn)
        ll.addLayout(brow)
        self.progress = QtWidgets.QProgressBar()
        ll.addWidget(self.progress)
        self.stats_label = QtWidgets.QLabel("")
        self.stats_label.setWordWrap(True)
        ll.addWidget(self.stats_label)

        eg = QtWidgets.QGroupBox("Export")
        el = QtWidgets.QGridLayout(eg)
        b_json = QtWidgets.QPushButton("Save predictions JSON…")
        b_json.setToolTip("Same COCO/RLE format as the labels - can be loaded in the Labeling tab as pre-labels")
        b_json.clicked.connect(self.export_json)
        b_csv = QtWidgets.QPushButton("Save summary CSV…")
        b_csv.clicked.connect(self.export_csv)
        b_lab = QtWidgets.QPushButton("Review / correct in Labeling tab")
        b_lab.clicked.connect(self.open_in_labeling)
        el.addWidget(b_json, 0, 0)
        el.addWidget(b_csv, 0, 1)
        el.addWidget(b_lab, 1, 0, 1, 2)
        ll.addWidget(eg)
        ll.addStretch(1)
        splitter.addWidget(left_scroll)

        right = QtWidgets.QSplitter(Qt.Horizontal)
        self.result_list = QtWidgets.QTreeWidget()
        self.result_list.setHeaderLabels(["Image", "Result"])
        self.result_list.setRootIsDecorated(False)
        self.result_list.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeToContents)
        self.result_list.currentItemChanged.connect(self._show_result)
        right.addWidget(self.result_list)
        pv = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(pv)
        pl.setContentsMargins(0, 0, 0, 0)
        self.canvas = LabelCanvas()
        self.canvas.set_tool(TOOL_PAN)
        self.canvas.statusMessage.connect(self.statusMessage.emit)
        pl.addWidget(self.canvas, 1)
        prow = QtWidgets.QHBoxLayout()
        b_fit = QtWidgets.QPushButton("Fit")
        b_fit.clicked.connect(self.canvas.fit_to_view)
        prow.addWidget(b_fit)
        prow.addWidget(QtWidgets.QLabel("Opacity"))
        self.opacity = QtWidgets.QSlider(Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.setValue(50)
        self.opacity.setFixedWidth(100)
        self.opacity.valueChanged.connect(lambda v: self.canvas.set_mask_opacity(v / 100))
        prow.addWidget(self.opacity)
        self.preview_label = QtWidgets.QLabel("")
        prow.addWidget(self.preview_label, 1)
        pl.addLayout(prow)
        right.addWidget(pv)
        right.setSizes([360, 800])
        splitter.addWidget(right)
        splitter.setSizes([470, 1030])
        self._update_threshold_widgets()

    # ================================================================== model
    def _fill_recent(self):
        self.recent_menu.clear()
        for p in self.settings.get("recent_models", []):
            act = self.recent_menu.addAction(p)
            act.triggered.connect(lambda _c=False, p=p: (self.model_path.setText(p), self.load_model()))

    def suggest_model(self, path: str):
        if path:
            self.model_path.setText(path)
            self.statusMessage.emit(f"Model from training ready to load: {os.path.basename(path)}")

    def on_settings_changed(self):
        pass

    def on_labeling_folder(self, folder: str):
        self._labeling_folder = folder
        self.use_labeling_btn.setEnabled(True)
        self.use_labeling_btn.setText(f"Use labeling folder: {os.path.basename(folder)}")

    def set_labeling_categories(self, categories: list[Category]):
        self._labeling_categories = list(categories)

    def _use_labeling_folder(self):
        if self._labeling_folder:
            self.folder_picker.setText(self._labeling_folder)
            self.src_folder_rb.setChecked(True)

    def load_model(self):
        from ..engine.inference import Predictor
        from ..engine.repo import RepoError

        path = self.model_path.text()
        if not path or not os.path.isfile(path):
            error_box(self, "Model", "Select a model file (.pth) first.")
            return
        overrides = {}
        if self.override_group.isChecked():
            overrides = {"task": self.ov_task.currentText(),
                         "class_names": [c.strip() for c in self.ov_classes.text().split(",") if c.strip()],
                         "image_width": self.ov_w.value() or None, "image_height": self.ov_h.value() or None,
                         "use_softmax": self.ov_softmax.isChecked(), "model_variant": self.ov_variant.currentText()}
            if overrides["task"] == "segmentation" and overrides["use_softmax"] and overrides["class_names"] and \
                    overrides["class_names"][0].lower() != "background":
                overrides["class_names"] = ["Background"] + overrides["class_names"]
        try:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            self.predictor = Predictor.load(path, self.settings.get("repo_root", ""), self.device.currentText(), overrides)
        except RepoError as ex:
            QtWidgets.QApplication.restoreOverrideCursor()
            error_box(self, "Repository", str(ex))
            return
        except Exception as ex:
            QtWidgets.QApplication.restoreOverrideCursor()
            error_box(self, "Load model", f"{type(ex).__name__}: {ex}")
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        info = self.predictor.info
        self.settings.add_recent("recent_models", path)
        self.model_info_label.setText(
            f"<b>{info.task}</b> ({info.model_variant}) - input {info.image_width}x{info.image_height}"
            f"{', softmax' if info.task == 'segmentation' and info.use_softmax else ''}"
            f"{', ROI crop' if info.crop_roi else ''}<br>classes: {', '.join(info.class_names)}")
        self._update_threshold_widgets()
        self.statusMessage.emit(f"Model loaded on {self.predictor.device}")

    def _update_threshold_widgets(self):
        task = self.predictor.info.task if self.predictor else None
        for w in (self.thr_table, self.min_area, self.min_area_label):
            w.setVisible(task == "segmentation")
        for w in (self.conf, self.conf_label, self.nms, self.nms_label):
            w.setVisible(task == "detection")
        self.thr_group.setVisible(task in ("segmentation", "detection"))
        self.thr_table.setRowCount(0)
        if task == "segmentation":
            for name in self.predictor.info.defect_classes():
                r = self.thr_table.rowCount()
                self.thr_table.insertRow(r)
                it = QtWidgets.QTableWidgetItem(name)
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.thr_table.setItem(r, 0, it)
                sp = QtWidgets.QDoubleSpinBox()
                sp.setRange(0.0, 1.0)
                sp.setSingleStep(0.05)
                sp.setValue(0.5)
                self.thr_table.setCellWidget(r, 1, sp)

    def _thresholds(self) -> dict:
        out = {}
        for r in range(self.thr_table.rowCount()):
            out[self.thr_table.item(r, 0).text()] = float(self.thr_table.cellWidget(r, 1).value())
        return out

    # ================================================================== run
    def _build_store(self) -> AnnotationStore | None:
        from ..engine.inference import build_prediction_store

        if self.src_image_rb.isChecked():
            path = self.image_picker.text()
            if not path or not os.path.isfile(path):
                error_box(self, "Images", "Select an image file.")
                return None
            source = path
        else:
            source = self.folder_picker.text()
            if not source or not os.path.isdir(source):
                error_box(self, "Images", "Select an image folder.")
                return None
        label_colors = {c.name: c.color for c in self._labeling_categories}
        store = build_prediction_store(self.predictor, source, self.recursive_cb.isChecked(),
                                       self.use_roi_cb.isChecked(), label_colors)
        if not store.images:
            error_box(self, "Images", "No images found.")
            return None
        return store

    def run(self):
        if self.predictor is None:
            error_box(self, "Inference", "Load a model first.")
            return
        if self.worker is not None:
            return
        store = self._build_store()
        if store is None:
            return
        self.store = store
        self.results = {}
        self.result_list.clear()
        self.canvas.set_document(None)
        for rec in store.images:
            it = QtWidgets.QTreeWidgetItem([rec.file_name, "…"])
            it.setData(0, Qt.UserRole, rec.id)
            self.result_list.addTopLevelItem(it)
        params = {
            "use_roi": self.use_roi_cb.isChecked(),
            "thresholds": self._thresholds(),
            "min_area": int(self.min_area.value()),
            "conf": float(self.conf.value()),
            "nms": float(self.nms.value()),
            "name_to_id": {c.name: c.id for c in store.categories},
            "id_to_name": {c.id: c.name for c in store.categories},
            "id_to_color": {c.id: hex_to_rgb(c.color) for c in store.categories},
            "overlay_dir": os.path.join(store.image_dir, "predictions_overlay") if self.overlay_cb.isChecked() else None,
        }
        self.progress.setRange(0, len(store.images))
        self.progress.setValue(0)
        self.worker = InferenceWorker(self.predictor, store, params)
        self.worker.progress.connect(lambda d, t: self.progress.setValue(d))
        self.worker.result.connect(self._on_result)
        self.worker.failed.connect(lambda msg: error_box(self, "Inference failed", msg))
        self.worker.finished_all.connect(self._on_finished)
        self.run_btn.setEnabled(False)
        self.load_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.worker.start()
        self.statusMessage.emit(f"Running inference on {len(store.images)} image(s)…")

    def stop(self):
        if self.worker:
            self.worker.stop()

    def _on_result(self, index: int, res: dict):
        if self.store is None or index >= len(self.store.images):
            return
        rec = self.store.images[index]
        self.results[rec.id] = res
        if "error" in res:
            text = "ERROR: " + res["error"]
        else:
            rec.annotations = list(res.get("annotations", []))
            rec.class_id = res.get("class_id")
            text = res.get("summary", "")
        it = self.result_list.topLevelItem(index)
        if it is not None:
            it.setText(1, text)
            if "error" in res:
                it.setForeground(1, QColor(200, 40, 40))
            elif res.get("annotations") or (res.get("class_id") is not None):
                f = it.font(1)
                f.setBold(True)
                it.setFont(1, f)
        if self.result_list.currentItem() is None and index == 0:
            self.result_list.setCurrentItem(it)

    def _on_finished(self, seconds: float):
        self.worker = None
        self.run_btn.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        n = len(self.results)
        if self.store is not None and self.predictor is not None:
            s = self.store.stats()
            per = ", ".join(f"{c.name}: {s['per_class_annotations'].get(c.id, 0)}" for c in self.store.categories)
            if self.predictor.info.task == "classification":
                per = ", ".join(f"{c.name}: {s['per_class_classification'].get(c.id, 0)}" for c in self.store.categories)
            ng = sum(1 for r in self.results.values() if r.get("annotations") or r.get("class_id") is not None)
            self.stats_label.setText(f"{n} image(s) in {seconds:.1f}s ({seconds / max(n, 1) * 1000:.0f} ms/img). "
                                     f"{ng} with result. {per}")
        self.statusMessage.emit(f"Inference finished: {n} images in {seconds:.1f}s")

    def _show_result(self, current, _prev):
        if current is None or self.store is None or self.predictor is None:
            return
        rec_id = current.data(0, Qt.UserRole)
        rec = next((r for r in self.store.images if r.id == rec_id), None)
        if rec is None or rec.path is None:
            return
        mode = TASK_TO_MODE[self.predictor.info.task]
        try:
            doc = ImageDocument.load(self.store, rec, mode)
        except Exception as ex:
            self.preview_label.setText(str(ex))
            return
        self.canvas.set_categories(self.store.categories)
        self.canvas.set_document(doc)
        self.canvas.set_mask_opacity(self.opacity.value() / 100)
        self.canvas.fit_to_view()
        res = self.results.get(rec.id, {})
        txt = res.get("summary", "")
        if res.get("probs"):
            txt += "   " + "  ".join(f"{k}: {v * 100:.1f}%" for k, v in res["probs"].items())
        self.preview_label.setText(txt)

    # ================================================================== export
    def export_json(self):
        if self.store is None or not self.results:
            info_box(self, "Export", "Run inference first.")
            return
        default = self.store.json_path or os.path.join(self.store.image_dir or "", "predictions.json")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save predictions", default, "JSON (*.json)")
        if not path:
            return
        try:
            self.store.save(path, pretty=False)
        except Exception as ex:
            error_box(self, "Export", str(ex))
            return
        self.statusMessage.emit(f"Saved {path}")

    def export_csv(self):
        if self.store is None or not self.results:
            info_box(self, "Export", "Run inference first.")
            return
        default = os.path.join(self.store.image_dir or "", "predictions.csv")
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save CSV", default, "CSV (*.csv)")
        if not path:
            return
        names = [c.name for c in self.store.categories]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "result", "n_instances", "class_label", "score"] + [f"n_{n}" for n in names] +
                       [f"area_{n}" for n in names])
            for rec in self.store.images:
                res = self.results.get(rec.id, {})
                counts = {n: 0 for n in names}
                areas = {n: 0 for n in names}
                for a in rec.annotations:
                    nm = self.store.category_by_id(a["category_id"])
                    if nm:
                        counts[nm.name] += 1
                        areas[nm.name] += int(a.get("area", 0))
                cls_name = self.store.category_by_id(rec.class_id).name if rec.class_id is not None else ""
                w.writerow([rec.file_name, res.get("summary", res.get("error", "")), len(rec.annotations), cls_name,
                            f"{res.get('score'):.4f}" if res.get("score") is not None else ""] +
                           [counts[n] for n in names] + [areas[n] for n in names])
        self.statusMessage.emit(f"Saved {path}")

    def open_in_labeling(self):
        if self.store is None or not self.results or not self.store.image_dir:
            info_box(self, "Labeling", "Run inference on a folder first.")
            return
        if self.src_image_rb.isChecked():
            info_box(self, "Labeling", "Review works with folder inference (the whole folder is opened).")
            return
        pred_path = os.path.join(self.store.image_dir, "predictions.json")
        try:
            self.store.save(pred_path, pretty=False)
        except Exception as ex:
            error_box(self, "Export", str(ex))
            return
        self.openInLabeling.emit(self.store.image_dir, pred_path)
