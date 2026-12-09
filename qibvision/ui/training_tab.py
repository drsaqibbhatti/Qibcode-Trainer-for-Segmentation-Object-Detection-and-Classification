"""Training tab: configure datasets / classes / hyper-parameters and run the training subprocess."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

from .qt import QtCore, QtGui, QtWidgets, Qt, Signal, QProcess, QColor
from ..core.annotations import discover_annotation_files
from ..core.settings import Settings, default_output_dir, is_frozen
from ..engine.datasets import load_coco_entry, load_class_folder_entry
from .mpl import MetricsPlot
from .widgets import PathPicker, hline, info_box, error_box, ask_yes_no

TASKS = [("segmentation", "Segmentation (hvs_seg PID)"),
         ("detection", "Object detection (hvs_obj YOLO-style)"),
         ("classification", "Classification (hvs_cls ConvNeXtV2)")]
VARIANTS = ["nano", "small", "medium", "large"]


class DatasetList(QtWidgets.QWidget):
    changed = Signal()

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(QtWidgets.QLabel(f"<b>{title}</b>"))
        head.addStretch(1)
        b_add = QtWidgets.QPushButton("Add folder…")
        b_add.clicked.connect(self.add_dialog)
        b_rm = QtWidgets.QPushButton("Remove")
        b_rm.clicked.connect(self.remove_selected)
        head.addWidget(b_add)
        head.addWidget(b_rm)
        lay.addLayout(head)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Image folder", "Annotation file", "Layout"])
        self.tree.setRootIsDecorated(False)
        self.tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.tree.setMaximumHeight(110)
        lay.addWidget(self.tree)

    def entries(self) -> list[dict]:
        out = []
        for i in range(self.tree.topLevelItemCount()):
            it = self.tree.topLevelItem(i)
            out.append(it.data(0, Qt.UserRole))
        return out

    def set_entries(self, entries: list[dict]):
        self.tree.clear()
        for e in entries or []:
            self._add_entry(e)
        self.changed.emit()

    def _add_entry(self, e: dict):
        it = QtWidgets.QTreeWidgetItem([e.get("image_dir", ""), os.path.basename(e.get("annotation") or "")
                                        or ("(auto)" if e.get("layout", "coco") == "coco" else ""),
                                        e.get("layout", "coco")])
        it.setData(0, Qt.UserRole, dict(e))
        it.setToolTip(0, e.get("image_dir", ""))
        it.setToolTip(1, e.get("annotation") or "")
        self.tree.addTopLevelItem(it)

    def add_entry(self, image_dir: str, annotation: str | None = None, layout: str = "coco"):
        for e in self.entries():
            if os.path.normcase(e["image_dir"]) == os.path.normcase(image_dir) and (e.get("annotation") or "") == (annotation or ""):
                return
        self._add_entry({"image_dir": image_dir, "annotation": annotation, "layout": layout})
        self.changed.emit()

    def add_dialog(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Select image folder")
        if not folder:
            return
        found = discover_annotation_files(folder)
        if found:
            ann = found[0]
            if len(found) > 1:
                names = [os.path.basename(p) for p in found]
                chosen, ok = QtWidgets.QInputDialog.getItem(self, "Annotation file", "Choose annotation file:",
                                                            names, 0, False)
                if not ok:
                    return
                ann = found[names.index(chosen)]
            self.add_entry(folder, ann, "coco")
            return
        subdirs = [d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))]
        if subdirs and ask_yes_no(self, "No annotation file",
                                  f"No annotation JSON found in\n{folder}\n\nUse it as a classification dataset "
                                  f"with one sub-folder per class ({', '.join(subdirs[:6])}{'…' if len(subdirs) > 6 else ''})?"):
            self.add_entry(folder, None, "class_folders")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select the annotation JSON for this folder", folder,
                                                        "JSON (*.json)")
        if path:
            self.add_entry(folder, path, "coco")

    def remove_selected(self):
        for it in self.tree.selectedItems():
            self.tree.takeTopLevelItem(self.tree.indexOfTopLevelItem(it))
        self.changed.emit()


class TrainingTab(QtWidgets.QWidget):
    statusMessage = Signal(str)
    modelTrained = Signal(str)

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.process: QProcess | None = None
        self.run_dir: str | None = None
        self.last_best: str | None = None
        self._class_info: dict[str, dict] = {}
        self._labeling_folder: str | None = None
        self._stop_clicks = 0
        self._build_ui()
        self._apply_task_visibility()
        cfg = self.settings.get("last_training_config") or {}
        if cfg:
            try:
                self.apply_config(cfg)
            except Exception:
                pass

    # ================================================================== UI
    def _build_ui(self):
        root = QtWidgets.QHBoxLayout(self)
        splitter = QtWidgets.QSplitter(Qt.Horizontal)
        root.addWidget(splitter)

        # ---------------- left: configuration (scrollable)
        left_scroll = QtWidgets.QScrollArea()
        left_scroll.setWidgetResizable(True)
        left = QtWidgets.QWidget()
        left_scroll.setWidget(left)
        ll = QtWidgets.QVBoxLayout(left)

        top = QtWidgets.QGridLayout()
        top.addWidget(QtWidgets.QLabel("Task"), 0, 0)
        self.task_combo = QtWidgets.QComboBox()
        for key, label in TASKS:
            self.task_combo.addItem(label, key)
        self.task_combo.currentIndexChanged.connect(self._apply_task_visibility)
        top.addWidget(self.task_combo, 0, 1)
        top.addWidget(QtWidgets.QLabel("Model size"), 0, 2)
        self.variant_combo = QtWidgets.QComboBox()
        self.variant_combo.addItems(VARIANTS)
        top.addWidget(self.variant_combo, 0, 3)
        top.addWidget(QtWidgets.QLabel("Run name"), 1, 0)
        self.run_name = QtWidgets.QLineEdit("my_model")
        top.addWidget(self.run_name, 1, 1)
        top.addWidget(QtWidgets.QLabel("Output folder"), 1, 2)
        self.output_dir = PathPicker("dir", "Trained models are saved under <output>/<run name>/run_N")
        self.output_dir.setText(self.settings.get("training_output_dir", "") or default_output_dir() or
                                os.path.join(self.settings.get("repo_root", "") or os.path.expanduser("~"), "Trained_models"))
        top.addWidget(self.output_dir, 1, 3)
        ll.addLayout(top)
        ll.addWidget(hline())

        self.train_sets = DatasetList("Training datasets (image folder + annotations.json)")
        self.train_sets.changed.connect(self._refresh_classes)
        ll.addWidget(self.train_sets)
        row = QtWidgets.QHBoxLayout()
        self.use_labeling_btn = QtWidgets.QPushButton("Use folder opened in Labeling tab")
        self.use_labeling_btn.clicked.connect(self._use_labeling_folder)
        self.use_labeling_btn.setEnabled(False)
        row.addWidget(self.use_labeling_btn)
        row.addStretch(1)
        ll.addLayout(row)
        self.val_sets = DatasetList("Validation datasets (optional)")
        self.val_sets.changed.connect(self._refresh_classes)
        ll.addWidget(self.val_sets)
        vrow = QtWidgets.QHBoxLayout()
        vrow.addWidget(QtWidgets.QLabel("If no validation dataset: random split, validation ratio"))
        self.val_split = QtWidgets.QDoubleSpinBox()
        self.val_split.setRange(0.05, 0.9)
        self.val_split.setSingleStep(0.05)
        self.val_split.setValue(0.2)
        vrow.addWidget(self.val_split)
        vrow.addStretch(1)
        ll.addLayout(vrow)
        ll.addWidget(hline())

        # classes
        chead = QtWidgets.QHBoxLayout()
        chead.addWidget(QtWidgets.QLabel("<b>Classes to train</b> (checked, in this order = model output order)"))
        chead.addStretch(1)
        b_up = QtWidgets.QToolButton()
        b_up.setText("▲")
        b_up.clicked.connect(lambda: self._move_class(-1))
        b_down = QtWidgets.QToolButton()
        b_down.setText("▼")
        b_down.clicked.connect(lambda: self._move_class(1))
        b_ref = QtWidgets.QPushButton("Refresh")
        b_ref.clicked.connect(self._refresh_classes)
        chead.addWidget(b_up)
        chead.addWidget(b_down)
        chead.addWidget(b_ref)
        ll.addLayout(chead)
        self.class_tree = QtWidgets.QTreeWidget()
        self.class_tree.setHeaderLabels(["Class", "Train ann.", "Train img.", "Val ann.", "Img labels"])
        self.class_tree.setRootIsDecorated(False)
        self.class_tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.class_tree.setMaximumHeight(170)
        ll.addWidget(self.class_tree)
        self.seg_group = QtWidgets.QGroupBox("Segmentation options")
        sg = QtWidgets.QFormLayout(self.seg_group)
        self.use_softmax = QtWidgets.QCheckBox("Softmax (one class per pixel, Background added automatically). "
                                               "Unchecked = Sigmoid multi-label")
        self.use_softmax.setChecked(True)
        sg.addRow(self.use_softmax)
        self.priority_edit = QtWidgets.QLineEdit()
        self.priority_edit.setPlaceholderText("Overlap priority, highest first, comma separated (empty = class order)")
        sg.addRow("Softmax priority", self.priority_edit)
        self.select_best = QtWidgets.QComboBox()
        self.select_best.addItems(["val", "train"])
        sg.addRow("Select best model by accuracy of", self.select_best)
        self.loss_weights = QtWidgets.QLineEdit("0.4, 7.0, 1.0, 1.0")
        sg.addRow("PID loss weights w0,w1,w2,w3", self.loss_weights)
        self.tversky = QtWidgets.QLineEdit("0.5, 0.5, 2")
        sg.addRow("Focal Tversky alpha, beta, gamma", self.tversky)
        ll.addWidget(self.seg_group)
        self.det_group = QtWidgets.QGroupBox("Detection options")
        dg = QtWidgets.QFormLayout(self.det_group)
        self.det_target_iou = QtWidgets.QDoubleSpinBox()
        self.det_target_iou.setRange(0.0, 1.0)
        self.det_target_iou.setDecimals(3)
        self.det_target_iou.setValue(0.999)
        dg.addRow("Stop when validation IoU reaches", self.det_target_iou)
        self.det_loss_w = QtWidgets.QLineEdit("0.5, 12.5, 2.5")
        dg.addRow("Loss weights cls, box, dfl", self.det_loss_w)
        self.det_export_onnx = QtWidgets.QCheckBox("Export ONNX + .dom for each new best model")
        self.det_export_onnx.setChecked(True)
        dg.addRow(self.det_export_onnx)
        ll.addWidget(self.det_group)
        self.cls_group = QtWidgets.QGroupBox("Classification options")
        cg = QtWidgets.QFormLayout(self.cls_group)
        self.imbalance = QtWidgets.QComboBox()
        self.imbalance.addItems(["weights", "sampler", "none"])
        cg.addRow("Class imbalance handling", self.imbalance)
        self.balanced_best = QtWidgets.QCheckBox("Select best model by balanced accuracy (mean per-class recall)")
        self.balanced_best.setChecked(True)
        cg.addRow(self.balanced_best)
        self.patience = QtWidgets.QSpinBox()
        self.patience.setRange(0, 1000)
        self.patience.setValue(10)
        cg.addRow("Early stop patience (0 = off)", self.patience)
        ll.addWidget(self.cls_group)
        ll.addWidget(hline())

        # parameters
        params = QtWidgets.QGroupBox("Training parameters")
        pg = QtWidgets.QGridLayout(params)

        def spin(lo, hi, val, step=1):
            s = QtWidgets.QSpinBox()
            s.setRange(lo, hi)
            s.setValue(val)
            s.setSingleStep(step)
            return s

        def dspin(lo, hi, val, step, dec=4):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(val)
            s.setSingleStep(step)
            return s

        self.img_w = spin(32, 8192, 1232, 32)
        self.img_h = spin(32, 8192, 672, 32)
        self.batch = spin(1, 512, 8)
        self.epochs = spin(1, 100000, 300)
        self.lr = dspin(0.0, 1.0, 0.001, 0.0001, 6)
        self.workers = spin(0, 32, 0)
        self.seed = spin(0, 10 ** 6, 777)
        self.device = QtWidgets.QComboBox()
        self.device.addItems(["auto", "cuda", "cpu"])
        self.target_acc = dspin(0.0, 1.0, 0.0, 0.01, 4)
        self.target_acc.setToolTip("Stop early when the training metric reaches this value (0 = off)")
        r = 0
        for label, w in (("Input width", self.img_w), ("Input height", self.img_h), ("Batch size", self.batch),
                         ("Epochs", self.epochs), ("Learning rate (0 = script default)", self.lr),
                         ("Data loader workers", self.workers), ("Seed", self.seed), ("Device", self.device),
                         ("Early stop target metric", self.target_acc)):
            pg.addWidget(QtWidgets.QLabel(label), r // 2, (r % 2) * 2)
            pg.addWidget(w, r // 2, (r % 2) * 2 + 1)
            r += 1
        ll.addWidget(params)

        roi = QtWidgets.QGroupBox("ROI and augmentation")
        rg = QtWidgets.QGridLayout(roi)
        self.crop_roi = QtWidgets.QCheckBox("Crop images to their ROI (from annotations.json)")
        self.crop_roi.setChecked(True)
        rg.addWidget(self.crop_roi, 0, 0, 1, 4)
        self.include_empty = QtWidgets.QCheckBox("Include images without annotations (negatives / OK images)")
        self.include_empty.setChecked(True)
        rg.addWidget(self.include_empty, 1, 0, 1, 4)
        rg.addWidget(QtWidgets.QLabel("ROI shift aug. (px) L / R / T / B"), 2, 0)
        self.roi_shift = [spin(0, 2000, 0) for _ in range(4)]
        sh = QtWidgets.QHBoxLayout()
        for s in self.roi_shift:
            sh.addWidget(s)
        rg.addLayout(sh, 2, 1, 1, 3)
        rg.addWidget(QtWidgets.QLabel("Horizontal flip p"), 3, 0)
        self.aug_hflip = dspin(0, 1, 0.0, 0.1, 2)
        rg.addWidget(self.aug_hflip, 3, 1)
        rg.addWidget(QtWidgets.QLabel("Vertical flip p"), 3, 2)
        self.aug_vflip = dspin(0, 1, 0.0, 0.1, 2)
        rg.addWidget(self.aug_vflip, 3, 3)
        rg.addWidget(QtWidgets.QLabel("Brightness ±"), 4, 0)
        self.aug_bright = dspin(0, 1, 0.2, 0.05, 2)
        rg.addWidget(self.aug_bright, 4, 1)
        rg.addWidget(QtWidgets.QLabel("Contrast ±"), 4, 2)
        self.aug_contrast = dspin(0, 1, 0.1, 0.05, 2)
        rg.addWidget(self.aug_contrast, 4, 3)
        rg.addWidget(QtWidgets.QLabel("Gaussian blur p"), 5, 0)
        self.aug_blur = dspin(0, 1, 0.03, 0.01, 2)
        rg.addWidget(self.aug_blur, 5, 1)
        ll.addWidget(roi)

        wts = QtWidgets.QGroupBox("Weights")
        wg = QtWidgets.QFormLayout(wts)
        self.pretrained = PathPicker("file", "Optional pretrained weights (.pth / .pt, e.g. fcmae for classification)",
                                     "Weights (*.pth *.pt);;All files (*)")
        wg.addRow("Pretrained", self.pretrained)
        self.resume = PathPicker("file", "Optional checkpoint to resume (continues epochs & optimizer)",
                                 "Checkpoint (*.pth);;All files (*)")
        wg.addRow("Resume checkpoint", self.resume)
        ll.addWidget(wts)

        brow = QtWidgets.QHBoxLayout()
        self.start_btn = QtWidgets.QPushButton("▶ Start training")
        self.start_btn.setStyleSheet("font-weight: bold; padding: 6px;")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QtWidgets.QPushButton("■ Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        b_save = QtWidgets.QPushButton("Save config…")
        b_save.clicked.connect(self.save_config_dialog)
        b_load = QtWidgets.QPushButton("Load config…")
        b_load.clicked.connect(self.load_config_dialog)
        brow.addWidget(self.start_btn)
        brow.addWidget(self.stop_btn)
        brow.addWidget(b_save)
        brow.addWidget(b_load)
        ll.addLayout(brow)
        ll.addStretch(1)
        splitter.addWidget(left_scroll)

        # ---------------- right: progress
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        self.run_label = QtWidgets.QLabel("No training running")
        self.run_label.setWordWrap(True)
        rl.addWidget(self.run_label)
        self.epoch_bar = QtWidgets.QProgressBar()
        self.epoch_bar.setFormat("epoch %v / %m")
        rl.addWidget(self.epoch_bar)
        self.batch_bar = QtWidgets.QProgressBar()
        self.batch_bar.setFormat("batch %v / %m")
        rl.addWidget(self.batch_bar)
        self.metric_label = QtWidgets.QLabel("")
        rl.addWidget(self.metric_label)
        vsplit = QtWidgets.QSplitter(Qt.Vertical)
        self.plot = MetricsPlot()
        vsplit.addWidget(self.plot)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        vsplit.addWidget(self.log)
        vsplit.setSizes([380, 380])
        rl.addWidget(vsplit, 1)
        rrow = QtWidgets.QHBoxLayout()
        b_open = QtWidgets.QPushButton("Open run folder")
        b_open.clicked.connect(self.open_run_folder)
        rrow.addWidget(b_open)
        self.use_in_inference_btn = QtWidgets.QPushButton("Use best model in Inference tab")
        self.use_in_inference_btn.setEnabled(False)
        self.use_in_inference_btn.clicked.connect(lambda: self.modelTrained.emit(self.last_best or ""))
        rrow.addWidget(self.use_in_inference_btn)
        rrow.addStretch(1)
        rl.addLayout(rrow)
        splitter.addWidget(right)
        splitter.setSizes([760, 740])

    # ================================================================== helpers
    def task(self) -> str:
        return self.task_combo.currentData()

    def _apply_task_visibility(self):
        t = self.task()
        self.seg_group.setVisible(t == "segmentation")
        self.det_group.setVisible(t == "detection")
        self.cls_group.setVisible(t == "classification")
        self.include_empty.setVisible(t != "classification")
        if t == "detection":
            for s in (self.img_w, self.img_h):
                s.setSingleStep(32)
        self._refresh_classes()

    def on_labeling_folder(self, folder: str):
        self._labeling_folder = folder
        self.use_labeling_btn.setEnabled(True)
        self.use_labeling_btn.setText(f"Use labeling folder: {os.path.basename(folder)}")

    def _use_labeling_folder(self):
        if not self._labeling_folder:
            return
        found = discover_annotation_files(self._labeling_folder)
        self.train_sets.add_entry(self._labeling_folder, found[0] if found else None, "coco")

    def on_settings_changed(self):
        if not self.output_dir.text():
            self.output_dir.setText(os.path.join(self.settings.get("repo_root", ""), "Trained_models"))

    def _refresh_classes(self):
        """Scan dataset annotation files for classes and counts."""
        checked_order = [(it.text(0), it.checkState(0) == Qt.Checked) for it in self._class_items()]
        prev = {name: chk for name, chk in checked_order}
        prev_order = [n for n, _ in checked_order]
        info: dict[str, dict] = {}
        order: list[str] = []
        task = self.task()

        def scan(entries, key):
            for e in entries:
                try:
                    if e.get("layout") == "class_folders":
                        samples, names = load_class_folder_entry(e["image_dir"], log=lambda *_a: None)
                    else:
                        from ..engine.datasets import resolve_annotation_path
                        ann = resolve_annotation_path(e["image_dir"], e.get("annotation"))
                        if not ann:
                            continue
                        samples, names = load_coco_entry(e["image_dir"], ann, log=lambda *_a: None)
                except Exception as ex:
                    self.statusMessage.emit(f"Cannot read {e.get('image_dir')}: {ex}")
                    continue
                for n in names:
                    info.setdefault(n, {"train_ann": 0, "train_img": 0, "val_ann": 0, "labels": 0})
                    if n not in order:
                        order.append(n)
                for s in samples:
                    present = set()
                    for a in s.annotations:
                        d = info.setdefault(a["class_name"], {"train_ann": 0, "train_img": 0, "val_ann": 0, "labels": 0})
                        d[f"{key}_ann"] = d.get(f"{key}_ann", 0) + 1
                        present.add(a["class_name"])
                    for n in present:
                        if key == "train":
                            info[n]["train_img"] += 1
                    if s.class_name:
                        d = info.setdefault(s.class_name, {"train_ann": 0, "train_img": 0, "val_ann": 0, "labels": 0})
                        d["labels"] += 1
                        if s.class_name not in order:
                            order.append(s.class_name)

        scan(self.train_sets.entries(), "train")
        scan(self.val_sets.entries(), "val")
        self._class_info = info
        self.class_tree.clear()
        names = [n for n in prev_order if n in info] + [n for n in order if n not in prev_order]
        for n in names:
            d = info[n]
            it = QtWidgets.QTreeWidgetItem([n, str(d.get("train_ann", 0)), str(d.get("train_img", 0)),
                                            str(d.get("val_ann", 0)), str(d.get("labels", 0))])
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            if n in prev:
                checked = prev[n]
            else:
                checked = (d.get("labels", 0) > 0) if task == "classification" else (d.get("train_ann", 0) > 0)
            it.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
            for c in range(1, 5):
                it.setTextAlignment(c, Qt.AlignRight | Qt.AlignVCenter)
            self.class_tree.addTopLevelItem(it)

    def _class_items(self):
        return [self.class_tree.topLevelItem(i) for i in range(self.class_tree.topLevelItemCount())]

    def _move_class(self, delta: int):
        it = self.class_tree.currentItem()
        if it is None:
            return
        idx = self.class_tree.indexOfTopLevelItem(it)
        new = idx + delta
        if new < 0 or new >= self.class_tree.topLevelItemCount():
            return
        self.class_tree.takeTopLevelItem(idx)
        self.class_tree.insertTopLevelItem(new, it)
        self.class_tree.setCurrentItem(it)

    def selected_classes(self) -> list[str]:
        return [it.text(0) for it in self._class_items() if it.checkState(0) == Qt.Checked]

    # ================================================================== config
    def build_config(self) -> dict:
        task = self.task()
        classes = self.selected_classes()
        cfg = {
            "task": task,
            "run_name": self.run_name.text().strip() or task,
            "output_dir": self.output_dir.text(),
            "repo_root": self.settings.get("repo_root", ""),
            "train": self.train_sets.entries(),
            "val": self.val_sets.entries(),
            "val_split": float(self.val_split.value()),
            "seed": int(self.seed.value()),
            "classes": classes,
            "image_width": int(self.img_w.value()),
            "image_height": int(self.img_h.value()),
            "batch_size": int(self.batch.value()),
            "epochs": int(self.epochs.value()),
            "learning_rate": float(self.lr.value()),
            "model_variant": self.variant_combo.currentText(),
            "crop_roi": self.crop_roi.isChecked(),
            "roi_shift": {"left": self.roi_shift[0].value(), "right": self.roi_shift[1].value(),
                          "top": self.roi_shift[2].value(), "bottom": self.roi_shift[3].value()},
            "augment": {"hflip": self.aug_hflip.value(), "vflip": self.aug_vflip.value(),
                        "brightness": self.aug_bright.value(), "contrast": self.aug_contrast.value(),
                        "blur": self.aug_blur.value()},
            "include_empty": self.include_empty.isChecked(),
            "num_workers": int(self.workers.value()),
            "device": self.device.currentText(),
            "pretrained": self.pretrained.text(),
            "resume_checkpoint": self.resume.text(),
            "early_stop_target": float(self.target_acc.value()),
        }
        if task == "segmentation":
            prio = [p.strip() for p in self.priority_edit.text().split(",") if p.strip()]
            cfg["seg"] = {
                "use_softmax": self.use_softmax.isChecked(),
                "priority": prio or classes,
                "select_best": self.select_best.currentText(),
                "loss_weights": _floats(self.loss_weights.text(), 4, [0.4, 7.0, 1.0, 1.0]),
            }
            a, b, g = _floats(self.tversky.text(), 3, [0.5, 0.5, 2.0])
            cfg["seg"]["tversky"] = {"alpha": a, "beta": b, "gamma": g}
        elif task == "detection":
            wc, wb, wd = _floats(self.det_loss_w.text(), 3, [0.5, 12.5, 2.5])
            cfg["det"] = {"target_iou": float(self.det_target_iou.value()), "w_cls": wc, "w_box": wb, "w_dfl": wd,
                          "conf_threshold": 0.25, "nms_iou": 0.45}
            cfg["export_onnx"] = self.det_export_onnx.isChecked()
        else:
            cfg["cls"] = {"imbalance_mode": self.imbalance.currentText(),
                          "select_best_by_balanced_acc": self.balanced_best.isChecked(),
                          "patience": int(self.patience.value()), "patience_delta": 1e-4, "weight_decay": 1e-4}
        return cfg

    def apply_config(self, cfg: dict):
        idx = self.task_combo.findData(cfg.get("task", "segmentation"))
        if idx >= 0:
            self.task_combo.setCurrentIndex(idx)
        self.run_name.setText(cfg.get("run_name", "my_model"))
        if cfg.get("output_dir"):
            self.output_dir.setText(cfg["output_dir"])
        self.train_sets.set_entries(cfg.get("train", []))
        self.val_sets.set_entries(cfg.get("val", []))
        self.val_split.setValue(float(cfg.get("val_split", 0.2)))
        self.seed.setValue(int(cfg.get("seed", 777)))
        self.img_w.setValue(int(cfg.get("image_width", 1232)))
        self.img_h.setValue(int(cfg.get("image_height", 672)))
        self.batch.setValue(int(cfg.get("batch_size", 8)))
        self.epochs.setValue(int(cfg.get("epochs", 300)))
        self.lr.setValue(float(cfg.get("learning_rate", 0.001)))
        v = cfg.get("model_variant", "nano")
        if v in VARIANTS:
            self.variant_combo.setCurrentText(v)
        self.crop_roi.setChecked(bool(cfg.get("crop_roi", True)))
        rs = cfg.get("roi_shift") or {}
        for s, k in zip(self.roi_shift, ("left", "right", "top", "bottom")):
            s.setValue(int(rs.get(k, 0) or 0))
        aug = cfg.get("augment") or {}
        self.aug_hflip.setValue(float(aug.get("hflip", 0)))
        self.aug_vflip.setValue(float(aug.get("vflip", 0)))
        self.aug_bright.setValue(float(aug.get("brightness", 0.2)))
        self.aug_contrast.setValue(float(aug.get("contrast", 0.1)))
        self.aug_blur.setValue(float(aug.get("blur", 0.03)))
        self.include_empty.setChecked(bool(cfg.get("include_empty", True)))
        self.workers.setValue(int(cfg.get("num_workers", 0)))
        self.device.setCurrentText(cfg.get("device", "auto"))
        self.pretrained.setText(cfg.get("pretrained", ""))
        self.resume.setText(cfg.get("resume_checkpoint", ""))
        self.target_acc.setValue(float(cfg.get("early_stop_target", 0) or 0))
        seg = cfg.get("seg") or {}
        self.use_softmax.setChecked(bool(seg.get("use_softmax", True)))
        self.priority_edit.setText(", ".join(seg.get("priority", [])) if seg.get("priority") else "")
        self.select_best.setCurrentText(seg.get("select_best", "val"))
        if seg.get("loss_weights"):
            self.loss_weights.setText(", ".join(str(v) for v in seg["loss_weights"]))
        tv = seg.get("tversky")
        if tv:
            self.tversky.setText(f"{tv.get('alpha', 0.5)}, {tv.get('beta', 0.5)}, {tv.get('gamma', 2)}")
        det = cfg.get("det") or {}
        self.det_target_iou.setValue(float(det.get("target_iou", 0.999)))
        self.det_loss_w.setText(f"{det.get('w_cls', 0.5)}, {det.get('w_box', 12.5)}, {det.get('w_dfl', 2.5)}")
        self.det_export_onnx.setChecked(bool(cfg.get("export_onnx", True)))
        cls = cfg.get("cls") or {}
        self.imbalance.setCurrentText(cls.get("imbalance_mode", "weights"))
        self.balanced_best.setChecked(bool(cls.get("select_best_by_balanced_acc", True)))
        self.patience.setValue(int(cls.get("patience", 10)))
        # classes: apply selection/order
        self._refresh_classes()
        wanted = cfg.get("classes") or []
        items = {it.text(0): it for it in self._class_items()}
        for it in items.values():
            it.setCheckState(0, Qt.Checked if it.text(0) in wanted else Qt.Unchecked)
        for pos, name in enumerate(wanted):
            it = items.get(name)
            if it is None:
                continue
            idx = self.class_tree.indexOfTopLevelItem(it)
            self.class_tree.takeTopLevelItem(idx)
            self.class_tree.insertTopLevelItem(min(pos, self.class_tree.topLevelItemCount()), it)

    def save_config_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save training config", "train_config.json", "JSON (*.json)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.build_config(), f, indent=2, ensure_ascii=False)
            self.statusMessage.emit(f"Saved {path}  (run from a terminal: python -m qibvision.engine.train_runner --config \"{path}\")")

    def load_config_dialog(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load training config", "", "JSON (*.json)")
        if path:
            with open(path, "r", encoding="utf-8") as f:
                self.apply_config(json.load(f))

    # ================================================================== run
    def validate(self, cfg: dict) -> str | None:
        if not cfg["train"]:
            return "Add at least one training dataset."
        if not cfg["classes"]:
            return "Select at least one class."
        if not cfg["output_dir"]:
            return "Choose an output folder."
        if not cfg["repo_root"] or not os.path.isfile(os.path.join(cfg["repo_root"], "model", "obj.py")):
            return "Repository root is not set (File > Settings). Training uses the models from the HVS repository."
        if cfg["task"] == "detection" and (cfg["image_width"] % 32 or cfg["image_height"] % 32):
            return "Detection input width/height must be divisible by 32."
        if cfg["task"] == "segmentation":
            if cfg["seg"]["use_softmax"] and any(c.lower() == "background" for c in cfg["classes"]):
                return "Do not select 'Background' in softmax mode - it is added automatically."
            if sorted(cfg["seg"]["priority"]) != sorted(cfg["classes"]):
                return ("Softmax priority must list exactly the selected classes (highest first), "
                        "or be left empty.")
            if cfg["image_width"] % 8 or cfg["image_height"] % 8:
                return "Segmentation input width/height should be divisible by 8."
        if cfg["task"] == "classification":
            missing = [c for c in cfg["classes"] if self._class_info.get(c, {}).get("labels", 0) == 0]
            if missing:
                return (f"No image-level labels found for {missing}. Label images in the Labeling tab "
                        "(Classification task) or use a folder-per-class dataset.")
        return None

    def start(self):
        if self.process is not None:
            return
        cfg = self.build_config()
        err = self.validate(cfg)
        if err:
            error_box(self, "Training", err)
            return
        os.makedirs(cfg["output_dir"], exist_ok=True)
        self.settings.set("last_training_config", cfg)
        self.settings.set("training_output_dir", cfg["output_dir"])
        cfg_path = os.path.join(cfg["output_dir"], f"_last_config_{cfg['run_name']}.json")
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
        program, args = self._runner_command(cfg_path)
        self.log.clear()
        self.plot.clear()
        self.run_dir = None
        self.last_best = None
        self.use_in_inference_btn.setEnabled(False)
        self.epoch_bar.setValue(0)
        self.batch_bar.setValue(0)
        self._stop_clicks = 0
        self._append_log("$ " + " ".join([program] + args) + "\n")
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.setWorkingDirectory(cfg["output_dir"] if is_frozen() else cfg["repo_root"])
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._proc_error)
        self._buffer = ""
        self.process.start(program, args)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.run_label.setText(f"Training '{cfg['run_name']}' ({cfg['task']}, {cfg['model_variant']}) …")
        self.statusMessage.emit("Training started")

    def _runner_command(self, cfg_path: str) -> tuple[str, list[str]]:
        """Program + arguments that run the training runner (python script, or the frozen exe itself)."""
        if is_frozen():
            exe_dir = os.path.dirname(os.path.abspath(sys.executable))
            base, ext = os.path.splitext(os.path.basename(sys.executable))
            console_exe = os.path.join(exe_dir, f"{base}-train{ext}")
            program = console_exe if os.path.isfile(console_exe) else sys.executable
            return program, ["--train-runner", "--config", cfg_path]
        runner = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine", "train_runner.py")
        return self.settings.python_executable(), ["-u", runner, "--config", cfg_path]

    def stop(self):
        if self.process is None:
            return
        self._stop_clicks += 1
        if self._stop_clicks == 1 and self.run_dir:
            try:
                with open(os.path.join(self.run_dir, "STOP"), "w") as f:
                    f.write("stop")
                self._append_log("\n[stop requested - the run finishes the current epoch and saves. "
                                 "Press Stop again to kill the process]\n")
                return
            except Exception:
                pass
        self._append_log("\n[killing training process]\n")
        self.process.kill()

    def _proc_error(self, err):
        self._append_log(f"\n[process error: {err}] - check File > Settings > Python for training\n")

    def _read_output(self):
        data = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._buffer += data
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self._handle_line(line.rstrip("\r"))

    def _handle_line(self, line: str):
        if line.startswith("@@HVS "):
            try:
                msg = json.loads(line[6:])
            except Exception:
                return
            self._handle_progress(msg)
            return
        self._append_log(line + "\n")

    def _handle_progress(self, msg: dict):
        t = msg.get("type")
        if t == "run_dir":
            self.run_dir = msg["path"]
            self.run_label.setText(f"Run folder: {self.run_dir}")
        elif t == "start":
            self.epoch_bar.setRange(0, int(msg.get("total_epochs", 1)))
            self.epoch_bar.setValue(int(msg.get("start_epoch", 0)))
            self._append_log(f"[train {msg.get('train_samples')} / val {msg.get('val_samples')} samples; "
                             f"classes {msg.get('classes')}]\n")
        elif t == "batch":
            self.batch_bar.setRange(0, int(msg.get("total", 1)))
            self.batch_bar.setValue(int(msg.get("batch", 0)))
            self.metric_label.setText(f"epoch {msg.get('epoch')}: loss {msg.get('loss', 0):.5f}  "
                                      f"metric {msg.get('acc', 0):.4f}")
        elif t == "epoch":
            self.epoch_bar.setValue(int(msg.get("epoch", 0)))
            self.plot.add_epoch(msg.get("metrics", {}))
        elif t == "best":
            self.last_best = msg.get("path")
            self.use_in_inference_btn.setEnabled(True)
            self.metric_label.setText(f"★ new best model (epoch {msg.get('epoch')}, metric {msg.get('metric', 0):.4f})")
        elif t == "done":
            self.last_best = msg.get("best_model") or self.last_best
            self.run_label.setText(f"Finished. Best model: {self.last_best}")
        elif t == "error":
            self._append_log(f"\n[ERROR] {msg.get('message')}\n")

    def _append_log(self, text: str):
        self.log.moveCursor(QtGui.QTextCursor.End)
        self.log.insertPlainText(text)
        self.log.moveCursor(QtGui.QTextCursor.End)

    def _finished(self, code, _status):
        if self._buffer:
            self._handle_line(self._buffer)
            self._buffer = ""
        self._append_log(f"\n[process finished with exit code {code}]\n")
        self.process = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        if code == 0:
            self.statusMessage.emit("Training finished")
            if self.last_best:
                self.use_in_inference_btn.setEnabled(True)
                self.modelTrained.emit(self.last_best)
        else:
            self.statusMessage.emit(f"Training stopped (exit code {code}) - see the log")

    def open_run_folder(self):
        folder = self.run_dir or self.output_dir.text()
        if not folder or not os.path.isdir(folder):
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])
        except Exception as ex:
            info_box(self, "Open folder", f"{folder}\n({ex})")

    def close_requested(self) -> bool:
        if self.process is not None:
            if not ask_yes_no(self, "Training running", "A training process is running. Kill it and quit?",
                              default_yes=False):
                return False
            self.process.kill()
            self.process.waitForFinished(3000)
        return True


def _floats(text: str, n: int, default: list[float]) -> list[float]:
    try:
        vals = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
        if len(vals) == n:
            return vals
    except Exception:
        pass
    return list(default)
