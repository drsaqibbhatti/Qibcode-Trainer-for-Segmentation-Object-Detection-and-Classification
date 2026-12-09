"""Labeling tab: folder browser, canvas, class panel, ROI / classification controls."""
from __future__ import annotations

import os

from .qt import (QtCore, QtGui, QtWidgets, Qt, Signal, QColor, QKeySequence, QShortcut, QAction, QActionGroup,
                 QIcon, exec_)
from ..core.annotations import AnnotationStore, ImageRecord, discover_annotation_files, DEFAULT_COLORS
from ..core.settings import Settings
from .canvas import (LabelCanvas, TOOL_SELECT, TOOL_PAN, TOOL_BRUSH, TOOL_ERASER, TOOL_POLYGON, TOOL_RECT,
                     TOOL_BBOX, TOOL_ROI)
from .document import ImageDocument, MODE_SEG, MODE_DET, MODE_CLS
from .widgets import CategoryDialog, color_icon, hline, info_box, error_box, ask_yes_no

MODE_LABELS = {MODE_SEG: "Segmentation", MODE_DET: "Object detection", MODE_CLS: "Classification"}

HELP_TEXT = """<b>Mouse</b><br>
Wheel: zoom &nbsp;|&nbsp; Middle-drag / Space+drag: pan &nbsp;|&nbsp; Ctrl+Wheel: brush size<br>
Brush: left = paint, right = erase &nbsp;|&nbsp; Polygon: click points, double-click/Enter closes, right-click removes last, Ctrl = erase<br>
Rect fill: drag (Ctrl = erase) &nbsp;|&nbsp; Box: drag &nbsp;|&nbsp; Select: click box/mask (Delete removes, double-click box = change class)<br>
ROI: drag inside to move, handles to resize, drag outside to draw new<br>
<b>Keys</b><br>
S select, H pan, B brush, E eraser, P polygon, R rect, X box, O ROI, F fit, [ ] brush size,
1-9/0 class, Ctrl+Z/Y undo/redo, Ctrl+S save, PgUp/PgDn prev/next image, N next unlabeled, M toggle masks"""


class LabelingTab(QtWidgets.QWidget):
    folderOpened = Signal(str)          # image folder path
    statusMessage = Signal(str)

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.store = AnnotationStore()
        self.doc: ImageDocument | None = None
        self.mode = MODE_SEG
        self.current_rec: ImageRecord | None = None
        self._loading = False
        self._visible_ids: set[int] | None = None
        self._build_ui()
        self._build_shortcuts()
        self._refresh_class_list()
        self._update_actions()

    # ================================================================== UI
    def _build_ui(self):
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        self.canvas = LabelCanvas()
        root.addWidget(self._build_toolbar())
        root.addWidget(self._build_toolbar2())

        splitter = QtWidgets.QSplitter(Qt.Horizontal)
        root.addWidget(splitter, 1)

        # ---------------- left: files
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        folder_row = QtWidgets.QHBoxLayout()
        self.open_btn = QtWidgets.QPushButton("Open folder…")
        self.open_btn.clicked.connect(self.open_folder_dialog)
        folder_row.addWidget(self.open_btn)
        self.load_json_btn = QtWidgets.QPushButton("Load labels…")
        self.load_json_btn.setToolTip("Load annotations from another JSON file for the opened folder")
        self.load_json_btn.clicked.connect(self.load_labels_dialog)
        folder_row.addWidget(self.load_json_btn)
        ll.addLayout(folder_row)
        self.folder_label = QtWidgets.QLabel("No folder opened")
        self.folder_label.setWordWrap(True)
        self.folder_label.setStyleSheet("color: #888;")
        ll.addWidget(self.folder_label)
        self.json_label = QtWidgets.QLabel("")
        self.json_label.setWordWrap(True)
        self.json_label.setStyleSheet("color: #888; font-size: 11px;")
        ll.addWidget(self.json_label)
        self.recursive_cb = QtWidgets.QCheckBox("Include subfolders")
        self.recursive_cb.setChecked(bool(self.settings.get("recursive_scan")))
        ll.addWidget(self.recursive_cb)

        filt = QtWidgets.QHBoxLayout()
        self.filter_edit = QtWidgets.QLineEdit()
        self.filter_edit.setPlaceholderText("Filter file names…")
        self.filter_edit.textChanged.connect(self._refresh_file_list)
        filt.addWidget(self.filter_edit)
        self.unlabeled_cb = QtWidgets.QCheckBox("Unlabeled only")
        self.unlabeled_cb.toggled.connect(self._refresh_file_list)
        filt.addWidget(self.unlabeled_cb)
        ll.addLayout(filt)

        self.file_list = QtWidgets.QListWidget()
        self.file_list.setAlternatingRowColors(True)
        self.file_list.currentItemChanged.connect(self._on_file_selected)
        ll.addWidget(self.file_list, 1)
        self.file_count_label = QtWidgets.QLabel("")
        ll.addWidget(self.file_count_label)
        nav = QtWidgets.QHBoxLayout()
        b_prev = QtWidgets.QPushButton("◀ Prev")
        b_prev.clicked.connect(lambda: self.step_image(-1))
        b_next = QtWidgets.QPushButton("Next ▶")
        b_next.clicked.connect(lambda: self.step_image(1))
        b_unl = QtWidgets.QPushButton("Next unlabeled")
        b_unl.clicked.connect(self.next_unlabeled)
        nav.addWidget(b_prev)
        nav.addWidget(b_next)
        nav.addWidget(b_unl)
        ll.addLayout(nav)
        splitter.addWidget(left)

        # ---------------- center: canvas
        center = QtWidgets.QWidget()
        cl = QtWidgets.QVBoxLayout(center)
        cl.setContentsMargins(0, 0, 0, 0)
        self.canvas.statusMessage.connect(self.statusMessage.emit)
        self.canvas.documentEdited.connect(self._on_doc_edited)
        self.canvas.selectionChanged.connect(self._update_actions)
        self.canvas.roiChanged.connect(self._sync_roi_widgets)
        self.canvas.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f}%"))
        self.canvas.boxClassRequested.connect(self._change_box_class)
        cl.addWidget(self.canvas, 1)
        self.image_info_label = QtWidgets.QLabel("")
        self.image_info_label.setStyleSheet("color:#aaa; padding:2px;")
        cl.addWidget(self.image_info_label)
        splitter.addWidget(center)

        # ---------------- right: classes + properties
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.addWidget(QtWidgets.QLabel("<b>Classes</b> (click = active class / label, checkbox = visible)"))
        self.class_list = QtWidgets.QTreeWidget()
        self.class_list.setHeaderLabels(["Class", "Ann", "Img", "Lbl"])
        self.class_list.setRootIsDecorated(False)
        self.class_list.setAllColumnsShowFocus(True)
        self.class_list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        hdr = self.class_list.header()
        hdr.setStretchLastSection(False)
        hdr.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        for col in (1, 2, 3):
            hdr.setSectionResizeMode(col, QtWidgets.QHeaderView.ResizeToContents)
        self.class_list.setToolTip("Ann = annotations (masks/boxes), Img = images containing the class, "
                                   "Lbl = images labeled with the class (classification)")
        self.class_list.itemClicked.connect(self._on_class_clicked)
        self.class_list.itemChanged.connect(self._on_class_item_changed)
        self.class_list.itemDoubleClicked.connect(lambda _it, _col: self.edit_class())
        rl.addWidget(self.class_list, 2)
        crow = QtWidgets.QHBoxLayout()
        b_add = QtWidgets.QPushButton("Add")
        b_add.clicked.connect(self.add_class)
        b_edit = QtWidgets.QPushButton("Edit")
        b_edit.clicked.connect(self.edit_class)
        b_del = QtWidgets.QPushButton("Remove")
        b_del.clicked.connect(self.remove_class)
        crow.addWidget(b_add)
        crow.addWidget(b_edit)
        crow.addWidget(b_del)
        rl.addLayout(crow)
        vrow = QtWidgets.QHBoxLayout()
        b_all = QtWidgets.QPushButton("Show all")
        b_all.clicked.connect(lambda: self._set_all_visible(True))
        b_none = QtWidgets.QPushButton("Hide all")
        b_none.clicked.connect(lambda: self._set_all_visible(False))
        vrow.addWidget(b_all)
        vrow.addWidget(b_none)
        rl.addLayout(vrow)
        rl.addWidget(hline())

        # classification box
        self.cls_group = QtWidgets.QGroupBox("Image class (classification)")
        cg = QtWidgets.QVBoxLayout(self.cls_group)
        self.cls_combo = QtWidgets.QComboBox()
        self.cls_combo.currentIndexChanged.connect(self._on_cls_combo)
        cg.addWidget(self.cls_combo)
        self.cls_hint = QtWidgets.QLabel("Press 1-9 / 0 or click a class to label the image")
        self.cls_hint.setStyleSheet("color:#888; font-size:11px;")
        self.cls_hint.setWordWrap(True)
        cg.addWidget(self.cls_hint)
        rl.addWidget(self.cls_group)

        # ROI box
        roi_group = QtWidgets.QGroupBox("ROI (region of interest)")
        rg = QtWidgets.QGridLayout(roi_group)
        self.roi_spins = []
        for i, name in enumerate(["x", "y", "w", "h"]):
            rg.addWidget(QtWidgets.QLabel(name), 0, i)
            sp = QtWidgets.QSpinBox()
            sp.setRange(0, 100000)
            sp.valueChanged.connect(self._on_roi_spin)
            rg.addWidget(sp, 1, i)
            self.roi_spins.append(sp)
        self.roi_lock_cb = QtWidgets.QCheckBox("Lock ROI size (move only)")
        self.roi_lock_cb.toggled.connect(lambda v: setattr(self.canvas, "roi_size_locked", v))
        rg.addWidget(self.roi_lock_cb, 2, 0, 1, 4)
        b_roi_reset = QtWidgets.QPushButton("Reset to full image")
        b_roi_reset.clicked.connect(self.reset_roi)
        rg.addWidget(b_roi_reset, 3, 0, 1, 2)
        b_roi_all = QtWidgets.QPushButton("Apply to all images")
        b_roi_all.setToolTip("Copy this ROI to every image in the folder (same size images get the exact ROI, others are clipped)")
        b_roi_all.clicked.connect(lambda: self.apply_roi_to_all(same_size_only=False))
        rg.addWidget(b_roi_all, 3, 2, 1, 2)
        b_roi_same = QtWidgets.QPushButton("Apply to images with same size")
        b_roi_same.clicked.connect(lambda: self.apply_roi_to_all(same_size_only=True))
        rg.addWidget(b_roi_same, 4, 0, 1, 4)
        rl.addWidget(roi_group)

        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet("font-size: 11px;")
        rl.addWidget(self.summary_label)
        rl.addStretch(1)
        help_btn = QtWidgets.QPushButton("Shortcuts / help")
        help_btn.clicked.connect(lambda: info_box(self, "Labeling help", HELP_TEXT))
        rl.addWidget(help_btn)
        splitter.addWidget(right)

        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([260, 900, 290])

    def _build_toolbar(self):
        tb = QtWidgets.QToolBar()
        tb.setIconSize(QtCore.QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)

        tb.addWidget(QtWidgets.QLabel(" Task: "))
        self.mode_combo = QtWidgets.QComboBox()
        for m in (MODE_SEG, MODE_DET, MODE_CLS):
            self.mode_combo.addItem(MODE_LABELS[m], m)
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        tb.addWidget(self.mode_combo)
        tb.addSeparator()

        self.tool_group = QActionGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_actions = {}

        def add_tool(name, text, tip):
            act = QAction(text, self)
            act.setCheckable(True)
            act.setToolTip(tip)
            act.triggered.connect(lambda _c=False, n=name: self.set_tool(n))
            self.tool_group.addAction(act)
            tb.addAction(act)
            self.tool_actions[name] = act
            return act

        add_tool(TOOL_SELECT, "Select (S)", "Select / move boxes, select mask instances (Delete to remove)")
        add_tool(TOOL_PAN, "Pan (H)", "Pan the view (or hold Space / middle mouse)")
        add_tool(TOOL_BRUSH, "Brush (B)", "Paint mask with the active class (right button erases)")
        add_tool(TOOL_ERASER, "Eraser (E)", "Erase mask of the active class")
        add_tool(TOOL_POLYGON, "Polygon (P)", "Click points, double-click / Enter to fill (Ctrl = erase)")
        add_tool(TOOL_RECT, "Rect fill (R)", "Fill a rectangle with the active class (Ctrl = erase)")
        add_tool(TOOL_BBOX, "Box (X)", "Draw an object detection bounding box")
        add_tool(TOOL_ROI, "ROI (O)", "Move / resize / draw the image ROI")
        self.tool_actions[TOOL_SELECT].setChecked(True)
        tb.addSeparator()

        tb.addWidget(QtWidgets.QLabel(" Brush: "))
        self.brush_spin = QtWidgets.QSpinBox()
        self.brush_spin.setRange(1, 500)
        self.brush_spin.setValue(int(self.settings.get("brush_size", 12)))
        self.brush_spin.valueChanged.connect(self._on_brush_changed)
        tb.addWidget(self.brush_spin)
        self.erase_all_cb = QtWidgets.QCheckBox("Eraser: all classes")
        self.erase_all_cb.setToolTip("When checked the eraser removes every class under the brush, not only the active one")
        self.erase_all_cb.toggled.connect(lambda v: setattr(self.canvas, "erase_all_classes", v))
        tb.addWidget(self.erase_all_cb)
        tb.addWidget(QtWidgets.QLabel("  Opacity: "))
        self.opacity_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.setFixedWidth(90)
        self.opacity_slider.setValue(int(float(self.settings.get("mask_opacity", 0.45)) * 100))
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        tb.addWidget(self.opacity_slider)
        return tb

    def _build_toolbar2(self):
        tb = QtWidgets.QToolBar()
        tb.setIconSize(QtCore.QSize(18, 18))
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)

        self.undo_act = QAction("Undo", self)
        self.undo_act.setShortcut(QKeySequence.Undo)
        self.undo_act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.undo_act.triggered.connect(self.undo)
        tb.addAction(self.undo_act)
        self.redo_act = QAction("Redo", self)
        self.redo_act.setShortcut(QKeySequence.Redo)
        self.redo_act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.redo_act.triggered.connect(self.redo)
        tb.addAction(self.redo_act)
        self.addAction(self.undo_act)
        self.addAction(self.redo_act)
        tb.addSeparator()

        self.save_act = QAction("Save (Ctrl+S)", self)
        self.save_act.setShortcut(QKeySequence.Save)
        self.save_act.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.save_act.triggered.connect(self.save)
        tb.addAction(self.save_act)
        self.addAction(self.save_act)
        save_as = QAction("Save as…", self)
        save_as.triggered.connect(self.save_as)
        tb.addAction(save_as)
        self.autosave_cb = QtWidgets.QCheckBox("Auto-save")
        self.autosave_cb.setToolTip("Save the annotation file automatically when switching images")
        self.autosave_cb.setChecked(bool(self.settings.get("autosave_on_switch", True)))
        self.autosave_cb.toggled.connect(lambda v: self.settings.set("autosave_on_switch", v))
        tb.addWidget(self.autosave_cb)
        tb.addSeparator()

        fit = QAction("Fit (F)", self)
        fit.triggered.connect(self.canvas.fit_to_view)
        tb.addAction(fit)
        z100 = QAction("1:1", self)
        z100.triggered.connect(lambda: self.canvas.set_zoom(1.0))
        tb.addAction(z100)
        self.zoom_label = QtWidgets.QLabel("100%")
        tb.addWidget(self.zoom_label)
        tb.addSeparator()
        self.show_masks_cb = QtWidgets.QCheckBox("Masks")
        self.show_masks_cb.setChecked(True)
        self.show_masks_cb.toggled.connect(lambda v: self.canvas.set_show(masks=v))
        tb.addWidget(self.show_masks_cb)
        self.show_boxes_cb = QtWidgets.QCheckBox("Boxes")
        self.show_boxes_cb.setChecked(True)
        self.show_boxes_cb.toggled.connect(lambda v: self.canvas.set_show(boxes=v))
        tb.addWidget(self.show_boxes_cb)
        self.show_roi_cb = QtWidgets.QCheckBox("ROI")
        self.show_roi_cb.setChecked(True)
        self.show_roi_cb.toggled.connect(lambda v: self.canvas.set_show(roi=v))
        tb.addWidget(self.show_roi_cb)
        tb.addSeparator()
        stats = QAction("Statistics", self)
        stats.triggered.connect(self.show_statistics)
        tb.addAction(stats)
        clean = QAction("Clean fragments", self)
        clean.setToolTip("Remove tiny mask fragments (smaller than N pixels) from the current image")
        clean.triggered.connect(self.clean_fragments)
        tb.addAction(clean)
        tools_btn = QtWidgets.QToolButton()
        tools_btn.setText("Dataset tools ▾")
        tools_btn.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        menu = QtWidgets.QMenu(tools_btn)
        menu.addAction("Split into train / val annotation files…", self.split_dataset)
        menu.addAction("Export labeled images into class folders…", self.export_class_folders)
        menu.addAction("Set ROI of all images to full image", self.reset_all_rois)
        tools_btn.setMenu(menu)
        tb.addWidget(tools_btn)
        return tb

    def _build_shortcuts(self):
        def sc(key, fn):
            s = QShortcut(QKeySequence(key), self)
            s.setContext(Qt.WidgetWithChildrenShortcut)
            s.activated.connect(fn)
            return s

        sc("S", lambda: self.set_tool(TOOL_SELECT))
        sc("H", lambda: self.set_tool(TOOL_PAN))
        sc("B", lambda: self.set_tool(TOOL_BRUSH))
        sc("E", lambda: self.set_tool(TOOL_ERASER))
        sc("P", lambda: self.set_tool(TOOL_POLYGON))
        sc("R", lambda: self.set_tool(TOOL_RECT))
        sc("X", lambda: self.set_tool(TOOL_BBOX))
        sc("O", lambda: self.set_tool(TOOL_ROI))
        sc("F", self.canvas.fit_to_view)
        sc("M", lambda: self.show_masks_cb.toggle())
        sc("N", self.next_unlabeled)
        sc("]", lambda: self.brush_spin.setValue(self.brush_spin.value() + max(1, self.brush_spin.value() // 5)))
        sc("[", lambda: self.brush_spin.setValue(self.brush_spin.value() - max(1, self.brush_spin.value() // 5)))
        sc("PgDown", lambda: self.step_image(1))
        sc("PgUp", lambda: self.step_image(-1))
        sc("Ctrl+Right", lambda: self.step_image(1))
        sc("Ctrl+Left", lambda: self.step_image(-1))
        for i in range(10):
            sc(str(i), lambda i=i: self._hotkey_class(i))

    # ================================================================== folder / files
    def open_folder_dialog(self):
        start = self.settings.get("recent_folders", [""])
        start = start[0] if start else os.path.expanduser("~")
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "Open image folder", start)
        if folder:
            self.open_folder(folder)

    def open_folder(self, folder: str, json_path: str | None = None):
        if not self._commit_and_maybe_save(ask=True):
            return
        folder = os.path.abspath(folder)
        recursive = self.recursive_cb.isChecked()
        self.settings.set("recursive_scan", recursive)
        if json_path is None:
            candidates = discover_annotation_files(folder)
            if len(candidates) > 1:
                names = [os.path.basename(p) for p in candidates]
                chosen, ok = QtWidgets.QInputDialog.getItem(
                    self, "Several annotation files found",
                    "Choose the annotation file to load:", names, 0, False)
                if not ok:
                    return
                json_path = candidates[names.index(chosen)]
            elif candidates:
                json_path = candidates[0]
        dlg = QtWidgets.QProgressDialog("Scanning images…", "Cancel", 0, 100, self)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(800)

        def progress(done, total):
            dlg.setMaximum(max(total, 1))
            dlg.setValue(done)
            QtWidgets.QApplication.processEvents()
            return not dlg.wasCanceled()

        try:
            summary = self.store.open_folder(folder, json_path=json_path, recursive=recursive, auto_discover=False,
                                             progress=progress)
        except Exception as ex:
            error_box(self, "Open folder", str(ex))
            return
        finally:
            dlg.close()
        self.settings.add_recent("recent_folders", folder)
        self.doc = None
        self.current_rec = None
        self.canvas.set_document(None)
        self.folder_label.setText(folder)
        self._update_json_label(summary)
        self._refresh_class_list()
        self._refresh_file_list()
        self.folderOpened.emit(folder)
        if self.store.load_warnings:
            self.statusMessage.emit("; ".join(self.store.load_warnings[:3]))
        if self.file_list.count():
            self.file_list.setCurrentRow(0)
        msg = f"Opened {summary['images']} images"
        if summary["json"]:
            msg += f", labels loaded from {os.path.basename(summary['json'])}"
        if summary["new"]:
            msg += f", {summary['new']} new image(s) added"
        if summary["missing"]:
            msg += f", {summary['missing']} image(s) listed in JSON are missing on disk"
        self.statusMessage.emit(msg)

    def _update_json_label(self, summary=None):
        if self.store.json_path:
            where = self.store.json_path
            loaded = summary.get("json") if summary else None
            txt = f"Labels file: {where}"
            if loaded and os.path.abspath(loaded) != os.path.abspath(where):
                txt += f"\n(loaded from {loaded})"
            self.json_label.setText(txt)
        else:
            self.json_label.setText("")

    def load_labels_dialog(self):
        if not self.store.image_dir:
            info_box(self, "Load labels", "Open an image folder first.")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Load annotation JSON", self.store.image_dir,
                                                        "JSON (*.json)")
        if not path:
            return
        if not self._commit_and_maybe_save(ask=True):
            return
        folder = self.store.image_dir
        try:
            summary = self.store.open_folder(folder, json_path=path, recursive=self.recursive_cb.isChecked(),
                                             auto_discover=False)
        except Exception as ex:
            error_box(self, "Load labels", str(ex))
            return
        # external file: keep saving into the image folder
        if os.path.dirname(os.path.abspath(path)) != os.path.abspath(folder):
            self.store.json_path = os.path.join(folder, self.settings.get("annotation_filename", "annotations.json"))
            self.store.modified = True
        self.doc = None
        self.current_rec = None
        self.canvas.set_document(None)
        self._update_json_label(summary)
        self._refresh_class_list()
        self._refresh_file_list()
        if self.file_list.count():
            self.file_list.setCurrentRow(0)
        self.statusMessage.emit(f"Loaded labels from {path} ({summary['images']} images, "
                                f"{summary['missing']} missing on disk). Saving goes to {self.store.json_path}")

    def _refresh_file_list(self):
        self._loading = True
        cur_id = self.current_rec.id if self.current_rec else None
        self.file_list.clear()
        flt = self.filter_edit.text().strip().lower()
        only_unl = self.unlabeled_cb.isChecked()
        shown = 0
        labeled = 0
        for rec in self.store.images:
            is_labeled = bool(rec.annotations) or rec.class_id is not None
            if is_labeled:
                labeled += 1
            if flt and flt not in rec.file_name.lower():
                continue
            if only_unl and is_labeled:
                continue
            item = QtWidgets.QListWidgetItem(self._file_item_text(rec))
            item.setData(Qt.UserRole, rec.id)
            if rec.path is None:
                item.setForeground(QColor(160, 60, 60))
                item.setToolTip("Listed in the annotation file but missing on disk")
            elif is_labeled:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            self.file_list.addItem(item)
            if rec.id == cur_id:
                self.file_list.setCurrentItem(item)
            shown += 1
        self.file_count_label.setText(f"{shown} shown / {len(self.store.images)} images, {labeled} labeled")
        self._loading = False

    def _file_item_text(self, rec: ImageRecord) -> str:
        marks = []
        if rec.annotations:
            marks.append(f"{len(rec.annotations)} ann")
        if rec.class_id is not None:
            c = self.store.category_by_id(rec.class_id)
            marks.append(c.name if c else f"class {rec.class_id}")
        if rec.has_custom_roi():
            marks.append("ROI")
        suffix = f"  [{', '.join(marks)}]" if marks else ""
        return f"{rec.file_name}{suffix}"

    def _update_current_item_text(self):
        if self.current_rec is None:
            return
        for i in range(self.file_list.count()):
            it = self.file_list.item(i)
            if it.data(Qt.UserRole) == self.current_rec.id:
                it.setText(self._file_item_text(self.current_rec))
                f = it.font()
                f.setBold(bool(self.current_rec.annotations) or self.current_rec.class_id is not None)
                it.setFont(f)
                break

    def _on_file_selected(self, current, _previous):
        if self._loading or current is None:
            return
        rec_id = current.data(Qt.UserRole)
        rec = next((r for r in self.store.images if r.id == rec_id), None)
        if rec is None or rec is self.current_rec:
            return
        self._commit_and_maybe_save(ask=False)
        self._refresh_class_counts()
        self._show_record(rec)

    def _show_record(self, rec: ImageRecord):
        self.current_rec = rec
        if rec.path is None:
            self.doc = None
            self.canvas.set_document(None)
            self.image_info_label.setText(f"{rec.file_name} - missing on disk")
            self._update_actions()
            return
        try:
            self.doc = ImageDocument.load(self.store, rec, self.mode)
        except Exception as ex:
            self.doc = None
            self.canvas.set_document(None)
            error_box(self, "Image", f"Cannot load {rec.file_name}:\n{ex}")
            return
        self.canvas.set_document(self.doc)
        self.canvas.fit_to_view()
        self._sync_roi_widgets()
        self._sync_cls_widgets()
        self._update_image_info()
        self._update_actions()

    def step_image(self, delta: int):
        n = self.file_list.count()
        if n == 0:
            return
        row = self.file_list.currentRow()
        row = 0 if row < 0 else max(0, min(n - 1, row + delta))
        self.file_list.setCurrentRow(row)

    def next_unlabeled(self):
        n = self.file_list.count()
        start = self.file_list.currentRow()
        for k in range(1, n + 1):
            i = (start + k) % n
            rec_id = self.file_list.item(i).data(Qt.UserRole)
            rec = next((r for r in self.store.images if r.id == rec_id), None)
            if rec and rec.path and not rec.annotations and rec.class_id is None:
                self.file_list.setCurrentRow(i)
                return
        self.statusMessage.emit("No unlabeled images left in the list")

    # ================================================================== save
    def _commit_and_maybe_save(self, ask: bool) -> bool:
        """Commit the current document; auto-save or (if ask) prompt. Returns False if cancelled."""
        if self.doc is not None:
            try:
                self.doc.commit()
            except Exception as ex:
                error_box(self, "Commit", f"Could not store the annotations of the current image:\n{ex}")
            self._update_current_item_text()
        if not self.store.modified:
            return True
        if self.autosave_cb.isChecked() and self.store.json_path:
            return self.save()
        if ask:
            r = QtWidgets.QMessageBox.question(
                self, "Unsaved labels", "Save the annotation file before continuing?",
                QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard | QtWidgets.QMessageBox.Cancel)
            if r == QtWidgets.QMessageBox.Cancel:
                return False
            if r == QtWidgets.QMessageBox.Save:
                return self.save()
        return True

    def save(self) -> bool:
        if self.doc is not None:
            self.doc.commit()
            self._update_current_item_text()
        if not self.store.image_dir:
            return True
        try:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            path = self.store.save(pretty=bool(self.settings.get("pretty_json", False)))
        except Exception as ex:
            QtWidgets.QApplication.restoreOverrideCursor()
            error_box(self, "Save", f"Could not save:\n{ex}")
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        self._update_json_label()
        self._refresh_class_counts()
        self.statusMessage.emit(f"Saved {path}")
        return True

    def save_as(self):
        if not self.store.image_dir:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save annotations as", self.store.json_path or "",
                                                        "JSON (*.json)")
        if path:
            self.store.json_path = path
            self.save()

    def close_requested(self) -> bool:
        """Called by the main window on close. Returns False to cancel closing."""
        return self._commit_and_maybe_save(ask=True)

    # ================================================================== mode / tools
    def _on_mode_changed(self, _idx):
        mode = self.mode_combo.currentData()
        if mode == self.mode:
            return
        if self.doc is not None:
            self.doc.commit()
            self._update_current_item_text()
        self.mode = mode
        self.cls_group.setVisible(mode == MODE_CLS)
        allowed = {
            MODE_SEG: [TOOL_SELECT, TOOL_PAN, TOOL_BRUSH, TOOL_ERASER, TOOL_POLYGON, TOOL_RECT, TOOL_ROI],
            MODE_DET: [TOOL_SELECT, TOOL_PAN, TOOL_BBOX, TOOL_ROI],
            MODE_CLS: [TOOL_SELECT, TOOL_PAN, TOOL_ROI],
        }[mode]
        for name, act in self.tool_actions.items():
            act.setEnabled(name in allowed)
        if self.canvas.tool not in allowed:
            self.set_tool(TOOL_BRUSH if mode == MODE_SEG else (TOOL_BBOX if mode == MODE_DET else TOOL_SELECT))
        if self.current_rec is not None:
            self._show_record(self.current_rec)
        self.statusMessage.emit(f"Task: {MODE_LABELS[mode]}")

    def set_mode(self, mode: str):
        idx = self.mode_combo.findData(mode)
        if idx >= 0:
            self.mode_combo.setCurrentIndex(idx)

    def set_tool(self, name: str):
        act = self.tool_actions.get(name)
        if act is None or not act.isEnabled():
            return
        act.setChecked(True)
        self.canvas.set_tool(name)
        self.canvas.setFocus()

    def _on_brush_changed(self, v):
        self.canvas.set_brush_size(v)
        self.settings.set("brush_size", int(v))

    def _on_opacity_changed(self, v):
        self.canvas.set_mask_opacity(v / 100.0)
        self.settings.set("mask_opacity", v / 100.0)

    def undo(self):
        if self.doc and self.doc.undo():
            self.canvas.selected_box = None
            self.canvas.selected_comp = None
            self.canvas.refresh()
            self._sync_roi_widgets()
            self._sync_cls_widgets()
            self._on_doc_edited()

    def redo(self):
        if self.doc and self.doc.redo():
            self.canvas.selected_box = None
            self.canvas.selected_comp = None
            self.canvas.refresh()
            self._sync_roi_widgets()
            self._sync_cls_widgets()
            self._on_doc_edited()

    def _on_doc_edited(self):
        self._update_actions()
        self._update_image_info()

    def _update_actions(self):
        self.undo_act.setEnabled(bool(self.doc and self.doc.can_undo()))
        self.redo_act.setEnabled(bool(self.doc and self.doc.can_redo()))

    def _update_image_info(self):
        if self.doc is None or self.current_rec is None:
            self.image_info_label.setText("")
            return
        h, w = self.doc.image.shape[:2]
        counts = self.doc.annotation_summary()
        parts = [f"{self.current_rec.file_name}", f"{w}x{h}"]
        if counts:
            parts.append(", ".join(f"{self._cat_name(c)}: {n}" for c, n in counts.items()))
        else:
            parts.append("no annotations")
        if self.doc.dirty:
            parts.append("(modified)")
        self.image_info_label.setText("  |  ".join(parts))

    def _cat_name(self, cid):
        c = self.store.category_by_id(cid)
        return c.name if c else f"id {cid}"

    # ================================================================== classes
    def _class_items(self):
        return [self.class_list.topLevelItem(i) for i in range(self.class_list.topLevelItemCount())]

    def _refresh_class_list(self):
        self._loading = True
        active = self.canvas.active_class
        self.class_list.clear()
        stats = self.store.stats() if self.store.images else None
        for idx, cat in enumerate(self.store.categories):
            name = cat.name + ("  [inactive]" if not cat.is_using else "")
            hot = f"{(idx + 1) % 10}: " if idx < 10 else ""
            cols = [hot + name, "", "", ""]
            if stats:
                cols[1] = str(stats["per_class_annotations"].get(cat.id, 0))
                cols[2] = str(stats["per_class_images"].get(cat.id, 0))
                cols[3] = str(stats["per_class_classification"].get(cat.id, 0))
            item = QtWidgets.QTreeWidgetItem(cols)
            item.setIcon(0, color_icon(cat.color))
            item.setData(0, Qt.UserRole, cat.id)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            visible = self._visible_ids is None or cat.id in self._visible_ids
            item.setCheckState(0, Qt.Checked if visible else Qt.Unchecked)
            for col in (1, 2, 3):
                item.setTextAlignment(col, Qt.AlignRight | Qt.AlignVCenter)
            if not cat.is_using:
                f = item.font(0)
                f.setItalic(True)
                item.setFont(0, f)
                item.setForeground(0, QColor(130, 130, 130))
            self.class_list.addTopLevelItem(item)
            if cat.id == active:
                self.class_list.setCurrentItem(item)
        items = self._class_items()
        if self.class_list.currentItem() is None and items:
            self.class_list.setCurrentItem(items[0])
            active = items[0].data(0, Qt.UserRole)
        self.canvas.set_categories(self.store.categories)
        self.canvas.set_active_class(active if self.store.category_by_id(active) else None)
        self.canvas.set_visible_classes(self._visible_ids)
        self._loading = False
        self._sync_cls_widgets()

    def _refresh_class_counts(self):
        self._refresh_class_list()

    def _on_class_clicked(self, item, _col=0):
        cid = item.data(0, Qt.UserRole)
        self.canvas.set_active_class(cid)
        if self.mode == MODE_CLS:
            self.assign_class(cid)
        elif self.mode == MODE_DET and self.canvas.selected_box is not None:
            self.canvas.set_selected_box_class(cid)
        self.canvas.setFocus()

    def _on_class_item_changed(self, item, _col=0):
        if self._loading:
            return
        visible = set()
        for it in self._class_items():
            if it.checkState(0) == Qt.Checked:
                visible.add(it.data(0, Qt.UserRole))
        all_ids = {c.id for c in self.store.categories}
        self._visible_ids = None if visible == all_ids else visible
        self.canvas.set_visible_classes(self._visible_ids)

    def _set_all_visible(self, visible: bool):
        self._visible_ids = None if visible else set()
        self._refresh_class_list()

    def _hotkey_class(self, number: int):
        idx = 9 if number == 0 else number - 1
        items = self._class_items()
        if idx >= len(items):
            return
        item = items[idx]
        self.class_list.setCurrentItem(item)
        self._on_class_clicked(item)

    def add_class(self):
        dlg = CategoryDialog(self, None, [c.name for c in self.store.categories],
                             suggested_color=DEFAULT_COLORS[len(self.store.categories) % len(DEFAULT_COLORS)])
        if exec_(dlg):
            v = dlg.result_values()
            cat = self.store.add_category(v["name"], v["color"])
            cat.opacity = v["opacity"]
            cat.is_using = v["is_using"]
            self._visible_ids = None if self._visible_ids is None else self._visible_ids | {cat.id}
            self._refresh_class_list()
            self.canvas.set_active_class(cat.id)
            for it in self._class_items():
                if it.data(0, Qt.UserRole) == cat.id:
                    self.class_list.setCurrentItem(it)

    def edit_class(self):
        item = self.class_list.currentItem()
        if item is None:
            return
        cat = self.store.category_by_id(item.data(0, Qt.UserRole))
        if cat is None:
            return
        dlg = CategoryDialog(self, cat, [c.name for c in self.store.categories])
        if exec_(dlg):
            v = dlg.result_values()
            cat.name, cat.color, cat.opacity, cat.is_using = v["name"], v["color"], v["opacity"], v["is_using"]
            self.store.modified = True
            self._refresh_class_list()
            self.canvas.refresh()
            self._update_image_info()

    def remove_class(self):
        item = self.class_list.currentItem()
        if item is None:
            return
        cat = self.store.category_by_id(item.data(0, Qt.UserRole))
        if cat is None:
            return
        stats = self.store.stats()
        n = stats["per_class_annotations"].get(cat.id, 0) + stats["per_class_classification"].get(cat.id, 0)
        if not ask_yes_no(self, "Remove class",
                          f"Remove class '{cat.name}' and its {n} annotation(s)/label(s) from the whole folder?",
                          default_yes=False):
            return
        if self.doc is not None:
            self.doc.layers.pop(cat.id, None)
            self.doc.boxes = [b for b in self.doc.boxes if b.category_id != cat.id]
            self.doc.passthrough = [a for a in self.doc.passthrough if int(a.get("category_id", -1)) != cat.id]
            if self.doc.class_id == cat.id:
                self.doc.class_id = None
            self.doc.dirty = True
            self.doc._undo.clear()
            self.doc._redo.clear()
        self.store.remove_category(cat.id)
        if self._visible_ids is not None:
            self._visible_ids.discard(cat.id)
        self._refresh_class_list()
        self.canvas.refresh()
        self._refresh_file_list()
        self._update_image_info()

    def _change_box_class(self, idx: int):
        if self.doc is None or idx >= len(self.doc.boxes):
            return
        names = [c.name for c in self.store.categories]
        if not names:
            return
        cur = self.doc.boxes[idx].category_id
        cur_name = self._cat_name(cur)
        chosen, ok = QtWidgets.QInputDialog.getItem(self, "Box class", "Class:", names,
                                                    names.index(cur_name) if cur_name in names else 0, False)
        if ok:
            cat = self.store.category_by_name(chosen)
            if cat:
                self.canvas.selected_box = idx
                self.canvas.set_selected_box_class(cat.id)

    # ================================================================== classification
    def _sync_cls_widgets(self):
        self._loading = True
        self.cls_combo.clear()
        self.cls_combo.addItem("(unlabeled)", None)
        for c in self.store.categories:
            self.cls_combo.addItem(color_icon(c.color), c.name, c.id)
        if self.doc is not None:
            idx = self.cls_combo.findData(self.doc.class_id)
            self.cls_combo.setCurrentIndex(max(0, idx))
        self._loading = False

    def _on_cls_combo(self, _idx):
        if self._loading or self.doc is None:
            return
        cid = self.cls_combo.currentData()
        self.assign_class(cid)

    def assign_class(self, cid):
        if self.doc is None:
            return
        if self.doc.class_id == cid:
            return
        self.doc.snapshot_class()
        self.doc.class_id = cid
        self.doc.dirty = True
        self.canvas.refresh()
        self._sync_cls_widgets()
        self._on_doc_edited()
        self.statusMessage.emit(f"Image class: {self._cat_name(cid) if cid is not None else '(unlabeled)'}")

    # ================================================================== ROI
    def _sync_roi_widgets(self):
        if self.doc is None:
            return
        self._loading = True
        for sp, v in zip(self.roi_spins, self.doc.roi):
            sp.setValue(int(v))
        self._loading = False
        self._update_image_info()

    def _on_roi_spin(self, _v):
        if self._loading or self.doc is None:
            return
        roi = [sp.value() for sp in self.roi_spins]
        roi = self.canvas._clamp_roi(roi)
        if roi != self.doc.roi:
            self.doc.snapshot_roi()
            self.doc.roi = roi
            self.doc.dirty = True
            self.canvas.refresh()
            self._on_doc_edited()

    def reset_roi(self):
        if self.doc is None:
            return
        h, w = self.doc.image.shape[:2]
        self.doc.snapshot_roi()
        self.doc.roi = [0, 0, w, h]
        self.doc.dirty = True
        self._sync_roi_widgets()
        self.canvas.refresh()
        self._on_doc_edited()

    def apply_roi_to_all(self, same_size_only: bool):
        if self.doc is None:
            return
        roi = list(self.doc.roi)
        h, w = self.doc.image.shape[:2]
        targets = [r for r in self.store.images if r is not self.current_rec and
                   (not same_size_only or (r.width == w and r.height == h))]
        if not targets:
            info_box(self, "ROI", "No other images to apply the ROI to.")
            return
        if not ask_yes_no(self, "Apply ROI", f"Apply ROI {roi} to {len(targets)} image(s)?"):
            return
        for r in targets:
            x, y, rw, rh = roi
            rw = min(rw, r.width)
            rh = min(rh, r.height)
            x = max(0, min(x, r.width - rw))
            y = max(0, min(y, r.height - rh))
            self.store.set_roi(r, [x, y, rw, rh])
        self.doc.commit()
        self._refresh_file_list()
        self.statusMessage.emit(f"ROI applied to {len(targets)} images (not yet saved)")

    def clean_fragments(self):
        if self.doc is None or self.mode != MODE_SEG:
            info_box(self, "Clean fragments", "Open an image in Segmentation task first.")
            return
        n, ok = QtWidgets.QInputDialog.getInt(self, "Clean fragments",
                                              "Remove mask components smaller than (pixels):",
                                              int(self.settings.get("min_fragment_area", 4)), 1, 100000)
        if not ok:
            return
        self.settings.set("min_fragment_area", n)
        removed = self.doc.remove_small_components(n)
        self.canvas.refresh()
        self._on_doc_edited()
        self.statusMessage.emit(f"Removed {removed} fragment(s) smaller than {n}px (undo available)")

    # ================================================================== dataset tools
    def split_dataset(self):
        if not self.store.image_dir:
            info_box(self, "Split", "Open a folder first.")
            return
        if self.doc is not None:
            self.doc.commit()
        ratio, ok = QtWidgets.QInputDialog.getDouble(self, "Train / validation split",
                                                     "Validation ratio (0.1 - 0.5):", 0.2, 0.01, 0.9, 2)
        if not ok:
            return
        from ..core.dataset_tools import split_store
        try:
            tr, va, ntr, nva = split_store(self.store, ratio)
        except Exception as ex:
            error_box(self, "Split", str(ex))
            return
        info_box(self, "Split done",
                 f"Written:\n{tr}  ({ntr} images)\n{va}  ({nva} images)\n\nIn the Training tab add this folder "
                 f"twice: once with {os.path.basename(tr)} as training dataset and once with "
                 f"{os.path.basename(va)} as validation dataset.")

    def export_class_folders(self):
        if not self.store.image_dir:
            info_box(self, "Export", "Open a folder first.")
            return
        if self.doc is not None:
            self.doc.commit()
        n = sum(1 for r in self.store.images if r.class_id is not None and r.path)
        if n == 0:
            info_box(self, "Export", "No images have an image-level class label (Classification task).")
            return
        target = QtWidgets.QFileDialog.getExistingDirectory(self, "Target folder for class sub-folders")
        if not target:
            return
        crop = ask_yes_no(self, "Export", "Crop the images to their ROI while exporting?", default_yes=False)
        from ..core.dataset_tools import export_class_folders
        try:
            QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
            counts = export_class_folders(self.store, target, crop_roi=crop)
        except Exception as ex:
            QtWidgets.QApplication.restoreOverrideCursor()
            error_box(self, "Export", str(ex))
            return
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        info_box(self, "Export done", "\n".join(f"{k}: {v} images" for k, v in counts.items()) + f"\n\n-> {target}")

    def reset_all_rois(self):
        if not self.store.images:
            return
        if not ask_yes_no(self, "ROI", f"Reset the ROI of all {len(self.store.images)} images to the full image?",
                          default_yes=False):
            return
        for r in self.store.images:
            self.store.set_roi(r, [0, 0, r.width, r.height])
        if self.doc is not None:
            h, w = self.doc.image.shape[:2]
            self.doc.roi = [0, 0, w, h]
            self._sync_roi_widgets()
            self.canvas.refresh()
        self._refresh_file_list()

    # ================================================================== statistics
    def show_statistics(self):
        if self.doc is not None:
            self.doc.commit()
        s = self.store.stats()
        lines = [f"<b>Folder:</b> {self.store.image_dir}",
                 f"<b>Images:</b> {s['images']} &nbsp; <b>labeled:</b> {s['labeled_images']} &nbsp; "
                 f"<b>annotations:</b> {s['annotations']}", "<table border=1 cellpadding=3>"
                 "<tr><th>Class</th><th>Annotations</th><th>Images</th><th>Image labels</th><th>Active</th></tr>"]
        for c in self.store.categories:
            lines.append(f"<tr><td>{c.name}</td><td align=right>{s['per_class_annotations'].get(c.id, 0)}</td>"
                         f"<td align=right>{s['per_class_images'].get(c.id, 0)}</td>"
                         f"<td align=right>{s['per_class_classification'].get(c.id, 0)}</td>"
                         f"<td>{'yes' if c.is_using else 'no'}</td></tr>")
        lines.append("</table>")
        info_box(self, "Dataset statistics", "<br>".join(lines))

    # ================================================================== external API
    def current_folder(self) -> str | None:
        return self.store.image_dir

    def current_json(self) -> str | None:
        return self.store.json_path
