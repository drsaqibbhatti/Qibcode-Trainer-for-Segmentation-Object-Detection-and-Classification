"""Interactive labeling canvas (QGraphicsView) with mask / box / ROI tools."""
from __future__ import annotations

import math

import numpy as np

from .qt import (QtCore, QtGui, QtWidgets, Qt, Signal, QRectF, QPointF, QColor, QImage, QPixmap,
                 QPainter, QPen, QBrush, QPolygonF, QCursor)
from ..core.annotations import hex_to_rgb
from .document import ImageDocument, BoxItem, MODE_SEG, MODE_DET, MODE_CLS

TOOL_SELECT = "select"
TOOL_PAN = "pan"
TOOL_BRUSH = "brush"
TOOL_ERASER = "eraser"
TOOL_POLYGON = "polygon"
TOOL_RECT = "rect"
TOOL_BBOX = "bbox"
TOOL_ROI = "roi"

HANDLE_PX = 9  # handle size in screen pixels

# handle ids: 0 tl, 1 tm, 2 tr, 3 ml, 4 mr, 5 bl, 6 bm, 7 br
_HANDLE_POS = [(0, 0), (0.5, 0), (1, 0), (0, 0.5), (1, 0.5), (0, 1), (0.5, 1), (1, 1)]
_HANDLE_CURSORS = [Qt.SizeFDiagCursor, Qt.SizeVerCursor, Qt.SizeBDiagCursor, Qt.SizeHorCursor,
                   Qt.SizeHorCursor, Qt.SizeBDiagCursor, Qt.SizeVerCursor, Qt.SizeFDiagCursor]


class _OverlayItem(QtWidgets.QGraphicsItem):
    """Paints the mask overlay QImage shared with a numpy buffer."""

    def __init__(self):
        super().__init__()
        self._qimage = None
        self._rect = QRectF()
        self.setZValue(1)

    def set_image(self, qimage, w, h):
        self.prepareGeometryChange()
        self._qimage = qimage
        self._rect = QRectF(0, 0, w, h)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        if self._qimage is not None:
            painter.drawImage(QPointF(0, 0), self._qimage)


class _ShapesItem(QtWidgets.QGraphicsItem):
    """Paints boxes, ROI, selection handles and in-progress shapes."""

    def __init__(self, canvas: "LabelCanvas"):
        super().__init__()
        self.canvas = canvas
        self._rect = QRectF()
        self.setZValue(2)

    def set_size(self, w, h):
        self.prepareGeometryChange()
        self._rect = QRectF(-10, -10, w + 20, h + 20)

    def boundingRect(self):
        return self._rect

    def paint(self, painter, option, widget=None):
        self.canvas._paint_shapes(painter)


class LabelCanvas(QtWidgets.QGraphicsView):
    statusMessage = Signal(str)
    documentEdited = Signal()          # after any edit (for undo state / counts)
    selectionChanged = Signal()
    roiChanged = Signal()
    zoomChanged = Signal(float)
    boxClassRequested = Signal(int)    # box index double clicked -> ask class

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.setViewportUpdateMode(QtWidgets.QGraphicsView.FullViewportUpdate)
        self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
        self.setMouseTracking(True)
        self.setBackgroundBrush(QBrush(QColor(38, 38, 42)))
        self.setFocusPolicy(Qt.StrongFocus)

        self._img_item = QtWidgets.QGraphicsPixmapItem()
        self._img_item.setZValue(0)
        self._overlay_item = _OverlayItem()
        self._shapes_item = _ShapesItem(self)
        self._scene.addItem(self._img_item)
        self._scene.addItem(self._overlay_item)
        self._scene.addItem(self._shapes_item)

        self.doc: ImageDocument | None = None
        self.categories = []            # list[Category] in draw order
        self._cat_rgb: dict[int, tuple] = {}
        self.visible_classes: set[int] | None = None
        self.tool = TOOL_SELECT
        self.active_class: int | None = None
        self.brush_size = 12
        self.mask_opacity = 0.45
        self.show_masks = True
        self.show_boxes = True
        self.show_roi = True
        self.show_labels = True
        self.roi_size_locked = False
        self.erase_all_classes = False

        self._ov: np.ndarray | None = None
        self._ov_qimage = None
        self._mouse_scene = QPointF(0, 0)
        self._mouse_in_view = False
        self._panning = False
        self._pan_last = None
        self._space_down = False

        # interaction state
        self._drawing = False
        self._last_pt = None
        self._poly_pts: list[tuple[float, float]] = []
        self._rubber_start = None
        self._rubber_rect = None
        self.selected_box: int | None = None
        self.selected_comp: tuple[int, np.ndarray] | None = None
        self._drag_mode = None      # "move" | "resize" | "new"
        self._drag_handle = None
        self._drag_start = None
        self._drag_orig = None
        self._drag_target = None    # "box" | "roi"

    # ------------------------------------------------------------------ document
    def set_categories(self, categories) -> None:
        self.categories = list(categories)
        self._cat_rgb = {c.id: hex_to_rgb(c.color) for c in self.categories}
        self.recompose()
        self._shapes_item.update()

    def set_document(self, doc: ImageDocument | None) -> None:
        self.doc = doc
        self.selected_box = None
        self.selected_comp = None
        self._poly_pts = []
        self._rubber_rect = None
        self._drawing = False
        if doc is None:
            self._img_item.setPixmap(QPixmap())
            self._ov = None
            self._overlay_item.set_image(None, 0, 0)
            self._shapes_item.set_size(0, 0)
            self._scene.setSceneRect(QRectF(0, 0, 1, 1))
            self.selectionChanged.emit()
            return
        h, w = doc.image.shape[:2]
        rgb = np.ascontiguousarray(doc.image[:, :, ::-1])
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self._img_item.setPixmap(QPixmap.fromImage(qimg))
        self._ov = np.zeros((h, w, 4), dtype=np.uint8)
        self._ov_qimage = QImage(self._ov.data, w, h, 4 * w, QImage.Format_ARGB32)
        self._overlay_item.set_image(self._ov_qimage, w, h)
        self._shapes_item.set_size(w, h)
        self._scene.setSceneRect(QRectF(-w * 0.5, -h * 0.5, w * 2, h * 2))
        self.recompose()
        self._shapes_item.update()
        self.selectionChanged.emit()

    def fit_to_view(self) -> None:
        if self.doc is None:
            return
        h, w = self.doc.image.shape[:2]
        self.fitInView(QRectF(0, 0, w, h), Qt.KeepAspectRatio)
        self.zoomChanged.emit(self.zoom())

    def zoom(self) -> float:
        return float(self.transform().m11())

    def set_zoom(self, scale: float, anchor_center: bool = True) -> None:
        scale = max(0.02, min(64.0, scale))
        cur = self.zoom()
        if cur <= 0:
            return
        if anchor_center:
            self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.scale(scale / cur, scale / cur)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.zoomChanged.emit(self.zoom())

    # ------------------------------------------------------------------ settings
    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self._poly_pts = []
        self._rubber_rect = None
        self._update_cursor()
        self._shapes_item.update()

    def set_active_class(self, cid: int | None) -> None:
        self.active_class = cid
        self._shapes_item.update()

    def set_brush_size(self, size: int) -> None:
        self.brush_size = max(1, int(size))
        self._shapes_item.update()

    def set_mask_opacity(self, opacity: float) -> None:
        self.mask_opacity = max(0.0, min(1.0, float(opacity)))
        self.recompose()

    def set_visible_classes(self, ids: set[int] | None) -> None:
        self.visible_classes = set(ids) if ids is not None else None
        self.recompose()
        self._shapes_item.update()

    def set_show(self, masks=None, boxes=None, roi=None, labels=None) -> None:
        if masks is not None:
            self.show_masks = masks
        if boxes is not None:
            self.show_boxes = boxes
        if roi is not None:
            self.show_roi = roi
        if labels is not None:
            self.show_labels = labels
        self.recompose()
        self._shapes_item.update()

    def _is_visible(self, cid: int) -> bool:
        return self.visible_classes is None or cid in self.visible_classes

    # ------------------------------------------------------------------ overlay
    def recompose(self, rect=None) -> None:
        """Recompose the mask overlay (whole image or a (x0,y0,x1,y1) region)."""
        if self.doc is None or self._ov is None:
            return
        h, w = self._ov.shape[:2]
        if rect is None:
            x0, y0, x1, y1 = 0, 0, w, h
        else:
            x0, y0, x1, y1 = [int(v) for v in rect]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 <= x0 or y1 <= y0:
                return
        sub = self._ov[y0:y1, x0:x1]
        sub[:] = 0
        if self.show_masks:
            alpha = int(round(self.mask_opacity * 255))
            order = [c.id for c in self.categories] + [cid for cid in self.doc.layers if cid not in self._cat_rgb]
            for cid in order:
                layer = self.doc.layers.get(cid)
                if layer is None or not self._is_visible(cid):
                    continue
                m = layer[y0:y1, x0:x1] > 0
                if not m.any():
                    continue
                r, g, b = self._cat_rgb.get(cid, (255, 0, 0))
                sub[m] = (b, g, r, alpha)
            if self.selected_comp is not None:
                cid, comp = self.selected_comp
                m = comp[y0:y1, x0:x1] > 0
                if m.any():
                    r, g, b = self._cat_rgb.get(cid, (255, 0, 0))
                    sub[m] = (min(255, b + 90), min(255, g + 90), min(255, r + 90), min(255, alpha + 90))
        self._overlay_item.update(QRectF(x0, y0, x1 - x0, y1 - y0))

    # ------------------------------------------------------------------ painting shapes
    def _px(self) -> float:
        """scene units per screen pixel"""
        z = self.zoom()
        return 1.0 / z if z > 0 else 1.0

    def _paint_shapes(self, painter: QPainter) -> None:
        doc = self.doc
        if doc is None:
            return
        px = self._px()
        font = painter.font()
        font.setPointSizeF(max(7.0, 9.0))
        painter.setFont(font)

        # boxes
        if self.show_boxes:
            for i, b in enumerate(doc.boxes):
                if not self._is_visible(b.category_id):
                    continue
                r, g, bb = self._cat_rgb.get(b.category_id, (255, 0, 0))
                color = QColor(r, g, bb)
                selected = (i == self.selected_box)
                pen = QPen(color, 3 if selected else 1.5)
                pen.setCosmetic(True)
                if doc.mode == MODE_SEG and b.source is not None:
                    pen.setStyle(Qt.DashLine)
                painter.setPen(pen)
                painter.setBrush(QBrush(QColor(r, g, bb, 40 if selected else 18)))
                painter.drawRect(QRectF(b.x, b.y, b.w, b.h))
                if self.show_labels:
                    self._draw_label(painter, b.x, b.y, self._cat_name(b.category_id), color, px)
                if selected and doc.mode == MODE_DET and self.tool == TOOL_SELECT:
                    self._draw_handles(painter, QRectF(b.x, b.y, b.w, b.h), color, px)

        # ROI
        if self.show_roi and doc.roi:
            x, y, w, h = doc.roi
            full = (x == 0 and y == 0 and w == doc.image.shape[1] and h == doc.image.shape[0])
            pen = QPen(QColor(255, 220, 0), 2 if self.tool == TOOL_ROI else 1.2)
            pen.setCosmetic(True)
            pen.setStyle(Qt.DashLine if full else Qt.SolidLine)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(QRectF(x, y, w, h))
            if self.tool == TOOL_ROI:
                painter.setBrush(QBrush(QColor(255, 220, 0, 25)))
                painter.drawRect(QRectF(x, y, w, h))
                self._draw_handles(painter, QRectF(x, y, w, h), QColor(255, 220, 0), px, filled=not self.roi_size_locked)
                self._draw_label(painter, x, y + h, f"ROI {x},{y} {w}x{h}", QColor(255, 220, 0), px, below=True)

        # in-progress polygon
        if self._poly_pts:
            color = self._active_color()
            pen = QPen(color, 1.5)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 60)))
            pts = [QPointF(x, y) for x, y in self._poly_pts]
            if self._mouse_in_view:
                pts.append(self._mouse_scene)
            painter.drawPolygon(QPolygonF(pts))
            painter.setBrush(QBrush(color))
            for p in pts[:-1] if self._mouse_in_view else pts:
                painter.drawEllipse(p, 3 * px, 3 * px)

        # rubber band rect (rect fill / bbox / roi creation)
        if self._rubber_rect is not None:
            color = QColor(255, 220, 0) if self.tool == TOOL_ROI else self._active_color()
            pen = QPen(color, 1.5, Qt.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 50)))
            painter.drawRect(self._rubber_rect)

        # brush cursor
        if self.tool in (TOOL_BRUSH, TOOL_ERASER) and self._mouse_in_view:
            color = QColor(255, 255, 255) if self.tool == TOOL_ERASER else self._active_color()
            pen = QPen(color, 1)
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            r = self.brush_size
            painter.drawEllipse(self._mouse_scene, r, r)
            pen2 = QPen(QColor(0, 0, 0, 160), 1)
            pen2.setCosmetic(True)
            painter.setPen(pen2)
            painter.drawEllipse(self._mouse_scene, r + px, r + px)

        # classification badge
        if doc.mode == MODE_CLS and self.show_labels:
            name = self._cat_name(doc.class_id) if doc.class_id is not None else "(unlabeled)"
            r, g, b = self._cat_rgb.get(doc.class_id, (200, 200, 200))
            self._draw_label(painter, 0, 0, f"Class: {name}", QColor(r, g, b), px, below=True, big=True)

    def _active_color(self) -> QColor:
        r, g, b = self._cat_rgb.get(self.active_class, (0, 255, 0))
        return QColor(r, g, b)

    def _cat_name(self, cid) -> str:
        for c in self.categories:
            if c.id == cid:
                return c.name
        return f"id {cid}"

    def _draw_label(self, painter, x, y, text, color, px, below=False, big=False):
        painter.save()
        painter.resetTransform()
        vp = self.mapFromScene(QPointF(x, y))
        font = painter.font()
        font.setPointSizeF(11.0 if big else 8.5)
        font.setBold(True)
        painter.setFont(font)
        fm = QtGui.QFontMetrics(font)
        tw = fm.horizontalAdvance(text) + 6
        th = fm.height() + 2
        ty = vp.y() + 1 if below else vp.y() - th
        rect = QRectF(vp.x(), ty, tw, th)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(color.red(), color.green(), color.blue(), 200)))
        painter.drawRect(rect)
        lum = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
        painter.setPen(QColor(0, 0, 0) if lum > 140 else QColor(255, 255, 255))
        painter.drawText(rect, Qt.AlignCenter, text)
        painter.restore()

    def _draw_handles(self, painter, rect: QRectF, color: QColor, px: float, filled: bool = True):
        s = HANDLE_PX * px
        painter.setPen(QPen(QColor(0, 0, 0), 1 * px))
        painter.setBrush(QBrush(color if filled else QColor(90, 90, 90)))
        for fx, fy in _HANDLE_POS:
            cx = rect.x() + fx * rect.width()
            cy = rect.y() + fy * rect.height()
            painter.drawRect(QRectF(cx - s / 2, cy - s / 2, s, s))

    # ------------------------------------------------------------------ helpers
    def _scene_pos(self, event) -> QPointF:
        pos = event.position().toPoint() if hasattr(event, "position") else event.pos()
        return self.mapToScene(pos)

    def _handle_at(self, rect, pos: QPointF) -> int | None:
        s = HANDLE_PX * self._px()
        x, y, w, h = rect
        for i, (fx, fy) in enumerate(_HANDLE_POS):
            cx, cy = x + fx * w, y + fy * h
            if abs(pos.x() - cx) <= s and abs(pos.y() - cy) <= s:
                return i
        return None

    def _update_cursor(self):
        if self.tool == TOOL_PAN or self._space_down:
            self.viewport().setCursor(Qt.OpenHandCursor)
        elif self.tool in (TOOL_BRUSH, TOOL_ERASER):
            self.viewport().setCursor(Qt.BlankCursor if self._mouse_in_view else Qt.ArrowCursor)
        elif self.tool in (TOOL_POLYGON, TOOL_RECT, TOOL_BBOX, TOOL_ROI):
            self.viewport().setCursor(Qt.CrossCursor)
        else:
            self.viewport().setCursor(Qt.ArrowCursor)

    def _clamp(self, p: QPointF) -> QPointF:
        if self.doc is None:
            return p
        h, w = self.doc.image.shape[:2]
        return QPointF(min(max(p.x(), 0.0), float(w)), min(max(p.y(), 0.0), float(h)))

    @staticmethod
    def _rect_from_points(a: QPointF, b: QPointF) -> QRectF:
        x0, x1 = sorted([a.x(), b.x()])
        y0, y1 = sorted([a.y(), b.y()])
        return QRectF(x0, y0, x1 - x0, y1 - y0)

    def _edited(self, rect=None):
        self.recompose(rect)
        self._shapes_item.update()
        self.documentEdited.emit()

    # ------------------------------------------------------------------ events
    def wheelEvent(self, event):
        if self.doc is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if event.modifiers() & Qt.ControlModifier and self.tool in (TOOL_BRUSH, TOOL_ERASER):
            self.set_brush_size(self.brush_size + (1 if delta > 0 else -1) * max(1, self.brush_size // 8))
            self.statusMessage.emit(f"Brush size: {self.brush_size}px")
            return
        factor = 1.15 if delta > 0 else 1 / 1.15
        new = self.zoom() * factor
        if 0.02 <= new <= 64:
            self.scale(factor, factor)
            self.zoomChanged.emit(self.zoom())

    def enterEvent(self, event):
        self._mouse_in_view = True
        self._update_cursor()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._mouse_in_view = False
        self._update_cursor()
        self._shapes_item.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event):
        key = event.key()
        if key == Qt.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            self._update_cursor()
            return
        if key == Qt.Key_Escape:
            self._poly_pts = []
            self._rubber_rect = None
            self.selected_box = None
            self.selected_comp = None
            self.recompose()
            self._shapes_item.update()
            self.selectionChanged.emit()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter) and self.tool == TOOL_POLYGON and self._poly_pts:
            self._finish_polygon(erase=bool(event.modifiers() & Qt.ControlModifier))
            return
        if key == Qt.Key_Backspace and self.tool == TOOL_POLYGON and self._poly_pts:
            self._poly_pts.pop()
            self._shapes_item.update()
            return
        if key in (Qt.Key_Delete,):
            self.delete_selection()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event):
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            self._update_cursor()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event):
        if self.doc is None:
            return
        pos = self._scene_pos(event)
        btn = event.button()
        if btn == Qt.MiddleButton or (btn == Qt.LeftButton and (self._space_down or self.tool == TOOL_PAN)):
            self._panning = True
            self._pan_last = (event.position().toPoint() if hasattr(event, "position") else event.pos())
            self.viewport().setCursor(Qt.ClosedHandCursor)
            return
        if btn not in (Qt.LeftButton, Qt.RightButton):
            return
        doc = self.doc
        mode = doc.mode
        tool = self.tool

        if tool in (TOOL_BRUSH, TOOL_ERASER) and mode == MODE_SEG:
            if self.active_class is None:
                self.statusMessage.emit("Select a class first (class panel on the right)")
                return
            erase = (tool == TOOL_ERASER) or (btn == Qt.RightButton)
            doc.snapshot_layer(self.active_class)
            if erase and self.erase_all_classes:
                for cid in list(doc.layers.keys()):
                    if cid != self.active_class:
                        doc.snapshot_layer(cid)
            self._drawing = True
            self._erase_stroke = erase
            self._last_pt = (pos.x(), pos.y())
            rect = doc.paint_stroke(self.active_class, self._last_pt, self._last_pt, self.brush_size,
                                    erase=erase, erase_all_classes=self.erase_all_classes)
            self._edited(rect)
            return

        if tool == TOOL_POLYGON and mode == MODE_SEG:
            if btn == Qt.RightButton:
                if self._poly_pts:
                    self._poly_pts.pop()
                    self._shapes_item.update()
                return
            if self.active_class is None:
                self.statusMessage.emit("Select a class first")
                return
            p = self._clamp(pos)
            if self._poly_pts and len(self._poly_pts) >= 3:
                fx, fy = self._poly_pts[0]
                if math.hypot(p.x() - fx, p.y() - fy) <= 6 * self._px():
                    self._finish_polygon(erase=bool(event.modifiers() & Qt.ControlModifier))
                    return
            self._poly_pts.append((p.x(), p.y()))
            self._shapes_item.update()
            return

        if tool in (TOOL_RECT, TOOL_BBOX) or (tool == TOOL_ROI):
            if btn != Qt.LeftButton:
                return
            if tool == TOOL_ROI:
                if self._start_roi_drag(pos):
                    return
            elif tool == TOOL_RECT and mode != MODE_SEG:
                return
            elif tool == TOOL_BBOX and mode != MODE_DET:
                self.statusMessage.emit("Switch to Detection mode to draw boxes")
                return
            if tool in (TOOL_RECT, TOOL_BBOX) and self.active_class is None:
                self.statusMessage.emit("Select a class first")
                return
            self._rubber_start = self._clamp(pos)
            self._rubber_rect = QRectF(self._rubber_start, self._rubber_start)
            self._shapes_item.update()
            return

        if tool == TOOL_SELECT:
            if btn != Qt.LeftButton:
                return
            if mode == MODE_DET:
                if self.selected_box is not None and self.selected_box < len(doc.boxes):
                    b = doc.boxes[self.selected_box]
                    hid = self._handle_at(b.rect(), pos)
                    if hid is not None:
                        doc.snapshot_boxes()
                        self._drag_mode, self._drag_handle, self._drag_target = "resize", hid, "box"
                        self._drag_start, self._drag_orig = pos, b.rect()
                        return
                idx = doc.box_at(pos.x(), pos.y(), margin=2 * self._px())
                self.selected_box = idx
                self.selectionChanged.emit()
                self._shapes_item.update()
                if idx is not None:
                    doc.snapshot_boxes()
                    self._drag_mode, self._drag_target = "move", "box"
                    self._drag_start, self._drag_orig = pos, doc.boxes[idx].rect()
                return
            if mode == MODE_SEG:
                hit = doc.component_at(pos.x(), pos.y(), self.visible_classes)
                self.selected_comp = hit
                self.recompose()
                self.selectionChanged.emit()
                if hit is not None:
                    area = int(hit[1].sum())
                    self.statusMessage.emit(f"Selected {self._cat_name(hit[0])} instance, area {area}px - press Delete to erase")
                return

    def mouseMoveEvent(self, event):
        pos = self._scene_pos(event)
        self._mouse_scene = pos
        if self._panning and self._pan_last is not None:
            cur = event.position().toPoint() if hasattr(event, "position") else event.pos()
            d = cur - self._pan_last
            self._pan_last = cur
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - d.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - d.y())
            return
        doc = self.doc
        if doc is None:
            return
        if self._drawing and self._last_pt is not None:
            p = (pos.x(), pos.y())
            rect = doc.paint_stroke(self.active_class, self._last_pt, p, self.brush_size,
                                    erase=self._erase_stroke, erase_all_classes=self.erase_all_classes)
            self._last_pt = p
            self.recompose(rect)
            self._shapes_item.update()
        elif self._rubber_rect is not None and self._rubber_start is not None:
            self._rubber_rect = self._rect_from_points(self._rubber_start, self._clamp(pos))
            self._shapes_item.update()
        elif self._drag_mode is not None:
            self._apply_drag(pos, event.modifiers())
        else:
            self._update_hover_cursor(pos)
            if self.tool in (TOOL_BRUSH, TOOL_ERASER) or self._poly_pts:
                self._shapes_item.update()
        self._emit_status(pos)

    def mouseReleaseEvent(self, event):
        if self._panning:
            self._panning = False
            self._update_cursor()
            return
        doc = self.doc
        if doc is None:
            return
        pos = self._scene_pos(event)
        if self._drawing:
            self._drawing = False
            self._last_pt = None
            self.documentEdited.emit()
            return
        if self._rubber_rect is not None:
            r = self._rubber_rect
            self._rubber_rect = None
            self._rubber_start = None
            if r.width() >= 1 and r.height() >= 1:
                rect = [int(round(r.x())), int(round(r.y())), int(round(r.width())), int(round(r.height()))]
                if self.tool == TOOL_RECT:
                    doc.snapshot_layer(self.active_class)
                    doc.fill_rect(self.active_class, rect, erase=bool(event.modifiers() & Qt.ControlModifier))
                    self._edited((rect[0] - 1, rect[1] - 1, rect[0] + rect[2] + 1, rect[1] + rect[3] + 1))
                elif self.tool == TOOL_BBOX:
                    doc.snapshot_boxes()
                    b = doc.add_box(self.active_class, rect)
                    if b is not None:
                        self.selected_box = len(doc.boxes) - 1
                        self.selectionChanged.emit()
                    self._edited()
                elif self.tool == TOOL_ROI:
                    doc.snapshot_roi()
                    doc.roi = rect
                    doc.dirty = True
                    self.roiChanged.emit()
                    self._edited()
            else:
                self._shapes_item.update()
            return
        if self._drag_mode is not None:
            self._drag_mode = None
            self._drag_handle = None
            if self._drag_target == "box" and self.selected_box is not None and self.selected_box < len(doc.boxes):
                b = doc.boxes[self.selected_box]
                if b.rect() != self._drag_orig:
                    b.changed = True
                    doc.dirty = True
                else:
                    # nothing moved: drop the snapshot
                    if doc._undo and doc._undo[-1][0] == "boxes":
                        doc._undo.pop()
                self.documentEdited.emit()
            elif self._drag_target == "roi":
                if doc.roi != self._drag_orig:
                    doc.dirty = True
                    self.roiChanged.emit()
                elif doc._undo and doc._undo[-1][0] == "roi":
                    doc._undo.pop()
                self.documentEdited.emit()
            self._drag_target = None
            self._shapes_item.update()

    def mouseDoubleClickEvent(self, event):
        if self.doc is None:
            return
        pos = self._scene_pos(event)
        if self.tool == TOOL_POLYGON and self._poly_pts:
            self._finish_polygon(erase=bool(event.modifiers() & Qt.ControlModifier))
            return
        if self.tool == TOOL_SELECT and self.doc.mode == MODE_DET:
            idx = self.doc.box_at(pos.x(), pos.y(), margin=2 * self._px())
            if idx is not None:
                self.selected_box = idx
                self.boxClassRequested.emit(idx)
                return
        super().mouseDoubleClickEvent(event)

    # ------------------------------------------------------------------ interaction helpers
    def _finish_polygon(self, erase: bool = False):
        doc = self.doc
        pts = self._poly_pts
        self._poly_pts = []
        if doc is None or len(pts) < 3 or self.active_class is None:
            self._shapes_item.update()
            return
        doc.snapshot_layer(self.active_class)
        doc.fill_polygon(self.active_class, pts, erase=erase)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self._edited((int(min(xs)) - 1, int(min(ys)) - 1, int(max(xs)) + 2, int(max(ys)) + 2))

    def _start_roi_drag(self, pos: QPointF) -> bool:
        doc = self.doc
        x, y, w, h = doc.roi
        H, W = doc.image.shape[:2]
        hid = self._handle_at(doc.roi, pos)
        if hid is not None and not self.roi_size_locked:
            doc.snapshot_roi()
            self._drag_mode, self._drag_handle, self._drag_target = "resize", hid, "roi"
            self._drag_start, self._drag_orig = pos, list(doc.roi)
            return True
        if (x, y, w, h) == (0, 0, W, H) and not self.roi_size_locked:
            return False  # full-image ROI: dragging draws a new one
        if x <= pos.x() <= x + w and y <= pos.y() <= y + h:
            doc.snapshot_roi()
            self._drag_mode, self._drag_target = "move", "roi"
            self._drag_start, self._drag_orig = pos, list(doc.roi)
            return True
        if self.roi_size_locked:
            # click outside: re-center the locked-size ROI on the click
            doc.snapshot_roi()
            self._drag_mode, self._drag_target = "move", "roi"
            nx = int(round(pos.x() - w / 2))
            ny = int(round(pos.y() - h / 2))
            doc.roi = self._clamp_roi([nx, ny, w, h])
            self._drag_start, self._drag_orig = pos, list(doc.roi)
            self._shapes_item.update()
            return True
        return False

    def _clamp_roi(self, roi):
        H, W = self.doc.image.shape[:2]
        x, y, w, h = [int(v) for v in roi]
        w = max(1, min(w, W))
        h = max(1, min(h, H))
        x = max(0, min(x, W - w))
        y = max(0, min(y, H - h))
        return [x, y, w, h]

    def _apply_drag(self, pos: QPointF, modifiers):
        doc = self.doc
        dx = pos.x() - self._drag_start.x()
        dy = pos.y() - self._drag_start.y()
        ox, oy, ow, oh = self._drag_orig
        H, W = doc.image.shape[:2]
        if self._drag_mode == "move":
            nx, ny = int(round(ox + dx)), int(round(oy + dy))
            nx = max(0, min(nx, W - ow))
            ny = max(0, min(ny, H - oh))
            new = [nx, ny, ow, oh]
        else:
            fx, fy = _HANDLE_POS[self._drag_handle]
            x0, y0, x1, y1 = ox, oy, ox + ow, oy + oh
            if fx == 0:
                x0 = ox + dx
            elif fx == 1:
                x1 = ox + ow + dx
            if fy == 0:
                y0 = oy + dy
            elif fy == 1:
                y1 = oy + oh + dy
            x0, x1 = sorted([x0, x1])
            y0, y1 = sorted([y0, y1])
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(W, x1), min(H, y1)
            new = [int(round(x0)), int(round(y0)), max(1, int(round(x1 - x0))), max(1, int(round(y1 - y0)))]
        if self._drag_target == "box" and self.selected_box is not None and self.selected_box < len(doc.boxes):
            b = doc.boxes[self.selected_box]
            b.x, b.y, b.w, b.h = new
        elif self._drag_target == "roi":
            doc.roi = self._clamp_roi(new)
            self.roiChanged.emit()
        self._shapes_item.update()

    def _update_hover_cursor(self, pos: QPointF):
        doc = self.doc
        if self.tool == TOOL_SELECT and doc.mode == MODE_DET and self.selected_box is not None \
                and self.selected_box < len(doc.boxes):
            hid = self._handle_at(doc.boxes[self.selected_box].rect(), pos)
            if hid is not None:
                self.viewport().setCursor(_HANDLE_CURSORS[hid])
                return
            if doc.box_at(pos.x(), pos.y(), 2 * self._px()) is not None:
                self.viewport().setCursor(Qt.SizeAllCursor)
                return
        if self.tool == TOOL_ROI:
            hid = self._handle_at(doc.roi, pos)
            if hid is not None and not self.roi_size_locked:
                self.viewport().setCursor(_HANDLE_CURSORS[hid])
                return
            x, y, w, h = doc.roi
            if x <= pos.x() <= x + w and y <= pos.y() <= y + h:
                self.viewport().setCursor(Qt.SizeAllCursor)
                return
        self._update_cursor()

    def _emit_status(self, pos: QPointF):
        doc = self.doc
        if doc is None:
            return
        H, W = doc.image.shape[:2]
        x, y = int(pos.x()), int(pos.y())
        parts = [f"x={x}, y={y}"]
        if 0 <= x < W and 0 <= y < H:
            b, g, r = doc.image[y, x]
            parts.append(f"RGB=({r},{g},{b})")
            under = [self._cat_name(cid) for cid, layer in doc.layers.items() if layer[y, x] > 0]
            if under:
                parts.append("mask: " + ", ".join(under))
        parts.append(f"zoom {self.zoom() * 100:.0f}%")
        self.statusMessage.emit(" | ".join(parts))

    # ------------------------------------------------------------------ public editing API
    def delete_selection(self):
        doc = self.doc
        if doc is None:
            return
        if doc.mode == MODE_DET and self.selected_box is not None and self.selected_box < len(doc.boxes):
            doc.snapshot_boxes()
            doc.boxes.pop(self.selected_box)
            self.selected_box = None
            doc.dirty = True
            self.selectionChanged.emit()
            self._edited()
        elif doc.mode == MODE_SEG and self.selected_comp is not None:
            cid, comp = self.selected_comp
            doc.snapshot_layer(cid)
            doc.erase_component(cid, comp)
            self.selected_comp = None
            self.selectionChanged.emit()
            self._edited()

    def set_selected_box_class(self, cid: int):
        doc = self.doc
        if doc is None or self.selected_box is None or self.selected_box >= len(doc.boxes):
            return
        b = doc.boxes[self.selected_box]
        if b.category_id != cid:
            doc.snapshot_boxes()
            b.category_id = int(cid)
            b.changed = True
            doc.dirty = True
            self._edited()

    def clear_current_class_mask(self):
        doc = self.doc
        if doc is None or self.active_class is None or self.active_class not in doc.layers:
            return
        doc.snapshot_layer(self.active_class)
        doc.layers[self.active_class][:] = 0
        doc.dirty = True
        self._edited()

    def refresh(self):
        self.recompose()
        self._shapes_item.update()
