"""Editing state of the image currently shown in the Labeling tab."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..core.annotations import AnnotationStore, ImageRecord, clip_box

MODE_SEG = "segmentation"
MODE_DET = "detection"
MODE_CLS = "classification"
MODES = [MODE_SEG, MODE_DET, MODE_CLS]


def read_image_bgr(path: str) -> np.ndarray:
    """Unicode-safe image read -> uint8 BGR [H,W,3]."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Cannot decode image: {path}")
    if img.dtype == np.uint16:
        img = (img.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img.astype(np.float32), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(img)


@dataclass
class BoxItem:
    category_id: int
    x: int
    y: int
    w: int
    h: int
    source: dict | None = None   # original annotation dict if this box came from the file
    changed: bool = False

    def rect(self) -> list[int]:
        return [int(self.x), int(self.y), int(self.w), int(self.h)]

    def contains(self, px: float, py: float, margin: float = 0.0) -> bool:
        return (self.x - margin <= px <= self.x + self.w + margin and
                self.y - margin <= py <= self.y + self.h + margin)


@dataclass
class ImageDocument:
    store: AnnotationStore
    rec: ImageRecord
    mode: str
    image: np.ndarray                                  # BGR uint8
    layers: dict[int, np.ndarray] = field(default_factory=dict)   # seg masks per category id
    boxes: list[BoxItem] = field(default_factory=list)
    passthrough: list[dict] = field(default_factory=list)         # annotations not editable in this mode
    roi: list[int] = field(default_factory=list)
    class_id: int | None = None
    dirty: bool = False
    _undo: list = field(default_factory=list)
    _redo: list = field(default_factory=list)
    MAX_UNDO = 25

    # ------------------------------------------------------------------ build
    @classmethod
    def load(cls, store: AnnotationStore, rec: ImageRecord, mode: str) -> "ImageDocument":
        if rec.path is None or not os.path.isfile(rec.path):
            raise FileNotFoundError(rec.file_name)
        image = read_image_bgr(rec.path)
        h, w = image.shape[:2]
        if rec.width != w or rec.height != h:
            # keep the real size; annotations are rescaled on decode if needed
            rec.width, rec.height = int(w), int(h)
            rec.dirty = True
        doc = cls(store=store, rec=rec, mode=mode, image=image)
        doc.roi = list(rec.effective_roi())
        doc.class_id = rec.class_id
        doc._build_from_annotations()
        return doc

    def _build_from_annotations(self) -> None:
        self.layers = {}
        self.boxes = []
        self.passthrough = []
        h, w = self.image.shape[:2]
        if self.mode == MODE_SEG:
            mask_anns = [a for a in self.rec.annotations if a.get("shape_type") != "box"]
            self.passthrough = [a for a in self.rec.annotations if a.get("shape_type") == "box"]
            tmp_rec = ImageRecord(id=self.rec.id, file_name=self.rec.file_name, width=w, height=h,
                                  annotations=mask_anns)
            self.layers = self.store.decode_layers(tmp_rec)
            for a in self.passthrough:
                b = AnnotationStore.annotation_box(a)
                if b:
                    self.boxes.append(BoxItem(int(a["category_id"]), *b, source=a))
        elif self.mode == MODE_DET:
            for a in self.rec.annotations:
                b = AnnotationStore.annotation_box(a)
                if b is None:
                    self.passthrough.append(a)
                else:
                    self.boxes.append(BoxItem(int(a["category_id"]), *b, source=a))
        else:  # classification: everything read-only
            self.passthrough = list(self.rec.annotations)
            self.layers = self.store.decode_layers(self.rec)
            for a in self.rec.annotations:
                if a.get("shape_type") == "box":
                    b = AnnotationStore.annotation_box(a)
                    if b:
                        self.boxes.append(BoxItem(int(a["category_id"]), *b, source=a))

    # ------------------------------------------------------------------ commit
    def commit(self) -> bool:
        """Write the edited state back into the annotation store. Returns True if anything changed."""
        changed = False
        h, w = self.image.shape[:2]
        if self.mode == MODE_SEG:
            if self.dirty:
                mask_anns = [a for a in self.rec.annotations if a.get("shape_type") != "box"]
                new_anns = AnnotationStore.layers_to_annotations(self.layers, existing=mask_anns)
                self.store.set_annotations(self.rec, new_anns + list(self.passthrough))
                changed = True
        elif self.mode == MODE_DET:
            if self.dirty:
                new_anns = []
                for b in self.boxes:
                    if b.source is not None and not b.changed:
                        new_anns.append(b.source)
                    else:
                        base = dict(b.source) if b.source else None
                        if base is not None:
                            base.pop("id", None)
                        try:
                            new_anns.append(AnnotationStore.make_box_annotation(b.category_id, b.rect(), w, h, base))
                        except ValueError:
                            continue
                self.store.set_annotations(self.rec, new_anns + list(self.passthrough))
                changed = True
        if self.roi != self.rec.effective_roi():
            self.store.set_roi(self.rec, self.roi)
            changed = True
        if self.class_id != self.rec.class_id:
            self.store.set_class(self.rec, self.class_id)
            changed = True
        self.dirty = False
        return changed

    # ------------------------------------------------------------------ undo
    def _push(self, entry) -> None:
        self._undo.append(entry)
        if len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()

    def snapshot_layer(self, cid: int) -> None:
        layer = self.layers.get(cid)
        self._push(("layer", cid, None if layer is None else layer.copy()))

    def snapshot_boxes(self) -> None:
        self._push(("boxes", copy.deepcopy(self.boxes)))

    def snapshot_roi(self) -> None:
        self._push(("roi", list(self.roi)))

    def snapshot_class(self) -> None:
        self._push(("class", self.class_id))

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def _apply(self, entry):
        kind = entry[0]
        if kind == "layer":
            cid, old = entry[1], entry[2]
            cur = self.layers.get(cid)
            inverse = ("layer", cid, None if cur is None else cur.copy())
            if old is None:
                self.layers.pop(cid, None)
            else:
                self.layers[cid] = old
            return inverse
        if kind == "boxes":
            inverse = ("boxes", copy.deepcopy(self.boxes))
            self.boxes = entry[1]
            return inverse
        if kind == "roi":
            inverse = ("roi", list(self.roi))
            self.roi = list(entry[1])
            return inverse
        if kind == "class":
            inverse = ("class", self.class_id)
            self.class_id = entry[1]
            return inverse
        raise ValueError(kind)

    def undo(self) -> bool:
        if not self._undo:
            return False
        entry = self._undo.pop()
        self._redo.append(self._apply(entry))
        self.dirty = True
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        entry = self._redo.pop()
        self._undo.append(self._apply(entry))
        self.dirty = True
        return True

    # ------------------------------------------------------------------ mask editing
    def layer(self, cid: int, create: bool = True) -> np.ndarray | None:
        layer = self.layers.get(cid)
        if layer is None and create:
            h, w = self.image.shape[:2]
            layer = np.zeros((h, w), dtype=np.uint8)
            self.layers[cid] = layer
        return layer

    def paint_stroke(self, cid: int, p0, p1, radius: int, erase: bool = False,
                     erase_all_classes: bool = False) -> tuple[int, int, int, int]:
        """Paint a line segment with round caps. Returns dirty rect (x0, y0, x1, y1) exclusive."""
        h, w = self.image.shape[:2]
        value = 0 if erase else 1
        targets = list(self.layers.keys()) if (erase and erase_all_classes) else [cid]
        for t in targets:
            layer = self.layer(t, create=not erase)
            if layer is None:
                continue
            x0, y0 = int(round(p0[0])), int(round(p0[1]))
            x1, y1 = int(round(p1[0])), int(round(p1[1]))
            cv2.line(layer, (x0, y0), (x1, y1), value, thickness=max(1, int(radius * 2)), lineType=cv2.LINE_8)
            if radius <= 1:
                cv2.line(layer, (x0, y0), (x1, y1), value, thickness=1)
        self.dirty = True
        r = int(radius) + 2
        xa, xb = min(p0[0], p1[0]) - r, max(p0[0], p1[0]) + r
        ya, yb = min(p0[1], p1[1]) - r, max(p0[1], p1[1]) + r
        return (max(0, int(xa)), max(0, int(ya)), min(w, int(xb) + 1), min(h, int(yb) + 1))

    def fill_polygon(self, cid: int, points, erase: bool = False) -> None:
        pts = np.round(np.asarray(points, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
        if len(pts) < 3:
            return
        layer = self.layer(cid, create=not erase)
        if layer is None:
            return
        cv2.fillPoly(layer, [pts], 0 if erase else 1)
        self.dirty = True

    def fill_rect(self, cid: int, rect, erase: bool = False) -> None:
        h, w = self.image.shape[:2]
        c = clip_box(rect, w, h)
        if c is None:
            return
        layer = self.layer(cid, create=not erase)
        if layer is None:
            return
        x, y, bw, bh = c
        layer[y:y + bh, x:x + bw] = 0 if erase else 1
        self.dirty = True

    def component_at(self, px: float, py: float, visible_only: set[int] | None = None) -> tuple[int, np.ndarray] | None:
        """(category_id, component mask) of the top-most mask component under the point."""
        h, w = self.image.shape[:2]
        x, y = int(px), int(py)
        if not (0 <= x < w and 0 <= y < h):
            return None
        for cid in reversed(list(self.layers.keys())):
            if visible_only is not None and cid not in visible_only:
                continue
            layer = self.layers[cid]
            if layer[y, x] > 0:
                n, labels = cv2.connectedComponents(layer, connectivity=8)
                comp = (labels == labels[y, x]).astype(np.uint8)
                return cid, comp
        return None

    def erase_component(self, cid: int, comp: np.ndarray) -> None:
        layer = self.layers.get(cid)
        if layer is None:
            return
        layer[comp > 0] = 0
        self.dirty = True

    # ------------------------------------------------------------------ boxes
    def add_box(self, cid: int, rect) -> BoxItem | None:
        h, w = self.image.shape[:2]
        c = clip_box(rect, w, h)
        if c is None:
            return None
        b = BoxItem(int(cid), *c, source=None, changed=True)
        self.boxes.append(b)
        self.dirty = True
        return b

    def box_at(self, px: float, py: float, margin: float = 2.0) -> int | None:
        best = None
        best_area = None
        for i, b in enumerate(self.boxes):
            if b.contains(px, py, margin):
                area = b.w * b.h
                if best is None or area < best_area:
                    best, best_area = i, area
        return best

    # ------------------------------------------------------------------ stats
    def annotation_summary(self) -> dict[int, int]:
        """Count of instances per category in the current editing state."""
        counts: dict[int, int] = {}
        if self.mode == MODE_SEG:
            for cid, layer in self.layers.items():
                if layer.any():
                    n = cv2.connectedComponents(layer, connectivity=8)[0] - 1
                    counts[cid] = counts.get(cid, 0) + n
            for b in self.boxes:
                counts[b.category_id] = counts.get(b.category_id, 0) + 1
        elif self.mode == MODE_DET:
            for b in self.boxes:
                counts[b.category_id] = counts.get(b.category_id, 0) + 1
            for a in self.passthrough:
                cid = int(a.get("category_id", -1))
                counts[cid] = counts.get(cid, 0) + 1
        else:
            for a in self.passthrough:
                cid = int(a.get("category_id", -1))
                counts[cid] = counts.get(cid, 0) + 1
        return counts

    def remove_small_components(self, min_area: int) -> int:
        """Erase mask components smaller than min_area pixels (all classes). Returns removed count."""
        removed = 0
        for cid, layer in list(self.layers.items()):
            if not layer.any():
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(layer, connectivity=8)
            small = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] < min_area]
            if small:
                self.snapshot_layer(cid)
                layer[np.isin(labels, small)] = 0
                removed += len(small)
                self.dirty = True
        return removed
