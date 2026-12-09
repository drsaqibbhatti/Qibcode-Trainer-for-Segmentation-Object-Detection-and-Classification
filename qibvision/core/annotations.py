"""Annotation store for the HVS / DeepInsight COCO-style JSON format.

File layout (identical to ``merged_annotationsV2.json`` produced by the VSMVVM
mask export, with two small, backward compatible tool extensions):

{
  "info": {"description": "...", "version": "1.0"},
  "categories": [
    {"z_index": 1, "is_using": true, "opacity": 0.3, "id": 1, "name": "MCH DUST", "color": "#DE09B6"}
  ],
  "images": [
    {"parameters": {"user": {}, "admin": {}}, "roi": [x, y, w, h], "id": 1,
     "width": 1232, "height": 1028, "file_name": "CAM0_....bmp",
     "class_id": 3                       <- tool extension: image-level classification label (optional)
    }
  ],
  "annotations": [
    {"id": 1, "image_id": 1, "category_id": 3,
     "segmentation": {"size": [H, W], "counts": "<compressed RLE>"},
     "bbox": [x, y, w, h], "area": 32, "iscrowd": 0,
     "shape_type": "box"                 <- tool extension: "box" for detection rectangles (optional)
    }
  ]
}

* every annotation is ONE connected instance (mask RLE + tight bbox + area)
* detection boxes are stored with bbox AND a rectangle RLE, exactly like the
  TATA XML -> DeepInsight converter does, so the same file can be used for
  segmentation and detection training.
* unknown keys are preserved on load/save.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from . import rle as rle_codec

IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
DEFAULT_ANNOTATION_FILENAME = "annotations.json"

DEFAULT_COLORS = [
    "#E6194B", "#3CB44B", "#FFE119", "#4363D8", "#F58231", "#911EB4",
    "#42D4F4", "#F032E6", "#BFEF45", "#FABED4", "#469990", "#DCBEFF",
    "#9A6324", "#FFFAC8", "#800000", "#AAFFC3", "#808000", "#FFD8B1",
    "#000075", "#A9A9A9",
]


# ----------------------------------------------------------------------------
# data classes
# ----------------------------------------------------------------------------
@dataclass
class Category:
    id: int
    name: str
    color: str = "#FF0000"
    is_using: bool = True
    opacity: float = 0.3
    z_index: int = 1
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Category":
        known = {"id", "name", "color", "is_using", "opacity", "z_index"}
        return cls(
            id=int(d["id"]),
            name=str(d.get("name", f"class_{d['id']}")),
            color=str(d.get("color", "#FF0000")),
            is_using=bool(d.get("is_using", True)),
            opacity=float(d.get("opacity", 0.3)),
            z_index=int(d.get("z_index", 1)),
            extra={k: v for k, v in d.items() if k not in known},
        )

    def to_dict(self) -> dict:
        d = {
            "z_index": self.z_index,
            "is_using": self.is_using,
            "opacity": self.opacity,
            "id": self.id,
            "name": self.name,
            "color": self.color,
        }
        d.update(self.extra)
        return d

    def rgb(self) -> tuple[int, int, int]:
        return hex_to_rgb(self.color)


@dataclass
class ImageRecord:
    id: int
    file_name: str
    width: int
    height: int
    roi: list[int] | None = None
    parameters: dict = field(default_factory=lambda: {"user": {}, "admin": {}})
    class_id: int | None = None
    extra: dict = field(default_factory=dict)
    annotations: list[dict] = field(default_factory=list)
    path: str | None = None  # absolute path on disk (None = missing)
    dirty: bool = False

    KNOWN_KEYS = {"id", "file_name", "width", "height", "roi", "parameters", "class_id"}

    @classmethod
    def from_dict(cls, d: dict) -> "ImageRecord":
        roi = d.get("roi")
        if isinstance(roi, (list, tuple)) and len(roi) >= 4:
            roi = [int(v) for v in roi[:4]]
        else:
            roi = None
        cid = d.get("class_id")
        return cls(
            id=int(d["id"]),
            file_name=str(d["file_name"]),
            width=int(d.get("width", 0) or 0),
            height=int(d.get("height", 0) or 0),
            roi=roi,
            parameters=d.get("parameters") if isinstance(d.get("parameters"), dict) else {"user": {}, "admin": {}},
            class_id=int(cid) if cid is not None else None,
            extra={k: v for k, v in d.items() if k not in cls.KNOWN_KEYS},
        )

    def to_dict(self) -> dict:
        d = {
            "parameters": self.parameters if self.parameters is not None else {"user": {}, "admin": {}},
            "roi": self.effective_roi(),
            "id": self.id,
            "width": int(self.width),
            "height": int(self.height),
            "file_name": self.file_name,
        }
        if self.class_id is not None:
            d["class_id"] = int(self.class_id)
        d.update(self.extra)
        return d

    @property
    def basename(self) -> str:
        return os.path.basename(self.file_name.replace("\\", "/"))

    def effective_roi(self) -> list[int]:
        if self.roi and len(self.roi) >= 4 and self.roi[2] > 0 and self.roi[3] > 0:
            return [int(v) for v in self.roi[:4]]
        return [0, 0, int(self.width), int(self.height)]

    def has_custom_roi(self) -> bool:
        return self.effective_roi() != [0, 0, int(self.width), int(self.height)]

    def annotation_count(self) -> int:
        return len(self.annotations)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def hex_to_rgb(color: str) -> tuple[int, int, int]:
    c = str(color).strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    try:
        return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    except Exception:
        return 255, 0, 0


def rgb_to_hex(rgb: Iterable[int]) -> str:
    r, g, b = [max(0, min(255, int(v))) for v in rgb]
    return f"#{r:02X}{g:02X}{b:02X}"


def is_image_file(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def read_image_size(path: str) -> tuple[int, int]:
    """(width, height) using only the file header when possible."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        import cv2

        data = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"Cannot read image: {path}")
        return int(img.shape[1]), int(img.shape[0])


def looks_like_coco(data) -> bool:
    return (
        isinstance(data, dict)
        and isinstance(data.get("images"), list)
        and isinstance(data.get("annotations"), list)
        and isinstance(data.get("categories"), list)
    )


def discover_annotation_files(folder: str) -> list[str]:
    """COCO-like JSON files directly inside ``folder`` (annotations.json first)."""
    found: list[str] = []
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return found
    for name in names:
        if not name.lower().endswith(".json"):
            continue
        path = os.path.join(folder, name)
        try:
            with open(path, "r", encoding="utf-8-sig") as f:
                head = f.read(4096)
            # cheap check before fully parsing possibly huge files
            if '"images"' not in head and '"categories"' not in head and '"annotations"' not in head:
                # keys may appear later for big files; fall back to full parse only for small files
                if os.path.getsize(path) > 50_000_000:
                    continue
            with open(path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if looks_like_coco(data):
                found.append(path)
        except Exception:
            continue
    found.sort(key=lambda p: (os.path.basename(p).lower() != DEFAULT_ANNOTATION_FILENAME, p.lower()))
    return found


def scan_images(folder: str, recursive: bool = False) -> list[str]:
    """Relative image paths (forward slashes) inside folder, sorted naturally."""
    rel_paths: list[str] = []
    if recursive:
        for dirpath, _dirs, files in os.walk(folder):
            for name in files:
                if is_image_file(name):
                    rel = os.path.relpath(os.path.join(dirpath, name), folder)
                    rel_paths.append(rel.replace("\\", "/"))
    else:
        try:
            for name in os.listdir(folder):
                if is_image_file(name) and os.path.isfile(os.path.join(folder, name)):
                    rel_paths.append(name)
        except OSError:
            pass
    rel_paths.sort(key=_natural_key)
    return rel_paths


def _natural_key(s: str):
    import re

    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def rectangle_rle(x: int, y: int, w: int, h: int, width: int, height: int) -> dict:
    mask = np.zeros((int(height), int(width)), dtype=np.uint8)
    x1, y1 = max(0, int(x)), max(0, int(y))
    x2, y2 = min(int(width), int(x + w)), min(int(height), int(y + h))
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 1
    return rle_codec.encode(mask)


def clip_box(box, width: int, height: int) -> list[int] | None:
    x, y, w, h = [float(v) for v in box[:4]]
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    x1, y1, x2, y2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return [x1, y1, x2 - x1, y2 - y1]


# ----------------------------------------------------------------------------
# annotation store
# ----------------------------------------------------------------------------
class AnnotationStore:
    """One image folder + one COCO-style annotation file."""

    def __init__(self) -> None:
        self.info: dict = {"description": "QibVision export", "version": "1.0"}
        self.categories: list[Category] = []
        self.images: list[ImageRecord] = []
        self.image_dir: str | None = None
        self.json_path: str | None = None
        self.recursive: bool = False
        self._next_image_id = 1
        self._by_rel: dict[str, ImageRecord] = {}
        self._by_base: dict[str, list[ImageRecord]] = {}
        self.modified = False
        self.load_warnings: list[str] = []

    # ------------------------------------------------------------------ misc
    def clear(self) -> None:
        self.__init__()

    def category_by_id(self, cid: int | None) -> Category | None:
        if cid is None:
            return None
        for c in self.categories:
            if c.id == int(cid):
                return c
        return None

    def category_by_name(self, name: str) -> Category | None:
        for c in self.categories:
            if c.name == name:
                return c
        return None

    def active_categories(self) -> list[Category]:
        return [c for c in self.categories if c.is_using]

    def next_category_id(self) -> int:
        return (max((c.id for c in self.categories), default=0) + 1)

    def add_category(self, name: str, color: str | None = None) -> Category:
        name = name.strip()
        if not name:
            raise ValueError("Category name is empty")
        if self.category_by_name(name):
            raise ValueError(f"Category '{name}' already exists")
        if color is None:
            color = DEFAULT_COLORS[len(self.categories) % len(DEFAULT_COLORS)]
        cat = Category(id=self.next_category_id(), name=name, color=color)
        self.categories.append(cat)
        self.modified = True
        return cat

    def remove_category(self, cid: int) -> int:
        """Remove a category and all its annotations; returns removed annotation count."""
        removed = 0
        for rec in self.images:
            before = len(rec.annotations)
            rec.annotations = [a for a in rec.annotations if int(a.get("category_id", -1)) != cid]
            if rec.class_id == cid:
                rec.class_id = None
                rec.dirty = True
            if len(rec.annotations) != before:
                rec.dirty = True
                removed += before - len(rec.annotations)
        self.categories = [c for c in self.categories if c.id != cid]
        self.modified = True
        return removed

    # ------------------------------------------------------------------ load
    def load_json(self, json_path: str) -> None:
        with open(json_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not looks_like_coco(data):
            raise ValueError("Not a COCO-style annotation file (needs images / annotations / categories)")
        self.load_warnings = []
        self.info = data.get("info") if isinstance(data.get("info"), dict) else self.info
        self.categories = [Category.from_dict(c) for c in data["categories"] if "id" in c]
        images: list[ImageRecord] = []
        by_id: dict[int, ImageRecord] = {}
        for d in data["images"]:
            if "id" not in d or not d.get("file_name"):
                continue
            rec = ImageRecord.from_dict(d)
            if rec.id in by_id:
                self.load_warnings.append(f"duplicate image id {rec.id} ({rec.file_name})")
                continue
            by_id[rec.id] = rec
            images.append(rec)
        orphan = 0
        for a in data["annotations"]:
            try:
                rec = by_id.get(int(a["image_id"]))
            except Exception:
                rec = None
            if rec is None:
                orphan += 1
                continue
            rec.annotations.append(dict(a))
        if orphan:
            self.load_warnings.append(f"{orphan} annotation(s) reference unknown image ids and were dropped")
        self.images = images
        self._next_image_id = max(by_id.keys(), default=0) + 1
        self.json_path = json_path
        self._rebuild_index()
        self.modified = False

    def _rebuild_index(self) -> None:
        self._by_rel = {}
        self._by_base = {}
        for rec in self.images:
            self._by_rel[rec.file_name.replace("\\", "/").lower()] = rec
            self._by_base.setdefault(rec.basename.lower(), []).append(rec)

    def open_folder(self, image_dir: str, json_path: str | None = None, recursive: bool = False,
                    auto_discover: bool = True, progress=None) -> dict:
        """Open an image folder; loads json_path (or auto-discovered annotations.json).

        Returns a summary dict: {"json": path|None, "images": n, "new": n, "missing": n}.
        """
        image_dir = os.path.abspath(image_dir)
        if not os.path.isdir(image_dir):
            raise FileNotFoundError(image_dir)
        self.clear()
        self.image_dir = image_dir
        self.recursive = recursive

        if json_path is None and auto_discover:
            candidates = discover_annotation_files(image_dir)
            json_path = candidates[0] if candidates else None
        if json_path and os.path.isfile(json_path):
            self.load_json(json_path)
        else:
            self.json_path = os.path.join(image_dir, DEFAULT_ANNOTATION_FILENAME)

        rel_paths = scan_images(image_dir, recursive=recursive)
        new_count = self.sync_with_disk(rel_paths, progress=progress)
        missing = sum(1 for r in self.images if r.path is None)
        return {"json": json_path if json_path and os.path.isfile(json_path) else None,
                "images": len(self.images), "new": new_count, "missing": missing}

    def sync_with_disk(self, rel_paths: list[str], progress=None) -> int:
        """Match JSON records with files on disk, add records for new files.

        progress(done, total) is called every 50 files; return False from it to abort scanning.
        """
        assert self.image_dir is not None
        for rec in self.images:
            rec.path = None
        used: set[int] = set()
        new_records: list[ImageRecord] = []
        for n_done, rel in enumerate(rel_paths):
            if progress is not None and n_done % 50 == 0:
                if progress(n_done, len(rel_paths)) is False:
                    break
            abs_path = os.path.join(self.image_dir, rel.replace("/", os.sep))
            rec = self._by_rel.get(rel.lower())
            if rec is None:
                base = os.path.basename(rel).lower()
                cands = [r for r in self._by_base.get(base, []) if r.path is None]
                rec = cands[0] if cands else None
            if rec is not None and rec.id not in used:
                rec.path = abs_path
                used.add(rec.id)
                if rec.width <= 0 or rec.height <= 0:
                    try:
                        rec.width, rec.height = read_image_size(abs_path)
                        rec.dirty = True
                    except Exception as ex:  # pragma: no cover
                        self.load_warnings.append(f"cannot read size of {rel}: {ex}")
                continue
            try:
                w, h = read_image_size(abs_path)
            except Exception as ex:
                self.load_warnings.append(f"skipped unreadable image {rel}: {ex}")
                continue
            new_rec = ImageRecord(id=self._next_image_id, file_name=rel, width=w, height=h,
                                  roi=[0, 0, w, h], path=abs_path)
            self._next_image_id += 1
            new_records.append(new_rec)
        if new_records:
            self.images.extend(new_records)
            self._rebuild_index()
            self.modified = True
        # keep disk order for the files that exist, missing ones at the end
        order = {rel.lower(): i for i, rel in enumerate(rel_paths)}
        self.images.sort(key=lambda r: (r.path is None, order.get(r.file_name.replace("\\", "/").lower(), 1 << 30),
                                        _natural_key(r.file_name)))
        return len(new_records)

    # ------------------------------------------------------------------ save
    def to_dict(self, renumber_annotations: bool = True) -> dict:
        images_out = []
        anns_out = []
        next_ann = 1
        for rec in self.images:
            images_out.append(rec.to_dict())
            for a in rec.annotations:
                a = dict(a)
                a["image_id"] = rec.id
                if renumber_annotations or "id" not in a:
                    a["id"] = next_ann
                next_ann += 1
                anns_out.append(_order_annotation(a))
        return {
            "info": dict(self.info),
            "categories": [c.to_dict() for c in self.categories],
            "images": images_out,
            "annotations": anns_out,
        }

    def save(self, json_path: str | None = None, pretty: bool = False) -> str:
        json_path = json_path or self.json_path
        if not json_path:
            if not self.image_dir:
                raise ValueError("No save location")
            json_path = os.path.join(self.image_dir, DEFAULT_ANNOTATION_FILENAME)
        data = self.to_dict()
        tmp = json_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            if pretty:
                json.dump(data, f, ensure_ascii=False, indent=2)
            else:
                json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, json_path)
        self.json_path = json_path
        for rec in self.images:
            rec.dirty = False
        self.modified = False
        return json_path

    # ------------------------------------------------------------------ editing helpers
    def set_annotations(self, rec: ImageRecord, annotations: list[dict]) -> None:
        rec.annotations = [dict(a) for a in annotations]
        rec.dirty = True
        self.modified = True

    def set_roi(self, rec: ImageRecord, roi: list[int] | None) -> None:
        if roi is None:
            roi = [0, 0, rec.width, rec.height]
        roi = [int(v) for v in roi[:4]]
        if rec.roi != roi:
            rec.roi = roi
            rec.dirty = True
            self.modified = True

    def set_class(self, rec: ImageRecord, class_id: int | None) -> None:
        if rec.class_id != class_id:
            rec.class_id = class_id
            rec.dirty = True
            self.modified = True

    # ---- masks -------------------------------------------------------------
    def decode_layers(self, rec: ImageRecord, category_ids: Iterable[int] | None = None) -> dict[int, np.ndarray]:
        """Union mask per category id for one image: {cat_id: uint8 [H,W]}."""
        h, w = int(rec.height), int(rec.width)
        wanted = set(int(c) for c in category_ids) if category_ids is not None else None
        layers: dict[int, np.ndarray] = {}
        for a in rec.annotations:
            cid = int(a.get("category_id", -1))
            if wanted is not None and cid not in wanted:
                continue
            layer = layers.get(cid)
            if layer is None:
                layer = np.zeros((h, w), dtype=np.uint8)
                layers[cid] = layer
            paint_annotation(layer, a, w, h)
        return layers

    @staticmethod
    def layers_to_annotations(layers: dict[int, np.ndarray], split_instances: bool = True,
                              min_area: int = 1, existing: list[dict] | None = None) -> list[dict]:
        """Convert per-class masks into one annotation per connected component.

        If ``existing`` (the previous annotations of the image) is given, every
        existing mask instance whose pixels are all still present in the new layer
        is kept verbatim (instance identity preserved); only the changed pixels are
        re-split into new connected components.
        """
        import cv2

        anns: list[dict] = []
        existing_by_class: dict[int, list[dict]] = {}
        for a in (existing or []):
            if isinstance(a.get("segmentation"), dict) and a.get("shape_type") != "box":
                existing_by_class.setdefault(int(a.get("category_id", -1)), []).append(a)

        for cid, layer in layers.items():
            layer = (np.asarray(layer) > 0).astype(np.uint8)
            if not layer.any():
                continue
            h, w = layer.shape
            kept_cover = None
            for a in existing_by_class.get(int(cid), []):
                try:
                    m = rle_codec.decode(a["segmentation"], h, w)
                except Exception:
                    continue
                if not m.any():
                    continue
                if np.all(layer[m > 0] > 0):
                    anns.append(dict(a))
                    if kept_cover is None:
                        kept_cover = np.zeros_like(layer)
                    kept_cover[m > 0] = 1
            if kept_cover is not None:
                layer = layer.copy()
                layer[kept_cover > 0] = 0
                if not layer.any():
                    continue
            if split_instances:
                n, labels, stats, _ = cv2.connectedComponentsWithStats(layer, connectivity=8)
                for k in range(1, n):
                    x, y, w, h, area = [int(v) for v in stats[k]]
                    if area < min_area:
                        continue
                    comp = (labels == k).astype(np.uint8)
                    anns.append({
                        "category_id": int(cid),
                        "segmentation": rle_codec.encode(comp),
                        "bbox": [x, y, w, h],
                        "area": area,
                        "iscrowd": 0,
                    })
            else:
                bbox = rle_codec.bbox_from_mask(layer)
                anns.append({
                    "category_id": int(cid),
                    "segmentation": rle_codec.encode(layer),
                    "bbox": bbox,
                    "area": int(layer.sum()),
                    "iscrowd": 0,
                })
        return anns

    # ---- boxes -------------------------------------------------------------
    @staticmethod
    def annotation_box(a: dict) -> list[int] | None:
        b = a.get("bbox")
        if isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > 0 and float(b[3]) > 0:
            return [int(round(float(v))) for v in b[:4]]
        return None

    @staticmethod
    def make_box_annotation(category_id: int, box: list[int], width: int, height: int,
                            base: dict | None = None) -> dict:
        clipped = clip_box(box, width, height)
        if clipped is None:
            raise ValueError("box is outside the image")
        x, y, w, h = clipped
        a = dict(base) if base else {}
        a.update({
            "category_id": int(category_id),
            "segmentation": rectangle_rle(x, y, w, h, width, height),
            "bbox": [x, y, w, h],
            "area": int(w * h),
            "iscrowd": 0,
            "shape_type": "box",
        })
        return a

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict:
        per_class_ann: dict[int, int] = {c.id: 0 for c in self.categories}
        per_class_img: dict[int, int] = {c.id: 0 for c in self.categories}
        per_class_cls: dict[int, int] = {c.id: 0 for c in self.categories}
        labeled_images = 0
        for rec in self.images:
            present = set()
            for a in rec.annotations:
                cid = int(a.get("category_id", -1))
                per_class_ann[cid] = per_class_ann.get(cid, 0) + 1
                present.add(cid)
            for cid in present:
                per_class_img[cid] = per_class_img.get(cid, 0) + 1
            if rec.class_id is not None:
                per_class_cls[rec.class_id] = per_class_cls.get(rec.class_id, 0) + 1
            if rec.annotations or rec.class_id is not None:
                labeled_images += 1
        return {
            "images": len(self.images),
            "labeled_images": labeled_images,
            "annotations": sum(per_class_ann.values()),
            "per_class_annotations": per_class_ann,
            "per_class_images": per_class_img,
            "per_class_classification": per_class_cls,
        }


def _order_annotation(a: dict) -> dict:
    """Keep the key order of the reference file: id, image_id, category_id, segmentation, bbox, area, iscrowd."""
    order = ["id", "image_id", "category_id", "segmentation", "bbox", "area", "iscrowd"]
    out = {k: a[k] for k in order if k in a}
    for k, v in a.items():
        if k not in out:
            out[k] = v
    return out


def paint_annotation(layer: np.ndarray, a: dict, width: int, height: int) -> None:
    """Paint one annotation (RLE / polygon / bbox fallback) into a uint8 layer in place."""
    import cv2

    seg = a.get("segmentation")
    if isinstance(seg, dict) and seg.get("counts") is not None:
        m = rle_codec.decode(seg, height, width)
        layer[m > 0] = 1
        return
    if isinstance(seg, list) and seg:
        polys = [seg] if isinstance(seg[0], (int, float)) else seg
        for poly in polys:
            pts = np.asarray(poly, dtype=np.float32).reshape(-1)
            if pts.size < 6 or pts.size % 2:
                continue
            pts = np.round(pts.reshape(-1, 2)).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(layer, [pts], 1)
        return
    box = AnnotationStore.annotation_box(a)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(layer, (x, y), (x + w - 1, y + h - 1), 1, thickness=-1)
