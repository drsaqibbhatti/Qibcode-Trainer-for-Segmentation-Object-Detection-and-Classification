"""Dataset loading for training / evaluation (segmentation, detection, classification).

Reads the COCO-style annotation files written by the labeling tab (identical to the
DeepInsight / VSMVVM export) and produces torch datasets whose outputs match the
conventions of the HVS training scripts:

* images are float32 [3,H,W] in **BGR** order, range 0..1
* segmentation: softmax -> int64 [H,W] class ids (0 = Background), sigmoid -> uint8 [K,H,W];
  plus an edge map float32 [1,H,W]
* detection: dict(boxes=normalized CXCYWH float32 [N,4], labels=int64 [N], scales=(sw, sh))
* classification: int64 label
"""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..core.annotations import IMAGE_EXTENSIONS, paint_annotation, discover_annotation_files

try:
    import torch
    from torch.utils.data import Dataset
except Exception:  # pragma: no cover - torch optional for pure labeling use
    torch = None

    class Dataset:  # type: ignore
        pass


# ----------------------------------------------------------------------------
# samples
# ----------------------------------------------------------------------------
@dataclass
class Sample:
    path: str
    width: int
    height: int
    roi: list[int]
    class_name: str | None = None
    annotations: list[dict] = field(default_factory=list)   # {"class_name", "segmentation", "bbox", "shape_type"}
    source: str = ""

    def has_class(self, names: set[str]) -> bool:
        return any(a["class_name"] in names for a in self.annotations)


def read_image_bgr(path: str) -> np.ndarray:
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


def _index_images(root: str) -> dict[str, list[str]]:
    index: dict[str, list[str]] = defaultdict(list)
    for dirpath, _dirs, files in os.walk(root):
        for name in files:
            if os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS:
                index[name.lower()].append(os.path.join(dirpath, name))
    return index


def resolve_annotation_path(image_dir: str, annotation: str | None) -> str | None:
    if annotation:
        if os.path.isfile(annotation):
            return annotation
        cand = os.path.join(image_dir, annotation)
        if os.path.isfile(cand):
            return cand
        return None
    found = discover_annotation_files(image_dir)
    return found[0] if found else None


def load_coco_entry(image_dir: str, annotation_path: str, include_inactive: bool = False,
                    log=print) -> tuple[list[Sample], list[str]]:
    """Load one image folder + one COCO json -> samples, class names (file order)."""
    with open(annotation_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    cat_map: dict[int, str] = {}
    class_names: list[str] = []
    for c in data.get("categories", []):
        if "id" not in c:
            continue
        name = str(c.get("name", "")).strip()
        if not name:
            continue
        if not include_inactive and not bool(c.get("is_using", True)):
            continue
        cat_map[int(c["id"])] = name
        if name not in class_names:
            class_names.append(name)
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for a in data.get("annotations", []):
        try:
            anns_by_img[int(a["image_id"])].append(a)
        except Exception:
            continue
    index = None
    samples: list[Sample] = []
    missing = 0
    for im in data.get("images", []):
        if "id" not in im or not im.get("file_name"):
            continue
        rel = str(im["file_name"]).replace("\\", "/")
        path = os.path.join(image_dir, rel.replace("/", os.sep))
        if not os.path.isfile(path):
            path = os.path.join(image_dir, os.path.basename(rel))
        if not os.path.isfile(path):
            if index is None:
                index = _index_images(image_dir)
            cands = index.get(os.path.basename(rel).lower(), [])
            path = cands[0] if cands else None
        if path is None:
            missing += 1
            continue
        w, h = int(im.get("width", 0) or 0), int(im.get("height", 0) or 0)
        roi = im.get("roi")
        roi = [int(v) for v in roi[:4]] if isinstance(roi, (list, tuple)) and len(roi) >= 4 else [0, 0, w, h]
        cls_id = im.get("class_id")
        cls_name = cat_map.get(int(cls_id)) if cls_id is not None else None
        anns = []
        for a in anns_by_img.get(int(im["id"]), []):
            name = cat_map.get(int(a.get("category_id", -1)))
            if name is None:
                continue
            anns.append({
                "class_name": name,
                "segmentation": a.get("segmentation"),
                "bbox": a.get("bbox"),
                "shape_type": a.get("shape_type"),
            })
        samples.append(Sample(path=path, width=w, height=h, roi=roi, class_name=cls_name,
                              annotations=anns, source=annotation_path))
    if missing:
        log(f"[warn] {missing} image(s) listed in {os.path.basename(annotation_path)} not found under {image_dir}")
    return samples, class_names


def load_class_folder_entry(root: str, log=print) -> tuple[list[Sample], list[str]]:
    """Classification layout: root/<class_name>/*.jpg"""
    samples: list[Sample] = []
    class_names: list[str] = []
    for name in sorted(os.listdir(root)):
        cdir = os.path.join(root, name)
        if not os.path.isdir(cdir):
            continue
        class_names.append(name)
        for dirpath, _d, files in os.walk(cdir):
            for fn in sorted(files):
                if os.path.splitext(fn)[1].lower() not in IMAGE_EXTENSIONS:
                    continue
                samples.append(Sample(path=os.path.join(dirpath, fn), width=0, height=0, roi=[0, 0, 0, 0],
                                      class_name=name, source=root))
    return samples, class_names


def load_entries(entries: list[dict], include_inactive: bool = False, log=print) -> tuple[list[Sample], list[str]]:
    """entries: [{"image_dir": str, "annotation": str|None, "layout": "coco"|"class_folders"}]"""
    all_samples: list[Sample] = []
    class_names: list[str] = []
    for e in entries:
        image_dir = e.get("image_dir") or ""
        if not os.path.isdir(image_dir):
            raise FileNotFoundError(f"Image folder not found: {image_dir}")
        layout = e.get("layout", "coco")
        if layout == "class_folders":
            s, names = load_class_folder_entry(image_dir, log=log)
        else:
            ann = resolve_annotation_path(image_dir, e.get("annotation"))
            if ann is None:
                raise FileNotFoundError(f"No annotation JSON found for {image_dir}")
            s, names = load_coco_entry(image_dir, ann, include_inactive=include_inactive, log=log)
        log(f"[data] {image_dir}: {len(s)} images, classes {names}")
        all_samples.extend(s)
        for n in names:
            if n not in class_names:
                class_names.append(n)
    # merge duplicates (same file in several JSONs) by absolute path
    merged: dict[str, Sample] = {}
    for s in all_samples:
        key = os.path.normcase(os.path.abspath(s.path))
        if key in merged:
            merged[key].annotations.extend(s.annotations)
            if merged[key].class_name is None:
                merged[key].class_name = s.class_name
        else:
            merged[key] = s
    return list(merged.values()), class_names


def split_samples(samples: list[Sample], val_ratio: float, seed: int = 777) -> tuple[list[Sample], list[Sample]]:
    rng = random.Random(seed)
    idx = list(range(len(samples)))
    rng.shuffle(idx)
    n_val = int(round(len(samples) * val_ratio))
    if len(samples) > 1:
        n_val = max(1, min(len(samples) - 1, n_val))
    val_idx = set(idx[:n_val])
    train = [s for i, s in enumerate(samples) if i not in val_idx]
    val = [s for i, s in enumerate(samples) if i in val_idx]
    return train, val


# ----------------------------------------------------------------------------
# shared helpers
# ----------------------------------------------------------------------------
def _roi_crop_params(sample: Sample, img_shape, roi_shift: dict | None, training: bool):
    H, W = img_shape[:2]
    x, y, w, h = sample.roi if sample.roi and sample.roi[2] > 0 and sample.roi[3] > 0 else [0, 0, W, H]
    w, h = min(w, W), min(h, H)
    if training and roi_shift:
        sl = int(roi_shift.get("left", 0) or 0)
        sr = int(roi_shift.get("right", 0) or 0)
        st = int(roi_shift.get("top", 0) or 0)
        sb = int(roi_shift.get("bottom", 0) or 0)
        x = x - (np.random.randint(0, sl + 1) if sl > 0 else 0) + (np.random.randint(0, sr + 1) if sr > 0 else 0)
        y = y - (np.random.randint(0, st + 1) if st > 0 else 0) + (np.random.randint(0, sb + 1) if sb > 0 else 0)
    x = max(0, min(int(x), W - w))
    y = max(0, min(int(y), H - h))
    return x, y, w, h


def _resize_img(img: np.ndarray, size_wh) -> np.ndarray:
    w, h = size_wh
    if (img.shape[1], img.shape[0]) == (w, h):
        return img
    interp = cv2.INTER_AREA if (w < img.shape[1] or h < img.shape[0]) else cv2.INTER_LINEAR
    return cv2.resize(img, (w, h), interpolation=interp)


def _photometric(img: np.ndarray, aug: dict) -> np.ndarray:
    out = img
    b = float(aug.get("brightness", 0) or 0)
    c = float(aug.get("contrast", 0) or 0)
    if b > 0 or c > 0:
        alpha = 1.0 + (np.random.uniform(-c, c) if c > 0 else 0.0)
        beta = (np.random.uniform(-b, b) if b > 0 else 0.0) * 255.0
        out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    p_blur = float(aug.get("blur", 0) or 0)
    if p_blur > 0 and np.random.rand() < p_blur:
        out = cv2.GaussianBlur(out, (3, 3), np.random.uniform(0.1, 0.6))
    return out


def _to_tensor(img: np.ndarray):
    t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255.0)
    return t


def edge_map(masks: np.ndarray) -> np.ndarray:
    """masks uint8 [K,H,W] -> float32 [1,H,W] union of dilated Canny edges (as in the HVS loader)."""
    k, h, w = masks.shape
    union = np.zeros((h, w), dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    for i in range(k):
        if not masks[i].any():
            continue
        e = cv2.Canny(masks[i] * 255, 50, 150)
        e = cv2.dilate(e, kernel, iterations=1)
        union |= e
    return (union > 0).astype(np.float32)[None]


# ----------------------------------------------------------------------------
# segmentation
# ----------------------------------------------------------------------------
class SegTorchDataset(Dataset):
    def __init__(self, samples: list[Sample], class_names: list[str], width: int, height: int,
                 use_softmax: bool = True, priority: list[str] | None = None, crop_roi: bool = True,
                 roi_shift: dict | None = None, augment: dict | None = None, include_empty: bool = True,
                 training: bool = True):
        self.class_names = list(class_names)          # defect classes (model channel order)
        self.width, self.height = int(width), int(height)
        self.use_softmax = bool(use_softmax)
        self.priority = list(priority) if priority else list(class_names)
        self.crop_roi = bool(crop_roi)
        self.roi_shift = roi_shift or {}
        self.augment = augment or {}
        self.training = training
        wanted = set(self.class_names)
        self.samples = []
        for s in samples:
            anns = [a for a in s.annotations if a["class_name"] in wanted]
            if not anns and not include_empty:
                continue
            self.samples.append(Sample(s.path, s.width, s.height, s.roi, s.class_name, anns, s.source))
        self.class_to_idx = {n: i for i, n in enumerate(self.class_names)}

    def model_class_names(self) -> list[str]:
        return (["Background"] if self.use_softmax else []) + self.class_names

    def class_counts(self) -> dict:
        ann = {n: 0 for n in self.class_names}
        img = {n: 0 for n in self.class_names}
        for s in self.samples:
            present = set()
            for a in s.annotations:
                ann[a["class_name"]] += 1
                present.add(a["class_name"])
            for n in present:
                img[n] += 1
        return {"annotations": ann, "images": img, "empty_images": sum(1 for s in self.samples if not s.annotations)}

    def __len__(self):
        return len(self.samples)

    def build_masks(self, sample: Sample, img_shape) -> np.ndarray:
        H, W = img_shape[:2]
        masks = np.zeros((len(self.class_names), H, W), dtype=np.uint8)
        for a in sample.annotations:
            idx = self.class_to_idx.get(a["class_name"])
            if idx is None:
                continue
            paint_annotation(masks[idx], a, W, H)
        return masks

    def __getitem__(self, i):
        s = self.samples[i]
        img = read_image_bgr(s.path)
        masks = self.build_masks(s, img.shape)
        if self.crop_roi:
            x, y, w, h = _roi_crop_params(s, img.shape, self.roi_shift, self.training)
            img = img[y:y + h, x:x + w]
            masks = masks[:, y:y + h, x:x + w]
        img = _resize_img(img, (self.width, self.height))
        if masks.shape[1:] != (self.height, self.width):
            masks = np.stack([cv2.resize(m, (self.width, self.height), interpolation=cv2.INTER_NEAREST)
                              for m in masks]) if len(masks) else np.zeros((0, self.height, self.width), np.uint8)
        if self.training and self.augment:
            if np.random.rand() < float(self.augment.get("hflip", 0) or 0):
                img = img[:, ::-1]
                masks = masks[:, :, ::-1]
            if np.random.rand() < float(self.augment.get("vflip", 0) or 0):
                img = img[::-1]
                masks = masks[:, ::-1]
            img = _photometric(np.ascontiguousarray(img), self.augment)
        masks = np.ascontiguousarray(masks)
        img_t = _to_tensor(img)
        if self.use_softmax:
            target = np.zeros((self.height, self.width), dtype=np.int64)
            # priority: highest first -> assign lowest first so highest wins on overlap
            for name in reversed(self.priority):
                idx = self.class_to_idx.get(name)
                if idx is None:
                    continue
                target[masks[idx] > 0] = idx + 1
            resolved = np.stack([(target == idx + 1).astype(np.uint8) for idx in range(len(self.class_names))]) \
                if self.class_names else masks
            edge = edge_map(resolved)
            return img_t, torch.from_numpy(target), torch.from_numpy(edge)
        edge = edge_map(masks)
        return img_t, torch.from_numpy(masks.copy()), torch.from_numpy(edge)


# ----------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------
class DetTorchDataset(Dataset):
    def __init__(self, samples: list[Sample], class_names: list[str], width: int, height: int,
                 crop_roi: bool = True, roi_shift: dict | None = None, augment: dict | None = None,
                 include_empty: bool = True, training: bool = True):
        self.class_names = list(class_names)
        self.width, self.height = int(width), int(height)
        self.crop_roi = bool(crop_roi)
        self.roi_shift = roi_shift or {}
        self.augment = augment or {}
        self.training = training
        self.class_to_idx = {n: i for i, n in enumerate(self.class_names)}
        wanted = set(self.class_names)
        self.samples = []
        for s in samples:
            anns = [a for a in s.annotations if a["class_name"] in wanted and _valid_box(a.get("bbox"))]
            if not anns and not include_empty:
                continue
            self.samples.append(Sample(s.path, s.width, s.height, s.roi, s.class_name, anns, s.source))

    def class_counts(self) -> dict:
        counts = {n: 0 for n in self.class_names}
        for s in self.samples:
            for a in s.annotations:
                counts[a["class_name"]] += 1
        return {"boxes": counts, "empty_images": sum(1 for s in self.samples if not s.annotations)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = read_image_bgr(s.path)
        H, W = img.shape[:2]
        boxes = np.array([[float(v) for v in a["bbox"][:4]] for a in s.annotations], dtype=np.float32).reshape(-1, 4)
        labels = np.array([self.class_to_idx[a["class_name"]] for a in s.annotations], dtype=np.int64)
        if self.crop_roi:
            x, y, w, h = _roi_crop_params(s, img.shape, self.roi_shift, self.training)
            img = img[y:y + h, x:x + w]
            if len(boxes):
                boxes[:, 0] -= x
                boxes[:, 1] -= y
                boxes, labels = _clip_boxes(boxes, labels, w, h)
            H, W = h, w
        sx, sy = self.width / W, self.height / H
        img = _resize_img(img, (self.width, self.height))
        if len(boxes):
            boxes[:, [0, 2]] *= sx
            boxes[:, [1, 3]] *= sy
        if self.training and self.augment:
            if np.random.rand() < float(self.augment.get("hflip", 0) or 0):
                img = img[:, ::-1]
                if len(boxes):
                    boxes[:, 0] = self.width - boxes[:, 0] - boxes[:, 2]
            if np.random.rand() < float(self.augment.get("vflip", 0) or 0):
                img = img[::-1]
                if len(boxes):
                    boxes[:, 1] = self.height - boxes[:, 1] - boxes[:, 3]
            img = _photometric(np.ascontiguousarray(img), self.augment)
        img_t = _to_tensor(np.ascontiguousarray(img))
        cxcywh = boxes.copy()
        if len(cxcywh):
            cxcywh[:, 0] += cxcywh[:, 2] / 2
            cxcywh[:, 1] += cxcywh[:, 3] / 2
            cxcywh[:, [0, 2]] /= self.width
            cxcywh[:, [1, 3]] /= self.height
        target = {
            "boxes": torch.from_numpy(cxcywh.astype(np.float32)).reshape(-1, 4),
            "labels": torch.from_numpy(labels),
            "scales": (sx, sy),
        }
        return img_t, target


def _valid_box(b) -> bool:
    return isinstance(b, (list, tuple)) and len(b) >= 4 and float(b[2]) > 0 and float(b[3]) > 0


def _clip_boxes(boxes: np.ndarray, labels: np.ndarray, w: int, h: int, min_keep: float = 0.3):
    keep = []
    out = []
    for i, (x, y, bw, bh) in enumerate(boxes):
        x1, y1 = max(0.0, x), max(0.0, y)
        x2, y2 = min(float(w), x + bw), min(float(h), y + bh)
        if x2 - x1 <= 1 or y2 - y1 <= 1:
            continue
        if (x2 - x1) * (y2 - y1) < min_keep * bw * bh:
            continue
        out.append([x1, y1, x2 - x1, y2 - y1])
        keep.append(i)
    if not out:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
    return np.array(out, dtype=np.float32), labels[keep]


def det_collate(batch):
    return tuple(zip(*batch))


# ----------------------------------------------------------------------------
# classification
# ----------------------------------------------------------------------------
class ClsTorchDataset(Dataset):
    def __init__(self, samples: list[Sample], class_names: list[str], width: int, height: int,
                 crop_roi: bool = True, roi_shift: dict | None = None, augment: dict | None = None,
                 training: bool = True):
        self.class_names = list(class_names)
        self.width, self.height = int(width), int(height)
        self.crop_roi = bool(crop_roi)
        self.roi_shift = roi_shift or {}
        self.augment = augment or {}
        self.training = training
        self.class_to_idx = {n: i for i, n in enumerate(self.class_names)}
        self.samples = [s for s in samples if s.class_name in self.class_to_idx]

    def class_counts(self) -> dict:
        counts = {n: 0 for n in self.class_names}
        for s in self.samples:
            counts[s.class_name] += 1
        return counts

    def labels(self) -> list[int]:
        return [self.class_to_idx[s.class_name] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        s = self.samples[i]
        img = read_image_bgr(s.path)
        if self.crop_roi and s.roi and s.roi[2] > 0 and s.roi[3] > 0:
            x, y, w, h = _roi_crop_params(s, img.shape, self.roi_shift, self.training)
            img = img[y:y + h, x:x + w]
        img = _resize_img(img, (self.width, self.height))
        if self.training and self.augment:
            if np.random.rand() < float(self.augment.get("hflip", 0) or 0):
                img = img[:, ::-1]
            if np.random.rand() < float(self.augment.get("vflip", 0) or 0):
                img = img[::-1]
            img = _photometric(np.ascontiguousarray(img), self.augment)
        return _to_tensor(np.ascontiguousarray(img)), self.class_to_idx[s.class_name]
