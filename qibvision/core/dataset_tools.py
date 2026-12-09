"""Dataset utilities used by the Labeling tab: train/val split and class-folder export."""
from __future__ import annotations

import json
import os
import random
import shutil

from .annotations import AnnotationStore


def split_store(store: AnnotationStore, val_ratio: float, seed: int = 777,
                train_name: str = "annotations_train.json", val_name: str = "annotations_val.json",
                include_unlabeled: bool = True) -> tuple[str, str, int, int]:
    """Write two annotation files (same folder) with a stratified-ish random split of the images.

    Stratification: images are grouped by the set of classes they contain (plus their
    classification label) and each group is split with the same ratio.
    """
    if not store.image_dir:
        raise ValueError("No folder opened")
    rng = random.Random(seed)
    groups: dict[str, list] = {}
    for rec in store.images:
        if rec.path is None:
            continue
        if not include_unlabeled and not rec.annotations and rec.class_id is None:
            continue
        key_parts = sorted({str(a.get("category_id")) for a in rec.annotations})
        if rec.class_id is not None:
            key_parts.append(f"cls{rec.class_id}")
        groups.setdefault("|".join(key_parts), []).append(rec)
    # very small groups cannot be split -> pool them together
    pooled = [r for recs in groups.values() if len(recs) < 4 for r in recs]
    groups = {k: v for k, v in groups.items() if len(v) >= 4}
    if pooled:
        groups["_pooled_"] = pooled
    train, val = [], []
    for recs in groups.values():
        rng.shuffle(recs)
        n_val = int(round(len(recs) * val_ratio))
        if len(recs) >= 2:
            n_val = max(1 if val_ratio > 0 else 0, min(len(recs) - 1, n_val))
        val.extend(recs[:n_val])
        train.extend(recs[n_val:])
    base = store.to_dict()
    cats = base["categories"]
    info = dict(base["info"])

    def write(recs, name):
        ids = {r.id for r in recs}
        data = {"info": info, "categories": cats,
                "images": [im for im in base["images"] if im["id"] in ids],
                "annotations": [a for a in base["annotations"] if a["image_id"] in ids]}
        path = os.path.join(store.image_dir, name)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return path

    return write(train, train_name), write(val, val_name), len(train), len(val)


def export_class_folders(store: AnnotationStore, target_dir: str, crop_roi: bool = False) -> dict[str, int]:
    """Copy images with an image-level class label into target_dir/<class name>/ (for classification scripts)."""
    import cv2
    import numpy as np

    counts: dict[str, int] = {}
    for rec in store.images:
        if rec.path is None or rec.class_id is None:
            continue
        cat = store.category_by_id(rec.class_id)
        if cat is None:
            continue
        safe = "".join(ch if ch not in '\\/:*?"<>|' else "_" for ch in cat.name)
        out_dir = os.path.join(target_dir, safe)
        os.makedirs(out_dir, exist_ok=True)
        dst = os.path.join(out_dir, rec.basename)
        if crop_roi and rec.has_custom_roi():
            data = np.fromfile(rec.path, dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
            x, y, w, h = rec.effective_roi()
            crop = img[y:y + h, x:x + w]
            ext = os.path.splitext(dst)[1] or ".png"
            ok, buf = cv2.imencode(ext, crop)
            if ok:
                buf.tofile(dst)
        else:
            shutil.copy2(rec.path, dst)
        counts[cat.name] = counts.get(cat.name, 0) + 1
    return counts
