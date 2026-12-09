"""Model loading and prediction for the Inference tab (segmentation / detection / classification)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import repo as repo_mod
from .datasets import read_image_bgr, _resize_img


@dataclass
class ModelInfo:
    task: str
    class_names: list[str]            # model output names (seg softmax includes Background)
    image_width: int
    image_height: int
    use_softmax: bool = True
    crop_roi: bool = True
    model_variant: str = "nano"
    input_channel: int = 3
    source: str = ""

    def defect_classes(self) -> list[str]:
        if self.task == "segmentation" and self.use_softmax:
            return [c for c in self.class_names if c.lower() != "background"]
        return list(self.class_names)


def find_model_info(model_path: str) -> dict:
    """Collect metadata written next to the model (model_info.json / classes.json / config_used.json)."""
    folder = os.path.dirname(os.path.abspath(model_path))
    info: dict = {}
    for name in ("config_used.json", "classes.json", "model_info.json"):
        p = os.path.join(folder, name)
        if not os.path.isfile(p):
            p2 = os.path.join(os.path.dirname(folder), name)
            p = p2 if os.path.isfile(p2) else None
        if not p:
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        if name == "classes.json":
            if isinstance(data, list):
                info.setdefault("class_names", data)
            elif isinstance(data, dict):
                info.setdefault("class_names", data.get("classNames") or data.get("class_names"))
        elif name == "config_used.json":
            for src, dst in (("imageWidth", "image_width"), ("imageHeight", "image_height"),
                             ("image_width", "image_width"), ("image_height", "image_height"),
                             ("class_names", "class_names"), ("task", "task"), ("model_variant", "model_variant")):
                if src in data and data[src] not in (None, ""):
                    info.setdefault(dst, data[src])
            if isinstance(data.get("seg"), dict):
                info.setdefault("use_softmax", data["seg"].get("use_softmax", True))
            if "crop_roi" in data:
                info.setdefault("crop_roi", data["crop_roi"])
        else:
            info.update({k: v for k, v in data.items() if v is not None})
    # width / height from file name (..._W640_H320.pth)
    import re

    m = re.search(r"_W(\d+)_H(\d+)", os.path.basename(model_path))
    if m:
        info.setdefault("image_width", int(m.group(1)))
        info.setdefault("image_height", int(m.group(2)))
    m = re.search(r"_H(\d+)W(\d+)_", os.path.basename(model_path))
    if m:
        info.setdefault("image_height", int(m.group(1)))
        info.setdefault("image_width", int(m.group(2)))
    return info


class Predictor:
    def __init__(self, model, info: ModelInfo, device, det_utils=None):
        self.model = model
        self.info = info
        self.device = device
        self._det_utils = det_utils

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, model_path: str, repo_root: str, device: str = "auto", overrides: dict | None = None) -> "Predictor":
        import torch

        repo_mod.add_repo_to_path(repo_root)
        repo_mod.ensure_seg_classes_importable()
        dev = torch.device("cuda" if (device in ("auto", "cuda") and torch.cuda.is_available()) else "cpu")
        meta = find_model_info(model_path)
        if overrides:
            meta.update({k: v for k, v in overrides.items() if v not in (None, "", [])})
        try:
            obj = torch.load(model_path, map_location=dev, weights_only=False)
        except TypeError:
            obj = torch.load(model_path, map_location=dev)

        task = meta.get("task") or cls._guess_task(obj)
        if task is None:
            raise ValueError("Cannot determine the task of this model. Put model_info.json / classes.json next to "
                             "it (the Training tab writes them) or select the task manually.")
        class_names = meta.get("class_names")
        if isinstance(obj, dict) and isinstance(obj.get("class_names"), list):
            class_names = class_names or obj["class_names"]
            meta.setdefault("image_width", obj.get("image_width"))
            meta.setdefault("image_height", obj.get("image_height"))
            if "use_softmax" in obj:
                meta.setdefault("use_softmax", obj["use_softmax"])
        if not class_names:
            raise ValueError("Class names unknown - provide classes.json / model_info.json next to the model "
                             "or enter them manually.")
        if not meta.get("image_width") or not meta.get("image_height"):
            raise ValueError("Model input size unknown - provide model_info.json or enter width/height manually.")
        info = ModelInfo(task=task, class_names=list(class_names), image_width=int(meta["image_width"]),
                         image_height=int(meta["image_height"]), use_softmax=bool(meta.get("use_softmax", True)),
                         crop_roi=bool(meta.get("crop_roi", True)), model_variant=meta.get("model_variant", "nano"),
                         source=model_path)

        det_utils = None
        if task == "segmentation":
            model = cls._build_seg(obj, info, dev)
        elif task == "detection":
            model = cls._build_det(obj, info, dev)
            try:
                det_utils = repo_mod.det_utils()
            except Exception:
                det_utils = None
        else:
            model = cls._build_cls(obj, info, dev)
        model.eval()
        return cls(model, info, dev, det_utils)

    @staticmethod
    def _guess_task(obj) -> str | None:
        import torch

        if isinstance(obj, torch.nn.Module):
            name = type(obj).__name__.lower()
            if "seg" in name:
                return "segmentation"
            if "obj" in name:
                return "detection"
            if "convnext" in name or "cls" in name:
                return "classification"
            return None
        state = obj.get("model_state_dict") or obj.get("model") if isinstance(obj, dict) else obj
        if isinstance(state, dict):
            keys = list(state.keys())
            if any(k.startswith("net.p1") for k in keys):
                return "detection"
            if any(k.startswith("downsample_layers") for k in keys):
                return "classification"
            if any(k.startswith("seghead") or k.startswith("layer3_P") for k in keys):
                return "segmentation"
        return None

    @staticmethod
    def _state_from(obj):
        import torch

        if isinstance(obj, torch.nn.Module):
            return obj.state_dict()
        if isinstance(obj, dict):
            for k in ("model_state_dict", "model", "state_dict"):
                if k in obj and isinstance(obj[k], dict):
                    return obj[k]
            return obj
        raise ValueError("Unsupported checkpoint format")

    @classmethod
    def _build_seg(cls, obj, info: ModelInfo, dev):
        import torch

        if isinstance(obj, torch.nn.Module):
            model = obj.to(dev)
        else:
            n = len(info.class_names)
            factory = repo_mod.seg_model_factory(info.model_variant)
            model = factory(class_num=n, input_width=info.image_width, input_height=info.image_height,
                            input_channel=info.input_channel, use_softmax=info.use_softmax, augment=False).to(dev)
            model.load_state_dict(cls._state_from(obj), strict=False)
        if hasattr(model, "augment"):
            model.augment = False
        if hasattr(model, "use_softmax"):
            model.use_softmax = info.use_softmax
        return model

    @classmethod
    def _build_det(cls, obj, info: ModelInfo, dev):
        import torch

        if isinstance(obj, torch.nn.Module):
            return obj.to(dev)
        state = cls._state_from(obj)
        factory = repo_mod.det_model_factory(info.model_variant)
        model = factory(class_num=len(info.class_names), input_Channel=info.input_channel).to(dev)
        try:
            model.load_state_dict(state, strict=True)
        except Exception:
            # variant mismatch: try the other sizes
            loaded = False
            for v in ("nano", "small", "medium", "large"):
                try:
                    model = repo_mod.det_model_factory(v)(class_num=len(info.class_names), input_Channel=3).to(dev)
                    model.load_state_dict(state, strict=True)
                    info.model_variant = v
                    loaded = True
                    break
                except Exception:
                    continue
            if not loaded:
                raise
        return model

    @classmethod
    def _build_cls(cls, obj, info: ModelInfo, dev):
        import torch

        if isinstance(obj, torch.nn.Module):
            return obj.to(dev)
        state = cls._state_from(obj)
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        n = len(info.class_names)
        last_err = None
        for v in [info.model_variant] + [x for x in ("nano", "small", "medium", "large") if x != info.model_variant]:
            try:
                model = repo_mod.cls_model_factory(v)(class_num=n).to(dev)
                model.load_state_dict(state, strict=True)
                info.model_variant = v
                return model
            except Exception as ex:
                last_err = ex
        raise ValueError(f"Could not load classification weights: {last_err}")

    # ------------------------------------------------------------------ prediction
    def _prepare(self, image_bgr: np.ndarray, roi: list[int] | None):
        import torch

        H, W = image_bgr.shape[:2]
        if roi and self.info.crop_roi:
            x, y, w, h = [int(v) for v in roi[:4]]
            w, h = min(w, W - x), min(h, H - y)
            if w <= 0 or h <= 0:
                x, y, w, h = 0, 0, W, H
        else:
            x, y, w, h = 0, 0, W, H
        crop = image_bgr[y:y + h, x:x + w]
        resized = _resize_img(crop, (self.info.image_width, self.info.image_height))
        t = torch.from_numpy(np.ascontiguousarray(resized)).permute(2, 0, 1).float().div_(255.0)[None]
        return t.to(self.device), (x, y, w, h)

    def predict(self, image_bgr: np.ndarray, roi: list[int] | None = None) -> dict:
        import torch

        x, (rx, ry, rw, rh) = self._prepare(image_bgr, roi)
        with torch.no_grad():
            out = self.model(x)
        if self.info.task == "segmentation":
            if isinstance(out, (list, tuple)):
                logits = out[1] if len(out) > 1 else out[0]
                probs = torch.softmax(logits, 1) if self.info.use_softmax else torch.sigmoid(logits)
            else:
                probs = out
                # raw logits guard (full model with augment flag missing)
                if probs.min() < 0 or probs.max() > 1:
                    probs = torch.softmax(probs, 1) if self.info.use_softmax else torch.sigmoid(probs)
            p = probs[0].cpu().numpy()  # [C, h, w]
            p_roi = np.stack([cv2.resize(c, (rw, rh), interpolation=cv2.INTER_LINEAR) for c in p]) if (rw, rh) != (
                p.shape[2], p.shape[1]) else p
            return {"task": "segmentation", "probs": p_roi.astype(np.float32), "roi": [rx, ry, rw, rh],
                    "image_size": (image_bgr.shape[1], image_bgr.shape[0])}
        if self.info.task == "detection":
            return {"task": "detection", "raw": out.detach().cpu(), "roi": [rx, ry, rw, rh],
                    "image_size": (image_bgr.shape[1], image_bgr.shape[0])}
        logits = out[0] if not isinstance(out, (list, tuple)) else out[0][0]
        probs = torch.softmax(logits.float(), 0).cpu().numpy()
        return {"task": "classification", "probs": probs, "top": int(probs.argmax()),
                "roi": [rx, ry, rw, rh], "image_size": (image_bgr.shape[1], image_bgr.shape[0])}

    # ------------------------------------------------------------------ post-processing
    def seg_masks(self, pred: dict, thresholds: dict | None = None, min_area: int = 0) -> dict[str, np.ndarray]:
        """-> {defect_class_name: uint8 mask at full image size}"""
        probs = pred["probs"]
        rx, ry, rw, rh = pred["roi"]
        W, H = pred["image_size"]
        names = self.info.class_names
        thresholds = thresholds or {}
        out: dict[str, np.ndarray] = {}
        if self.info.use_softmax:
            arg = probs.argmax(0)
            maxp = probs.max(0)
            for k, name in enumerate(names):
                if k == 0 and name.lower() == "background":
                    continue
                thr = float(thresholds.get(name, 0.5))
                m = ((arg == k) & (maxp >= thr)).astype(np.uint8)
                out[name] = m
        else:
            for k, name in enumerate(names):
                thr = float(thresholds.get(name, 0.5))
                out[name] = (probs[k] >= thr).astype(np.uint8)
        full: dict[str, np.ndarray] = {}
        for name, m in out.items():
            if min_area > 1 and m.any():
                n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
                small = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] < min_area]
                if small:
                    m[np.isin(labels, small)] = 0
            if not m.any():
                continue
            canvas = np.zeros((H, W), dtype=np.uint8)
            canvas[ry:ry + rh, rx:rx + rw] = m
            full[name] = canvas
        return full

    def det_boxes(self, pred: dict, conf_threshold: float = 0.25, nms_iou: float = 0.45) -> list[dict]:
        """-> [{"class_name", "class_idx", "score", "bbox": [x, y, w, h]}] in full-image coordinates"""
        import torch

        raw = pred["raw"]
        rx, ry, rw, rh = pred["roi"]
        if self._det_utils is not None:
            outputs = self._det_utils["non_max_suppression"](raw, conf_threshold=conf_threshold, iou_threshold=nms_iou)
        else:
            outputs = _fallback_nms(raw, conf_threshold, nms_iou)
        det = outputs[0]
        sx, sy = rw / self.info.image_width, rh / self.info.image_height
        boxes = []
        for row in det.cpu().numpy():
            x1, y1, x2, y2, score, cls_idx = row[:6]
            x1, x2 = x1 * sx + rx, x2 * sx + rx
            y1, y2 = y1 * sy + ry, y2 * sy + ry
            w, h = x2 - x1, y2 - y1
            if w <= 0 or h <= 0:
                continue
            idx = int(cls_idx)
            boxes.append({"class_name": self.info.class_names[idx] if idx < len(self.info.class_names) else str(idx),
                          "class_idx": idx, "score": float(score),
                          "bbox": [int(round(x1)), int(round(y1)), int(round(w)), int(round(h))]})
        return boxes


def _fallback_nms(prediction, conf_threshold: float, iou_threshold: float):
    import torch
    import torchvision

    nc = prediction.shape[1] - 4
    outputs = []
    for x in prediction:
        x = x.transpose(0, 1)  # [A, 4+nc]
        box, cls = x[:, :4], x[:, 4:4 + nc]
        conf, j = cls.max(1, keepdim=True)
        keep = conf.view(-1) > conf_threshold
        box, conf, j = box[keep], conf[keep], j[keep]
        if not box.shape[0]:
            outputs.append(torch.zeros((0, 6)))
            continue
        xyxy = torch.cat([box[:, :2] - box[:, 2:] / 2, box[:, :2] + box[:, 2:] / 2], 1)
        i = torchvision.ops.batched_nms(xyxy, conf.view(-1), j.view(-1), iou_threshold)[:300]
        outputs.append(torch.cat([xyxy[i], conf[i], j[i].float()], 1))
    return outputs


def load_image_roi_map(folder: str) -> dict[str, list[int]]:
    """ROI per image basename from an annotations.json in the folder (if any)."""
    from ..core.annotations import discover_annotation_files

    found = discover_annotation_files(folder)
    if not found:
        return {}
    try:
        with open(found[0], "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        out = {}
        for im in data.get("images", []):
            roi = im.get("roi")
            if isinstance(roi, (list, tuple)) and len(roi) >= 4:
                out[os.path.basename(str(im.get("file_name", "")).replace("\\", "/")).lower()] = [int(v) for v in roi[:4]]
        return out
    except Exception:
        return {}


# ----------------------------------------------------------------------------
# prediction -> annotation records (shared by the Inference tab and the CLI)
# ----------------------------------------------------------------------------
def result_from_prediction(predictor: "Predictor", pred: dict, width: int, height: int,
                           name_to_id: dict, id_to_name: dict, params: dict) -> dict:
    """Convert a raw prediction into {"annotations": [...], "class_id", "score", "summary", "probs"}.

    params: thresholds (dict class->thr), min_area, conf, nms
    """
    from ..core.annotations import AnnotationStore

    res = {"annotations": [], "class_id": None, "score": None, "summary": "", "probs": None}
    if pred["task"] == "segmentation":
        masks = predictor.seg_masks(pred, params.get("thresholds") or {}, int(params.get("min_area", 0)))
        layers = {name_to_id[n]: m for n, m in masks.items() if n in name_to_id}
        anns = AnnotationStore.layers_to_annotations(layers, split_instances=True)
        probs = pred["probs"]
        rx, ry, rw, rh = pred["roi"]
        for a in anns:
            x, y, w, h = a["bbox"]
            k = predictor.info.class_names.index(id_to_name[a["category_id"]])
            sub = probs[k, max(0, y - ry):max(0, y - ry) + h, max(0, x - rx):max(0, x - rx) + w]
            a["score"] = round(float(sub.max()), 4) if sub.size else 0.0
        res["annotations"] = anns
    elif pred["task"] == "detection":
        boxes = predictor.det_boxes(pred, float(params.get("conf", 0.25)), float(params.get("nms", 0.45)))
        anns = []
        for b in boxes:
            cid = name_to_id.get(b["class_name"])
            if cid is None:
                continue
            try:
                a = AnnotationStore.make_box_annotation(cid, b["bbox"], width, height)
            except ValueError:
                continue
            a["score"] = round(b["score"], 4)
            anns.append(a)
        res["annotations"] = anns
    else:
        top = int(pred["top"])
        name = predictor.info.class_names[top]
        res["class_id"] = name_to_id.get(name)
        res["score"] = float(pred["probs"][top])
        res["probs"] = {predictor.info.class_names[k]: float(v) for k, v in enumerate(pred["probs"])}
        res["summary"] = f"{name} ({res['score'] * 100:.1f}%)"
        return res
    counts: dict[int, int] = {}
    for a in res["annotations"]:
        counts[a["category_id"]] = counts.get(a["category_id"], 0) + 1
    empty = "OK (no defect)" if pred["task"] == "segmentation" else "no detection"
    res["summary"] = ", ".join(f"{id_to_name[c]}: {n}" for c, n in counts.items()) or empty
    return res


def draw_result_overlay(img: np.ndarray, rec, res: dict, id_to_name: dict, id_to_color: dict) -> np.ndarray:
    """Overlay predicted masks / boxes / class text on a copy of the BGR image."""
    from ..core import rle

    ov = img.copy()
    for a in res.get("annotations", []):
        color = id_to_color.get(a["category_id"], (0, 255, 0))
        bgr = (color[2], color[1], color[0])
        x, y, w, h = a["bbox"]
        if a.get("shape_type") == "box":
            cv2.rectangle(ov, (x, y), (x + w, y + h), bgr, 2)
        else:
            m = rle.decode(a["segmentation"], rec.height, rec.width)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, bgr, 2)
        label = id_to_name.get(a["category_id"], "?")
        if a.get("score") is not None:
            label += f" {a['score']:.2f}"
        cv2.putText(ov, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv2.LINE_AA)
    if res.get("class_id") is not None:
        cv2.putText(ov, res.get("summary", ""), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    rx, ry, rw, rh = rec.effective_roi()
    cv2.rectangle(ov, (rx, ry), (rx + rw, ry + rh), (0, 220, 255), 1)
    return ov


def build_prediction_store(predictor: "Predictor", folder: str, recursive: bool = False, use_roi: bool = True,
                           label_colors: dict | None = None):
    """AnnotationStore with one record per image of the folder and categories = model classes."""
    from ..core.annotations import (AnnotationStore, ImageRecord, Category, DEFAULT_COLORS, scan_images,
                                    read_image_size)

    store = AnnotationStore()
    store.info = {"description": "QibVision predictions", "version": "1.0", "model": predictor.info.source}
    label_colors = label_colors or {}
    for i, name in enumerate(predictor.info.defect_classes()):
        store.categories.append(Category(id=i + 1, name=name,
                                         color=label_colors.get(name, DEFAULT_COLORS[i % len(DEFAULT_COLORS)])))
    if os.path.isfile(folder):
        rel_paths = [os.path.basename(folder)]
        folder = os.path.dirname(folder)
    else:
        rel_paths = scan_images(folder, recursive)
    store.image_dir = folder
    store.json_path = os.path.join(folder, "predictions.json")
    rois = load_image_roi_map(folder) if use_roi else {}
    for i, rel in enumerate(rel_paths):
        abs_path = os.path.join(folder, rel.replace("/", os.sep))
        try:
            w, h = read_image_size(abs_path)
        except Exception:
            continue
        roi = rois.get(os.path.basename(rel).lower(), [0, 0, w, h])
        store.images.append(ImageRecord(id=i + 1, file_name=rel, width=w, height=h, roi=roi, path=abs_path))
    store._rebuild_index()
    return store


def predict_cli(argv=None) -> int:
    """Headless inference:  --predict --model m.pth --input <folder|image> [--out predictions.json] ..."""
    import argparse
    import json as _json
    import time

    ap = argparse.ArgumentParser(description="QibVision headless inference")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True, help="image folder or single image")
    ap.add_argument("--out", default="", help="output JSON (default: <folder>/predictions.json)")
    ap.add_argument("--repo", default="", help="model repository root (default: settings / bundled copy)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--recursive", action="store_true")
    ap.add_argument("--no-roi", action="store_true", help="ignore the ROI stored in annotations.json")
    ap.add_argument("--threshold", type=float, default=0.5, help="segmentation probability threshold")
    ap.add_argument("--min-area", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--overlays", action="store_true", help="also write <folder>/predictions_overlay/*.jpg")
    ap.add_argument("--csv", action="store_true", help="also write <folder>/predictions.csv")
    args = ap.parse_args(argv)

    from ..core.settings import Settings
    from ..core.annotations import hex_to_rgb

    repo = args.repo or Settings().get("repo_root", "")
    predictor = Predictor.load(args.model, repo, args.device)
    print(f"model: {predictor.info.task} {predictor.info.class_names} {predictor.info.image_width}x{predictor.info.image_height}")
    store = build_prediction_store(predictor, args.input, args.recursive, not args.no_roi)
    name_to_id = {c.name: c.id for c in store.categories}
    id_to_name = {c.id: c.name for c in store.categories}
    id_to_color = {c.id: hex_to_rgb(c.color) for c in store.categories}
    params = {"thresholds": {n: args.threshold for n in name_to_id}, "min_area": args.min_area,
              "conf": args.conf, "nms": args.nms}
    overlay_dir = os.path.join(store.image_dir, "predictions_overlay") if args.overlays else None
    rows = []
    t0 = time.time()
    for i, rec in enumerate(store.images):
        img = read_image_bgr(rec.path)
        rec.width, rec.height = int(img.shape[1]), int(img.shape[0])
        pred = predictor.predict(img, rec.effective_roi() if not args.no_roi else None)
        res = result_from_prediction(predictor, pred, rec.width, rec.height, name_to_id, id_to_name, params)
        rec.annotations = res["annotations"]
        rec.class_id = res["class_id"]
        rows.append((rec.file_name, res["summary"]))
        print(f"[{i + 1}/{len(store.images)}] {rec.file_name}: {res['summary']}")
        if overlay_dir:
            os.makedirs(overlay_dir, exist_ok=True)
            ov = draw_result_overlay(img, rec, res, id_to_name, id_to_color)
            cv2.imwrite(os.path.join(overlay_dir, os.path.splitext(rec.basename)[0] + ".jpg"), ov)
    out = args.out or store.json_path
    store.save(out, pretty=False)
    print(f"saved {out}  ({len(store.images)} images, {time.time() - t0:.1f}s)")
    if args.csv:
        import csv

        csv_path = os.path.splitext(out)[0] + ".csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file_name", "result"])
            w.writerows(rows)
        print(f"saved {csv_path}")
    return 0
