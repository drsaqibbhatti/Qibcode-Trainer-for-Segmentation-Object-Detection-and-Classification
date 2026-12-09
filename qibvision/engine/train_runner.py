"""Training runner (run as a subprocess by the Training tab, or standalone from the command line).

    python -m qibvision.engine.train_runner --config run_config.json

The loops mirror the HVS repository scripts (seg_train_PID_V3.py, objTrain.py, cls_train.py) and
use the repository's own model definitions / losses, so the produced .pth files are compatible
with the existing evaluation and export (dsmpack / dcmpack / dom) scripts.

Progress is reported on stdout as lines starting with ``@@HVS `` followed by JSON.
"""
from __future__ import annotations

import argparse
import base64
import datetime
import io
import json
import os
import random
import sys
import time
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_PKG_PARENT = os.path.dirname(os.path.dirname(_HERE))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

import numpy as np  # noqa: E402

from qibvision.engine import repo as repo_mod  # noqa: E402
from qibvision.engine.datasets import (load_entries, split_samples, SegTorchDataset, DetTorchDataset,  # noqa: E402
                                             ClsTorchDataset, det_collate)

STOP_FILE_NAME = "STOP"


# ----------------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------------
_LOG_FILE = None


def _emit(line: str) -> None:
    out = sys.stdout
    if out is not None:
        try:
            out.write(line + "\n")
            out.flush()
        except Exception:
            pass
    if _LOG_FILE is not None:
        try:
            _LOG_FILE.write(line + "\n")
            _LOG_FILE.flush()
        except Exception:
            pass


def set_log_file(path: str) -> None:
    global _LOG_FILE
    try:
        _LOG_FILE = open(path, "a", encoding="utf-8")
    except Exception:
        _LOG_FILE = None


def log(msg: str = "") -> None:
    _emit(str(msg))


def report(**payload) -> None:
    _emit("@@HVS " + json.dumps(payload, default=str))


def stop_requested(run_dir: str) -> bool:
    return os.path.isfile(os.path.join(run_dir, STOP_FILE_NAME))


def make_run_dir(output_dir: str, run_name: str) -> str:
    base = os.path.join(output_dir, run_name)
    os.makedirs(base, exist_ok=True)
    existing = [d for d in os.listdir(base) if d.startswith("run_") and os.path.isdir(os.path.join(base, d))]
    nums = []
    for d in existing:
        try:
            nums.append(int(d.split("_")[1]))
        except Exception:
            pass
    run_dir = os.path.join(base, f"run_{max(nums, default=0) + 1}")
    os.makedirs(run_dir, exist_ok=False)
    return run_dir


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name: str):
    import torch

    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        log("[warn] CUDA requested but not available - using CPU")
        return torch.device("cpu")
    return torch.device(name)


def save_metrics(run_dir: str, rows: list[dict]) -> None:
    if not rows:
        return
    import csv

    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(run_dir, "training_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        epochs = [r["epoch"] for r in rows]
        for title, cols, fname in (("Accuracy / IoU", [k for k in keys if "acc" in k.lower() or "iou" in k.lower()],
                                    "accuracy_plot.png"),
                                   ("Loss", [k for k in keys if "loss" in k.lower() or "cost" in k.lower()],
                                    "loss_plot.png")):
            cols = [c for c in cols if c != "epoch"]
            if not cols:
                continue
            plt.figure(figsize=(10, 6))
            for c in cols:
                plt.plot(epochs, [r.get(c, np.nan) for r in rows], label=c)
            plt.xlabel("Epoch")
            plt.title(title)
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(run_dir, fname))
            plt.close()
    except Exception as ex:  # pragma: no cover
        log(f"[warn] could not plot metrics: {ex}")


def write_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def save_label_verification(run_dir: str, images_bgr: list, overlays: list, names: list) -> None:
    import cv2

    out = os.path.join(run_dir, "label_verification")
    os.makedirs(out, exist_ok=True)
    for i, (img, ov, name) in enumerate(zip(images_bgr, overlays, names)):
        cv2.imwrite(os.path.join(out, f"sample_{i}_{name}.jpg"), ov)


def tensor_to_bgr(img_t) -> np.ndarray:
    arr = (img_t.detach().cpu().float().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return np.ascontiguousarray(arr)


PALETTE = [(0, 255, 0), (0, 255, 255), (255, 0, 0), (0, 165, 255), (128, 0, 128), (255, 255, 0),
           (255, 0, 255), (0, 128, 128), (255, 165, 0), (165, 42, 42)]


# ----------------------------------------------------------------------------
# dataset building shared by all tasks
# ----------------------------------------------------------------------------
def build_samples(cfg: dict):
    train_entries = cfg.get("train") or []
    val_entries = cfg.get("val") or []
    if not train_entries:
        raise ValueError("No training datasets configured.")
    train_samples, found_classes = load_entries(train_entries, include_inactive=cfg.get("include_inactive", False), log=log)
    if val_entries:
        val_samples, val_classes = load_entries(val_entries, include_inactive=cfg.get("include_inactive", False), log=log)
        for c in val_classes:
            if c not in found_classes:
                found_classes.append(c)
    else:
        ratio = float(cfg.get("val_split", 0.2) or 0.2)
        train_samples, val_samples = split_samples(train_samples, ratio, int(cfg.get("seed", 777)))
        log(f"[data] auto split: {len(train_samples)} train / {len(val_samples)} val (ratio {ratio})")
    classes = cfg.get("classes") or found_classes
    missing = [c for c in classes if c not in found_classes]
    if missing:
        raise ValueError(f"Selected classes not present in the datasets: {missing}. Available: {found_classes}")
    if len(classes) != len(set(classes)):
        raise ValueError("Duplicate class names in the class list.")
    return train_samples, val_samples, list(classes)


# ----------------------------------------------------------------------------
# segmentation
# ----------------------------------------------------------------------------
def train_segmentation(cfg: dict, run_dir: str) -> dict:
    import cv2
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    seg = cfg.get("seg", {})
    use_softmax = bool(seg.get("use_softmax", True))
    W, H = int(cfg["image_width"]), int(cfg["image_height"])
    device = pick_device(cfg.get("device", "auto"))
    log(f"Device: {device}")

    train_samples, val_samples, classes = build_samples(cfg)
    if use_softmax and any(c.lower() == "background" for c in classes):
        raise ValueError("'Background' must not be a selected class in softmax mode (it is added automatically).")
    priority = seg.get("priority") or list(classes)
    if sorted(priority) != sorted(classes):
        raise ValueError(f"Softmax priority must contain exactly the selected classes.\n"
                         f"classes={classes}\npriority={priority}")
    common = dict(class_names=classes, width=W, height=H, use_softmax=use_softmax, priority=priority,
                  crop_roi=bool(cfg.get("crop_roi", True)), roi_shift=cfg.get("roi_shift"),
                  include_empty=bool(cfg.get("include_empty", True)))
    train_ds = SegTorchDataset(train_samples, augment=cfg.get("augment"), training=True, **common)
    val_ds = SegTorchDataset(val_samples, augment=None, training=False, **common)
    if len(train_ds) == 0:
        raise ValueError("Training dataset has 0 usable samples.")
    if len(val_ds) == 0:
        raise ValueError("Validation dataset has 0 usable samples.")
    model_classes = train_ds.model_class_names()
    log(f"Model classes ({len(model_classes)}): {model_classes}")
    log(f"Train counts: {train_ds.class_counts()}")
    log(f"Val counts:   {val_ds.class_counts()}")

    batch = int(cfg.get("batch_size", 8))
    workers = int(cfg.get("num_workers", 0))
    # a last batch of size 1 breaks BatchNorm in train mode -> drop it only in that case
    drop_last = (len(train_ds) % batch == 1) and len(train_ds) > batch
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=drop_last, num_workers=workers,
                              persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    factory = repo_mod.seg_model_factory(cfg.get("model_variant", "small"))
    model = factory(class_num=len(model_classes), input_width=W, input_height=H, input_channel=3,
                    use_softmax=use_softmax, augment=True).to(device)
    L = repo_mod.seg_losses()
    tv = seg.get("tversky", {})
    alpha, beta, gamma = float(tv.get("alpha", 0.5)), float(tv.get("beta", 0.5)), float(tv.get("gamma", 2))
    w0, w1, w2, w3 = [float(v) for v in seg.get("loss_weights", [0.4, 7.0, 1.0, 1.0])]
    sigmoid_tversky = L["FocalTverskyLoss"](alpha=alpha, beta=beta, gamma=gamma).to(device)
    sigmoid_boundary = L["BoundaryGatedBCE"](tau=0.8).to(device)
    softmax_tversky = L["MulticlassFocalTverskyLoss"](alpha=alpha, beta=beta, gamma=gamma, ignore_background=True).to(device)
    softmax_boundary = L["BoundaryGatedCrossEntropy"](tau=0.8).to(device)
    bd_loss = L["BondaryLoss"]().to(device)
    softmax_metrics, IOU, pixel_accuracy = L["softmax_metrics"], L["IOU"], L["pixel_accuracy"]

    lr = float(cfg.get("learning_rate") or (0.003 * batch / 32))
    optimizer = torch.optim.RAdam(model.parameters(), lr=lr)
    start_epoch = 0
    best_metric = -1.0
    resume = cfg.get("resume_checkpoint") or ""
    if resume and os.path.isfile(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        if isinstance(ck, dict) and "model" in ck:
            model.load_state_dict(ck["model"], strict=False)
            opt_state = ck.get("optimizer_state") or (ck.get("optimizers") or [None])[0]
            if opt_state:
                try:
                    optimizer.load_state_dict(opt_state)
                except Exception as ex:
                    log(f"[warn] optimizer state not loaded: {ex}")
            start_epoch = int(ck.get("epoch", 0))
            log(f"Resumed from checkpoint {resume} (epoch {start_epoch})")
        elif isinstance(ck, torch.nn.Module):
            model.load_state_dict(ck.state_dict(), strict=False)
            log(f"Loaded weights from full model {resume}")
        else:
            model.load_state_dict(ck, strict=False)
            log(f"Loaded state dict {resume}")
    pretrained = cfg.get("pretrained") or ""
    if pretrained and os.path.isfile(pretrained) and not resume:
        ck = torch.load(pretrained, map_location=device, weights_only=False)
        state = ck.state_dict() if isinstance(ck, torch.nn.Module) else (ck.get("model", ck) if isinstance(ck, dict) else ck)
        res = model.load_state_dict(state, strict=False)
        log(f"Loaded pretrained weights {pretrained}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")

    epochs = int(cfg.get("epochs", 100))
    target_acc = float(cfg.get("early_stop_target", 0) or 0)
    select_best = seg.get("select_best", "val")
    run_name = cfg.get("run_name", "seg")
    build_date = str(datetime.date.today())
    model_name = f"{run_name}_PID_{build_date}"

    # label verification of first batch
    try:
        X, Y, _E = next(iter(train_loader))
        overlays, names = [], []
        for i in range(min(4, X.shape[0])):
            img = tensor_to_bgr(X[i])
            ov = img.copy()
            m = Y[i].numpy()
            for k, cname in enumerate(classes):
                cm = ((m == k + 1) if use_softmax else (m[k] > 0)).astype(np.uint8) * 255
                if cm.any():
                    cnts, _ = cv2.findContours(cm, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(ov, cnts, -1, PALETTE[k % len(PALETTE)], 2)
                cv2.putText(ov, cname, (10, 20 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.6, PALETTE[k % len(PALETTE)], 2)
            overlays.append(ov)
            names.append("train")
        save_label_verification(run_dir, [None] * len(overlays), overlays, names)
    except Exception as ex:
        log(f"[warn] label verification skipped: {ex}")

    info = {
        "task": "segmentation", "model_variant": cfg.get("model_variant", "small"), "run_name": run_name,
        "class_names": model_classes, "defect_classes": classes, "use_softmax": use_softmax,
        "softmax_priority": priority, "image_width": W, "image_height": H, "input_channel": 3,
        "crop_roi": bool(cfg.get("crop_roi", True)), "date": build_date, "best_model": None, "best_checkpoint": None,
    }
    write_json(os.path.join(run_dir, "model_info.json"), info)
    write_json(os.path.join(run_dir, "classes.json"), {"classNames": model_classes, "defectClasses": classes})
    report(type="start", total_epochs=epochs, start_epoch=start_epoch, train_samples=len(train_ds),
           val_samples=len(val_ds), classes=model_classes)

    rows = []
    best_model_path = best_ckpt_path = None
    total_time = 0.0
    last_epoch = start_epoch
    for epoch in range(start_epoch, epochs):
        if stop_requested(run_dir):
            log("Stop requested - finishing.")
            break
        t0 = time.time()
        model.train()
        costs, accs, paccs = [], [], []
        nb = len(train_loader)
        for bi, (X, Y, E) in enumerate(train_loader):
            X = X.to(device)
            E = E.to(device).float()
            Y = Y.to(device).long() if use_softmax else Y.to(device).float()
            p_head, output, d_head = model(X)
            l1 = bd_loss(d_head, E)
            if use_softmax:
                l0 = 0.5 * F.cross_entropy(p_head, Y) + 0.5 * softmax_tversky(p_head, Y)
                l2 = 0.5 * F.cross_entropy(output, Y) + 0.5 * softmax_tversky(output, Y)
                l3 = softmax_boundary(output, Y, d_head)
            else:
                l0 = 0.5 * F.binary_cross_entropy_with_logits(p_head, Y) + 0.5 * sigmoid_tversky(torch.sigmoid(p_head), Y)
                l2 = 0.5 * F.binary_cross_entropy_with_logits(output, Y) + 0.5 * sigmoid_tversky(torch.sigmoid(output), Y)
                l3 = sigmoid_boundary(output, Y, d_head)
            loss = w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            costs.append(float(loss.detach().cpu()))
            with torch.no_grad():
                if use_softmax:
                    acc, pacc = softmax_metrics(Y.detach(), output.detach(), num_classes=len(model_classes),
                                                ignore_background=True)
                else:
                    prob = torch.sigmoid(output).detach().cpu().numpy()
                    acc = IOU(Y.detach().cpu().numpy(), prob)
                    pacc = pixel_accuracy(Y.detach().cpu().numpy(), prob, threshold=0.5)
            accs.append(float(acc))
            paccs.append(float(pacc))
            if bi % max(1, nb // 20) == 0 or bi == nb - 1:
                report(type="batch", epoch=epoch + 1, batch=bi + 1, total=nb, loss=float(np.mean(costs)),
                       acc=float(np.mean(accs)))
            if stop_requested(run_dir):
                break
        avg_cost, avg_acc, avg_pacc = float(np.mean(costs)), float(np.mean(accs)), float(np.mean(paccs))

        model.eval()
        vcosts, vaccs = [], []
        with torch.no_grad():
            for X, Y, E in val_loader:
                X = X.to(device)
                E = E.to(device).float()
                Y = Y.to(device).long() if use_softmax else Y.to(device).float()
                p_head, output, d_head = model(X)
                l1 = bd_loss(d_head, E)
                if use_softmax:
                    l0 = 0.5 * F.cross_entropy(p_head, Y) + 0.5 * softmax_tversky(p_head, Y)
                    l2 = 0.5 * F.cross_entropy(output, Y) + 0.5 * softmax_tversky(output, Y)
                    l3 = softmax_boundary(output, Y, d_head)
                    acc, _ = softmax_metrics(Y, output, num_classes=len(model_classes), ignore_background=True)
                else:
                    l0 = 0.5 * F.binary_cross_entropy_with_logits(p_head, Y) + 0.5 * sigmoid_tversky(torch.sigmoid(p_head), Y)
                    l2 = 0.5 * F.binary_cross_entropy_with_logits(output, Y) + 0.5 * sigmoid_tversky(torch.sigmoid(output), Y)
                    l3 = sigmoid_boundary(output, Y, d_head)
                    acc = IOU(Y.cpu().numpy(), torch.sigmoid(output).cpu().numpy())
                vcosts.append(float((w0 * l0 + w1 * l1 + w2 * l2 + w3 * l3).cpu()))
                vaccs.append(float(acc))
        val_cost, val_acc = float(np.mean(vcosts)), float(np.mean(vaccs))
        dt = time.time() - t0
        total_time += dt
        last_epoch = epoch + 1
        log(f"Epoch {epoch + 1}/{epochs}  train loss {avg_cost:.6f} acc {avg_acc:.6f} pix {avg_pacc:.6f} | "
            f"val loss {val_cost:.6f} acc {val_acc:.6f} | {dt:.1f}s")
        row = {"epoch": epoch + 1, "train_loss": avg_cost, "train_acc": avg_acc, "train_pixel_acc": avg_pacc,
               "val_loss": val_cost, "val_acc": val_acc, "lr": lr, "time_s": round(dt, 1)}
        rows.append(row)
        report(type="epoch", epoch=epoch + 1, total_epochs=epochs, metrics=row)

        metric = val_acc if select_best == "val" else avg_acc
        if metric > best_metric:
            for p in (best_model_path, best_ckpt_path):
                if p and os.path.exists(p):
                    os.remove(p)
            best_metric = metric
            tag = f"_Acc_{metric:.9f}_loss_{avg_cost:.9f}_E{epoch + 1}_W{W}_H{H}.pth"
            best_model_path = os.path.join(run_dir, f"{model_name}{tag}")
            best_ckpt_path = os.path.join(run_dir, f"{model_name}_checkpoint{tag}")
            torch.save(model, best_model_path)
            torch.save({"model": model.state_dict(), "optimizers": [optimizer.state_dict()], "schedulers": None,
                        "epoch": epoch + 1, "best_train_acc": avg_acc, "class_names": model_classes,
                        "image_width": W, "image_height": H, "use_softmax": use_softmax}, best_ckpt_path)
            info["best_model"] = best_model_path
            info["best_checkpoint"] = best_ckpt_path
            info["best_metric"] = metric
            info["best_epoch"] = epoch + 1
            write_json(os.path.join(run_dir, "model_info.json"), info)
            report(type="best", path=best_model_path, metric=metric, epoch=epoch + 1)
        if epoch % 2 == 0:
            save_metrics(run_dir, rows)
        if target_acc and avg_acc > target_acc:
            log(f"Target accuracy {target_acc} reached at epoch {epoch + 1}")
            break

    last_path = os.path.join(run_dir, f"{model_name}_last_E{last_epoch}_W{W}_H{H}.pth")
    torch.save(model, last_path)
    save_metrics(run_dir, rows)
    info["last_model"] = last_path
    info["total_training_time_s"] = round(total_time, 1)
    write_json(os.path.join(run_dir, "model_info.json"), info)
    return info


# ----------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------
def train_detection(cfg: dict, run_dir: str) -> dict:
    import cv2
    import torch
    from torch.utils.data import DataLoader

    det = cfg.get("det", {})
    W, H = int(cfg["image_width"]), int(cfg["image_height"])
    if W % 32 or H % 32:
        raise ValueError("Detection input width/height must be divisible by 32.")
    device = pick_device(cfg.get("device", "auto"))
    use_cuda = device.type == "cuda"
    log(f"Device: {device}")
    train_samples, val_samples, classes = build_samples(cfg)
    common = dict(class_names=classes, width=W, height=H, crop_roi=bool(cfg.get("crop_roi", True)),
                  roi_shift=cfg.get("roi_shift"), include_empty=bool(cfg.get("include_empty", True)))
    train_ds = DetTorchDataset(train_samples, augment=cfg.get("augment"), training=True, **common)
    val_ds = DetTorchDataset(val_samples, augment=None, training=False, **common)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Train or validation dataset has 0 usable samples.")
    log(f"Classes: {classes}")
    log(f"Train counts: {train_ds.class_counts()}")
    log(f"Val counts:   {val_ds.class_counts()}")
    batch = int(cfg.get("batch_size", 8))
    workers = int(cfg.get("num_workers", 0))
    drop_last = (len(train_ds) % batch == 1) and len(train_ds) > batch
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True, drop_last=drop_last, collate_fn=det_collate,
                              num_workers=workers, persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=det_collate, num_workers=0)

    factory = repo_mod.det_model_factory(cfg.get("model_variant", "nano"))
    model = factory(class_num=len(classes), input_Channel=3).to(device)
    U = repo_mod.det_utils()
    loss_fn = U["ComputeLoss"](model, params={"cls": float(det.get("w_cls", 0.5)), "box": float(det.get("w_box", 12.5)),
                                              "dfl": float(det.get("w_dfl", 2.5))})
    lr = float(cfg.get("learning_rate") or 0.001)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    except Exception:  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
    start_epoch = 0
    resume = cfg.get("resume_checkpoint") or ""
    if resume and os.path.isfile(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        if isinstance(ck, dict) and "model_state_dict" in ck:
            model.load_state_dict(ck["model_state_dict"])
            try:
                optimizer.load_state_dict(ck["optimizer_state_dict"])
            except Exception as ex:
                log(f"[warn] optimizer state not loaded: {ex}")
            start_epoch = int(ck.get("epoch", -1)) + 1
        else:
            model.load_state_dict(ck if not isinstance(ck, dict) or "model" not in ck else ck["model"], strict=False)
        log(f"Resumed from {resume} (start epoch {start_epoch})")
    pretrained = cfg.get("pretrained") or ""
    if pretrained and os.path.isfile(pretrained) and not resume:
        ck = torch.load(pretrained, map_location=device, weights_only=False)
        state = ck.get("model_state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck.state_dict()
        res = model.load_state_dict(state, strict=False)
        log(f"Loaded pretrained {pretrained}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    ema = U["EMA"](model)
    pixel_iou_from_nms = U["pixel_iou_from_nms"]
    clip_gradients = U["clip_gradients"]

    epochs = int(cfg.get("epochs", 100))
    target_iou = float(det.get("target_iou", cfg.get("early_stop_target", 0) or 0) or 0)
    run_name = cfg.get("run_name", "det")
    build_date = str(datetime.date.today())
    ckpt_dir = os.path.join(run_dir, "Checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    label_names = {i: n for i, n in enumerate(classes)}
    write_json(os.path.join(run_dir, "classes.json"), {"classNames": classes, "labelNames": label_names})
    info = {"task": "detection", "model_variant": cfg.get("model_variant", "nano"), "run_name": run_name,
            "class_names": classes, "image_width": W, "image_height": H, "input_channel": 3,
            "crop_roi": bool(cfg.get("crop_roi", True)), "date": build_date, "best_model": None,
            "conf_threshold": float(det.get("conf_threshold", 0.25)), "nms_iou_threshold": float(det.get("nms_iou", 0.45))}
    write_json(os.path.join(run_dir, "model_info.json"), info)

    # label verification
    try:
        imgs, tgts = next(iter(train_loader))
        overlays = []
        for i in range(min(4, len(imgs))):
            ov = tensor_to_bgr(imgs[i])
            for box, lab in zip(tgts[i]["boxes"], tgts[i]["labels"]):
                cx, cy, bw, bh = box.tolist()
                x1, y1 = int((cx - bw / 2) * W), int((cy - bh / 2) * H)
                x2, y2 = int((cx + bw / 2) * W), int((cy + bh / 2) * H)
                cv2.rectangle(ov, (x1, y1), (x2, y2), PALETTE[int(lab) % len(PALETTE)], 2)
                cv2.putText(ov, classes[int(lab)], (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            PALETTE[int(lab) % len(PALETTE)], 1)
            overlays.append(ov)
        save_label_verification(run_dir, [None] * len(overlays), overlays, ["train"] * len(overlays))
    except Exception as ex:
        log(f"[warn] label verification skipped: {ex}")

    report(type="start", total_epochs=epochs, start_epoch=start_epoch, train_samples=len(train_ds),
           val_samples=len(val_ds), classes=classes)
    rows = []
    best_iou = -1.0
    best_path = best_onnx = best_dom = None
    last_epoch = start_epoch
    for epoch in range(start_epoch, epochs):
        if stop_requested(run_dir):
            log("Stop requested - finishing.")
            break
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        iou_sum = 0.0
        gt_count = 0
        nb = len(train_loader)
        for bi, (images, targets) in enumerate(train_loader):
            images = torch.stack([im.to(device) for im in images], 0)
            targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]
            with torch.autocast(device_type="cuda", enabled=use_cuda):
                outputs = model(images)
                loss = loss_fn(outputs, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_gradients(model, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            tr_loss += float(loss.item())
            with torch.no_grad():
                model.eval()
                ev = model(images)
                res = pixel_iou_from_nms(outputs=ev, targets=targets, width=W, height=H, visualize=False)
                iou_sum += sum(res[-2].values())
                gt_count += sum(res[-1].values())
                model.train()
            if bi % max(1, nb // 20) == 0 or bi == nb - 1:
                report(type="batch", epoch=epoch + 1, batch=bi + 1, total=nb, loss=tr_loss / (bi + 1),
                       acc=(iou_sum / gt_count if gt_count else 0.0))
            if stop_requested(run_dir):
                break
        tr_loss /= max(nb, 1)
        tr_iou = iou_sum / gt_count if gt_count else 0.0

        eval_model = ema.ema
        eval_model.eval()
        v_sum, v_cnt = 0.0, 0
        per_cls_tot, per_cls_cnt = {}, {}
        with torch.no_grad():
            for images, targets in val_loader:
                images = torch.stack([im.to(device) for im in images], 0)
                targets = [{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in t.items()} for t in targets]
                out = eval_model(images)
                res = pixel_iou_from_nms(outputs=out, targets=targets, width=W, height=H, visualize=False)
                v_sum += sum(res[-2].values())
                v_cnt += sum(res[-1].values())
                for cid, c in res[-1].items():
                    per_cls_tot[cid] = per_cls_tot.get(cid, 0.0) + res[-2].get(cid, 0.0)
                    per_cls_cnt[cid] = per_cls_cnt.get(cid, 0) + c
        model.train()
        val_iou = v_sum / v_cnt if v_cnt else 0.0
        dt = time.time() - t0
        last_epoch = epoch + 1
        row = {"epoch": epoch + 1, "train_loss": round(tr_loss, 6), "train_iou": round(tr_iou, 6),
               "val_iou": round(val_iou, 6), "time_s": round(dt, 1)}
        for cid, c in per_cls_cnt.items():
            if c > 0:
                row[f"val_{label_names.get(cid, cid)}_iou"] = round(per_cls_tot[cid] / c, 6)
        rows.append(row)
        log(f"Epoch {epoch + 1}/{epochs}  loss {tr_loss:.6f} train IoU {tr_iou:.4f} val IoU {val_iou:.4f} | {dt:.1f}s")
        report(type="epoch", epoch=epoch + 1, total_epochs=epochs, metrics=row)

        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict()},
                   os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch}.pth"))
        prev = os.path.join(ckpt_dir, f"checkpoint_epoch_{epoch - 1}.pth")
        if os.path.exists(prev):
            os.remove(prev)

        if val_iou > best_iou:
            for p in (best_path, best_onnx, best_dom):
                if p and os.path.exists(p):
                    os.remove(p)
            best_iou = val_iou
            stem = f"{run_name}_H{H}W{W}_{build_date}_E{epoch}_val_iou_{best_iou:.4f}"
            best_path = os.path.join(run_dir, stem + ".pth")
            torch.save(ema.ema.state_dict(), best_path)
            info["best_model"] = best_path
            info["best_metric"] = best_iou
            info["best_epoch"] = epoch + 1
            if cfg.get("export_onnx", True):
                try:
                    best_onnx, best_dom = export_det_onnx(ema.ema, W, H, classes, os.path.join(run_dir, stem), device)
                    info["best_onnx"] = best_onnx
                    info["best_dom"] = best_dom
                except Exception as ex:
                    log(f"[warn] ONNX export failed: {ex}")
                    best_onnx = best_dom = None
            write_json(os.path.join(run_dir, "model_info.json"), info)
            report(type="best", path=best_path, metric=best_iou, epoch=epoch + 1)
        save_metrics(run_dir, rows)
        if target_iou and val_iou >= target_iou:
            log(f"Target IoU {target_iou} reached.")
            break

    final = os.path.join(run_dir, f"{build_date}_last_epoch_{last_epoch}_val_iou_{best_iou:.4f}.pth")
    torch.save(ema.ema.state_dict(), final)
    info["last_model"] = final
    write_json(os.path.join(run_dir, "model_info.json"), info)
    save_metrics(run_dir, rows)
    return info


def export_det_onnx(model, W, H, classes, stem, device):
    import torch

    model.eval()
    dummy = torch.randn(1, 3, H, W, device=device)
    buf = io.BytesIO()
    kwargs = dict(export_params=True, opset_version=17, do_constant_folding=True,
                  input_names=["input"], output_names=["output"])
    try:
        torch.onnx.export(model, dummy, buf, dynamo=False, **kwargs)
    except TypeError:  # older torch without the dynamo flag
        buf = io.BytesIO()
        torch.onnx.export(model, dummy, buf, **kwargs)
    buf.seek(0)
    data = buf.read()
    onnx_path = stem + ".onnx"
    with open(onnx_path, "wb") as f:
        f.write(data)
    dom_path = stem + ".dom"
    with open(dom_path, "w", encoding="utf-8") as f:
        json.dump({"inputHeight": H, "inputWidth": W, "module": base64.b64encode(data).decode("ascii"),
                   "headType": "yolo8", "classNames": classes}, f)
    return onnx_path, dom_path


# ----------------------------------------------------------------------------
# classification
# ----------------------------------------------------------------------------
def train_classification(cfg: dict, run_dir: str) -> dict:
    import cv2
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    cls_cfg = cfg.get("cls", {})
    W, H = int(cfg["image_width"]), int(cfg["image_height"])
    device = pick_device(cfg.get("device", "auto"))
    log(f"Device: {device}")
    train_samples, val_samples, classes = build_samples(cfg)
    common = dict(class_names=classes, width=W, height=H, crop_roi=bool(cfg.get("crop_roi", True)),
                  roi_shift=cfg.get("roi_shift"))
    train_ds = ClsTorchDataset(train_samples, augment=cfg.get("augment"), training=True, **common)
    val_ds = ClsTorchDataset(val_samples, augment=None, training=False, **common)
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise ValueError("Train or validation dataset has 0 labeled images for the selected classes "
                         "(classification needs an image-level class label per image).")
    log(f"Classes: {classes}")
    log(f"Train counts: {train_ds.class_counts()}")
    log(f"Val counts:   {val_ds.class_counts()}")
    batch = int(cfg.get("batch_size", 16))
    workers = int(cfg.get("num_workers", 0))
    n_classes = len(classes)
    counts = torch.tensor([train_ds.class_counts()[c] for c in classes], dtype=torch.float32)
    class_weights = counts.sum() / (n_classes * counts.clamp(min=1))
    mode = cls_cfg.get("imbalance_mode", "weights")
    sampler = None
    if mode == "sampler":
        per_sample = [1.0 / max(counts[l].item(), 1.0) for l in train_ds.labels()]
        sampler = WeightedRandomSampler(per_sample, num_samples=len(per_sample), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch, drop_last=len(train_ds) >= batch, shuffle=sampler is None,
                              sampler=sampler, num_workers=workers, persistent_workers=workers > 0)
    val_loader = DataLoader(val_ds, batch_size=batch, shuffle=False, num_workers=0)

    factory = repo_mod.cls_model_factory(cfg.get("model_variant", "nano"))
    model = factory(class_num=n_classes)
    pretrained = cfg.get("pretrained") or ""
    resume = cfg.get("resume_checkpoint") or ""
    start_epoch = 1
    if pretrained and os.path.isfile(pretrained):
        ck = torch.load(pretrained, map_location="cpu", weights_only=False)
        state = ck.state_dict() if isinstance(ck, torch.nn.Module) else ck
        if isinstance(state, dict):
            state = state.get("model", state.get("state_dict", state))
        state = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
        # drop classifier head if the class count differs
        if "head.weight" in state and state["head.weight"].shape[0] != n_classes:
            state.pop("head.weight", None)
            state.pop("head.bias", None)
        res = model.load_state_dict(state, strict=False)
        log(f"Loaded pretrained {pretrained}: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}")
    model = model.to(device)
    lr = float(cfg.get("learning_rate") or 0.001)
    optimizer = torch.optim.RAdam(model.parameters(), lr=lr, weight_decay=float(cls_cfg.get("weight_decay", 1e-4)))
    if resume and os.path.isfile(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        if isinstance(ck, dict) and "model" in ck:
            model.load_state_dict(ck["model"], strict=False)
            try:
                optimizer.load_state_dict(ck["optimizers"])
            except Exception as ex:
                log(f"[warn] optimizer state not loaded: {ex}")
            start_epoch = int(ck.get("epoch", 0)) + 1
            log(f"Resumed from {resume} (epoch {start_epoch})")
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights.to(device) if mode == "weights" else None)
    epochs = int(cfg.get("epochs", 100))
    patience = int(cls_cfg.get("patience", 0) or 0)
    patience_delta = float(cls_cfg.get("patience_delta", 1e-4))
    target_acc = float(cfg.get("early_stop_target", 0) or 0)
    select_balanced = bool(cls_cfg.get("select_best_by_balanced_acc", True))
    run_name = cfg.get("run_name", "cls")
    build_date = str(datetime.date.today())
    prefix = f"{run_name}_HvsCls_{cfg.get('model_variant', 'nano')}"

    write_json(os.path.join(run_dir, "classes.json"), classes)
    info = {"task": "classification", "model_variant": cfg.get("model_variant", "nano"), "run_name": run_name,
            "class_names": classes, "image_width": W, "image_height": H, "input_channel": 3,
            "crop_roi": bool(cfg.get("crop_roi", True)), "date": build_date, "best_model": None}
    write_json(os.path.join(run_dir, "model_info.json"), info)
    try:
        X, Y = next(iter(train_loader))
        overlays = []
        for i in range(min(4, X.shape[0])):
            ov = tensor_to_bgr(X[i])
            cv2.putText(ov, classes[int(Y[i])], (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            overlays.append(ov)
        save_label_verification(run_dir, [None] * len(overlays), overlays, ["train"] * len(overlays))
    except Exception as ex:
        log(f"[warn] label verification skipped: {ex}")

    report(type="start", total_epochs=epochs, start_epoch=start_epoch - 1, train_samples=len(train_ds),
           val_samples=len(val_ds), classes=classes)
    rows = []
    best = -1.0
    best_model_path = best_ckpt_path = None
    prev_loss = None
    stall = 0
    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        if stop_requested(run_dir):
            log("Stop requested - finishing.")
            break
        t0 = time.time()
        model.train()
        tl, tc, tt = 0.0, 0, 0
        nb = len(train_loader)
        for bi, (X, Y) in enumerate(train_loader):
            X, Y = X.to(device), Y.to(device)
            out = model(X)
            loss = loss_fn(out, Y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            tl += float(loss.detach().cpu())
            tc += int((out.argmax(1) == Y).sum())
            tt += int(Y.numel())
            if bi % max(1, nb // 20) == 0 or bi == nb - 1:
                report(type="batch", epoch=epoch, batch=bi + 1, total=nb, loss=tl / (bi + 1), acc=tc / max(tt, 1))
            if stop_requested(run_dir):
                break
        tr_loss, tr_acc = tl / max(nb, 1), tc / max(tt, 1)
        model.eval()
        vl, vc, vt = 0.0, 0, 0
        pc_tot = torch.zeros(n_classes)
        pc_cor = torch.zeros(n_classes)
        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                out = model(X)
                vl += float(loss_fn(out, Y).cpu())
                pred = out.argmax(1)
                vc += int((pred == Y).sum())
                vt += int(Y.numel())
                pc_tot += torch.bincount(Y, minlength=n_classes).cpu().float()
                pc_cor += torch.bincount(Y[pred == Y], minlength=n_classes).cpu().float()
        val_loss, val_acc = vl / max(len(val_loader), 1), vc / max(vt, 1)
        present = pc_tot > 0
        recalls = pc_cor / pc_tot.clamp(min=1)
        bal_acc = float(recalls[present].mean()) if present.any() else 0.0
        score = bal_acc if select_balanced else val_acc
        dt = time.time() - t0
        last_epoch = epoch
        row = {"epoch": epoch, "train_loss": tr_loss, "train_acc": tr_acc, "val_loss": val_loss, "val_acc": val_acc,
               "val_balanced_acc": bal_acc, "time_s": round(dt, 1)}
        for c, r in zip(classes, recalls.tolist()):
            row[f"recall_{c}"] = round(r, 4)
        rows.append(row)
        log(f"Epoch {epoch}/{epochs}  train loss {tr_loss:.5f} acc {tr_acc:.4f} | val loss {val_loss:.5f} "
            f"acc {val_acc:.4f} bal {bal_acc:.4f} | {dt:.1f}s")
        report(type="epoch", epoch=epoch, total_epochs=epochs, metrics=row)
        ck = {"model": model.state_dict(), "optimizers": optimizer.state_dict(), "epoch": epoch, "best_acc": best,
              "class_names": classes, "image_width": W, "image_height": H, "input_channel": 3}
        torch.save(ck, os.path.join(run_dir, "last_checkpoint.pth"))
        if score > best:
            best = score
            tag = f"{prefix}_{build_date}_Acc_{score:.9f}_loss_{val_loss:.9f}_E{epoch}_W{W}_H{H}.pth"
            for p in (best_model_path, best_ckpt_path):
                if p and os.path.exists(p):
                    os.remove(p)
            best_model_path = os.path.join(run_dir, tag)
            best_ckpt_path = os.path.join(run_dir, tag.replace(f"{build_date}_Acc", f"{build_date}_checkpoint_Acc"))
            torch.save(model, best_model_path)
            ck["best_acc"] = best
            torch.save(ck, best_ckpt_path)
            info["best_model"] = best_model_path
            info["best_checkpoint"] = best_ckpt_path
            info["best_metric"] = best
            info["best_epoch"] = epoch
            write_json(os.path.join(run_dir, "model_info.json"), info)
            report(type="best", path=best_model_path, metric=best, epoch=epoch)
        save_metrics(run_dir, rows)
        if patience > 0:
            if prev_loss is not None and abs(prev_loss - val_loss) < patience_delta:
                stall += 1
            else:
                stall = 0
            prev_loss = val_loss
            if stall >= patience:
                log(f"Early stopping (patience {patience}) at epoch {epoch}")
                break
        if target_acc and val_acc >= target_acc:
            log(f"Target accuracy {target_acc} reached at epoch {epoch}")
            break
    info["last_checkpoint"] = os.path.join(run_dir, "last_checkpoint.pth")
    write_json(os.path.join(run_dir, "model_info.json"), info)
    return info


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
TASKS = {"segmentation": train_segmentation, "detection": train_detection, "classification": train_classification}


def run(cfg: dict) -> dict:
    task = cfg.get("task")
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}' (expected one of {list(TASKS)})")
    repo_mod.add_repo_to_path(cfg.get("repo_root"))
    set_seed(int(cfg.get("seed", 777)))
    run_dir = cfg.get("run_dir") or make_run_dir(cfg["output_dir"], cfg.get("run_name", task))
    cfg["run_dir"] = run_dir
    set_log_file(os.path.join(run_dir, "train_log.txt"))
    write_json(os.path.join(run_dir, "config_used.json"), cfg)
    report(type="run_dir", path=run_dir)
    log(f"Run directory: {run_dir}")
    info = TASKS[task](cfg, run_dir)
    report(type="done", run_dir=run_dir, best_model=info.get("best_model"), best_metric=info.get("best_metric"))
    log("Training finished.")
    return info


def main(argv=None) -> int:
    if sys.stderr is None:  # windowed frozen exe without console
        sys.stderr = open(os.devnull, "w")
    ap = argparse.ArgumentParser(description="QibVision training runner")
    ap.add_argument("--config", required=True, help="JSON config written by the Training tab")
    args = ap.parse_args(argv)
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    try:
        run(cfg)
        return 0
    except Exception as ex:
        log(traceback.format_exc())
        report(type="error", message=f"{type(ex).__name__}: {ex}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
