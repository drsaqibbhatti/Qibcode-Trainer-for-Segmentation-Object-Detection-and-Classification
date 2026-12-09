"""Access to the HVS training repository (model definitions, losses, helpers)."""
from __future__ import annotations

import importlib
import os
import sys


class RepoError(RuntimeError):
    pass


def add_repo_to_path(repo_root: str | None) -> str:
    if not repo_root or not os.path.isdir(repo_root):
        raise RepoError("Repository root is not set or does not exist. Open File > Settings and select the "
                        "folder that contains model/, dataloader/ and utils/.")
    if not os.path.isfile(os.path.join(repo_root, "model", "obj.py")):
        raise RepoError(f"'{repo_root}' does not look like the HVS repository (model/obj.py not found).")
    repo_root = os.path.abspath(repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    return repo_root


def _import(module: str, names: list[str], hint: str = "") -> dict:
    try:
        mod = importlib.import_module(module)
    except ImportError as ex:
        raise RepoError(f"Cannot import '{module}' from the repository: {ex}. {hint}") from ex
    out = {}
    for n in names:
        if not hasattr(mod, n):
            raise RepoError(f"'{module}' has no attribute '{n}' (repository version mismatch).")
        out[n] = getattr(mod, n)
    return out


def seg_model_factory(variant: str):
    fns = _import("model.hvs_seg_PIDV2", ["hvs_seg_nano", "hvs_seg_small", "hvs_seg_medium", "hvs_seg_large"])
    return fns[f"hvs_seg_{variant}"]


def seg_losses():
    return _import("utils.helper", ["FocalTverskyLoss", "MulticlassFocalTverskyLoss", "BondaryLoss",
                                    "BoundaryGatedBCE", "BoundaryGatedCrossEntropy", "softmax_metrics",
                                    "IOU", "pixel_accuracy"],
                   hint="utils/helper.py needs torch, torchvision, matplotlib and cv2.")


def det_model_factory(variant: str):
    fns = _import("model.obj", ["hvs_obj_nano", "hvs_obj_small", "hvs_obj_medium", "hvs_obj_large"])
    return fns[f"hvs_obj_{variant}"]


def det_utils():
    return _import("utils.utils2", ["ComputeLoss", "EMA", "clip_gradients", "non_max_suppression",
                                    "pixel_iou_from_nms"])


def cls_model_factory(variant: str):
    fns = _import("model.hvs_clsV1", ["hvs_cls_nano", "hvs_cls_small", "hvs_cls_medium", "hvs_cls_large"],
                  hint="model/hvs_clsV1.py needs the 'timm' package (pip install timm).")
    return fns[f"hvs_cls_{variant}"]


def ensure_seg_classes_importable():
    """Full seg models are pickled with their class path; importing registers them for torch.load."""
    for m in ("model.hvs_seg_PIDV2", "model.hvs_seg_PID"):
        try:
            importlib.import_module(m)
        except Exception:
            pass
