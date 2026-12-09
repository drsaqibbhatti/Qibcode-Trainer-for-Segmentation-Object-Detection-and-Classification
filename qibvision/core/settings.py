"""Persistent tool settings (JSON file in the user's home directory)."""
from __future__ import annotations

import json
import os
import sys

SETTINGS_DIR = os.path.join(os.path.expanduser("~"), ".qibvision")
SETTINGS_PATH = os.path.join(SETTINGS_DIR, "settings.json")

DEFAULTS = {
    "repo_root": "",                # folder that contains model/, dataloader/, utils/ of the HVS repo
    "annotation_filename": "annotations.json",
    "autosave_on_switch": True,
    "pretty_json": False,
    "recursive_scan": False,
    "brush_size": 12,
    "mask_opacity": 0.45,
    "split_instances": True,
    "recent_folders": [],
    "recent_models": [],
    "last_training_config": {},
    "python_executable": "",        # optional interpreter used for training subprocess
}


def tool_root() -> str:
    """Folder containing the qibvision package."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundled_repo_candidates() -> list[str]:
    """Places where the installer / build script puts a copy of the model repository (model/, utils/ ...)."""
    cands = []
    if is_frozen():
        exe_dir = os.path.dirname(os.path.abspath(sys.executable))
        cands.append(os.path.join(exe_dir, "hvs_repo"))
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            cands.append(os.path.join(meipass, "hvs_repo"))
    cands.append(os.path.join(tool_root(), "hvs_repo"))
    return cands


def default_output_dir() -> str:
    if is_frozen():
        return os.path.join(os.path.expanduser("~"), "QibVision", "Trained_models")
    return ""


def detect_repo_root(start: str | None = None) -> str | None:
    """Find the HVS repository root (folder with model/ and dataloader/) near the tool."""
    candidates = []
    if start:
        candidates.append(start)
    candidates += [c for c in bundled_repo_candidates() if os.path.isdir(c)]
    here = os.path.abspath(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    candidates += [here, os.path.dirname(here), os.getcwd()]
    for base in candidates:
        for _ in range(3):
            if _looks_like_repo(base):
                return base
            parent = os.path.dirname(base)
            if parent == base:
                break
            base = parent
    return None


def _looks_like_repo(path: str) -> bool:
    return (
        os.path.isdir(os.path.join(path, "model"))
        and os.path.isfile(os.path.join(path, "model", "obj.py"))
        and os.path.isdir(os.path.join(path, "utils"))
    )


class Settings:
    def __init__(self) -> None:
        self.data = dict(DEFAULTS)
        self.load()

    def load(self) -> None:
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except Exception:
            pass
        if not self.data.get("repo_root") or not _looks_like_repo(self.data["repo_root"]):
            detected = detect_repo_root(self.data.get("repo_root") or None)
            if detected:
                self.data["repo_root"] = detected

    def save(self) -> None:
        try:
            os.makedirs(SETTINGS_DIR, exist_ok=True)
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    def get(self, key: str, default=None):
        return self.data.get(key, DEFAULTS.get(key, default))

    def set(self, key: str, value) -> None:
        self.data[key] = value
        self.save()

    def add_recent(self, key: str, value: str, limit: int = 10) -> None:
        items = [v for v in self.data.get(key, []) if v != value]
        items.insert(0, value)
        self.data[key] = items[:limit]
        self.save()

    def python_executable(self) -> str:
        exe = self.data.get("python_executable") or ""
        if exe and os.path.isfile(exe):
            return exe
        return sys.executable
