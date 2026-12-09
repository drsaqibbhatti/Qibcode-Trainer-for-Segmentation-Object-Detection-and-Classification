"""Copy the model repository code (model/, utils/, block/, dataloader/) into build/hvs_repo so the
frozen application is self-contained (no Python / repository needed on the target machine).

Usage:  python build/stage_repo.py [REPO_ROOT]
        REPO_ROOT defaults to the QIBVISION_REPO environment variable, then to the parent folder of
        this project (the normal layout: <repo>/qibvision/, <repo>/build/, <repo>/model/, ...).
"""
from __future__ import annotations

import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FOLDERS = ["model", "utils", "block", "dataloader"]
SKIP_EXT = {".pyc", ".zip", ".pt", ".pth", ".onnx", ".dsm", ".dcm", ".dom", ".dsmpack", ".dcmpack"}


def find_repo(start: str | None) -> str | None:
    cands = []
    if start:
        cands.append(start)
    env = os.environ.get("QIBVISION_REPO")
    if env:
        cands.append(env)
    cands += [ROOT, os.path.dirname(ROOT), os.getcwd()]
    for c in cands:
        if os.path.isfile(os.path.join(c, "model", "obj.py")) and os.path.isdir(os.path.join(c, "utils")):
            return os.path.abspath(c)
    return None


def copy_tree(src: str, dst: str) -> int:
    n = 0
    for dirpath, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        rel = os.path.relpath(dirpath, src)
        out = os.path.join(dst, rel) if rel != "." else dst
        os.makedirs(out, exist_ok=True)
        for f in files:
            if os.path.splitext(f)[1].lower() in SKIP_EXT:
                continue
            shutil.copy2(os.path.join(dirpath, f), os.path.join(out, f))
            n += 1
    return n


def main() -> int:
    repo = find_repo(sys.argv[1] if len(sys.argv) > 1 else None)
    if repo is None:
        print("ERROR: model repository not found. Pass its path:  python build/stage_repo.py D:\\path\\to\\repo")
        return 1
    target = os.path.join(HERE, "hvs_repo")
    if os.path.isdir(target):
        shutil.rmtree(target)
    total = 0
    for name in FOLDERS:
        src = os.path.join(repo, name)
        if not os.path.isdir(src):
            print(f"[warn] {name}/ not found in {repo}")
            continue
        total += copy_tree(src, os.path.join(target, name))
    with open(os.path.join(target, "README.txt"), "w", encoding="utf-8") as f:
        f.write("Model definitions, losses and helpers bundled with QibVision (copied from the training repository).\n"
                f"Source: {repo}\n")
    print(f"staged {total} files from {repo} -> {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
