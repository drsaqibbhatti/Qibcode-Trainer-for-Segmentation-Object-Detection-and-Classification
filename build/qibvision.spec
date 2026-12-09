# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for QibVision.

Produces an "onedir" application folder  dist/QibVision/  with two executables that share the
same libraries:
    QibVision.exe         the GUI (windowed)
    QibVision-train.exe   console build, used by the Training tab as the training sub-process
                          (also usable from a terminal:  QibVision-train.exe --train-runner --config cfg.json)
Run:  python -m PyInstaller build/qibvision.spec --noconfirm --clean
"""
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_submodules, collect_data_files

SPEC_DIR = os.path.abspath(SPECPATH)
ROOT = os.path.dirname(SPEC_DIR)
PKG = os.path.join(ROOT, "qibvision")
ICON = os.path.join(PKG, "assets", "icon.ico")
if not os.path.isfile(ICON):
    ICON = None

datas = [
    (os.path.join(PKG, "assets"), os.path.join("qibvision", "assets")),
    (os.path.join(PKG, "README.md"), "qibvision"),
]
binaries = []
hiddenimports = [
    "qibvision", "qibvision.app", "qibvision.engine.train_runner", "qibvision.engine.inference",
    "qibvision.engine.datasets", "qibvision.engine.repo", "qibvision.core.dataset_tools",
    "matplotlib.pyplot", "matplotlib.backends.backend_qtagg", "matplotlib.backends.backend_agg",
    "PySide6.QtSvg", "pycocotools", "pycocotools._mask", "PIL.Image", "PIL.ImageDraw",
    "torchvision", "torchvision.ops", "torchvision.transforms", "torchvision.transforms.v2",
    "torchvision.transforms.functional", "torchvision.tv_tensors", "torchvision.io",
    "timm", "timm.layers", "timm.models", "timm.models.layers",
    "tqdm", "onnx",
]

# the model repository code (model/, utils/, block/, dataloader/) staged by build/stage_repo.py
repo_dir = os.path.join(SPEC_DIR, "hvs_repo")
if os.path.isdir(repo_dir):
    datas.append((repo_dir, "hvs_repo"))

# packages whose sub-modules are imported dynamically by the repository code
for pkg in ("timm", "torchvision", "pycocotools"):
    try:
        d, b, h = collect_all(pkg)
        datas += d
        binaries += b
        hiddenimports += h
    except Exception as ex:  # package not installed -> that feature is simply unavailable
        print(f"[spec] skipping {pkg}: {ex}")

for opt in ("onnx",):
    try:
        hiddenimports += collect_submodules(opt)
    except Exception:
        pass

excludes = [
    "PyQt5", "PyQt6", "PySide2", "tkinter", "_tkinter", "IPython", "jupyter", "notebook",
    "pytest", "sphinx", "sklearn", "pandas", "tensorboard", "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtQuick", "PySide6.QtQml",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
]

a = Analysis(
    [os.path.join(SPEC_DIR, "launcher.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=sorted(set(hiddenimports)),
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe_gui = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="QibVision",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=ICON,
)
exe_cli = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="QibVision-train",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    icon=ICON,
)
coll = COLLECT(
    exe_gui,
    exe_cli,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="QibVision",
)
