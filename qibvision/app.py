"""QibVision entry point.

    python -m qibvision                 start the GUI
    python -m qibvision <folder>        start the GUI and open an image folder
    QibVision-train.exe --train-runner --config cfg.json      run a saved training config (no GUI)
    QibVision-train.exe --predict --model m.pth --input dir   headless inference -> predictions.json
"""
from __future__ import annotations

import os
import sys


def _ensure_package_importable():
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(here)
    if parent not in sys.path:
        sys.path.insert(0, parent)


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def asset_path(name: str) -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", name)


def _make_splash_pixmap(QtGui, QtCore, Qt):
    from qibvision import __version__

    w, h = 560, 300
    pm = QtGui.QPixmap(w, h)
    pm.fill(QtGui.QColor("#0B1226"))
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.TextAntialiasing)
    grad = QtGui.QLinearGradient(0, 0, w, h)
    grad.setColorAt(0.0, QtGui.QColor("#1A2A55"))
    grad.setColorAt(1.0, QtGui.QColor("#0B1226"))
    p.fillRect(0, 0, w, h, QtGui.QBrush(grad))
    p.setPen(QtGui.QPen(QtGui.QColor("#27325A"), 1))
    p.drawRect(0, 0, w - 1, h - 1)
    icon = QtGui.QPixmap(asset_path("icon_128.png"))
    if not icon.isNull():
        p.drawPixmap(36, 60, icon)
    font = QtGui.QFont()
    font.setPointSize(30)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QtGui.QColor("#EEF1F8"))
    p.drawText(QtCore.QRect(190, 70, 350, 50), Qt.AlignLeft | Qt.AlignVCenter, "QibVision")
    font.setPointSize(11)
    font.setBold(False)
    p.setFont(font)
    p.setPen(QtGui.QColor("#9AA6C2"))
    p.drawText(QtCore.QRect(192, 120, 350, 24), Qt.AlignLeft | Qt.AlignVCenter, "Labeling  ·  Training  ·  Inference")
    p.drawText(QtCore.QRect(192, 146, 350, 22), Qt.AlignLeft | Qt.AlignVCenter, f"version {__version__}")
    font.setPointSize(10)
    font.setBold(True)
    p.setFont(font)
    p.setPen(QtGui.QColor("#3B7BEA"))
    p.drawText(QtCore.QRect(36, 240, 500, 24), Qt.AlignLeft | Qt.AlignVCenter, "by QibCode  ·  qibcode.com")
    p.setPen(QtGui.QColor("#5A6478"))
    font.setBold(False)
    p.setFont(font)
    p.drawText(QtCore.QRect(36, 262, 500, 22), Qt.AlignLeft | Qt.AlignVCenter, "Loading…")
    p.end()
    return pm


def main(argv=None):
    import multiprocessing

    multiprocessing.freeze_support()
    _ensure_package_importable()
    argv = list(sys.argv if argv is None else argv)

    # ---- training runner re-entry (used by the frozen build; same process image, no python needed)
    if "--train-runner" in argv:
        from qibvision.engine.train_runner import main as runner_main

        i = argv.index("--train-runner")
        return runner_main(argv[i + 1:])
    # ---- headless inference:  --predict --model m.pth --input folder [--out predictions.json]
    if "--predict" in argv:
        from qibvision.engine.inference import predict_cli

        i = argv.index("--predict")
        return predict_cli(argv[i + 1:])

    from qibvision.ui.qt import QtWidgets, QtCore, QtGui, Qt, exec_

    if hasattr(Qt, "AA_EnableHighDpiScaling"):
        try:
            QtWidgets.QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        except Exception:
            pass
    if sys.platform.startswith("win"):
        try:  # own taskbar icon / grouping instead of the python.exe icon
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("QibCode.QibVision")
        except Exception:
            pass

    app = QtWidgets.QApplication(argv)
    app.setApplicationName("QibVision")
    app.setOrganizationName("QibCode")
    app.setOrganizationDomain("qibcode.com")
    app.setStyle("Fusion")
    icon = QtGui.QIcon(asset_path("icon.ico")) if os.path.isfile(asset_path("icon.ico")) else QtGui.QIcon(asset_path("icon.png"))
    app.setWindowIcon(icon)

    splash = QtWidgets.QSplashScreen(_make_splash_pixmap(QtGui, QtCore, Qt))
    splash.show()
    app.processEvents()

    from qibvision.ui.main_window import MainWindow
    from qibvision.core.settings import Settings

    settings = Settings()
    win = MainWindow(settings)
    win.setWindowIcon(icon)
    win.show()
    splash.finish(win)
    for a in argv[1:]:
        if os.path.isdir(a):
            QtCore.QTimer.singleShot(200, lambda a=a: win.labeling.open_folder(a))
            break
    return exec_(app)


if __name__ == "__main__":
    sys.exit(main())
