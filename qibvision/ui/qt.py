"""Qt binding shim: PySide6 preferred, PyQt5 as fallback."""
from __future__ import annotations

try:
    from PySide6 import QtCore, QtGui, QtWidgets  # type: ignore
    from PySide6.QtCore import Qt, Signal, Slot, QTimer, QProcess, QThread, QObject, QRectF, QPointF, QSize, QEvent  # type: ignore
    from PySide6.QtGui import (QAction, QActionGroup, QColor, QImage, QPixmap, QPainter, QPen, QBrush,  # type: ignore
                               QKeySequence, QIcon, QFont, QCursor, QPolygonF, QShortcut)
    from PySide6.QtWidgets import *  # type: ignore  # noqa: F401,F403

    QT_BINDING = "PySide6"
except ImportError:  # pragma: no cover
    from PyQt5 import QtCore, QtGui, QtWidgets  # type: ignore
    from PyQt5.QtCore import (Qt, pyqtSignal as Signal, pyqtSlot as Slot, QTimer, QProcess, QThread,  # type: ignore
                              QObject, QRectF, QPointF, QSize, QEvent)
    from PyQt5.QtGui import (QColor, QImage, QPixmap, QPainter, QPen, QBrush, QKeySequence, QIcon,  # type: ignore
                             QFont, QCursor, QPolygonF)
    from PyQt5.QtWidgets import *  # type: ignore  # noqa: F401,F403
    from PyQt5.QtWidgets import QAction, QActionGroup, QShortcut  # type: ignore

    QT_BINDING = "PyQt5"


def exec_(obj):
    """dialog/app .exec() across bindings."""
    fn = getattr(obj, "exec", None) or getattr(obj, "exec_")
    return fn()


def qcolor(hex_or_rgb, alpha: int = 255) -> QColor:
    if isinstance(hex_or_rgb, str):
        c = QColor(hex_or_rgb)
    else:
        r, g, b = hex_or_rgb[:3]
        c = QColor(int(r), int(g), int(b))
    c.setAlpha(int(alpha))
    return c
