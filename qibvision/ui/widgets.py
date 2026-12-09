"""Small reusable widgets / dialogs."""
from __future__ import annotations

import os

from .qt import QtCore, QtGui, QtWidgets, Qt, Signal, QColor, QPixmap, QIcon, exec_
from ..core.annotations import Category, DEFAULT_COLORS


def color_icon(color: str, size: int = 14) -> QIcon:
    pm = QPixmap(size, size)
    pm.fill(QColor(color))
    painter = QtGui.QPainter(pm)
    painter.setPen(QColor(0, 0, 0))
    painter.drawRect(0, 0, size - 1, size - 1)
    painter.end()
    return QIcon(pm)


class CategoryDialog(QtWidgets.QDialog):
    """Add / edit one category."""

    def __init__(self, parent=None, category: Category | None = None, existing_names=(), suggested_color=None):
        super().__init__(parent)
        self.setWindowTitle("Edit class" if category else "Add class")
        self._existing = set(existing_names)
        self._orig_name = category.name if category else None
        self._color = category.color if category else (suggested_color or DEFAULT_COLORS[0])

        form = QtWidgets.QFormLayout(self)
        self.name_edit = QtWidgets.QLineEdit(category.name if category else "")
        form.addRow("Name", self.name_edit)
        self.color_btn = QtWidgets.QPushButton()
        self.color_btn.clicked.connect(self._pick_color)
        form.addRow("Color", self.color_btn)
        self.opacity = QtWidgets.QDoubleSpinBox()
        self.opacity.setRange(0.0, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(category.opacity if category else 0.3)
        form.addRow("Opacity (file)", self.opacity)
        self.using = QtWidgets.QCheckBox("Active (is_using) - inactive classes are ignored by training")
        self.using.setChecked(category.is_using if category else True)
        form.addRow("", self.using)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self._accept)
        btns.rejected.connect(self.reject)
        form.addRow(btns)
        self._refresh_color()
        self.name_edit.setFocus()

    def _refresh_color(self):
        self.color_btn.setIcon(color_icon(self._color, 16))
        self.color_btn.setText(self._color)

    def _pick_color(self):
        c = QtWidgets.QColorDialog.getColor(QColor(self._color), self, "Class color")
        if c.isValid():
            self._color = c.name().upper()
            self._refresh_color()

    def _accept(self):
        name = self.name_edit.text().strip()
        if not name:
            QtWidgets.QMessageBox.warning(self, "Class", "Name cannot be empty.")
            return
        if name != self._orig_name and name in self._existing:
            QtWidgets.QMessageBox.warning(self, "Class", f"A class named '{name}' already exists.")
            return
        self.accept()

    def result_values(self):
        return {
            "name": self.name_edit.text().strip(),
            "color": self._color,
            "opacity": float(self.opacity.value()),
            "is_using": self.using.isChecked(),
        }


class PathPicker(QtWidgets.QWidget):
    """Line edit + browse button for a folder or a file."""

    changed = Signal(str)

    def __init__(self, mode: str = "dir", placeholder: str = "", filter: str = "", parent=None):
        super().__init__(parent)
        self.mode = mode
        self.filter = filter
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.textChanged.connect(self.changed.emit)
        btn = QtWidgets.QToolButton()
        btn.setText("...")
        btn.clicked.connect(self.browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, t: str):
        self.edit.setText(t or "")

    def browse(self):
        start = self.text() or os.path.expanduser("~")
        if self.mode == "dir":
            p = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder", start)
        elif self.mode == "save":
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Select file", start, self.filter)
        else:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select file", start, self.filter)
        if p:
            self.edit.setText(p)


def hline():
    f = QtWidgets.QFrame()
    f.setFrameShape(QtWidgets.QFrame.HLine)
    f.setFrameShadow(QtWidgets.QFrame.Sunken)
    return f


def info_box(parent, title, text):
    QtWidgets.QMessageBox.information(parent, title, text)


def error_box(parent, title, text):
    QtWidgets.QMessageBox.critical(parent, title, text)


def ask_yes_no(parent, title, text, default_yes=True) -> bool:
    btn = QtWidgets.QMessageBox.question(
        parent, title, text, QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
        QtWidgets.QMessageBox.Yes if default_yes else QtWidgets.QMessageBox.No)
    return btn == QtWidgets.QMessageBox.Yes
