"""Optional matplotlib canvas for live training curves."""
from __future__ import annotations

from .qt import QtWidgets, QT_BINDING

try:
    import matplotlib

    matplotlib.use("QtAgg" if QT_BINDING == "PySide6" else "Qt5Agg")
    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas  # type: ignore
    from matplotlib.figure import Figure

    HAVE_MPL = True
except Exception:  # pragma: no cover
    HAVE_MPL = False


class MetricsPlot(QtWidgets.QWidget):
    """Two stacked axes: metric (accuracy / IoU) and loss, updated per epoch."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.rows: list[dict] = []
        if HAVE_MPL:
            self.fig = Figure(figsize=(5, 4), tight_layout=True)
            self.canvas = FigureCanvas(self.fig)
            self.ax_metric = self.fig.add_subplot(211)
            self.ax_loss = self.fig.add_subplot(212)
            lay.addWidget(self.canvas)
        else:
            lay.addWidget(QtWidgets.QLabel("matplotlib not installed - no live plot (pip install matplotlib)"))

    def clear(self):
        self.rows = []
        if HAVE_MPL:
            self.ax_metric.clear()
            self.ax_loss.clear()
            self.canvas.draw_idle()

    def add_epoch(self, row: dict):
        self.rows.append(row)
        if not HAVE_MPL:
            return
        epochs = [r["epoch"] for r in self.rows]
        self.ax_metric.clear()
        self.ax_loss.clear()
        keys = list(self.rows[-1].keys())
        metric_keys = [k for k in keys if ("acc" in k or "iou" in k) and not k.startswith("recall_")
                       and not (k.startswith("val_") and k.endswith("_iou") and k != "val_iou")]
        loss_keys = [k for k in keys if "loss" in k]
        for k in metric_keys:
            self.ax_metric.plot(epochs, [r.get(k) for r in self.rows], marker=".", label=k)
        for k in loss_keys:
            self.ax_loss.plot(epochs, [r.get(k) for r in self.rows], marker=".", label=k)
        self.ax_metric.set_ylabel("accuracy / IoU", fontsize=8)
        self.ax_loss.set_ylabel("loss", fontsize=8)
        self.ax_loss.set_xlabel("epoch", fontsize=8)
        for ax in (self.ax_metric, self.ax_loss):
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)
            if ax.lines:
                ax.legend(fontsize=7, loc="best")
        self.canvas.draw_idle()
