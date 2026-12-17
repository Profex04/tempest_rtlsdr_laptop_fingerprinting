"""Interactive time-frequency display for a decoded waterfall."""

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QImage, QLinearGradient, QPainter, QPen
from PyQt5.QtWidgets import QWidget


COLORS = ["#0b0c27", "#22134d", "#491d78", "#762584", "#a23180",
          "#cd426d", "#eb6255", "#fb9348", "#ffcc70", "#fff6c1"]
CHANNELS = np.array([QColor(code).getRgb()[:3] for code in COLORS])
LUT = [
    QColor(*rgb).rgb() for rgb in np.stack([
        np.interp(np.linspace(0, 1, 256), np.linspace(0, 1, len(COLORS)), channel)
        for channel in CHANNELS.T
    ], axis=1).astype(int).tolist()
]


def auto_range(power):
    # Subsample for display scaling only. The interactive image uses every bin.
    low, high = np.percentile(power[::5, ::3], [1, 99.5])
    return float(low), float(max(high, low + 0.1))


def color_image(power, limits):
    low, high = limits
    codes = np.clip((power - low) * (255 / (high - low)), 0, 255).astype(np.uint8, order="C")
    rows, cols = codes.shape
    image = QImage(codes.data, cols, rows, codes.strides[0], QImage.Format_Indexed8)
    image.setColorTable(LUT)
    return image.convertToFormat(QImage.Format_RGB32)


class WaterfallView(QWidget):
    readout = pyqtSignal(str)
    zoomed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(490, 240)
        self.setCursor(Qt.CrossCursor)
        self.power = None
        self.image = QImage()
        self.overview = QImage()
        self.message = "Select a recording"
        self.pointer = None
        self.anchor = None

    def plot_rect(self):
        return QRectF(52, 12, self.width() - 78, self.height() - 79)

    def clear(self, message):
        self.power = None
        self.image = QImage()
        self.overview = QImage()
        self.message = message
        self.reset_zoom()

    def display(self, power, record, limits):
        same_grid = (self.power is not None and self.power.shape == power.shape
                     and self.center_hz == record["center_hz"]
                     and self.spacing == record["bin_spacing_hz"]
                     and self.period == record["row_period_s"])
        self.power = power
        self.limits = limits
        self.image = color_image(power, limits)
        self.overview = QImage()
        self.center_hz = record["center_hz"]
        self.spacing = record["bin_spacing_hz"]
        self.first_hz = record["center_hz"] - (power.shape[1] // 2) * self.spacing
        self.period = record["row_period_s"]
        if same_grid:
            self.update()
        else:
            self.reset_zoom()

    def reset_zoom(self):
        self.crop = QRectF(self.image.rect())
        self.pointer = self.anchor = None
        self.readout.emit("")
        self.zoomed.emit(False)
        self.update()

    def coordinates(self, point):
        area = self.plot_rect()
        x = min(max((point.x() - area.left()) / area.width(), 0), 1)
        y = min(max((point.y() - area.top()) / area.height(), 0), 1)
        return QPointF(self.crop.left() + x * self.crop.width(),
                       self.crop.top() + y * self.crop.height())

    def mousePressEvent(self, event):
        if self.power is None:
            return
        if event.button() == Qt.RightButton:
            self.reset_zoom()
        elif event.button() == Qt.LeftButton and self.plot_rect().contains(event.localPos()):
            self.anchor = event.localPos()

    def mouseReleaseEvent(self, event):
        if self.anchor is None:
            return
        target = event.localPos()
        selection = QRectF(self.anchor, target).normalized().intersected(self.plot_rect())
        self.anchor = None
        if selection.width() > 8 and selection.height() > 8:
            region = QRectF(self.coordinates(selection.topLeft()), self.coordinates(selection.bottomRight()))
            if region.width() >= 2 and region.height() >= 2:
                self.crop = region
                self.zoomed.emit(True)
        self.pointer = None
        self.readout.emit("")
        self.update()

    def mouseMoveEvent(self, event):
        if self.power is None:
            return
        self.pointer = event.localPos()
        if self.plot_rect().contains(self.pointer):
            point = self.coordinates(self.pointer)
            col = min(int(point.x()), self.power.shape[1] - 1)
            row = min(int(point.y()), self.power.shape[0] - 1)
            freq = (self.first_hz + col * self.spacing) / 1e6
            self.readout.emit(f"{freq:.6f} MHz    {(row + 0.5) * self.period:.3f} s"
                              f"    {self.power[row, col]:.2f} dB")
        else:
            self.readout.emit("")
        self.update()

    def leaveEvent(self, event):
        self.pointer = None
        self.readout.emit("")
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(QColor("#acb9cb"))
        if self.power is None:
            painter.drawText(self.rect().adjusted(32, 20, -32, -20),
                             Qt.AlignCenter | Qt.TextWordWrap, self.message)
            return
        area = self.plot_rect()
        # Area-average the overview so thin RF features survive a fit-to-window view.
        size = (area.size() * self.devicePixelRatioF()).toSize()
        if self.crop == QRectF(self.image.rect()) and size.width() < self.image.width():
            if self.overview.size() != size:
                self.overview = self.image.scaled(size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            painter.drawImage(area, self.overview)
        else:
            painter.setRenderHint(QPainter.SmoothPixmapTransform, self.crop.width() > size.width())
            painter.drawImage(area, self.image, self.crop)
        font = painter.font()
        font.setPixelSize(12)
        painter.setFont(font)
        ticks = min(8, int(area.width() / 118))
        for i in range(ticks + 1):
            x = area.left() + area.width() * i / ticks
            bin_edge = self.crop.left() + self.crop.width() * i / ticks
            mhz = (self.first_hz + (bin_edge - 0.5) * self.spacing) / 1e6
            precision = 5 if self.crop.width() < 200 else 3
            painter.drawLine(QPointF(x, area.bottom()), QPointF(x, area.bottom() + 4))
            label = QRectF(x - 47, area.bottom() + 7, 94, 18)
            if i == ticks:
                label.moveRight(self.width() - 4)
            painter.drawText(label, Qt.AlignCenter if i < ticks else Qt.AlignRight | Qt.AlignVCenter,
                             f"{mhz:.{precision}f}")
        for i in range(5):
            y = area.top() + area.height() * i / 4
            seconds = (self.crop.top() + self.crop.height() * i / 4) * self.period
            precision = 3 if self.crop.height() < 100 else 2
            painter.drawText(QRectF(0, y - 9, 44, 18), Qt.AlignRight | Qt.AlignVCenter,
                             f"{seconds:.{precision}f}")

        bottom = area.bottom() + 33
        painter.drawText(QRectF(area.left(), bottom, 180, 22), Qt.AlignVCenter | Qt.AlignLeft,
                         "Time (s)   /   Frequency (MHz)")
        gradient = QLinearGradient(area.right() - 178, 0, area.right() - 65, 0)
        for i, color in enumerate(COLORS):
            gradient.setColorAt(i / (len(COLORS) - 1), QColor(color))
        painter.fillRect(QRectF(area.right() - 178, bottom + 7, 113, 8), gradient)
        painter.drawText(QRectF(area.right() - 240, bottom, 55, 22), Qt.AlignRight | Qt.AlignVCenter,
                         f"{self.limits[0]:.1f}")
        painter.drawText(QRectF(area.right() - 58, bottom, 70, 22), Qt.AlignLeft | Qt.AlignVCenter,
                         f"{self.limits[1]:.1f} dB")
        if self.pointer is not None:
            painter.setClipRect(area)
            painter.setPen(QPen(QColor(255, 255, 255, 175), 1, Qt.DashLine))
            if self.anchor is not None:
                selection = QRectF(self.anchor, self.pointer).normalized()
                painter.fillRect(selection, QColor(255, 255, 255, 38))
                painter.drawRect(selection)
            elif area.contains(self.pointer):
                painter.drawLine(QPointF(self.pointer.x(), area.top()), QPointF(self.pointer.x(), area.bottom()))
                painter.drawLine(QPointF(area.left(), self.pointer.y()), QPointF(area.right(), self.pointer.y()))
