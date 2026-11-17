"""Match camera viewports to their source without padding, crop or stretching."""
from math import gcd
import cv2
from PyQt5.QtCore import Qt, QRect, QSize
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QWidget, QLabel, QSizePolicy


def camera_frame_size(source_width, source_height, width, height):
    """Largest source-aspect size inside a viewport, with exact common ratios."""
    width, height = max(1, int(width)), max(1, int(height))
    divisor = gcd(source_width, source_height)
    unit_w, unit_h = source_width // divisor, source_height // divisor
    units = min(width // unit_w, height // unit_h)
    if units:
        return QSize(unit_w * units, unit_h * units)
    # Arbitrary sensor sizes may not have a small integer aspect ratio.
    fitted = QSize(source_width, source_height).scaled(width, height, Qt.KeepAspectRatio)
    return QSize(max(1, fitted.width()), max(1, fitted.height()))


class CameraLabelContainer(QWidget):
    """A viewport shaped like the incoming image, rather than a square slot."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.source_size = (480, 480)
        self.label = QLabel('摄像头未启动', self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet('background-color: black;')

    def set_frame_size(self, width, height):
        size = (int(width), int(height))
        if size != self.source_size:
            self.source_size = size
            self._place_label()

    def _place_label(self):
        size = camera_frame_size(*self.source_size, self.width(), self.height())
        self.label.setGeometry((self.width()-size.width())//2,
                               (self.height()-size.height())//2,
                               size.width(), size.height())

    def resizeEvent(self, event):
        self._place_label()
        super().resizeEvent(event)


def fit_camera_frame(frame, width, height):
    """Resize the complete frame; the caller fits its border to the result."""
    source_h, source_w = frame.shape[:2]
    size = camera_frame_size(source_w, source_h, width, height)
    interpolation = cv2.INTER_AREA if size.width() < source_w else cv2.INTER_LINEAR
    return cv2.resize(frame, (size.width(), size.height()), interpolation=interpolation)


def show_camera_frame(label, frame, overlays=()):
    """Use the same image rectangle for the preview and normalized overlays."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if isinstance(label.parentWidget(), CameraLabelContainer):
        label.parentWidget().set_frame_size(w, h)
    image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888)
    available = label.contentsRect()
    margin = label.margin()
    available.adjust(margin, margin, -margin, -margin)
    pixmap = QPixmap.fromImage(image).scaled(
        available.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
    label.setScaledContents(False)
    label.setAlignment(Qt.AlignCenter)
    label.setPixmap(pixmap)
    image_rect = QRect(available.x() + (available.width() - pixmap.width()) // 2,
                       available.y() + (available.height() - pixmap.height()) // 2,
                       pixmap.width(), pixmap.height())
    for overlay in overlays:
        overlay.setGeometry(image_rect)
    return image_rect
