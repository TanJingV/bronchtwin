"""Match camera viewports to their source without padding, crop or stretching."""
from math import gcd
import cv2
import numpy as np
from PyQt5.QtCore import Qt, QPointF, QRect, QRectF, QSize, QTimer
from PyQt5.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import QFrame, QWidget, QLabel, QScrollArea, QSizePolicy


def scope_housing_metrics(slot_w: int) -> tuple[int, int]:
    """Return (header_height, bezel_inset) so OpenGL corners never poke outside rounded borders."""
    header_h = max(26, min(38, int(round(max(180, slot_w) * 0.072))))
    inset = 3  # 8px border-radius corner arc inset is 8*(1-sqrt(2)/2)=2.34px < 3px
    return header_h, inset


class OpticalScopeLabel(QLabel):
    """Endoscope preview label with a responsive vector optical reticle in standby."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._standby_title = ""
        self._standby_subtitle = ""

    def set_standby_copy(self, title: str, subtitle: str = ""):
        self._standby_title = title
        self._standby_subtitle = subtitle
        self.setText(f"{title}\n{subtitle}" if subtitle else title)
        self.update()

    def paintEvent(self, event):
        pix = self.pixmap()
        if pix is not None and not pix.isNull():
            super().paintEvent(event)
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect())
        s = max(0.88, min(1.85, min(rect.width(), rect.height()) / 360.0))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#0B0F17"))
        p.drawRect(rect)

        cx = rect.center().x()
        cy = rect.center().y() - 18.0 * s
        p.setBrush(Qt.NoBrush)
        dash_pen = QPen(QColor(51, 65, 85, 165), max(1.1, 1.25 * s), Qt.DashLine)
        dash_pen.setDashPattern([4.0, 4.0])
        p.setPen(dash_pen)
        p.drawEllipse(QPointF(cx, cy), 30.0 * s, 30.0 * s)

        cross_pen = QPen(QColor(51, 65, 85, 165), max(1.0, 1.15 * s))
        p.setPen(cross_pen)
        p.drawLine(QPointF(cx - 16.0 * s, cy), QPointF(cx + 16.0 * s, cy))
        p.drawLine(QPointF(cx, cy - 16.0 * s), QPointF(cx, cy + 16.0 * s))

        p.setPen(QPen(QColor(100, 116, 139, 180), max(1.4, 1.6 * s)))
        p.drawEllipse(QPointF(cx, cy), 9.0 * s, 9.0 * s)

        lines = [line.strip() for line in (self.text() or "").splitlines() if line.strip()]
        title = self._standby_title or (lines[0] if lines else "")
        sub = self._standby_subtitle or (lines[1] if len(lines) > 1 else "")

        title_font = QFont("Microsoft YaHei UI")
        title_font.setPixelSize(max(13, int(round(13.5 * s))))
        title_font.setBold(True)
        p.setFont(title_font)
        p.setPen(QColor("#CBD5E1"))
        t_h = max(22.0, 22.0 * s)
        p.drawText(QRectF(12, cy + 38.0 * s, rect.width() - 24, t_h), Qt.AlignCenter, title)

        if sub:
            sub_font = QFont("Microsoft YaHei UI")
            sub_font.setPixelSize(max(11, int(round(11.5 * s))))
            p.setFont(sub_font)
            p.setPen(QColor("#64748B"))
            p.drawText(QRectF(12, cy + 38.0 * s + t_h, rect.width() - 24, max(20.0, 20.0 * s)), Qt.AlignCenter, sub)
        p.end()


class CameraPairContainer(QWidget):
    """Fit two 1:1 square optical previews dynamically across small and fullscreen viewports."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._prev_width = -1
        self._curr_width = -1

    def _find_scroll_area(self):
        p = self.parentWidget()
        while p is not None:
            if isinstance(p, QScrollArea):
                return p
            p = p.parentWidget()
        return None

    def recompute_height(self, w=None):
        if not self.isVisible():
            return
        if w is None:
            w = self.width()
        if w <= 40:
            return
        slot_w = max(186, (w - 10) // 2)
        header_h, inset = scope_housing_metrics(slot_w)
        max_w_card_h = max(184, slot_w - 2 * inset) + header_h + inset
        avail_h = max_w_card_h
        scroll = self._find_scroll_area()
        parent = self.parentWidget()
        if scroll is not None and parent is not None and scroll.viewport().height() > 300:
            vp_h = scroll.viewport().height()
            siblings_h = 0
            lay = parent.layout()
            if lay is not None:
                m = lay.contentsMargins()
                siblings_h += m.top() + m.bottom()
                visible_count = 0
                for i in range(lay.count()):
                    it = lay.itemAt(i)
                    wg = it.widget() if it is not None else None
                    if wg is None or wg.isHidden():
                        continue
                    visible_count += 1
                    if wg is not self:
                        if wg.objectName() == "glassCard":
                            siblings_h += max(38, min(56, wg.sizeHint().height()))
                        else:
                            siblings_h += max(wg.sizeHint().height(), wg.minimumSizeHint().height())
                if visible_count > 1:
                    siblings_h += lay.spacing() * (visible_count - 1)
            avail_h = max(214, vp_h - siblings_h - 12)
        target_h = max(214, min(max_w_card_h, avail_h))
        if self.height() != target_h or self.minimumHeight() != target_h or self.maximumHeight() != target_h:
            self.setFixedHeight(target_h)
            self.updateGeometry()

    def showEvent(self, event):
        super().showEvent(event)
        self._prev_width = -1
        self._curr_width = -1
        self.recompute_height()
        QTimer.singleShot(0, self.recompute_height)
        QTimer.singleShot(30, self.recompute_height)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w = event.size().width()
        if not (
            self._prev_width == w
            and 0 < self._curr_width < w
            and (w - self._curr_width) <= 24
        ):
            self._prev_width = self._curr_width
            self._curr_width = w
            self.recompute_height(w)
        if self.layout() is not None:
            self.layout().setGeometry(self.rect())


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
    """Dark optical housing with raster header bar + source-aspect viewport."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.source_size = (480, 480)
        self.frame = QFrame(self)
        self.frame.setObjectName("cameraFrame")
        self.header_bar = QFrame(self.frame)
        self.label = OpticalScopeLabel('摄像头未启动', self)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setStyleSheet('background-color: #0B0F17; border: none;')

    def set_frame_size(self, width, height):
        size = (int(width), int(height))
        if size != self.source_size:
            self.source_size = size
            self._place_label()

    def _place_label(self):
        w, h = self.width(), self.height()
        header_h, inset = scope_housing_metrics(w)
        avail_w = max(1, w - 2 * inset)
        avail_h = max(1, h - header_h - inset)
        size = camera_frame_size(*self.source_size, avail_w, avail_h)
        card_w = size.width() + 2 * inset
        card_h = size.height() + header_h + inset
        cx = (w - card_w) // 2
        cy = (h - card_h) // 2
        self.frame.setGeometry(cx, cy, card_w, card_h)
        self.header_bar.setGeometry(1, 1, max(1, card_w - 2), header_h - 1)
        self.label.setGeometry(cx + inset, cy + header_h, size.width(), size.height())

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
    """Render frame at exact High-DPI physical pixel resolution for crisp small-window & fullscreen views."""
    h, w = frame.shape[:2]
    if isinstance(label.parentWidget(), CameraLabelContainer):
        label.parentWidget().set_frame_size(w, h)
    available = label.contentsRect()
    margin = label.margin()
    available.adjust(margin, margin, -margin, -margin)
    avail_w = max(1, available.width())
    avail_h = max(1, available.height())

    dpr = max(1.0, float(label.devicePixelRatioF()))
    target_phys = QSize(w, h).scaled(
        max(1, int(round(avail_w * dpr))),
        max(1, int(round(avail_h * dpr))),
        Qt.KeepAspectRatio,
    )
    phys_w = max(1, target_phys.width())
    phys_h = max(1, target_phys.height())

    if phys_w < w or phys_h < h:
        resized_bgr = cv2.resize(frame, (phys_w, phys_h), interpolation=cv2.INTER_AREA)
    elif phys_w > w or phys_h > h:
        resized_bgr = cv2.resize(frame, (phys_w, phys_h), interpolation=cv2.INTER_LANCZOS4)
    else:
        resized_bgr = frame

    # 32-bit RGBA8888 guarantees 4-byte scanline alignment for every odd/even physical width
    rgba = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGBA)
    qimg = QImage(rgba.data, phys_w, phys_h, int(rgba.strides[0]), QImage.Format_RGBA8888)
    pixmap = QPixmap.fromImage(qimg.copy())
    pixmap.setDevicePixelRatio(dpr)

    label.setScaledContents(False)
    label.setAlignment(Qt.AlignCenter)
    label.setPixmap(pixmap)

    log_w = max(1, int(round(phys_w / dpr)))
    log_h = max(1, int(round(phys_h / dpr)))
    image_rect = QRect(
        available.x() + (avail_w - log_w) // 2,
        available.y() + (avail_h - log_h) // 2,
        log_w,
        log_h,
    )
    for overlay in overlays:
        if overlay is not None:
            overlay.setGeometry(image_rect)
    return image_rect
