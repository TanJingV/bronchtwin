"""Build the high-DPI multi-size BronchTwin bronchial-tree & target application icon."""
from __future__ import annotations

from pathlib import Path
import struct
import sys

ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)


def render_bronchtwin_icon_qimage(size: int):
    """Render one size-hinted RGBA QImage using 4x supersampled vector QPainter."""
    from PyQt5.QtCore import QPointF, QRectF, Qt
    from PyQt5.QtGui import (
        QColor,
        QGuiApplication,
        QImage,
        QLinearGradient,
        QPainter,
        QPainterPath,
        QPen,
        QRadialGradient,
    )

    _app = QGuiApplication.instance()
    supersample = 4 if size <= 64 else 2
    canvas_px = size * supersample
    img = QImage(canvas_px, canvas_px, QImage.Format_RGBA8888)
    img.fill(Qt.transparent)

    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)

    # Coordinate space is 0..256 so proportions match across all DPI tiers
    s = canvas_px / 256.0
    p.scale(s, s)

    # Optical boost at small title-bar/taskbar sizes (16px - 24px) for razor-sharp contrast
    small_boost = 1.24 if size <= 20 else (1.12 if size <= 32 else 1.0)

    # 1. Deep clinical navy-slate squircle badge + subtle rim highlight
    pad = 10.0 if size <= 24 else 14.0
    box = QRectF(pad, pad, 256.0 - 2.0 * pad, 256.0 - 2.0 * pad)
    radius = 54.0 if size > 24 else 58.0

    bg_grad = QLinearGradient(128.0, pad, 128.0, 256.0 - pad)
    bg_grad.setColorAt(0.0, QColor("#1C2F46"))
    bg_grad.setColorAt(0.55, QColor("#152436"))
    bg_grad.setColorAt(1.0, QColor("#0F1B29"))

    border_w = 3.2 * small_boost
    p.setPen(QPen(QColor("#2E4A6B"), border_w))
    p.setBrush(bg_grad)
    p.drawRoundedRect(box, radius, radius)

    # Subtle ambient cyan glow behind carina on medium/large sizes
    if size >= 32:
        glow = QRadialGradient(QPointF(128.0, 126.0), 92.0)
        glow.setColorAt(0.0, QColor(87, 194, 208, 34))
        glow.setColorAt(1.0, QColor(21, 36, 54, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(glow)
        p.drawEllipse(QPointF(128.0, 126.0), 92.0, 92.0)

    # 2. Secondary lobar branches (#55C5D5, drawn beneath primary stems for clean junctions)
    sec_w = 21.5 * small_boost
    sec_pen = QPen(QColor("#52C3D3"), sec_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(sec_pen)
    p.setBrush(Qt.NoBrush)

    for x1, y1, x2, y2 in (
        (83.0, 146.0, 46.0, 162.0),   # Right-screen (anatomical left) upper branch
        (76.0, 168.0, 106.0, 192.0),  # Medial basal branch
        (173.0, 146.0, 210.0, 161.0), # Target-side lateral branch
        (180.0, 174.0, 152.0, 199.0), # Target-side medial basal branch
    ):
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

    # 3. Primary trachea & main bronchial stems (#C2F0F7 -> #A2E5F0 smooth anatomical Bezier curves)
    pri_grad = QLinearGradient(128.0, 38.0, 128.0, 208.0)
    pri_grad.setColorAt(0.0, QColor("#D2F6FC"))
    pri_grad.setColorAt(0.55, QColor("#BBEAF3"))
    pri_grad.setColorAt(1.0, QColor("#97DFEC"))

    pri_w = 29.5 * small_boost
    pri_pen = QPen(pri_grad, pri_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pri_pen)

    trachea_left = QPainterPath()
    trachea_left.moveTo(QPointF(128.0, 40.0))
    trachea_left.lineTo(QPointF(128.0, 90.0))
    trachea_left.cubicTo(
        QPointF(128.0, 108.0),
        QPointF(104.0, 125.0),
        QPointF(83.0, 147.0),
    )
    trachea_left.quadTo(QPointF(75.0, 174.0), QPointF(68.0, 204.0))
    p.drawPath(trachea_left)

    trachea_right = QPainterPath()
    trachea_right.moveTo(QPointF(128.0, 88.0))
    trachea_right.cubicTo(
        QPointF(128.0, 108.0),
        QPointF(152.0, 125.0),
        QPointF(173.0, 147.0),
    )
    trachea_right.quadTo(QPointF(181.0, 174.0), QPointF(188.0, 204.0))
    p.drawPath(trachea_right)

    # Subtle tracheal cartilage detail on >= 48px icons
    if size >= 48:
        ring_pen = QPen(QColor(21, 56, 78, 52), 3.2, Qt.SolidLine, Qt.RoundCap)
        p.setPen(ring_pen)
        for ry in (54.0, 67.0, 80.0):
            p.drawLine(QPointF(120.5, ry), QPointF(135.5, ry))

    # 4. Navigation target beacon at (174, 147)
    tx, ty = 174.0, 147.0
    target_r = 16.5 * (1.18 if size <= 24 else (1.08 if size <= 32 else 1.0))

    if size >= 32:
        halo = QRadialGradient(QPointF(tx, ty), target_r * 1.65)
        halo.setColorAt(0.0, QColor(255, 180, 79, 95))
        halo.setColorAt(0.65, QColor(255, 180, 79, 42))
        halo.setColorAt(1.0, QColor(255, 180, 79, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(halo)
        p.drawEllipse(QPointF(tx, ty), target_r * 1.65, target_r * 1.65)

    # Crisp dark separation collar so target pops clearly at 16x16 and 20x20
    collar_w = 4.2 if size <= 24 else 3.4
    p.setPen(QPen(QColor("#142334"), collar_w))
    beacon_grad = QRadialGradient(
        QPointF(tx - target_r * 0.28, ty - target_r * 0.28),
        target_r * 1.35,
    )
    beacon_grad.setColorAt(0.0, QColor("#FFD089"))
    beacon_grad.setColorAt(0.55, QColor("#FFB246"))
    beacon_grad.setColorAt(1.0, QColor("#F28B1D"))
    p.setBrush(beacon_grad)
    p.drawEllipse(QPointF(tx, ty), target_r, target_r)

    p.end()
    if supersample > 1:
        img = img.scaled(size, size, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    return img.convertToFormat(QImage.Format_ARGB32_Premultiplied)


def _qimage_to_rgba_bytes(qimg) -> bytes:
    from PyQt5.QtGui import QImage

    qimg = qimg.convertToFormat(QImage.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.bits()
    ptr.setsize(h * qimg.bytesPerLine())
    raw = bytes(ptr)
    if qimg.bytesPerLine() == w * 4:
        return raw
    stride = qimg.bytesPerLine()
    return b"".join(raw[row * stride : row * stride + w * 4] for row in range(h))


def _encode_bmp_dib_entry(rgba: bytes, size: int) -> bytes:
    """Encode a <256px RGBA frame as standard Win32 32-bit BGRA DIB + 1-bit AND mask (.NET/Win32 compatible)."""
    import numpy as np

    arr = np.frombuffer(rgba, dtype=np.uint8).reshape(size, size, 4)
    # Bottom-up rows, RGBA -> BGRA
    bgra_bottom_up = arr[::-1, :, [2, 1, 0, 3]].tobytes()

    # 1-bit AND mask: rows padded to 32-bit (4-byte) boundary; 1 = transparent, 0 = opaque
    mask_row_bytes = ((size + 31) // 32) * 4
    and_mask = bytearray(mask_row_bytes * size)
    alpha_bottom_up = arr[::-1, :, 3]
    for r in range(size):
        row_off = r * mask_row_bytes
        for c in range(size):
            if alpha_bottom_up[r, c] == 0:
                and_mask[row_off + (c >> 3)] |= 0x80 >> (c & 7)

    bih = struct.pack(
        "<IIIHHIIIIII",
        40,                      # biSize
        size,                    # biWidth
        size * 2,                # biHeight (XOR + AND)
        1,                       # biPlanes
        32,                      # biBitCount
        0,                       # biCompression (BI_RGB)
        len(bgra_bottom_up) + len(and_mask),
        0, 0, 0, 0,
    )
    return bih + bgra_bottom_up + bytes(and_mask)


def write_multisize_ico(destination: Path, png_256_path: Path | None = None):
    """Write a crisp multi-resolution Windows .ico with individually rendered vector frames."""
    from PyQt5.QtCore import QByteArray, QBuffer, QIODevice
    from PyQt5.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication(sys.argv[:1])
    payloads: list[tuple[int, bytes]] = []
    for sz in ICON_SIZES:
        qimg = render_bronchtwin_icon_qimage(sz)
        if sz == 256:
            ba = QByteArray()
            buf = QBuffer(ba)
            buf.open(QIODevice.WriteOnly)
            qimg.save(buf, "PNG")
            png_bytes = bytes(ba)
            payloads.append((sz, png_bytes))
            if png_256_path is not None:
                png_256_path.parent.mkdir(parents=True, exist_ok=True)
                png_256_path.write_bytes(png_bytes)
        else:
            rgba = _qimage_to_rgba_bytes(qimg)
            payloads.append((sz, _encode_bmp_dib_entry(rgba, sz)))

    header = struct.pack("<HHH", 0, 1, len(payloads))
    offset = 6 + 16 * len(payloads)
    entries = []
    blobs = []
    for sz, data in payloads:
        w_b = 0 if sz >= 256 else sz
        h_b = 0 if sz >= 256 else sz
        entries.append(struct.pack("<BBBBHHII", w_b, h_b, 0, 0, 1, 32, len(data), offset))
        blobs.append(data)
        offset += len(data)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(header + b"".join(entries) + b"".join(blobs))


def main():
    destination = Path(__file__).with_name("app.ico")
    png_preview = Path(__file__).resolve().parents[2] / "config" / "ui_icons" / "app_icon_256.png"
    write_multisize_ico(destination, png_256_path=png_preview)
    print(f"Wrote multi-size HD icon: {destination} ({destination.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
