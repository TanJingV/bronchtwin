"""Clinical-grade Qt plots for calibration coverage and measured heading errors."""
from __future__ import annotations

import math
from PyQt5 import QtCore, QtGui, QtWidgets

from workbench_i18n import get_preferences, tr
from workbench_style import get_theme_tokens, get_ui_scale


def direction_id(label):
    if label.startswith("axis"):
        axis = int(label[4])
        positive = label.endswith("+1")
        return axis // 2, (0 if positive else 180) if axis % 2 == 0 else (90 if positive else 270)
    if label.startswith("diag"):
        return int(label[4]), float(label.split("_")[1])
    return None


def text(painter, rect, value, color, size=10, bold=False, alignment=QtCore.Qt.AlignCenter, mono=False):
    painter.setPen(QtGui.QColor(color))
    font = QtGui.QFont("Consolas" if mono else "Microsoft YaHei UI")
    font.setPixelSize(max(10, int(round(size * 1.32 * get_ui_scale()))))
    font.setBold(bold)
    painter.setFont(font)
    painter.drawText(rect, alignment, value)


class CalibrationPlot(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.hits = []
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)

    def painter(self):
        t = get_theme_tokens(get_preferences().theme)
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QColor(t["border"]))
        p.setBrush(QtGui.QColor(t["surface"]))
        p.drawRoundedRect(QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 9, 9)
        self.hits = []
        return p, t

    def mouseMoveEvent(self, event):
        for rect, tip in self.hits:
            if rect.contains(event.pos()):
                QtWidgets.QToolTip.showText(event.globalPos(), tip, self)
                return
        QtWidgets.QToolTip.hideText()

    def leaveEvent(self, event):
        QtWidgets.QToolTip.hideText()
        super().leaveEvent(event)


class DirectionCoverage(CalibrationPlot):
    def __init__(self):
        super().__init__()
        self.setFixedHeight(192)
        self.count = 8
        self.completed = set()
        self.latest = None
        self.phase = "待开始"

    def apply_scale(self, scale: float):
        s = max(0.92, min(1.60, float(scale)))
        self.setFixedHeight(max(182, int(round(196 * s))))
        self.update()

    def reset(self, count, phase="待开始"):
        self.count = count
        self.completed = set()
        self.latest = None
        self.phase = phase
        self.update()

    def record(self, label):
        self.latest = direction_id(label)
        if self.latest:
            self.completed.add(self.latest)
        self.update()

    def paintEvent(self, _event):
        p, t = self.painter()
        width = float(self.width())
        height = float(self.height())
        s = get_ui_scale()
        lang = get_preferences().language
        hdr_h = 26.0 * s
        foot_h = 22.0 * s
        text(p, QtCore.QRectF(14 * s, 8 * s, width - 28 * s, hdr_h), tr("bend_cov_title"), t["text"], 10.5, True,
             QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        text(p, QtCore.QRectF(100 * s, 8 * s, width - 114 * s, hdr_h), self.phase, t["text_2"], 9, False,
             QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
        cy = hdr_h + 10 * s + (height - hdr_h - foot_h - 14 * s) * 0.52
        radius = max(32.0, min((height - hdr_h - foot_h - 28 * s) * 0.46, width / 4.0 - 28.0 * s))
        for section in range(2):
            cx = width * (0.25 + 0.5 * section)
            p.setBrush(QtGui.QColor(t["well"]))
            p.setPen(QtGui.QPen(QtGui.QColor(t["border_hi"]), max(1.1, 1.15 * s)))
            p.drawEllipse(QtCore.QPointF(cx, cy), radius, radius)
            p.setBrush(QtCore.Qt.NoBrush)
            p.setPen(QtGui.QPen(QtGui.QColor(t["border"]), 1, QtCore.Qt.DashLine))
            p.drawEllipse(QtCore.QPointF(cx, cy), 0.55 * radius, 0.55 * radius)
            p.setPen(QtGui.QPen(QtGui.QColor(t["border"]), 1))
            p.drawLine(QtCore.QPointF(cx - radius - 6 * s, cy), QtCore.QPointF(cx + radius + 6 * s, cy))
            p.drawLine(QtCore.QPointF(cx, cy - radius - 6 * s), QtCore.QPointF(cx, cy + radius + 6 * s))
            dot_r = 4.2 * s
            for index in range(self.count):
                angle = index * 360 / self.count
                rad = math.radians(angle)
                x = cx + radius * math.cos(rad)
                y = cy - radius * math.sin(rad)
                key = (section, angle)
                done = key in self.completed
                color = t["teal"] if done else t["border_hi"]
                p.setPen(QtCore.Qt.NoPen)
                p.setBrush(QtGui.QColor(color))
                p.drawEllipse(QtCore.QPointF(x, y), dot_r, dot_r)
                if key == self.latest:
                    p.setBrush(QtCore.Qt.NoBrush)
                    p.setPen(QtGui.QPen(QtGui.QColor(t["accent"]), 2.0 * s))
                    p.drawEllipse(QtCore.QPointF(x, y), 7.6 * s, 7.6 * s)
                sec_name = ("近端" if section == 0 else "远端") if lang == "zh" else ("Prox" if section == 0 else "Dist")
                status_txt = ("已采集" if done else "待采集") if lang == "zh" else ("Captured" if done else "Pending")
                self.hits.append((QtCore.QRectF(x - 10 * s, y - 10 * s, 20 * s, 20 * s), f"{sec_name} {angle:g}° · {status_txt}"))
            done = sum(s_idx == section for s_idx, _a in self.completed)
            sec_title = ("近端段" if section == 0 else "远端段") if lang == "zh" else ("Proximal" if section == 0 else "Distal")
            text(p, QtCore.QRectF(cx - 56 * s, cy - 22 * s, 112 * s, 20 * s), sec_title, t["text_2"], 9)
            text(p, QtCore.QRectF(cx - 56 * s, cy - 3 * s, 112 * s, 26 * s), f"{done} / {self.count}", t["text"], 14, True, mono=True)
            text(p, QtCore.QRectF(cx - 24 * s, cy - radius - 22 * s, 48 * s, 18 * s), "+Y", t["text_3"], 8, mono=True)
            text(p, QtCore.QRectF(cx + radius + 5 * s, cy - 9 * s, 26 * s, 18 * s), "+X", t["text_3"], 8, mono=True)
        legend = "● 灰 待采集    ● 青 已采集    ○ 蓝圈 最新采集" if lang == "zh" else "● Pending    ● Captured    ○ Active Point"
        text(p, QtCore.QRectF(12 * s, height - foot_h - 4 * s, width - 24 * s, foot_h), legend, t["text_3"], 8)
        p.end()


class ErrorComparison(CalibrationPlot):
    """Two section charts, ordered by raw compass angle; missing data is blank."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(236)
        self.count = 8
        self.baseline = None
        self.latest = None
        self.target = 3.0
        self.caption = "等待采集"

    def apply_scale(self, scale: float):
        s = max(0.92, min(1.60, float(scale)))
        self.setFixedHeight(max(220, int(round(238 * s))))
        self.update()

    def set_reports(self, count, baseline=None, latest=None, target=3.0, caption="等待采集"):
        self.count = count
        self.baseline = baseline
        self.latest = latest
        self.target = target
        self.caption = caption
        self.update()

    def paintEvent(self, _event):
        p, t = self.painter()
        width = float(self.width())
        height = float(self.height())
        s = get_ui_scale()
        lang = get_preferences().language
        text(p, QtCore.QRectF(14 * s, 10 * s, width - 28 * s, 24 * s), tr("bend_err_title"), t["text"], 10.5, True,
             QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        legend = (
            f"■ 灰 基准    ■ 青 {self.caption}    --- 虚线 目标"
            if lang == "zh"
            else f"■ Baseline    ■ {self.caption}    --- Target"
        )
        text(p, QtCore.QRectF(14 * s, 34 * s, width - 28 * s, 20 * s), legend, t["text_3"], 8, False,
             QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        if not self.baseline:
            empty = "完成基准采集后显示各方向误差" if lang == "zh" else "Directional errors appear after baseline capture"
            text(p, QtCore.QRectF(16 * s, height * 0.36, width - 32 * s, height * 0.42), empty, t["text_3"], 10)
            p.end()
            return
        values = []
        for report in (self.baseline, self.latest):
            values.append({
                direction_id(row["label"]): row["heading_magnitude_error_deg"]
                for row in (report or {}).get("rows", [])
                if direction_id(row["label"])
            })
        maximum = max(self.target, *values[0].values(), *values[1].values(), 1.0)
        ceiling = math.ceil(maximum * 1.15)
        left = 52.0 * s
        right = width - 18.0 * s
        step = (right - left) / self.count
        band_h = (height - 84.0 * s) / 2.0
        bar_max_h = max(36.0, band_h * 0.66)
        for section in range(2):
            top = 64.0 * s + section * band_h
            bottom = top + bar_max_h
            sec_lbl = ("近端" if section == 0 else "远端") if lang == "zh" else ("Prox" if section == 0 else "Dist")
            text(p, QtCore.QRectF(8 * s, top - 8 * s, 40 * s, 18 * s), sec_lbl, t["text_2"], 8, True)
            text(p, QtCore.QRectF(8 * s, top + 12 * s, 40 * s, 18 * s), str(ceiling), t["text_3"], 8, mono=True)
            p.setPen(QtGui.QPen(QtGui.QColor(t["border"]), 1))
            p.drawLine(QtCore.QPointF(left, bottom), QtCore.QPointF(right, bottom))
            y = bottom - bar_max_h * self.target / ceiling
            p.setPen(QtGui.QPen(QtGui.QColor(t["warn"]), 1.2 * s, QtCore.Qt.DashLine))
            p.drawLine(QtCore.QPointF(left, y), QtCore.QPointF(right, y))
            for index in range(self.count):
                angle = index * 360 / self.count
                key = (section, angle)
                cx = left + (index + 0.5) * step
                bar = min(14 * s, step * 0.28)
                for j, color in enumerate((t["border_hi"], t["teal"])):
                    if key not in values[j]:
                        continue
                    v = values[j][key]
                    h = bar_max_h * v / ceiling
                    rect = QtCore.QRectF(cx + (j - 1) * bar, bottom - h, bar - 1.5, max(h, 1.5))
                    p.setPen(QtCore.Qt.NoPen)
                    p.setBrush(QtGui.QColor(color))
                    p.drawRoundedRect(rect, 2.0 * s, 2.0 * s)
                ang_lbl = f"{angle:g}°"
                if self.count <= 8 or index % 2 == 0:
                    text(p, QtCore.QRectF(cx - step / 2, bottom + 2 * s, step, 18 * s), ang_lbl, t["text_3"], 8, mono=True)
                before = values[0].get(key)
                after = values[1].get(key)
                tip = f"{sec_lbl} {ang_lbl}\n"
                tip += ("基准：" if lang == "zh" else "Base: ") + (f"{before:.2f}°" if before is not None else "—")
                tip += f"\n{self.caption}: " + (f"{after:.2f}°" if after is not None else "—")
                self.hits.append((QtCore.QRectF(cx - step / 2, top - 4 * s, step, band_h), tip))
        foot = "横轴为罗盘输入方位；悬停查看数值" if lang == "zh" else "X-axis: compass heading angle; hover for values"
        text(p, QtCore.QRectF(10 * s, height - 22 * s, width - 20 * s, 18 * s), foot, t["text_3"], 8)
        p.end()
