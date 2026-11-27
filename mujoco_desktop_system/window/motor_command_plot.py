"""Grouped motor displacement telemetry with bidirectional travel bars and dual-Y chart."""
from __future__ import annotations

from collections import deque
import math
import time

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt, QRectF, QSize
from PyQt5.QtGui import QColor, QFont, QPainter
from PyQt5.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStyleFactory, QVBoxLayout, QWidget,
)

from workbench_i18n import get_preferences, tr
from workbench_style import get_theme_tokens, get_ui_scale

NAMES = tuple(f"Motor {i + 1}" for i in range(6)) + ("Feed",)
SHORT_NAMES = ("M1", "M2", "M3", "M4", "M5", "M6", "Feed")
COLORS = ("#2266C5", "#008894", "#BA6419", "#8B56AE", "#347D44", "#C34460", "#135BEC")


def _curve_pen(color, *, dashed=False):
    pen = pg.mkPen(color, width=2, style=Qt.DashLine if dashed else Qt.SolidLine)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    return pen


class _TravelBar(QWidget):
    """3px precision micro-bar showing wire tension/travel direction and load."""

    def __init__(self, color: str, *, unipolar: bool = False, parent=None):
        super().__init__(parent)
        self._color = QColor(color)
        self._unipolar = unipolar
        self._ratio = 0.0
        self.setFixedHeight(4)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_value(self, value: float):
        if not math.isfinite(value):
            self._ratio = 0.0
        elif self._unipolar:
            self._ratio = max(0.0, min(1.0, value / 200.0))
        else:
            # Map typical ±10 mm wire displacement to full-scale half bar
            self._ratio = max(-1.0, min(1.0, value / 10.0))
        self.update()

    def set_color(self, color: str):
        self._color = QColor(color)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = get_theme_tokens(get_preferences().theme)
        w, h = float(self.width()), float(self.height())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["seg_track"]))
        p.drawRoundedRect(QRectF(0, 0, w, h), h / 2, h / 2)
        if abs(self._ratio) < 1e-4:
            return
        p.setBrush(self._color)
        if self._unipolar:
            fill_w = max(2.0, w * self._ratio)
            p.drawRoundedRect(QRectF(0, 0, fill_w, h), h / 2, h / 2)
        else:
            mid = w / 2.0
            span = max(2.0, (w / 2.0) * abs(self._ratio))
            x = mid if self._ratio >= 0 else mid - span
            p.drawRoundedRect(QRectF(x, 0, span, h), h / 2, h / 2)


class MotorReadout(QFrame):
    """Compact telemetry cell: short channel name + monospace reading + 3px travel bar."""

    def __init__(self, index: int, parent=None):
        super().__init__(parent)
        self.index = index
        self.setObjectName("feedReadout" if index == 6 else "motorReadout")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(0)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(3)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(3)

        self.name_lbl = QLabel(SHORT_NAMES[index])
        self.name_lbl.setObjectName("motorName")
        self.name_lbl.setStyleSheet(f"color: {COLORS[index]}; font-weight: 700;")
        top.addWidget(self.name_lbl)

        self.value = QLabel("—")
        self.value.setObjectName("motorValue")
        self.value.setAccessibleName(f"{NAMES[index]} target displacement")
        self.value.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value.setMinimumWidth(52)
        top.addWidget(self.value, 1)
        outer.addLayout(top)

        self.bar = _TravelBar(COLORS[index], unipolar=(index == 6), parent=self)
        outer.addWidget(self.bar)

        self.axis_description = "Left axis" if index < 6 else "Right axis"

    def update_value(self, value: float, unit: str):
        if np.isfinite(value):
            display_value = 0.0 if abs(value) < 0.0005 else value
            if abs(value) < 1000:
                text = f"{display_value:+.2f}" if self.index < 6 else f"{display_value:.2f}"
            elif abs(value) < 10000:
                text = f"{display_value:.1f}"
            else:
                text = f"{value:.2e}"
            self.value.setText(text)
            self.bar.set_value(float(value))
            self.setToolTip(f"{NAMES[self.index]} ({self.axis_description}) · {value:.6f} {unit}")
        else:
            self.value.setText("—")
            self.bar.set_value(float("nan"))
            self.setToolTip(f"{NAMES[self.index]} · No command available")


class MotorReadoutStrip(QFrame):
    """Physically grouped 3-bay strip: Proximal (M1-3) | Distal (M4-6) | Feed."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("motorReadouts")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.setFixedHeight(58)

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)

        self.cards = [MotorReadout(i, self) for i in range(7)]

        self.prox_bay, self.prox_caption = self._build_bay(
            tr("motor_prox_group"), self.cards[0:3], "motorBay"
        )
        self.dist_bay, self.dist_caption = self._build_bay(
            tr("motor_dist_group"), self.cards[3:6], "motorBay"
        )
        self.feed_bay, self.feed_caption = self._build_bay(
            tr("motor_feed_group"), [self.cards[6]], "feedBay"
        )

        row.addWidget(self.prox_bay, 5)
        row.addWidget(self.dist_bay, 5)
        row.addWidget(self.feed_bay, 3)

    @staticmethod
    def _build_bay(title: str, items: list[MotorReadout], obj_name: str):
        bay = QFrame()
        bay.setObjectName(obj_name)
        bay.setMinimumWidth(0)
        v = QVBoxLayout(bay)
        v.setContentsMargins(9, 6, 9, 6)
        v.setSpacing(4)
        cap_row = QHBoxLayout()
        cap_row.setContentsMargins(0, 0, 0, 0)
        cap = QLabel(title)
        cap.setObjectName("bayCaption")
        cap_row.addWidget(cap)
        if obj_name == "motorBay":
            cap_row.addStretch(1)
            unit_lbl = QLabel("mm")
            unit_lbl.setObjectName("bayCaption")
            cap_row.addWidget(unit_lbl)
        v.addLayout(cap_row)
        r = QHBoxLayout()
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(8)
        for item in items:
            r.addWidget(item, 1)
        v.addLayout(r)
        return bay, cap

    def minimumSizeHint(self):
        return QSize(300, 58)

    def apply_scale(self, scale: float, allow_tall: bool = False):
        s = max(0.92, min(1.55, float(scale)))
        if allow_tall:
            strip_h = min(92, max(64, int(round(63 * s))))
        else:
            strip_h = min(76, max(54, int(round(58 * min(s, 1.30)))))
        self.setFixedHeight(strip_h)
        bar_h = max(4, int(round(4.4 * s)))
        for card in self.cards:
            card.bar.setFixedHeight(bar_h)
        for bay in (self.prox_bay, self.dist_bay, self.feed_bay):
            px = max(8, int(round(9 * s)))
            py = max(5, int(round(6.5 * s)))
            bay.layout().setContentsMargins(px, py, px, py)

    def apply_language(self):
        self.prox_caption.setText(tr("motor_prox_group"))
        self.dist_caption.setText(tr("motor_dist_group"))
        self.feed_caption.setText(tr("motor_feed_group"))


def _motor_panel_qss(theme: str, scale: float = 1.0) -> str:
    t = get_theme_tokens(theme)
    s = max(0.90, min(1.55, float(scale)))

    def sc(v: float, lo: int = 9) -> int:
        return max(lo, int(round(v * s)))

    return f"""
        QFrame#motorPanel {{
            background: {t['surface']};
            border: 1px solid {t['border']};
            border-radius: {sc(9, 8)}px;
        }}
        QFrame#motorReadouts, QFrame#motorReadout, QFrame#feedReadout {{
            background: transparent; border: none;
        }}
        QFrame#motorBay {{
            background: {t['well']};
            border: 1px solid {t['border']};
            border-radius: {sc(7, 6)}px;
        }}
        QFrame#feedBay {{
            background: {t['accent_soft']};
            border: 1px solid {t['accent_line']};
            border-radius: {sc(7, 6)}px;
        }}
        QLabel {{
            background: transparent; border: none;
            font-family: "Microsoft YaHei UI", "Segoe UI";
            color: {t['text']};
        }}
        QLabel#motorTitle {{ font-size: {sc(15, 14)}px; font-weight: 700; color: {t['text']}; }}
        QLabel#motorSubtitle {{
            font-family: "Consolas", "Microsoft YaHei UI";
            font-size: {sc(12, 11)}px; font-weight: 600;
            color: {t['text_2']};
            background: {t['well']};
            border: 1px solid {t['border']};
            border-radius: 5px;
            padding: 2px {sc(7, 6)}px;
        }}
        QLabel#motorAxisHint {{ font-size: {sc(11, 10)}px; color: {t['text_3']}; }}
        QLabel#bayCaption {{ font-size: {sc(10, 10)}px; font-weight: 700; color: {t['text_3']}; }}
        QLabel#motorName {{ font-size: {sc(12, 11)}px; font-weight: 700; }}
        QLabel#motorValue {{ font-family: "Consolas"; font-size: {sc(14, 13)}px; font-weight: 700; color: {t['text']}; }}
        QPushButton#motorFit {{
            min-height: {sc(22, 20)}px; padding: 2px {sc(10, 8)}px; border-radius: {sc(6, 5)}px;
            border: 1px solid {t['border_hi']}; background: {t['surface']};
            color: {t['text_2']}; font-size: {sc(12, 11)}px; font-weight: 600;
        }}
        QPushButton#motorFit:hover {{ background: {t['hover']}; border-color: {t['accent']}; color: {t['accent']}; }}
        QPushButton#motorFit:pressed {{ background: {t['pressed']}; }}
        QPushButton#motorFit:focus {{ border-color: {t['accent']}; }}
    """


def refresh_motor_command_plot_style(owner, scale: float | None = None):
    """Apply active theme colors, responsive scale, and ZH/EN labels to the motor plot panel."""
    if not hasattr(owner, "motor_panel"):
        return
    prefs = get_preferences()
    s = get_ui_scale() if scale is None else float(scale)
    t = get_theme_tokens(prefs.theme)
    owner.motor_panel.setStyleSheet(_motor_panel_qss(prefs.theme, s))
    if hasattr(owner, "motor_title_label"):
        owner.motor_title_label.setText(tr("motor_title"))
    if hasattr(owner, "motor_axis_hint_label"):
        owner.motor_axis_hint_label.setText(tr("motor_axis_hint"))
    if hasattr(owner, "motor_fit_button"):
        owner.motor_fit_button.setText(tr("motor_fit"))
    win_h = owner.height() if hasattr(owner, "height") else 1000
    if hasattr(owner, "motor_readout_strip"):
        owner.motor_readout_strip.apply_scale(s, allow_tall=(win_h > 1220))
        owner.motor_readout_strip.apply_language()
        feed_card = owner.motor_readout_strip.cards[6]
        feed_card.name_lbl.setStyleSheet(f"color: {t['accent']}; font-weight: 700;")
        feed_card.bar.set_color(t["accent"])
    if hasattr(owner, "graph_widget"):
        # Keep motor_panel <= 340px up through 1920x1200; expand generously on 2K/4K fullscreen
        if win_h <= 1220:
            g_h = max(164, int(round(172 * min(s, 1.06))))
        else:
            g_h = max(210, min(320, int(round(178 * s * 1.12))))
        if owner.graph_widget.height() != g_h:
            owner.graph_widget.setFixedHeight(g_h)
        axis_w = max(58, int(round(62 * s)))
        owner.graph_widget.getAxis("left").setWidth(axis_w)
        owner.graph_widget.getAxis("right").setWidth(axis_w)
        owner.graph_widget.setBackground(t["surface"])
        tick_pt = max(9, int(round(9 * s)))
        for name in ("left", "right", "bottom"):
            axis = owner.graph_widget.getAxis(name)
            axis.setPen(pg.mkPen(t["border_hi"]))
            axis.setTextPen(pg.mkPen(t["text_2"]))
            axis.setTickFont(QFont("Consolas", tick_pt))
        lbl_px = max(12, int(round(12 * s)))
        label_style = {"color": t["text_2"], "font-family": "Microsoft YaHei UI", "font-size": f"{lbl_px}px"}
        time_text = tr("motor_time_axis")
        if owner.graph_widget.isVisible():
            if getattr(owner, "_last_motor_bottom_label", None) != (time_text, t["text_2"], lbl_px):
                owner._last_motor_bottom_label = (time_text, t["text_2"], lbl_px)
                owner.graph_widget.setLabel("bottom", time_text, **label_style)
                units_cur = getattr(owner, "axis_plot_units", "mm") or "mm"
                label_unit = "mm" if units_cur == "mm" else "ctrl units"
                owner.graph_widget.setLabel("left", f"Motor ({label_unit})", **label_style)
                owner.graph_widget.setLabel("right", f"Feed ({label_unit})", **label_style)
        else:
            owner._motor_label_dirty = True
        units = getattr(owner, "axis_plot_units", "mm") or "mm"
        if hasattr(owner, "motor_plot_subtitle"):
            owner.motor_plot_subtitle.setText(
                tr("motor_sub_mm") if units == "mm" else tr("motor_sub_ctrl")
            )


def build_motor_command_plot(owner, layout):
    prefs = get_preferences()
    t = get_theme_tokens(prefs.theme)

    panel = owner.motor_panel = QFrame()
    panel.setObjectName("motorPanel")
    panel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
    panel.setStyleSheet(_motor_panel_qss(prefs.theme))

    contents = QVBoxLayout(panel)
    contents.setContentsMargins(10, 8, 10, 8)
    contents.setSpacing(6)

    header = QHBoxLayout()
    header.setSpacing(8)
    title = owner.motor_title_label = QLabel(tr("motor_title"))
    title.setObjectName("motorTitle")
    header.addWidget(title)
    subtitle = owner.motor_plot_subtitle = QLabel(tr("motor_sub_mm"))
    subtitle.setObjectName("motorSubtitle")
    header.addWidget(subtitle)
    hint = owner.motor_axis_hint_label = QLabel(tr("motor_axis_hint"))
    hint.setObjectName("motorAxisHint")
    header.addWidget(hint)
    header.addStretch(1)
    fit = owner.motor_fit_button = QPushButton(tr("motor_fit"))
    fit.setObjectName("motorFit")
    fit.setToolTip("自动适配两侧位移坐标轴和当前时间范围")
    header.addWidget(fit)
    contents.addLayout(header)

    strip = owner.motor_readout_strip = MotorReadoutStrip(panel)
    contents.addWidget(strip)
    owner.axis_pos_labels = [card.value for card in strip.cards]

    graph = owner.graph_widget = pg.PlotWidget()
    graph.setBackground(t["surface"])
    graph.setAntialiasing(True)
    graph.setFixedHeight(172)
    graph.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    graph.showGrid(x=False, y=True, alpha=0.18)
    graph.showAxis("right")
    plot = graph.getPlotItem()
    plot.hideButtons()
    for name in ("left", "right", "bottom", "top"):
        axis = graph.getAxis(name)
        axis.enableAutoSIPrefix(False)
        if name != "top":
            axis.setPen(pg.mkPen(t["border_hi"]))
            axis.setTextPen(pg.mkPen(t["text_2"]))
            axis.setTickFont(QFont("Consolas", 9))
    owner._last_motor_bottom_label = (tr("motor_time_axis"), t["text_2"])
    owner._motor_label_dirty = False
    graph.setLabel(
        "bottom",
        tr("motor_time_axis"),
        **{"color": t["text_2"], "font-family": "Microsoft YaHei UI", "font-size": "12px"},
    )
    owner._motor_plot_dirty = False
    owner._motor_latest_values = None
    orig_show = graph.showEvent

    def _flush_deferred_motor_plot():
        if not getattr(owner, "_motor_plot_dirty", False):
            return
        owner._motor_plot_dirty = False
        latest = getattr(owner, "_motor_latest_values", None)
        if latest is not None:
            vals, latest_units = latest
            for val, card in zip(vals, owner.motor_readout_strip.cards):
                card.update_value(float(val), latest_units)
        n = len(owner.axis_times)
        if n > 0:
            x_arr = np.fromiter(owner.axis_times, dtype=float, count=n)
            for history, curve in zip(owner.axis_histories, owner.curves):
                y_arr = np.fromiter(history, dtype=float, count=len(history))
                curve.setData(x_arr, y_arr, connect="finite")

    owner._flush_deferred_motor_plot = _flush_deferred_motor_plot

    def _on_graph_show(ev):
        orig_show(ev)
        _flush_deferred_motor_plot()
        if getattr(owner, "_motor_label_dirty", False):
            owner._motor_label_dirty = False
            from PyQt5.QtCore import QTimer
            QTimer.singleShot(0, lambda: refresh_motor_command_plot_style(owner))

    graph.showEvent = _on_graph_show
    graph.getAxis("left").setWidth(62)
    graph.getAxis("right").setWidth(62)

    main_view = plot.vb
    feed_view = owner.feed_view = pg.ViewBox()
    plot.scene().addItem(feed_view)
    graph.getAxis("right").linkToView(feed_view)
    feed_view.setXLink(main_view)
    feed_view.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

    align_guard = {"busy": False}

    def align_views():
        if align_guard["busy"]:
            return
        rect = main_view.sceneBoundingRect()
        if rect.width() <= 1.0 or rect.height() <= 1.0:
            return
        align_guard["busy"] = True
        try:
            feed_view.setGeometry(rect)
            feed_view.linkedViewChanged(main_view, feed_view.XAxis)
        finally:
            align_guard["busy"] = False

    owner._align_motor_views = align_views
    main_view.sigResized.connect(align_views)
    align_views()

    owner.curves = [
        graph.plot(name=name, pen=_curve_pen(color), antialias=True)
        for name, color in zip(NAMES[:6], COLORS[:6])
    ]
    feed_curve = pg.PlotCurveItem(
        name=NAMES[6], pen=_curve_pen("#1E293B", dashed=True), antialias=True
    )
    feed_view.addItem(feed_curve)
    owner.curves.append(feed_curve)
    graph.setToolTip("Motor 目标位移对应左轴，Feed 进给位移对应右轴，时间轴相同。")
    contents.addWidget(graph)

    def fit_view():
        main_view.enableAutoRange(x=True, y=True)
        feed_view.enableAutoRange(axis=pg.ViewBox.YAxis, enable=True)

    fit.clicked.connect(fit_view)
    history_len = int(getattr(owner, "axis_history_len", prefs.data.get("plot_history_len", 300)))
    owner.axis_histories = [deque(maxlen=history_len) for _ in NAMES]
    owner.axis_times = deque(maxlen=history_len)
    owner.axis_plot_origin = None
    owner.axis_plot_units = None
    layout.addWidget(panel)
    refresh_motor_command_plot_style(owner)
    update_motor_command_plot(
        owner,
        [np.nan] * 7,
        units="mm" if getattr(owner, "initial_environment", "") == "simulation" else "controller units",
    )


def update_motor_command_plot(owner, values, *, units, now=None):
    """Sample elapsed wall time; unavailable commands remain gaps, never zeros."""
    values = np.asarray(values, dtype=float)
    if values.shape != (7,):
        raise ValueError("Expected six bending commands and one feed command")
    units = "controller units" if units == "控制器单位" else units
    if owner.axis_plot_units != units:
        owner.axis_plot_units = units
        owner.axis_plot_origin = None
        owner.axis_times.clear()
        for history in owner.axis_histories:
            history.clear()
        label_unit = "mm" if units == "mm" else "ctrl units"
        owner.motor_plot_subtitle.setText(
            tr("motor_sub_mm") if units == "mm" else tr("motor_sub_ctrl")
        )
        if owner.graph_widget.isVisible():
            t = get_theme_tokens(get_preferences().theme)
            style = {"color": t["text_2"], "font-family": "Microsoft YaHei UI", "font-size": "12px"}
            owner.graph_widget.setLabel("left", f"Motor ({label_unit})", **style)
            owner.graph_widget.setLabel("right", f"Feed ({label_unit})", **style)
            owner.motor_fit_button.click()
        else:
            owner._motor_label_dirty = True
    stamp = time.monotonic() if now is None else float(now)
    if owner.axis_plot_origin is None:
        owner.axis_plot_origin = stamp
    owner.axis_times.append(stamp - owner.axis_plot_origin)
    for value, history in zip(values, owner.axis_histories):
        history.append(float(value))
    owner._motor_latest_values = (values.copy(), units)
    if not owner.motor_panel.isVisible():
        owner._motor_plot_dirty = True
        return
    owner._motor_plot_dirty = False
    n = len(owner.axis_times)
    x_arr = np.fromiter(owner.axis_times, dtype=float, count=n)
    for value, card, history, curve in zip(
        values, owner.motor_readout_strip.cards, owner.axis_histories, owner.curves
    ):
        card.update_value(float(value), units)
        y_arr = np.fromiter(history, dtype=float, count=len(history))
        curve.setData(x_arr, y_arr, connect="finite")
