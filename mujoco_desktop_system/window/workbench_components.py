"""Precision medical-instrument Qt widgets for the redesigned BronchTwin UI.

All components are pure PyQt5 (QWidget/QPainter/QToolBar/QDialog) with zero
extra third-party dependencies and full runtime ZH/EN hot-switching support.
"""
from __future__ import annotations

from collections import deque
import math

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QFont, QPainter, QPainterPath, QPen

from workbench_i18n import get_preferences, tr
from workbench_style import get_theme_tokens, get_ui_scale


class BrandMark(QtWidgets.QWidget):
    """Minimal geometric airway-branch emblem painted in native vector quality."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(22, 22)
        self._accent = QColor("#135BEC")

    def set_accent(self, color: str):
        self._accent = QColor(color)
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fill = QColor(self._accent)
        fill.setAlpha(30)
        p.setBrush(fill)
        p.setPen(QPen(self._accent, 1.3))
        p.drawRoundedRect(QtCore.QRectF(1.5, 1.5, 19.0, 19.0), 5.0, 5.0)
        pen = QPen(self._accent, 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.drawLine(QtCore.QPointF(11.0, 5.0), QtCore.QPointF(11.0, 11.4))
        p.drawLine(QtCore.QPointF(11.0, 11.4), QtCore.QPointF(6.5, 16.5))
        p.drawLine(QtCore.QPointF(11.0, 11.4), QtCore.QPointF(15.5, 16.5))


class GearIconButton(QtWidgets.QPushButton):
    """Crisp top-bar settings button with vector gear icon + current language tag."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsButton")
        self.setCursor(Qt.PointingHandCursor)
        self.setMinimumHeight(28)
        self.setIcon(self._make_gear_icon("#4D5E73"))
        self.setIconSize(QtCore.QSize(16, 16))
        self.refresh_text()

    @staticmethod
    def _make_gear_icon(color_hex: str) -> QtGui.QIcon:
        pix = QtGui.QPixmap(20, 20)
        pix.fill(Qt.transparent)
        p = QPainter(pix)
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(QColor(color_hex), 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        cx, cy = 10.0, 10.0
        p.drawEllipse(QtCore.QPointF(cx, cy), 3.0, 3.0)
        p.drawEllipse(QtCore.QPointF(cx, cy), 6.2, 6.2)
        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            p.drawLine(
                QtCore.QPointF(cx + math.cos(rad) * 6.2, cy + math.sin(rad) * 6.2),
                QtCore.QPointF(cx + math.cos(rad) * 8.4, cy + math.sin(rad) * 8.4),
            )
        p.end()
        return QtGui.QIcon(pix)

    def apply_theme(self, theme: str):
        t = get_theme_tokens(theme)
        self.setIcon(self._make_gear_icon(t["text_2"]))

    def refresh_text(self):
        self.setText(f" {tr('lang_badge')}")
        self.setToolTip(tr("settings_tooltip"))


def make_nav_icon(kind: str, color_hex: str) -> QtGui.QIcon:
    """Render crisp 15x15 vector navigation icons matching v2 mockup SVGs."""
    pix = QtGui.QPixmap(16, 16)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(color_hex), 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    if kind == "calibration":
        p.drawEllipse(QtCore.QPointF(8.0, 8.0), 5.2, 5.2)
        p.drawLine(QtCore.QPointF(8.0, 1.2), QtCore.QPointF(8.0, 4.0))
        p.drawLine(QtCore.QPointF(8.0, 12.0), QtCore.QPointF(8.0, 14.8))
        p.drawLine(QtCore.QPointF(1.2, 8.0), QtCore.QPointF(4.0, 8.0))
        p.drawLine(QtCore.QPointF(12.0, 8.0), QtCore.QPointF(14.8, 8.0))
    elif kind == "control":
        p.drawRoundedRect(QtCore.QRectF(2.0, 2.2, 4.8, 4.8), 1.0, 1.0)
        p.drawRoundedRect(QtCore.QRectF(9.2, 2.2, 4.8, 4.8), 1.0, 1.0)
        path = QPainterPath()
        path.moveTo(2.0, 12.5)
        path.lineTo(5.0, 12.5)
        path.lineTo(6.8, 10.5)
        path.lineTo(9.2, 13.4)
        path.lineTo(11.6, 10.2)
        path.lineTo(14.0, 12.5)
        p.drawPath(path)
    elif kind == "navigation":
        path = QPainterPath()
        path.moveTo(3.2, 12.8)
        path.cubicTo(4.6, 8.0, 7.0, 8.5, 8.4, 6.6)
        path.cubicTo(9.8, 4.8, 11.0, 3.6, 12.8, 3.2)
        p.drawPath(path)
        p.setBrush(QColor(color_hex))
        p.drawEllipse(QtCore.QPointF(3.2, 12.8), 1.5, 1.5)
        p.drawEllipse(QtCore.QPointF(12.8, 3.2), 1.5, 1.5)
    elif kind == "sync":
        p.drawLine(QtCore.QPointF(2.5, 5.8), QtCore.QPointF(13.5, 5.8))
        p.drawLine(QtCore.QPointF(10.8, 3.2), QtCore.QPointF(13.5, 5.8))
        p.drawLine(QtCore.QPointF(13.5, 10.2), QtCore.QPointF(2.5, 10.2))
        p.drawLine(QtCore.QPointF(5.2, 12.8), QtCore.QPointF(2.5, 10.2))
    elif kind == "bend":
        path = QPainterPath()
        path.moveTo(3.0, 12.6)
        path.quadTo(4.2, 5.4, 12.6, 5.2)
        p.drawPath(path)
        p.drawLine(QtCore.QPointF(3.0, 12.6), QtCore.QPointF(7.2, 12.6))
        p.drawEllipse(QtCore.QPointF(12.6, 5.2), 1.6, 1.6)
    p.end()
    return QtGui.QIcon(pix)


class InstrumentTopBar(QtWidgets.QToolBar):
    """Exact v2 50px top bar: Mode & Links | Centered Icon Segmented Nav | Quick Actions & Settings."""

    settings_requested = QtCore.pyqtSignal()
    ct_modeling_requested = QtCore.pyqtSignal()
    breathing_toggled = QtCore.pyqtSignal(bool)
    reset_requested = QtCore.pyqtSignal()
    page_selected = QtCore.pyqtSignal(int)

    _TAB_SPECS = (
        ("calibration", "tab_calibration"),
        ("control", "tab_control"),
        ("navigation", "tab_navigation"),
        ("sync", "tab_sync"),
        ("bend", "tab_bend"),
    )

    def __init__(self, parent=None):
        super().__init__("BronchTwin", parent)
        self.setObjectName("instrumentTopBar")
        self.setMovable(False)
        self.setFloatable(False)
        self.setContextMenuPolicy(Qt.PreventContextMenu)

        self._container = QtWidgets.QWidget(self)
        row = QtWidgets.QHBoxLayout(self._container)
        row.setContentsMargins(2, 1, 2, 1)
        row.setSpacing(8)

        # Left: Mode Status Pill + Compact Hardware Link Micro-Strip
        self.mode_pill = QtWidgets.QLabel("● " + tr("sim_standby"))
        self.mode_pill.setObjectName("statusPill")
        self.mode_pill.setProperty("state", "accent")
        row.addWidget(self.mode_pill)

        self.hw_frame = QtWidgets.QFrame(self._container)
        self.hw_frame.setObjectName("hwLinkStrip")
        hw_layout = QtWidgets.QHBoxLayout(self.hw_frame)
        hw_layout.setContentsMargins(9, 3, 9, 3)
        hw_layout.setSpacing(6)
        self.hw_label = QtWidgets.QLabel()
        self.hw_label.setObjectName("hwLinkText")
        hw_layout.addWidget(self.hw_label)
        row.addWidget(self.hw_frame)

        row.addStretch(1)

        # Center: Unified Segmented Pill Track with Crisp Vector Icons
        self.seg_track = QtWidgets.QFrame(self._container)
        self.seg_track.setObjectName("segmentedTrack")
        seg_layout = QtWidgets.QHBoxLayout(self.seg_track)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(2)
        self.nav_group = QtWidgets.QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: list[QtWidgets.QPushButton] = []
        for idx, (icon_kind, i18n_key) in enumerate(self._TAB_SPECS):
            btn = QtWidgets.QPushButton(tr(i18n_key), self.seg_track)
            btn.setObjectName("segNavBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setIconSize(QtCore.QSize(14, 14))
            btn.setProperty("iconKind", icon_kind)
            btn.setProperty("i18nKey", i18n_key)
            self.nav_group.addButton(btn, idx)
            self.nav_buttons.append(btn)
            seg_layout.addWidget(btn)
        self.nav_group.buttonClicked[int].connect(self._on_nav_clicked)
        row.addWidget(self.seg_track)

        row.addStretch(1)

        # Right: CT 3D Modeling + Breathing toggle + Sim Reset + Divider + Gear Settings Button
        self.ct_btn = QtWidgets.QPushButton("◈ " + tr("ct_builder_btn"))
        self.ct_btn.setObjectName("chipButton")
        self.ct_btn.setCursor(Qt.PointingHandCursor)
        self.ct_btn.setToolTip(tr("ct_builder_tip"))
        self.ct_btn.clicked.connect(self.ct_modeling_requested.emit)
        row.addWidget(self.ct_btn)

        self.breath_btn = QtWidgets.QPushButton("● " + tr("breath_on"))
        self.breath_btn.setCheckable(True)
        self.breath_btn.setChecked(True)
        self.breath_btn.setObjectName("chipButton")
        self.breath_btn.setCursor(Qt.PointingHandCursor)
        self.breath_btn.clicked.connect(self._on_breath_clicked)
        row.addWidget(self.breath_btn)

        self.reset_btn = QtWidgets.QPushButton(tr("sim_reset"))
        self.reset_btn.setObjectName("chipButton")
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.clicked.connect(self.reset_requested.emit)
        row.addWidget(self.reset_btn)

        sep = QtWidgets.QFrame(self._container)
        sep.setFrameShape(QtWidgets.QFrame.VLine)
        sep.setFixedHeight(20)
        sep.setStyleSheet("color: #D7DFEA;")
        self._sep = sep
        row.addWidget(sep)

        self.settings_btn = GearIconButton(self._container)
        self.settings_btn.clicked.connect(self.settings_requested.emit)
        row.addWidget(self.settings_btn)

        self.addWidget(self._container)
        self._last_hw = (False, False, False)
        self._last_mode = ("simulation", False)
        self._current_page = 0
        self.set_current_page(0)
        self.set_hardware_links(False, False, False)
        self.apply_theme(get_preferences().theme)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Match v2's `hidden xl:flex` so narrow 1366px screens keep centered nav roomy
        self.hw_frame.setVisible(self.width() >= 1420)

    def _on_nav_clicked(self, index: int):
        self._current_page = index
        self._refresh_nav_icons()
        self.page_selected.emit(index)

    def set_current_page(self, index: int):
        if not (0 <= index < len(self.nav_buttons)):
            return
        self._current_page = index
        blocker = QtCore.QSignalBlocker(self.nav_group)
        self.nav_buttons[index].setChecked(True)
        del blocker
        self._refresh_nav_icons()

    def _refresh_nav_icons(self):
        t = get_theme_tokens(get_preferences().theme)
        for idx, btn in enumerate(self.nav_buttons):
            color = t["accent"] if idx == self._current_page else t["text_2"]
            btn.setIcon(make_nav_icon(btn.property("iconKind"), color))

    def _on_breath_clicked(self, checked: bool):
        self.breath_btn.setText(("● " if checked else "○ ") + (tr("breath_on") if checked else tr("breath_off")))
        self.breathing_toggled.emit(checked)

    def sync_breathing(self, enabled: bool, available: bool):
        blocker = QtCore.QSignalBlocker(self.breath_btn)
        self.breath_btn.setChecked(bool(enabled))
        self.breath_btn.setText(("● " if enabled else "○ ") + (tr("breath_on") if enabled else tr("breath_off")))
        self.breath_btn.setEnabled(bool(available))
        del blocker

    def set_mode_state(self, env: str, sim_running: bool):
        self._last_mode = (env, sim_running)
        if env == "simulation":
            text = tr("sim_running") if sim_running else tr("sim_standby")
            state = "ok" if sim_running else "accent"
        else:
            text = tr("real_mode")
            state = "accent"
        self.mode_pill.setText("● " + text)
        if self.mode_pill.property("state") != state:
            self.mode_pill.setProperty("state", state)
            self.mode_pill.style().unpolish(self.mode_pill)
            self.mode_pill.style().polish(self.mode_pill)
        self.reset_btn.setEnabled(bool(env == "simulation" and sim_running))

    def set_hardware_links(self, blender_ok: bool, ndi_ok: bool, trio_ok: bool):
        self._last_hw = (blender_ok, ndi_ok, trio_ok)
        t = get_theme_tokens(get_preferences().theme)
        ok_c = t["ok"]
        off_c = t["text_3"]

        def badge(name, on):
            return (
                f"{name} <span style='color:{ok_c if on else off_c};font-weight:700;'>"
                f"{'●' if on else '○'}</span>"
            )

        self.hw_label.setText(
            f"{badge('Blender', blender_ok)} &nbsp;|&nbsp; "
            f"{badge('NDI', ndi_ok)} &nbsp;|&nbsp; "
            f"{badge('Trio', trio_ok)}"
        )

    def apply_theme(self, theme: str):
        t = get_theme_tokens(theme)
        self.settings_btn.apply_theme(theme)
        self._sep.setStyleSheet(f"color: {t['border']};")
        self._refresh_nav_icons()
        self.set_hardware_links(*self._last_hw)

    def apply_scale(self, scale: float):
        s = max(0.90, min(1.60, float(scale)))
        ico = max(14, int(round(14 * s)))
        for btn in self.nav_buttons:
            btn.setIconSize(QtCore.QSize(ico, ico))
        gear_ico = max(15, int(round(16 * s)))
        self.settings_btn.setIconSize(QtCore.QSize(gear_ico, gear_ico))
        self.settings_btn.setMinimumHeight(max(26, int(round(28 * s))))
        self._sep.setFixedHeight(max(18, int(round(20 * s))))
        pad = max(3, int(round(3 * s)))
        self.seg_track.layout().setContentsMargins(pad, pad, pad, pad)
        self.hw_frame.setVisible(self.width() >= int(round(1400 * min(s, 1.15))))

    def apply_language(self):
        for btn in self.nav_buttons:
            btn.setText(tr(btn.property("i18nKey")))
        self.set_mode_state(*self._last_mode)
        checked = self.breath_btn.isChecked()
        self.breath_btn.setText(("● " if checked else "○ ") + (tr("breath_on") if checked else tr("breath_off")))
        self.reset_btn.setText(tr("sim_reset"))
        self.ct_btn.setText("◈ " + tr("ct_builder_btn"))
        self.ct_btn.setToolTip(tr("ct_builder_tip"))
        self.settings_btn.refresh_text()


class ScopeBadgeOverlay(QtCore.QObject):
    """Crisp raster optical header strip above a 1:1 endoscope viewport with resolution + live FPS."""

    def __init__(self, host_widget: QtWidgets.QWidget, title_key: str, *,
                 dot_color: str = "#34D399", resolution_text: str | None = "—×—",
                 show_lumen_bar: bool = False):
        super().__init__(host_widget)
        self.host = host_widget
        self._title_key = title_key
        self._dot_color = dot_color
        self._show_hud = True
        self._frame_times: deque[float] = deque(maxlen=20)
        self._last_fps_update_s: float = 0.0
        self._fps_active: bool = False
        self._fps_value: float = 0.0

        bar = getattr(host_widget, "header_bar", host_widget)
        self.bar = bar
        bar.setObjectName("scopeHeaderBar")
        bar.setAttribute(Qt.WA_StyledBackground, True)

        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(10, 0, 10, 0)
        row.setSpacing(5)

        self.dot_lbl = QtWidgets.QLabel("●", bar)
        self.dot_lbl.setStyleSheet(f"color: {dot_color}; font-size: 9px; background: transparent;")
        self.title_lbl = QtWidgets.QLabel(tr(title_key), bar)
        self.title_lbl.setStyleSheet("color: #F1F5F9; font-weight: 600; background: transparent;")
        row.addWidget(self.dot_lbl)
        row.addWidget(self.title_lbl)
        row.addStretch(1)

        self.lumen_lbl = None
        if show_lumen_bar:
            self.lumen_lbl = QtWidgets.QLabel("", bar)
            self.lumen_lbl.hide()
            row.addWidget(self.lumen_lbl)

        self.res_lbl = QtWidgets.QLabel(resolution_text or "—×—", bar)
        row.addWidget(self.res_lbl)

        self.fps_lbl = QtWidgets.QLabel("— FPS", bar)
        row.addWidget(self.fps_lbl)

        host_widget.installEventFilter(self)
        self.reposition()

    def set_resolution(self, width: int, height: int):
        if width > 0 and height > 0:
            txt = f"{int(width)}×{int(height)}"
            if self.res_lbl.text() != txt:
                self.res_lbl.setText(txt)

    def record_frame(self, now: float | None = None):
        import time as _time
        t_now = _time.perf_counter() if now is None else float(now)
        if self._frame_times and t_now < self._frame_times[-1]:
            self._frame_times.clear()
            self._last_fps_update_s = 0.0
        self._frame_times.append(t_now)
        if self._fps_active and (t_now - self._last_fps_update_s) < 0.20:
            return
        if len(self._frame_times) >= 2:
            span = self._frame_times[-1] - self._frame_times[0]
            if span > 1e-4:
                self._last_fps_update_s = t_now
                self._fps_value = (len(self._frame_times) - 1) / span
                self._fps_active = True
                self._update_fps_text()
                self._style_badges()

    def decay_if_stale(self, now: float | None = None):
        import time as _time
        t_now = _time.perf_counter() if now is None else float(now)
        if self._frame_times and (t_now - self._frame_times[-1]) > 1.5:
            self._frame_times.clear()
            if self._fps_active:
                self._fps_active = False
                self._fps_value = 0.0
                self.fps_lbl.setText("— FPS")
                self._style_badges()

    def _bar_w(self) -> int:
        bw = self.bar.width()
        return bw if bw > 40 else self.host.width()

    def _update_fps_text(self):
        if not self._fps_active:
            self.fps_lbl.setText("— FPS")
            return
        if self._bar_w() < 275:
            self.fps_lbl.setText(f"{int(round(self._fps_value))} FPS")
        else:
            self.fps_lbl.setText(f"{self._fps_value:.1f} FPS")

    def _update_title_text(self):
        full = tr(self._title_key)
        if self._bar_w() < 265:
            en = get_preferences().language == "en"
            if self._title_key == "virt_view":
                short = "Virt · VTK" if en else "虚拟 · VTK"
            elif self._title_key == "real_view":
                short = "Real Scope" if en else "实机相机"
            else:
                short = full
            self.title_lbl.setText(short)
        else:
            self.title_lbl.setText(full)

    def _style_badges(self):
        w = self._bar_w()
        s = max(0.88, min(1.50, max(180, w) / 380.0))
        f_sub = max(9, int(round(10.2 * s)))
        px = 4 if w < 275 else max(5, int(round(6 * s)))
        self.res_lbl.setStyleSheet(
            f"color: #CBD5E1; font-family: Consolas; font-size: {f_sub}px; font-weight: 600; "
            f"background: #1B2638; border-radius: 4px; padding: 1px {px}px;"
        )
        if self._fps_active:
            self.fps_lbl.setStyleSheet(
                f"color: #6EE7B7; font-family: Consolas; font-size: {f_sub}px; font-weight: 700; "
                f"background: rgba(16, 185, 129, 36); border-radius: 4px; padding: 1px {px}px;"
            )
        else:
            self.fps_lbl.setStyleSheet(
                f"color: #94A3B8; font-family: Consolas; font-size: {f_sub}px; font-weight: 600; "
                f"background: #1B2638; border-radius: 4px; padding: 1px {px}px;"
            )

    def set_dot_active(self, active: bool):
        self._dot_color = "#34D399" if active else "#64748B"
        self.reposition()

    def update_lumen(self, cx: float | None, cy: float | None, offset_px: float | None = None):
        if self.lumen_lbl is None:
            return
        if cx is None or cy is None or not self._show_hud:
            self.lumen_lbl.hide()
            return
        txt = f"C:({int(round(cx))},{int(round(cy))})"
        if offset_px is not None and max(self.host.width(), self.bar.width()) >= 340:
            txt += f" Δ{int(round(offset_px))}px"
        self.lumen_lbl.setText(txt)
        self.lumen_lbl.show()

    def set_hud_visible(self, visible: bool):
        self._show_hud = bool(visible)
        if self.lumen_lbl is not None and not self._show_hud:
            self.lumen_lbl.hide()

    def apply_language(self):
        self._update_title_text()

    def reposition(self):
        w = self._bar_w()
        if w < 60:
            return
        s = max(0.88, min(1.50, w / 380.0))
        f_title = max(11, int(round(12.0 * s)))
        f_sub = max(9, int(round(10.2 * s)))
        rad = max(6, int(round(7 * s)))
        px = 6 if w < 275 else max(8, int(round(10 * s)))
        self.bar.setStyleSheet(
            f"QFrame#scopeHeaderBar {{ background: #111827; "
            f"border-bottom: 1px solid #1E293B; "
            f"border-top-left-radius: {rad}px; border-top-right-radius: {rad}px; }}"
        )
        if self.bar.layout() is not None:
            self.bar.layout().setContentsMargins(px, 0, px, 0)
            self.bar.layout().setSpacing(4 if w < 275 else 5)
        self.dot_lbl.setStyleSheet(
            f"color: {self._dot_color}; font-size: {max(8, int(round(9 * s)))}px; background: transparent;"
        )
        self.title_lbl.setStyleSheet(
            f"color: #F1F5F9; font-size: {f_title}px; font-weight: 600; background: transparent;"
        )
        self._update_title_text()
        self._update_fps_text()
        self._style_badges()
        if self.lumen_lbl is not None:
            self.lumen_lbl.setStyleSheet(
                f"color: #6EE7B7; font-family: Consolas, 'Microsoft YaHei UI'; font-size: {f_sub}px; "
                f"font-weight: 600; background: rgba(16, 185, 129, 36); border-radius: 4px; padding: 1px 5px;"
            )

    def eventFilter(self, watched, event):
        if watched is self.host and event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
            self.reposition()
        return False


class FloatingHudPill(QtWidgets.QWidget):
    """Floating v2 HUD capsule over white VTK OpenGL without Win32 HWND ghosting or High-DPI seam lines.

    Uses ``autoFillBackground`` + physical-pixel-aligned geometry (multiples of 4
    logical px so 100%/125%/150%/175%/200% DPI always map to exact integer Win32
    HWND dimensions with zero unpainted black overhang scanlines).
    """

    def __init__(self, parent: QtWidgets.QWidget | None = None):
        super().__init__(parent)
        self._radius = 8.0
        self._vp_bg = QtGui.QColor("#FFFFFF")
        self._pill_bg = QtGui.QColor("#F4F6FA")
        self._pill_border = QtGui.QColor("#C5D0E0")
        self.setAutoFillBackground(True)
        self._sync_palette()

    def _sync_palette(self):
        pal = self.palette()
        pal.setColor(QtGui.QPalette.Window, self._vp_bg)
        pal.setColor(QtGui.QPalette.Base, self._vp_bg)
        self.setPalette(pal)

    def set_colors(self, vp_bg: str, pill_bg: str, pill_border: str):
        self._vp_bg = QtGui.QColor(vp_bg)
        self._pill_bg = QtGui.QColor(pill_bg)
        self._pill_border = QtGui.QColor(pill_border)
        self._sync_palette()
        self.update()

    def set_radius(self, r: float):
        self._radius = float(r)
        self.update()

    def paintEvent(self, event):
        p = QtGui.QPainter(self)
        p.setClipping(False)
        p.fillRect(QtCore.QRectF(-2.0, -2.0, self.width() + 4.0, self.height() + 4.0), self._vp_bg)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        rect = QtCore.QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)
        p.setBrush(self._pill_bg)
        p.setPen(QtGui.QPen(self._pill_border, 1.0))
        p.drawRoundedRect(rect, self._radius, self._radius)
        p.end()


class ViewportHudOverlay(QtCore.QObject):
    """v2 floating HUD capsules anchored inside the white 3D bronchial viewport.

    - Top-left:     ``● 3D 解剖与路径 | <实时肺部支气管解剖名称>``
    - Top-right:    ``肺壁 | 路径 | 标记点 | ⟲``
    - Bottom-left:  native PyVista ``plotter.add_axes()`` 3D world triad
    - Bottom-right: ``近端 —°   远端 —°   [接触 — N]``
    """

    layer_toggled = QtCore.pyqtSignal(str, bool)
    reset_camera_requested = QtCore.pyqtSignal()

    def __init__(self, plotter_widget: QtWidgets.QWidget, *_unused):
        super().__init__(plotter_widget)
        self.host = plotter_widget
        self._visible = True
        self._last_branch_key: str | None = "vp_branch_default"
        self._last_branch_text: str | None = None
        self._last_telemetry = (None, None, None)

        # 1. Top-left floating capsule: title + live medical airway location
        self.top_left = FloatingHudPill(plotter_widget)
        tl = QtWidgets.QHBoxLayout(self.top_left)
        tl.setContentsMargins(11, 5, 11, 5)
        tl.setSpacing(6)
        self.dot_lbl = QtWidgets.QLabel("●", self.top_left)
        self.title_lbl = QtWidgets.QLabel(tr("vp_title"), self.top_left)
        self.sep_lbl = QtWidgets.QLabel("|", self.top_left)
        self.branch_lbl = QtWidgets.QLabel(tr("vp_branch_default"), self.top_left)
        for w in (self.dot_lbl, self.title_lbl, self.sep_lbl, self.branch_lbl):
            tl.addWidget(w)

        # 2. Top-right floating capsule: layer toggles + camera reset
        self.top_right = FloatingHudPill(plotter_widget)
        tr_l = QtWidgets.QHBoxLayout(self.top_right)
        tr_l.setContentsMargins(5, 4, 5, 4)
        tr_l.setSpacing(3)
        self.lung_btn = self._layer_btn("lung", "vp_layer_lung", True)
        self.path_btn = self._layer_btn("path", "vp_layer_path", True)
        self.marks_btn = self._layer_btn("marks", "vp_layer_marks", True)
        tr_l.addWidget(self.lung_btn)
        tr_l.addWidget(self.path_btn)
        tr_l.addWidget(self.marks_btn)
        self.div_lbl = QtWidgets.QLabel("|", self.top_right)
        tr_l.addWidget(self.div_lbl)
        self.reset_cam_btn = QtWidgets.QPushButton("⟲", self.top_right)
        self.reset_cam_btn.setToolTip(tr("vp_reset_tip"))
        self.reset_cam_btn.clicked.connect(self.reset_camera_requested.emit)
        tr_l.addWidget(self.reset_cam_btn)

        # 3. Bottom-right floating capsule: proximal / distal bend + contact force
        self.bottom_right = FloatingHudPill(plotter_widget)
        br = QtWidgets.QHBoxLayout(self.bottom_right)
        br.setContentsMargins(11, 5, 11, 5)
        br.setSpacing(10)
        self.prox_lbl = QtWidgets.QLabel(self.bottom_right)
        self.dist_lbl = QtWidgets.QLabel(self.bottom_right)
        self.contact_lbl = QtWidgets.QLabel(self.bottom_right)
        for w in (self.prox_lbl, self.dist_lbl, self.contact_lbl):
            br.addWidget(w)

        plotter_widget.installEventFilter(self)
        self.update_telemetry(None, None, None)
        self.reposition()

    def _layer_btn(self, key: str, i18n_key: str, checked: bool) -> QtWidgets.QPushButton:
        btn = QtWidgets.QPushButton(tr(i18n_key))
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.clicked.connect(lambda on, k=key: self.layer_toggled.emit(k, on))
        return btn

    def set_branch_text(self, text: str | None = None, key: str | None = None):
        if text:
            if text == self._last_branch_text and self._last_branch_key is None:
                return
            self._last_branch_key = None
            self._last_branch_text = text
            self.branch_lbl.setText(text)
        elif key:
            resolved = tr(key)
            if key == self._last_branch_key and resolved == self.branch_lbl.text():
                return
            self._last_branch_key = key
            self._last_branch_text = None
            self.branch_lbl.setText(resolved)
        self._place_pills()

    def update_telemetry(self, prox_deg, dist_deg, force_n):
        self._last_telemetry = (prox_deg, dist_deg, force_n)
        t = get_theme_tokens(get_preferences().theme)
        p_txt = f"{float(prox_deg):.1f}°" if prox_deg is not None and math.isfinite(float(prox_deg)) else "—°"
        d_txt = f"{float(dist_deg):.1f}°" if dist_deg is not None and math.isfinite(float(dist_deg)) else "—°"
        f_ok = force_n is not None and math.isfinite(float(force_n))
        f_val = float(force_n) if f_ok else 0.0
        f_txt = f"{f_val:.2f} N" if f_ok else "— N"

        self.prox_lbl.setText(
            f"<span style='color:{t['text_2']};'>{tr('hud_prox')}</span> "
            f"<span style='color:{t['accent']};font-family:Consolas;font-weight:700;'>{p_txt}</span>"
        )
        self.dist_lbl.setText(
            f"<span style='color:{t['text_2']};'>{tr('hud_dist')}</span> "
            f"<span style='color:{t['teal']};font-family:Consolas;font-weight:700;'>{d_txt}</span>"
        )
        self.contact_lbl.setText(f"{tr('hud_contact')} {f_txt}")
        w = max(320, self.host.width())
        s = max(0.92, min(1.50, w / 620.0))
        f_px = max(11, int(round(12 * s)))
        if f_ok and f_val > 0.5:
            self.contact_lbl.setStyleSheet(
                f"background: {t['err_soft']}; color: {t['err']}; border: 1px solid {t['err_line']}; "
                f"border-radius: 5px; padding: 1px 7px; font-size: {f_px}px; font-weight: 700; "
                f"font-family: Consolas, 'Microsoft YaHei UI';"
            )
        else:
            self.contact_lbl.setStyleSheet(
                f"background: {t['ok_soft']}; color: {t['ok']}; border: 1px solid {t['ok_line']}; "
                f"border-radius: 5px; padding: 1px 7px; font-size: {f_px}px; font-weight: 700; "
                f"font-family: Consolas, 'Microsoft YaHei UI';"
            )
        self._place_pills()

    def set_visible(self, visible: bool):
        self._visible = bool(visible)
        for pill in (self.top_left, self.top_right, self.bottom_right):
            pill.setVisible(self._visible)
        if self._visible:
            self.reposition()

    def apply_theme(self, _theme: str | None = None):
        self.reposition()

    def apply_language(self):
        self.title_lbl.setText(tr("vp_title"))
        if self._last_branch_key:
            self.branch_lbl.setText(tr(self._last_branch_key))
        self.lung_btn.setText(tr("vp_layer_lung"))
        self.path_btn.setText(tr("vp_layer_path"))
        self.marks_btn.setText(tr("vp_layer_marks"))
        self.reset_cam_btn.setToolTip(tr("vp_reset_tip"))
        self.update_telemetry(*self._last_telemetry)
        self.reposition()

    @staticmethod
    def _snap4(val: int) -> int:
        """Snap upward to a multiple of 4 so 125%/150%/175% DPI never leave fractional HWND seams."""
        return ((int(val) + 3) // 4) * 4

    def _place_pills(self):
        w, h = self.host.width(), self.host.height()
        if w < 100 or h < 100:
            return
        s = max(0.92, min(1.50, min(w / 620.0, h / 860.0)))
        margin = self._snap4(max(12, int(round(12 * s))))
        for pill in (self.top_left, self.top_right, self.bottom_right):
            sh = pill.sizeHint()
            pw = self._snap4(max(sh.width(), pill.minimumSizeHint().width()) + 2)
            ph = self._snap4(max(sh.height(), pill.minimumSizeHint().height()) + 2)
            if pill.width() != pw or pill.height() != ph:
                pill.setFixedSize(pw, ph)
            pill.raise_()
            pill.update()
        self.top_left.move(margin, margin)
        tr_w = self.top_right.width()
        if self.top_left.width() + tr_w + margin * 3 <= w:
            self.top_right.setVisible(self._visible)
            rx = ((w - tr_w - margin) // 4) * 4
            self.top_right.move(max(margin, rx), margin)
        else:
            self.top_right.setVisible(False)
        br_w, br_h = self.bottom_right.width(), self.bottom_right.height()
        bx = ((w - br_w - margin) // 4) * 4
        by = ((h - br_h - margin) // 4) * 4
        self.bottom_right.move(max(margin, bx), max(margin, by))

    def reposition(self):
        w, h = self.host.width(), self.host.height()
        if w < 100 or h < 100:
            return
        t = get_theme_tokens(get_preferences().theme)
        s = max(0.92, min(1.50, min(w / 620.0, h / 860.0)))
        f_px = max(12, int(round(12.5 * s)))
        btn_h = max(21, int(round(22 * s)))
        btn_px = max(7, int(round(8 * s)))
        rad = max(7, int(round(8 * s)))

        pill_qss = (
            f"QLabel {{ color: {t['text']}; font-size: {f_px}px; font-weight: 600; background: transparent; border: none; }}"
            f"QPushButton {{ background: transparent; border: 1px solid transparent; "
            f"border-radius: {max(5, rad - 2)}px; color: {t['text_2']}; font-size: {f_px}px; "
            f"font-weight: 600; padding: 1px {btn_px}px; min-height: {btn_h}px; }}"
            f"QPushButton:hover {{ color: {t['text']}; background: {t['hover']}; }}"
            f"QPushButton:checked {{ color: {t['accent']}; background: {t['accent_soft']}; border: 1px solid {t['accent_line']}; font-weight: 700; }}"
        )
        for pill in (self.top_left, self.top_right, self.bottom_right):
            pill.set_colors("#FFFFFF", t["well"], t["border_hi"])
            pill.set_radius(rad)
            pill.setStyleSheet(pill_qss)

        self.dot_lbl.setStyleSheet(
            f"color: {t['accent']}; font-size: {max(9, int(round(10 * s)))}px; background: transparent;"
        )
        self.sep_lbl.setStyleSheet(f"color: {t['border_hi']}; background: transparent;")
        self.div_lbl.setStyleSheet(f"color: {t['border_hi']}; padding: 0 2px; background: transparent;")
        self.branch_lbl.setStyleSheet(
            f"color: {t['accent']}; font-size: {f_px}px; font-weight: 700; background: transparent;"
        )
        self.update_telemetry(*self._last_telemetry)
        self._place_pills()

    def eventFilter(self, watched, event):
        if watched is self.host and event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
            self.reposition()
        return False


class WorkflowStepper(QtWidgets.QFrame):
    """Exact v2 3-step calibration stepper with 20px circular check/number badges."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("stepCard")
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(14, 9, 14, 9)
        layout.setSpacing(10)
        self.badges: list[QtWidgets.QLabel] = []
        self.labels: list[QtWidgets.QLabel] = []
        self._lines: list[QtWidgets.QFrame] = []
        for idx, key in enumerate(("step_1", "step_2", "step_3")):
            step_box = QtWidgets.QHBoxLayout()
            step_box.setContentsMargins(0, 0, 0, 0)
            step_box.setSpacing(7)
            badge = QtWidgets.QLabel(str(idx + 1))
            badge.setFixedSize(20, 20)
            badge.setAlignment(Qt.AlignCenter)
            lbl = QtWidgets.QLabel(tr(key))
            lbl.setProperty("stepKey", key)
            step_box.addWidget(badge)
            step_box.addWidget(lbl)
            layout.addLayout(step_box)
            self.badges.append(badge)
            self.labels.append(lbl)
            if idx < 2:
                line = QtWidgets.QFrame()
                line.setObjectName("tableDivider")
                line.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
                layout.addWidget(line, 1)
                self._lines.append(line)
        self._states = ("active", "pending", "pending")
        self.set_states("active", "pending", "pending")

    def set_states(self, s1: str, s2: str, s3: str):
        self._states = (s1, s2, s3)
        t = get_theme_tokens(get_preferences().theme)
        s = get_ui_scale()
        b_sz = max(19, int(round(20 * s)))
        b_rad = b_sz // 2
        b_fpx = max(11, int(round(11 * s)))
        l_fpx = max(12, int(round(13 * s)))
        self.layout().setContentsMargins(
            int(round(14 * s)), int(round(9 * s)), int(round(14 * s)), int(round(9 * s))
        )
        for idx, (badge, lbl, st) in enumerate(zip(self.badges, self.labels, self._states)):
            badge.setFixedSize(b_sz, b_sz)
            if st == "done":
                badge.setText("✓")
                badge.setStyleSheet(
                    f"background:{t['ok_soft']};color:{t['ok']};border:1px solid {t['ok_line']};"
                    f"border-radius:{b_rad}px;font-size:{b_fpx}px;font-weight:700;"
                )
                lbl.setStyleSheet(f"color:{t['ok']};font-size:{l_fpx}px;font-weight:700;")
            elif st == "active":
                badge.setText(str(idx + 1))
                badge.setStyleSheet(
                    f"background:{t['accent']};color:#FFFFFF;border:1px solid {t['accent']};"
                    f"border-radius:{b_rad}px;font-size:{b_fpx}px;font-weight:700;"
                )
                lbl.setStyleSheet(f"color:{t['accent']};font-size:{l_fpx}px;font-weight:700;")
            else:
                badge.setText(str(idx + 1))
                badge.setStyleSheet(
                    f"background:{t['well']};color:{t['text_3']};border:1px solid {t['border']};"
                    f"border-radius:{b_rad}px;font-size:{b_fpx}px;font-weight:600;"
                )
                lbl.setStyleSheet(f"color:{t['text_3']};font-size:{l_fpx}px;font-weight:600;")
        for line in self._lines:
            line.setStyleSheet(f"background:{t['border_hi']};max-height:1px;min-height:1px;")

    def apply_scale(self, _scale: float):
        self.set_states(*self._states)

    def apply_language(self):
        for lbl in self.labels:
            lbl.setText(tr(lbl.property("stepKey")))
        self.set_states(*self._states)


class SyncPipelineDiagram(QtWidgets.QFrame):
    """Visual HIL digital-twin sync topology: MuJoCo -> Compensation -> Trio."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("toolbarCard")
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Maximum)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        self.caption = QtWidgets.QLabel(tr("sync_pipeline"))
        self.caption.setObjectName("parameterHint")
        outer.addWidget(self.caption)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(6)
        self.sim_box, self.sim_title, self.sim_sub = self._node("MuJoCo", "—")
        self.arrow_1 = QtWidgets.QLabel("━━▶")
        self.arrow_1.setAlignment(Qt.AlignCenter)
        self.map_box, self.map_title, self.map_sub = self._node("补偿映射", "—")
        self.arrow_2 = QtWidgets.QLabel("╌╌▶")
        self.arrow_2.setAlignment(Qt.AlignCenter)
        self.hw_box, self.hw_title, self.hw_sub = self._node("Trio", "—")
        for w, stretch in (
            (self.sim_box, 3),
            (self.arrow_1, 1),
            (self.map_box, 2),
            (self.arrow_2, 1),
            (self.hw_box, 3),
        ):
            row.addWidget(w, stretch)
        outer.addLayout(row)
        self._last = (False, False, False, "", "")
        self.update_state(False, False, False, "待启动", "192.168.0.250")

    @staticmethod
    def _node(title: str, sub: str):
        box = QtWidgets.QFrame()
        box.setObjectName("recessedWell")
        v = QtWidgets.QVBoxLayout(box)
        v.setContentsMargins(8, 6, 8, 6)
        v.setSpacing(2)
        t = QtWidgets.QLabel(title)
        t.setAlignment(Qt.AlignCenter)
        t.setStyleSheet("font-size: 13px; font-weight: 700;")
        s = QtWidgets.QLabel(sub)
        s.setAlignment(Qt.AlignCenter)
        s.setStyleSheet("font-size: 11px; font-family: Consolas, 'Microsoft YaHei UI';")
        v.addWidget(t)
        v.addWidget(s)
        return box, t, s

    def update_state(self, sim_on: bool, hw_connected: bool, armed: bool, map_text: str, endpoint: str):
        self._last = (sim_on, hw_connected, armed, map_text, endpoint)
        t = get_theme_tokens(get_preferences().theme)
        s = get_ui_scale()
        t_px = max(12, int(round(13 * s)))
        s_px = max(10, int(round(11 * s)))
        lang = get_preferences().language
        self.sim_title.setText(f"{'●' if sim_on else '○'} MuJoCo")
        self.sim_title.setStyleSheet(
            f"font-size:{t_px}px;font-weight:700;color:{t['ok'] if sim_on else t['text_3']};"
        )
        self.sim_sub.setText(("运行中" if sim_on else "待机") if lang == "zh" else ("Live" if sim_on else "Idle"))
        self.sim_sub.setStyleSheet(f"font-size:{s_px}px;color:{t['text_2']};")

        self.map_title.setText("补偿映射" if lang == "zh" else "Gain Map")
        self.map_title.setStyleSheet(f"font-size:{t_px}px;font-weight:700;color:{t['text']};")
        self.map_sub.setText(map_text)
        self.map_sub.setStyleSheet(f"font-size:{s_px}px;color:{t['text_2']};")

        self.hw_title.setText(f"{'●' if hw_connected else '○'} Trio")
        self.hw_title.setStyleSheet(
            f"font-size:{t_px}px;font-weight:700;color:{t['ok'] if armed else (t['accent'] if hw_connected else t['text_3'])};"
        )
        self.hw_sub.setText(endpoint or "—")
        self.hw_sub.setStyleSheet(f"font-size:{s_px}px;font-family:Consolas;color:{t['text_2']};")

        self.arrow_1.setText("━━▶" if sim_on else "╌╌▶")
        self.arrow_1.setStyleSheet(f"font-family:Consolas;font-size:{s_px}px;color:{t['accent'] if sim_on else t['text_3']};")
        self.arrow_2.setText("━━▶" if armed else "╌╌▶")
        self.arrow_2.setStyleSheet(
            f"font-family:Consolas;font-size:{s_px}px;color:{t['ok'] if armed else (t['accent'] if hw_connected else t['text_3'])};"
        )

    def apply_scale(self, scale: float):
        s = max(0.90, min(1.60, float(scale)))
        for box in (self.sim_box, self.map_box, self.hw_box):
            box.layout().setContentsMargins(int(round(8 * s)), int(round(6 * s)), int(round(8 * s)), int(round(6 * s)))
        self.update_state(*self._last)

    def apply_language(self):
        self.caption.setText(tr("sync_pipeline"))
        self.update_state(*self._last)


class InlineSparkline(QtWidgets.QWidget):
    """Lightweight inline trend sparkline embedded inside KPI tiles."""

    def __init__(self, maxlen: int = 40, parent=None):
        super().__init__(parent)
        self._values: deque[float] = deque(maxlen=maxlen)
        self.setFixedSize(68, 28)

    def push(self, value: float | None):
        if value is None or not math.isfinite(float(value)):
            return
        self._values.append(float(value))
        self.update()

    def clear(self):
        self._values.clear()
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        t = get_theme_tokens(get_preferences().theme)
        w, h = self.width() - 6, self.height() - 6
        if len(self._values) < 2:
            p.setPen(QPen(QColor(t["border_hi"]), 1.2, Qt.DashLine))
            p.drawLine(QtCore.QPointF(3, h / 2 + 3), QtCore.QPointF(w + 3, h / 2 + 3))
            return
        vals = list(self._values)
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 0.5)
        path = QPainterPath()
        pts = []
        for i, v in enumerate(vals):
            x = 3 + w * i / (len(vals) - 1)
            y = 3 + h * (1.0 - (v - lo) / span)
            pts.append(QtCore.QPointF(x, y))
            if i == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
        accent = QColor(t["teal"])
        p.setPen(QPen(accent, 1.8, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPath(path)
        p.setBrush(accent)
        p.setPen(Qt.NoPen)
        p.drawEllipse(pts[-1], 2.5, 2.5)


class SettingsDialog(QtWidgets.QDialog):
    """Two-column clinical system settings dialog with live ZH/EN hot-switching."""

    def __init__(self, owner=None):
        super().__init__(owner)
        self.owner = owner
        self.prefs = get_preferences()
        self.setObjectName("settingsDialog")
        self.setModal(True)
        self.resize(820, 540)
        self.setMinimumSize(720, 480)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        header = QtWidgets.QFrame(self)
        header.setObjectName("toolbarCard")
        header.setStyleSheet("QFrame#toolbarCard { border-radius: 0px; border-left: none; border-right: none; border-top: none; }")
        hl = QtWidgets.QHBoxLayout(header)
        hl.setContentsMargins(20, 14, 20, 14)
        hl.setSpacing(12)
        self._header_mark = BrandMark(header)
        hl.addWidget(self._header_mark)
        title_box = QtWidgets.QVBoxLayout()
        title_box.setSpacing(2)
        self.title_lbl = QtWidgets.QLabel()
        self.title_lbl.setObjectName("sectionTitle")
        self.subtitle_lbl = QtWidgets.QLabel()
        self.subtitle_lbl.setObjectName("parameterHint")
        title_box.addWidget(self.title_lbl)
        title_box.addWidget(self.subtitle_lbl)
        hl.addLayout(title_box, 1)
        root.addWidget(header)

        # Body: left nav + right stacked sections
        body = QtWidgets.QWidget(self)
        bl = QtWidgets.QHBoxLayout(body)
        bl.setContentsMargins(16, 16, 16, 16)
        bl.setSpacing(16)

        self.nav_list = QtWidgets.QListWidget(body)
        self.nav_list.setObjectName("settingsNav")
        self.nav_list.setFixedWidth(202)
        self.nav_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.nav_list.setSpacing(4)
        self.nav_list.setFrameShape(QtWidgets.QFrame.NoFrame)
        for key in ("set_nav_general", "set_nav_viewport", "set_nav_hardware"):
            item = QtWidgets.QListWidgetItem(tr(key))
            item.setData(Qt.UserRole, key)
            self.nav_list.addItem(item)
        bl.addWidget(self.nav_list)

        self.stack = QtWidgets.QStackedWidget(body)
        self.stack.addWidget(self._build_general_page())
        self.stack.addWidget(self._build_viewport_page())
        self.stack.addWidget(self._build_hardware_page())
        bl.addWidget(self.stack, 1)
        root.addWidget(body, 1)

        # Footer
        footer = QtWidgets.QFrame(self)
        footer.setObjectName("toolbarCard")
        footer.setStyleSheet("QFrame#toolbarCard { border-radius: 0px; border-left: none; border-right: none; border-bottom: none; }")
        fl = QtWidgets.QHBoxLayout(footer)
        fl.setContentsMargins(20, 12, 20, 12)
        self.reset_btn = QtWidgets.QPushButton()
        self.reset_btn.clicked.connect(self._on_reset)
        fl.addWidget(self.reset_btn)
        fl.addStretch(1)
        self.done_btn = QtWidgets.QPushButton()
        self.done_btn.setObjectName("primaryButton")
        self.done_btn.clicked.connect(self.accept)
        fl.addWidget(self.done_btn)
        root.addWidget(footer)

        self.nav_list.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav_list.setCurrentRow(0)
        self.prefs.changed.connect(self._sync_from_prefs)
        self.apply_language()
        self._sync_from_prefs()

    def _build_general_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        # Language card (featured at top)
        lang_card = QtWidgets.QFrame()
        lang_card.setObjectName("recessedWell")
        lc = QtWidgets.QVBoxLayout(lang_card)
        lc.setContentsMargins(14, 12, 14, 14)
        lc.setSpacing(8)
        self.lang_title = QtWidgets.QLabel()
        self.lang_title.setObjectName("sectionTitle")
        self.lang_desc = QtWidgets.QLabel()
        self.lang_desc.setObjectName("parameterHint")
        self.lang_desc.setWordWrap(True)
        lc.addWidget(self.lang_title)
        lc.addWidget(self.lang_desc)

        lang_row = QtWidgets.QHBoxLayout()
        lang_row.setSpacing(10)
        self.zh_btn = QtWidgets.QPushButton("简体中文  (ZH-CN)\n支气管机器人中文临床术语")
        self.zh_btn.setObjectName("choiceCard")
        self.zh_btn.setCheckable(True)
        self.en_btn = QtWidgets.QPushButton("English  (EN-US)\nInternational Robotics Terminology")
        self.en_btn.setObjectName("choiceCard")
        self.en_btn.setCheckable(True)
        self.lang_group = QtWidgets.QButtonGroup(self)
        self.lang_group.setExclusive(True)
        self.lang_group.addButton(self.zh_btn)
        self.lang_group.addButton(self.en_btn)
        self.zh_btn.clicked.connect(lambda: self.prefs.update(language="zh"))
        self.en_btn.clicked.connect(lambda: self.prefs.update(language="en"))
        lang_row.addWidget(self.zh_btn, 1)
        lang_row.addWidget(self.en_btn, 1)
        lc.addLayout(lang_row)
        layout.addWidget(lang_card)

        # Theme selection
        self.theme_title = QtWidgets.QLabel()
        self.theme_title.setObjectName("fieldLabel")
        layout.addWidget(self.theme_title)
        theme_row = QtWidgets.QHBoxLayout()
        theme_row.setSpacing(10)
        self.theme_clinical_btn = QtWidgets.QPushButton()
        self.theme_clinical_btn.setObjectName("choiceCard")
        self.theme_clinical_btn.setCheckable(True)
        self.theme_titanium_btn = QtWidgets.QPushButton()
        self.theme_titanium_btn.setObjectName("choiceCard")
        self.theme_titanium_btn.setCheckable(True)
        self.theme_group = QtWidgets.QButtonGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_group.addButton(self.theme_clinical_btn)
        self.theme_group.addButton(self.theme_titanium_btn)
        self.theme_clinical_btn.clicked.connect(lambda: self.prefs.update(theme="clinical"))
        self.theme_titanium_btn.clicked.connect(lambda: self.prefs.update(theme="titanium"))
        theme_row.addWidget(self.theme_clinical_btn, 1)
        theme_row.addWidget(self.theme_titanium_btn, 1)
        layout.addLayout(theme_row)

        # Font scale row
        scale_row = QtWidgets.QHBoxLayout()
        scale_row.setSpacing(10)
        scale_text = QtWidgets.QVBoxLayout()
        self.scale_title = QtWidgets.QLabel()
        self.scale_title.setObjectName("fieldLabel")
        self.scale_desc = QtWidgets.QLabel()
        self.scale_desc.setObjectName("parameterHint")
        self.scale_desc.setWordWrap(True)
        scale_text.addWidget(self.scale_title)
        scale_text.addWidget(self.scale_desc)
        scale_row.addLayout(scale_text, 1)

        self.scale_buttons = {}
        self.scale_group = QtWidgets.QButtonGroup(self)
        self.scale_group.setExclusive(True)
        for key in ("compact", "standard", "large"):
            btn = QtWidgets.QPushButton()
            btn.setObjectName("chipButton")
            btn.setCheckable(True)
            btn.clicked.connect(lambda _c, k=key: self.prefs.update(font_scale=k))
            self.scale_group.addButton(btn)
            self.scale_buttons[key] = btn
            scale_row.addWidget(btn)
        layout.addLayout(scale_row)
        layout.addStretch(1)
        return page

    def _build_viewport_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.axes_cb = QtWidgets.QCheckBox()
        self.axes_desc = QtWidgets.QLabel()
        self.axes_desc.setObjectName("parameterHint")
        self.axes_desc.setWordWrap(True)
        self.axes_cb.toggled.connect(lambda v: self.prefs.update(show_world_axes=bool(v)))
        layout.addWidget(self._option_card(self.axes_cb, self.axes_desc))

        self.hud_cb = QtWidgets.QCheckBox()
        self.hud_desc = QtWidgets.QLabel()
        self.hud_desc.setObjectName("parameterHint")
        self.hud_desc.setWordWrap(True)
        self.hud_cb.toggled.connect(lambda v: self.prefs.update(show_scope_hud=bool(v)))
        layout.addWidget(self._option_card(self.hud_cb, self.hud_desc))

        plot_card = QtWidgets.QFrame()
        plot_card.setObjectName("recessedWell")
        pl = QtWidgets.QHBoxLayout(plot_card)
        pl.setContentsMargins(14, 12, 14, 12)
        p_txt = QtWidgets.QVBoxLayout()
        self.plot_len_title = QtWidgets.QLabel()
        self.plot_len_title.setObjectName("fieldLabel")
        self.plot_len_desc = QtWidgets.QLabel()
        self.plot_len_desc.setObjectName("parameterHint")
        p_txt.addWidget(self.plot_len_title)
        p_txt.addWidget(self.plot_len_desc)
        pl.addLayout(p_txt, 1)
        self.plot_len_combo = QtWidgets.QComboBox()
        for pts in (150, 300, 500, 800):
            self.plot_len_combo.addItem(f"{pts} pts", pts)
        self.plot_len_combo.currentIndexChanged.connect(
            lambda _i: self.prefs.update(plot_history_len=int(self.plot_len_combo.currentData()))
        )
        pl.addWidget(self.plot_len_combo)
        layout.addWidget(plot_card)
        layout.addStretch(1)
        return page

    def _build_hardware_page(self) -> QtWidgets.QWidget:
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        form_card = QtWidgets.QFrame()
        form_card.setObjectName("recessedWell")
        fl = QtWidgets.QFormLayout(form_card)
        fl.setContentsMargins(14, 14, 14, 14)
        fl.setSpacing(10)
        self.ip_lbl = QtWidgets.QLabel()
        self.ip_edit = QtWidgets.QLineEdit()
        self.ip_edit.editingFinished.connect(
            lambda: self.prefs.update(default_trio_ip=self.ip_edit.text().strip() or "192.168.0.250")
        )
        self.com_lbl = QtWidgets.QLabel()
        self.com_edit = QtWidgets.QLineEdit()
        self.com_edit.editingFinished.connect(
            lambda: self.prefs.update(default_ndi_port=self.com_edit.text().strip() or "COM6")
        )
        self.dir_lbl = QtWidgets.QLabel()
        dir_row = QtWidgets.QHBoxLayout()
        self.dir_edit = QtWidgets.QLineEdit()
        self.dir_edit.editingFinished.connect(
            lambda: self.prefs.update(recording_dir=self.dir_edit.text().strip() or "data/mujoco_recordings")
        )
        self.browse_btn = QtWidgets.QPushButton()
        self.browse_btn.clicked.connect(self._choose_dir)
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(self.browse_btn)
        fl.addRow(self.ip_lbl, self.ip_edit)
        fl.addRow(self.com_lbl, self.com_edit)
        fl.addRow(self.dir_lbl, dir_row)
        layout.addWidget(form_card)

        self.pref_path_lbl = QtWidgets.QLabel()
        self.pref_path_lbl.setObjectName("parameterHint")
        self.pref_path_lbl.setWordWrap(True)
        layout.addWidget(self.pref_path_lbl)
        layout.addStretch(1)
        return page

    @staticmethod
    def _option_card(control: QtWidgets.QWidget, desc: QtWidgets.QLabel) -> QtWidgets.QFrame:
        card = QtWidgets.QFrame()
        card.setObjectName("recessedWell")
        v = QtWidgets.QVBoxLayout(card)
        v.setContentsMargins(14, 10, 14, 10)
        v.setSpacing(4)
        v.addWidget(control)
        v.addWidget(desc)
        return card

    def _choose_dir(self):
        chosen = QtWidgets.QFileDialog.getExistingDirectory(self, tr("set_dir_label"), self.dir_edit.text())
        if chosen:
            self.dir_edit.setText(chosen)
            self.prefs.update(recording_dir=chosen)

    def _on_reset(self):
        self.prefs.reset_defaults()

    def _sync_from_prefs(self, *_args):
        d = self.prefs.data
        t = get_theme_tokens(d["theme"])
        self._header_mark.set_accent(t["accent"])
        for w in (self.zh_btn, self.en_btn, self.theme_clinical_btn, self.theme_titanium_btn,
                  self.axes_cb, self.hud_cb, self.plot_len_combo, *self.scale_buttons.values()):
            w.blockSignals(True)
        self.zh_btn.setChecked(d["language"] == "zh")
        self.en_btn.setChecked(d["language"] == "en")
        self.theme_clinical_btn.setChecked(d["theme"] == "clinical")
        self.theme_titanium_btn.setChecked(d["theme"] == "titanium")
        for key, btn in self.scale_buttons.items():
            btn.setChecked(d["font_scale"] == key)
        self.axes_cb.setChecked(bool(d["show_world_axes"]))
        self.hud_cb.setChecked(bool(d["show_scope_hud"]))
        idx = self.plot_len_combo.findData(int(d["plot_history_len"]))
        if idx >= 0:
            self.plot_len_combo.setCurrentIndex(idx)
        self.ip_edit.setText(d["default_trio_ip"])
        self.com_edit.setText(d["default_ndi_port"])
        self.dir_edit.setText(d["recording_dir"])
        for w in (self.zh_btn, self.en_btn, self.theme_clinical_btn, self.theme_titanium_btn,
                  self.axes_cb, self.hud_cb, self.plot_len_combo, *self.scale_buttons.values()):
            w.blockSignals(False)
        self.apply_language()

    def apply_language(self):
        self.setWindowTitle(tr("set_window_title"))
        self.title_lbl.setText(tr("set_title"))
        self.subtitle_lbl.setText(tr("set_subtitle"))
        for i in range(self.nav_list.count()):
            item = self.nav_list.item(i)
            item.setText(tr(item.data(Qt.UserRole)))
        self.lang_title.setText(tr("set_lang_title"))
        self.lang_desc.setText(tr("set_lang_desc"))
        self.theme_title.setText(tr("set_theme_title"))
        self.theme_clinical_btn.setText(tr("set_theme_clinical"))
        self.theme_titanium_btn.setText(tr("set_theme_titanium"))
        self.scale_title.setText(tr("set_scale_title"))
        self.scale_desc.setText(tr("set_scale_desc"))
        self.scale_buttons["compact"].setText(tr("set_scale_compact"))
        self.scale_buttons["standard"].setText(tr("set_scale_standard"))
        self.scale_buttons["large"].setText(tr("set_scale_large"))
        self.axes_cb.setText(tr("set_axes_title"))
        self.axes_desc.setText(tr("set_axes_desc"))
        self.hud_cb.setText(tr("set_hud_title"))
        self.hud_desc.setText(tr("set_hud_desc"))
        self.plot_len_title.setText(tr("set_plot_len_title"))
        self.plot_len_desc.setText(tr("set_plot_len_desc"))
        self.ip_lbl.setText(tr("set_ip_label"))
        self.com_lbl.setText(tr("set_com_label"))
        self.dir_lbl.setText(tr("set_dir_label"))
        self.browse_btn.setText(tr("set_browse"))
        self.pref_path_lbl.setText(f"{tr('set_pref_path')} {self.prefs.path}")
        self.reset_btn.setText(tr("set_reset"))
        self.done_btn.setText(tr("set_done"))
