"""Responsive 1:1 v2 navigation workspace; controller state remains owned by the host."""
from __future__ import annotations

from pathlib import Path
import os

from PyQt5 import QtCore, QtWidgets

from workbench_components import InlineSparkline
from workbench_i18n import get_preferences, tr
from workbench_style import build_spin_combo_subcontrols_qss, get_theme_tokens, get_ui_scale


class ResponsiveGrid(QtWidgets.QWidget):
    def __init__(self, items=(), column_width=270, max_columns=2):
        super().__init__()
        self.items = list(items)
        self._base_column_width = column_width
        self.column_width, self.max_columns = column_width, max_columns
        self.columns = 0
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(10)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.reflow()

    def set_ui_scale(self, scale: float):
        s = max(0.90, min(1.60, float(scale)))
        self.column_width = max(110, int(round(self._base_column_width * s)))
        self.grid.setSpacing(max(8, int(round(10 * s))))
        self.columns = 0
        self.reflow()

    def reflow(self):
        columns = min(self.max_columns, max(1, self.width() // self.column_width))
        if self.max_columns == 4 and columns == 3:
            columns = 2
        if columns == self.columns:
            return
        for item in self.items:
            self.grid.removeWidget(item)
        for col in range(self.max_columns):
            self.grid.setColumnStretch(col, 1 if col < columns else 0)
        for index, item in enumerate(self.items):
            self.grid.addWidget(item, index // columns, index % columns)
        self.columns = columns

    def resizeEvent(self, event):
        self.reflow()
        super().resizeEvent(event)


class CommitSpinBox(QtWidgets.QDoubleSpinBox):
    """Scrolling the page must not silently change a motion parameter."""

    def wheelEvent(self, event):
        event.ignore()


def label(text, name="navText"):
    widget = QtWidgets.QLabel(text)
    widget.setObjectName(name)
    widget.setWordWrap(True)
    widget.setMinimumWidth(0)
    widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
    return widget


def card(title, description=None):
    widget = QtWidgets.QFrame()
    widget.setObjectName("navCard")
    layout = QtWidgets.QVBoxLayout(widget)
    layout.setContentsMargins(14, 11, 14, 11)
    layout.setSpacing(8)
    title_lbl = label(title, "navSectionTitle")
    widget._title_label = title_lbl
    layout.addWidget(title_lbl)
    widget._desc_label = None
    if description:
        desc_lbl = label(description, "navMuted")
        widget._desc_label = desc_lbl
        layout.addWidget(desc_lbl)
    return widget, layout


class Disclosure(QtWidgets.QWidget):
    def __init__(self, title, body):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.toggle = QtWidgets.QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(QtCore.Qt.RightArrow)
        self.toggle.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.body = body
        body.setVisible(False)
        self.toggle.toggled.connect(self.expand)
        layout.addWidget(self.toggle)
        layout.addWidget(body)

    def expand(self, opened):
        self.toggle.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)
        self.body.setVisible(opened)


def build_navigation_qss(
    theme: str = "clinical",
    root_id: str = "#navigationWorkspace",
    ui_scale: float | None = None,
) -> str:
    t = get_theme_tokens(theme)
    s = get_ui_scale() if ui_scale is None else max(0.90, min(1.60, float(ui_scale)))

    def sc(v: float, lo: int = 1) -> int:
        return max(lo, int(round(v * s)))

    return f"""
QWidget{root_id} {{ background: {t['bg']}; }}
QWidget{root_id} QWidget {{
    font-family: "Microsoft YaHei UI", "Segoe UI";
    font-size: {sc(13, 12)}px; color: {t['text']};
}}
QWidget{root_id} QLabel {{ background: transparent; border: none; padding: 0; }}
QWidget{root_id} QLabel#navTitle {{ font-size: {sc(17, 15)}px; font-weight: 700; color: {t['text']}; }}
QWidget{root_id} QLabel#navSectionTitle {{ font-size: {sc(14, 13)}px; font-weight: 700; color: {t['text']}; }}
QWidget{root_id} QLabel#navGroupCap {{ font-size: {sc(11, 10)}px; font-weight: 700; color: {t['text_3']}; }}
QWidget{root_id} QLabel#navMuted {{ color: {t['text_2']}; font-size: {sc(12, 11)}px; }}
QWidget{root_id} QLabel#navBadge {{
    background: {t['well']}; color: {t['text_2']};
    border: 1px solid {t['border']}; border-radius: {sc(10, 8)}px;
    padding: {sc(3, 2)}px {sc(9, 7)}px; font-size: {sc(11, 10)}px; font-weight: 700;
}}
QWidget{root_id} QLabel#navBadge[state="running"] {{
    background: {t['accent_soft']}; color: {t['accent']}; border-color: {t['accent_line']};
}}
QWidget{root_id} QLabel#navBadge[state="paused"] {{
    background: {t['warn_soft']}; color: {t['warn']}; border-color: {t['warn_line']};
}}
QWidget{root_id} QLabel#navBadge[state="parked"] {{
    background: {t['ok_soft']}; color: {t['ok']}; border-color: {t['ok_line']};
}}
QWidget{root_id} QLabel#navAppliedBadge {{
    background: {t['ok_soft']}; color: {t['ok']};
    border: 1px solid {t['ok_line']}; border-radius: {sc(6, 5)}px;
    padding: 2px {sc(8, 6)}px; font-size: {sc(11, 10)}px; font-weight: 700;
}}
QWidget{root_id} QFrame#navCard {{
    background: {t['surface']}; border: 1px solid {t['border']}; border-radius: {sc(9, 8)}px;
}}
QWidget{root_id} QFrame#navMetric, QWidget{root_id} QFrame#navSubWell {{
    background: {t['well']}; border: 1px solid {t['border']}; border-radius: {sc(7, 6)}px;
}}
QWidget{root_id} QLabel#navMetricValue {{
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: {sc(20, 18)}px; font-weight: 700; color: {t['text']};
}}
QWidget{root_id} QLabel#navMetricTeal {{
    font-family: "Consolas", "Microsoft YaHei UI";
    font-size: {sc(20, 18)}px; font-weight: 700; color: {t['teal']};
}}
QWidget{root_id} QLabel#navNotice {{
    color: {t['text_2']}; background: {t['well']};
    border: 1px solid {t['border']}; border-radius: {sc(7, 6)}px;
    padding: {sc(7, 6)}px {sc(10, 8)}px; font-size: {sc(12, 11)}px;
}}
QWidget{root_id} QScrollArea {{ border: none; background: transparent; }}
QWidget{root_id} QWidget#navContent {{ background: transparent; }}
QWidget{root_id} QDoubleSpinBox, QWidget{root_id} QLineEdit {{
    background: {t['surface']}; border: 1px solid {t['border_hi']}; border-radius: {sc(6, 5)}px;
    padding: {sc(3, 2)}px {sc(8, 7)}px; min-height: {sc(22, 20)}px;
    font-family: "Consolas", "Microsoft YaHei UI"; font-weight: 600; font-size: {sc(13, 12)}px;
    selection-background-color: {t['accent']}; selection-color: white;
}}
QWidget{root_id} QDoubleSpinBox:focus, QWidget{root_id} QLineEdit:focus {{ border-color: {t['accent']}; }}
QWidget{root_id} QDoubleSpinBox:disabled {{ color: {t['text_3']}; background: {t['well']}; }}
{build_spin_combo_subcontrols_qss(theme, s, prefix=f"QWidget{root_id} ")}
QWidget{root_id} QPushButton {{
    min-height: {sc(22, 20)}px; padding: {sc(4, 3)}px {sc(12, 10)}px; border-radius: {sc(6, 5)}px;
    border: 1px solid {t['border_hi']}; background: {t['surface']};
    color: {t['text']}; font-weight: 600; font-size: {sc(12, 11)}px;
}}
QWidget{root_id} QPushButton:hover {{ background: {t['hover']}; border-color: {t['accent']}; }}
QWidget{root_id} QPushButton:pressed {{ background: {t['pressed']}; }}
QWidget{root_id} QPushButton:focus {{ border-color: {t['accent']}; }}
QWidget{root_id} QPushButton#navPrimary {{
    background: {t['accent']}; border-color: {t['accent']}; color: white;
}}
QWidget{root_id} QPushButton#navPrimary:hover {{ background: {t['accent_hover']}; border-color: {t['accent_hover']}; }}
QWidget{root_id} QPushButton#navPrimary:pressed {{ background: {t['accent_press']}; }}
QWidget{root_id} QPushButton#navStop {{
    background: {t['err_soft']}; color: {t['err']}; border-color: {t['err_line']};
}}
QWidget{root_id} QPushButton#navStop:hover {{ background: {t['err']}; border-color: {t['err']}; color: white; }}
QWidget{root_id} QPushButton#vlaChip {{
    min-height: {sc(20, 18)}px; padding: {sc(4, 3)}px {sc(9, 7)}px; border-radius: {sc(6, 5)}px;
    border: 1px solid {t['border_hi']}; background: {t['surface']};
    color: {t['text_2']}; font-size: {sc(12, 11)}px; font-weight: 600;
}}
QWidget{root_id} QPushButton#vlaChip:hover {{ border-color: {t['accent']}; color: {t['text']}; }}
QWidget{root_id} QPushButton#vlaChip:checked {{
    background: {t['accent_soft']}; border-color: {t['accent_line']};
    color: {t['accent']}; font-weight: 700;
}}
QWidget{root_id} QPushButton:disabled,
QWidget{root_id} QPushButton#navPrimary:disabled,
QWidget{root_id} QPushButton#navStop:disabled {{
    color: {t['text_3']}; background: {t['well']}; border-color: {t['border']};
}}
QWidget{root_id} QToolButton {{
    border: none; border-top: 1px solid {t['border']};
    padding: {sc(7, 6)}px 4px 2px 4px; text-align: left; color: {t['text']}; font-weight: 700; font-size: {sc(12, 11)}px;
}}
QWidget{root_id} QToolButton:hover, QWidget{root_id} QToolButton:focus {{
    color: {t['accent']}; background: {t['accent_soft']}; border-radius: 5px;
}}
QWidget{root_id} QProgressBar {{
    border: none; background: {t['seg_track']}; border-radius: {sc(4, 4)}px; min-height: {sc(8, 7)}px; max-height: {sc(8, 7)}px;
}}
QWidget{root_id} QProgressBar::chunk {{
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {t['accent']}, stop:1 {t['teal']});
    border-radius: {sc(4, 4)}px;
}}
QWidget{root_id} QCheckBox {{ spacing: {sc(7, 6)}px; color: {t['text']}; font-weight: 700; font-size: {sc(12, 11)}px; }}
QWidget{root_id} QScrollBar:vertical {{ background: transparent; width: {sc(8, 7)}px; margin: 0; }}
QWidget{root_id} QScrollBar::handle:vertical {{ background: {t['border_hi']}; min-height: 32px; border-radius: 4px; }}
QWidget{root_id} QScrollBar::add-line:vertical, QWidget{root_id} QScrollBar::sub-line:vertical {{ height: 0; }}
"""


STYLE = build_navigation_qss("clinical")


class NavigationWorkspace(QtWidgets.QWidget):
    def __init__(self, owner, dataset_directory):
        super().__init__()
        self.owner = owner
        self.setObjectName("navigationWorkspace")
        self.setStyleSheet(build_navigation_qss(get_preferences().theme))
        self.setMinimumWidth(300)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 12, 10)
        outer.setSpacing(9)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.content = QtWidgets.QWidget()
        self.content.setObjectName("navContent")
        content_layout = QtWidgets.QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 4, 0)
        content_layout.setSpacing(10)

        # Exact v2 vertical stack: Telemetry Card -> Motion Params Card -> VLA Chips Card
        self.overview = self.build_overview()
        self.parameters = self.build_parameters()
        self.capture = self.build_capture(dataset_directory)
        content_layout.addWidget(self.overview)
        content_layout.addWidget(self.parameters)
        content_layout.addWidget(self.capture)
        content_layout.addStretch()
        self.scroll.setWidget(self.content)
        outer.addWidget(self.scroll, 1)
        outer.addWidget(self.build_controls())

        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(lambda: self.sync_state() if self.isVisible() else None)
        self.timer.start()
        self.last_state = None
        self.last_parameter_label = None
        self.sync_state()

    def build_overview(self):
        o = self.owner
        box = QtWidgets.QFrame()
        box.setObjectName("navCard")
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)

        # Header row: title + status pill + target view buttons (exact v2 line 857-867)
        hdr = QtWidgets.QHBoxLayout()
        hdr.setSpacing(8)
        self.overview_title_lbl = QtWidgets.QLabel(tr("nav_overview"))
        self.overview_title_lbl.setObjectName("navSectionTitle")
        hdr.addWidget(self.overview_title_lbl)
        self.badge = QtWidgets.QLabel("待机")
        self.badge.setObjectName("navBadge")
        hdr.addWidget(self.badge)
        hdr.addStretch(1)
        o.open_navigation_target_btn = self.button(tr("nav_open_target"), lambda: o._toggle_navigation_target_window(True))
        o.close_navigation_target_btn = self.button(tr("nav_close_target"), lambda: o._toggle_navigation_target_window(False))
        hdr.addWidget(o.open_navigation_target_btn)
        hdr.addWidget(o.close_navigation_target_btn)
        layout.addLayout(hdr)

        # 3-column KPI strip with CTE sparkline
        self.metric_titles = []
        self.metric_values = []
        kpi_row = QtWidgets.QHBoxLayout()
        kpi_row.setSpacing(10)
        self.cte_sparkline = None
        for idx, (title_key, unit) in enumerate([("nav_speed", "mm/s"), ("nav_cte", "mm"), ("nav_elapsed", "s")]):
            tile = QtWidgets.QFrame()
            tile.setObjectName("navMetric")
            inner = QtWidgets.QVBoxLayout(tile)
            inner.setContentsMargins(11, 9, 11, 9)
            inner.setSpacing(2)
            t_lbl = QtWidgets.QLabel(tr(title_key))
            t_lbl.setObjectName("navMuted")
            t_lbl.setProperty("i18nKey", title_key)
            self.metric_titles.append(t_lbl)
            inner.addWidget(t_lbl)

            val_row = QtWidgets.QHBoxLayout()
            val_row.setContentsMargins(0, 0, 0, 0)
            val_row.setSpacing(5)
            value = QtWidgets.QLabel("—")
            value.setObjectName("navMetricTeal" if idx == 1 else "navMetricValue")
            unit_lbl = QtWidgets.QLabel(unit)
            unit_lbl.setObjectName("navMuted")
            val_row.addWidget(value)
            val_row.addWidget(unit_lbl, 0, QtCore.Qt.AlignBottom)
            val_row.addStretch(1)
            if idx == 1:
                self.cte_sparkline = InlineSparkline(40, tile)
                val_row.addWidget(self.cte_sparkline, 0, QtCore.Qt.AlignBottom)
            inner.addLayout(val_row)
            self.metric_values.append(value)
            kpi_row.addWidget(tile, 1)
        layout.addLayout(kpi_row)

        # Progress bar + label
        prog_hdr = QtWidgets.QHBoxLayout()
        prog_hdr.setSpacing(8)
        o.auto_progress_label = QtWidgets.QLabel("中心线跟踪进度: 0.0%")
        o.auto_progress_label.setObjectName("navSectionTitle")
        prog_hdr.addWidget(o.auto_progress_label, 1)
        o.auto_path_count_label = QtWidgets.QLabel("航点: —")
        o.auto_path_count_label.setObjectName("navMuted")
        prog_hdr.addWidget(o.auto_path_count_label)
        layout.addLayout(prog_hdr)

        o.auto_progress_bar = QtWidgets.QProgressBar()
        o.auto_progress_bar.setRange(0, 1000)
        o.auto_progress_bar.setTextVisible(False)
        layout.addWidget(o.auto_progress_bar)

        # Compact path metadata strip
        meta_row = QtWidgets.QHBoxLayout()
        meta_row.setSpacing(12)
        o.auto_path_ready_label = label("路径规划: 未完成", "navMuted")
        o.auto_target_label = label("当前目标点: —", "navMuted")
        o.auto_position_label = label("末端位置: —", "navMuted")
        for w in (o.auto_path_ready_label, o.auto_target_label, o.auto_position_label):
            meta_row.addWidget(w, 1)
        layout.addLayout(meta_row)

        self.overview_hint = label("选择目标并规划路径后，开启下方的自动导航。", "navMuted")
        o.auto_nav_status_label = label("状态: 已停止", "navNotice")
        layout.addWidget(o.auto_nav_status_label)
        return box

    def button(self, text, callback, name=None):
        button = QtWidgets.QPushButton(text)
        if name:
            button.setObjectName(name)
        button.clicked.connect(lambda checked=False: callback())
        return button

    def build_parameters(self):
        from coordinated_velocity_navigation import CoordinatedVelocityFeedbackConfig

        cfg = CoordinatedVelocityFeedbackConfig()
        o = self.owner
        box = QtWidgets.QFrame()
        box.setObjectName("navCard")
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(9)

        hdr = QtWidgets.QHBoxLayout()
        hdr.setSpacing(8)
        self.params_title_lbl = QtWidgets.QLabel(tr("nav_params"))
        self.params_title_lbl.setObjectName("navSectionTitle")
        hdr.addWidget(self.params_title_lbl)
        hdr.addStretch(1)
        self.parameter_notice = QtWidgets.QLabel("✓ 运行时已应用")
        self.parameter_notice.setObjectName("navAppliedBadge")
        hdr.addWidget(self.parameter_notice)
        layout.addLayout(hdr)

        o.auto_param_widgets = {}
        self.param_names = {}
        unified = (
            getattr(o, "initial_environment", None) == "simulation"
            and os.environ.get("BRONCHTWIN") == "1"
        )
        if unified:
            cfg.max_speed_mm_s = 40.0
            cfg.max_bend_rate_deg_s = 100.0
            cfg.distal_bend_rate_deg_s = 156.25
            cfg.max_bend_step_deg = 0.625
        specs = [
            ("forward_speed", "巡航速度上限", 0.0, 240.0, cfg.max_speed_mm_s, 0.5, " mm/s", "进给巡航上限；闭环结合路径曲率和弯曲能力平滑调整。"),
            ("min_forward_speed", "最低前进速度", 0.0, 240.0, cfg.min_forward_speed_mm_s, 0.5, " mm/s", "自主减速的速度下限。"),
            ("turn_min_speed_ratio", "普通弯道比例", 0.25, 1.0, cfg.turn_min_speed_ratio, 0.05, " ×", "普通弯道相对于巡航速度的比例。"),
            ("later_speed_gain", "后段巡航倍率", 1.0, 2.0, cfg.later_speed_gain, 0.05, " ×", "路径后段使用的巡航速度倍率。"),
            ("lookahead", "转向预瞄距离", 1.0, 50.0, cfg.tangent_preview_mm, 1.0, " mm", "沿实际路径进展预瞄前方切线方向。"),
            ("turn_preview", "弯道减速预判", 1.0, 50.0, cfg.turn_preview_mm, 1.0, " mm", "提前规划弯道减速。"),
            ("bend_rate", "近端弯曲速率", 10.0, 180.0, cfg.max_bend_rate_deg_s, 5.0, " °/s", "限制近端连续转向的变化速度。"),
            ("distal_bend_rate", "远端弯曲速率", 10.0, 240.0, cfg.distal_bend_rate_deg_s, 5.0, " °/s", "远端按方向误差快速调整速率上限。"),
            ("bend_step", "单次弯曲上限", 0.1, 2.0, cfg.max_bend_step_deg, 0.1, " °", "与弯曲速率共同限制每次调整。"),
            ("max_section_bend", "大弯弯曲上限", 104.0, 160.0, cfg.max_section_bend_norm * 160.0, 4.0, " °", "每段弯曲指令的最大角度。"),
            ("waypoint_spacing", "导航点间距", 2.0, 20.0, 5.0, 1.0, " mm", "显示立即更新；到达当前航点后使用新间距。"),
            ("point_threshold", "到点判定阈值", 0.2, 20.0, 3.0, 0.2, " mm", "进入该距离范围可判定到达。"),
            ("centerline_tolerance", "中心线允许偏差", 0.5, 30.0, 5.0, 0.5, " mm", "路径跟踪使用的偏差参考。"),
            ("speed_scale", "速度比例", 0.05, 1.0, 0.65, 0.05, "", "用于其他导航控制模式。"),
            ("max_step", "单步最大位移", 0.1, 10.0, 3.0, 0.1, " mm", "用于其他导航控制模式。"),
        ]
        rows = {}
        for key, title, low, high, default, step, suffix, hint in specs:
            if unified:
                if key in ("min_forward_speed", "turn_preview", "turn_min_speed_ratio", "later_speed_gain", "speed_scale", "max_step"):
                    continue
                if key == "forward_speed":
                    title = "进给速度上限"
                elif key == "point_threshold":
                    high = 3.0
            row_w = QtWidgets.QWidget()
            r = QtWidgets.QHBoxLayout(row_w)
            r.setContentsMargins(0, 0, 0, 0)
            r.setSpacing(8)
            heading = QtWidgets.QLabel(title)
            heading.setToolTip(hint)
            spin = CommitSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(3 if unified and key == "bend_step" else 2)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setValue(default)
            spin.setKeyboardTracking(False)
            spin.setFixedWidth(146)
            spin.setAccessibleName(title)
            spin.setToolTip(hint)
            heading.setBuddy(spin)
            o.auto_param_widgets[key] = spin
            self.param_names[key] = title
            r.addWidget(heading, 1)
            r.addWidget(spin)
            spin.valueChanged.connect(lambda value, key=key: o._on_auto_parameter_changed(key, value))
            rows[key] = row_w

        # Two semantic sub-wells matching v2: Speed Planning | Dual-Section Steering
        def _sub_well(cap_text, keys):
            w = QtWidgets.QFrame()
            w.setObjectName("navSubWell")
            v = QtWidgets.QVBoxLayout(w)
            v.setContentsMargins(10, 9, 10, 9)
            v.setSpacing(6)
            cap = QtWidgets.QLabel(cap_text)
            cap.setObjectName("navGroupCap")
            v.addWidget(cap)
            for k in keys:
                if k in rows:
                    v.addWidget(rows[k])
            v.addStretch(1)
            return w, cap

        speed_keys = ("forward_speed", "min_forward_speed", "turn_min_speed_ratio", "later_speed_gain", "waypoint_spacing", "point_threshold")
        steer_keys = ("lookahead", "turn_preview", "bend_rate", "distal_bend_rate", "bend_step", "max_section_bend")
        speed_well, self.speed_cap = _sub_well("进给速度与到点规划", speed_keys)
        steer_well, self.steer_cap = _sub_well("双段转向与预瞄", steer_keys)
        self.param_grid = ResponsiveGrid([speed_well, steer_well], 290, 2)
        layout.addWidget(self.param_grid)

        extra_keys = [k for k in ("centerline_tolerance", "speed_scale", "max_step") if k in rows]
        if extra_keys:
            extra_box = QtWidgets.QWidget()
            ev = QtWidgets.QVBoxLayout(extra_box)
            ev.setContentsMargins(0, 0, 0, 0)
            ev.setSpacing(6)
            for k in extra_keys:
                ev.addWidget(rows[k])
            layout.addWidget(Disclosure("偏差参考与兼容参数", extra_box))
        return box

    def build_controls(self):
        o = self.owner
        box = QtWidgets.QFrame()
        box.setObjectName("navCard")
        self.controls_card = box
        row = QtWidgets.QHBoxLayout(box)
        row.setContentsMargins(14, 9, 14, 9)
        row.setSpacing(8)
        o.auto_nav_enable_cb = QtWidgets.QCheckBox(tr("nav_allow"))
        o.auto_nav_enable_cb.setChecked(bool(getattr(o, "auto_nav_enabled", False)))
        o.auto_nav_enable_cb.toggled.connect(o._on_auto_nav_enabled)
        o.auto_nav_enable_cb.toggled.connect(self.sync_state)
        row.addWidget(o.auto_nav_enable_cb, 1)

        o.auto_start_btn = self.button(tr("nav_start"), o.start_auto_navigation, "navPrimary")
        o.auto_pause_btn = self.button(tr("nav_pause"), o.pause_auto_navigation)
        o.auto_resume_btn = self.button(tr("nav_resume"), o.resume_auto_navigation)
        o.auto_stop_btn = self.button(tr("nav_stop"), o.stop_auto_navigation, "navStop")
        for b in (o.auto_start_btn, o.auto_pause_btn, o.auto_resume_btn, o.auto_stop_btn):
            row.addWidget(b)
        return box

    def build_capture(self, directory):
        o = self.owner
        box = QtWidgets.QFrame()
        box.setObjectName("navCard")
        layout = QtWidgets.QVBoxLayout(box)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(8)

        # Header row: title + hint + Start/End Episode buttons (exact v2 line 949-958)
        hdr = QtWidgets.QHBoxLayout()
        hdr.setSpacing(8)
        self.capture_title_lbl = QtWidgets.QLabel(tr("nav_capture"))
        self.capture_title_lbl.setObjectName("navSectionTitle")
        hdr.addWidget(self.capture_title_lbl)
        self.capture_summary = QtWidgets.QLabel(tr("nav_vla_hint"))
        self.capture_summary.setObjectName("navMuted")
        hdr.addWidget(self.capture_summary, 1)
        o.vla_start_btn = self.button(tr("nav_ep_start"), o.start_vla_episode)
        o.vla_stop_btn = self.button(tr("nav_ep_stop"), o.stop_vla_episode)
        hdr.addWidget(o.vla_start_btn)
        hdr.addWidget(o.vla_stop_btn)
        layout.addLayout(hdr)

        # 9 toggleable channel chips matching v2 lines 959-969
        o.vla_capture_checks = {}
        items = [
            ("real_image", "真实图像"), ("mujoco_image", "MuJoCo 图像"), ("mask", "分割 Mask"),
            ("raw_pose", "原始位姿"), ("model_pose", "模型位姿"), ("axis", "轴位置"),
            ("action", "导航指令"), ("path_state", "路径状态"), ("calibration", "标定信息"),
        ]
        chip_buttons = []
        for key, title in items:
            btn = QtWidgets.QPushButton("✓ " + title)
            btn.setObjectName("vlaChip")
            btn.setCheckable(True)
            btn.setChecked(True)
            btn.setProperty("chipLabel", title)
            btn.toggled.connect(
                lambda checked, b=btn, t=title: b.setText(("✓ " + t) if checked else t)
            )
            o.vla_capture_checks[key] = btn
            chip_buttons.append(btn)
        layout.addWidget(ResponsiveGrid(chip_buttons, 130, 5))

        # Collapsible directory & VLA arming controls
        body = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(body)
        form.setContentsMargins(0, 2, 0, 0)
        form.setSpacing(8)
        self.save_dir_lbl = label(tr("nav_save_dir"), "navMuted")
        form.addWidget(self.save_dir_lbl)
        dir_row = QtWidgets.QHBoxLayout()
        dir_row.setSpacing(8)
        o.vla_save_path_edit = QtWidgets.QLineEdit(str(directory))
        o.vla_save_path_edit.setMinimumWidth(0)
        dir_row.addWidget(o.vla_save_path_edit, 1)
        self.choose_dir_btn = self.button(tr("nav_choose_dir"), o.choose_vla_save_directory)
        dir_row.addWidget(self.choose_dir_btn)
        form.addLayout(dir_row)
        o.vla_record_cb = QtWidgets.QCheckBox(tr("nav_vla_enable"))
        o.vla_record_cb.toggled.connect(self.sync_state)
        form.addWidget(o.vla_record_cb)
        o.vla_status_label = label("未开始采集", "navNotice")
        form.addWidget(o.vla_status_label)
        self.capture_disclosure = Disclosure(tr("nav_capture_expand"), body)
        layout.addWidget(self.capture_disclosure)
        return box

    def apply_theme(self, theme: str):
        self.setStyleSheet(build_navigation_qss(theme, ui_scale=get_ui_scale()))
        if self.cte_sparkline is not None:
            self.cte_sparkline.update()

    def apply_scale(self, scale: float):
        s = max(0.90, min(1.60, float(scale)))
        self.setStyleSheet(build_navigation_qss(get_preferences().theme, ui_scale=s))
        spin_w = max(138, int(round(146 * s)))
        for spin in self.owner.auto_param_widgets.values():
            spin.setFixedWidth(spin_w)
        if self.cte_sparkline is not None:
            self.cte_sparkline.setFixedSize(max(62, int(round(68 * s))), max(26, int(round(28 * s))))
        for rg in self.findChildren(ResponsiveGrid):
            rg.set_ui_scale(s)

    def apply_language(self):
        o = self.owner
        en = get_preferences().language == "en"
        self.overview_title_lbl.setText(tr("nav_overview"))
        self.params_title_lbl.setText(tr("nav_params"))
        self.capture_title_lbl.setText(tr("nav_capture"))
        self.speed_cap.setText("Feed Speed & Arrival" if en else "进给速度与到点规划")
        self.steer_cap.setText("Dual-Section Steering & Lookahead" if en else "双段转向与预瞄")
        for lbl in self.metric_titles:
            lbl.setText(tr(lbl.property("i18nKey")))
        o.open_navigation_target_btn.setText(tr("nav_open_target"))
        o.close_navigation_target_btn.setText(tr("nav_close_target"))
        o.auto_nav_enable_cb.setText(tr("nav_allow"))
        o.auto_start_btn.setText(tr("nav_start"))
        o.auto_pause_btn.setText(tr("nav_pause"))
        o.auto_resume_btn.setText(tr("nav_resume"))
        o.auto_stop_btn.setText(tr("nav_stop"))
        self.capture_disclosure.toggle.setText(tr("nav_capture_expand"))
        self.save_dir_lbl.setText(tr("nav_save_dir"))
        self.choose_dir_btn.setText(tr("nav_choose_dir"))
        o.vla_record_cb.setText(tr("nav_vla_enable"))
        o.vla_start_btn.setText(tr("nav_ep_start"))
        o.vla_stop_btn.setText(tr("nav_ep_stop"))
        self.last_state = None
        self.sync_state()

    def parameter_changed(self, key):
        self.last_parameter_label = self.param_names[key]
        self.sync_state()

    def sync_state(self, *unused):
        o = self.owner
        en = get_preferences().language == "en"
        state = getattr(o, "auto_nav_state", "stopped")
        if state == "stopped" and getattr(getattr(o, "mujoco_simulator", None), "_parked_navigation_controls", None) is not None:
            state = "parked"
        if state != self.last_state:
            badge_map = (
                {"running": "Navigating", "paused": "Paused", "parked": "Target Hold"}
                if en else
                {"running": "导航中", "paused": "已暂停", "parked": "终点驻留"}
            )
            self.badge.setText(badge_map.get(state, "Standby" if en else "待机"))
            self.badge.setProperty("state", state)
            self.badge.style().unpolish(self.badge)
            self.badge.style().polish(self.badge)
            self.last_state = state
        o.auto_start_btn.setEnabled(state in ("stopped", "parked") and o.auto_nav_enable_cb.isChecked())
        o.auto_pause_btn.setEnabled(state == "running")
        o.auto_resume_btn.setEnabled(state == "paused" and o.auto_nav_enable_cb.isChecked())
        o.auto_stop_btn.setEnabled(state in ("running", "paused", "parked"))
        recording = bool(getattr(o, "vla_recording", False))
        o.vla_start_btn.setEnabled(o.vla_record_cb.isChecked() and not recording)
        o.vla_stop_btn.setEnabled(recording)
        self.capture_summary.setText(
            ("Recording Episode…" if en else "采集中 · 正在录制 Episode")
            if recording else tr("nav_vla_hint")
        )
        for key in ("speed_scale", "max_step"):
            if key in o.auto_param_widgets:
                o.auto_param_widgets[key].setEnabled(not getattr(o, "is_simulation_mode", False))
        action = getattr(o, "auto_nav_action", None) or {}
        contact = action.get("wall_contact") or {}
        cte = action.get("cross_track_error_mm")
        if self.cte_sparkline is not None and cte is not None:
            self.cte_sparkline.push(cte)
        values = [contact.get("measured_forward_speed_mm_s"), cte, getattr(o, "auto_nav_elapsed_wall_s", 0.0)]
        for widget, value in zip(self.metric_values, values):
            text = "—" if value is None else f"{value:.1f}"
            if widget.text() != text:
                widget.setText(text)
        if self.last_parameter_label:
            revision = getattr(o, "auto_nav_parameter_revision", 0)
            applied = getattr(o, "auto_nav_applied_parameter_revision", 0)
            status = (
                ("✓ 已应用" if applied >= revision else "待下周期应用")
                if state == "running"
                else "✓ 已设置"
            )
            self.parameter_notice.setText(f"{self.last_parameter_label} · {status}")
        else:
            self.parameter_notice.setText("✓ Applied Live" if en else "✓ 运行时已应用")


def build_navigation_tab(owner, tab_widget, project_root):
    page = NavigationWorkspace(owner, Path(project_root).parent / "data" / "vla_dataset")
    owner.navigation_workspace = page
    tab_widget.addTab(page, tr("tab_navigation"))
    owner.refresh_automation_path_status()
    return page
