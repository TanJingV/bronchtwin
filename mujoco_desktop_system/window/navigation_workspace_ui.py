"""Responsive navigation workspace; controller state remains owned by the host."""
from pathlib import Path
from PyQt5 import QtCore, QtWidgets


class ResponsiveGrid(QtWidgets.QWidget):
    def __init__(self, items=(), column_width=270, max_columns=2):
        super().__init__()
        self.items = list(items)
        self.column_width, self.max_columns = column_width, max_columns
        self.columns = 0
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(12)
        # A previously wide multi-column grid must not force the scroll area
        # to retain that width before resizeEvent can collapse its columns.
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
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


def label(text, name='navText'):
    widget = QtWidgets.QLabel(text)
    widget.setObjectName(name)
    widget.setWordWrap(True)
    widget.setMinimumWidth(0)
    widget.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
    return widget


def card(title, description=None):
    widget = QtWidgets.QFrame()
    widget.setObjectName('navCard')
    layout = QtWidgets.QVBoxLayout(widget)
    layout.setContentsMargins(14, 14, 14, 14)
    layout.setSpacing(12)
    layout.addWidget(label(title, 'navSectionTitle'))
    if description:
        layout.addWidget(label(description, 'navMuted'))
    return widget, layout


class Disclosure(QtWidgets.QWidget):
    def __init__(self, title, body):
        super().__init__()
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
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


# Match the desktop control tab's apply_product_style palette and typography.
STYLE = """
QWidget#navigationWorkspace { background: #F5F5F7; }
QWidget#navigationWorkspace QWidget {
 font-family: "Microsoft YaHei UI", "Segoe UI";
 font-size: 16px; color: #1D1D1F;
}
QWidget#navigationWorkspace QLabel { background: transparent; border: none; padding: 0; }
QWidget#navigationWorkspace QLabel#navTitle { font-size: 24px; font-weight: 700; color: #111113; }
QWidget#navigationWorkspace QLabel#navSectionTitle { font-size: 18px; font-weight: 700; }
QWidget#navigationWorkspace QLabel#navMuted { color: #56565C; font-size: 15px; }
QWidget#navigationWorkspace QLabel#navBadge { background: #ECECF0; color: #6E6E73; border-radius: 10px; padding: 6px 10px; font-weight: 600; }
QWidget#navigationWorkspace QLabel#navBadge[state="running"] { background: #E8F2FF; color: #0066CC; }
QWidget#navigationWorkspace QLabel#navBadge[state="paused"] { background: #FFF3DC; color: #865600; }
QWidget#navigationWorkspace QFrame#navCard { background: #FFFFFF; border: 1px solid #E5E5EA; border-radius: 12px; }
QWidget#navigationWorkspace QFrame#navMetric { background: #F5F5F7; border: none; border-radius: 9px; }
QWidget#navigationWorkspace QLabel#navMetricValue { font-size: 28px; font-weight: 700; color: #1D1D1F; }
QWidget#navigationWorkspace QLabel#navNotice { color: #0066CC; background: #E8F2FF; border-radius: 9px; padding: 10px; }
QWidget#navigationWorkspace QScrollArea { border: none; background: transparent; }
QWidget#navigationWorkspace QWidget#navContent { background: transparent; }
QWidget#navigationWorkspace QDoubleSpinBox, QWidget#navigationWorkspace QLineEdit {
 background: #FFFFFF; border: 1px solid #D8D8DE; border-radius: 9px; padding: 5px 10px; min-height: 30px;
 selection-background-color: #0071E3;
}
QWidget#navigationWorkspace QDoubleSpinBox:focus, QWidget#navigationWorkspace QLineEdit:focus { border-color: #0071E3; }
QWidget#navigationWorkspace QDoubleSpinBox:disabled { color: #8E8E93; background: #F5F5F7; }
QWidget#navigationWorkspace QPushButton { min-height: 30px; padding: 7px 14px; border-radius: 10px; border: 1px solid #D8D8DE; background: #FFFFFF; font-weight: 600; }
QWidget#navigationWorkspace QPushButton:hover { background: #F9F9FB; border-color: #BFC0C8; }
QWidget#navigationWorkspace QPushButton:pressed { background: #ECECF0; }
QWidget#navigationWorkspace QPushButton:focus { border-color: #0071E3; }
QWidget#navigationWorkspace QPushButton#navPrimary { background: #0071E3; border-color: #0071E3; color: white; }
QWidget#navigationWorkspace QPushButton#navPrimary:hover { background: #0066CC; }
QWidget#navigationWorkspace QPushButton#navPrimary:pressed { background: #005BB5; }
QWidget#navigationWorkspace QPushButton#navStop { background: #FFF1F0; color: #C41D1D; border-color: #FFCCC7; }
QWidget#navigationWorkspace QPushButton#navStop:hover { background: #FFE4E1; }
QWidget#navigationWorkspace QPushButton:disabled,
QWidget#navigationWorkspace QPushButton#navPrimary:disabled,
QWidget#navigationWorkspace QPushButton#navStop:disabled { color: #8E8E93; background: #F2F2F7; border-color: #E5E5EA; }
QWidget#navigationWorkspace QToolButton { border: none; border-top: 1px solid #E5E5EA; padding: 10px 0 3px 0; text-align: left; color: #3A3A3C; font-weight: 600; }
QWidget#navigationWorkspace QToolButton:hover { color: #0071E3; }
QWidget#navigationWorkspace QProgressBar { border: none; background: #ECECF0; border-radius: 4px; min-height: 8px; max-height: 8px; }
QWidget#navigationWorkspace QProgressBar::chunk { background: #0071E3; border-radius: 4px; }
QWidget#navigationWorkspace QCheckBox { spacing: 7px; color: #3A3A3C; }
QWidget#navigationWorkspace QScrollBar:vertical { background: transparent; width: 8px; margin: 0; }
QWidget#navigationWorkspace QScrollBar::handle:vertical { background: #C7C7CC; min-height: 32px; border-radius: 4px; }
QWidget#navigationWorkspace QScrollBar::add-line:vertical, QWidget#navigationWorkspace QScrollBar::sub-line:vertical { height: 0; }
"""


class NavigationWorkspace(QtWidgets.QWidget):
    def __init__(self, owner, dataset_directory):
        super().__init__()
        self.owner = owner
        self.setObjectName('navigationWorkspace')
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(300)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(12)
        header = QtWidgets.QHBoxLayout()
        titles = QtWidgets.QVBoxLayout()
        titles.addWidget(label('自动导航', 'navTitle'))
        titles.addWidget(label('路径跟踪与运动控制', 'navMuted'))
        header.addLayout(titles, 1)
        self.badge = label('未启动', 'navBadge')
        self.badge.setSizePolicy(QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Preferred)
        header.addWidget(self.badge, 0, QtCore.Qt.AlignTop)
        outer.addLayout(header)

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.content = QtWidgets.QWidget()
        self.content.setObjectName('navContent')
        content_layout = QtWidgets.QVBoxLayout(self.content)
        content_layout.setContentsMargins(0, 0, 6, 0)
        content_layout.setSpacing(12)
        self.overview = self.build_overview()
        self.parameters = self.build_parameters()
        self.main_grid = ResponsiveGrid([self.overview, self.parameters], 480, 2)
        self.main_grid.grid.setAlignment(QtCore.Qt.AlignTop)
        content_layout.addWidget(self.main_grid)
        self.capture = self.build_capture(dataset_directory)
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
        box, layout = card('运行概览')
        self.overview_hint = label('选择目标并规划路径后，开启下方的自动导航。', 'navMuted')
        layout.addWidget(self.overview_hint)
        self.metric_values = []
        tiles = []
        for title, unit in [('实测进给', 'mm/s'), ('路径偏差', 'mm'), ('累计用时', 's')]:
            tile = QtWidgets.QFrame()
            tile.setObjectName('navMetric')
            inner = QtWidgets.QVBoxLayout(tile)
            inner.setContentsMargins(12, 12, 12, 12)
            inner.addWidget(label(title, 'navMuted'))
            value = label('—', 'navMetricValue')
            inner.addWidget(value)
            inner.addWidget(label(unit, 'navMuted'))
            self.metric_values.append(value)
            tiles.append(tile)
        layout.addWidget(ResponsiveGrid(tiles, 90, 3))
        o.auto_progress_label = label('跟踪进度: 0.0%', 'navSectionTitle')
        layout.addWidget(o.auto_progress_label)
        o.auto_progress_bar = QtWidgets.QProgressBar()
        o.auto_progress_bar.setRange(0, 1000)
        o.auto_progress_bar.setTextVisible(False)
        layout.addWidget(o.auto_progress_bar)
        for name, text in [('auto_path_ready_label', '路径规划: 未完成'),
                           ('auto_path_count_label', '导航航点: —'),
                           ('auto_target_label', '当前目标点: —'),
                           ('auto_position_label', '机器人末端位置: —')]:
            widget = label(text, 'navMuted')
            setattr(o, name, widget)
            layout.addWidget(widget)
        o.auto_nav_status_label = label('状态: 已停止', 'navNotice')
        layout.addWidget(o.auto_nav_status_label)
        o.open_navigation_target_btn = self.button('打开目标观察', lambda: o._toggle_navigation_target_window(True))
        o.close_navigation_target_btn = self.button('关闭目标观察', lambda: o._toggle_navigation_target_window(False))
        layout.addWidget(ResponsiveGrid([o.open_navigation_target_btn, o.close_navigation_target_btn], 185, 2))
        layout.addStretch()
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
        box, layout = card('运动参数', '运行中可修改；按 Enter 或移开焦点提交数值。')
        o.auto_param_widgets = {}
        self.param_names = {}
        specs = [
            ('forward_speed', '巡航速度', 0., 240., cfg.max_speed_mm_s, .5, ' mm/s', '进给巡航上限；闭环结合路径曲率和弯曲能力平滑调整。'),
            ('min_forward_speed', '最低前进速度', 0., 240., cfg.min_forward_speed_mm_s, .5, ' mm/s', '自主减速的速度下限，不高于巡航给定；暂停和风险停止仍为零。'),
            ('lookahead', '转向预瞄距离', 1., 50., cfg.tangent_preview_mm, 1., ' mm', '沿实际路径进展预瞄前方切线方向；较小数值可避免过早转向。'),
            ('turn_preview', '弯道减速预判', 1., 50., cfg.turn_preview_mm, 1., ' mm', '仅用于提前规划弯道减速，不改变转向时机。'),
            ('bend_rate', '弯曲变化速率', 10., 180., cfg.max_bend_rate_deg_s, 5., ' °/s', '限制连续转向的变化速度。'),
            ('distal_bend_rate', '远端弯曲速率', 10., 240., cfg.distal_bend_rate_deg_s, 5., ' °/s', '远端按方向误差快速调整，仍受单次弯曲上限限制。'),
            ('bend_step', '单次弯曲上限', .1, 2., cfg.max_bend_step_deg, .1, ' °', '与弯曲速率共同限制每次调整。'),
            ('max_section_bend', '大弯弯曲上限', 104., 160., cfg.max_section_bend_norm*160., 4., ' °', '每段弯曲指令的最大角度；大弯时逐步放宽，实际弯曲取决于受力。'),
            ('turn_min_speed_ratio', '普通弯道速度比例', .25, 1., cfg.turn_min_speed_ratio, .05, ' ×', '普通弯道相对于巡航速度的比例；急弯核心按曲率进一步降速，仍受最低前进速度约束。'),
            ('later_speed_gain', '后段巡航倍率', 1., 2., cfg.later_speed_gain, .05, ' ×', '路径后段使用的巡航速度倍率。'),
            ('waypoint_spacing', '导航点间距', 2., 20., 5., 1., ' mm', '显示立即更新；到达当前航点后使用新间距。'),
            ('point_threshold', '到点阈值', .2, 20., 3., .2, ' mm', '进入该距离范围可判定到达。'),
            ('centerline_tolerance', '中心线允许偏差', .5, 30., 5., .5, ' mm', '路径跟踪使用的偏差参考。'),
            ('speed_scale', '速度比例', .05, 1., .65, .05, '', '用于其他导航控制模式。'),
            ('max_step', '单步最大位移', .1, 10., 3., .1, ' mm', '用于其他导航控制模式。'),
        ]
        fields = {}
        for key, title, low, high, default, step, suffix, hint in specs:
            field = QtWidgets.QWidget()
            inner = QtWidgets.QVBoxLayout(field)
            inner.setContentsMargins(0, 0, 0, 0)
            inner.setSpacing(6)
            heading = label(title)
            spin = CommitSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(2)
            spin.setSingleStep(step)
            spin.setSuffix(suffix)
            spin.setValue(default)
            spin.setKeyboardTracking(False)
            spin.setMinimumWidth(0)
            spin.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            spin.setAccessibleName(title)
            spin.setToolTip(hint)
            heading.setBuddy(spin)
            o.auto_param_widgets[key] = spin
            self.param_names[key] = title
            inner.addWidget(heading)
            inner.addWidget(spin)
            inner.addWidget(label(hint, 'navMuted'))
            spin.valueChanged.connect(lambda value, key=key: o._on_auto_parameter_changed(key, value))
            fields[key] = field
        motion_keys = ('forward_speed', 'min_forward_speed', 'lookahead', 'turn_preview',
                       'bend_rate', 'distal_bend_rate', 'bend_step', 'max_section_bend',
                       'turn_min_speed_ratio', 'later_speed_gain')
        self.param_grid = ResponsiveGrid([fields[key] for key in motion_keys], 230, 2)
        layout.addWidget(self.param_grid)
        layout.addWidget(Disclosure('航点与到达条件', ResponsiveGrid(
            [fields[key] for key in ('waypoint_spacing', 'point_threshold', 'centerline_tolerance')], 230, 2)))
        other = QtWidgets.QWidget()
        other_layout = QtWidgets.QVBoxLayout(other)
        other_layout.setContentsMargins(0, 0, 0, 0)
        other_layout.addWidget(label('当前仿真闭环使用上方的巡航速度；以下两项不参与其进给计算。', 'navMuted'))
        other_layout.addWidget(ResponsiveGrid([fields[key] for key in ('speed_scale', 'max_step')], 230, 2))
        layout.addWidget(Disclosure('其他控制模式', other))
        self.parameter_notice = label('参数已就绪 · 运行时自动应用', 'navNotice')
        layout.addWidget(self.parameter_notice)
        return box

    def build_controls(self):
        o = self.owner
        box, layout = card('导航操作')
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        o.auto_nav_enable_cb = QtWidgets.QCheckBox('允许自动导航')
        o.auto_nav_enable_cb.setChecked(bool(getattr(o, 'auto_nav_enabled', False)))
        o.auto_nav_enable_cb.toggled.connect(o._on_auto_nav_enabled)
        o.auto_nav_enable_cb.toggled.connect(self.sync_state)
        layout.addWidget(o.auto_nav_enable_cb)
        o.auto_start_btn = self.button('启动导航', o.start_auto_navigation, 'navPrimary')
        o.auto_pause_btn = self.button('暂停', o.pause_auto_navigation)
        o.auto_resume_btn = self.button('继续导航', o.resume_auto_navigation)
        o.auto_stop_btn = self.button('停止', o.stop_auto_navigation, 'navStop')
        self.control_grid = ResponsiveGrid([o.auto_start_btn, o.auto_pause_btn, o.auto_resume_btn, o.auto_stop_btn], 130, 4)
        layout.addWidget(self.control_grid)
        return box

    def build_capture(self, directory):
        o = self.owner
        box, layout = card('数据采集')
        self.capture_summary = label('未采集 · 按需记录图像、位姿与导航指令。', 'navMuted')
        layout.addWidget(self.capture_summary)
        body = QtWidgets.QWidget()
        form = QtWidgets.QVBoxLayout(body)
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(12)
        o.vla_capture_checks = {}
        items = [('real_image', '真实相机图像'), ('mujoco_image', 'MuJoCo 图像'), ('mask', '分割图像'),
                 ('raw_pose', '原始位姿'), ('model_pose', '模型坐标位姿'), ('axis', '轴位置与控制量'),
                 ('action', '导航指令'), ('path_state', '路径状态'), ('calibration', '标定信息')]
        for key, title in items:
            checkbox = QtWidgets.QCheckBox(title)
            checkbox.setChecked(True)
            o.vla_capture_checks[key] = checkbox
        form.addWidget(ResponsiveGrid(list(o.vla_capture_checks.values()), 200, 3))
        form.addWidget(label('保存目录', 'navMuted'))
        o.vla_save_path_edit = QtWidgets.QLineEdit(str(directory))
        o.vla_save_path_edit.setMinimumWidth(0)
        form.addWidget(o.vla_save_path_edit)
        form.addWidget(self.button('选择保存目录…', o.choose_vla_save_directory))
        o.vla_record_cb = QtWidgets.QCheckBox('启用 VLA 采集')
        o.vla_record_cb.toggled.connect(self.sync_state)
        form.addWidget(o.vla_record_cb)
        o.vla_start_btn = self.button('开始 Episode', o.start_vla_episode)
        o.vla_stop_btn = self.button('结束 Episode', o.stop_vla_episode)
        form.addWidget(ResponsiveGrid([o.vla_start_btn, o.vla_stop_btn], 150, 2))
        o.vla_status_label = label('未开始采集', 'navNotice')
        form.addWidget(o.vla_status_label)
        self.capture_disclosure = Disclosure('展开采集设置', body)
        layout.addWidget(self.capture_disclosure)
        return box

    def parameter_changed(self, key):
        self.last_parameter_label = self.param_names[key]
        self.sync_state()

    def sync_state(self, *unused):
        o = self.owner
        state = getattr(o, 'auto_nav_state', 'stopped')
        if state != self.last_state:
            self.badge.setText({'running': '导航中', 'paused': '已暂停'}.get(state, '待机'))
            self.badge.setProperty('state', state)
            self.badge.style().unpolish(self.badge)
            self.badge.style().polish(self.badge)
            self.last_state = state
            self.overview_hint.setText({
                'running': '按当前参数持续跟踪路径；可随时调整参数或暂停。',
                'paused': '进给已暂停，调整参数后可继续本次导航。',
            }.get(state, '选择目标并规划路径后，开启下方的自动导航。'))
        o.auto_start_btn.setEnabled(state == 'stopped' and o.auto_nav_enable_cb.isChecked())
        o.auto_pause_btn.setEnabled(state == 'running')
        o.auto_resume_btn.setEnabled(state == 'paused' and o.auto_nav_enable_cb.isChecked())
        o.auto_stop_btn.setEnabled(state in ('running', 'paused'))
        recording = bool(getattr(o, 'vla_recording', False))
        o.vla_start_btn.setEnabled(o.vla_record_cb.isChecked() and not recording)
        o.vla_stop_btn.setEnabled(recording)
        self.capture_summary.setText('采集中 · 可展开查看或结束本次 Episode。' if recording
                                     else '未采集 · 按需记录图像、位姿与导航指令。')
        for key in ('speed_scale', 'max_step'):
            o.auto_param_widgets[key].setEnabled(not getattr(o, 'is_simulation_mode', False))
        action = getattr(o, 'auto_nav_action', None) or {}
        contact = action.get('wall_contact') or {}
        values = [contact.get('measured_forward_speed_mm_s'), action.get('cross_track_error_mm'),
                  getattr(o, 'auto_nav_elapsed_wall_s', 0.)]
        for widget, value in zip(self.metric_values, values):
            text = '—' if value is None else f'{value:.1f}'
            if widget.text() != text:
                widget.setText(text)
        if self.last_parameter_label:
            revision = getattr(o, 'auto_nav_parameter_revision', 0)
            applied = getattr(o, 'auto_nav_applied_parameter_revision', 0)
            status = ('已应用' if applied >= revision else '待下个控制周期应用') if state == 'running' else '已设置，启动或继续时应用'
            if self.last_parameter_label == self.param_names['waypoint_spacing']:
                status = '显示已更新，当前航点后使用新间距'
            self.parameter_notice.setText(f'{self.last_parameter_label} · {status}')


def build_navigation_tab(owner, tab_widget, project_root):
    page = NavigationWorkspace(owner, Path(project_root).parent / 'data' / 'vla_dataset')
    owner.navigation_workspace = page
    tab_widget.addTab(page, '自动导航')
    owner.refresh_automation_path_status()
    return page
