"""One-switch simulation following, with calibration and diagnostics tucked away."""
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtWidgets

from sim_real_sync import SyncProfile, TrioSyncWorker, fit_motor_map, register_points
from virtual_joystick import VirtualJoystickWorker, motor_targets
from visual_imitation_mixin import VisualImitationMixin
from navigation_joystick_bridge import simulator_joystick, NavigationJoystickStream
from real_feed_speed import FEED_MM_PER_NATIVE, CALIBRATED_UNITS
from navigation_workspace_ui import ResponsiveGrid, Disclosure, card as ui_card, label as ui_label
from sync_workspace_ui import finish_sync_workspace


class SimRealSyncMixin(VisualImitationMixin):
    def _setup_real_sync_tab(self, tabs):
        self.real_sync_worker = None
        self.real_sync_enable_pending = False
        self.real_sync_profile = None
        self.real_sync_pairs = []
        self.real_sync_registration = None
        self.real_sync_last_sim = None
        self.real_sync_last_sim_time = 0.
        self.real_sync_sim_signature = None
        self.real_sync_physics_time = None
        self.navigation_sync_stream = None
        self.sync_bend_calibration = None
        self.sync_bend_calibration_error = None
        bend_path = Path(__file__).resolve().parents[2]/'config/calibration/compass_bend_calibration.json'
        if bend_path.is_file():
            try:
                candidate = json.loads(bend_path.read_text(encoding='utf-8'))
                gains = np.asarray(candidate.get('direction_gains'), float)
                angular = np.asarray(candidate.get('angular_gains', np.ones((2,8))), float)
                if not (candidate.get('accepted_for_execution') is True and gains.shape == (4,2)
                        and np.isfinite(gains).all() and np.all((gains > 0) & (gains <= 4))
                        and angular.shape in ((2,4),(2,8),(2,16)) and np.isfinite(angular).all()
                        and np.all((angular >= .25) & (angular <= 2))):
                    raise ValueError('未验证或无效的分方向标定')
                self.sync_bend_calibration = candidate
            except (ValueError, TypeError, OSError, AttributeError) as exc:
                self.sync_bend_calibration_error = str(exc)
        from workbench_components import SyncPipelineDiagram
        from workbench_i18n import get_preferences, tr
        tab = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 12, 12)
        layout.setSpacing(10)

        # 4.1 数字孪生同步链路拓扑图（直接置顶，与 v2 示意图 1:1 一致）
        self.sync_pipeline = SyncPipelineDiagram(tab)
        layout.addWidget(self.sync_pipeline)

        note = QtWidgets.QLabel('点击开启同步，仿真归零、实机六个弯曲电机回零，直线导轨保留当前位置。')
        note.setWordWrap(True)
        note.setObjectName('navMuted')

        # 4.2 控制器连接 + 实机跟随开关双栏
        conn_card, controls = ui_card(tr('sync_conn_card'))
        self.sync_conn_card = conn_card
        self.sync_addr_lbl = ui_label(tr('sync_ctrl_addr'), 'navMuted')
        ip_row = QtWidgets.QHBoxLayout()
        ip_row.setSpacing(6)
        self.sync_endpoint = QtWidgets.QLineEdit(get_preferences().data.get('default_trio_ip', '192.168.0.250'))
        self.sync_endpoint.setMinimumWidth(0)
        ip_row.addWidget(self.sync_endpoint, 1)
        self.sync_connect = QtWidgets.QPushButton(tr('sync_connect'))
        self.sync_connect.setObjectName('navPrimary')
        self.sync_connect.clicked.connect(self._connect_real_sync)
        self.sync_disconnect = QtWidgets.QPushButton(tr('sync_disconnect'))
        self.sync_disconnect.clicked.connect(self._disconnect_real_sync)
        ip_row.addWidget(self.sync_connect)
        ip_row.addWidget(self.sync_disconnect)
        controls.addLayout(ip_row)
        # Retain the calibration value/signal interface without a user-facing setting.
        self.sync_bend_gain = QtWidgets.QSpinBox(tab)
        self.sync_bend_gain.hide()
        self.sync_bend_gain.setRange(50, 180)
        self.sync_bend_gain.setSingleStep(5)
        self.sync_bend_gain.setSuffix('%')
        self.sync_bend_gain.setValue(100 if self.sync_bend_calibration else 115)
        self.sync_bend_gain.valueChanged.connect(self._change_sync_bend_gain)
        self.sync_bend_profile_label = QtWidgets.QLabel('未加载弯曲标定')
        self.sync_bend_profile_label.setWordWrap(True)
        if self.sync_bend_calibration:
            kind = f"{len(self.sync_bend_calibration['angular_gains'][0])} 方位连续幅度补偿" if 'angular_gains' in self.sync_bend_calibration else '分方向幅度补偿'
            self.sync_bend_profile_label.setText('已加载 ' + kind + ' · 自由空间局部验证')
        elif self.sync_bend_calibration_error:
            self.sync_bend_profile_label.setText('弯曲标定未加载，使用原始映射：' + self.sync_bend_calibration_error)
        self.sync_bend_profile_label.setObjectName('navNotice')
        controls.addWidget(self.sync_bend_profile_label)
        controls.addStretch()

        state_card = QtWidgets.QFrame()
        state_card.setObjectName('navCard')
        self.sync_state_card = state_card
        controls = QtWidgets.QVBoxLayout(state_card)
        controls.setContentsMargins(14, 11, 14, 11)
        controls.setSpacing(8)
        state_hdr = QtWidgets.QHBoxLayout()
        state_hdr.setSpacing(8)
        self.sync_state_title_lbl = QtWidgets.QLabel(tr('sync_state_card'))
        self.sync_state_title_lbl.setObjectName('navSectionTitle')
        state_card._title_label = self.sync_state_title_lbl
        state_hdr.addWidget(self.sync_state_title_lbl)
        state_hdr.addStretch(1)
        self.sync_status = QtWidgets.QLabel('同步关闭')
        self.sync_status.setObjectName('navBadge')
        self.sync_status.setMaximumHeight(26)
        state_hdr.addWidget(self.sync_status, 0, QtCore.Qt.AlignVCenter)
        controls.addLayout(state_hdr)
        self.sync_toggle = QtWidgets.QPushButton(tr('sync_start'))
        self.sync_toggle.setMinimumHeight(34)
        self.sync_toggle.setObjectName('navPrimary')
        self.sync_toggle.clicked.connect(self._toggle_real_sync)
        controls.addWidget(self.sync_toggle)
        self.sync_control_source = QtWidgets.QLabel('控制来源：等待仿真启动')
        self.sync_control_source.setObjectName('navMuted')
        controls.addWidget(self.sync_control_source)
        self.sync_preview_status = QtWidgets.QLabel('请先启动仿真并连接机器人')
        self.sync_preview_status.setWordWrap(True)
        self.sync_preview_status.setObjectName('navNotice')
        controls.addWidget(self.sync_preview_status)
        controls.addWidget(note)
        layout.addWidget(ResponsiveGrid([conn_card, state_card], 340, 2))

        visual_card, visual_layout = ui_card(tr('sync_visual_card'), tr('sync_visual_desc'))
        self.sync_visual_card = visual_card
        visual_body = QtWidgets.QWidget()
        visual_controls = QtWidgets.QVBoxLayout(visual_body)
        visual_controls.setContentsMargins(0, 0, 0, 0)
        visual_controls.setSpacing(10)
        self._setup_visual_imitation(visual_controls)
        self.sync_visual_disclosure = Disclosure(tr('sync_visual_expand'), visual_body)
        visual_layout.addWidget(self.sync_visual_disclosure)
        layout.addWidget(visual_card)

        # Keep profile update callbacks compatible; the explanatory card is removed.
        self.sync_profile_summary = QtWidgets.QLabel('标定：未加载', tab)
        self.sync_profile_summary.hide()
        self.sync_scope = QtWidgets.QLabel('', tab)
        self.sync_scope.hide()

        self.sync_advanced_toggle = QtWidgets.QToolButton()
        self.sync_advanced_toggle.setText(tr('sync_advanced'))
        self.sync_advanced_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.sync_advanced_toggle.setArrowType(QtCore.Qt.RightArrow)
        self.sync_advanced_toggle.setCheckable(True)
        layout.addWidget(self.sync_advanced_toggle)
        self.sync_advanced = QtWidgets.QTabWidget()
        self.sync_advanced.setVisible(False)
        def expand(checked):
            self.sync_advanced.setVisible(checked)
            self.sync_advanced_toggle.setArrowType(QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow)
        self.sync_advanced_toggle.toggled.connect(expand)
        layout.addWidget(self.sync_advanced)

        config = QtWidgets.QWidget()
        config_layout = QtWidgets.QVBoxLayout(config)
        config_buttons = []
        for label, handler in [('更换标定配置', self._load_sync_profile), ('查看校正矩阵', self._show_sync_mapping)]:
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(handler)
            config_buttons.append(button)
        config_layout.addWidget(ResponsiveGrid(config_buttons, 180, 2))
        self.sync_profile_status = QtWidgets.QLabel('未加载配置')
        self.sync_profile_status.setWordWrap(True)
        config_layout.addWidget(self.sync_profile_status)
        self.sync_pose_status = QtWidgets.QLabel('方位配准后可预览仿真末端的位置与朝向')
        self.sync_pose_status.setWordWrap(True)
        config_layout.addWidget(self.sync_pose_status)
        roles = QtWidgets.QLabel('NDI 10：末端；11：主动段运动测点，不是固定参考。相机配准用于图像对比，不替代电机标定。')
        roles.setWordWrap(True)
        config_layout.addWidget(roles)
        config_layout.addStretch()
        self.sync_advanced.addTab(config, '当前标定')

        diagnostics = QtWidgets.QWidget()
        diagnostics_layout = QtWidgets.QVBoxLayout(diagnostics)
        self.sync_values = QtWidgets.QTableWidget(7, 7)
        self.sync_values.setHorizontalHeaderLabels(['轴', '实测位置', '控制器目标', '仿真信号 mm', '实机目标', '最近下发', '跟随误差'])
        self.sync_values.verticalHeader().hide()
        self.sync_values.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.sync_values.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.sync_values.setMinimumHeight(250)
        diagnostics_layout.addWidget(self.sync_values)
        diagnostics_layout.addWidget(QtWidgets.QLabel('实机位置与目标为控制器原生单位；0–6 轴独立读取。'))
        export = QtWidgets.QPushButton('导出信号快照')
        export.clicked.connect(self._export_sync_snapshot)
        diagnostics_layout.addWidget(export)
        self.sync_advanced.addTab(diagnostics, '七轴诊断')

        calibration = QtWidgets.QWidget()
        calibration_layout = QtWidgets.QVBoxLayout(calibration)
        calibration_note = QtWidgets.QLabel('仅用于建立新标定：先采集同形态仿真—实机配对姿态，再拟合。以下限制用于新配置，不会修改正在使用的配置。')
        calibration_note.setWordWrap(True)
        calibration_layout.addWidget(calibration_note)
        self.sync_limits = QtWidgets.QTableWidget(7, 4)
        self.sync_limits.setHorizontalHeaderLabels(['最小位置', '最大位置', '目标变化上限 /s', '最大跟随误差'])
        self.sync_limits.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.sync_limits.setVerticalHeaderLabels([str(i) for i in range(7)])
        self.sync_limits.setMinimumHeight(250)
        calibration_layout.addWidget(self.sync_limits)
        sample_buttons = []
        for i, (label, handler) in enumerate([('记录配对姿态', self._capture_sync_pair),
                ('导入配对 CSV', self._import_sync_pairs), ('清空样本', self._clear_sync_pairs),
                ('导入方位点 CSV', self._register_sync_points), ('拟合并保存新配置', self._fit_sync_profile)]):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(handler)
            sample_buttons.append(button)
        calibration_layout.addWidget(ResponsiveGrid(sample_buttons, 200, 3))
        self.sync_sample_status = QtWidgets.QLabel('0 组配对姿态')
        calibration_layout.addWidget(self.sync_sample_status)
        self.sync_advanced.addTab(calibration, '新建标定')
        self._setup_visual_servo_settings(self.sync_advanced)
        finish_sync_workspace(tab, self)
        layout.addStretch()
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setWidget(tab)
        tabs.addTab(scroll, '实机同步')
        self.sync_page = scroll
        from bend_calibration_panel import BendCalibrationPanel
        self.bend_calibration_panel = BendCalibrationPanel(self)
        calibration_scroll = QtWidgets.QScrollArea()
        calibration_scroll.setWidgetResizable(True)
        calibration_scroll.setWidget(self.bend_calibration_panel)
        tabs.addTab(calibration_scroll, '弯曲校准')

        # Visible while the user operates a different control/navigation tab.
        strip = QtWidgets.QWidget()
        strip_layout = QtWidgets.QHBoxLayout(strip)
        strip_layout.setContentsMargins(4, 0, 4, 0)
        strip_layout.setSpacing(10)
        self.sim_time_status = QtWidgets.QLabel('SIM 00:00.0s')
        self.sim_time_status.setStyleSheet('font-family: Consolas; font-size: 12px; color: #8393A7;')
        strip_layout.addWidget(self.sim_time_status)
        self.sync_global_indicator = QtWidgets.QLabel()
        self.sync_global_indicator.setFixedSize(10, 10)
        strip_layout.addWidget(self.sync_global_indicator)
        self.sync_global_status = QtWidgets.QLabel('实机同步 · 未连接')
        self.sync_global_status.setStyleSheet('font-size: 13px; font-weight: 600; color: #4D5E73;')
        self.sync_global_status.setMinimumWidth(140)
        strip_layout.addWidget(self.sync_global_status)
        self.sync_global_stop = QtWidgets.QPushButton(tr('sync_global_stop'))
        self.sync_global_stop.setObjectName('dangerButton')
        self.sync_global_stop.setEnabled(False)
        self.sync_global_stop.clicked.connect(self._stop_real_sync)
        strip_layout.addWidget(self.sync_global_stop)
        self.statusBar().addPermanentWidget(strip)
        self.real_sync_action_error = None
        self.sync_ui_timer = QtCore.QTimer(self)
        self.sync_ui_timer.timeout.connect(self._refresh_real_sync)
        self.sync_ui_timer.start(100)
        default_profile = Path(__file__).resolve().parents[2]/'config/calibration/sim_real_local_profile.json'
        if default_profile.is_file():
            try:
                self._install_sync_profile(SyncProfile.load(default_profile), str(default_profile))
            except Exception as exc:
                self.sync_profile_status.setText(f'现场配置未加载：{exc}')
        self._refresh_real_sync()

    def _apply_sync_theme(self, theme: str):
        from sync_workspace_ui import build_sync_qss
        from workbench_style import get_ui_scale
        if hasattr(self, 'sync_workspace_root'):
            self.sync_workspace_root.setStyleSheet(build_sync_qss(theme, ui_scale=get_ui_scale()))
        if hasattr(self, 'sync_pipeline'):
            self.sync_pipeline.apply_language()

    def _apply_sync_scale(self, scale: float):
        from sync_workspace_ui import build_sync_qss
        from workbench_i18n import get_preferences
        s = max(0.90, min(1.60, float(scale)))
        if hasattr(self, 'sync_workspace_root'):
            self.sync_workspace_root.setStyleSheet(build_sync_qss(get_preferences().theme, ui_scale=s))
            for rg in self.sync_workspace_root.findChildren(ResponsiveGrid):
                rg.set_ui_scale(s)
        if hasattr(self, 'sync_pipeline') and hasattr(self.sync_pipeline, 'apply_scale'):
            self.sync_pipeline.apply_scale(s)
        if hasattr(self, 'sync_status'):
            self.sync_status.setMaximumHeight(max(24, int(round(28 * s))))
        if hasattr(self, 'sync_toggle'):
            self.sync_toggle.setMinimumHeight(max(32, int(round(36 * s))))
        for table in (getattr(self, 'sync_values', None), getattr(self, 'sync_limits', None)):
            if table is not None:
                table.verticalHeader().setDefaultSectionSize(max(30, int(round(34 * s))))
        if hasattr(self, 'sim_time_status'):
            self.sim_time_status.setStyleSheet(
                f'font-family: Consolas; font-size: {max(11, int(round(12 * s)))}px; color: #8393A7;'
            )
        if hasattr(self, 'sync_global_indicator'):
            dot_sz = max(10, int(round(10 * s)))
            if dot_sz % 2 == 1:
                dot_sz += 1
            self.sync_global_indicator.setFixedSize(dot_sz, dot_sz)
        if hasattr(self, 'sync_global_status'):
            self.sync_global_status.setStyleSheet(
                f'font-size: {max(12, int(round(13 * s)))}px; font-weight: 600; color: #4D5E73;'
            )
            self.sync_global_status.setMinimumWidth(max(135, int(round(145 * s))))

    def _apply_sync_language(self):
        from workbench_i18n import tr
        if hasattr(self, 'sync_title_lbl'):
            self.sync_title_lbl.setText(tr('sync_title'))
        if hasattr(self, 'sync_subtitle_lbl'):
            self.sync_subtitle_lbl.setText(tr('sync_subtitle'))
        if hasattr(self, 'sync_pipeline'):
            self.sync_pipeline.apply_language()
        if hasattr(self, 'sync_conn_card'):
            self.sync_conn_card._title_label.setText(tr('sync_conn_card'))
        if hasattr(self, 'sync_addr_lbl'):
            self.sync_addr_lbl.setText(tr('sync_ctrl_addr'))
        if hasattr(self, 'sync_disconnect'):
            self.sync_disconnect.setText(tr('sync_disconnect'))
        if hasattr(self, 'sync_state_card'):
            self.sync_state_card._title_label.setText(tr('sync_state_card'))
        if hasattr(self, 'sync_visual_card'):
            self.sync_visual_card._title_label.setText(tr('sync_visual_card'))
            if self.sync_visual_card._desc_label is not None:
                self.sync_visual_card._desc_label.setText(tr('sync_visual_desc'))
        if hasattr(self, 'sync_visual_disclosure'):
            self.sync_visual_disclosure.toggle.setText(tr('sync_visual_expand'))
        if hasattr(self, 'sync_advanced_toggle'):
            self.sync_advanced_toggle.setText(tr('sync_advanced'))
        if hasattr(self, 'sync_advanced'):
            for i, key in enumerate(('sync_tab_cal', 'sync_tab_diag', 'sync_tab_new')):
                if i < self.sync_advanced.count():
                    self.sync_advanced.setTabText(i, tr(key))
        if hasattr(self, 'sync_global_stop'):
            calibrating = bool(getattr(getattr(self, 'bend_calibration_panel', None), 'busy', False))
            self.sync_global_stop.setText(tr('sync_global_stop_bend') if calibrating else tr('sync_global_stop'))

    def _sync_error(self, exc):
        self.real_sync_action_error = str(exc)
        self.sync_preview_status.setText(str(exc))

    def _connect_real_sync(self):
        if getattr(getattr(self,'bend_calibration_panel',None),'busy',False):
            self._sync_error('弯曲标定正在占用设备，请先停止标定')
            return
        if self.real_sync_worker and self.real_sync_worker.is_alive():
            return
        # Import from the host only here; the math/test module needs no SDK.
        from trio_connection import create_mc_connection
        def factory(endpoint):
            return create_mc_connection(endpoint)
        self.real_sync_action_error = None
        self.real_sync_worker = VirtualJoystickWorker(factory, self.sync_endpoint.text().strip())
        self.real_sync_worker.set_bend_gain(self.sync_bend_gain.value()/100.)
        if self.sync_bend_calibration:
            self.real_sync_worker.set_bend_direction_gains(self.sync_bend_calibration['direction_gains'],
                self.sync_bend_calibration.get('calibrated_input_max'))
            self.real_sync_worker.set_bend_angular_gains(
                self.sync_bend_calibration.get('angular_gains', np.ones((2,8))))
        self.real_sync_worker.start()
        self._refresh_real_sync()

    def _change_sync_bend_gain(self, value):
        if isinstance(self.real_sync_worker, VirtualJoystickWorker):
            try:
                self.real_sync_worker.set_bend_gain(value/100.)
            except ValueError as exc:
                self._sync_error(exc)

    def _disconnect_real_sync(self):
        self._stop_real_sync('断开连接')
        self._close_visual_inputs()
        if self.real_sync_worker:
            self.real_sync_worker.close()
        self._refresh_real_sync()

    def _toggle_real_sync(self):
        if self.real_sync_enable_pending or (self.real_sync_worker and self.real_sync_worker.state().get('armed')):
            self._stop_real_sync()
        else:
            self._arm_real_sync()

    def _stop_real_sync(self, reason='同步已停止'):
        panel = getattr(self,'bend_calibration_panel',None)
        if panel is not None and panel.busy:
            panel.stop()
        self._stop_visual_follow()
        self.navigation_sync_stream = None
        self.real_sync_enable_pending = False
        panel = getattr(getattr(self, 'mujoco_simulator', None), 'physics_panel', None)
        if panel is not None:
            panel.sync_zeroing = False
        if getattr(self, 'real_sync_worker', None):
            self.real_sync_worker.disarm(reason if isinstance(reason, str) else '同步已停止')

    def _sync_source_name(self):
        if getattr(self,'visual_follower',None) is not None:
            return '内窥镜视觉伺服：对准后进给'
        if self.navigation_sync_stream is not None:
            return self.navigation_sync_stream.status
        if self.mujoco_simulator is None or not getattr(self, 'is_simulation_mode', False):
            return '等待仿真启动'
        panel = getattr(self.mujoco_simulator, 'physics_panel', None)
        if getattr(panel, 'auto_action', None) is not None:
            return '自动导航'
        return '手柄' if getattr(panel, 'input_mode', None) == 'gamepad' else '罗盘 / 手动控制'

    def _current_sync_command(self):
        simulator = self.mujoco_simulator
        getter = getattr(simulator, 'get_sync_axis_values', simulator.get_axis_values)
        return np.asarray(getter(), float)

    def _uses_virtual_joystick(self):
        return hasattr(self.mujoco_simulator, 'get_virtual_joystick')

    def _publish_navigation_joystick(self,worker,simulator):
        state=worker.state()
        if not state.get('armed') or state.get('zeroing'):
            self.navigation_sync_stream=None
            return False
        panel=getattr(simulator,'physics_panel',None)
        action=getattr(panel,'auto_action',None)
        stream=self.navigation_sync_stream
        running=getattr(self,'auto_nav_state','')=='running'
        paused=getattr(self,'auto_nav_state','')=='paused'
        run_id=getattr(self,'auto_nav_started_wall_s',None)
        if action is not None:
            feed=float(simulator.data.qpos[simulator.navigation_contact_guard.qpos_id])*1000.
            if stream is None or stream.run_id!=run_id:
                stream=NavigationJoystickStream(feed,state['measured'][6],
                    FEED_MM_PER_NATIVE*state['units'][6]/CALIBRATED_UNITS,run_id)
                self.navigation_sync_stream=stream
            stream.append(feed,simulator_joystick(simulator))
        elif stream is not None and not paused:
            if not running and getattr(self,'auto_nav_progress',0.)>=100.:
                stream.complete=True
            elif not running:
                frame=stream.last.copy(); frame[4]=0.
                worker.publish_navigation_joystick(frame,'自动导航已停止')
                self.navigation_sync_stream=None
                return True
        if stream is None:
            return False
        if stream.done and action is None and getattr(panel,'auto_hold_vectors',None) is None:
            self.navigation_sync_stream=None
            return False
        frame=stream.command(state['measured'][6],paused=paused)
        worker.publish_navigation_joystick(frame,stream.status,
            stream.real_baseline-stream.positions[-1]/stream.scale if stream.positions else stream.real_baseline)
        return True

    def _publish_real_sync(self):
        """Publish joystick input every UI step; fitted motors need a full frame."""
        if self.mujoco_simulator is None:
            self._stop_real_sync('仿真已关闭')
            return
        try:
            simulator = self.mujoco_simulator
            signature = (id(simulator), tuple(simulator.robot_translation_mm),
                         tuple(simulator.robot_rotation_rpy_deg))
            physics_time = float(simulator.data.time)
            if ((self.real_sync_sim_signature is not None and signature != self.real_sync_sim_signature)
                    or (self.real_sync_physics_time is not None and physics_time < self.real_sync_physics_time)):
                self._stop_real_sync('仿真初始位姿已变化，请重新确认配准')
            self.real_sync_sim_signature = signature
            self.real_sync_physics_time = physics_time
            self.real_sync_last_sim = self._current_sync_command()
            self.real_sync_last_sim_time = time.monotonic()
            self._observe_visual_teacher(simulator)
            if self.real_sync_worker:
                if self._uses_virtual_joystick() and isinstance(self.real_sync_worker, VirtualJoystickWorker):
                    if not self._publish_visual_follow(self.real_sync_worker):
                        if not self._publish_navigation_joystick(self.real_sync_worker,simulator):
                            self.real_sync_worker.publish_joystick(simulator_joystick(simulator))
                else:
                    self.real_sync_worker.publish(self.real_sync_last_sim)
        except Exception as exc:
            self._stop_real_sync(str(exc))

    def _update_sync_indicator(self, state=None, *, alive=False, coverage=None,
                               calibrating=False, detail=''):
        """Present worker state only; reuse the UI refresh tick for the activity pulse."""
        state = state or {}
        status = str(state.get('status', ''))
        error = getattr(self, 'real_sync_action_error', None)
        fault = error or any(state.get('axis_status', [])) or any(
            word in status for word in ('失败', '异常', '故障', '过期', '超时'))
        pulse = False
        if fault and not calibrating:
            kind, label, color = 'error', '同步异常', '#DC2626'
        elif calibrating:
            kind, label, color, pulse = 'calibrating', '弯曲标定中', '#D97706', True
        elif state.get('zeroing'):
            kind, label, color, pulse = 'zeroing', '电机回零中', '#D97706', True
        elif getattr(self, 'real_sync_enable_pending', False) or (alive and not state.get('connected')):
            kind, label, color, pulse = 'connecting', '连接中', '#D97706', True
        elif state.get('armed') and state.get('connected'):
            if coverage and (coverage.get('travel_limited') or coverage.get('extrapolated')):
                kind, label, color = 'limited', ('同步中 · 限幅' if coverage.get('travel_limited')
                                                else '同步中 · 未标定'), '#D97706'
            elif state.get('waiting_for_command'):
                kind, label, color = 'waiting', '已开启 · 等待操作', '#16A34A'
            else:
                kind, label, color, pulse = 'syncing', '同步中', '#16A34A', True
        elif state.get('connected'):
            kind, label, color = 'connected', '已连接 · 同步关闭', '#2563EB'
        else:
            kind, label, color = 'disconnected', '未连接', '#94A3B8'
        # A subtle 1.6 s pulse signals activity without flashing the entire footer.
        alpha = int(190 + 65 * np.cos(time.monotonic() * 2 * np.pi / 1.6)) if pulse else 255
        rgb = ', '.join(str(int(color[i:i+2], 16)) for i in (1, 3, 5))
        rad = max(5, self.sync_global_indicator.width() // 2)
        self.sync_global_indicator.setStyleSheet(
            f'background-color: rgba({rgb}, {alpha}); border-radius: {rad}px;')
        self.sync_global_indicator.setProperty('syncState', kind)
        self.sync_global_indicator.setAccessibleName('实机同步：' + label)
        from workbench_i18n import get_preferences
        en = get_preferences().language == 'en'
        en_map = {'未连接': 'Disconnected', '已连接': 'Connected', '同步中': 'Active',
                  '限幅/外推': 'Limited', '连接中': 'Connecting', '标定中': 'Calibrating',
                  '回零中': 'Homing', '故障': 'Fault'}
        prefix = 'Real Sync · ' if en else '实机同步 · '
        shown = en_map.get(label, label) if en else label
        self.sync_global_status.setText(prefix + shown)
        tooltip = detail or str(error or status or label)
        self.sync_global_indicator.setToolTip(tooltip)
        self.sync_global_status.setToolTip(tooltip)

    def _refresh_real_sync(self):
        from workbench_i18n import get_preferences, tr
        lang = get_preferences().language
        calibrating = bool(getattr(getattr(self,'bend_calibration_panel',None),'busy',False))
        if hasattr(self,'sync_page'):
            self.sync_page.setEnabled(not calibrating)
        if calibrating:
            self._update_sync_indicator(calibrating=True, detail='弯曲标定正在进行，可随时停止。')
            self.sync_global_stop.setEnabled(True)
            self.sync_global_stop.setText(tr('sync_global_stop_bend'))
            return
        self.sync_global_stop.setText(tr('sync_global_stop'))
        self._refresh_visual_imitation()
        worker = self.real_sync_worker
        state = worker.state() if worker else {}
        self.sync_bend_gain.setEnabled(not (state.get('armed') or self.real_sync_enable_pending))
        alive = bool(worker and worker.is_alive())
        armed = bool(state.get('armed'))
        connected = bool(state.get('connected'))
        feed_reference = state.get('feed_reference') if connected else None
        speed_widget = getattr(self, 'auto_param_widgets', {}).get('forward_speed')
        if speed_widget is not None:
            speed_widget.setReadOnly(False)
            fusion = getattr(getattr(self, 'mujoco_simulator', None), 'fixed_control_period', False)
            speed_widget.setToolTip('自动导航按弯道、接触和终点距离调整进给，停止时给定为零；物理步长固定 2 ms。'
                                   if fusion else '进给巡航目标随路径曲率和终点距离调整。')
        if self.real_sync_enable_pending:
            if connected:
                self.real_sync_enable_pending = False
                self._arm_real_sync()
                return
            if worker and not alive:
                self.real_sync_enable_pending = False
        panel = getattr(self.mujoco_simulator, 'physics_panel', None)
        if panel is not None:
            panel.sync_zeroing = bool(state.get('zeroing'))
        self.sync_endpoint.setEnabled(not alive)
        self.sync_connect.setEnabled(not alive)
        self.sync_connect.setText('已连接' if connected else ('连接中…' if alive else tr('sync_connect')))
        self.sync_disconnect.setEnabled(alive)
        self.sync_control_source.setText('当前控制：' + self._sync_source_name())
        reason = None
        coverage = None
        corrected = np.full(7, np.nan)
        if not getattr(self, 'is_simulation_mode', False) or self.mujoco_simulator is None:
            reason = '请先启动仿真'
        elif not connected:
            reason = '正在连接机器人…' if alive else '请连接机器人'
        elif self.real_sync_profile is None and not self._uses_virtual_joystick():
            reason = '请在“标定与诊断”中加载有效配置'
        preview_sim = self.real_sync_last_sim
        if self.mujoco_simulator is not None and hasattr(self.mujoco_simulator, 'get_axis_values'):
            try:
                preview_sim = self._current_sync_command()
                if preview_sim.shape != (7,) or not np.isfinite(preview_sim).all():
                    raise ValueError('仿真状态无效')
            except Exception as exc:
                preview_sim = None
                reason = reason or str(exc)
        if self._uses_virtual_joystick():
            self.sync_profile_summary.setText('控制规则：Copley_servo_1 原遥杆程序')
            self.sync_scope.setText('自动导航默认直接同步：导航电机向量转换为真机罗盘输入，弯曲按实机导轨进度跟随；相机与 NDI 不阻挡此通道。视觉纠偏可单独选用。')
            try:
                frame = simulator_joystick(self.mujoco_simulator)
                effective = worker.compensated_joystick(frame) if isinstance(worker, VirtualJoystickWorker) else frame
                corrected = np.r_[state.get('bend_gain', 1.) * motor_targets(effective, state.get('model_mode', True)), state.get('demand', [0.]*7)[6]]
                if armed and 'corrected_target' in state:
                    corrected = np.asarray(state['corrected_target'])
                    coverage = state.get('coverage')
            except ValueError as exc:
                reason = reason or str(exc)
        elif self.real_sync_profile is not None and preview_sim is not None:
            try:
                corrected, coverage = self.real_sync_profile.following_target(preview_sim)
            except ValueError as exc:
                reason = reason or ('不能同步：' + str(exc))
        status = state.get('status', '')
        self.sync_status.setText('实机跟随中' if armed else ('同步关闭 · 已连接' if connected else '同步关闭'))
        st_prop = 'parked' if armed else ('running' if connected else '')
        if self.sync_status.property('state') != st_prop:
            self.sync_status.setProperty('state', st_prop)
            self.sync_status.style().unpolish(self.sync_status)
            self.sync_status.style().polish(self.sync_status)
        detail = '正在跟随仿真，停止按钮可随时取消本模块运动。' if armed else (reason or '准备就绪，点击“开启同步”后实机将跟随仿真。')
        if self._uses_virtual_joystick():
            detail += '\n罗盘松手回中；右键切换保持。进给按住按钮运动，松开停止。'
            detail += '\n开启即让弯曲电机回零，实机导轨保留当前位置；无需预先恢复初始姿态。'
            if state.get('speed'):
                speed = state['speed'][:6]
                detail += f'\n连接时读取的弯曲速度：{min(speed):g}–{max(speed):g} 原生单位/秒。'
            if feed_reference is not None:
                detail += (f"\n实机导轨当前速度：{feed_reference['speed_mm_s']:.3f} mm/s"
                           f"（导轨 {feed_reference['speed_native_s']:g} 原生单位/秒，按已有进给标定换算）。")
                if speed_widget is not None:
                    detail += f'\n仿真导航进给目标为 {speed_widget.value():g} mm/s。'
            if 'model_mode' not in state:
                detail += '\n目标为普通模式预览；执行时读取控制器 VR(250) 的实际分支。'
        if armed and state.get('waiting_for_command'):
            self.sync_status.setText('同步已开启 · 等待操作')
            detail = '无需先产生仿真指令。操作罗盘、手柄或自动导航后，控制信号将并行发送给实机。\n' + detail
        if state.get('zeroing'):
            self.sync_status.setText('弯曲电机正在回零…')
            detail = '仿真已归零，实机 0–5 轴回零后自动同步；第 6 轴直线导轨保持当前位置。'
            if state.get('speed') and state.get('measured'):
                remaining = max(abs(p)/max(v,1e-9) for p,v in zip(state['measured'][:6],state['speed'][:6]))
                detail += f'\n按当前速度，剩余行程约需 {remaining:.1f} 秒（不含减速及停稳）。'
        if self.real_sync_enable_pending:
            self.sync_status.setText('正在连接并启动同步…')
            detail = '连接成功后自动执行两端回零并开启同步。'
        if coverage and (coverage['extrapolated'] or coverage['travel_limited']):
            note = ('行程限幅：达到控制器轴限位' if coverage['travel_limited'] and self._uses_virtual_joystick() else
                    '行程限幅：保留方向，执行比例 '+f"{coverage['applied_fraction']:.1%}" if coverage['travel_limited']
                    else '外推跟随：使用现有模型，当前输入未标定')
            detail += '\n' + note + '；实机形态可能与仿真不同。'
            if armed:
                self.sync_status.setText('跟随中 · '+('行程限幅' if coverage['travel_limited'] else '未标定外推'))
                self.sync_status.setStyleSheet('font-size: 20px; font-weight: 600; color: #986000;')
        if not armed and status:
            detail += '\n' + status
        if self.real_sync_action_error:
            detail += '\n' + self.real_sync_action_error
        self.sync_preview_status.setText(detail)
        self.sync_toggle.setText(tr('sync_stop') if armed or self.real_sync_enable_pending else tr('sync_start'))
        self.sync_toggle.setEnabled(armed or self._uses_virtual_joystick() or reason is None)
        active = bool(armed or self.real_sync_enable_pending)
        if self.sync_toggle.property('active') != active:
            self.sync_toggle.setProperty('active', active)
            self.sync_toggle.style().unpolish(self.sync_toggle)
            self.sync_toggle.style().polish(self.sync_toggle)
        self._update_sync_indicator(state, alive=alive, coverage=coverage,
                                    detail=self._sync_source_name() + '\n' + detail)
        self.sync_global_stop.setEnabled(armed or self.real_sync_enable_pending)
        if hasattr(self, 'sync_pipeline'):
            sim_on = bool(getattr(self, 'is_simulation_mode', False) and self.mujoco_simulator is not None)
            map_tag = (
                f"{len(self.sync_bend_calibration['angular_gains'][0])}向"
                if self.sync_bend_calibration and 'angular_gains' in self.sync_bend_calibration
                else ('补偿' if self.sync_bend_calibration else '默认')
            )
            self.sync_pipeline.update_state(sim_on, connected, armed, map_tag, self.sync_endpoint.text().strip())
        for axis in range(7):
            measured = state.get('measured', [float('nan')]*7)[axis]
            demand = state.get('demand', [float('nan')]*7)[axis]
            values = [axis, state.get('measured', [float('nan')]*7)[axis],
                      state.get('demand', [float('nan')]*7)[axis],
                      preview_sim[axis] if preview_sim is not None else float('nan'),
                      corrected[axis], state.get('target', [float('nan')]*7)[axis], demand-measured]
            for col, value in enumerate(values):
                display = str(axis) if col == 0 else (f'{value:.5f}' if np.isfinite(value) else '—')
                self.sync_values.setItem(axis, col, QtWidgets.QTableWidgetItem(display))
        if self.real_sync_profile and self.real_sync_profile.payload.get('registration') and self.mujoco_simulator is not None:
            local_pose_profile = self.real_sync_profile.payload['schema_version'] == 2
            if local_pose_profile:
                pose = self.mujoco_simulator._site_matrix(self.mujoco_simulator.keypoint_tip_site_id)
            else:
                pose = self.mujoco_simulator.get_tools_dict()[self.mujoco_simulator.PORT_SCOPE_1]
            position, rotation = self.real_sync_profile.pose_in_real_frame(pose[:3, 3], pose[:3, :3])
            column = 0 if local_pose_profile else 2
            self.sync_pose_status.setText(f'配准后的仿真末端（实机坐标 mm）：{np.round(position, 3)}；轴向：{np.round(rotation[:, column], 4)}')

    def _sync_real_axis_state(self):
        """No demand-as-measurement fallback for physical calibration."""
        worker = getattr(self, 'real_sync_worker', None)
        if not worker:
            return None
        state = worker.state()
        if not state.get('connected') or time.monotonic()-state['time'] > .25:
            return None
        return state

    def _capture_sync_pair(self):
        try:
            state = self._sync_real_axis_state()
            if state is None or self.real_sync_last_sim is None or time.monotonic()-self.real_sync_last_sim_time > .25:
                raise ValueError('需要同时有新鲜实机 MPOS 和仿真指令')
            if state.get('armed') or not all(state['idle']):
                raise ValueError('请关闭同步，在实机静止且两者形态匹配后采样')
            self.real_sync_pairs.append((self.real_sync_last_sim.copy(), np.asarray(state['measured']).copy()))
            self.sync_sample_status.setText(f'{len(self.real_sync_pairs)} 组配对姿态；采样不自动移动机器人')
        except Exception as exc:
            self._sync_error(exc)

    def _clear_sync_pairs(self):
        self.real_sync_pairs = []
        self.sync_sample_status.setText('0 组配对姿态')

    def _import_sync_pairs(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '导入同形态配对数据', '', 'CSV (*.csv)')
        if not path:
            return
        try:
            with open(path, encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            pairs = [(np.array([float(r[f'sim_{i}_mm']) for i in range(7)]),
                      np.array([float(r[f'real_{i}_native']) for i in range(7)])) for r in rows]
            if not pairs or not np.isfinite(np.asarray(pairs)).all():
                raise ValueError('配对 CSV 为空或含无效数据')
            self.real_sync_pairs = pairs
            self.sync_sample_status.setText(f'已导入 {len(pairs)} 组配对姿态')
        except Exception as exc:
            self._sync_error(exc)

    def _register_sync_points(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '三维对应点（mm）', '', 'CSV (*.csv)')
        if not path:
            return
        try:
            with open(path, encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            registration = register_points([[float(r[f'sim_{c}_mm']) for c in 'xyz'] for r in rows],
                                           [[float(r[f'real_{c}_mm']) for c in 'xyz'] for r in rows])
            self.real_sync_registration = registration
            self.sync_sample_status.setText(f"方位配准 RMS={registration['rms_mm']:.3f} mm；{len(self.real_sync_pairs)} 组电机样本")
        except Exception as exc:
            self._sync_error(exc)

    def _fit_sync_profile(self):
        try:
            state = self._sync_real_axis_state()
            if state is None:
                raise ValueError('请连接控制器，读取 UNITS 后保存配置')
            x = [p[0] for p in self.real_sync_pairs]
            y = [p[1] for p in self.real_sync_pairs]
            matrix, offset, report = fit_motor_map(x, y)
            limits = np.array([[float(self.sync_limits.item(row, col).text()) for col in range(4)] for row in range(7)])
            payload = {'schema_version': 1, 'endpoint': self.real_sync_worker.endpoint,
                       'simulation_model_sha256': self._sync_model_hash(),
                       'controller_units': state['units'], 'matrix_native_per_mm': matrix.tolist(),
                       'offset_native': offset.tolist(), 'fit': report,
                       'registration': self.real_sync_registration,
                       'lower_native': limits[:, 0].tolist(), 'upper_native': limits[:, 1].tolist(),
                       'max_rate_native_s': limits[:, 2].tolist(), 'max_tracking_error_native': limits[:, 3].tolist()}
            profile = SyncProfile(payload)
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '保存配准配置及原始配对样本', '', 'JSON (*.json)')
            if not path:
                return
            Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
            with Path(path).with_suffix('.pairs.csv').open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow([f'sim_{i}_mm' for i in range(7)]+[f'real_{i}_native' for i in range(7)])
                writer.writerows([list(a)+list(b) for a, b in self.real_sync_pairs])
            self._stop_real_sync('配置已更新，需重新启用')
            self._install_sync_profile(profile, path)
        except Exception as exc:
            self._sync_error(f'拟合/保存失败：{exc}。请填写七轴限制，并覆盖双段各方向和进给。')

    def _load_sync_profile(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '加载配准配置', '', 'JSON (*.json)')
        if not path:
            return
        try:
            profile = SyncProfile.load(path)
            self._install_sync_profile(profile, path)
        except Exception as exc:
            self._sync_error(exc)

    def _install_sync_profile(self, profile, source):
        self._stop_real_sync('配置已更换，需重新启用')
        self.real_sync_profile = profile
        self.real_sync_action_error = None
        self.real_sync_registration = profile.payload.get('registration')
        self.sync_profile_status.setText(f'已加载 {source}；{profile.validation_summary()}')
        self.sync_profile_summary.setText('当前标定：' + Path(source).name)
        self.sync_profile_summary.setToolTip(str(source))
        if profile.payload['schema_version'] == 2:
            lo, hi = profile.payload['fit']['feature_min'][4], profile.payload['fit']['feature_max'][4]
            self.sync_scope.setText(f'已标定：自由空间进给 {lo:g}–{hi:g} mm、微小弯曲。允许范围外和组合外推；外推部分没有精度保证，电机行程仍受限。')
        else:
            self.sync_scope.setText('已标定：当前配置的配对采样范围。范围外继续外推，达到电机行程边界时限幅；不代表形态精度已验证。')
        for row in range(7):
            for col, array in enumerate((profile.low, profile.high, profile.rate, profile.error)):
                self.sync_limits.setItem(row, col, QtWidgets.QTableWidgetItem(str(array[row])))

    def _show_sync_mapping(self):
        if self.real_sync_profile is None:
            self._sync_error('请先拟合或加载配对标定配置')
            return
        dialog = QtWidgets.QDialog(self)
        dialog.setWindowTitle('历史形态标定矩阵（虚拟遥杆不使用）' if self._uses_virtual_joystick() else '七轴校正：实机目标 = A × 仿真信号 + b')
        layout = QtWidgets.QVBoxLayout(dialog)
        table = QtWidgets.QTableWidget(7, 8)
        table.setHorizontalHeaderLabels([f'仿真 {i} mm' for i in range(7)]+['偏置 b'])
        table.setVerticalHeaderLabels([f'实机轴 {i}' for i in range(7)])
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        values = np.column_stack([self.real_sync_profile.matrix, self.real_sync_profile.offset])
        for row in range(7):
            for col in range(8):
                table.setItem(row, col, QtWidgets.QTableWidgetItem(f'{values[row, col]:.6g}'))
        layout.addWidget(table)
        layout.addWidget(QtWidgets.QLabel('矩阵表示轴序、方向、比例及耦合；偏置表示配对基准。0–6 轴全部独立输出。'))
        dialog.resize(1000, 350)
        dialog.exec_()

    def _export_sync_snapshot(self):
        try:
            if self._uses_virtual_joystick():
                path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '导出虚拟遥杆信号', '', 'JSON (*.json)')
                if path:
                    state = self.real_sync_worker.state() if self.real_sync_worker else {}
                    record = {'kind': 'virtual_joystick', 'input_xy_xy_feed': self.mujoco_simulator.get_virtual_joystick(),
                              'controller': state, 'reference': 'controller_reference/OPERATE_CONTROL.BAS',
                              'simulation_mm': self._current_sync_command().tolist()}
                    Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
                return
            profile = self.real_sync_profile
            signals = (self._current_sync_command()
                       if self.mujoco_simulator is not None else self.real_sync_last_sim)
            if profile is None or signals is None:
                raise ValueError('需要已加载的标定配置和仿真信号')
            corrected, coverage = profile.following_target(signals)
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '导出同步信号快照', '', 'JSON (*.json)')
            if not path:
                return
            state = self.real_sync_worker.state() if self.real_sync_worker else {}
            record = {'kind': 'sim_real_signal_snapshot', 'simulation_mm': signals.tolist(),
                      'coverage': coverage,
                      'corrected_target_native': corrected.tolist(), 'controller': state,
                      'controller_feedback_age_s': max(0., time.monotonic()-state['time']) if state.get('time') else None,
                      'calibration': profile.payload}
            Path(path).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
            self.sync_preview_status.setText(f'已导出 {path}；快照导出不发送指令')
        except Exception as exc:
            self._sync_error(exc)

    def _arm_real_sync(self):
        if getattr(getattr(self,'bend_calibration_panel',None),'busy',False):
            self._sync_error('弯曲标定正在占用设备，请先停止标定')
            return
        try:
            if not getattr(self, 'is_simulation_mode', False):
                raise ValueError('请先启用仿真')
            simulator = self.mujoco_simulator
            if getattr(simulator, 'hardware_sync_qualified', True) is False:
                raise ValueError('当前为独立物理进程验证版，实机同步尚未完成验证；请使用原入口连接实机')
            if self._uses_virtual_joystick():
                if self.real_sync_worker is None or not self.real_sync_worker.state().get('connected'):
                    self.real_sync_enable_pending = True
                    self._connect_real_sync()
                    return
                if getattr(self, 'auto_nav_state', None) == 'running':
                    self.pause_auto_navigation('同步启动回零')
                # Reset actuators/feed while preserving the registered assembly
                # placement. Do not reset translation/rotation calibration.
                simulator.set_robot_initial_pose(simulator.robot_translation_mm, simulator.robot_rotation_rpy_deg)
                panel = getattr(simulator, 'physics_panel', None)
                if panel is not None:
                    panel.sync_zeroing = True
                self.real_sync_worker.arm_joystick()
                initial = self._current_sync_command()
            else:
                initial = self._current_sync_command()
                self.real_sync_worker.arm(self.real_sync_profile, initial_sim=initial)
            self.real_sync_last_sim = initial.copy()
            self.real_sync_sim_signature = (id(simulator), tuple(simulator.robot_translation_mm),
                                            tuple(simulator.robot_rotation_rpy_deg))
            self.real_sync_physics_time = float(simulator.data.time)
            self.real_sync_action_error = None
            self._refresh_real_sync()
        except Exception as exc:
            self._sync_error(exc)

    def _sync_model_hash(self):
        if self.mujoco_simulator is None:
            raise ValueError('请先启动仿真')
        return hashlib.sha256(Path(self.mujoco_simulator.xml_path).read_bytes()).hexdigest()
