"""Simulation-only methods extracted from the dual-probe main window.

Method bodies are intentionally unchanged; runtime globals are bound by the
host UI module after its classes and constants have been defined.
"""

from __future__ import annotations

from PyQt5 import QtCore


def bind_runtime_globals(namespace):
    for name, value in namespace.items():
        if not name.startswith('__'):
            globals()[name] = value


class SimulationRuntimeMixin:
    def _add_simulation_reset_control(self, layout):
        from workbench_i18n import tr
        self.breathing_settings_panel = QtWidgets.QFrame()
        self.breathing_settings_panel.setObjectName("glassCard")
        self.breathing_settings_panel.setSizePolicy(
            QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum
        )
        details = QtWidgets.QVBoxLayout(self.breathing_settings_panel)
        details.setContentsMargins(14, 10, 14, 10)
        details.setSpacing(8)
        self.breathing_settings_panel.hide()

        top_row = QtWidgets.QHBoxLayout()
        top_row.setSpacing(10)
        self.breathing_toggle = QtWidgets.QCheckBox(tr("breath_enable"))
        self.breathing_toggle.setChecked(True)
        top_row.addWidget(self.breathing_toggle, 1)
        self.sim_reset_btn = QtWidgets.QPushButton(tr("sim_reset"))
        self.sim_reset_btn.setObjectName("chipButton")
        self.sim_reset_btn.setToolTip("停止当前导航，将仿真机器人的进给、弯曲和整体位姿恢复到初始状态。")
        self.sim_reset_btn.setEnabled(bool(getattr(self, 'is_simulation_mode', False)
                                          and getattr(self, 'mujoco_simulator', None) is not None))
        self.sim_reset_btn.clicked.connect(self.reset_simulation_environment)
        top_row.addWidget(self.sim_reset_btn)
        details.addLayout(top_row)

        if hasattr(self, 'breathing_settings_button'):
            self.breathing_settings_button.toggled.connect(self.breathing_settings_panel.setVisible)
            self.breathing_settings_button.toggled.connect(
                lambda checked: self.breathing_settings_button.setText(
                    ("▾ " + tr("collapse_params")) if checked else ("▸ " + tr("expand_params"))
                ))
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.breathing_clock_combo = QtWidgets.QComboBox()
        self.breathing_clock_combo.addItem('统一物理时钟（导航评测）', 'simulation')
        self.breathing_clock_combo.addItem('实时呼吸演示（仅观察）', 'wall')
        self.breathing_clock_combo.setMinimumWidth(0)
        self.breathing_clock_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.breathing_clock_combo.setMinimumContentsLength(12)
        self.breathing_clock_combo.currentIndexChanged.connect(self._apply_lung_breathing_settings)
        form.addRow('计时方式', self.breathing_clock_combo)
        self.breathing_widgets = {}
        for key, label, low, high, value, suffix in (
            ('rate_bpm', '呼吸频率', 2., 40., 15., ' 次/分'),
            ('amplitude_mm', '呼吸位移', 0., 15., 4., ' mm'),
            ('sway_deg', '摆动幅度', 0., 5., 1., ' °'),
        ):
            from navigation_workspace_ui import CommitSpinBox
            spin = CommitSpinBox()
            spin.setKeyboardTracking(False)
            spin.setRange(low, high)
            spin.setDecimals(1)
            spin.setSingleStep(.5)
            spin.setSuffix(suffix)
            spin.setValue(value)
            spin.setMinimumHeight(28)
            spin.valueChanged.connect(self._apply_lung_breathing_settings)
            self.breathing_widgets[key] = spin
            form.addRow(label, spin)
        details.addLayout(form)
        hint = QtWidgets.QLabel("导航时呼吸与机器人共用物理时钟；15 次/分对应 4 秒仿真时间。实时呼吸演示仅用于观察。")
        hint.setObjectName("parameterHint")
        hint.setWordWrap(True)
        details.addWidget(hint)
        self.sim_clock_status = QtWidgets.QLabel('仿真速度：等待运行')
        self.sim_clock_status.setObjectName("quietStatus")
        self.sim_clock_status.setWordWrap(True)
        details.addWidget(self.sim_clock_status)
        self.breathing_toggle.toggled.connect(self._apply_lung_breathing_settings)
        self._sync_lung_breathing_controls()
        layout.addWidget(self.breathing_settings_panel)

    def _sync_lung_breathing_controls(self):
        sim = getattr(self, 'mujoco_simulator', None)
        available = bool(getattr(self, 'is_simulation_mode', False) and sim is not None
                         and getattr(sim, 'lung_breathing', None) is not None
                         and sim.lung_breathing.available)
        self.breathing_toggle.setEnabled(available)
        self.breathing_settings_button.setEnabled(available)
        self.breathing_clock_combo.setEnabled(available and getattr(self, 'auto_nav_state', '') not in ('running', 'paused'))
        for spin in self.breathing_widgets.values():
            spin.setEnabled(available)
        if hasattr(self, 'instrument_top_bar'):
            self.instrument_top_bar.sync_breathing(self.breathing_toggle.isChecked(), available)
        if available:
            self._apply_lung_breathing_settings()

    def _apply_lung_breathing_settings(self, _value=None):
        sim = getattr(self, 'mujoco_simulator', None)
        if sim is None or not getattr(sim, 'lung_breathing', None):
            return
        navigation_active = getattr(self, 'auto_nav_state', '') in ('running', 'paused')
        mode = 'simulation' if navigation_active else self.breathing_clock_combo.currentData()
        sim.lung_breathing.set_time_mode(mode)
        if navigation_active:
            self.breathing_clock_combo.blockSignals(True)
            self.breathing_clock_combo.setCurrentIndex(0)
            self.breathing_clock_combo.blockSignals(False)
        self.breathing_clock_combo.setEnabled(not navigation_active and sim.lung_breathing.available)
        sim.lung_breathing.configure(enabled=self.breathing_toggle.isChecked(),
                                    **{k: w.value() for k, w in self.breathing_widgets.items()})
        sim.navigation_contact_guard.invalidate()

    def _refresh_simulation_clock_status(self):
        sim = getattr(self, 'mujoco_simulator', None)
        if sim is None or not hasattr(self, 'sim_clock_status'):
            return
        navigation_active = getattr(self, 'auto_nav_state', '') in ('running', 'paused')
        self.breathing_clock_combo.setEnabled(sim.lung_breathing.available and not navigation_active)
        desired = self.breathing_clock_combo.findData(sim.lung_breathing.time_mode)
        if desired != self.breathing_clock_combo.currentIndex():
            self.breathing_clock_combo.blockSignals(True)
            self.breathing_clock_combo.setCurrentIndex(desired)
            self.breathing_clock_combo.blockSignals(False)
        ratio = getattr(sim, 'realtime_factor', None)
        label = '统一物理时钟' if sim.lung_breathing.time_mode == 'simulation' else '实时呼吸演示 · 非同步评测'
        speed = '测量中' if ratio is None else f'{ratio:.2f}×（1 秒现实推进 {ratio:.2f} 秒仿真）'
        status_text = f'{label}\n仿真速度：{speed}'
        runtime_note = getattr(sim, 'runtime_status_text', '')
        if runtime_note:
            status_text += '\n' + runtime_note
        self.sim_clock_status.setText(status_text)

    def reset_simulation_environment(self):
        return self._reset_simulation_environment()

    def apply_simulation_initial_pose(self, translation_mm, rotation_rpy_deg):
        """Explicit pose edits use the same stop/reset flow as the Home button."""
        return self._reset_simulation_environment(translation_mm, rotation_rpy_deg)

    def _reset_simulation_environment(self, translation_mm=None, rotation_rpy_deg=None):
        sim = getattr(self, 'mujoco_simulator', None)
        if not getattr(self, 'is_simulation_mode', False) or sim is None:
            QMessageBox.information(self, "仿真复位", "请先启用 MuJoCo 仿真。")
            return
        try:
            # Do not publish the virtual Home jump as a physical robot command.
            if hasattr(self, '_stop_real_sync'):
                self._stop_real_sync('仿真复位，已停止同步')
            self.stop_auto_navigation('simulation_reset')
            self._close_navigation_completion_dialog()
            if translation_mm is None:
                state = sim.reset_robot_initial_pose()
            else:
                state = sim.set_robot_initial_pose(translation_mm, rotation_rpy_deg)
            sim.step_count = 0
            sim._last_presentation_at = 0.
            sim.presentation_due = True
            self.auto_nav_tracking_path = None
            self.auto_nav_target_index = self.auto_nav_passed_count = 0
            self.auto_nav_nearest_index = 0
            self.auto_nav_progress = self.auto_nav_path_distance = 0.
            self.auto_nav_started_wall_s = None
            self.auto_nav_elapsed_wall_s = 0.
            self.auto_nav_last_position = None
            self.auto_nav_frontier = None
            self.auto_nav_outlet_monitor = None
            self.auto_nav_failure = None
            self.has_reached_target = False
            self._auto_nav_completion_notified = False
            # Registration belongs to the lung/model frame and remains valid.
            camera = sim._camera_matrix()
            self.scope_pos, self.scope_dir = camera[:3, 3].copy(), camera[:3, :3].copy()
            if getattr(self, 'auto_simulation_mapping_ready', False):
                self.R, self.t = sim.get_lung_auto_registration(refresh=False)
            if np.asarray(self.R).shape == (3, 3) and np.asarray(self.t).size == 3:
                self.virtual_position, _ = self._map_navigation_feedback()
                self.virtual_position_raw = self.virtual_position.copy()
            if getattr(sim, 'robot_pose_window', None) is not None:
                sim.robot_pose_window.sync_from_simulator()
            self._refresh_auto_navigation_guides()
            self.refresh_automation_path_status()
            self.auto_nav_status_label.setText("状态: 仿真已复位，可选择下一个导航目标")
            sim.render_tip_camera()
            return state
        except Exception as exc:
            QMessageBox.critical(self, "仿真复位失败", str(exc))

    def _map_navigation_feedback(self):
        """Map physical navigation and optical poses without mixing origins.

        scope_pos remains the camera/tracked probe position for registration.
        In simulation, navigation uses the actual tip_center site under the
        same world-to-lung transform, including the current breathing pose.
        """
        rotation = np.asarray(self.R, dtype=float).reshape(3, 3)
        translation = np.asarray(self.t, dtype=float).reshape(3)
        camera_position = np.asarray(self.scope_pos, dtype=float).reshape(3)
        self.mapped_tip_camera_position = rotation @ camera_position + translation
        mapped_direction = (rotation @ self.scope_dir if self.scope_dir is not None else None)
        self.mapped_tip_camera_dir = (mapped_direction.copy() if mapped_direction is not None else None)
        if getattr(self, 'is_simulation_mode', False) and self.mujoco_simulator is not None:
            tip = self.mujoco_simulator._navigation_tip_matrix()
            position = rotation @ tip[:3, 3] + translation
            self.navigation_position_reference = 'tip_center'
        else:
            position = self.mapped_tip_camera_position.copy()
            self.navigation_position_reference = 'tracked_scope'
        return position, mapped_direction

    def _advance_navigation_without_render(self):
        """Update true tip feedback on control frames between display frames."""
        if (getattr(self,'auto_nav_state','') != 'running'
                or not getattr(self,'auto_simulation_mapping_ready',False)
                or getattr(self,'is_recording_trajectory',False)
                or getattr(self,'vla_recording',False)):
            return False
        sim=self.mujoco_simulator
        if not sim.control_frame_complete or sim.presentation_due:
            return False
        self.R,self.t=sim.get_lung_auto_registration(refresh=False)
        camera=sim._camera_matrix()
        self.scope_pos=camera[:3,3].copy()
        self.scope_dir=camera[:3,:3].copy()
        self.virtual_position, _ = self._map_navigation_feedback()
        self.virtual_position_raw = self.virtual_position.copy()
        self._automation_frame_update()
        return True

    def _start_initial_simulation(self):
        if hasattr(self, "sim_model_combo"):
            idx = self.sim_model_combo.findData(self.mujoco_xml_path)
            if idx >= 0:
                self.sim_model_combo.setCurrentIndex(idx)
        if hasattr(self, "sim_toggle_btn") and not self.sim_toggle_btn.isChecked():
            self.sim_toggle_btn.setChecked(True)

    def _populate_mujoco_models(self):
        from ct_reconstruction import list_generated_ct_models
        self.sim_model_combo.clear()
        candidate_items = []
        meshes_dir = os.path.join(PROJECT_ROOT, "meshes")
        if os.path.isdir(meshes_dir):
            for name in sorted(os.listdir(meshes_dir)):
                if name.lower().endswith(".xml"):
                    candidate_items.append((name, os.path.join(meshes_dir, name)))
        if not any(os.path.normcase(p) == os.path.normcase(DEFAULT_MUJOCO_XML) for _, p in candidate_items):
            if os.path.exists(DEFAULT_MUJOCO_XML):
                candidate_items.insert(0, (os.path.basename(DEFAULT_MUJOCO_XML), DEFAULT_MUJOCO_XML))
        for ct_m in list_generated_ct_models():
            xml_p = ct_m["mujoco_xml_path"]
            label = f"[CT] {ct_m.get('model_name', ct_m.get('model_id'))} ({ct_m.get('branch_count', '?')}分支)"
            candidate_items.append((label, xml_p))

        for label, path in candidate_items:
            self.sim_model_combo.addItem(label, path)

        target_xml = getattr(self, "mujoco_xml_path", None) or DEFAULT_MUJOCO_XML
        default_index = -1
        for i in range(self.sim_model_combo.count()):
            if os.path.normcase(str(self.sim_model_combo.itemData(i))) == os.path.normcase(str(target_xml)):
                default_index = i
                break
        if default_index < 0:
            default_index = self.sim_model_combo.findData(DEFAULT_MUJOCO_XML)
        if default_index >= 0:
            self.sim_model_combo.setCurrentIndex(default_index)

    def toggle_mujoco_simulation(self, checked):
        if getattr(self, 'auto_nav_state', None) in ('running', 'paused'):
            self.stop_auto_navigation('simulation_changed')
        self.auto_nav_outlet_monitor = None
        self.auto_nav_failure = None
        if hasattr(self, '_close_navigation_completion_dialog'):
            self._close_navigation_completion_dialog()
        if hasattr(self, '_stop_real_sync'):
            self._stop_real_sync('仿真环境切换，已停止同步')
        if checked:
            xml_path = self.sim_model_combo.currentData() or self.mujoco_xml_path or DEFAULT_MUJOCO_XML
            try:
                self.mujoco_simulator = MujocoDualScopeSimulator(xml_path, open_viewer=True)
                # Qt's Windows dispatcher already dispatches HighGUI's Win32
                # mouse/window messages. A second OpenCV pump can re-enter Qt
                # timers while a physical frame is being processed.
                self.mujoco_simulator._qt_dispatches_highgui = (
                    os.name == 'nt' and getattr(cv2, 'currentUIFramework', lambda: '')() == 'WIN32')
                self.mujoco_simulator.initial_pose_reset_callback = self.apply_simulation_initial_pose
                self.mujoco_xml_path = xml_path
                self.is_simulation_mode = True
                self.timer.setTimerType(Qt.PreciseTimer)
                self.timer.setInterval(getattr(self.mujoco_simulator, 'timer_interval_ms', 8))
                self._reset_simulation_calibration()
                self.mujoco_simulator.pick_callback = self.on_mujoco_em_point_picked
                self.sim_toggle_btn.setText("关闭 MuJoCo 仿真")
                self.sim_status_label.setText(f"当前数据源: MuJoCo ({os.path.basename(xml_path)})")
                self.ndi_connect_button.setEnabled(False)
                self.comComboBox.setEnabled(False)
                self.camera_combo.setEnabled(False)
                if hasattr(self, 'video_timer'):
                    self.video_timer.stop()
                if getattr(self, 'cap', None) is not None:
                    try:
                        self.cap.release()
                    except Exception:
                        pass
                    self.cap = None
                self.actual_view.setText("MuJoCo 仿真模式\ntip_camera 数据流已启用")
                self.sim_control_combo.setEnabled(True)
                self.gamepad_connect_btn.setEnabled(True)
                self.passive_joint_group.setEnabled(True)
                self._apply_passive_joint_parameters()
                self.on_sim_control_mode_changed(self.sim_control_combo.currentIndex())
                self._enable_automatic_simulation_mapping()
            except Exception as e:
                self.is_simulation_mode = False
                self.timer.setInterval(50)
                self.mujoco_simulator = None
                self.sim_toggle_btn.blockSignals(True)
                self.sim_toggle_btn.setChecked(False)
                self.sim_toggle_btn.blockSignals(False)
                self.sim_status_label.setText("当前数据源: 真实环境")
                self.sim_control_combo.setEnabled(False)
                self.gamepad_connect_btn.setEnabled(False)
                self.passive_joint_group.setEnabled(False)
                self.sim_control_status.setText("MuJoCo 启动失败")
                QMessageBox.critical(self, "MuJoCo 仿真启动失败", str(e))
        else:
            if self.mujoco_simulator is not None:
                self.mujoco_simulator.pick_callback = None
                try:
                    self.mujoco_simulator.close()
                except Exception:
                    pass
            self.mujoco_simulator = None
            self.is_simulation_mode = False
            self.timer.setInterval(50)
            self.sim_em_pick_active = False
            self.calibration_ready = False
            self.auto_simulation_mapping_ready = False
            self.sim_toggle_btn.setText("启用 MuJoCo 仿真")
            self.sim_status_label.setText("当前数据源: 真实环境")
            self.ndi_connect_button.setEnabled(True)
            self.comComboBox.setEnabled(True)
            self.camera_combo.setEnabled(True)
            self.sim_control_combo.setEnabled(False)
            self.gamepad_connect_btn.setEnabled(False)
            self.passive_joint_group.setEnabled(False)
            self.passive_joint_status.setText("启动 MuJoCo 后生效")
            self.sim_control_status.setText("启动 MuJoCo 后可选择控制方式")

        if hasattr(self, 'sim_reset_btn'):
            self.sim_reset_btn.setEnabled(self.is_simulation_mode and self.mujoco_simulator is not None)
        if hasattr(self, 'breathing_toggle'):
            self._sync_lung_breathing_controls()

    def on_passive_joint_parameters_changed(self, _value=None):
        stiffness_scale = self.passive_stiffness_slider.value() / 100.0
        effective_stiffness = 500.0 * stiffness_scale
        self.passive_stiffness_value.setText(
            f"等效刚度 {effective_stiffness:.1f} N·m/rad"
        )
        if hasattr(self, "_refresh_passive_summary"):
            self._refresh_passive_summary()
        self._apply_passive_joint_parameters()

    def _apply_passive_joint_parameters(self):
        if self.mujoco_simulator is None:
            return
        stiffness_scale = self.passive_stiffness_slider.value() / 100.0
        damping_scale = self.passive_damping_spin.value()
        try:
            values = self.mujoco_simulator.set_passive_joint_scales(
                stiffness_scale, damping_scale
            )
            self.passive_joint_status.setText(
                f"{values['joint_count']}关节 | "
                f"K={values['stiffness']:.1f} | D={values['damping']:.2f}"
            )
        except Exception as exc:
            self.passive_joint_status.setText(f"应用失败: {exc}")

    def reset_passive_joint_parameters(self):
        self.passive_stiffness_slider.setValue(100)
        self.passive_damping_spin.setValue(1.00)
        self.on_passive_joint_parameters_changed()

    def on_sim_control_mode_changed(self, index):
        mode = self.sim_control_combo.itemData(index)
        is_gamepad = mode == "gamepad"
        self.gamepad_connect_btn.setVisible(is_gamepad)
        if self.mujoco_simulator is None:
            return
        try:
            self.mujoco_simulator.set_control_mode(mode)
            if is_gamepad:
                connected = self.mujoco_simulator.connect_gamepad()
                self.sim_control_status.setText(
                    "手柄已连接：左/右摇杆控制两段，LT/RT 控制进给"
                    if connected else "未检测到手柄，请连接后点击“检测并连接手柄”"
                )
            else:
                self.sim_control_status.setText("Blender 内双罗盘控制已启用"
                    if getattr(self.mujoco_simulator.physics_panel, 'embedded_ui', False)
                    else "双罗盘 UI 控制窗口已打开")
        except Exception as e:
            self.sim_control_status.setText(f"控制模式切换失败: {e}")

    def connect_sim_gamepad(self):
        if self.mujoco_simulator is None:
            QMessageBox.information(self, "手柄控制", "请先启用 MuJoCo 仿真。")
            return
        connected = self.mujoco_simulator.connect_gamepad()
        if connected:
            self.sim_control_status.setText("手柄已连接：左/右摇杆控制两段，LT/RT 控制进给")
        else:
            self.sim_control_status.setText("未检测到 XInput 手柄")
            QMessageBox.warning(self, "手柄连接", "未检测到 XInput 手柄，请检查 USB 或蓝牙连接。")

    def update_simulated_camera_frame(self):
        frame = None
        if self.mujoco_simulator is not None:
            frame = self.mujoco_simulator.latest_tip_frame_bgr
        if frame is None or self._is_closing:
            return

        if self.actual_view.isVisible():
            label_size = (self.actual_view.width(), self.actual_view.height(),
                          self.actual_view.contentsRect().getRect(), self.actual_view.margin(),
                          round(float(self.actual_view.devicePixelRatioF()), 3))
            is_new_frame = getattr(self, '_last_sim_camera_display_frame', None) is not frame
            if is_new_frame or getattr(self, '_last_sim_camera_display_size', None) != label_size:
                show_camera_frame(self.actual_view, frame,
                                  (self.centroid_overlay, self.nav_overlay))
                self._last_sim_camera_display_frame = frame
                self._last_sim_camera_display_size = label_size
            if is_new_frame and hasattr(self, 'actual_scope_badge'):
                fh, fw = frame.shape[:2]
                self.actual_scope_badge.set_resolution(fw, fh)
                self.actual_scope_badge.record_frame()

        segmenting = self.seg_running and hasattr(self, 'seg_queue')
        if segmenting and (frame is not getattr(self, '_last_sim_segmentation_frame', None)
                           or not getattr(self, '_sim_segmentation_was_running', False)):
            try:
                if self.seg_queue.full():
                    try:
                        self.seg_queue.get_nowait()
                    except Exception:
                        pass
                self.seg_queue.put(frame, block=False)
                self._last_sim_segmentation_frame = frame
            except Exception:
                pass
        self._sim_segmentation_was_running = segmenting

    def _resolve_bronch_mesh_path(self):
        from ct_reconstruction import find_ct_model_manifest_for_xml
        ct_manifest = find_ct_model_manifest_for_xml(getattr(self, "mujoco_xml_path", None))
        if ct_manifest and os.path.isfile(ct_manifest.get("visual_stl_path", "")):
            return ct_manifest["visual_stl_path"]
        preferred = os.path.join(BASE_DIR, "支气管.stl")
        if os.path.exists(preferred):
            return preferred
        for name in os.listdir(BASE_DIR):
            lower_name = name.lower()
            if lower_name.endswith(".stl") and ("支气管" in name or "bronch" in lower_name):
                return os.path.join(BASE_DIR, name)
        raise FileNotFoundError(f"未找到支气管 STL 模型: {preferred}")

    def _reset_simulation_calibration(self, clear_model_points=False):
        self.calibration_ready = False
        self.calibration_rmse = None
        self.calibration_max_error = None
        self.calibration_residuals = []
        self.sim_em_points = []
        self.sim_em_pick_index = 0
        self.sim_em_pick_active = False
        self.sim_candidate_em_point = None
        self.auto_simulation_mapping_ready = False
        self.R = []
        self.t = []
        if clear_model_points:
            for grid in (getattr(self, "coord_labels", []), getattr(self, "coord_labels2", [])):
                for row in grid:
                    for label in row:
                        label.setText("—")
        if self.mujoco_simulator is not None:
            self.mujoco_simulator.enable_viewer_point_picking(False)

    def _enable_automatic_simulation_mapping(self):
        if not getattr(self, "is_simulation_mode", False) or self.mujoco_simulator is None:
            return False
        try:
            self.R, self.t = self.mujoco_simulator.get_lung_auto_registration()
            self.calibration_ready = True
            self.auto_simulation_mapping_ready = True
            self.ready_control = True
            self.sim_status_label.setText("MuJoCo 自动同步已启用，无需手工标定")
            print("MuJoCo 自动模型映射已启用")
            print("R:", self.R)
            print("t:", self.t)
            if len(getattr(self, "smoothpath", [])) > 0:
                self.mujoco_simulator.set_navigation_path_model_mm(self.smoothpath)
            return True
        except Exception as e:
            self.calibration_ready = False
            self.auto_simulation_mapping_ready = False
            self.ready_control = False
            QMessageBox.warning(self, "自动模型同步失败", str(e))
            return False

    def _write_em_point_to_labels(self, row_index, point):
        if not (0 <= row_index < len(self.coord_labels2)):
            return
        point = np.asarray(point, dtype=float)
        self.coord_labels2[row_index][0].setText(f"{point[0]:.2f}")
        self.coord_labels2[row_index][1].setText(f"{point[1]:.2f}")
        self.coord_labels2[row_index][2].setText(f"{point[2]:.2f}")

    def _confirm_simulated_em_point(self, row_index):
        if not self.sim_em_pick_active:
            return False
        if row_index != self.sim_em_pick_index:
            QMessageBox.information(
                self,
                "请按顺序记录",
                f"当前需要确认 E{self.sim_em_pick_index + 1}，请点击“记录标记点 {self.sim_em_pick_index + 1}”。",
            )
            return True
        if self.sim_candidate_em_point is None:
            QMessageBox.information(
                self,
                "尚未选择候选点",
                f"请先在 MuJoCo viewer 的肺部模型上点击候选 E{self.sim_em_pick_index + 1}。",
            )
            return True

        point = np.asarray(self.sim_candidate_em_point, dtype=float)
        self.sim_em_points.append(point.copy())
        self._write_em_point_to_labels(row_index, point)
        print(f"确认 MuJoCo 电磁点 E{row_index + 1}: {point}")
        self.sim_em_pick_index += 1
        self.sim_candidate_em_point = None

        if self.sim_em_pick_index < 3:
            self._prompt_next_mujoco_em_point()
        else:
            self.sim_em_pick_active = False
            if self.mujoco_simulator is not None:
                self.mujoco_simulator.enable_viewer_point_picking(False)
            if getattr(self, "mujoco_pick_window", None) is not None:
                self.mujoco_pick_window.hide()
            try:
                self.plotter.remove_actor("mujoco_pick_msg")
            except Exception:
                pass
            self.plotter.render()
            self.Kabsch_computer()
        return True

    def _start_simulated_em_calibration_sequence(self):
        if not getattr(self, "is_simulation_mode", False) or self.mujoco_simulator is None:
            return False
        if len(getattr(self, "picked_points", [])) != 3:
            QMessageBox.warning(self, "标定点不足", "请先在左侧 3D 肺模型中选择 M1/M2/M3。")
            return False
        self.sim_em_points = []
        self.sim_em_pick_index = 0
        self.sim_em_pick_active = True
        self.calibration_ready = False
        self.calibration_residuals = []
        self.mujoco_simulator.pick_callback = self.on_mujoco_em_point_picked
        return self.begin_mujoco_em_point_picking()

    def _prompt_next_mujoco_em_point(self):
        if not self.sim_em_pick_active or self.mujoco_simulator is None:
            return False
        if self.sim_em_pick_index >= 3:
            return False
        point_name = f"E{self.sim_em_pick_index + 1}"
        self.sim_status_label.setText(f"MuJoCo 标定采集中: 请点击 {point_name}")
        self.plotter.add_text(
            f"请在 MuJoCo viewer 肺部模型上点击候选 {point_name}，确认后点击右侧“记录标记点 {self.sim_em_pick_index + 1}”",
            position="upper_left",
            font_size=12,
            color="#0F172A",
            name="mujoco_pick_msg",
        )
        self.plotter.render()
        self.mujoco_simulator.enable_viewer_point_picking(True)
        return True

    def _record_ref_point(self, row_index):
        if getattr(self, "is_simulation_mode", False) and self.mujoco_simulator is not None:
            if self._confirm_simulated_em_point(row_index):
                return
        if self.ref_pos is None:
            QMessageBox.warning(self, "未检测到定位探头", "未检测到用于标定的电磁探头（Port 2）。")
            return
        if not (0 <= row_index < len(self.coord_labels2)):
            return
        self.coord_labels2[row_index][0].setText(f"{self.ref_pos[0]:.2f}")
        self.coord_labels2[row_index][1].setText(f"{self.ref_pos[1]:.2f}")
        self.coord_labels2[row_index][2].setText(f"{self.ref_pos[2]:.2f}")

    def begin_mujoco_em_point_picking(self):
        if not getattr(self, "is_simulation_mode", False) or self.mujoco_simulator is None:
            return False
        self.mujoco_simulator.pick_callback = self.on_mujoco_em_point_picked
        if self.mujoco_simulator.viewer is not None:
            self._prompt_next_mujoco_em_point()
            return True
        if not hasattr(self, "mujoco_pick_window") or self.mujoco_pick_window is None:
            self.mujoco_pick_window = MujocoLungPickWindow(self.mesh, self.on_mujoco_em_point_picked, self)
        self.mujoco_pick_window.show()
        self.mujoco_pick_window.raise_()
        self.mujoco_pick_window.activateWindow()
        return True

    def on_mujoco_em_point_picked(self, point, *args):
        if point is None:
            return
        point = np.asarray(point, dtype=float)
        if self.mujoco_simulator is not None:
            self.mujoco_simulator.set_clicked_em_position_mm(point, notify=False)
        self.ref_pos = point
        self.x_label.setText("Ref X: {:.2f}".format(point[0]))
        self.y_label.setText("Ref Y: {:.2f}".format(point[1]))
        self.z_label.setText("Ref Z: {:.2f}".format(point[2]))

        if self.sim_em_pick_active:
            if self.sim_em_pick_index >= 3:
                return
            self.sim_candidate_em_point = point.copy()
            point_name = f"E{self.sim_em_pick_index + 1}"
            print(f"更新 MuJoCo 候选电磁点 {point_name}: {point}")
            self.sim_status_label.setText(
                f"MuJoCo 候选 {point_name}: X={point[0]:.2f}, Y={point[1]:.2f}, Z={point[2]:.2f}"
            )
            self.plotter.add_text(
                f"候选 {point_name}: X={point[0]:.2f}, Y={point[1]:.2f}, Z={point[2]:.2f}\n确认请点击右侧“记录标记点 {self.sim_em_pick_index + 1}”",
                position="upper_left",
                font_size=12,
                color="#0F172A",
                name="mujoco_pick_msg",
            )
            self.plotter.render()
            return

        self.plotter.add_text(
            "已更新 MuJoCo 虚拟电磁点，可点击记录标记点",
            position="upper_left",
            font_size=12,
            color="green",
            name="mujoco_pick_msg",
        )
        self.plotter.render()

    def _resolve_centerline_iges_path(self):
        from ct_reconstruction import find_ct_model_manifest_for_xml
        ct_manifest = find_ct_model_manifest_for_xml(getattr(self, "mujoco_xml_path", None))
        if ct_manifest and os.path.isfile(ct_manifest.get("centerline_igs_path", "")):
            return ct_manifest["centerline_igs_path"]
        candidates = [
            os.path.join(BASE_DIR, "老模型中心线.igs"),
            os.path.join(PROJECT_ROOT, "老模型中心线.igs"),
            os.path.join(os.getcwd(), "老模型中心线.igs"),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return path
        for directory in (BASE_DIR, PROJECT_ROOT):
            if not os.path.isdir(directory):
                continue
            for name in os.listdir(directory):
                if name.lower().endswith((".igs", ".iges")):
                    return os.path.join(directory, name)
        raise FileNotFoundError("未找到中心线 IGES 文件，请确认 window/老模型中心线.igs 存在。")

    def _resolve_trachea_start_point(self):
        from ct_reconstruction import find_ct_model_manifest_for_xml
        ct_manifest = find_ct_model_manifest_for_xml(getattr(self, "mujoco_xml_path", None))
        if ct_manifest and isinstance(ct_manifest.get("trachea_root_mm"), list) and len(ct_manifest["trachea_root_mm"]) == 3:
            return [float(v) for v in ct_manifest["trachea_root_mm"]]
        return [9.1551647, -94.828995, 43.316994]

    def activate_airway_model_package(self, mujoco_xml_path: str, *, restart_simulation: bool = True):
        """Hot-switch the active 3D airway mesh, centerline IGES, planner & MuJoCo/Blender simulation."""
        xml_abs = os.path.abspath(mujoco_xml_path)
        if not os.path.isfile(xml_abs):
            raise FileNotFoundError(f"仿真模型 XML 不存在: {xml_abs}")

        if getattr(self, "auto_nav_state", None) in ("running", "paused"):
            self.stop_auto_navigation("model_changed")
        was_sim_running = bool(getattr(self, "is_simulation_mode", False) and self.mujoco_simulator is not None)
        if was_sim_running and hasattr(self, "sim_toggle_btn"):
            self.sim_toggle_btn.setChecked(False)

        self.mujoco_xml_path = xml_abs
        self._populate_mujoco_models()

        # Clear previous planned route, auto-navigation guide trajectories & endpoint actors
        self.smoothpath = []
        self.all_points = []
        self.auto_nav_original_path = None
        self.auto_nav_safe_path = None
        self.auto_nav_feedback_path = None
        self.auto_nav_tracking_path = None
        self.auto_nav_target_index = 0
        self.auto_nav_passed_count = 0
        self._safe_branch_planner_key = None
        if hasattr(self, "safe_branch_planner"):
            delattr(self, "safe_branch_planner")
        for attr in ("path_actor", "endpoint_actor", "auto_remaining_path_actor", "auto_target_actor"):
            actor = getattr(self, attr, None)
            if actor is not None:
                try:
                    self.plotter.remove_actor(actor)
                except Exception:
                    pass
                setattr(self, attr, None)
        if hasattr(self, "virtual_view") and self.virtual_view is not None:
            for vattr in ("path_actor_virtual", "auto_remaining_path_actor_virtual", "auto_target_actor_virtual"):
                vactor = getattr(self, vattr, None)
                if vactor is not None:
                    try:
                        self.virtual_view.remove_actor(vactor)
                    except Exception:
                        pass
                    setattr(self, vattr, None)
        for actor in getattr(self, "picked_point_actors", []) or []:
            try:
                self.plotter.remove_actor(actor)
            except Exception:
                pass
        self.picked_point_actors = []

        # Reload 3D anatomy mesh in left PyVista viewport and virtual endoscope viewport
        bronch_mesh_path = self._resolve_bronch_mesh_path()
        self.mesh = pv.read(bronch_mesh_path)
        if getattr(self, "lung_overview_actor", None) is not None:
            try:
                self.plotter.remove_actor(self.lung_overview_actor)
            except Exception:
                pass
        from mujoco_desktop_system.rendering_v2.profiles import add_lung_overview
        self.lung_overview_actor = add_lung_overview(self.plotter, self.mesh)
        self.plotter.reset_camera()
        self.plotter.render()

        if hasattr(self, "virtual_view") and self.virtual_view is not None:
            if getattr(self, "virt_lung_actor", None) is not None:
                try:
                    self.virtual_view.remove_actor(self.virt_lung_actor)
                except Exception:
                    pass
            from mujoco_desktop_system.rendering_v2.vtk_mucosa import add_endoscope_lung
            self.virt_lung_actor = add_endoscope_lung(self.virtual_view, self.mesh)
            self.virtual_view.render()

        # Reload centerline classifier & default distal target endpoint
        from bronchial_anatomy import BronchialAnatomyClassifier
        from ct_reconstruction import find_ct_model_manifest_for_xml
        try:
            iges_file = self._resolve_centerline_iges_path()
        except Exception:
            iges_file = None
        self._anatomy_classifier = BronchialAnatomyClassifier(iges_file)
        ct_manifest = find_ct_model_manifest_for_xml(xml_abs)
        if ct_manifest and ct_manifest.get("sample_terminals_mm"):
            self.endpoint = list(ct_manifest["sample_terminals_mm"][0])
        else:
            self.endpoint = [50.776901, 144.23911, 39.526905]

        if hasattr(self, "refresh_automation_path_status"):
            self.refresh_automation_path_status()

        # Restart or launch MuJoCo + Blender simulation on the newly selected model
        if restart_simulation and (was_sim_running or getattr(self, "initial_environment", "real") == "simulation"):
            if hasattr(self, "sim_toggle_btn"):
                self.sim_toggle_btn.setChecked(True)

        model_title = ct_manifest.get("model_name") if ct_manifest else os.path.basename(xml_abs)
        if hasattr(self, "workbench_status_msg"):
            self.workbench_status_msg.setText(
                f"当前三维气道模型已切换：{model_title} · 可右键选择导航终点并生成规划路径"
            )

    def _resolve_segmentation_weights_path(self):
        weights_name = "1205weights_49.pth"
        candidates = [
            os.path.join(
                PROJECT_ROOT,
                "models",
                "legacy_unet",
                weights_name,
            ),
        ]
        for path in candidates:
            if os.path.isfile(path):
                return os.path.abspath(path)
        raise FileNotFoundError(
            f"未找到分割模型权重 {weights_name}，请确认 models/legacy_unet 目录完整。"
        )

    def _reset_segmentation_ui(self):
        from workbench_i18n import tr
        self.seg_running = False
        self.seg_button.blockSignals(True)
        self.seg_button.setChecked(False)
        self.seg_button.setObjectName("")
        self.seg_button.style().unpolish(self.seg_button)
        self.seg_button.style().polish(self.seg_button)
        self.seg_button.setText("● " + tr("seg_start"))
        self.seg_button.blockSignals(False)

    @QtCore.pyqtSlot(str)
    def _on_segmentation_error(self, message):
        self._reset_segmentation_ui()
        QMessageBox.critical(self, "分割模型加载失败", message)

    @QtCore.pyqtSlot()
    def _on_segmentation_thread_finished(self):
        self._reset_segmentation_ui()
        self.seg_worker = None
        self.seg_thread = None
