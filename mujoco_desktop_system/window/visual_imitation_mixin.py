"""Attach visual imitation to the sync tab without changing navigation code."""
import json
import time
from datetime import datetime
from pathlib import Path
from collections import deque

import cv2
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtMultimedia import QCameraInfo

from endoscope_camera import EndoscopeCamera
from endoscope_segmentation import EndoscopeSegmenter
from path_visual_servo import DirectionCalibration,PathVisualServoFollower,match_path_target
from real_feed_speed import FEED_MM_PER_NATIVE, CALIBRATED_UNITS
from visual_route_imitation import RouteFrame, VisualRoute, VisualRouteFollower
from navigation_workspace_ui import ResponsiveGrid


class VisualImitationMixin:
    def _setup_visual_imitation(self,layout):
        self.visual_route = VisualRoute()
        self.visual_follower = None
        self.visual_follow_paused = False
        self.visual_hold_after_stop = False
        self.endoscope_camera = None
        self.endoscope_segmenter = None
        self.visual_axis_history = deque(maxlen=500)
        self.visual_calibrating = False
        self.visual_calibration_sequence = None
        self.visual_calibration_target = None
        self.visual_direction = DirectionCalibration()
        self.visual_direction_path = Path(__file__).resolve().parents[2]/'config/calibration/real_direction.json'
        self.visual_direction_message = '未学习实机转向；在手动模式采集轴 3/4/5 与内窥镜中点变化'
        if self.visual_direction_path.exists():
            try:
                self.visual_direction=DirectionCalibration.load(self.visual_direction_path)
                self.visual_direction_message='已载入实机转向；只适用于采集时的镜头安装与局部弯曲状态'
            except Exception as exc:
                self.visual_direction_message=str(exc)
        self.visual_ndi = None
        self.visual_teacher_run = None
        self.visual_teacher_image = None
        self.visual_teacher_running = False
        self.visual_last_preview = None
        self.visual_registration_path = None
        self.visual_follow_enabled = QtWidgets.QCheckBox('启用内窥镜视觉纠偏')
        self.visual_follow_enabled.setToolTip('可选功能，需要现场转向标定。')
        self.visual_follow_enabled.setChecked(False)
        self.visual_follow_enabled.toggled.connect(lambda _:self._stop_visual_follow())
        layout.addWidget(self.visual_follow_enabled)
        self.endoscope_devices = QtWidgets.QComboBox()
        self.endoscope_devices.setMinimumWidth(0)
        self.endoscope_devices.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        layout.addWidget(self.endoscope_devices)
        refresh = QtWidgets.QPushButton('刷新相机')
        refresh.clicked.connect(self._refresh_endoscope_devices)
        self.endoscope_connect = QtWidgets.QPushButton('打开内窥镜')
        self.endoscope_connect.clicked.connect(self._toggle_endoscope)
        layout.addWidget(ResponsiveGrid([refresh, self.endoscope_connect], 170, 2))
        self._setup_visual_previews(layout)

    def _setup_visual_servo_settings(self,tabs):
        page=QtWidgets.QWidget(); form=QtWidgets.QFormLayout(page)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapAllRows)
        self.visual_servo_center=QtWidgets.QDoubleSpinBox(); self.visual_servo_center.setRange(1.,100.); self.visual_servo_center.setValue(5.)
        self.visual_servo_adjust=QtWidgets.QDoubleSpinBox(); self.visual_servo_adjust.setRange(2.,200.); self.visual_servo_adjust.setValue(10.)
        self.visual_servo_step=QtWidgets.QDoubleSpinBox(); self.visual_servo_step.setRange(.001,10.); self.visual_servo_step.setDecimals(3); self.visual_servo_step.setValue(10.)
        form.addRow('对准后进给 ≤（px）',self.visual_servo_center)
        form.addRow('重新调向 >（px）',self.visual_servo_adjust)
        form.addRow('单次最大轴位移（原生单位）',self.visual_servo_step)
        self.visual_calibration_button=QtWidgets.QPushButton('采集实机转向'); self.visual_calibration_button.setCheckable(True)
        self.visual_calibration_button.toggled.connect(self._toggle_visual_calibration)
        form.addRow(self.visual_calibration_button)
        self.visual_calibration_status=QtWidgets.QLabel(self.visual_direction_message); self.visual_calibration_status.setWordWrap(True)
        form.addRow(self.visual_calibration_status)
        form.addRow(QtWidgets.QLabel('沿用参考程序：U-Net 0.05 阈值、分支匹配、三轴联动调向、对准后轴 6 负向前进。'))
        tabs.addTab(page,'视觉伺服')

    def _toggle_visual_calibration(self,enabled):
        if enabled:
            worker=getattr(self,'real_sync_worker',None); state=worker.state() if worker else {}
            if (getattr(self,'auto_nav_state','')=='running' or not state.get('connected')
                    or self.endoscope_camera is None):
                self.visual_calibration_button.blockSignals(True); self.visual_calibration_button.setChecked(False); self.visual_calibration_button.blockSignals(False)
                self.visual_calibration_status.setText('连接实机并打开内窥镜后，在罗盘/手柄手动控制时采集转向')
                return
            self._stop_visual_follow()
            self.visual_hold_after_stop=False  # Explicitly return to manual input for collection.
            self.visual_direction=DirectionCalibration()
            self.visual_direction.camera=self.endoscope_devices.currentText()
            worker=getattr(self,'real_sync_worker',None); state=worker.state() if worker else {}
            self.visual_direction.units=state.get('units')
            self.visual_calibration_sequence=None; self.visual_calibration_target=None
            self.visual_calibrating=True
            self.visual_calibration_button.setText('完成转向学习')
            self.visual_calibration_status.setText('用远端罗盘向两个方向转动；采集真实轴 3/4/5 与分割中点，保持进给停止')
        else:
            self.visual_calibrating=False; self.visual_calibration_button.setText('采集实机转向')
            try:
                residual=self.visual_direction.fit(); self.visual_direction.save(self.visual_direction_path)
                self.visual_calibration_status.setText(f'实机转向已保存：{len(self.visual_direction.samples)} 组，拟合相对残差 {residual:.2f}')
            except Exception as exc:
                self.visual_calibration_status.setText(str(exc))

    def _observe_visual_calibration(self,state):
        stamp=state.get('time'); axes=state.get('measured')
        if stamp is not None and axes is not None:
            if not self.visual_axis_history or stamp!=self.visual_axis_history[-1][0]:
                self.visual_axis_history.append((stamp,np.asarray(axes,float).copy()))
        segmenter=self.endoscope_segmenter
        observation=segmenter.latest if segmenter is not None and not segmenter.error else None
        if not self.visual_calibrating or observation is None or not self.visual_axis_history:
            return
        if observation.sequence==self.visual_calibration_sequence:
            return
        self.visual_calibration_sequence=observation.sequence
        stamp,axes=min(self.visual_axis_history,key=lambda item:abs(item[0]-observation.captured_at))
        hint=self.visual_calibration_target if self.visual_calibration_target is not None else [.5,.5]
        index=match_path_target(observation.centers,hint)
        if index is None or abs(stamp-observation.captured_at)>.15 or time.monotonic()-observation.captured_at>.3:
            self.visual_direction.previous=None
            return
        self.visual_calibration_target=observation.centers[index].copy()
        self.visual_direction.observe(observation.sequence,observation.captured_at,self.visual_calibration_target,axes)
        self.visual_calibration_status.setText(f'已采集 {len(self.visual_direction.samples)} 组真实转向样本')

    def _setup_visual_previews(self,layout):
        self._refresh_endoscope_devices()
        self.visual_teacher_preview = QtWidgets.QLabel('仿真视觉关键帧')
        self.visual_real_preview = QtWidgets.QLabel('真实内窥镜')
        for label in (self.visual_teacher_preview,self.visual_real_preview):
            label.setAlignment(QtCore.Qt.AlignCenter)
            label.setMinimumSize(160,120)
            label.setMaximumHeight(180)
        layout.addWidget(ResponsiveGrid([self.visual_teacher_preview, self.visual_real_preview], 210, 2))
        self.visual_route_status = QtWidgets.QLabel('默认直接同步自动导航罗盘信号；需要视觉纠偏时再勾选上方选项。')
        self.visual_route_status.setWordWrap(True)
        layout.addWidget(self.visual_route_status)
        buttons = []
        for title,callback in (('跟随已学路线',self._start_visual_follow),('停止视觉跟随',self._stop_visual_follow),
                               ('保存路线',self._save_visual_route),('载入路线',self._load_visual_route)):
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(lambda _checked=False,callback=callback:callback())
            buttons.append(button)
        layout.addWidget(ResponsiveGrid(buttons, 170, 4))

    def _refresh_endoscope_devices(self):
        if self.endoscope_camera is not None:
            return
        previous = self.endoscope_devices.currentText()
        self.endoscope_devices.clear()
        selected = -1
        for index,camera in enumerate(QCameraInfo.availableCameras()):
            name = camera.description()
            self.endoscope_devices.addItem(f'{index}: {name}',index)
            if name == 'HD WebCam' or previous == f'{index}: {name}':
                selected = index
        self.endoscope_devices.setCurrentIndex(selected)

    def _toggle_endoscope(self):
        if self.endoscope_camera is not None:
            self._stop_visual_follow()
            if self.endoscope_segmenter is not None:
                self.endoscope_segmenter.close(); self.endoscope_segmenter=None
            self.endoscope_camera.close()
            self.endoscope_camera = None
            self.endoscope_connect.setText('打开内窥镜')
            self.endoscope_devices.setEnabled(True)
            return
        index = self.endoscope_devices.currentData()
        if index is None:
            self.visual_route_status.setText('请选择内窥镜设备后打开')
            return
        self.endoscope_camera = EndoscopeCamera(index)
        self.endoscope_camera.start()
        self.endoscope_segmenter=EndoscopeSegmenter(self.endoscope_camera)
        self.endoscope_segmenter.start()
        self.endoscope_connect.setText('关闭内窥镜')
        self.endoscope_devices.setEnabled(False)
        if self.visual_follower is not None:
            self._ensure_visual_ndi()

    def _observe_visual_teacher(self,simulator):
        if not self.visual_follow_enabled.isChecked():
            return
        running = getattr(self,'auto_nav_state','') == 'running'
        run = getattr(self,'auto_nav_started_wall_s',None)
        if running and run != self.visual_teacher_run:
            self._stop_visual_follow(paused=False)
            self.visual_route = VisualRoute()
            getter=getattr(self,'_get_auto_navigation_path',None)
            if callable(getter) and hasattr(simulator,'get_lung_auto_registration'):
                path=np.asarray(getter(),float)
                original=np.asarray(getattr(self,'auto_nav_original_path',path),float)
                if path.ndim==2 and path.shape[1]==3 and len(path) and original.ndim==2 and len(original):
                    rotation,translation=simulator.get_lung_auto_registration(refresh=False)
                    self.visual_route.path_sim_mm=(path-np.asarray(translation).reshape(3))@np.asarray(rotation)
                    self.visual_route.goal_sim_mm=np.asarray(rotation).T@(original[-1]-np.asarray(translation).reshape(3))
                    parameters=getattr(self,'_auto_param',None)
                    if callable(parameters):
                        self.visual_route.goal_tolerance_mm=float(parameters('point_threshold'))
            self.visual_teacher_run = run
            self.visual_teacher_image = None
        image = getattr(simulator,'latest_tip_frame_bgr',None)
        finished = self.visual_teacher_running and not running and getattr(self,'auto_nav_progress',0.)>=100.
        if (running or finished) and image is not None and (image is not self.visual_teacher_image or finished):
            self.visual_teacher_image = image
            action = getattr(self,'auto_nav_action',None) or {}
            local = np.asarray(action.get('target_local_mm',[]),float)
            pose=simulator._camera_matrix()
            guidance=np.asarray(action.get('guidance_target_model_mm',[]),float)
            if (guidance.shape==(3,) and np.isfinite(guidance).all()
                    and hasattr(simulator,'get_lung_auto_registration')):
                # Observe the teacher's forward guidance point. A waypoint it
                # just passed may be behind the lens and is not a visual target.
                rotation,translation=simulator.get_lung_auto_registration(refresh=False)
                target_sim=np.asarray(rotation).T@(guidance-np.asarray(translation).reshape(3))
                local=pose[:3,:3].T@(target_sim-pose[:3,3])
            # Read the teacher's existing visual target direction as annotation;
            # it can never substitute for a detected feature in the real image.
            fovy = float(simulator.model.cam_fovy[simulator.tip_camera_id])
            focal = .5/np.tan(np.radians(fovy)/2)
            hint = np.array([.5,.5])
            annotated = bool(local.shape==(3,) and np.isfinite(local).all() and local[2]>0)
            target_index = int(action.get('target_index',-1))
            if annotated:
                # _camera_matrix exposes renderer R @ diag(-1,1,-1): its +X
                # is image-left and +Y is image-up. Pixels grow right/down.
                hint -= local[:2]/local[2]*focal
                self.visual_route.backfill_initial_projection(pose[:3,3]+pose[:3,:3]@local,target_index)
            elif finished and self.visual_route.frames:
                # stop_auto_navigation clears its action. Keep the last observed
                # annotation, rather than inventing a new centered target.
                previous = self.visual_route.frames[-1]
                hint,annotated,target_index = previous.hint.copy(),previous.annotated,previous.target_index
            guard = simulator.navigation_contact_guard
            command = simulator.get_virtual_joystick()
            if finished and self.visual_route.frames:
                command = self.visual_route.frames[-1].joystick.copy()
                command[4] = 0.
            sample = RouteFrame(image,command,
                float(simulator.data.qpos[guard.qpos_id])*1000.,pose,
                float(simulator.data.time),hint,annotated=annotated,
                target_index=target_index,focal=(focal,focal))
            self.visual_route.append(sample,force=finished)
            self.visual_last_teacher_sample = sample
        if self.visual_teacher_running and not running:
            if getattr(self,'auto_nav_progress',0.)>=100.:
                sample = getattr(self,'visual_last_teacher_sample',None)
                if sample is not None and self.visual_route.frames and sample is not self.visual_route.frames[-1]:
                    self.visual_route.append(sample,force=True)
                self.visual_route.complete = True
                self.visual_route.fit_visual_response()
                destination = Path(__file__).resolve().parents[2]/'data/visual_routes'
                self.visual_route.save(destination/f'route_{datetime.now():%Y%m%d_%H%M%S_%f}.npz')
            elif getattr(self,'auto_nav_state','') != 'paused':
                self.visual_route.abort_reason = '仿真示教未到达终点，实机停止视觉跟随'
        self.visual_teacher_running = running

    def _start_visual_follow(self):
        worker = getattr(self,'real_sync_worker',None)
        state = worker.state() if worker else {}
        if not state.get('armed') or state.get('zeroing'):
            self.visual_route_status.setText('开启实机同步后可跟随视觉路线')
            return
        if not self.visual_route.frames:
            self.visual_route_status.setText('等待原自动导航生成视觉路线')
            return
        self.visual_follow_enabled.setChecked(True)
        if self.visual_servo_center.value()>=self.visual_servo_adjust.value():
            self.visual_route_status.setText('对准阈值必须小于重新调向阈值')
            return
        self.visual_follow_paused = False
        self.visual_registration_path = None
        scale = FEED_MM_PER_NATIVE*float(state['units'][6])/CALIBRATED_UNITS
        intrinsics = np.asarray(getattr(self,'intrinsic_camera_matrix',
            [[229.59784258,0.,200.52304737],[0.,227.66142868,166.61526572],[0.,0.,1.]]),float)
        calibration=self.visual_direction
        if (calibration.camera!=self.endoscope_devices.currentText() or calibration.units is None
                or not np.array_equal(calibration.units,state['units'])):
            calibration=DirectionCalibration()
        self.visual_follower = PathVisualServoFollower(self.visual_route,state['measured'][6],scale,
            state['demand'][:6],calibration,
            center_px=self.visual_servo_center.value(),adjust_px=self.visual_servo_adjust.value(),max_step=self.visual_servo_step.value(),
            real_focal=np.diag(intrinsics)[:2]/400.,real_principal=intrinsics[:2,2]/400.)
        self._ensure_visual_ndi()

    def _ensure_visual_ndi(self):
        # NDI is used only to verify physical arrival, never to rewrite teacher
        # navigation or use the moving probe 11 as a stationary reference.
        wrapper = getattr(self,'tracker_wrapper',None)
        if wrapper is not None and getattr(wrapper,'tracker',None) is not None:
            return
        if self.visual_ndi is None and self.endoscope_camera is not None:
            try:
                from serial.tools import list_ports
                ports = [p.device for p in list_ports.comports() if 'NDI' in p.description.upper()]
                if ports:
                    from shared_ndi_feedback import SharedNdiSource
                    source = SharedNdiSource(dict(serial_port=ports[0],baud_rate=9600,
                        rom_files=[str(Path(__file__).with_name('8700339.rom'))]))
                    source.connect()
                    self.visual_ndi = source
            except Exception as exc:
                self.visual_route_status.setText(f'视觉跟随已准备；真实到点验证尚不可用：{exc}')

    def _stop_visual_follow(self,paused=True):
        self.visual_follow_paused = bool(paused)
        follower = getattr(self,'visual_follower',None)
        if follower is not None:
            self.visual_hold_after_stop=bool(paused)
            follower.hold('视觉跟随已停止')
            worker = getattr(self,'real_sync_worker',None)
            if worker is not None and hasattr(worker,'publish_visual_joystick'):
                worker.publish_visual_joystick(follower.command,0.,False,follower.status)
        self.visual_follower = None
        if not paused:
            self.visual_hold_after_stop=False

    def _visual_goal_error(self):
        if not self.visual_route.complete or self.visual_route.goal_sim_mm is None:
            return None
        tip = None
        wrapper = getattr(self,'tracker_wrapper',None)
        snapshot = getattr(wrapper,'latest_pose_snapshot',None)
        if snapshot is not None and 0<=time.perf_counter_ns()-snapshot[0]<=150_000_000:
            tip = snapshot[1].get(10)
        elif self.visual_ndi is not None:
            frame = self.visual_ndi.latest()
            if frame is not None and 0<=time.perf_counter_ns()-frame.host_ns<=150_000_000:
                tip = next((tool.transform for tool in frame.tools if str(tool.port_handle)=='10' and tool.valid),None)
        profile = getattr(self,'real_sync_profile',None)
        if profile is None or not profile.payload.get('registration'):
            return None
        if tip is None:
            return None
        position,_ = profile.pose_in_real_frame(self.visual_route.goal_sim_mm,np.eye(3))
        return float(np.linalg.norm(np.asarray(tip)[:3,3]-position))

    def _publish_visual_follow(self,worker):
        running = getattr(self,'auto_nav_state','') == 'running'
        state = worker.state()
        self._observe_visual_calibration(state)
        selected = self.visual_follow_enabled.isChecked()
        if (self.visual_follower is None and not self.visual_follow_paused and running and selected
                and state.get('armed') and not state.get('zeroing')):
            self._start_visual_follow()
        follower = self.visual_follower
        if follower is None:
            if selected and (running or self.visual_hold_after_stop):
                worker.publish_visual_joystick(state.get('joystick',[0.]*5),0.,False,
                    '视觉跟随已暂停' if self.visual_follow_paused else '等待视觉路线与内窥镜')
                return True
            return False
        if not state.get('armed') or state.get('zeroing'):
            command = follower.hold('实机同步未就绪，视觉进度已保持')
            worker.publish_visual_joystick(command,0.,False,follower.status)
            return True
        camera = self.endoscope_camera
        sample = camera.latest if camera is not None and not camera.error else None
        if sample is None or getattr(self,'auto_nav_state','') == 'paused' or not state.get('connected'):
            command = follower.hold('等待内窥镜画面' if sample is None else '仿真示教已暂停，实机停止进给')
            worker.publish_visual_joystick(command,0.,False,follower.status)
            return True
        sequence,captured_at,image = sample
        error = self._visual_goal_error()
        if isinstance(follower,PathVisualServoFollower):
            segmenter=self.endoscope_segmenter
            observation=segmenter.latest if segmenter is not None and not segmenter.error else None
            command=follower.update(observation,time.monotonic(),state,error)
            captured_at=observation.captured_at if observation is not None else 0.
            worker.publish_visual_motor_targets(follower.motor_target,command[4],captured_at,follower.tracking_valid,follower.status)
        else:
            command = follower.update(image,sequence,captured_at,time.monotonic(),state['measured'][6],error)
            worker.publish_visual_joystick(command,captured_at,follower.tracking_valid,follower.status)
        if follower.image_offset is not None and follower.last_opening_center is not None and self.visual_registration_path is None:
            destination = Path(__file__).resolve().parents[2]/'data/visual_routes'
            destination.mkdir(parents=True,exist_ok=True)
            self.visual_registration_path = destination/f'start_view_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
            self.visual_registration_path.write_text(json.dumps(dict(
                method='corresponding_start_focal_scale_and_offset',
                scope='local_2d_image_coordinates_not_3d_or_roll_registration',
                camera=self.endoscope_devices.currentText(),image_size=list(image.shape[1::-1]),
                scale=follower.image_scale.tolist(),offset=follower.image_offset.tolist(),
                teacher_hint=self.visual_route.frames[0].hint.tolist(),
                real_start_feature=follower.last_opening_center.tolist(),
                baseline_feed_native=follower.baseline),ensure_ascii=False,indent=2),encoding='utf-8')
        return True

    def _refresh_visual_imitation(self):
        worker=getattr(self,'real_sync_worker',None)
        if worker is not None:
            self._observe_visual_calibration(worker.state())
        camera = self.endoscope_camera
        sample = camera.latest if camera is not None else None
        if camera is not None and camera.error:
            self.visual_route_status.setText(camera.error)
        if sample is not None and sample[0] != self.visual_last_preview:
            self.visual_last_preview = sample[0]
            display=sample[2].copy(); h,w=display.shape[:2]
            follower=self.visual_follower
            if isinstance(follower,PathVisualServoFollower):
                cv2.drawMarker(display,(w//2,h//2),(255,180,0),cv2.MARKER_CROSS,20,1)
                if follower.last_opening_center is not None and follower.tracking_valid:
                    center=tuple(np.rint(follower.last_opening_center*[w,h]).astype(int))
                    cv2.circle(display,center,6,(0,255,0),2)
            self._show_visual_preview(self.visual_real_preview,display)
        follower = self.visual_follower
        if self.visual_route.frames:
            index = follower.index if follower is not None else len(self.visual_route.frames)-1
            self._show_visual_preview(self.visual_teacher_preview,self.visual_route.frames[index].image)
        if follower is not None:
            self.visual_route_status.setText(follower.status)
            if self.endoscope_segmenter is not None and self.endoscope_segmenter.error:
                self.visual_route_status.setText(self.endoscope_segmenter.error)
        elif self.visual_route.frames and not (camera is not None and camera.error):
            count = sum(frame.annotated or frame.opening is not None for frame in self.visual_route.frames)
            self.visual_route_status.setText(f'已学习 {len(self.visual_route.frames)} 帧，{count} 帧有视觉方向记录；'
                +('示教已完成' if self.visual_route.complete else '等待仿真继续示教'))

    @staticmethod
    def _show_visual_preview(label,bgr):
        rgb = np.ascontiguousarray(bgr[:,:,::-1])
        h,w = rgb.shape[:2]
        image = QtGui.QImage(rgb.data,w,h,3*w,QtGui.QImage.Format_RGB888).copy()
        label.setPixmap(QtGui.QPixmap.fromImage(image).scaled(label.size(),QtCore.Qt.KeepAspectRatio,QtCore.Qt.SmoothTransformation))

    def _save_visual_route(self):
        path,_ = QtWidgets.QFileDialog.getSaveFileName(self,'保存视觉示教路线','','Visual route (*.npz)')
        if path:
            try:
                self.visual_route.save(path)
                self.visual_route_status.setText('视觉路线已保存')
            except Exception as exc:
                self.visual_route_status.setText(str(exc))

    def _load_visual_route(self):
        path,_ = QtWidgets.QFileDialog.getOpenFileName(self,'载入视觉示教路线','','Visual route (*.npz)')
        if path:
            try:
                route = VisualRoute.load(path)
                self._stop_visual_follow()
                self.visual_route = route
                self._refresh_visual_imitation()
            except Exception as exc:
                self.visual_route_status.setText(str(exc))

    def _close_visual_inputs(self):
        self._stop_visual_follow()
        self.visual_calibrating=False
        if self.endoscope_segmenter is not None:
            self.endoscope_segmenter.close(); self.endoscope_segmenter=None
        if self.endoscope_camera is not None:
            self.endoscope_camera.close()
            self.endoscope_camera = None
            self.endoscope_connect.setText('打开内窥镜')
            self.endoscope_devices.setEnabled(True)
        if self.visual_ndi is not None:
            self.visual_ndi.close()
            self.visual_ndi = None
