"""Opt-in process bridge; keep the original Qt/VTK/viewer and compass widgets.

The inherited MjData is a display mirror. This class never integrates it. The
worker alone owns physics, feedback, mutable simulation parameters and retries.
"""
from collections import deque
from copy import deepcopy
import json
import os
import time
import mujoco
import numpy as np

from .client import RuntimeClient
from .protocol import RuntimeConfig
from .backends import encode_arrays


def install(module):
    original = module.MujocoDualScopeSimulator

    class ProcessWorkbench(original):
        hardware_sync_qualified = False

        def __init__(self, xml_path, scale_to_mm=1000., open_viewer=False, *, headless=False):
            if os.environ.get('BRONCHOSCOPE_WHOLE_ARC', '0') == '1':
                raise ValueError('v1 不包含实验性 whole_arc 保护模式；请移除该环境开关。')
            self.runtime = None
            self._bridge_suppress = True
            self._operations = deque()
            self._inflight = None
            self._parameter_revision = 0
            self._last_input_signature = None
            self._last_sent_at = 0.
            self._runtime_failed = False
            self._runtime_notice = ''
            self._last_snapshot_key = None
            self._worker_status = None
            self._parked_navigation_controls = None
            self.navigation_task_observation = None
            super().__init__(xml_path, scale_to_mm, open_viewer=False, headless=headless)
            if open_viewer:
                self.open_viewer()
            if self.physics_panel is None:
                hidden = self._headless
                self._headless = True
                self.physics_panel = module.MujocoPhysicsControlPanel(self.model, self.data, self)
                self._headless = hidden
            self._install_operation_hooks()
            display_hz = 60. if os.environ.get('BRONCHTWIN') == '1' else 30.
            self.runtime = RuntimeClient(RuntimeConfig(
                backend_factory='mujoco_desktop_system.runtime_v2.original_backend:OriginalWorkbenchBackend',
                backend_options=dict(model_path=self.xml_path, input_timeout_s=2.),
                control_period_s=float(self.model.opt.timestep), snapshot_hz=display_hz, realtime=True,
                record_path=os.environ.get('BRONCHOSCOPE_RUNTIME_RECORD') or None))
            self.runtime_metadata = self.runtime.start(timeout=60.)['metadata']
            self._bridge_suppress = False
            self.presentation_fps = display_hz
            self.compass_fps = 15. if os.environ.get('BRONCHTWIN') == '1' else display_hz
            self._last_panel_draw_at = 0.
            self._last_panel_input = None
            self.timer_interval_ms = 4
            self._last_frame_number = -1

        def _enqueue_operation(self, method, args=(), kwargs=None):
            if self.runtime is not None and not self._bridge_suppress:
                self._parameter_revision += 1
                self._operations.append(('parameters', dict(revision=self._parameter_revision,
                    values=dict(method=method, args=list(args), kwargs=kwargs or {}))))

        def _install_operation_hooks(self):
            def wrap(obj, name, method):
                function = getattr(obj, name)
                def operation(*args, **kwargs):
                    result = function(*args, **kwargs)
                    self._enqueue_operation(method, args, kwargs)
                    return result
                setattr(obj, name, operation)
            wrap(self.lung_breathing, 'configure', 'breathing.configure')
            wrap(self.lung_breathing, 'set_time_mode', 'breathing.set_time_mode')
            wrap(self.physics_panel, 'set_passive_debug_lock', 'panel.set_passive_debug_lock')
            wrap(self.navigation_contact_guard, 'reset', 'guard.reset')
            original_status = self.navigation_contact_guard.status
            self.navigation_contact_guard.status = lambda: (deepcopy(self._worker_status)
                if self._worker_status is not None else original_status())

        def set_robot_initial_pose(self, translation_mm, rotation_rpy_deg):
            self._parked_navigation_controls = None
            previous = self._bridge_suppress
            self._bridge_suppress = True
            try:
                value = super().set_robot_initial_pose(translation_mm, rotation_rpy_deg)
            finally:
                self._bridge_suppress = previous
            if self.runtime is not None and not previous:
                self._operations.clear()
                self._operations.append(('reset', dict(translation_mm=np.asarray(translation_mm).tolist(),
                                                       rotation_rpy_deg=np.asarray(rotation_rpy_deg).tolist())))
                self._runtime_failed = False
                self._runtime_notice = ''
                self._last_input_signature = None
            return value

        def set_lung_model_enabled(self, enabled):
            value = super().set_lung_model_enabled(enabled)
            self._enqueue_operation('set_lung_model_enabled', (bool(enabled),))
            return value

        def set_passive_joint_scales(self, stiffness_scale, damping_scale):
            self._parked_navigation_controls = None
            value = super().set_passive_joint_scales(stiffness_scale, damping_scale)
            self._enqueue_operation('set_passive_joint_scales', (stiffness_scale, damping_scale))
            return value

        def set_navigation_failure_hold(self, enabled):
            if enabled:
                self._parked_navigation_controls = None
            super().set_navigation_failure_hold(enabled)
            self._enqueue_operation('set_navigation_failure_hold', (bool(enabled),))
            if not enabled: self._runtime_failed = False

        def get_lung_auto_registration(self, refresh=True):
            return super().get_lung_auto_registration(refresh=False)

        def get_motor_command_values(self):
            snapshot = getattr(self, 'worker_snapshot', None)
            if snapshot is not None:
                return list(snapshot['state']['motor_command_values'])
            return super().get_motor_command_values()

        def set_auto_navigation_action(self, action):
            snapshot = getattr(self, 'worker_snapshot', None)
            coordinated = bool(action and action.get('coordinated_velocity_controller'))
            stopping = action is None and getattr(getattr(self, 'physics_panel', None), 'auto_action', None)
            if coordinated and snapshot:
                action = dict(action, feedback_frame=snapshot['state']['frames'])
            super().set_auto_navigation_action(action)
            if self._parked_navigation_controls == ():
                self._parked_navigation_controls = self._navigation_hold_inputs()
            if (coordinated or stopping) and snapshot and not self._bridge_suppress and self.runtime:
                self._send_worker_input(time.perf_counter())

        @property
        def runtime_status_text(self):
            if self._runtime_failed:
                error = getattr(self, 'runtime_error', None)
                rejection = error.get('rejection', '') if isinstance(error, dict) else ''
                if rejection.startswith('fixed_navigation_step_'):
                    return '自动导航固定步长积分失败，已恢复上一状态并暂停。请复位后调整进给速度。'
                return '仿真已暂停：本步未通过检查。请先复位；若仍无响应，请重新打开仿真。'
            return self._runtime_notice

        def _navigation_hold_inputs(self):
            p = self.physics_panel
            if p.input_mode == 'gamepad':
                return (p.input_mode,)  # raw stick and trigger inputs are checked in the packet
            return p.input_mode, tuple(tuple(v['ctrl_vec']) for v in p.segments), float(np.clip(p.slider_val, 0., 1.))

        def _input_packet(self):
            p = self.physics_panel
            # At a compliant travel stop the measured position can lie just
            # outside the slide range. Bound the outgoing command only.
            slide = float(p.slider_val)
            if np.isfinite(slide):
                slide = max(0., min(1., slide))
            gamepad = p.gamepad.read() if p.input_mode == 'gamepad' else None
            if p.input_mode == 'gamepad':
                p.gamepad_connected = gamepad is not None
                for index, key in enumerate(('left', 'right')):
                    p.segments[index]['ctrl_vec'] = np.asarray(gamepad[key] if gamepad else [0., 0.])
            vectors = [np.asarray(v['ctrl_vec']).tolist() for v in p.segments]
            if self._parked_navigation_controls is not None:
                # Keep the navigation timestep and wall contacts during arrival
                # hold. Stop or a changed motor, slide or feed input releases it.
                gamepad_motion = gamepad and (any(gamepad['left']) or any(gamepad['right']) or
                    max(gamepad['left_trigger'], gamepad['right_trigger']) >= .05)
                if (p.auto_action is not None or p.virtual_feed or p.dragging is not None or
                        p.sync_zeroing or p.navigation_failure_hold or gamepad_motion or
                        self._parked_navigation_controls != self._navigation_hold_inputs()):
                    self._parked_navigation_controls = None
            return encode_arrays(dict(vectors=vectors,
                parked_navigation=self._parked_navigation_controls is not None,
                slider_val=slide, virtual_feed=p.virtual_feed, dragging=p.dragging,
                sync_zeroing=p.sync_zeroing, auto_action=deepcopy(p.auto_action),
                input_mode=p.input_mode, gamepad=gamepad))

        def _poll_worker(self):
            for event in self.runtime.poll_events():
                if event['kind'] == 'ack':
                    if self._inflight and event['sequence'] == self._inflight[0]:
                        _, kind, payload = self._inflight
                        self._inflight = None
                        if not event['accepted']:
                            if event.get('reason') == 'stale_generation':
                                if kind != 'manual': self._operations.appendleft((kind, payload))
                                self._last_input_signature = None
                            else:
                                self._runtime_failed = True
                                self.runtime_error = event.get('reason')
                elif event['kind'] in ('fatal', 'fault', 'navigation_finished'):
                    self._runtime_failed = True
                    self.runtime_error = event.get('error', event.get('outcome'))
            if not self.runtime.process.is_alive():
                self._runtime_failed = True
                self.runtime_error = '物理进程已停止，请关闭仿真后重新打开'
            snapshot = self.runtime.poll_snapshot()
            self.control_frame_complete = False
            if snapshot is None: return
            state = snapshot['state']
            key = (snapshot['generation'], state['sim_time_s'], state['frames'], snapshot['parameter_revision'])
            if key == self._last_snapshot_key: return
            self._last_snapshot_key = key
            if snapshot['mode'] == 'failed': self._runtime_failed = True
            d, m, p = self.data, self.model, self.physics_panel
            d.time = state['sim_time_s']
            for name in ('qpos', 'qvel', 'ctrl', 'actuator_force'):
                getattr(d, name)[:] = state[name]
            m.body_pos[:] = state['body_pos']; m.body_quat[:] = state['body_quat']
            # Minimal mirror kinematics for UI poses, cameras, tendons and Blender packets;
            # skip heavy flex/COM/transmission stages unless a native MuJoCo viewer is open.
            mujoco.mj_kinematics(m, d)
            mujoco.mj_camlight(m, d)
            mujoco.mj_tendon(m, d)
            if self.viewer is not None and self.viewer.is_running():
                mujoco.mj_comPos(m, d)
                mujoco.mj_flex(m, d)
            for local, remote in zip(p.segments, state['panel_segments']):
                if p.auto_action is not None:
                    local['ctrl_vec'] = np.asarray(remote['ctrl_vec'])
                for name in ('motor_vec', 'pull_mm', 'bend_cmd_deg', 'direction_deg', 'motor_bend_deg', 'motor_direction_deg', 'real_angle'):
                    local[name] = np.asarray(remote[name]) if name in ('motor_vec', 'pull_mm') else remote[name]
            p.slider_command = state['slider_command']
            if p.virtual_feed or p.input_mode == 'gamepad' or p.auto_action is not None:
                p.slider_val = state['slider_val']
            self.tendon_controller.segment_vectors[:] = state['tendon_vectors']
            self.tendon_controller.target_lengths[:] = state['tendon_target_lengths']
            self._worker_status = state['contact_status']
            self.navigation_contact_guard.stability_fault = self._worker_status.get('stability_fault')
            if self._runtime_failed:
                self.navigation_contact_guard.stability_fault = 'physics_process_failed'
                self._worker_status['stability_fault'] = 'physics_process_failed'
            self.step_count = state['step_count']
            self.navigation_task_observation = state.get('navigation_task_observation')
            coordinated = (p.auto_action or {}).get('coordinated_velocity_controller')
            self.control_frame_complete = (state['frames'] != self._last_frame_number
                                           and (not coordinated or self.navigation_task_observation is not None))
            if self.control_frame_complete:
                self._last_frame_number = state['frames']
            self.worker_snapshot = snapshot

        def hold_for_route_planning(self):
            # Planning is synchronous. Hold at a worker boundary until the UI
            # can send a fresh input after planning, including on a slow host.
            event = self.runtime.request('stop', timeout=5.)
            if not event['accepted'] and event.get('reason') == 'stale_generation':
                event = self.runtime.request('stop', timeout=5.)
            if not event['accepted']:
                raise RuntimeError(f"Cannot hold simulation for planning: {event.get('reason')}")
            self._last_input_signature = None

        def _send_worker_input(self, now):
            if self._inflight is not None:
                return
            if self._operations:
                kind, payload = self._operations.popleft()
            else:
                if self._runtime_failed:
                    return
                feedback_frame = (self.physics_panel.auto_action or {}).get('feedback_frame')
                signature = ('auto', feedback_frame)
                heartbeat_due = now - self._last_sent_at >= .15
                if feedback_frame is not None and signature == self._last_input_signature and not heartbeat_due:
                    return
                payload = self._input_packet()
                if feedback_frame is None:
                    signature = json.dumps(payload, sort_keys=True)
                    if signature == self._last_input_signature and not (heartbeat_due or self.control_frame_complete):
                        return
                kind = 'manual'
                payload['sent_ns'] = time.perf_counter_ns()
            seq = self.runtime.try_send(kind, payload)
            if seq is None:
                if kind != 'manual':
                    self._operations.appendleft((kind, payload))
                return
            self._inflight = (seq, kind, payload)
            self._last_sent_at = now
            if kind == 'manual':
                self._last_input_signature = signature

        def step(self, steps=8):
            if (self.physics_panel.input_mode == 'ui' and not self._headless
                    and not getattr(self.physics_panel, 'embedded_ui', False)):
                module.cv2.pollKey()
            self._poll_worker()
            now = time.perf_counter()
            self._send_worker_input(now)
            self.presentation_due = now-self._last_presentation_at >= 1./self.presentation_fps
            sample = self._clock_sample
            if sample is None or self.data.time < sample[1]:
                self._clock_sample = (now, float(self.data.time))
            elif now-sample[0] >= .5:
                self.realtime_factor = (float(self.data.time)-sample[1])/(now-sample[0])
                self._clock_sample = (now, float(self.data.time))
            if self._headless or not self.presentation_due: return
            self._last_presentation_at = now
            self._refresh_navigation_path_world()
            image = self.render_tip_camera()
            if self.viewer is not None and self.viewer.is_running():
                self._poll_mujoco_viewer_pick()
                self.viewer.sync()
            self.render_viewer_camera()
            panel = self.physics_panel
            # Physics/input polling remains continuous. Redraw the auxiliary
            # compass on operator changes immediately, otherwise at 15 Hz.
            manual = panel.input_mode == 'ui' and panel.auto_action is None
            panel_input = (
                tuple(float(x) for segment in panel.segments for x in segment['ctrl_vec']) if manual else None,
                float(panel.slider_val) if manual and not panel.virtual_feed else None,
                panel.virtual_feed, panel.virtual_hold, panel.dragging, panel.input_mode,
                panel.auto_action is not None, panel.sync_zeroing,
                panel.navigation_failure_hold, panel.passive_debug_locked, panel.lung_model_enabled)
            if (panel_input != self._last_panel_input
                    or now-self._last_panel_draw_at >= 1./self.compass_fps):
                panel.draw_ui(image)
                self._last_panel_draw_at = now
                self._last_panel_input = panel_input

        def close(self):
            if self.runtime is not None:
                try: self.runtime.close()
                finally: self.runtime = None
            super().close()

    module.MujocoDualScopeSimulator = ProcessWorkbench
    module.bind_simulation_runtime_globals({'MujocoDualScopeSimulator': ProcessWorkbench})
    module.bind_automation_runtime_globals({'MujocoDualScopeSimulator': ProcessWorkbench})
    return ProcessWorkbench
