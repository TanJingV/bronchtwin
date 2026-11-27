"""Keep the V1 workbench/control worker, replacing its live rendering with Blender."""
from __future__ import annotations

import time
import os
from collections import OrderedDict

from .controls import SharedControls


def install(module):
    from mujoco_desktop_system.runtime_v2.original_ui import install as install_worker
    from .session import BlenderSession

    original = module.MujocoDualScopeSimulator
    process_workbench = install_worker(module)

    class BlenderWorkbench(process_workbench):
        hardware_sync_qualified = False

        def __init__(self, xml_path, scale_to_mm=1000., open_viewer=False, *, headless=False):
            self.blender_session = None
            self._keyboard = SharedControls()
            self._last_blender_publication = None
            self._last_blender_publish_at = 0.
            self.latest_tip_frame_metadata = None
            self.latest_viewer_frame_metadata = None
            self.latest_tip_frame_state = None
            self.latest_viewer_frame_state = None
            self._render_state_cache = OrderedDict()
            self._minimum_render_generation = 0
            self._blender_closed = False
            # The display mirror needs no MuJoCo renderer or native viewer.
            super().__init__(xml_path, scale_to_mm, open_viewer=False, headless=True)
            self._headless = bool(headless)
            from .native_input import NativeInput
            self._native_input = NativeInput(self)
            self.physics_panel.embedded_ui = os.environ.get('BRONCHTWIN_NATIVE_CONTROLS', '1') != '0'
            if not headless:
                self.physics_panel.win_name = 'Bronchtwin Control'
                self.physics_panel._open_ui_window()
                try:
                    self.open_viewer()
                except Exception:
                    self.close()
                    raise

        def open_viewer(self):
            if self.blender_session is None and hasattr(self, 'physics_panel') and self.physics_panel is not None:
                self.blender_session = BlenderSession(self)
                self.blender_session.start()
                self._blender_closed = False
            return self.blender_session

        def _poll_worker(self):
            session = self.blender_session
            now = time.monotonic()
            if session is not None:
                for event in session.poll_inputs():
                    previous = self._keyboard.ack
                    if self._keyboard.receive(event, now) and self._keyboard.ack > previous:
                        self._native_input.receive(event, now)
                self._native_input.tick(now)
                action = self._keyboard.apply(self.physics_panel, now)
                if action == 'reset':
                    reset = self.initial_pose_reset_callback or self.set_robot_initial_pose
                    reset(self.robot_translation_mm.copy(), self.robot_rotation_rpy_deg.copy())
                if not session.is_running and not self._blender_closed:
                    self._blender_closed = True
                    self._native_input.clear()
                    self._keyboard.clear(self.physics_panel)
                    self.set_navigation_failure_hold(True)
                    self._runtime_notice = 'Blender 已关闭，运动保持。重新打开仿真后继续。'
            super()._poll_worker()
            if session is not None and session.is_running:
                snapshot = getattr(self, 'worker_snapshot', None)
                if snapshot is not None and snapshot['generation'] >= self._minimum_render_generation:
                    state = snapshot['state']
                    key = (snapshot['generation'], state['sim_time_s'], state['frames'],
                           self._keyboard.ack, self.viewer_recording_enabled)
                    if key != self._last_blender_publication and now-self._last_blender_publish_at >= 1./60.:
                        session.publish(keyboard_ack_seq=self._keyboard.ack)
                        cached_state = dict(state)
                        if isinstance(cached_state.get('contact_status'), dict):
                            cached_state['contact_status'] = dict(cached_state['contact_status'])
                        self._render_state_cache[(session.session_id, session.frame)] = dict(
                            generation=snapshot['generation'], sim_time=float(self.data.time),
                            frame=session.frame, state=cached_state,
                            keypoint_poses=self.get_keypoint_poses(),
                            tools=self.get_tools_dict(),
                            motor_command_values=self.get_motor_command_values())
                        while len(self._render_state_cache) > 256:
                            self._render_state_cache.popitem(last=False)
                        self._last_blender_publication = key
                        self._last_blender_publish_at = now
                self._poll_blender_images()

        def _poll_blender_images(self):
            if self.blender_session is None:
                return
            for name, (image, metadata) in self.blender_session.poll_images().items():
                record = self._render_state_cache.get((metadata.get('session_id'), metadata.get('frame')))
                # A frame may arrive after a reset, or after its state expired.
                # Never pair that image with the current (unrelated) robot pose.
                if (record is None or record['generation'] < self._minimum_render_generation
                        or abs(float(metadata['sim_time'])-record['sim_time']) > 1e-8):
                    continue
                metadata = dict(metadata, generation=record['generation'])
                if name == 'tip':
                    self.latest_tip_frame_bgr = image
                    self.latest_tip_frame_metadata = metadata
                    self.latest_tip_frame_state = record
                elif name == 'overview':
                    self.latest_viewer_frame_bgr = image
                    self.latest_viewer_frame_metadata = metadata
                    self.latest_viewer_frame_state = record

        def render_tip_camera(self):
            self._poll_blender_images()
            return self.latest_tip_frame_bgr

        def render_viewer_camera(self):
            self._poll_blender_images()
            return self.latest_viewer_frame_bgr

        def set_robot_initial_pose(self, translation_mm, rotation_rpy_deg):
            if hasattr(self, '_native_input'):
                self._native_input.clear()
            panel = getattr(self, 'physics_panel', None)
            if panel is not None:
                self._keyboard.clear(panel)
            self.latest_tip_frame_bgr = self.latest_viewer_frame_bgr = None
            self.latest_tip_frame_metadata = self.latest_viewer_frame_metadata = None
            self.latest_tip_frame_state = self.latest_viewer_frame_state = None
            self._render_state_cache.clear()
            if getattr(self, 'runtime', None) is not None:
                self._minimum_render_generation = self.runtime.generation + 1
            return super().set_robot_initial_pose(translation_mm, rotation_rpy_deg)

        def enable_viewer_point_picking(self, enabled=True):
            # Preserve the existing calibration workflow in a temporary native
            # view; it never runs a second physics loop or creates another panel.
            if enabled and self.viewer is None:
                if module.mujoco_viewer is None:
                    raise RuntimeError('点选配准需要 MuJoCo 的标定视图。')
                self.viewer = module.mujoco_viewer.launch_passive(self.model, self.data)
                self._set_viewer_top_down_camera()
                self._apply_lung_render_state()
            original.enable_viewer_point_picking(self, enabled)
            if not enabled and self.viewer is not None:
                self.viewer.close()
                self.viewer = None

        def close(self):
            session, self.blender_session = self.blender_session, None
            try:
                if session is not None:
                    session.close()
            finally:
                super().close()

    module.MujocoDualScopeSimulator = BlenderWorkbench
    module.bind_simulation_runtime_globals({'MujocoDualScopeSimulator': BlenderWorkbench})
    module.bind_automation_runtime_globals({'MujocoDualScopeSimulator': BlenderWorkbench})
    return BlenderWorkbench
