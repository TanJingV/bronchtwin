"""Process-owned adapter for the existing two-compass workbench controllers."""
from copy import deepcopy
from pathlib import Path
import time
import mujoco
import numpy as np

from .backends import encode_arrays
from .provenance import engine_identity, model_identity
from mujoco_desktop_system.UI.run_dualscope_sim_ui import load_ui_module


class RemoteGamepad:
    def __init__(self): self.value = None
    def read(self): return deepcopy(self.value)


class OriginalWorkbenchBackend:
    def __init__(self, options, control_period_s):
        if options.get('whole_arc') or options.get('optimized_guard') or options.get('refine_guard'):
            raise ValueError('v1 不包含实验性 whole_arc 保护模式；请使用原平台接触控制。')
        self.options = deepcopy(options)
        self.model_path = str(Path(options['model_path']).resolve())
        ui = self.ui = load_ui_module(self.model_path)
        self.sim = ui.MujocoDualScopeSimulator(self.model_path, headless=True)
        self.sim.physics_panel = ui.MujocoPhysicsControlPanel(self.sim.model, self.sim.data, self.sim)
        self.sim.physics_panel.gamepad = RemoteGamepad()
        self.model, self.data = self.sim.model, self.sim.data
        self.period = float(control_period_s)
        if abs(self.period-float(self.model.opt.timestep)) > 1e-12:
            raise ValueError('Original worker yields after each native base step')
        self.control_frame_period_s = self.sim.control_steps_per_frame*self.period
        self.frames = self.substeps = 0
        self.last_advance_sim_s = 0.
        self.failure = None
        self.last_input = None
        self.applied_input = None
        self.last_input_received_ns = None
        self.last_input_applied_ns = None
        self._pending_input = False
        self.reset()

    def metadata(self):
        return dict(backend=type(self).__name__, **engine_identity(), **model_identity(self.model_path),
            original_ui_source=str(Path(self.ui.__file__).resolve()), original_controls=True,
            control_period_s=self.control_frame_period_s, worker_yield_period_s=self.period,
            whole_arc_guard=False, hardware_connected=False)

    def reset(self, translation_mm=None, rotation_rpy_deg=None):
        self.sim.set_robot_initial_pose(np.zeros(3) if translation_mm is None else translation_mm,
                                        np.zeros(3) if rotation_rpy_deg is None else rotation_rpy_deg)
        self.frames = self.substeps = 0
        self.sim._physics_steps_pending = 0
        self.last_advance_sim_s = 0.
        self.failure = None
        self.applied_input = None
        self.last_input = None
        self._pending_input = False
        self.last_input_received_ns = None
        self.last_input_applied_ns = None
        self._auto_frame_ticket = 0

    def reset_with_options(self, payload):
        if set(payload) != {'translation_mm', 'rotation_rpy_deg'}:
            raise ValueError('Pose reset requires translation and rotation together')
        self.reset(**payload)

    def set_manual(self, payload):
        expected = {'vectors', 'slider_val', 'virtual_feed', 'dragging', 'sync_zeroing',
                    'auto_action', 'input_mode', 'gamepad', 'sent_ns'}
        if set(payload) != expected:
            raise ValueError('Incomplete original workbench input packet')
        vectors = np.asarray(payload['vectors'], dtype=float)
        if vectors.shape != (2, 2) or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1)>1.000001):
            raise ValueError('Invalid compass vector')
        if not np.isfinite(payload['slider_val']) or not 0 <= payload['slider_val'] <= 1:
            raise ValueError('Invalid slide input')
        if payload['virtual_feed'] not in (-1, 0, 1) or payload['input_mode'] not in ('ui', 'gamepad'):
            raise ValueError('Invalid manual input mode')
        action = payload['auto_action']
        if action is not None:
            if not isinstance(action, dict): raise ValueError('Invalid automatic action')
            for key in ('steering', 'steering_proximal', 'steering_distal'):
                if key in action:
                    value = np.asarray(action[key], dtype=float)
                    if value.shape != (2,) or not np.isfinite(value).all(): raise ValueError('Invalid steering')
            for key in ('insertion_delta', 'forward_speed_mm_s'):
                if key in action and not np.isfinite(action[key]): raise ValueError('Invalid automatic feed')
        if self.failure:
            raise ValueError('Reset or explicitly clear failure before accepting motion')
        self.last_input = deepcopy(payload)
        self.last_input_received_ns = time.perf_counter_ns()
        self._pending_input = True
        if not self.sim.fixed_control_period:
            self._apply_input(payload)

    def _apply_input(self, payload):
        panel = self.sim.physics_panel
        action = payload['auto_action']
        vectors = np.asarray(payload['vectors'], dtype=float)
        if action is not None or panel.auto_action is not None:
            self.sim.set_auto_navigation_action(deepcopy(action))
        for segment, vector in zip(panel.segments, vectors): segment['ctrl_vec'] = vector.copy()
        for key in ('slider_val', 'virtual_feed', 'dragging', 'sync_zeroing', 'input_mode'):
            setattr(panel, key, deepcopy(payload[key]))
        panel.gamepad.value = deepcopy(payload['gamepad'])
        self._auto_frame_ticket = self.frames

    def start_auto(self, task):
        raise ValueError('Original navigation actions arrive through the existing workbench')

    def hold(self):
        # The worker Session stops stepping. Do not run a speculative controller.
        pass

    def set_parameters(self, patch):
        if set(patch) != {'method', 'args', 'kwargs'}:
            raise ValueError('Expected one explicit original-control operation')
        method = patch['method']
        allowed = {'set_lung_model_enabled': self.sim.set_lung_model_enabled,
                   'set_passive_joint_scales': self.sim.set_passive_joint_scales,
                   'set_navigation_failure_hold': self.sim.set_navigation_failure_hold,
                   'breathing.configure': self.sim.lung_breathing.configure,
                   'breathing.set_time_mode': self.sim.lung_breathing.set_time_mode,
                   'panel.set_passive_debug_lock': self.sim.physics_panel.set_passive_debug_lock,
                   'guard.reset': self.sim.navigation_contact_guard.reset}
        if method not in allowed: raise ValueError('Unsupported operation')
        allowed[method](*patch['args'], **patch['kwargs'])
        if method == 'set_navigation_failure_hold' and not patch['args'][0]: self.failure = None

    def advance(self, mode):
        s, p = self.sim, self.sim.physics_panel
        self.last_advance_sim_s = 0.
        if self.options.get('input_timeout_s') and self.last_input_received_ns is not None:
            if (time.perf_counter_ns()-self.last_input_received_ns)*1e-9 > self.options['input_timeout_s']:
                self.failure = dict(reason='ui_heartbeat_timeout')
                s.set_navigation_failure_hold(True)
                return dict(failure=self.failure)
        if (p.auto_action is not None and not s._physics_steps_pending
                and self.frames > self._auto_frame_ticket and not self._pending_input):
            return None  # Wait for original UI feedback; never reuse an old action for a new frame.
        start = time.perf_counter()
        previous_substeps, previous_frames = self.substeps, self.frames
        sim_before = float(s.data.time)
        try:
            if s.fixed_control_period and not s._physics_steps_pending and self._pending_input:
                self._apply_input(self.last_input)
            # Keep the original desktop's duration-preserving cadence. In
            # particular, contact may refine an already started 4 ms frame.
            cadence = getattr(s, '_manual_step_cadence', None)
            if cadence is not None:
                cadence.prepare(s)
            start_frame = not s._physics_steps_pending
            if start_frame or (p.auto_action is None and not s.fixed_control_period):
                p.update_control()
                if self._pending_input:
                    self.last_input_applied_ns = time.perf_counter_ns()
                    self.applied_input = deepcopy(self.last_input)
                    self._pending_input = False
            if start_frame:
                s._physics_steps_pending = s.control_steps_per_frame
                s.lung_breathing.begin_wall_frame(
                    s._physics_steps_pending * s.model.opt.timestep,
                    paused=bool(s.navigation_contact_guard.stability_fault))
                if s.lung_breathing.time_mode == 'wall':
                    s.navigation_contact_guard.invalidate()
            if cadence is not None:
                cadence.prepare(s)
            s.data.qfrc_applied[:] = 0
            s.contact_regularizer.before_step()
            p.apply_physics()
            s.passive_joint_controller.enforce_base_guide(s.data)
            accepted = s.navigation_contact_guard.step()
            if not accepted:
                self.substeps, self.frames = previous_substeps, previous_frames
                self.failure = dict(reason='unresolved_physics_step',
                                    rejection=s.navigation_contact_guard.stability_fault)
                s.navigation_contact_guard.stability_fault = 'unresolved_physics_step'
                s.set_navigation_failure_hold(True)
                return dict(failure=self.failure)
            s._physics_steps_pending -= 1
            self.substeps = s.control_steps_per_frame - s._physics_steps_pending
            if not s._physics_steps_pending:
                self.substeps = 0
                self.frames += 1
            s.step_count += 1
            self.last_advance_sim_s = max(0., float(s.data.time)-sim_before)
            self.last_step_wall_s = time.perf_counter()-start
            return None
        except BaseException:
            self.substeps, self.frames = previous_substeps, previous_frames
            raise

    def observe(self):
        s, d, m = self.sim, self.data, self.model
        # Display-only angle measurements follow snapshots, not every fine step.
        s.physics_panel.measure_real_angles()
        wall_contacts = s.navigation_contact_guard._wall_contact_indices()
        minimum = (min(float(d.contact[int(i)].dist) for i in wall_contacts)
                   if len(wall_contacts) else None)
        guard = s.navigation_contact_guard
        # step1 refreshes contact geometry after the solve. Its contact array
        # must not be paired with old constraint-force addresses. Use the force
        # sampled just after step2 for the normal-only airway model.
        if (guard._split_dynamics() and guard._solved_wall_force_n is not None
                and np.all(d.contact.dim[wall_contacts] == 1)):
            wall_force_norm = guard._solved_wall_force_n
            force_time = guard._solved_wall_force_time
        else:
            force = np.zeros(6)
            wall_force_norm = 0.
            for index in wall_contacts:
                mujoco.mj_contactForce(m, d, int(index), force)
                wall_force_norm += float(np.linalg.norm(force[:3]))
            force_time = float(d.time)
        # Compact numeric snapshot; the UI only rebuilds display kinematics.
        return encode_arrays(dict(sim_time_s=float(d.time), qpos=d.qpos.copy(), qvel=d.qvel.copy(),
            ctrl=d.ctrl.copy(), actuator_force=d.actuator_force.copy(),
            body_pos=m.body_pos.copy(), body_quat=m.body_quat.copy(),
            contact_status=s.navigation_contact_guard.status(),
            ncon=int(d.ncon), wall_contact_count=len(wall_contacts), min_contact_dist=minimum,
            contact_force_norm=wall_force_norm, effective_timestep_s=float(m.opt.timestep),
            contact_force_sim_time_s=force_time,
            cadence_mode=getattr(getattr(s, '_manual_step_cadence', None), 'mode', 'fine'),
            frames=self.frames, substeps=self.substeps, step_count=s.step_count,
            panel_segments=deepcopy(s.physics_panel.segments),
            slider_command=s.physics_panel.slider_command, slider_val=s.physics_panel.slider_val,
            motor_command_values=s.get_motor_command_values(),
            tendon_vectors=s.tendon_controller.segment_vectors.copy(),
            tendon_target_lengths=s.tendon_controller.target_lengths.copy(),
            breathing=s.lung_breathing.metadata(), warnings=int(d.warning.number.sum()),
            guard=None, failure=self.failure,
            received_ns=self.last_input_received_ns, applied_ns=self.last_input_applied_ns,
            applied_input=deepcopy(self.applied_input),
            input_sent_ns=None if self.last_input is None else self.last_input['sent_ns'],
            last_step_wall_s=getattr(self, 'last_step_wall_s', None), hardware_connected=False))

    def checkpoint(self):
        raise ValueError('The original controller runtime supports reset, not portable checkpoints')

    def restore(self, saved):
        raise ValueError('Use reset; do not mix historical controller checkpoints')

    def close(self): self.sim.close()
