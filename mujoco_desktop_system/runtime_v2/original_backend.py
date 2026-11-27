"""Process-owned adapter for the existing two-compass workbench controllers."""
from copy import deepcopy
from pathlib import Path
import time
import mujoco
import numpy as np

from .backends import encode_arrays, integration_spec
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
        self._navigation_runtime = None
        self._navigation_observer = None
        self._navigation_scratch = None
        self.reset()

    def metadata(self):
        return dict(backend=type(self).__name__, **engine_identity(), **model_identity(self.model_path),
            original_ui_source=str(Path(self.ui.__file__).resolve()), original_controls=True,
            control_period_s=self.control_frame_period_s, worker_yield_period_s=self.period,
            whole_arc_guard=False, hardware_connected=False)

    def reset(self, translation_mm=None, rotation_rpy_deg=None):
        if self._navigation_runtime is not None:
            self._navigation_runtime.reset()
        self.sim.navigation_contact_guard.progress_navigation = False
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
        self._next_feedback_frame = 0
        self._navigation_sample_time = None
        self._navigation_sample = None

    def reset_with_options(self, payload):
        if set(payload) != {'translation_mm', 'rotation_rpy_deg'}:
            raise ValueError('Pose reset requires translation and rotation together')
        self.reset(**payload)

    def set_manual(self, payload):
        expected = {'vectors', 'slider_val', 'virtual_feed', 'dragging', 'sync_zeroing',
                    'auto_action', 'input_mode', 'gamepad', 'sent_ns'}
        if set(payload) - {'parked_navigation', 'parked_navigation_material'} != expected:
            raise ValueError('Incomplete original workbench input packet')
        if not isinstance(payload.get('parked_navigation', False), bool):
            raise ValueError('Invalid navigation hold')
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
        self.last_input_received_ns = time.perf_counter_ns()
        # Heartbeats keep the link alive. Only a decision based on a new
        # physical frame authorizes another automatic control interval.
        previous = (self.last_input or {}).get('auto_action') or {}
        if (action and action.get('feedback_frame') is not None
                and action['feedback_frame'] == previous.get('feedback_frame')):
            return
        self.last_input = deepcopy(payload)
        self._pending_input = True
        if not self.sim.fixed_control_period:
            self._apply_input(payload)

    def _apply_input(self, payload):
        panel = self.sim.physics_panel
        action = payload['auto_action']
        guard = self.sim.navigation_contact_guard
        enabled = bool((action or {}).get('progress_navigation') or
                       (guard.progress_navigation and payload.get('parked_navigation')))
        if enabled and not guard.progress_navigation:
            from .navigation_runtime import NavigationRuntime
            from mujoco_desktop_system.two_segment_tdcr_opencr.navigation_response import make_observer
            self._navigation_runtime = NavigationRuntime(self, make_observer)
            self._navigation_sample_time = None
        guard.progress_navigation = enabled
        if not enabled and self._navigation_runtime is not None:
            self._navigation_runtime.reset()
        vectors = np.asarray(payload['vectors'], dtype=float)
        stopping = action is None and panel.auto_action is not None
        if action is not None or panel.auto_action is not None:
            self.sim.set_auto_navigation_action(deepcopy(action))
        if action is None:
            # Keep the successful endpoint hold on the navigation physics clock
            # until an explicit stop or a new manual input releases it.
            self.sim._navigation_lung_collision_active = bool(payload.get('parked_navigation', False))
            self.sim._apply_lung_collision_state()
        if stopping:
            # Manual packets carry the UI's last displayed knob values. Hold
            # the worker's actual tendon commands until those knobs change.
            panel.auto_hold_inputs = np.asarray([panel._clamp_compass_vector(v) for v in vectors])
        for segment, vector in zip(panel.segments, vectors): segment['ctrl_vec'] = vector.copy()
        for key in ('slider_val', 'virtual_feed', 'dragging', 'sync_zeroing', 'input_mode'):
            setattr(panel, key, deepcopy(payload[key]))
        panel.gamepad.value = deepcopy(payload['gamepad'])
        intervals = 1
        if (action and action.get('coordinated_velocity_controller')
                and 'feedback_frame' in action and not action.get('endpoint_contact_settling')
                and action.get('curvature_speed_phase') == 'straight'
                and not self.sim.navigation_contact_guard.contact_count):
            # Bound travel between path decisions. The motor and contact loops
            # still run at every normal interval, including during braking.
            speed = max(1., float(action.get('forward_speed_mm_s', 0.)))
            intervals = max(1, min(4, int(.30 / (speed * self.control_frame_period_s))))
        self._next_feedback_frame = self.frames + intervals
        if self._navigation_runtime is not None and enabled:
            self._navigation_runtime.after_input(payload)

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
        if method == 'set_passive_joint_scales':
            self._navigation_sample_time = None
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
                and self.frames >= self._next_feedback_frame and not self._pending_input):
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
                if self._navigation_runtime is not None:
                    self._navigation_runtime.before_control()
                p.update_control()
                if self._navigation_runtime is not None:
                    self._navigation_runtime.after_control()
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
                if p.auto_action and (s.navigation_contact_guard.contact_count
                                      or s.navigation_contact_guard.blocked_steps):
                    self._next_feedback_frame = min(self._next_feedback_frame, self.frames)
            s.step_count += 1
            self.last_advance_sim_s = max(0., float(s.data.time)-sim_before)
            self.last_step_wall_s = time.perf_counter()-start
            return None
        except BaseException:
            self.substeps, self.frames = previous_substeps, previous_frames
            raise

    def _navigation_observation(self):
        action = self.sim.physics_panel.auto_action
        if not action or not action.get('coordinated_velocity_controller'):
            self._navigation_sample_time = self._navigation_sample = None
            return None
        if self.sim._physics_steps_pending or self.frames < self._next_feedback_frame:
            return None
        if self._navigation_sample_time == self.data.time:
            return self._navigation_sample
        sample = self._measured_navigation_sample()
        self._navigation_sample_time = float(self.data.time)
        # Only transport the fields consumed by the coordinated tracker.
        keys = ('tip_position_jacobian_local', 'tip_angular_jacobian_local',
                'tip_feed_position_jacobian_local', 'tip_feed_angular_jacobian_local',
                'shape_site_keys', 'shape_offsets_mm', 'shape_positions_local_mm', 'shape_position_jacobians_local',
                'shape_feed_position_jacobians_local', 'shape_directions_local',
                'shape_angular_jacobians_local', 'shape_feed_angular_jacobians_local', 'tendon_response')
        self._navigation_sample = None if sample is None else {key: sample[key] for key in keys}
        if sample is not None and 'section_bend_deg' in sample:
            self._navigation_sample['section_bend_deg'] = sample['section_bend_deg']
        if sample is not None and 'relative_tip_velocity_local_mm_s' in sample:
            self._navigation_sample['relative_tip_velocity_local_mm_s'] = sample['relative_tip_velocity_local_mm_s']
        return self._navigation_sample

    def _measured_navigation_sample(self):
        if self._navigation_observer is None:
            if self.sim.navigation_contact_guard.progress_navigation:
                from mujoco_desktop_system.two_segment_tdcr_opencr.navigation_response import make_observer
                self._navigation_observer = make_observer(self)
            else:
                from two_segment_tdcr_opencr.coordinated_task_jacobian import CoordinatedTaskObserver
                self._navigation_observer = CoordinatedTaskObserver(self.sim.tendon_controller)
            self._navigation_dofs = np.r_[self._navigation_observer.dofs,
                                          self._navigation_observer.feed_dof]
        observer = self._navigation_observer
        observer.data = self.data
        # Fixed support contacts cannot change the motor/slider response.
        # Test the current Jacobian, independent of the previous row forces.
        needs_solve = self.sim.navigation_contact_guard._split_dynamics() and any(
            np.linalg.norm(observer.constraint_row(int(row), self._navigation_dofs)) >= 1e-12
            for row in self.data.contact.efc_address if row >= 0)
        if needs_solve:
            # step1 has refreshed the constraint rows, but their forces are from
            # the preceding solve. Evaluate this exact state on separate data.
            if self._navigation_scratch is None:
                self._navigation_scratch = mujoco.MjData(self.model)
            scratch = self._navigation_scratch
            if self.sim.navigation_contact_guard._prepared_is_current():
                # Reuse the worker's completed position/velocity stages only
                # while their cache is valid. Solve fresh forces on private
                # data; never pair the new contact rows with old row forces.
                mujoco.mj_copyData(scratch, self.model, self.data)
                mujoco.mj_forwardSkip(self.model, scratch, mujoco.mjtStage.mjSTAGE_VEL, 1)
            else:
                mujoco.mj_copyState(self.model, self.data, scratch, integration_spec())
                mujoco.mj_forward(self.model, scratch)
            observer.data = scratch
        return observer.sample()

    @property
    def navigation_feedback_due(self):
        return (self.last_advance_sim_s > 0 and not self.sim._physics_steps_pending
                and self.frames >= self._next_feedback_frame
                and bool((self.sim.physics_panel.auto_action or {}).get('coordinated_velocity_controller')))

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
            navigation_task_observation=self._navigation_observation(),
            ncon=int(d.ncon), wall_contact_count=len(wall_contacts), min_contact_dist=minimum,
            contact_force_norm=wall_force_norm, effective_timestep_s=float(m.opt.timestep),
            contact_force_sim_time_s=force_time,
            cadence_mode=getattr(getattr(s, '_manual_step_cadence', None), 'mode', 'fine'),
            frames=self.frames, substeps=self.substeps, step_count=s.step_count,
            panel_segments=deepcopy(s.physics_panel.segments),
            slider_command=s.physics_panel.slider_command, slider_val=s.physics_panel.slider_val,
            motor_command_values=s.get_motor_command_values(),
            tendon_vectors=s.tendon_controller.segment_vectors.copy(),
            passive_parameters=s.get_passive_joint_parameters(),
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
