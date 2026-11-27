"""Velocity feed control with bounded, transactional physics integration.

Automatic feed does not stop on geometric overlap or finite motion thresholds.
Actual numerical failures still roll back; manual geometric protection remains.
"""
import time
import mujoco
import numpy as np

from .navigation_contact_guard import NavigationContactGuard
from .navigation_contact_profile import recommended_contact_substeps, predicted_substep_motion_m

AUTO_FORWARD_SPEED_MM_S = 24.


class ResponsiveContactController(NavigationContactGuard):
    def __init__(self, model, data, *, project_state=None):
        super().__init__(model, data, project_state=project_state)
        self.forward_speed_m_s = .240
        self.contact_forward_speed_m_s = .080
        self.reverse_speed_m_s = .050
        self.free_lead_m = .004
        # Kp = 500 / 0.0015 N/m supplies 500 N at the bounded 1.5 mm contact
        # lead when stationary, also capped by the actuator's forward limit.
        self.contact_lead_m = .0015
        self.release_penetration_m = .00015
        self.release_force_n = 9.
        self.release_anchor_m = None
        self.release_clear_since_s = None
        self.resume_penetration_m = .00012
        self.resume_force_n = 7.2
        # None retains manual contact feedback; automatic navigation selects a
        # positive speed. Zero stops automatic feed without a contact retreat.
        self.constant_forward_speed_m_s = None
        self.progress_navigation = False
        self.velocity_feedforward = False
        self.velocity_servo_enabled = False
        self.velocity_integral_gain = 8000.  # N per metre of integrated speed error
        self.velocity_integral_force_n = 0.
        self.qvel_id = (int(model.jnt_dofadr[model.actuator_trnid[self.actuator_id, 0]])
                        if self.enabled else -1)
        self._warning_count = int(np.sum(data.warning.number))
        # contact.dist includes the flex collision shell. Overlap smaller than
        # that shell still leaves the capsule SURFACE on its original side of
        # the triangle mesh. A centre-only limit can permit visible intrusion.
        # Keep half the configured shell as surface clearance. Rigid sleeve
        # visual and collision envelopes agree; mesh approximation elsewhere
        # is still not an interior proof.
        # This is an integration bound, not an arrival test.
        shell = float(model.flex_radius[self.flex_id]) if self.enabled else 0.
        self.wall_surface_reserve_m = max(0., .5*shell)
        self.max_accepted_penetration_m = max(0., shell-self.wall_surface_reserve_m)
        self.max_geom_motion_m = (min(.00025, .5*self.wall_surface_reserve_m)
                                  if shell > 0. else .00025)
        self.max_geom_speed_m_s = 1.5
        self.stability_fault = None
        self.last_rejection = None
        self.budget_rejections = 0
        self.automatic_geometry_limits_enabled = False
        self._solved_wall_force_n = None
        self._solved_wall_force_time = None
        self._navigation_hold_since_s = None
        self.kinematic_update = None
        self.adaptive_contact_steps_enabled = False
        self.fixed_navigation_step = False
        self.last_planned_substeps = 1
        self.max_planned_substeps = 1
        self.planned_physics_steps = 0
        self.predicted_substep_motion_m = 0.
        self.fallback_timestep_s = None
        self.fallback_steps = 0
        self._navigation_solver_settings = None
        self._navigation_last_contact_s = None
        self._navigation_newton_until_s = None

    def _restore_navigation_solver(self):
        settings = getattr(self, '_navigation_solver_settings', None)
        if settings is not None:
            self.model.opt.solver, self.model.opt.tolerance = settings
        self._navigation_solver_settings = None
        self._navigation_last_contact_s = None
        self._navigation_newton_until_s = None

    def _prepare_navigation_solver(self):
        """Resolve loaded 2 ms steps accurately, retaining the free-motion cost.

        CG's small objective improvement can hide a residual large enough to
        shake the light active section. Tighten numerical accuracy in contact;
        if CG exhausts its existing iteration budget, use Newton for 100 ms.
        This changes no stiffness, damping, force limit or contact parameter.
        """
        if not (self.fixed_navigation_step and self.constant_forward_speed_m_s is not None):
            self._restore_navigation_solver()
            return
        opt = self.model.opt
        if self._navigation_solver_settings is None:
            self._navigation_solver_settings = (int(opt.solver), float(opt.tolerance))
        solver, tolerance = self._navigation_solver_settings
        now = float(self.data.time)
        if self.contact_count:
            self._navigation_last_contact_s = now
        loaded = (self._navigation_last_contact_s is not None
                  and now - self._navigation_last_contact_s < .1)
        if loaded:
            opt.tolerance = min(tolerance, 1e-14)
            fallback = (self._navigation_newton_until_s is not None
                        and now < self._navigation_newton_until_s)
            opt.solver = mujoco.mjtSolver.mjSOL_NEWTON if fallback else solver
        else:
            opt.solver, opt.tolerance = solver, tolerance

    def _split_dynamics(self):
        return (self.constant_forward_speed_m_s is not None
                and mujoco.get_mjcb_control() is None
                and self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4)

    def _geometric_limits_enabled(self):
        return self.enabled and (self.constant_forward_speed_m_s is None
                                 or self.automatic_geometry_limits_enabled)

    def _prepare_dynamics(self):
        if self.kinematic_update is not None:
            self.kinematic_update()
        if self._split_dynamics():
            # Full geometry/collision/velocity refresh, without solving the
            # same acceleration constraints again before the next step2.
            mujoco.mj_step1(self.model, self.data)
        else:
            mujoco.mj_forward(self.model, self.data)

    def refresh(self):
        """Refresh display/control geometry only when external state changed."""
        if not self._prepared_is_current():
            self._prepare_dynamics()
            self._remember_prepared()

    def _sample_solved_wall_force(self, stamp):
        # Sample BEFORE step1 rebuilds the contact array. The force belongs to
        # the last solved physical step, not the newly detected contact list.
        self._solved_wall_force_n = self._wall_normal_force(self._wall_contact_indices())
        self._solved_wall_force_time = stamp
        if (self._navigation_solver_settings is not None and self.contact_count
                and self.model.opt.solver == mujoco.mjtSolver.mjSOL_CG
                and np.max(self.data.solver_niter, initial=0) >= self.model.opt.iterations):
            self._navigation_newton_until_s = float(self.data.time) + .1

    def _wall_contact_indices(self):
        # MuJoCo exposes these as views of the existing contact array. Reading
        # them in one NumPy operation avoids rebuilding Python contact objects
        # for every wall triangle at every high-load subdivision.
        contacts = self.data.contact
        if hasattr(contacts, 'flex'):
            return np.flatnonzero(np.any(contacts.flex == self.flex_id, axis=1))
        # Keep lightweight/custom contact adapters compatible with the public
        # observation method; MuJoCo's native contact array uses the fast path.
        return np.asarray([i for i, contact in enumerate(contacts)
                           if self.flex_id in contact.flex], dtype=int)

    def _wall_penetration(self, indices):
        contacts = self.data.contact
        distances = (contacts.dist[indices] if hasattr(contacts, 'dist') else
                     np.asarray([contacts[int(i)].dist for i in indices]))
        return float(np.maximum(0., -distances).max(initial=0.))

    def _wall_normal_force(self, indices):
        if not len(indices):
            return 0.
        contacts = self.data.contact
        if not hasattr(contacts, 'efc_address'):
            force = 0.
            for index in indices:
                mujoco.mj_contactForce(self.model, self.data, int(index), self._force)
                force += max(0., float(self._force[0]))
            return force
        addresses = contacts.efc_address[indices]
        normal_only = (contacts.dim[indices] == 1) & (addresses >= 0)
        # For a one-dimensional frictionless contact the sole constraint
        # force is exactly its normal force, independent of cone type. Keep
        # MuJoCo's conversion for custom multi-dimensional contact models.
        force = float(np.maximum(0., self.data.efc_force[addresses[normal_only]]).sum())
        for index in indices[(contacts.dim[indices] != 1) & (addresses >= 0)]:
            mujoco.mj_contactForce(self.model, self.data, int(index), self._force)
            force += max(0., float(self._force[0]))
        return force

    def _stationary_hold_compensation(self, speed):
        """Match the last measured hold effort when the slide resumes motion."""
        stamp = self._solved_wall_force_time
        if (not self.fixed_navigation_step or not self.velocity_servo_enabled or self.stability_fault
                or self._navigation_hold_since_s is None or stamp is None
                or stamp < self._navigation_hold_since_s - 1e-12
                or not 0. <= self.data.time - stamp <= self.model.opt.timestep + 1e-12):
            return 0.
        wall_force = self._solved_wall_force_n
        velocity = float(self.data.qvel[self.qvel_id])
        held = float(self.data.actuator_force[self.actuator_id])
        if (wall_force is None or not 0. <= wall_force < self.release_force_n
                or not self.penetration_m <= self.release_penetration_m
                or not abs(velocity) < .001 or not np.isfinite(held)):
            return 0.
        kv = -float(self.model.actuator_biasprm[self.actuator_id, 2])
        return float(np.clip(held - kv * (speed - velocity), 0., self.release_force_n))

    def set_constant_forward_speed(self, speed_mm_s, *, entering_navigation=False):
        speed = None if speed_mm_s is None else float(speed_mm_s) / 1000.
        recovery = bool(self.progress_navigation)
        if speed is not None and (not np.isfinite(speed) or speed < (-.008 if recovery else 0.)):
            raise ValueError('Navigation speed is outside the permitted forward/recovery range')
        previous = self.constant_forward_speed_m_s
        if speed is not None and speed < 0.:
            if entering_navigation or previous is None or previous >= 0.:
                self.set_constant_forward_speed(0., entering_navigation=True)
            self.constant_forward_speed_m_s = speed
            self._navigation_hold_since_s = None
            return
        if previous is not None and previous < 0.:
            self.constant_forward_speed_m_s = 0.
            entering_navigation = True
        if speed is None:
            self._restore_navigation_solver()
        if entering_navigation or speed != self.constant_forward_speed_m_s:
            previous = self.constant_forward_speed_m_s
            if (speed is None) != (self.constant_forward_speed_m_s is None):
                self.invalidate()
                self._solved_wall_force_n = self._solved_wall_force_time = None
            reset_reference = self.constant_forward_speed_m_s in (None,0.) or speed in (None,0.)
            self.constant_forward_speed_m_s = speed
            self.release_anchor_m = self.release_clear_since_s = None
            if entering_navigation or reset_reference:
                self.velocity_integral_force_n = (
                    self._stationary_hold_compensation(speed)
                    if self.enabled and not entering_navigation and previous == 0. and speed else 0.)
                self.command = float(self.data.qpos[self.qpos_id]) if self.enabled else 0.
                if self.enabled:
                    self.data.ctrl[self.actuator_id] = self.command
            elif not recovery and self.fixed_navigation_step and speed <= .5 * previous and self.velocity_integral_force_n > 0.:
                # A large speed cut unloads stored thrust. Small corrections
                # must preserve the thrust supporting a sustained axial load.
                self.velocity_integral_force_n *= speed / previous
            self._navigation_hold_since_s = (float(self.data.time) if speed == 0. and
                (entering_navigation or (self.fixed_navigation_step and self.velocity_servo_enabled)) else None)

    def reset(self):
        self._restore_navigation_solver()
        super().reset()
        self.velocity_integral_force_n = 0.
        self.release_anchor_m = None
        self.release_clear_since_s = None
        self._warning_count = int(np.sum(self.data.warning.number))
        self.stability_fault = None
        self.last_rejection = None
        self.budget_rejections = 0
        self._solved_wall_force_n = self._solved_wall_force_time = None
        self._navigation_hold_since_s = None
        self.last_planned_substeps = self.max_planned_substeps = 1
        self.fixed_navigation_step = False
        self.planned_physics_steps = 0
        self.predicted_substep_motion_m = 0.
        self.fallback_steps = 0

    def observe(self):
        self.contact_count = 0
        self.penetration_m = 0.
        self.normal_force_n = 0.
        if not self.enabled:
            return
        indices = self._wall_contact_indices()
        self.contact_count = len(indices)
        self.penetration_m = self._wall_penetration(indices)
        if self._split_dynamics():
            self.normal_force_n = self._solved_wall_force_n or 0.
        else:
            self.normal_force_n = self._wall_normal_force(indices)
        self.peak_penetration_m = max(self.peak_penetration_m,self.penetration_m)
        if self.constant_forward_speed_m_s is not None:
            self.release_anchor_m = self.release_clear_since_s = None
            self.phase = 'wall_contact' if self.contact_count else 'clear'
            return
        overloaded = self.penetration_m > self.release_penetration_m or self.normal_force_n > self.release_force_n
        if overloaded and self.release_anchor_m is None:
            self.release_anchor_m = max(0., float(self.data.qpos[self.qpos_id]) - .0004)
            self.release_clear_since_s = None
        if self.release_anchor_m is not None:
            relieved = self.penetration_m <= self.resume_penetration_m and self.normal_force_n <= self.resume_force_n
            if relieved:
                if self.release_clear_since_s is None:
                    self.release_clear_since_s = float(self.data.time)
                if self.data.time - self.release_clear_since_s >= .008:
                    self.release_anchor_m = None
                    self.release_clear_since_s = None
                    self.command = float(self.data.qpos[self.qpos_id])
            else:
                self.release_clear_since_s = None
        self.phase = ('wall_backoff' if self.release_anchor_m is not None else
                      'wall_slow' if self.contact_count else 'clear')

    def target(self, requested_step_m, elapsed_s):
        if not self.enabled:
            return self.command
        self.observe()
        actual = float(self.data.qpos[self.qpos_id])
        if self.constant_forward_speed_m_s is not None:
            # Advance once per physics step, never per display/control callback.
            return self.command
        speed = (self.forward_speed_m_s if self.phase == 'clear'
                 else self.contact_forward_speed_m_s)
        elapsed_s = max(0., float(elapsed_s))
        step = float(np.clip(requested_step_m, -self.reverse_speed_m_s*elapsed_s, speed*elapsed_s))
        lead = self.free_lead_m if self.phase == 'clear' else self.contact_lead_m
        if self.phase == 'wall_backoff':
            if self.release_anchor_m is None:
                self.release_anchor_m = max(0., actual - .0004)
            self.command = min(actual, self.release_anchor_m)
        elif abs(requested_step_m) < 1e-12:
            self.command = actual
        else:
            if (self.command-actual)*step < 0:
                self.command = actual
            self.command = float(np.clip(self.command+step,actual-lead,actual+lead))
        self.command = float(np.clip(self.command,*self.model.actuator_ctrlrange[self.actuator_id]))
        return self.command

    def _apply_velocity_servo(self, actual):
        """PI velocity feedback through the existing physical slide actuator."""
        aid = self.actuator_id
        velocity = float(self.data.qvel[self.qvel_id])
        desired = self.constant_forward_speed_m_s
        kp = float(self.model.actuator_gainprm[aid, 0])
        kv = -float(self.model.actuator_biasprm[aid, 2])
        low, high = self.model.actuator_forcerange[aid]
        error = desired - velocity
        if self.progress_navigation and desired < 0. and error > max(.010, .25*abs(desired)):
            self.velocity_integral_force_n = max(0., self.velocity_integral_force_n)
        if desired >= 0. and self.fixed_navigation_step and -error > max(.010, .25 * abs(desired)):
            # After a release, let the actuator brake actual overspeed. Ignore
            # small tracking ripple within 25% of the target or 10 mm/s.
            self.velocity_integral_force_n = min(0., self.velocity_integral_force_n)
        candidate = self.velocity_integral_force_n + self.velocity_integral_gain * error * self.model.opt.timestep
        if not self.progress_navigation and self.fixed_navigation_step and self.normal_force_n > self.release_force_n and error > 0.:
            # A loaded wall must not wind up more forward thrust during a
            # stall. Negative integral can still unwind toward zero.
            candidate = min(candidate, max(0., self.velocity_integral_force_n))
        demand = kv * error + candidate
        # Integrate load compensation only while unsaturated, or when the error
        # unwinds saturation. Pausing/resetting also clears this stored effort.
        if low <= demand <= high or (demand > high and error < 0.) or (demand < low and error > 0.):
            self.velocity_integral_force_n = float(np.clip(candidate, low, high))
        effort = float(np.clip(kv * error + self.velocity_integral_force_n, low, high))
        # Invert the existing position-actuator law F=kp*(ctrl-q)-kv*qvel.
        # Only ctrl is written; MuJoCo integrates actual position and velocity.
        self.command = float(np.clip(actual + (effort + kv * velocity) / kp,
                                     *self.model.actuator_ctrlrange[aid]))
        self.data.ctrl[aid] = self.command

    def before_step(self):
        """Unload to a fixed anchor; do not move it backward every physics step."""
        if not self.enabled:
            return
        self.observe()
        self._prepare_navigation_solver()
        actual = float(self.data.qpos[self.qpos_id])
        if self.constant_forward_speed_m_s is not None:
            if self.progress_navigation and self.constant_forward_speed_m_s < 0.:
                self._apply_velocity_servo(actual)
                return
            if self.constant_forward_speed_m_s > 0.:
                if self.velocity_servo_enabled:
                    self._apply_velocity_servo(actual)
                    return
                kp = float(self.model.actuator_gainprm[self.actuator_id, 0])
                max_force = float(self.model.actuator_forcerange[self.actuator_id, 1])
                # Bounded reference lead prevents accumulated position demand
                # after a stall; it can develop the configured static force cap.
                lead = max_force / kp
                self.command = float(np.clip(
                    self.command + self.constant_forward_speed_m_s * self.model.opt.timestep,
                    actual, actual + lead))
                self.command = float(np.clip(self.command, *self.model.actuator_ctrlrange[self.actuator_id]))
                # Existing actuator damping closes the velocity loop. This
                # feedforward sets its velocity reference instead of zero.
                kv = -float(self.model.actuator_biasprm[self.actuator_id,2])
                offset = kv*self.constant_forward_speed_m_s/kp if self.velocity_feedforward else 0.
                self.data.ctrl[self.actuator_id] = np.clip(self.command+offset,
                    *self.model.actuator_ctrlrange[self.actuator_id])
            return
        requested = float(self.data.ctrl[self.actuator_id])
        if self.phase == 'wall_backoff':
            requested = min(requested, actual, self.release_anchor_m)
        else:
            lead = self.contact_lead_m if self.contact_count else self.free_lead_m
            requested = min(requested, actual + lead)
        self.data.ctrl[self.actuator_id] = np.clip(requested, *self.model.actuator_ctrlrange[self.actuator_id])

    def _stable_trial(self, dt, depth=0, _saved_state=None):
        if depth and self._deadline is not None and time.perf_counter() >= self._deadline:
            self.budget_exhausted = True
            return False
        m, d = self.model, self.data
        if float(m.opt.timestep) != dt:
            m.opt.timestep = dt
            # Contact reference acceleration depends on timestep (refsafe).
            self._prepare_dynamics()
        state = _saved_state
        if state is None:
            state = np.empty(self._state_size)
            mujoco.mj_getState(m, d, state, self._state_spec)
        feedback = (self.command, self.velocity_integral_force_n,
                    self.release_anchor_m, self.release_clear_since_s,
                    self._solved_wall_force_n, self._solved_wall_force_time)
        geometric_limits = self._geometric_limits_enabled()
        endpoints = self._capsule_endpoints() if geometric_limits else None
        warnings = d.warning.number.copy()
        start_time = float(d.time)
        can_refine = (not self.fixed_navigation_step and self.fallback_timestep_s is not None
                      and self.fallback_timestep_s > 0. and dt > self.fallback_timestep_s + 1e-12)
        old_penetration = (self._wall_penetration(self._wall_contact_indices())
                           if can_refine else 0.)
        self.before_step()
        # Position and velocity stages are current from the preceding forward.
        # Controls/applied forces are evaluated anew by step2.
        if mujoco.get_mjcb_control() is None and m.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4:
            mujoco.mj_step2(m, d)
        else:
            mujoco.mj_step(m, d)
        if self._split_dynamics():
            self._sample_solved_wall_force(start_time)
        if self.project_state is not None:
            self.project_state(d)
        finite = np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
        if finite:
            self._prepare_dynamics()
        motion = (float(np.max(np.linalg.norm(self._capsule_endpoints()-endpoints, axis=1), initial=0.))
                  if finite and geometric_limits else 0.)
        indices = self._wall_contact_indices()
        peak = self._wall_penetration(indices)
        warning = not np.array_equal(warnings, d.warning.number)
        clock_ok = abs(float(d.time)-start_time-dt) < 1e-9
        motion_limit = min(self.max_geom_motion_m, self.max_geom_speed_m_s*dt)
        refine_contact = (can_refine
                          and peak > min(.00075, max(.0001, self.wall_surface_reserve_m))
                          and peak > old_penetration + .000025)
        valid = (finite and not warning and clock_ok and not refine_contact and (not geometric_limits or
                 (motion <= motion_limit and peak <= self.max_accepted_penetration_m)))
        self.max_trial_penetration_m = max(self.max_trial_penetration_m, peak)
        if valid:
            self.peak_penetration_m = max(self.peak_penetration_m, peak)
            return True
        self.rejected_steps += 1
        if refine_contact and depth == 0:
            self.fallback_steps += 1
        self.last_rejection = ('numerical_warning' if warning or not finite or not clock_ok else
                               'contact_resolution' if refine_contact else
                               'motion_jump' if motion > motion_limit else 'wall_overlap')

        def restore():
            mujoco.mj_setState(m, d, state, self._state_spec)
            (self.command, self.velocity_integral_force_n,
             self.release_anchor_m, self.release_clear_since_s,
             self._solved_wall_force_n, self._solved_wall_force_time) = feedback
            self._prepare_dynamics()

        # In fixed-step navigation the enclosing interval owns the one rollback.
        if self.fixed_navigation_step:
            return False
        restore()
        if depth < 4 and not warning and finite and clock_ok:
            self.subdivisions += 1
            if self._stable_trial(dt/2, depth+1) and self._stable_trial(dt/2, depth+1):
                return True
            # A rejected second half must also undo its accepted first half.
            restore()
        return False

    def _planned_substeps(self, dt):
        """Resolve a high axial load before integration, without retreating.

        This estimate covers axial acceleration, not every articulated motion.
        It reduces collision overshoot; independent outlet checks remain needed.
        """
        if not self.adaptive_contact_steps_enabled or self.constant_forward_speed_m_s is None:
            return 1
        aid = self.actuator_id
        velocity = float(self.data.qvel[self.qvel_id])
        kp = float(self.model.actuator_gainprm[aid, 0])
        kv = -float(self.model.actuator_biasprm[aid, 2])
        low, high = self.model.actuator_forcerange[aid]
        if self.velocity_servo_enabled and self.constant_forward_speed_m_s > 0.:
            error = self.constant_forward_speed_m_s-velocity
            demand = kv*error+self.velocity_integral_force_n+self.velocity_integral_gain*error*dt
        else:
            # A stopped robot still needs fine contact integration when the
            # fixed slide anchor carries load. Do not update its PI integral.
            demand = kp*(self.data.ctrl[aid]-self.data.qpos[self.qpos_id])-kv*velocity
        force = max(abs(float(self.data.actuator_force[aid])), abs(float(np.clip(demand, low, high))))
        # dof_M0 is the model's reference inertia, not the current constrained
        # effective mass. The smaller probe mass is a conservative axial proxy.
        mass = min(.419, max(1e-6, float(self.model.dof_M0[self.qvel_id])))
        values = dict(step_s=dt, force_n=force, speed_m_s=abs(velocity), effective_mass_kg=mass)
        if not all(np.isfinite(value) for value in values.values()):
            return 16  # The normal numerical-state validation reports failure.
        count = recommended_contact_substeps(**values)
        self.predicted_substep_motion_m = predicted_substep_motion_m(substeps=count, **values)
        return count

    def _planned_interval(self, dt, count):
        state = np.empty(self._state_size)
        mujoco.mj_getState(self.model, self.data, state, self._state_spec)
        feedback = (self.command, self.velocity_integral_force_n,
                    self.release_anchor_m, self.release_clear_since_s,
                    self._solved_wall_force_n, self._solved_wall_force_time)
        def restore():
            mujoco.mj_setState(self.model, self.data, state, self._state_spec)
            (self.command, self.velocity_integral_force_n,
             self.release_anchor_m, self.release_clear_since_s,
             self._solved_wall_force_n, self._solved_wall_force_time) = feedback
            self._prepare_dynamics()
        # Finish one base interval before yielding to the GUI. Returning only
        # half of it would desynchronise the feed PI and navigation clock.
        try:
            for _ in range(count):
                self.planned_physics_steps += 1
                if not self._stable_trial(dt/count, _saved_state=state if count == 1 else None):
                    restore()
                    return False
        except Exception:
            # A callback/solver exception must not leave earlier substeps or
            # their accumulated PI demand published as a complete interval.
            restore()
            raise
        return True

    def step(self, *, deadline=None):
        if not self.enabled:
            mujoco.mj_step(self.model, self.data)
            return True
        if not self._geometric_limits_enabled() and self.stability_fault in (
            'wall_overlap', 'motion_jump', 'unresolved_wall_overlap', 'unresolved_motion_jump'
        ):
            self.stability_fault = self.last_rejection = None
            self.blocked_steps = self.budget_rejections = 0
        if self.stability_fault:
            self.blocked_steps += 1
            return False
        dt = float(self.model.opt.timestep)
        self._deadline = deadline
        self.budget_exhausted = False
        try:
            if not self._prepared_is_current():
                self._prepare_dynamics()
            self.last_planned_substeps = 1 if self.fixed_navigation_step else self._planned_substeps(dt)
            self.max_planned_substeps = max(self.max_planned_substeps, self.last_planned_substeps)
            accepted = self._planned_interval(dt, self.last_planned_substeps)
            if (not self.fixed_navigation_step and not accepted and not self.budget_exhausted
                    and self.fallback_timestep_s
                    and dt > self.fallback_timestep_s + 1e-12):
                # Failed trials already rolled back the entire interval. Retry
                # it transactionally with steps no larger than the fine limit.
                # Keep total duration exact, even for .5 / .2 ms = 2.5.
                self.fallback_steps += 1
                count = int(np.ceil(dt/self.fallback_timestep_s - 1e-10))
                accepted = self._planned_interval(dt, count)
            if accepted:
                self.blocked_steps = 0
                self.budget_rejections = 0
            elif self.budget_exhausted:
                self.budget_rejections += 1
                # Do not retry an unresolvable physical interval forever in
                # the 8 ms GUI budget. Yield twice, then expose a paused state.
                if self.budget_rejections >= 3:
                    self.stability_fault = 'unresolved_' + (self.last_rejection or 'invalid_step')
                    self.budget_exhausted = False
                    self.blocked_steps += 1
            elif not self.budget_exhausted:
                self.blocked_steps += 1
                self.stability_fault = self.last_rejection or 'invalid_step'
                if self.fixed_navigation_step:
                    self.stability_fault = f'fixed_navigation_step_{dt*1000:g}ms_{self.stability_fault}'
            self.observe()
            return accepted
        finally:
            if float(self.model.opt.timestep) != dt:
                self.model.opt.timestep = dt
                self._prepare_dynamics()
            self._remember_prepared()

    def status(self):
        result = super().status()
        result['controller'] = 'continuous_contact_feedback'
        result['hard_penetration_bound_enforced'] = self._geometric_limits_enabled()
        result['stability_fault'] = self.stability_fault
        result['fixed_navigation_step'] = self.fixed_navigation_step
        result['last_rejection'] = self.last_rejection
        result['fine_step_fallbacks'] = self.fallback_steps
        result['integration_budget_retries'] = self.budget_rejections
        result['adaptive_contact_steps_enabled'] = self.adaptive_contact_steps_enabled
        result['planned_substeps'] = self.last_planned_substeps
        result['maximum_planned_substeps'] = self.max_planned_substeps
        result['planned_physics_steps'] = self.planned_physics_steps
        result['predicted_axial_substep_motion_mm'] = self.predicted_substep_motion_m*1000.
        result['accepted_penetration_limit_mm'] = self.max_accepted_penetration_m*1000
        result['wall_surface_reserve_mm'] = self.wall_surface_reserve_m*1000
        result['normal_force_sample_time_s'] = self._solved_wall_force_time
        result['release_penetration_mm'] = self.release_penetration_m*1000
        result['contact_lead_mm'] = self.contact_lead_m*1000
        result['release_force_n'] = self.release_force_n
        result['free_forward_speed_mm_s'] = self.forward_speed_m_s*1000
        result['contact_forward_speed_mm_s'] = self.contact_forward_speed_m_s*1000
        result['constant_forward_feed'] = self.constant_forward_speed_m_s is not None
        result['commanded_forward_speed_mm_s'] = (None if self.constant_forward_speed_m_s is None
                                                  else self.constant_forward_speed_m_s * 1000.)
        if self.constant_forward_speed_m_s is not None:
            result['controller'] = 'constant_forward_feed'
        if self.enabled:
            result['measured_forward_speed_mm_s'] = float(self.data.qvel[self.qvel_id]) * 1000.
            result['feed_force_n'] = float(self.data.actuator_force[self.actuator_id])
            result['feed_force_limit_n'] = float(self.model.actuator_forcerange[self.actuator_id, 1])
        if self.velocity_servo_enabled and self.constant_forward_speed_m_s is not None:
            result['controller'] = 'closed_loop_feed_velocity'
            result['velocity_integral_force_n'] = self.velocity_integral_force_n
        return result
