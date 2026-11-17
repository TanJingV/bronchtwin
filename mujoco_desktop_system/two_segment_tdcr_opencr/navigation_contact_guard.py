"""Whole-robot wall-contact feedback for the existing insertion actuator.

Limits actuator demands and rejects unsafe numerical integration trials.
Rejected trials are subdivided; a step that still cannot satisfy the wall
envelope is not committed. This is not proof that a route is traversable.
"""
from __future__ import annotations

import mujoco
import numpy as np
import time


class NavigationContactGuard:
    def __init__(self, model, data, *, project_state=None):
        self.model, self.data = model, data
        self.project_state = project_state
        self.flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, "bronchial_wall_nonconvex")
        self.actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_slid_M")
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slid_M")
        self.qpos_id = int(model.jnt_qposadr[joint]) if joint >= 0 else -1
        self.forward_speed_m_s = .020
        self.reverse_speed_m_s = .012
        self.free_lead_m = .0015  # 12 N static at the original 8000 N/m gain
        self.contact_lead_m = .00025
        self.release_until_s = 0.
        self.peak_penetration_m = 0.
        self.penetration_m = 0.
        self.contact_count = 0
        self.normal_force_n = 0.
        self.phase = "clear"
        self.command = float(data.qpos[self.qpos_id]) if joint >= 0 else 0.
        self.enabled = self.flex_id >= 0 and self.actuator_id >= 0 and joint >= 0
        # Resolve wall forces before the penetration budget is exhausted.
        # Keep MuJoCo's positive-solref lower bound of two base time steps.
        if self.enabled and model.flex_solref[self.flex_id, 0] > 0:
            model.flex_solref[self.flex_id, 0] = max(
                2*float(model.opt.timestep), min(.001, model.flex_solref[self.flex_id, 0]))
        self._force = np.zeros(6)
        self.rejected_steps = 0
        self.subdivisions = 0
        self.blocked_steps = 0
        self.max_trial_penetration_m = 0.
        self.max_accepted_penetration_m = .0004
        self.max_geom_motion_m = .00025
        self._state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
        self._state_size = mujoco.mj_stateSize(model, self._state_spec)
        self._collision_geoms = np.array([i for i in range(model.ngeom)
            if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_CAPSULE
            and model.geom_contype[i] & 1], dtype=int)
        self._prepared_state = None
        self._deadline = None
        self.budget_exhausted = False

    def invalidate(self):
        """Call after changing model parameters beyond the cached UI controls."""
        self._prepared_state = None

    def _cache_inputs(self):
        # These inputs determine position/velocity stages. Controls and
        # applied forces are deliberately excluded: mj_step2 recomputes them.
        m, d = self.model, self.data
        return (d.qpos, d.qvel, d.act, d.mocap_pos, d.mocap_quat, d.eq_active,
                m.dof_armature, m.dof_damping, m.jnt_stiffness,
                m.dof_frictionloss, m.dof_solref, m.dof_solimp,
                m.eq_data, m.eq_solref, m.eq_solimp,
                m.body_pos, m.body_quat, m.flex_solref, m.flex_solimp,
                np.array([d.time, m.opt.timestep, m.opt.integrator,
                          m.opt.impratio, m.opt.solver, m.opt.cone,
                          m.opt.iterations, m.opt.tolerance]))

    def _remember_prepared(self):
        self._prepared_state = self._packed_cache_inputs()

    def _packed_cache_inputs(self):
        # mjModel/mjData array layouts are fixed for this guard's lifetime.
        # One contiguous comparison avoids a Python/NumPy dispatch per field.
        # Float64 represents the only integer field (byte eq_active) exactly;
        # array_equal retains the original NaN and signed-zero behavior.
        return np.concatenate(tuple(value.ravel() for value in self._cache_inputs()))

    def _prepared_is_current(self):
        return (self._prepared_state is not None
                and mujoco.get_mjcb_control() is None
                and self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4
                and np.array_equal(self._prepared_state, self._packed_cache_inputs()))

    def reset(self):
        self._prepared_state = None
        self.release_until_s = 0.
        self.peak_penetration_m = 0.
        self.command = float(self.data.qpos[self.qpos_id]) if self.enabled else 0.
        self.phase = "clear"
        self.rejected_steps = self.subdivisions = self.blocked_steps = 0
        self.max_trial_penetration_m = 0.

    def observe(self):
        self.contact_count = 0
        self.penetration_m = 0.
        self.normal_force_n = 0.
        if not self.enabled:
            return
        for index, contact in enumerate(self.data.contact):
            if self.flex_id not in contact.flex:
                continue
            self.contact_count += 1
            self.penetration_m = max(self.penetration_m, -float(contact.dist))
            mujoco.mj_contactForce(self.model, self.data, index, self._force)
            self.normal_force_n += max(0., float(self._force[0]))
        self.peak_penetration_m = max(self.peak_penetration_m, self.penetration_m)
        if self.penetration_m > .00015 or self.normal_force_n > 6.:
            self.release_until_s = max(self.release_until_s, self.data.time + .08)
        self.phase = ("wall_backoff" if self.data.time < self.release_until_s else
                      "wall_slow" if self.contact_count else "clear")

    def target(self, requested_step_m, elapsed_s):
        """Bound feed by simulated time, contact feedback and servo lead."""
        if not self.enabled:
            return self.command
        self.observe()
        actual = float(self.data.qpos[self.qpos_id])
        dt = max(0., float(elapsed_s))
        requested = float(requested_step_m)
        speed = self.forward_speed_m_s if self.phase == "clear" else .004
        step = float(np.clip(requested, -self.reverse_speed_m_s*dt, speed*dt))
        lead = self.free_lead_m if self.phase == "clear" else self.contact_lead_m
        if self.phase == "wall_backoff":
            self.command = actual - .0004
        elif abs(requested) < 1e-12:
            self.command = actual  # discard stored compression when stopped
        else:
            if (self.command - actual)*step < 0:
                self.command = actual
            self.command = np.clip(self.command + step, actual-lead, actual+lead)
        self.command = float(np.clip(self.command, *self.model.actuator_ctrlrange[self.actuator_id]))
        return self.command

    def before_step(self):
        """React to contacts between display frames, including passive links."""
        if not self.enabled:
            return
        self.observe()
        actual = float(self.data.qpos[self.qpos_id])
        requested = float(self.data.ctrl[self.actuator_id])
        if self.phase == "wall_backoff":
            requested = min(requested, actual-.0004)
        elif self.contact_count:
            requested = min(requested, actual+self.contact_lead_m)
        else:
            requested = min(requested, actual+self.free_lead_m)
        self.data.ctrl[self.actuator_id] = np.clip(requested, *self.model.actuator_ctrlrange[self.actuator_id])

    def status(self):
        self.observe()
        return {"phase": self.phase, "contact_count": self.contact_count,
                "penetration_mm": self.penetration_m*1000,
                "peak_penetration_mm": self.peak_penetration_m*1000,
                "normal_force_n": self.normal_force_n,
                "blocked_steps": self.blocked_steps, "rejected_steps": self.rejected_steps,
                "subdivisions": self.subdivisions,
                "budget_exhausted": self.budget_exhausted,
                "max_trial_penetration_mm": self.max_trial_penetration_m*1000,
                "completion_safe": self.peak_penetration_m <= self.max_accepted_penetration_m + 1e-12 and self.phase != "wall_backoff" and self.blocked_steps == 0}

    def _capsule_endpoints(self):
        ids = self._collision_geoms
        axis = self.data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
        half = self.model.geom_size[ids, 1, None]*axis
        return np.concatenate([self.data.geom_xpos[ids]-half, self.data.geom_xpos[ids]+half])

    def _trial(self, dt, depth):
        if depth and self._deadline is not None and time.perf_counter() >= self._deadline:
            self.budget_exhausted = True
            return False
        state = np.empty(self._state_size)
        mujoco.mj_getState(self.model, self.data, state, self._state_spec)
        old_endpoints = self._capsule_endpoints()
        self.model.opt.timestep = dt
        if depth == 0 and mujoco.get_mjcb_control() is None and self.model.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4:
            # The preceding committed trial already ran mj_forward. Reuse
            # its position/velocity stages, then solve NEW actuator forces.
            mujoco.mj_step2(self.model, self.data)
        else:
            mujoco.mj_step(self.model, self.data)
        if self.project_state is not None:
            self.project_state(self.data)
        mujoco.mj_forward(self.model, self.data)
        peak = max((max(0., -float(c.dist)) for c in self.data.contact
                    if self.flex_id in c.flex), default=0.)
        self.max_trial_penetration_m = max(self.max_trial_penetration_m, peak)
        finite = np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()
        motion = np.max(np.linalg.norm(self._capsule_endpoints()-old_endpoints, axis=1), initial=0.)
        if finite and peak <= self.max_accepted_penetration_m and motion <= self.max_geom_motion_m:
            return True
        self.rejected_steps += 1
        mujoco.mj_setState(self.model, self.data, state, self._state_spec)
        mujoco.mj_forward(self.model, self.data)
        if depth < 4 and finite:
            self.subdivisions += 1
            if self._trial(dt/2, depth+1) and self._trial(dt/2, depth+1):
                return True
            # Either both half-steps commit, or restore the entire interval.
            mujoco.mj_setState(self.model, self.data, state, self._state_spec)
            mujoco.mj_forward(self.model, self.data)
        return False

    def step(self, *, deadline=None):
        """Advance one physical interval, or explicitly report blocked motion.

        Snapshot includes velocities, forces, warmstart and plugin state.
        Model time advances only for accepted steps; failure is never counted
        as successful progress or as simulated elapsed time.
        """
        if not self.enabled:
            mujoco.mj_step(self.model, self.data)
            return True
        dt = float(self.model.opt.timestep)
        self._deadline = deadline
        self.budget_exhausted = False
        try:
            # Callers can enforce the base guide before entering this step.
            # Refresh collision caches so the snapshot and endpoints agree.
            if not self._prepared_is_current():
                mujoco.mj_forward(self.model, self.data)
            self.before_step()
            accepted = self._trial(dt, 0)
            if not accepted:
                if not self.budget_exhausted:
                    self.blocked_steps += 1
                self.release_until_s = self.data.time + .08
                self.data.ctrl[self.actuator_id] = max(0., float(self.data.qpos[self.qpos_id])-.0004)
            else:
                self.blocked_steps = 0
            self.observe()
            self._remember_prepared()
            return accepted
        finally:
            self.model.opt.timestep = dt
