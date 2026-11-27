"""Keep one control period across manual adaptive steps and fixed-step navigation."""
import math

import numpy as np


class ManualStepCadence:
    def __init__(self, fine_timestep_s, control_period_s, *,
                 free_timestep_s=.002, return_timestep_s=.001, contact_timestep_s=None):
        self.fine_timestep_s = float(fine_timestep_s)
        self.control_period_s = float(control_period_s)
        self.free_timestep_s = max(self.fine_timestep_s, float(free_timestep_s))
        self.return_timestep_s = max(self.fine_timestep_s, float(return_timestep_s))
        self.contact_timestep_s = (None if contact_timestep_s is None else
                                   float(contact_timestep_s))
        steps = (self.fine_timestep_s, self.return_timestep_s, self.free_timestep_s)
        if self.contact_timestep_s is not None:
            if self.contact_timestep_s < self.fine_timestep_s:
                raise ValueError('Contact interval must be at least the fine interval')
            steps += (self.contact_timestep_s,)
        if any(not math.isfinite(value) or value <= 0
               for value in (*steps, self.control_period_s)):
            raise ValueError('Physics intervals must be positive and finite')
        for step in steps:
            ratio = self.control_period_s / step
            if not math.isclose(ratio, round(ratio), rel_tol=0., abs_tol=1e-9):
                raise ValueError('The control period must contain whole physics steps')
        self.previous_targets = None
        self.return_until_s = -math.inf
        self.last_sim_time = None
        self.contact_release_s = None
        self.mode = 'fine'
        self._settled_start_s = None
        self._settled_qpos_ids = None
        self._settled_dof_ids = None
        self.fine_until_s = -math.inf
        self._last_fallback_steps = 0
        self._alignment_tail = False

    def _difficult_contact(self, sim, indices, now):
        guard, data = sim.navigation_contact_guard, sim.data
        penetration = max(0., -float(np.min(data.contact.dist[indices]))) if len(indices) else 0.
        iterations = int(np.max(data.solver_niter, initial=0))
        fallbacks = getattr(guard, 'fallback_steps', 0)
        penetration_limit = min(.00075, max(.0001, getattr(guard, 'wall_surface_reserve_m', .00075)))
        difficult = (penetration >= penetration_limit or bool(guard.stability_fault)
                     or iterations >= int(sim.model.opt.iterations)
                     or fallbacks > self._last_fallback_steps)
        self._last_fallback_steps = fallbacks
        if difficult:
            self.fine_until_s = now + .04
        return now < self.fine_until_s

    def _neutral_is_settled(self, sim, targets, now):
        """Use the existing free interval after a genuinely straight, quiet return.

        The initial/return 120 ms remains fine. Check individual joints too:
        opposing bends must not qualify just because their sum is near zero.
        Unknown layouts retain the original conservative neutral interval.
        """
        if (np.any(np.abs(targets) > 1e-8) or now < self.return_until_s
                or now < self._settled_start_s + .12):
            return False
        if self._settled_qpos_ids is None:
            m = sim.model
            groups = [[j for j in range(getattr(m, 'njnt', 0))
                       if (m.joint(j).name or '').startswith(f'section_{section}_joint_')]
                      for section in (1, 2)]
            joints = groups[0] + groups[1]
            if not groups[0] or len(groups[0]) != len(groups[1]) or len(groups[0]) % 2:
                self._settled_qpos_ids = np.empty(0, dtype=int)
                return False
            self._settled_qpos_ids = np.asarray([m.jnt_qposadr[j] for j in joints], dtype=int)
            self._settled_dof_ids = np.asarray([m.jnt_dofadr[j] for j in joints], dtype=int)
        if not self._settled_qpos_ids.size:
            return False
        position = sim.data.qpos[self._settled_qpos_ids]
        velocity = sim.data.qvel[self._settled_dof_ids]
        return bool(np.max(np.abs(velocity)) < math.radians(1.)
                    and np.max(np.abs(position)) < math.radians(.1)
                    and np.max(np.linalg.norm(position.reshape(2, -1, 2).sum(axis=1), axis=1))
                    < math.radians(.2))

    def prepare(self, sim):
        """Select an integration interval without editing state or commands."""
        panel = sim.physics_panel
        if panel is None:
            return
        now = float(sim.data.time)
        if self.last_sim_time is None or now < self.last_sim_time - 1e-12:
            self._settled_start_s = now
        if self.last_sim_time is not None and now < self.last_sim_time - 1e-12:
            self.previous_targets = None
            self.return_until_s = -math.inf
            self.fine_until_s = -math.inf
            self._last_fallback_steps = 0
            self._alignment_tail = False
        self.last_sim_time = now
        guard = sim.navigation_contact_guard
        regularizer = sim.contact_regularizer
        old_step = float(sim.model.opt.timestep)
        if self.contact_release_s is None:
            self.contact_release_s = regularizer.release_steps * old_step

        candidate = self.contact_timestep_s is not None
        # A parked navigation session keeps collision enabled until manual takeover.
        # Held bend commands alone can outlast that session during manual feed.
        navigation = panel.auto_action is not None or getattr(sim, '_navigation_lung_collision_active', False)
        if not sim._physics_steps_pending:
            guard.fixed_navigation_step = bool(candidate and navigation)
        fixed = guard.fixed_navigation_step
        legacy_auto = not candidate and (
            panel.auto_action is not None or getattr(panel, 'auto_hold_vectors', None) is not None
            or bool(getattr(sim, 'navigation_failure_hold', False)))
        wall_contacts = guard._wall_contact_indices() if guard.enabled and not fixed else ()
        contact = bool(len(wall_contacts) or regularizer.remaining_steps)
        if fixed:
            requested, mode = self.free_timestep_s, 'automatic'
            self.previous_targets = None
            self.return_until_s = self.fine_until_s = -math.inf
        elif candidate and self._difficult_contact(sim, wall_contacts, now):
            requested, mode = self.fine_timestep_s, 'difficult'
        elif candidate and contact:
            requested, mode = self.contact_timestep_s, 'contact'
            self.previous_targets = None
        elif legacy_auto or contact or guard.stability_fault:
            requested, mode = self.fine_timestep_s, 'fine'
            self.previous_targets = None
        else:
            targets = np.asarray([segment['ctrl_vec'] for segment in panel.segments], dtype=float)
            if self.previous_targets is not None:
                old_norm = np.linalg.norm(self.previous_targets, axis=1)
                new_norm = np.linalg.norm(targets, axis=1)
                reversed_direction = np.sum(targets * self.previous_targets, axis=1) < -1e-8
                if np.any(new_norm < old_norm - 1e-6) or np.any(reversed_direction):
                    self.return_until_s = now + .12
            self.previous_targets = targets.copy()
            returning = now < self.return_until_s or not np.any(np.abs(targets) > 1e-8)
            requested = self.return_timestep_s if returning else self.free_timestep_s
            mode = 'return' if returning else 'free'
            if returning and self._neutral_is_settled(sim, targets, now):
                requested, mode = self.free_timestep_s, 'settled'

        pending = int(sim._physics_steps_pending)
        # Refinement divides the remaining frame exactly. Coarsening waits
        # for its boundary, so a partial frame cannot gain simulated time.
        if requested > old_step + 1e-12 and pending and not self._alignment_tail:
            return
        pending_s = pending * old_step
        self._alignment_tail = False
        if pending and not math.isclose(pending_s/requested, round(pending_s/requested), abs_tol=1e-9):
            # .5 ms -> .2 ms is not an integer subdivision. Take the .1 ms
            # remainder once, then resume .2 ms, keeping the exact 4 ms boundary.
            requested = pending_s - math.floor(pending_s/requested + 1e-10)*requested
            self._alignment_tail = True
        if math.isclose(requested, old_step, rel_tol=0., abs_tol=1e-12):
            self.mode = mode
            return
        remaining_contact_s = regularizer.remaining_steps * old_step
        sim.model.opt.timestep = requested
        sim.control_steps_per_frame = round(self.control_period_s / requested)
        sim._physics_steps_pending = round(pending_s / requested)
        regularizer.release_steps = max(1, math.ceil(self.contact_release_s / requested - 1e-10))
        regularizer.remaining_steps = max(0, math.ceil(remaining_contact_s / requested - 1e-10))
        guard.invalidate()
        self.mode = mode
