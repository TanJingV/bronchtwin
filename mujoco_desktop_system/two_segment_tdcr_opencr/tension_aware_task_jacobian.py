"""Experimental piecewise tendon response, preserving the original observer.

Only fixed-gain, affine-bias, stateless tendon actuators are supported. The
spring approximation still omits contact constraints, passive-shaft motion,
force-dependent geometric stiffness, inertia and velocity response. What this
module fixes is narrower: a clipped actuator cannot supply a local force slope
which the actual MuJoCo force law does not have.
"""
from __future__ import annotations

import numpy as np
import mujoco

from .tendon_task_jacobian import TendonTaskObserver


class TensionAwareTaskObserver(TendonTaskObserver):
    """Same ``sample()`` poses, frames and aliases; tension-aware Jacobians.

    Strictly inside force/control limits, use the actual affine derivatives.
    Strictly outside, their clipped derivative is zero. At an exact boundary
    the ordinary two-sided derivative is undefined: use zero conservatively
    and report the boundary. This is not an invented smooth gain or a claim
    that an inward, one-sided command cannot engage that actuator.

    Call after forward quantities have been refreshed, just like the original
    observer. No MuJoCo integration state, controls or model values are written.
    """

    def __init__(self, controller, *, force_boundary_tolerance_n=1e-7,
                 control_boundary_tolerance_m=1e-10):
        super().__init__(controller)
        self.force_boundary_tolerance_n = float(force_boundary_tolerance_n)
        self.control_boundary_tolerance_m = float(control_boundary_tolerance_m)
        if not np.isfinite([self.force_boundary_tolerance_n,
                            self.control_boundary_tolerance_m]).all() or min(
                self.force_boundary_tolerance_n, self.control_boundary_tolerance_m) < 0.:
            raise ValueError('Boundary tolerances must be finite and nonnegative')
        ids, model = self.actuator_ids, self.model
        if (np.any(model.actuator_gaintype[ids] != mujoco.mjtGain.mjGAIN_FIXED)
                or np.any(model.actuator_biastype[ids] != mujoco.mjtBias.mjBIAS_AFFINE)
                or np.any(model.actuator_dyntype[ids] != mujoco.mjtDyn.mjDYN_NONE)):
            raise ValueError('Tension-aware response requires fixed-gain affine stateless actuators')
        self.last_tendon_response = None

    def actuator_linearization(self, *, include_motor_map=False):
        """Read the actual fixed-position force law and its piecewise slopes.

        ``length_stiffness_n_per_m`` multiplies minus tendon-length change;
        ``control_gain_n_per_m`` multiplies command-length change. A command
        clamped at its range can retain physical tendon stiffness, so these
        two slopes must not be conflated.
        """
        model, data, ids = self.model, self.data, self.actuator_ids
        gain = np.asarray(model.actuator_gainprm[ids, 0], dtype=float)
        bias = np.asarray(model.actuator_biasprm[ids, :3], dtype=float)
        if np.any(gain <= 0.) or np.any(bias[:, 1] >= 0.):
            raise ValueError('Positive command gain and negative length bias are required')
        ctrl = np.asarray(data.ctrl[ids], dtype=float)
        control_limited = np.asarray(model.actuator_ctrllimited[ids], dtype=bool)
        if int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL):
            control_limited[:] = False
        control_bounds = np.asarray(model.actuator_ctrlrange[ids], dtype=float)
        effective_control = np.where(control_limited,
            np.clip(ctrl, control_bounds[:, 0], control_bounds[:, 1]), ctrl)
        ctol = self.control_boundary_tolerance_m
        control_active = (~control_limited) | ((ctrl > control_bounds[:, 0]+ctol)
            & (ctrl < control_bounds[:, 1]-ctol))
        control_boundary = control_limited & ((np.abs(ctrl-control_bounds[:, 0]) <= ctol)
            | (np.abs(ctrl-control_bounds[:, 1]) <= ctol))
        raw = (gain*effective_control+bias[:, 0]
               +bias[:, 1]*data.actuator_length[ids]
               +bias[:, 2]*data.actuator_velocity[ids])
        force_limited = np.asarray(model.actuator_forcelimited[ids], dtype=bool)
        force_bounds = np.asarray(model.actuator_forcerange[ids], dtype=float)
        clipped = np.where(force_limited, np.clip(raw, force_bounds[:, 0], force_bounds[:, 1]), raw)
        ftol = self.force_boundary_tolerance_n
        force_active = (~force_limited) | ((raw > force_bounds[:, 0]+ftol)
            & (raw < force_bounds[:, 1]-ftol))
        force_boundary = force_limited & ((np.abs(raw-force_bounds[:, 0]) <= ftol)
            | (np.abs(raw-force_bounds[:, 1]) <= ftol))
        disabled = np.zeros(len(ids), dtype=bool)
        if int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION):
            disabled[:] = True
        group_flags = int(model.opt.disableactuator)
        disabled |= np.array([bool(group_flags & (1 << int(group)))
                              for group in model.actuator_group[ids]])
        force_active &= ~disabled
        clipped[disabled] = 0.
        law = dict(raw_force_n=raw.copy(), predicted_clipped_force_n=clipped,
            measured_force_n=np.asarray(data.actuator_force[ids]).copy(),
            force_active=force_active, control_active=control_active,
            force_boundary=force_boundary, control_boundary=control_boundary,
            disabled=disabled,
            length_stiffness_n_per_m=(-bias[:, 1])*force_active,
            control_gain_n_per_m=gain*force_active*control_active,
            actuator_numbers=(np.arange(len(ids))+1),
            boundary_policy='zero two-sided slope; inward one-sided response is not excluded')
        if include_motor_map:
            # Finite compass changes can bring a force back inside its range.
            # These slopes apply at fixed q/v and inside the control bounds.
            law.update(raw_force_motor_jacobian_n=gain[:, None] * self._inputs,
                       ctrl_motor_jacobian_m=self._inputs.copy(), actual_ctrl_m=ctrl,
                       control_bounds_m=control_bounds, force_bounds_n=force_bounds,
                       control_limited=control_limited, force_limited=force_limited)
        return law

    def _joint_response(self):
        model, data = self.model, self.data
        law = self.actuator_linearization()
        self._moment.fill(0.)
        for row, actuator in enumerate(self.actuator_ids):
            start, count = int(data.moment_rowadr[actuator]), int(data.moment_rownnz[actuator])
            self._moment[row, data.moment_colind[start:start+count]] = data.actuator_moment[start:start+count]
        selected = law['force_active']
        response = np.zeros((len(self.dofs), 4))
        if np.any(selected):
            moment = self._moment[selected][:, self.dofs]
            joint_stiffness = np.maximum(model.jnt_stiffness[self.dof_joint_ids], 1e-6)
            stiffness = law['length_stiffness_n_per_m'][selected]
            gain = law['control_gain_n_per_m'][selected]
            weighted = moment/joint_stiffness[None, :]
            hessian = np.diag(1./stiffness)+weighted@moment.T
            inputs = self._inputs[selected]*(gain/stiffness)[:, None]
            response = weighted.T@np.linalg.solve(hessian, inputs)
        law['joint_response_rank'] = int(np.linalg.matrix_rank(response))
        law['all_control_sensitivity_zero'] = not bool(np.any(response))
        self.last_tendon_response = law
        return response

    def sample(self):
        result = super().sample()
        if result is not None:
            result['tendon_response'] = self.last_tendon_response
            result['response_model'] = 'piecewise tension-aware fixed-moment spring equilibrium'
        return result
