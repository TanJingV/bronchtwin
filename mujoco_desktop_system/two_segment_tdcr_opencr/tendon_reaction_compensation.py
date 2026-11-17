"""Balance distal cable reaction with bounded proximal cable tensions.

Distal wires traverse section 1. Routing compensation removes length coupling,
but their force still bends section 1 during a distal transient. Allocate the
three proximal tensions to cancel that mean bending reaction. This changes
only manual cable length targets: no joint state, material or contact force
is overwritten, and all original force and stroke limits remain active.
"""
from __future__ import annotations

import mujoco
import numpy as np


# Preserve the scalar enumeration order: four endpoint pairs for each free
# force. Only the infeasible branch needs these twelve force-box edges.
_EDGE_FREE = np.repeat(np.arange(3), 4)
_EDGE_ROW = np.arange(12)
_EDGE_UPPER = np.array([
    [0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1],
    [0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 1],
    [0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0],
], dtype=bool)


def bounded_triplet_forces(moment, torque, anchor, lower, upper):
    """Closest attainable 2-D moment from three bounded cable forces.

    The null direction sets common tension without changing the requested
    moment. If the requested moment is infeasible, the closest point of its
    2-D force-box image lies on an image of a box edge. Check all 12 edges;
    never invent a pushing cable or expand a tension limit.
    """
    gram = moment @ moment.T
    if np.linalg.det(gram) <= 1e-12 * float(np.trace(gram))**2:
        return anchor.copy()
    force = moment.T @ np.linalg.solve(gram, torque)
    # This fixed 3-vector cross product keeps NumPy's multiply/subtract order
    # without the general axis/broadcast dispatch in np.cross.
    a, b = moment[0], moment[1]
    null = np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])
    null /= np.linalg.norm(null)
    low, high = -np.inf, np.inf
    for i in range(3):
        if abs(null[i]) < 1e-12:
            if not lower[i]-1e-10 <= force[i] <= upper[i]+1e-10:
                low, high = 1., 0.
                break
            continue
        a, b = (lower[i]-force[i])/null[i], (upper[i]-force[i])/null[i]
        low, high = max(low, min(a, b)), min(high, max(a, b))
    if low <= high + 1e-10:
        shift = min(max(null @ (anchor-force), low), max(low, high))
        return np.clip(force + null*shift, lower, upper)
    trials = np.where(_EDGE_UPPER, upper, lower)
    trials[_EDGE_ROW, _EDGE_FREE] = 0.
    axes = moment[:, _EDGE_FREE].T
    norm2 = np.einsum('ij,ij->i', axes, axes)
    numerator = np.einsum('ij,ij->i', axes, torque-trials @ moment.T)
    values = np.divide(numerator, norm2, out=anchor[_EDGE_FREE].copy(),
                       where=norm2 > 1e-24)
    trials[_EDGE_ROW, _EDGE_FREE] = np.clip(values, lower[_EDGE_FREE], upper[_EDGE_FREE])
    residuals = trials @ moment.T-torque
    errors = np.einsum('ij,ij->i', residuals, residuals)
    return trials[int(np.argmin(errors))].copy()


def feasible_reaction_scale(moment, start, reaction, lower, upper):
    """Largest distal force fraction that leaves proximal torque feasible.

    A 2-D projection of a three-force box has boundary edges parallel to its
    three moment columns. Intersect the requested torque ray with those six
    supporting half-planes. None means even the relaxed distal target cannot
    preserve the proximal command, so the bounded least-error result is used.
    """
    scale = 1.
    for column in moment.T:
        normal = np.array([-column[1], column[0]])
        axis = normal @ moment
        low = np.minimum(axis*lower, axis*upper).sum()
        high = np.maximum(axis*lower, axis*upper).sum()
        value, slope = normal @ start, normal @ reaction
        if not low-1e-12 <= value <= high+1e-12:
            return None
        if slope > 1e-15:
            scale = min(scale, (value-low)/slope)
        elif slope < -1e-15:
            scale = min(scale, (high-value)/-slope)
    return float(np.clip(scale, 0., 1.))


class TendonReactionCompensation:
    """Cache addresses only; native model/data stay owned by the controller.

    Keeping native references out of this helper preserves controller snapshot
    and rollback through the existing worker/whole-arc adapter.
    """
    def __init__(self, model, actuator_ids):
        self.actuator_ids = np.asarray(actuator_ids, dtype=int).copy()
        self.proximal_dofs = np.asarray([int(model.jnt_dofadr[j]) for j in range(model.njnt)
            if (model.joint(j).name or '').startswith('section_1_joint_')], dtype=int)
        ids = self.actuator_ids
        self.available = bool(len(self.proximal_dofs) and len(self.proximal_dofs) % 2 == 0
            and np.all(model.actuator_gaintype[ids] == mujoco.mjtGain.mjGAIN_FIXED)
            and np.all(model.actuator_biastype[ids] == mujoco.mjtBias.mjBIAS_AFFINE)
            and np.all(model.actuator_dyntype[ids] == mujoco.mjtDyn.mjDYN_NONE))
        self._moment = np.zeros((6, model.nv))
        self.last_length_offset_m = np.zeros(3)
        self.last_distal_length_offset_m = np.zeros(3)
        self.last_distal_force_scale = 1.
        self.last_moment_residual_nm = np.zeros(2)

    def lengths(self, model, data, proximal_lengths, *, returning_distal=False):
        """Read current routed moments and predict the same affine force law.

        Call after setting distal targets, before the physical step. Rebuild
        from the uncompensated proximal target each time, so repeated reads
        or paused callbacks cannot accumulate extra tendon shortening.
        """
        base = np.asarray(proximal_lengths, dtype=float)
        self.last_length_offset_m[:] = 0.
        self.last_distal_length_offset_m[:] = 0.
        self.last_distal_force_scale = 1.
        self.last_moment_residual_nm[:] = 0.
        if not self.available or int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_ACTUATION):
            return base.copy()
        ids = self.actuator_ids
        gain = model.actuator_gainprm[ids, 0]
        if np.any(gain <= 0.):
            return base.copy()
        self._moment[:] = 0.
        for row, aid in enumerate(ids):
            adr, count = int(data.moment_rowadr[aid]), int(data.moment_rownnz[aid])
            self._moment[row, data.moment_colind[adr:adr+count]] = data.actuator_moment[adr:adr+count]
        moment = self._moment[:, self.proximal_dofs].reshape(6, -1, 2).sum(axis=1).T
        bias = model.actuator_biasprm[ids, :3]
        offset = bias[:, 0] + bias[:, 1]*data.actuator_length[ids] + bias[:, 2]*data.actuator_velocity[ids]
        controls = data.ctrl[ids].copy()
        controls[:3] = base
        limited = model.actuator_ctrllimited[ids].astype(bool)
        if int(model.opt.disableflags) & int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL):
            limited[:] = False
        ranges = model.actuator_ctrlrange[ids]
        controls = np.where(limited, np.clip(controls, ranges[:, 0], ranges[:, 1]), controls)
        force_low = np.where(model.actuator_forcelimited[ids], model.actuator_forcerange[ids, 0], -np.inf)
        force_high = np.where(model.actuator_forcelimited[ids], model.actuator_forcerange[ids, 1], np.inf)
        disabled = (int(model.opt.disableactuator) & (1 << model.actuator_group[ids])) != 0
        force_low[disabled] = force_high[disabled] = 0.
        force = np.clip(gain*controls+offset, force_low, force_high)
        reaction = moment[:, 3:] @ force[3:]
        if np.linalg.norm(reaction) < 1e-12:
            return base.copy()
        # Intersect force bounds with the forces attainable at current lengths
        # and velocities without exceeding the physical control stroke.
        low = np.maximum(force_low, np.where(limited, gain*ranges[:, 0]+offset, -np.inf))
        high = np.minimum(force_high, np.where(limited, gain*ranges[:, 1]+offset, np.inf))
        low = np.clip(low, force_low, force_high)
        high = np.clip(high, force_low, force_high)
        if not np.isfinite(np.r_[low, high]).all():
            return base.copy()
        torque = moment[:, :3] @ force[:3] - reaction
        allocated = bounded_triplet_forces(moment[:, :3], torque, force[:3], low[:3], high[:3])
        if returning_distal and np.linalg.norm(moment[:, :3] @ allocated-torque) > 1e-8:
            # On a distal return, reduce its drive just enough to retain the
            # proximal holding torque when both demand the force limit. Do
            # not relax a held distal bend during proximal motion. Raising the
            # proximal force ceiling would hide the actuator saturation.
            relaxed = np.clip(np.zeros(3), low[3:], high[3:])
            start = moment[:, :3] @ force[:3] - moment[:, 3:] @ relaxed
            scale = feasible_reaction_scale(moment[:, :3], start,
                moment[:, 3:] @ (force[3:]-relaxed), low[:3], high[:3])
            if scale is not None and scale < 1.:
                distal_force = relaxed + scale*(force[3:]-relaxed)
                distal_lengths = (distal_force-offset[3:])/gain[3:]
                distal_lengths = np.where(limited[3:], np.clip(distal_lengths,
                    ranges[3:, 0], ranges[3:, 1]), distal_lengths)
                self.last_distal_length_offset_m[:] = distal_lengths-data.ctrl[ids[3:]]
                self.last_distal_force_scale = scale
                actual_distal = np.clip(gain[3:]*distal_lengths+offset[3:], force_low[3:], force_high[3:])
                torque = moment[:, :3] @ force[:3] - moment[:, 3:] @ actual_distal
                allocated = bounded_triplet_forces(moment[:, :3], torque, force[:3], low[:3], high[:3])
        lengths = (allocated-offset[:3])/gain[:3]
        lengths = np.where(limited[:3], np.clip(lengths, ranges[:3, 0], ranges[:3, 1]), lengths)
        self.last_length_offset_m[:] = lengths-base
        actual = np.clip(gain[:3]*lengths+offset[:3], force_low[:3], force_high[:3])
        self.last_moment_residual_nm[:] = moment[:, :3] @ actual-torque
        return lengths
