"""Contact and return numerical regularization for the lightweight active TDCR.

The free-space joint parameters remain exactly those stored in MJCF.  During
real active-tip/bronchial-wall contact, a small temporary armature is enabled
to keep the rigid non-convex constraint from exciting unresolved, sub-step
joint acceleration. Near the end of a manual return, numerical damping matches
that extra inertia to avoid elastic ringing. This is solver regularization,
not a calibrated TPU material parameter. No physical state is clamped or reset.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np


class ActiveTipContactRegularizer:
    """Regularize only active-tip contacts without slowing free bending."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        flex_name: str = "bronchial_wall_nonconvex",
        active_body_name: str = "active_tdcr_base",
        contact_armature: float = 1e-4,
        release_delay_s: float = 0.03,
        return_damping: float = 0.03,
        return_braking_angle_deg: float = 45.,
    ) -> None:
        self.model = model
        self.data = data
        self.flex_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_FLEX, flex_name
        )
        active_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, active_body_name
        )

        self.dof_ids = np.asarray(
            [
                int(model.jnt_dofadr[joint_id])
                for joint_id in range(model.njnt)
                if (mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
                ) or "").startswith("section_")
            ],
            dtype=np.int32,
        )
        self.active_geom_ids: set[int] = set()
        if active_body_id >= 0:
            for geom_id in range(model.ngeom):
                body_id = int(model.geom_bodyid[geom_id])
                while body_id > 0:
                    if body_id == active_body_id:
                        self.active_geom_ids.add(geom_id)
                        break
                    body_id = int(model.body_parentid[body_id])

        self.free_armature = model.dof_armature[self.dof_ids].copy()
        self.free_damping = model.dof_damping[self.dof_ids].copy()
        self.contact_armature = float(contact_armature)
        self.return_damping = float(return_damping)
        self.return_braking_angle_rad = math.radians(float(return_braking_angle_deg))
        if not (math.isfinite(self.return_damping) and self.return_damping >= 0.
                and math.isfinite(self.return_braking_angle_rad)
                and self.return_braking_angle_rad > 0.):
            raise ValueError('Return damping must be nonnegative and braking angle positive')
        # Addresses retain the existing two-axis hinge order. No new physical
        # joints or equality constraints are introduced by the return damper.
        section_joints = [[j for j in range(model.njnt)
                           if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or '')
                           .startswith(f'section_{section}_joint_')] for section in (1, 2)]
        self.section_damping_indices = [np.flatnonzero(np.isin(
            self.dof_ids, model.jnt_dofadr[joints])) for joints in section_joints]
        self.section_qpos_ids = [model.jnt_qposadr[joints].copy() for joints in section_joints]
        self.manual_was_bent = np.zeros(2, dtype=bool)
        self.manual_returning = np.zeros(2, dtype=bool)
        self.last_return_damping_torque = np.zeros(len(self.dof_ids))
        self.release_steps = max(
            1, math.ceil(float(release_delay_s) / float(model.opt.timestep))
        )
        self.remaining_steps = 0
        self.enabled = (
            self.flex_id >= 0
            and self.dof_ids.size > 0
            and bool(self.active_geom_ids)
        )

    def _touching_active_tip(self) -> bool:
        for contact_id in range(self.data.ncon):
            contact = self.data.contact[contact_id]
            if self.flex_id not in (int(contact.flex[0]), int(contact.flex[1])):
                continue
            if any(
                int(geom_id) in self.active_geom_ids
                for geom_id in contact.geom
                if int(geom_id) >= 0
            ):
                return True
        return False

    def before_step(self) -> None:
        """Update solver regularization before one ordinary dynamic step."""
        if not self.enabled:
            return
        if self._touching_active_tip():
            self.remaining_steps = self.release_steps
        elif self.remaining_steps > 0:
            self.remaining_steps -= 1

        if self.remaining_steps > 0:
            self.model.dof_armature[self.dof_ids] = self.contact_armature
        else:
            self.model.dof_armature[self.dof_ids] = self.free_armature

    def apply_manual_return_damping(self, targets=None) -> None:
        """Dissipate return motion only after a manual section command goes home.

        Keep the fast part of the return unchanged. Below 45 degrees, blend
        damping in as the section approaches straight. Its square-root
        inertia scaling pairs it with the numerical armature: the original
        low-inertia free model needs no added damping. A new bend or switching
        to automatic control removes this extra damping immediately.

        Dampen the mean bending velocity on each axis, not each hinge's local
        deformation. The cable-driven mean mode rings under added armature;
        damping every local mode delays shape relaxation against the wall.
        The generalized force is -sqrt(C)*mean(sqrt(C)*velocity), whose power
        is always nonpositive. Native material damping stays untouched.
        The caller clears qfrc_applied once per physical step, just as for the
        existing passive follower. This method never edits qpos or qvel.
        """
        if targets is None:
            self.manual_was_bent[:] = False
            self.manual_returning[:] = False
        else:
            targets = np.asarray(targets, dtype=float)
            bent = np.linalg.norm(targets, axis=1) > 1e-8
            self.manual_returning |= self.manual_was_bent & ~bent
            self.manual_returning[bent] = False
            self.manual_was_bent[:] = bent
        self.last_return_damping_torque[:] = 0.
        for section in np.flatnonzero(self.manual_returning):
            indices = self.section_damping_indices[section]
            qpos_ids = self.section_qpos_ids[section]
            if not len(indices) or len(qpos_ids) % 2:
                continue
            bend = np.linalg.norm(self.data.qpos[qpos_ids].reshape(-1, 2).sum(axis=0))
            blend = max(0., 1. - bend/self.return_braking_angle_rad)
            if blend == 0.:
                continue
            inertia = self.model.dof_armature[self.dof_ids[indices]]
            floor = self.return_damping * np.sqrt(np.maximum(inertia, 0.)/1e-4)
            extra = blend*np.maximum(0., floor-self.free_damping[indices])
            # Bound the explicit damper for custom/coarser timesteps. Normal
            # 0.2/1/2 ms desktop intervals do not reach this cap.
            extra = np.minimum(extra, .5*inertia/float(self.model.opt.timestep))
            root = np.sqrt(extra).reshape(-1, 2)
            dofs = self.dof_ids[indices]
            velocity = self.data.qvel[dofs].reshape(-1, 2)
            torque = -root*np.mean(root*velocity, axis=0)
            self.last_return_damping_torque[indices] = torque.ravel()
        self.data.qfrc_applied[self.dof_ids] += self.last_return_damping_torque

    def reset(self) -> None:
        """Restore the exact free-space model parameters."""
        if self.dof_ids.size:
            self.model.dof_armature[self.dof_ids] = self.free_armature
        self.remaining_steps = 0
        self.manual_was_bent[:] = False
        self.manual_returning[:] = False
        self.last_return_damping_torque[:] = 0.
