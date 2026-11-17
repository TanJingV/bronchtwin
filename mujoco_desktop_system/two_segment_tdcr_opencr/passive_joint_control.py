"""Runtime scaling of the passive bronchoscope's equivalent joint parameters."""

from __future__ import annotations

import mujoco
import numpy as np
if __package__:
    from .passive_transition import TIP_JOINT_NAMES, TIP_CURVATURE_RAMP
else:
    from passive_transition import TIP_JOINT_NAMES, TIP_CURVATURE_RAMP


class PassiveJointParameterController:
    """Scale passive ball-joint stiffness and damping from their MJCF values."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        joint_ids: list[int] = []
        dof_ids: list[int] = []
        for joint_id in range(model.njnt):
            name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_JOINT, joint_id
            ) or ""
            if not name.startswith("cable_stiffJ"):
                continue
            if model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_BALL:
                continue
            joint_ids.append(joint_id)
            dof_address = int(model.jnt_dofadr[joint_id])
            dof_ids.extend(range(dof_address, dof_address + 3))

        if not joint_ids:
            raise RuntimeError(
                "No passive cable_stiffJ_* ball joints were found in the model."
            )

        self.joint_ids = np.asarray(joint_ids, dtype=np.int32)
        self.qpos_ids = np.asarray(
            [int(model.jnt_qposadr[joint_id]) for joint_id in self.joint_ids],
            dtype=np.int32,
        )
        self.dof_ids = np.asarray(dof_ids, dtype=np.int32)
        self._ball_qpos_indices = self.qpos_ids[:, None] + np.arange(4)
        self._ball_dof_indices = self.dof_ids.reshape(-1, 3)
        # The guide must be part of MuJoCo's constraint solve. Resetting ball
        # coordinates after contact integration can move the exposed robot
        # through the wall without giving the contact solver a chance to react.
        equality_ids = []
        for joint_id in self.joint_ids:
            joint_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(joint_id))
            equality_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_EQUALITY, f"native_guide_{joint_name}"
            )
            if equality_id >= 0:
                body_id = int(model.jnt_bodyid[joint_id])
                if (model.eq_type[equality_id] != mujoco.mjtEq.mjEQ_WELD
                        or model.eq_obj1id[equality_id] != body_id
                        or model.eq_obj2id[equality_id] != model.body_parentid[body_id]):
                    raise RuntimeError(f"Invalid native guide weld for {joint_name}.")
            equality_ids.append(equality_id)
        self.guide_equality_ids = np.asarray(equality_ids, dtype=np.int32)
        self.guide_constraint_mode = (
            "native_weld" if np.all(self.guide_equality_ids >= 0) else "unsupported"
        )
        self.base_stiffness = model.jnt_stiffness[self.joint_ids].copy()
        self.base_damping = model.dof_damping[self.dof_ids].copy()
        self.stiffness_scale = 1.0
        self.damping_scale = 1.0
        self.debug_locked = False
        self.guide_joint_offsets = None
        self.guide_front_x = None
        self.guide_slider_qpos = None
        reference = mujoco.MjData(model)
        mujoco.mj_forward(model, reference)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "slid_base")
        slider = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slid_M")
        if base >= 0 and slider >= 0:
            rotation = reference.xmat[base].reshape(3, 3)
            origin = reference.xpos[base]
            front = []
            for geom in range(model.ngeom):
                if model.geom_bodyid[geom] != base or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                    continue
                mesh = model.geom_dataid[geom]
                start = model.mesh_vertadr[mesh]
                vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
                world = vertices @ reference.geom_xmat[geom].reshape(3, 3).T + reference.geom_xpos[geom]
                front.append(float(np.max(((world - origin) @ rotation)[:, 0])))
            if front:
                self.guide_front_x = max(front)
                self.guide_slider_qpos = int(model.jnt_qposadr[slider])
                self.guide_joint_offsets = ((reference.xanchor[self.joint_ids] - origin) @ rotation)[:, 0]

    def enforce_base_guide(self, data: mujoco.MjData) -> None:
        """Activate native welds inside the guide without projecting state.

        Use undeformed axial station plus insertion so a bent exposed tip
        cannot accidentally re-lock itself by pointing back towards the base.
        MuJoCo resolves the guide and wall contact forces together; releasing
        a joint only disables its equality and preserves its current motion.
        """
        if self.debug_locked:
            self.enforce_debug_lock(data)
            return
        if self.guide_joint_offsets is None:
            return
        if self.guide_constraint_mode != "native_weld":
            raise RuntimeError(
                "This model has no complete native guide weld constraints. "
                "Regenerate it with the current collision-model generator; "
                "the legacy guide coordinate projection is not supported."
            )
        inside = self.guide_joint_offsets + data.qpos[self.guide_slider_qpos] <= self.guide_front_x
        data.eq_active[self.guide_equality_ids] = inside

    def enforce_debug_lock(self, data: mujoco.MjData) -> None:
        """Keep every passive ball joint exactly straight while debugging."""
        if not self.debug_locked:
            return
        for qpos_id in self.qpos_ids:
            data.qpos[qpos_id:qpos_id + 4] = (1.0, 0.0, 0.0, 0.0)
        data.qvel[self.dof_ids] = 0.0
        data.qacc[self.dof_ids] = 0.0
        data.qacc_warmstart[self.dof_ids] = 0.0

    def set_debug_lock(
        self, data: mujoco.MjData, enabled: bool
    ) -> dict[str, bool | int]:
        """Enable a hard straight-joint lock without changing model tuning."""
        self.debug_locked = bool(enabled)
        if self.debug_locked:
            self.enforce_debug_lock(data)
            mujoco.mj_forward(self.model, data)
        return {
            "enabled": self.debug_locked,
            "joint_count": int(self.joint_ids.size),
        }

    def set_scales(
        self, stiffness_scale: float, damping_scale: float
    ) -> dict[str, float | int]:
        """Apply positive multipliers and return the effective mean values."""
        stiffness_scale = float(stiffness_scale)
        damping_scale = float(damping_scale)
        if not np.isfinite(stiffness_scale) or stiffness_scale <= 0:
            raise ValueError("Passive joint stiffness scale must be greater than 0.")
        if not np.isfinite(damping_scale) or damping_scale <= 0:
            raise ValueError("Passive joint damping scale must be greater than 0.")

        self.model.jnt_stiffness[self.joint_ids] = (
            self.base_stiffness * stiffness_scale
        )
        self.model.dof_damping[self.dof_ids] = self.base_damping * damping_scale
        self.stiffness_scale = stiffness_scale
        self.damping_scale = damping_scale
        return self.current_parameters()

    def current_parameters(self) -> dict[str, float | int]:
        return {
            "joint_count": int(self.joint_ids.size),
            "stiffness_scale": self.stiffness_scale,
            "damping_scale": self.damping_scale,
            "stiffness": float(
                np.mean(self.model.jnt_stiffness[self.joint_ids])
            ),
            "damping": float(np.mean(self.model.dof_damping[self.dof_ids])),
        }

    def reset(self) -> dict[str, float | int]:
        return self.set_scales(1.0, 1.0)


class PassiveActiveFollowerController:
    """Distribute measured proximal active curvature into the passive tip."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        follow_ratio: float = 0.55,
        coupling_stiffness: float = 18.0,
        coupling_damping: float = 0.35,
        maximum_torque: float = 2.5,
        filter_time_constant_s: float = 0.025,
    ) -> None:
        self.model = model
        self.data = data
        self.follow_ratio = float(follow_ratio)
        self.coupling_stiffness = float(coupling_stiffness)
        self.coupling_damping = float(coupling_damping)
        self.maximum_torque = float(maximum_torque)
        self.filter_time_constant_s = float(filter_time_constant_s)
        # Ramp bending across the extended transition, keeping total follow gain.
        joint_names = [
            *(f"cable_stiffJ_{index}" for index in range(21, 29)),
            *TIP_JOINT_NAMES,
        ]
        tip_geom = model.geom("cable_stiffG29")
        tip_length = 2.0 * float(tip_geom.size[1])
        proximal_length = sum(
            2.0 * float(model.geom(f"section_1_element_{i}").size[1])
            for i in range(13)
        )
        # Joint angles must scale with element length to match curvature.
        # Retain the upstream taper; ramp the six short tip links towards the
        # measured proximal curvature instead of applying one angle to a rod.
        coefficients = np.r_[
            np.asarray([.010, .025, .045, .075, .105, .140, .175, .200]) * follow_ratio,
            np.asarray(TIP_CURVATURE_RAMP) * tip_length / proximal_length * (follow_ratio / .55),
        ]
        self.follow_ratio = float(coefficients.sum())
        self.weights = coefficients / max(self.follow_ratio, 1e-12)
        self.joint_ids = np.asarray([
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in joint_names
        ], dtype=np.int32)
        if np.any(self.joint_ids < 0):
            raise RuntimeError("Passive follower joints are missing from the model.")
        self.qpos_ids = np.asarray(
            [int(model.jnt_qposadr[joint_id]) for joint_id in self.joint_ids],
            dtype=np.int32,
        )
        self.dof_ids = np.asarray(
            [int(model.jnt_dofadr[joint_id]) for joint_id in self.joint_ids],
            dtype=np.int32,
        )
        self.maximum_joint_angles = model.jnt_range[self.joint_ids, 1].copy()
        self.parent_body_ids = model.body_parentid[model.jnt_bodyid[self.joint_ids]]
        self.tip_start_index = len(self.joint_ids) - len(TIP_JOINT_NAMES)
        self.tip_length = tip_length
        self.proximal_length = proximal_length
        self.upstream_length = 2.0 * float(model.geom("cable_stiffG28").size[1])
        self.tip_blend = np.asarray(TIP_CURVATURE_RAMP, dtype=float)
        self.filtered_upstream_curvature = np.zeros(3)
        self.base_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "active_tdcr_base"
        )
        self.proximal_end_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "seg2_body"
        )
        if self.base_body_id < 0 or self.proximal_end_body_id < 0:
            raise RuntimeError("Active proximal reference bodies are missing.")
        self.filtered_active_rotation = np.zeros(3, dtype=float)
        self.last_target_angles = np.zeros(len(joint_names), dtype=float)
        self._dof_axes = self.dof_ids[:, None] + np.arange(3)

    def reset(self) -> None:
        """Clear coupling history when passive debug locking changes state."""
        self.filtered_active_rotation[:] = 0.0
        self.last_target_angles[:] = 0.0
        self.filtered_upstream_curvature[:] = 0.0

    @staticmethod
    def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
        quaternion = np.empty(4, dtype=float)
        rotation_vector = np.empty(3, dtype=float)
        mujoco.mju_mat2Quat(quaternion, np.asarray(matrix, dtype=float).reshape(9))
        mujoco.mju_quat2Vel(rotation_vector, quaternion, 1.0)
        return rotation_vector

    @staticmethod
    def _quaternion_rotation_vector(quaternion: np.ndarray) -> np.ndarray:
        rotation_vector = np.empty(3, dtype=float)
        mujoco.mju_quat2Vel(
            rotation_vector,
            np.asarray(quaternion, dtype=float),
            1.0,
        )
        return rotation_vector

    def apply(self) -> None:
        base_rotation = self.data.xmat[self.base_body_id].reshape(3, 3)
        end_rotation = self.data.xmat[self.proximal_end_body_id].reshape(3, 3)
        active_rotation = self._rotation_vector(base_rotation.T @ end_rotation)
        # The continuum bends about local Y/Z. Suppress numerical roll so the
        # passive follower cannot twist around its longitudinal axis.
        active_rotation[0] = 0.0
        alpha = float(np.clip(
            self.model.opt.timestep
            / (self.filter_time_constant_s + self.model.opt.timestep),
            0.0,
            1.0,
        ))
        self.filtered_active_rotation += alpha * (
            active_rotation - self.filtered_active_rotation
        )
        total_target = self.filtered_active_rotation * self.follow_ratio
        upstream = self.tip_start_index - 1
        upstream_rotation = self._quaternion_rotation_vector(
            self.data.qpos[self.qpos_ids[upstream]:self.qpos_ids[upstream] + 4]
        )
        upstream_rotation[0] = 0.0
        upstream_world = self.data.xmat[self.parent_body_ids[upstream]].reshape(3, 3) @ upstream_rotation
        self.filtered_upstream_curvature += alpha * (
            upstream_world / self.upstream_length - self.filtered_upstream_curvature
        )
        active_curvature_world = base_rotation @ self.filtered_active_rotation / self.proximal_length

        # The follower joints have distinct DoFs. Batch their independent
        # arithmetic while retaining the original operation order per joint.
        parents = self.data.xmat[self.parent_body_ids].reshape(-1, 3, 3).transpose(0, 2, 1)
        desired = (parents @ (base_rotation @ total_target)) * self.weights[:, None]
        tip = slice(self.tip_start_index, None)
        blend = self.tip_blend[:, None]
        curvature_world = ((1.0 - blend) * self.filtered_upstream_curvature
                           + blend * active_curvature_world)
        desired[tip] = (parents[tip] @ curvature_world[:, :, None])[:, :, 0] * self.tip_length
        desired[:, 0] = 0.0
        # Keep the same scalar dot/norm implementation, including rounding.
        angles = np.asarray([np.sqrt(row.dot(row)) for row in desired])
        limited = (angles > self.maximum_joint_angles) & (self.maximum_joint_angles > 0.0)
        desired[limited] *= (self.maximum_joint_angles[limited] / angles[limited])[:, None]
        angles[limited] = self.maximum_joint_angles[limited]
        current = np.empty((len(self.qpos_ids), 3))
        qpos = self.data.qpos
        for i, q in enumerate(self.qpos_ids):
            mujoco.mju_quat2Vel(current[i], qpos[q:q + 4], 1.0)
        dofs = self._dof_axes
        velocity = self.data.qvel[dofs]
        torque = self.coupling_stiffness * (desired - current) - self.coupling_damping * velocity
        stiffness = self.model.jnt_stiffness[self.joint_ids[tip], None]
        torque[tip] = (min(self.coupling_stiffness, 8.0) * (desired[tip] - current[tip])
                       + stiffness * desired[tip]
                       - min(self.coupling_damping, 0.1) * velocity[tip])
        norms = np.asarray([np.sqrt(row.dot(row)) for row in torque])
        limited = norms > self.maximum_torque
        torque[limited] *= (self.maximum_torque / norms[limited])[:, None]
        self.data.qfrc_applied[dofs] += torque
        self.last_target_angles[:] = angles

    def current_state(self) -> dict[str, object]:
        return {
            "active_bend_deg": float(
                np.degrees(np.linalg.norm(self.filtered_active_rotation))
            ),
            "target_joint_angles_deg": np.degrees(
                self.last_target_angles
            ).tolist(),
        }
