"""Map two planar compass commands to six physical tendon length targets."""

from __future__ import annotations

import math
from typing import Sequence

import mujoco
import numpy as np


class TendonCompassController:
    """Drive Wire 1--3 proximally and Wire 4--6 distally by tendon length."""

    WIRE_GROUPS = ((1, 2, 3), (4, 5, 6))
    WIRE_ANGLES_DEG = ((0.0, 120.0, 240.0), (60.0, 180.0, 300.0))

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        tendon_radius_m: float = 0.00154,
        max_bend_deg: float = 160.0,
        home_key_name: str = "home",
    ) -> None:
        self.model = model
        self.data = data
        self.tendon_radius_m = float(tendon_radius_m)
        self.max_bend_deg = float(max_bend_deg)
        # Wires 4--6 traverse both active sections, so their motor command must
        # accommodate proximal path compensation plus the distal bend itself.
        self.segment_command_limits = np.asarray([1.0, 2.0], dtype=float)
        self.actuator_ids = np.asarray(
            [
                mujoco.mj_name2id(
                    model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_t{wire}"
                )
                for wire in range(1, 7)
            ],
            dtype=np.int32,
        )
        if np.any(self.actuator_ids < 0):
            missing = [
                str(wire)
                for wire, actuator_id in enumerate(self.actuator_ids, start=1)
                if actuator_id < 0
            ]
            raise RuntimeError(f"Missing tendon actuators act_t{','.join(missing)}.")

        key_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_KEY, home_key_name
        )
        if key_id >= 0:
            baseline = np.asarray(
                model.key_ctrl[key_id, self.actuator_ids], dtype=float
            )
        else:
            ranges = np.asarray(model.actuator_ctrlrange[self.actuator_ids])
            baseline = np.mean(ranges, axis=1)
        self.baseline_lengths = baseline.copy()
        self.target_lengths = baseline.copy()
        self.segment_vectors = np.zeros((2, 2), dtype=float)
        self.data.ctrl[self.actuator_ids] = self.target_lengths
        try:
            from .section_path_compensation import DistalRoutingCompensation
        except ImportError:
            from section_path_compensation import DistalRoutingCompensation
        self.distal_routing = DistalRoutingCompensation(model, self.actuator_ids[3:], key_id)
        angles = np.radians(self.WIRE_ANGLES_DEG[1])
        self._distal_length_map = -self.tendon_radius_m*math.radians(self.max_bend_deg)*np.column_stack(
            (np.cos(angles), np.sin(angles)))
        self._distal_length_inverse = np.linalg.pinv(self._distal_length_map)
        try:
            from .tendon_reaction_compensation import TendonReactionCompensation
        except ImportError:
            from tendon_reaction_compensation import TendonReactionCompensation
        self.proximal_reaction = TendonReactionCompensation(model, self.actuator_ids)
        proximal_angles = np.radians(self.WIRE_ANGLES_DEG[0])
        self._proximal_length_inverse = np.linalg.pinv(
            -self.tendon_radius_m*math.radians(self.max_bend_deg)*np.column_stack(
                (np.cos(proximal_angles), np.sin(proximal_angles))))

    @staticmethod
    def _clamp_vector(
        vector_xy: Sequence[float], maximum_norm: float = 1.0
    ) -> np.ndarray:
        vector = np.asarray(vector_xy, dtype=float).reshape(2)
        magnitude = float(np.linalg.norm(vector))
        if magnitude > maximum_norm:
            vector = vector * (maximum_norm / magnitude)
        return vector

    def clamp_segment_vector(
        self, segment_index: int, vector_xy: Sequence[float]
    ) -> np.ndarray:
        if segment_index not in (0, 1):
            raise ValueError("segment_index must be 0 (proximal) or 1 (distal).")
        return self._clamp_vector(
            vector_xy, float(self.segment_command_limits[segment_index])
        )

    def lengths_for_vector(
        self, segment_index: int, vector_xy: Sequence[float], *, command_limit=None
    ) -> np.ndarray:
        """Return absolute tendon lengths for one compass vector.

        Compass +X is the 0-degree bending direction and +Y is 90 degrees.
        Radial magnitude maps linearly to the commanded bending angle.
        """
        if segment_index not in (0, 1):
            raise ValueError("segment_index must be 0 (proximal) or 1 (distal).")
        vector = (self.clamp_segment_vector(segment_index, vector_xy) if command_limit is None
                  else self._clamp_vector(vector_xy, float(command_limit)))
        magnitude = float(np.linalg.norm(vector))
        direction = math.atan2(float(vector[1]), float(vector[0]))
        bend_angle = math.radians(self.max_bend_deg * magnitude)
        wire_angles = np.radians(self.WIRE_ANGLES_DEG[segment_index])
        wire_slice = slice(segment_index * 3, segment_index * 3 + 3)
        lengths = self.baseline_lengths[wire_slice] - (
            self.tendon_radius_m
            * bend_angle
            * np.cos(wire_angles - direction)
        )
        actuator_ids = self.actuator_ids[wire_slice]
        lower = self.model.actuator_ctrlrange[actuator_ids, 0]
        upper = self.model.actuator_ctrlrange[actuator_ids, 1]
        return np.clip(lengths, lower, upper)

    def set_segment_vector(
        self, segment_index: int, vector_xy: Sequence[float], *, length_offset_m=None, command_limit=None
    ) -> np.ndarray:
        vector = (self.clamp_segment_vector(segment_index, vector_xy) if command_limit is None
                  else self._clamp_vector(vector_xy, float(command_limit)))
        wire_slice = slice(segment_index * 3, segment_index * 3 + 3)
        self.segment_vectors[segment_index] = vector
        self.target_lengths[wire_slice] = self.lengths_for_vector(
            segment_index, vector, command_limit=command_limit
        )
        if length_offset_m is not None:
            ids = self.actuator_ids[wire_slice]
            self.target_lengths[wire_slice] = np.clip(
                self.target_lengths[wire_slice] + np.asarray(length_offset_m).reshape(3),
                self.model.actuator_ctrlrange[ids, 0], self.model.actuator_ctrlrange[ids, 1])
        self.data.ctrl[self.actuator_ids[wire_slice]] = self.target_lengths[
            wire_slice
        ]
        return self.target_lengths[wire_slice].copy()

    def compensate_distal_vector(self, distal_vector):
        """Local distal bend plus actual proximal routing length change.

        Return an equivalent motor vector and the residual common tendon-length
        offset. Keeping the residual preserves the full three-wire geometry,
        including common shortening at large bends. Raw navigation commands
        continue to use set_segment_vector without this manual compensation.
        """
        change = self.distal_routing.length_change(self.data)
        feedforward = self._distal_length_inverse @ change
        motor = self.clamp_segment_vector(1, np.asarray(distal_vector)+feedforward)
        return motor, change-self._distal_length_map @ feedforward

    def reset(self) -> None:
        self.segment_vectors[:] = 0.0
        self.target_lengths[:] = self.baseline_lengths
        self.data.ctrl[self.actuator_ids] = self.target_lengths
        self.proximal_reaction.last_length_offset_m[:] = 0.
        self.proximal_reaction.last_distal_length_offset_m[:] = 0.
        self.proximal_reaction.last_distal_force_scale = 1.
        self.proximal_reaction.last_moment_residual_nm[:] = 0.

    def balance_proximal_target(self, vector_xy, *, returning_distal=False):
        """Manual-only reaction cancellation after refreshing distal targets."""
        base = self.lengths_for_vector(0, vector_xy, command_limit=1.30)
        lengths = self.proximal_reaction.lengths(self.model, self.data, base,
            returning_distal=returning_distal)
        self.target_lengths[:3] = lengths
        self.target_lengths[3:] = (self.data.ctrl[self.actuator_ids[3:]]
            + self.proximal_reaction.last_distal_length_offset_m)
        self.data.ctrl[self.actuator_ids[:3]] = lengths
        self.data.ctrl[self.actuator_ids[3:]] = self.target_lengths[3:]
        if self.proximal_reaction.last_distal_force_scale < 1.:
            self.segment_vectors[1] = self._distal_length_inverse @ (
                self.target_lengths[3:]-self.baseline_lengths[3:])
        motor = self._proximal_length_inverse @ (lengths-self.baseline_lengths[:3])
        self.segment_vectors[0] = motor
        return motor.copy()

    def tip_position_jacobian(self) -> np.ndarray | None:
        """Physical tip_center sensitivity in local mm/compass-unit.

        Linearize tendon and joint spring forces of the active section. This
        replaces a fixed home-pose matrix; wall constraints/passive deflection
        remain unmodelled and are handled by feedback and the contact guard.
        """
        camera = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "tip_camera")
        tip_site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip_center")
        if camera < 0 or tip_site < 0:
            return None
        dofs = np.asarray([int(self.model.jnt_dofadr[j]) for j in range(self.model.njnt)
                           if self.model.joint(j).name.startswith("section_")], dtype=int)
        if not len(dofs):
            return None
        moment = np.zeros((6, self.model.nv))
        for row, aid in enumerate(self.actuator_ids):
            start, count = int(self.data.moment_rowadr[aid]), int(self.data.moment_rownnz[aid])
            moment[row, self.data.moment_colind[start:start+count]] = self.data.actuator_moment[start:start+count]
        moment = moment[:, dofs]
        stiffness = np.array([self.model.jnt_stiffness[self.model.dof_jntid[v]] for v in dofs])
        kp = self.model.actuator_gainprm[self.actuator_ids, 0]
        inputs = np.zeros((6, 4))
        for section, angles in enumerate(self.WIRE_ANGLES_DEG):
            angles = np.radians(angles)
            inputs[section*3:section*3+3, section*2:section*2+2] = (
                -self.tendon_radius_m*math.radians(self.max_bend_deg)
                * np.column_stack([np.cos(angles), np.sin(angles)]))
        # Woodbury reduction: six tendons instead of a 48-joint dense solve.
        # This is algebraically the same spring equilibrium sensitivity.
        weighted_moment = moment / np.maximum(stiffness, 1e-6)[None, :]
        tendon_hessian = np.diag(1.0 / kp) + weighted_moment @ moment.T
        response = weighted_moment.T @ np.linalg.solve(tendon_hessian, inputs)
        jacp, jacr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, tip_site)
        probe_rotation = self.data.cam_xmat[camera].reshape(3, 3) @ np.diag([-1., 1., -1.])
        return 1000.0 * probe_rotation.T @ jacp[:, dofs] @ response

    def commanded_pull_mm(self) -> np.ndarray:
        """Positive values mean shortening/pulling relative to straight."""
        return (self.baseline_lengths - self.target_lengths) * 1000.0

    def segment_state(self, segment_index: int) -> dict[str, object]:
        vector = self.segment_vectors[segment_index]
        magnitude = float(np.linalg.norm(vector))
        direction_deg = (
            math.degrees(math.atan2(float(vector[1]), float(vector[0]))) % 360.0
            if magnitude > 1e-9
            else 0.0
        )
        wire_slice = slice(segment_index * 3, segment_index * 3 + 3)
        return {
            "bend_deg": self.max_bend_deg * magnitude,
            "direction_deg": direction_deg,
            "lengths_m": self.target_lengths[wire_slice].copy(),
            "pull_mm": self.commanded_pull_mm()[wire_slice].copy(),
        }
