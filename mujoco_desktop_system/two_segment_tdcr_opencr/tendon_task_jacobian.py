"""Read-only multi-point task sensitivities for the existing tendon controller.

These are the same unconstrained tendon/joint-spring linearization used by
``tip_position_jacobian``. Contacts, passive-shaft compliance, tendon saturation
and inertia are not part of this approximation. The observed poses are actual
MuJoCo poses; a proposed command still needs closed-loop physical verification.
"""
from __future__ import annotations

import math
import mujoco
import numpy as np


class TendonTaskObserver:
    """Sample several existing sites using one motor-to-joint response solve.

    Every Jacobian has four columns in *motor compass* coordinates. The probe
    frame matches ``TendonCompassController.tip_position_jacobian``; its origin
    for the reported relative positions is the physical ``tip_center`` site.
    ``angular_jacobian_rad`` is rotation in radians per compass unit, not a
    measured angular speed. Multiplying it by motor rate gives angular speed
    only within this quasi-static, unconstrained linearization.

    The 14 mm sites are named explicitly: they are not section midpoints.
    The active base has zero sensitivity to downstream active-joint commands;
    observing its displacement can reveal passive-shaft motion but does not
    add a controllable degree of freedom.

    Call after the simulation has refreshed kinematics and actuator moments.
    This class never calls forward/step or modifies model/data/control state.
    """

    TASK_SITES = (
        ('tip', 'tip_center'),
        ('proximal_14mm', 'measurement_kp_2'),
        ('interface', 'interface_center'),
        ('distal_14mm', 'measurement_kp_5'),
        ('active_base', 'base_frame'),
    )

    def __init__(self, controller):
        self.controller = controller
        self.model, self.data = controller.model, controller.data
        model = self.model
        self.actuator_ids = np.asarray(controller.actuator_ids, dtype=int).copy()
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, 'tip_camera')
        self.site_ids = {
            key: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
            for key, name in self.TASK_SITES
        }
        self.dofs = np.asarray([
            int(model.jnt_dofadr[j]) for j in range(model.njnt)
            if (model.joint(j).name or '').startswith('section_')
        ], dtype=int)
        self.dof_joint_ids = model.dof_jntid[self.dofs].copy()
        self.available = bool(self.camera_id >= 0 and self.site_ids['tip'] >= 0 and len(self.dofs))
        self.missing_sites = tuple(name for key, name in self.TASK_SITES if self.site_ids[key] < 0)
        self.offsets_mm = self._backbone_offsets()
        self._inputs = np.zeros((6, 4))
        for section, angles in enumerate(controller.WIRE_ANGLES_DEG):
            angles = np.radians(angles)
            self._inputs[section*3:section*3+3, section*2:section*2+2] = (
                -controller.tendon_radius_m*math.radians(controller.max_bend_deg)
                * np.column_stack((np.cos(angles), np.sin(angles))))
        self._moment = np.zeros((6, model.nv))
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._probe_signs = np.diag([-1., 1., -1.])

    def _backbone_offsets(self):
        """Rest arclength to tip along the actual ordered body/joint chain.

        Model segments advance along their local +X axis. Sum those physical
        body offsets and the two site offsets; do not use the current bent
        endpoint chord. This also includes the actual inter-section spacer.
        """
        model = self.model
        tip_site = self.site_ids['tip']
        if tip_site < 0:
            return {}
        tip_body = int(model.site_bodyid[tip_site])
        distances = {tip_body: float(model.site_pos[tip_site, 0])}
        body = tip_body
        while body > 0:
            length = float(np.linalg.norm(model.body_pos[body]))
            parent = int(model.body_parentid[body])
            distances[parent] = distances[body]+length
            body = parent
        result = {}
        for key, site in self.site_ids.items():
            if site < 0:
                continue
            body = int(model.site_bodyid[site])
            if body in distances:
                result[key] = 1000.*(distances[body]-float(model.site_pos[site, 0]))
        return result

    def _joint_response(self):
        """Same six-tendon Woodbury solve as the original tip-only API."""
        model, data = self.model, self.data
        self._moment.fill(0.)
        for row, actuator in enumerate(self.actuator_ids):
            start, count = int(data.moment_rowadr[actuator]), int(data.moment_rownnz[actuator])
            self._moment[row, data.moment_colind[start:start+count]] = data.actuator_moment[start:start+count]
        moment = self._moment[:, self.dofs]
        # Read tunable material and actuator gains each sample, not at startup.
        stiffness = model.jnt_stiffness[self.dof_joint_ids]
        gain = model.actuator_gainprm[self.actuator_ids, 0]
        weighted = moment / np.maximum(stiffness, 1e-6)[None, :]
        hessian = np.diag(1./gain) + weighted @ moment.T
        return weighted.T @ np.linalg.solve(hessian, self._inputs)

    def sample(self):
        """Return actual task poses and approximate 3x4 motor sensitivities.

        Returns ``None`` when the tip/camera/active joints required by the
        original tip-only API are absent. Optional missing sites are omitted
        and named in ``missing_sites`` so older custom models can fall back.
        """
        if not self.available:
            return None
        model, data = self.model, self.data
        response = self._joint_response()
        rotation = data.cam_xmat[self.camera_id].reshape(3, 3) @ self._probe_signs
        tip = data.site_xpos[self.site_ids['tip']].copy()
        tasks = {}
        for key, name in self.TASK_SITES:
            site = self.site_ids[key]
            if site < 0:
                continue
            mujoco.mj_jacSite(model, data, self._jacp, self._jacr, site)
            position = data.site_xpos[site].copy()
            direction = data.site_xmat[site].reshape(3, 3)[:, 0].copy()
            position_jacobian_world = 1000.*self._jacp[:, self.dofs] @ response
            angular_jacobian_world = self._jacr[:, self.dofs] @ response
            # d(forward)/du = angular_response cross forward.
            direction_jacobian_world = np.cross(angular_jacobian_world.T, direction).T
            tasks[key] = dict(
                site_name=name, site_id=int(site), body_id=int(model.site_bodyid[site]),
                offset_mm=self.offsets_mm.get(key),
                position_world_m=position, direction_world=direction,
                position_probe_mm=1000.*rotation.T @ (position-tip),
                direction_probe=rotation.T @ direction,
                position_jacobian_mm=rotation.T @ position_jacobian_world,
                angular_jacobian_rad=rotation.T @ angular_jacobian_world,
                direction_jacobian=rotation.T @ direction_jacobian_world,
                position_jacobian_world_mm=position_jacobian_world,
                angular_jacobian_world_rad=angular_jacobian_world,
                direction_jacobian_world=direction_jacobian_world,
            )
        shape_keys = tuple(key for key in ('proximal_14mm', 'interface', 'distal_14mm')
                           if key in tasks)
        return dict(
            coordinate_basis='motor_compass', position_reference='physical_tip_center',
            probe_rotation_world=rotation, tip_position_world_m=tip,
            tasks=tasks, missing_sites=self.missing_sites,
            tip_position_jacobian_local=tasks['tip']['position_jacobian_mm'],
            tip_angular_jacobian_local=tasks['tip']['angular_jacobian_rad'],
            tip_direction_local=tasks['tip']['direction_probe'],
            shape_site_keys=shape_keys,
            shape_offsets_mm=np.asarray([self.offsets_mm[key] for key in shape_keys]),
            shape_positions_local_mm=np.asarray([tasks[key]['position_probe_mm'] for key in shape_keys]).reshape(-1, 3),
            shape_position_jacobians_local=np.asarray([tasks[key]['position_jacobian_mm'] for key in shape_keys]).reshape(-1, 3, 4),
        )
