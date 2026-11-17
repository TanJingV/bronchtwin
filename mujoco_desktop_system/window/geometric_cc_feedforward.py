"""Read-only two-section geometric feedforward using a private MuJoCo data copy.

This builds a reference shape, not a force-equilibrium or collision solution.
Only the private data object's active-joint qpos is assigned. Live qpos, ctrl,
controller state and the shared model are never written, and no mj_step runs.
"""
from __future__ import annotations

import math
import mujoco
import numpy as np


def _unit(value):
    value = np.asarray(value, dtype=float)
    length = float(np.linalg.norm(value))
    return value/max(length, 1e-12)


def _cap_sections(value, maximum):
    value = np.asarray(value, dtype=float).reshape(2, 2)
    return value*np.minimum(1., maximum/np.maximum(np.linalg.norm(value, axis=1), 1e-12))[:, None]


class GeometricCCFeedforward:
    """Fit two bounded constant-curvature sections to a sampled route.

    ``reference(sample_world_mm, progress_mm)`` expects a scalar arclength
    sampler returning world-frame 3-D millimetres, with explicit negative-arc
    entry extension. Optional actual frames use ``position_world_m`` and
    ``rotation_world`` (material axes: +X is forward). Defaults read existing
    base_frame/interface_center site poses. No camera/probe-axis assumption is
    involved in the geometric reference.

    At the current model's dimensions, flexible windows are [s-54,s-33] and
    [s-27,s-6] mm; rigid windows are [s-33,s-27] and [s-6,s]. These offsets are
    recovered from the real body chain, not assumed to be two equal halves.
    """

    def __init__(self, controller):
        self.controller = controller
        self.model, self.live = controller.model, controller.data
        self.reference_data = mujoco.MjData(self.model)
        m = self.model
        self.base_site = m.site('base_frame').id
        self.interface_site = m.site('interface_center').id
        self.tip_site = m.site('tip_center').id
        self.interface_body = int(m.site_bodyid[self.interface_site])
        self.distal_base_body = m.body('section_2_mount').id
        self.distal_rigid_body = m.body('distal_tip_rigid').id
        self.qpos_ids = []
        self.joint_counts = []
        self.max_component_norm = []
        for section in (1, 2):
            pairs = []
            j = 0
            while mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f'section_{section}_joint_{j}_y') >= 0:
                ids = [m.joint(f'section_{section}_joint_{j}_{axis}').id for axis in ('y', 'z')]
                pairs.append(m.jnt_qposadr[ids])
                ranges = m.jnt_range[ids]
                if not np.all(m.jnt_limited[ids]) or not np.allclose(ranges[:, 0], -ranges[:, 1]):
                    raise ValueError('Geometric CC helper requires symmetric bounded active hinges')
                j += 1
            if not pairs:
                raise ValueError(f'Missing active hinges in section {section}')
            ids = np.asarray(pairs, dtype=int)
            self.qpos_ids.append(ids)
            self.joint_counts.append(len(ids))
            joint_ids = [m.joint(f'section_{section}_joint_{k}_{a}').id
                         for k in range(len(ids)) for a in ('y', 'z')]
            self.max_component_norm.append(float(np.min(m.jnt_range[joint_ids, 1]))*len(ids)/math.radians(controller.max_bend_deg))
        self.tendon_ids = m.actuator_trnid[controller.actuator_ids, 0].copy()
        self.motor_to_length = np.zeros((6, 4))
        for group, angles in enumerate(controller.WIRE_ANGLES_DEG):
            radians = np.radians(angles)
            self.motor_to_length[group*3:group*3+3, group*2:group*2+2] = (
                -controller.tendon_radius_m*math.radians(controller.max_bend_deg)
                *np.column_stack((np.cos(radians), np.sin(radians))))
        self.length_to_motor = np.linalg.pinv(self.motor_to_length)
        self._build_samples()

    def _build_samples(self):
        m = self.model
        body = int(m.site_bodyid[self.tip_site])
        distances = {body: float(m.site_pos[self.tip_site, 0])}
        while body > 0:
            parent = int(m.body_parentid[body])
            distances[parent] = distances[body]+float(np.linalg.norm(m.body_pos[body]))
            body = parent
        self._nodes = []

        def site(name, label):
            sid = m.site(name).id
            bid = int(m.site_bodyid[sid])
            local = m.site_pos[sid].copy()
            self._nodes.append((label, bid, local, 1000.*(distances[bid]-local[0])))

        def point(bid, x, label):
            self._nodes.append((label, bid, np.array([x, 0., 0.]), 1000.*(distances[bid]-x)))

        site('base_frame', 'base')
        site('measurement_kp_1', 'proximal_7mm')
        site('measurement_kp_2', 'proximal_14mm')
        site('interface_center', 'proximal_end')
        spacer_length = float(m.body_pos[self.distal_base_body, 0])
        tip_length = float(m.site_pos[self.tip_site, 0])
        point(self.interface_body, .5*spacer_length, 'interface_rigid_mid')
        point(self.distal_base_body, 0., 'distal_base')
        site('measurement_kp_4', 'distal_7mm')
        site('measurement_kp_5', 'distal_14mm')
        point(self.distal_rigid_body, 0., 'distal_end')
        point(self.distal_rigid_body, .5*tip_length, 'distal_rigid_mid')
        site('tip_center', 'tip')
        self.offsets_mm = np.array([node[3] for node in self._nodes])
        offset = dict(zip([node[0] for node in self._nodes], self.offsets_mm))
        self.flexible_offsets = np.array([[offset['base'], offset['proximal_end']],
                                          [offset['distal_base'], offset['distal_end']]])
        self.rigid_offsets = np.array([[offset['proximal_end'], offset['distal_base']],
                                       [offset['distal_end'], offset['tip']]])

    def _read_frame(self, site, override):
        if override is None:
            position = self.live.site_xpos[site].copy()
            rotation = self.live.site_xmat[site].reshape(3, 3).copy()
        else:
            position = np.asarray(override['position_world_m'], dtype=float)
            rotation = np.asarray(override['rotation_world'], dtype=float)
        if position.shape != (3,) or rotation.shape != (3, 3) or not np.isfinite(position).all() or not np.isfinite(rotation).all():
            raise ValueError('Frames require finite position_world_m (3) and rotation_world (3,3)')
        if not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-7) or np.linalg.det(rotation) < 0.:
            raise ValueError('rotation_world must be a proper orthonormal material frame')
        return position, rotation

    def _set_reference(self, sections):
        for section, ids in enumerate(self.qpos_ids):
            bending = math.radians(self.controller.max_bend_deg)*sections[section]
            self.reference_data.qpos[ids] = np.array([-bending[1], bending[0]])/self.joint_counts[section]
        mujoco.mj_kinematics(self.model, self.reference_data)

    def _reference_points(self, transform, translation):
        d = self.reference_data
        return np.array([1000.*(transform@(d.xpos[bid]+d.xmat[bid].reshape(3, 3)@local)+translation)
                         for _, bid, local, _ in self._nodes])

    def reference(self, route_sample_world_mm, tip_progress_mm, *, base_frame_world=None,
                  interface_frame_world=None, max_section_bend_norm=.95,
                  fit_iterations=3, section_seed=None):
        """Compute a geometric absolute command reference; never apply it.

        The low-dimensional fit minimizes per-site path-normal position errors
        plus weak flexible-end tangent errors. Rigid spacers are represented
        by the actual model. Shape errors are reported without hiding axial or
        non-constant-curvature mismatch. Optional section_seed is an absolute
        geometric reference, not an integrator update.
        """
        progress = float(tip_progress_mm)
        maximum = float(max_section_bend_norm)
        if not np.isfinite(progress) or not np.isfinite(maximum) or maximum < 0.:
            raise ValueError('Progress and nonnegative bend limit must be finite')
        maximum = min(maximum, min(self.max_component_norm))
        iterations = int(fit_iterations)
        if iterations != fit_iterations or not 0 <= iterations <= 20:
            raise ValueError('fit_iterations must be an integer in 0..20')
        base_pos, base_rotation = self._read_frame(self.base_site, base_frame_world)
        _, interface_rotation = self._read_frame(self.interface_site, interface_frame_world)

        def point(s):
            p = np.asarray(route_sample_world_mm(float(s)), dtype=float)
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError('Route sampler must return finite world-mm vectors, including negative arc')
            return p

        def tangent(s):
            vector = point(s+1.)-point(s-1.)
            if np.linalg.norm(vector) <= 1e-9:
                raise ValueError('Route sampler has an undefined tangent at a requested station')
            return _unit(vector)

        flexible = progress-self.flexible_offsets
        rigid = progress-self.rigid_offsets
        stations = progress-self.offsets_mm
        targets = np.array([point(s) for s in stations])
        tangents = np.array([tangent(s) for s in stations])
        projectors = np.eye(3)[None]-tangents[:, :, None]*tangents[:, None, :]
        end_tangents = np.array([tangent(window[1]) for window in flexible])
        if section_seed is None:
            sections = []
            for frame, window in zip((base_rotation, interface_rotation), flexible):
                a, b = tangent(window[0]), tangent(window[1])
                cross = np.cross(a, b)
                sine = float(np.linalg.norm(cross))
                angle = math.atan2(sine, float(np.clip(a@b, -1., 1.)))
                if sine <= 1e-9 and a@b < 0.:
                    # Curvature from adjacent tangents chooses the turn plane
                    # for a 180-degree window instead of silently using zero.
                    cross = np.cross(a, tangent(float(np.mean(window))))
                    if np.linalg.norm(cross) <= 1e-9:
                        cross = frame[:, 2]
                omega = frame.T@(_unit(cross)*angle)
                sections.append([omega[2]/math.radians(self.controller.max_bend_deg),
                                 -omega[1]/math.radians(self.controller.max_bend_deg)])
            sections = _cap_sections(sections, maximum)
        else:
            sections = np.asarray(section_seed, dtype=float)
            if sections.shape != (2, 2) or not np.isfinite(sections).all():
                raise ValueError('section_seed must be a finite (2,2) absolute reference')
            sections = _cap_sections(sections, maximum)
        seed = sections.copy()

        mujoco.mj_copyData(self.reference_data, self.model, self.live)
        live_base_rotation = self.live.site_xmat[self.base_site].reshape(3, 3)
        transform = base_rotation@live_base_rotation.T
        translation = base_pos-transform@self.live.site_xpos[self.base_site]
        self._set_reference(np.zeros((2, 2)))
        mujoco.mj_tendon(self.model, self.reference_data)
        straight_lengths = self.reference_data.ten_length[self.tendon_ids].copy()

        def evaluate(candidate):
            self._set_reference(candidate)
            points = self._reference_points(transform, translation)
            normal_errors = np.einsum('nij,nj->ni', projectors, points-targets)
            direction = np.array([transform@self.reference_data.xmat[body].reshape(3, 3)[:, 0]
                                  for body in (self.interface_body, self.distal_rigid_body)])
            return np.r_[normal_errors.ravel(), (3.*(direction-end_tangents)).ravel()]

        initial_residual = evaluate(sections)
        residual = initial_residual.copy()
        accepted = 0
        for _ in range(iterations):
            if float(residual@residual) < 1e-12:
                break
            jacobian = np.empty((len(residual), 4))
            step = 1e-4
            for column in range(4):
                direction = np.zeros(4)
                direction[column] = step
                jacobian[:, column] = (evaluate(sections+direction.reshape(2, 2))
                    -evaluate(sections-direction.reshape(2, 2)))/(2.*step)
            delta = -np.linalg.solve(jacobian.T@jacobian+.25*np.eye(4), jacobian.T@residual).reshape(2, 2)
            delta = _cap_sections(delta, .20)
            improved = False
            for fraction in (1., .5, .25):
                candidate = _cap_sections(sections+fraction*delta, maximum)
                trial = evaluate(candidate)
                if float(trial@trial) < float(residual@residual)-1e-12:
                    sections, residual = candidate, trial
                    accepted += 1
                    improved = True
                    break
            if not improved:
                break
        residual = evaluate(sections)
        reference_points = self._reference_points(transform, translation)
        mujoco.mj_tendon(self.model, self.reference_data)
        lengths = self.reference_data.ten_length[self.tendon_ids].copy()
        geometric_targets = self.controller.baseline_lengths+lengths-straight_lengths
        motor = (self.length_to_motor@(geometric_targets-self.controller.baseline_lengths)).reshape(2, 2)
        motor_limits = np.asarray(self.controller.segment_command_limits)
        bounded_motor = motor*np.minimum(1., motor_limits/np.maximum(np.linalg.norm(motor, axis=1), 1e-12))[:, None]
        unconstrained_targets = self.controller.baseline_lengths+self.motor_to_length@motor.ravel()
        bounded_targets = np.r_[self.controller.lengths_for_vector(0, bounded_motor[0]),
                                self.controller.lengths_for_vector(1, bounded_motor[1])]
        lower, upper = self.model.actuator_ctrlrange[self.controller.actuator_ids].T
        euclidean_error = np.linalg.norm(reference_points-targets, axis=1)
        normal_error = np.linalg.norm(np.einsum('nij,nj->ni', projectors, reference_points-targets), axis=1)
        result = dict(
            geometric_motor_reference=bounded_motor,
            unconstrained_motor_reference=motor,
            geometric_section_reference=sections,
            geometric_section_seed=seed,
            reference_tendon_lengths_m=lengths,
            geometric_length_targets_m=geometric_targets,
            bounded_motor_length_targets_m=bounded_targets,
            unexpressible_length_residual_mm=1000.*(unconstrained_targets-geometric_targets),
            bounded_length_residual_mm=1000.*(bounded_targets-geometric_targets),
            command_bounds=dict(motor_norms=np.linalg.norm(motor, axis=1).tolist(),
                motor_limits=motor_limits.tolist(),
                radial_clipping_required=bool(np.any(np.linalg.norm(motor, axis=1)>motor_limits+1e-12)),
                tendon_ctrl_clipping_required=bool(np.any((unconstrained_targets<lower-1e-12)|(unconstrained_targets>upper+1e-12))),
                geometric_section_norms=np.linalg.norm(sections, axis=1).tolist(),
                geometric_section_limit=maximum),
            flexible_windows_mm=flexible,
            rigid_windows_mm=rigid,
            reference_shape=dict(labels=[node[0] for node in self._nodes], stations_mm=stations,
                target_world_mm=targets, reference_world_mm=reference_points,
                euclidean_error_mm=euclidean_error, normal_error_mm=normal_error,
                max_euclidean_error_mm=float(euclidean_error.max()),
                rms_euclidean_error_mm=float(np.sqrt(np.mean(euclidean_error**2))),
                max_normal_error_mm=float(normal_error.max())),
            fit=dict(accepted_iterations=accepted, initial_cost=float(initial_residual@initial_residual),
                     final_cost=float(residual@residual)),
            limitations=[
                'Virtual two-section constant-curvature geometry; no collision or equilibrium solve.',
                'Reference lengths preserve baseline pretension, but do not balance joint spring/contact forces.',
                'Non-constant-curvature routes and rigid spacers can leave substantial reported shape error.',
                'Output is absolute geometric motor feedforward; caller still enforces live rate/section/outlet limits.',
            ],
        )
        return result
