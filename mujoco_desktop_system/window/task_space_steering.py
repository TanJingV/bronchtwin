"""Pure NumPy tip-pose / body-shape steering proposal; no simulator mutation.

Inputs and Jacobian rows share the current tip/probe frame; Jacobian columns
are the four normalized tendon motor commands. This is a local geometric
proposal. The caller owns force limits, forward feed, command/rate limits,
physical integration, branch association and endpoint/exit decisions.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class TaskSpaceSteeringConfig:
    orientation_length_mm: float = 12.
    damping_mm_per_compass: float = 2.
    shape_weight: float = .15
    posture_length_mm_per_compass: float = 3.
    max_position_error_mm: float = 8.
    max_orientation_error_deg: float = 35.
    trust_radius_compass: float = .04
    secondary_leak_absolute_mm: float = .05
    secondary_leak_relative: float = .05


_MOTOR_MAP = np.array([[.94, -.026], [0., .92]])
_SECTION_MAP = np.block([[np.eye(2), np.zeros((2, 2))], [-_MOTOR_MAP, np.eye(2)]])


def _array(value, shape, name):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must have finite shape {shape}')
    return array


def _limited(vector, maximum):
    return vector*min(1., maximum/max(float(np.linalg.norm(vector)), 1e-12))


def _orientation_error(axis, position_error):
    """Rotation-vector error taking local +Z to the requested physical axis."""
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-12:
        raise ValueError('desired_axis_local must have nonzero length')
    axis = axis/norm
    cross = np.array([-axis[1], axis[0]])
    sine = float(np.linalg.norm(cross))
    angle = math.atan2(sine, float(axis[2]))
    antipodal = sine <= 1e-9 and axis[2] < 0.
    if antipodal:
        # The exactly opposite direction has no unique turn plane. Use the
        # requested lateral displacement if available, otherwise an explicit,
        # deterministic +Y turn. Report it so feed logic can remain conservative.
        cross = np.array([-position_error[1], position_error[0]])
        if np.linalg.norm(cross) <= 1e-9:
            cross = np.array([0., 1.])
        return cross/np.linalg.norm(cross)*angle, angle, True
    return cross*(angle/max(sine, 1e-12)), angle, False


def _trust_scale(delta, radius):
    largest = max(float(np.linalg.norm(delta.reshape(2, 2), axis=1).max()),
                  float(np.linalg.norm((_SECTION_MAP@delta).reshape(2, 2), axis=1).max()))
    return min(1., radius/max(largest, 1e-12))


def _remaining_trust_scale(primary, secondary, radius):
    """Largest secondary scale preserving the already accepted primary step."""
    scale = 1.
    for transform in (np.eye(4), _SECTION_MAP):
        first = (transform@primary).reshape(2, 2)
        second = (transform@secondary).reshape(2, 2)
        for p, d in zip(first, second):
            if np.linalg.norm(p+d) <= radius:
                continue
            a, b = float(d@d), float(2.*(p@d))
            c = min(0., float(p@p-radius**2))
            if a > 1e-24:
                bound = (-b+math.sqrt(max(0., b*b-4.*a*c)))/(2.*a)
                scale = min(scale, max(0., bound))
    return scale


def solve_task_space_steering(motor, observation, position_error_local,
                              desired_axis_local, shape_errors_local=None,
                              q_reference=None, *, position_projector=None,
                              shape_projectors_local=None, config=None):
    """Return bounded ``delta_motor`` / ``proposal_motor`` and diagnostics.

    Primary task: projected tip position error in mm plus tip rotation-vector
    XY error in radians times a 12 mm characteristic length. Default position
    rows are probe XY; pass a 3x3 identity for terminal 3-D position correction.
    A supplied Kx3 projector/basis is applied to BOTH error and Jacobian.

    Secondary task: body shape errors (mm, weight .15) and absolute section-like
    motor posture relative to q_reference (zero by default, weak 3 mm/command).
    It is solved through a damped primary nullspace; its possible primary-task
    leakage is explicitly capped. Primary motion reserves trust radius first.
    All outputs are proposals, not physical bend measurements or velocities.
    """
    cfg = config or TaskSpaceSteeringConfig()
    values = np.asarray(list(vars(cfg).values()), dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0.) or cfg.damping_mm_per_compass <= 0.:
        raise ValueError('Task weights/limits must be finite and nonnegative; damping must be positive')
    q = _array(motor, (2, 2), 'motor').reshape(4)
    reference = np.zeros(4) if q_reference is None else _array(q_reference, (2, 2), 'q_reference').reshape(4)
    error = _array(position_error_local, (3,), 'position_error_local')
    axis = _array(desired_axis_local, (3,), 'desired_axis_local')
    jp = _array(observation['tip_position_jacobian_local'], (3, 4), 'tip_position_jacobian_local')
    jr = _array(observation['tip_angular_jacobian_local'], (3, 4), 'tip_angular_jacobian_local')
    projector = np.eye(3)[:2] if position_projector is None else np.asarray(position_projector, dtype=float)
    if projector.ndim != 2 or projector.shape[1] != 3 or not 1 <= len(projector) <= 3 or not np.isfinite(projector).all():
        raise ValueError('position_projector must be a finite Kx3 matrix, K in 1..3')
    projected_error = _limited(projector@error, cfg.max_position_error_mm)
    angular_error, heading_rad, antipodal = _orientation_error(axis, error)
    angular_error = _limited(angular_error, math.radians(cfg.max_orientation_error_deg))
    primary_matrix = np.vstack([projector@jp, cfg.orientation_length_mm*jr[:2]])
    primary_target = np.r_[projected_error, cfg.orientation_length_mm*angular_error]
    damping2 = cfg.damping_mm_per_compass**2
    hessian = primary_matrix.T@primary_matrix+damping2*np.eye(4)
    inverse = np.linalg.solve(hessian, primary_matrix.T)
    primary = inverse@primary_target
    primary_scale = _trust_scale(primary, cfg.trust_radius_compass)
    primary *= primary_scale
    nullspace = np.eye(4)-inverse@primary_matrix
    secondary_matrices, secondary_targets = [], []
    shape_count = 0
    if shape_errors_local is not None:
        shape_errors = np.asarray(shape_errors_local, dtype=float)
        if shape_errors.ndim != 2 or shape_errors.shape[1] != 3 or not np.isfinite(shape_errors).all():
            raise ValueError('shape_errors_local must have finite shape (N,3)')
        shape_count = len(shape_errors)
        shape_j = _array(observation['shape_position_jacobians_local'],
                         (shape_count, 3, 4), 'shape_position_jacobians_local')
        projectors = shape_projectors_local
        if projectors is None:
            projectors = observation.get('shape_projectors_local')
        if projectors is None:
            projectors = np.repeat(np.eye(3)[None], shape_count, axis=0)
        projectors = _array(projectors, (shape_count, 3, 3), 'shape_projectors_local')
        projected_j = np.einsum('nij,njk->nik', projectors, shape_j)
        projected_errors = np.einsum('nij,nj->ni', projectors, shape_errors)
        # Normalize by point count so adding samples cannot silently increase
        # the total body task priority over tip pose.
        weight = math.sqrt(cfg.shape_weight/max(1, shape_count))
        secondary_matrices.append(weight*projected_j.reshape(-1, 4))
        secondary_targets.append(weight*projected_errors.ravel())
    secondary_matrices.append(cfg.posture_length_mm_per_compass*_SECTION_MAP)
    secondary_targets.append(cfg.posture_length_mm_per_compass*_SECTION_MAP@(reference-q))
    secondary_matrix = np.vstack(secondary_matrices)
    secondary_target = np.concatenate(secondary_targets)
    projected_secondary = secondary_matrix@nullspace
    correction = np.linalg.solve(projected_secondary.T@projected_secondary+damping2*np.eye(4),
        projected_secondary.T@(secondary_target-secondary_matrix@primary))
    secondary = nullspace@correction
    primary_residual = primary_matrix@primary-primary_target
    leak_budget = cfg.secondary_leak_absolute_mm+cfg.secondary_leak_relative*float(np.linalg.norm(primary_residual))
    leak = float(np.linalg.norm(primary_matrix@secondary))
    secondary_scale = min(1., leak_budget/max(leak, 1e-12),
                          _remaining_trust_scale(primary, secondary, cfg.trust_radius_compass))
    secondary *= secondary_scale
    delta = primary+secondary
    predicted = primary_matrix@delta-primary_target
    shape_residual = secondary_matrix@delta-secondary_target
    diagnostic = dict(
        position_task_rows=len(projector), shape_task_points=shape_count,
        heading_error_deg=math.degrees(heading_rad), heading_antipodal=bool(antipodal),
        orientation_error_used_rad=angular_error.tolist(),
        primary_singular_values_mm_per_compass=np.linalg.svd(primary_matrix, compute_uv=False).tolist(),
        primary_task_rank=int(np.linalg.matrix_rank(primary_matrix)),
        primary_step_scale=float(primary_scale), secondary_step_scale=float(secondary_scale),
        primary_residual_before_mm=(-primary_target).tolist(),
        predicted_primary_residual_mm=predicted.tolist(),
        primary_only_residual_norm_mm=float(np.linalg.norm(primary_residual)),
        predicted_primary_residual_norm_mm=float(np.linalg.norm(predicted)),
        secondary_primary_leak_mm=float(np.linalg.norm(primary_matrix@secondary)),
        secondary_primary_leak_budget_mm=float(leak_budget),
        predicted_secondary_residual_norm_mm=float(np.linalg.norm(shape_residual)),
        posture_error_before=float(np.linalg.norm(_SECTION_MAP@(q-reference))),
        posture_error_after=float(np.linalg.norm(_SECTION_MAP@(q+delta-reference))),
        motor_delta_norms=np.linalg.norm(delta.reshape(2, 2), axis=1).tolist(),
        section_like_delta_norms=np.linalg.norm((_SECTION_MAP@delta).reshape(2, 2), axis=1).tolist(),
        trust_radius_compass=cfg.trust_radius_compass,
        coordinate_frame='current physical tip/probe axes; motor command columns',
    )
    return dict(delta_motor=delta.reshape(2, 2), proposal_motor=(q+delta).reshape(2, 2),
                diagnostics=diagnostic)
