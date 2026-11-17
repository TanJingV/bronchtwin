"""Joint path/shape DLS proposal in current physical tip/probe coordinates.

Tip position, body path-normal errors, weak tip orientation and absolute
section-like posture share one weighted least-squares objective. There is no
nullspace hierarchy: body shape can trade against tip pose when necessary.
The caller owns path association, physical integration and actuator limits.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PathShapeSteeringConfig:
    orientation_length_mm: float = 3.
    damping_mm_per_compass: float = 2.
    shape_weight: float = 1.
    posture_length_mm_per_compass: float = 1.
    max_position_error_mm: float = 8.
    max_orientation_error_deg: float = 35.
    trust_radius_compass: float = .04


_MOTOR_MAP = np.array([[.94, -.026], [0., .92]])
_SECTION_MAP = np.block([[np.eye(2), np.zeros((2, 2))], [-_MOTOR_MAP, np.eye(2)]])


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name} must have finite shape {shape}')
    return result


def _clip_norm(vector, maximum):
    return vector*min(1., maximum/max(float(np.linalg.norm(vector)), 1e-12))


def _axis_error(axis, position_error):
    length = float(np.linalg.norm(axis))
    if length <= 1e-12:
        raise ValueError('desired_axis_local must have nonzero length')
    axis = axis/length
    cross = np.array([-axis[1], axis[0]])
    sine = float(np.linalg.norm(cross))
    angle = math.atan2(sine, float(axis[2]))
    antipodal = sine <= 1e-9 and axis[2] < 0.
    if antipodal:
        cross = np.array([-position_error[1], position_error[0]])
        if np.linalg.norm(cross) <= 1e-9:
            cross = np.array([0., 1.])
        return cross/np.linalg.norm(cross)*angle, angle, True
    return cross*(angle/max(sine, 1e-12)), angle, False


def _residual_summary(before, after, units):
    return dict(units=units, before=before.tolist(), after=after.tolist(),
                before_norm=float(np.linalg.norm(before)),
                after_norm=float(np.linalg.norm(after)))


def solve_path_shape_steering(motor, observation, position_error_local,
                             desired_axis_local, shape_errors_local=None,
                             q_reference=None, *, position_projector=None,
                             shape_projectors_local=None, shape_point_weights=None,
                             config=None):
    """Return ``delta_motor`` / ``proposal_motor`` (2x2) and diagnostics.

    All position errors are mm, angular Jacobians rad/normalized motor command,
    and motor columns match the existing task-space solver. Default tip rows
    are probe XY; pass a path-normal projector or identity for a 3-D terminal
    task. Every projector acts on both the error and its Jacobian.

    Objective: ||P J_tip d - clip(P e_tip)||² +
      sum_i w_i ||P_i J_i d - clip(P_i e_i)||² +
      ||L_orientation (J_rotation_xy d - clipped_angle_xy)||² +
      ||L_posture D(q+d-q_reference)||² + damping² ||d||².

    Each position target is norm-limited to 8 mm. ``shape_point_weights`` are
    nonnegative relative weights, normalized to the total ``shape_weight``
    (default 1). Equal weights therefore do not grow when samples are added.
    All-zero relative weights disable the shape task. D maps motor commands to
    the calibrated section-like command representation, not measured bends.
    The final step uniformly respects both motor and D-section trust radii.
    """
    cfg = config or PathShapeSteeringConfig()
    config_values = np.asarray([getattr(cfg, key) for key in PathShapeSteeringConfig.__dataclass_fields__], dtype=float)
    if not np.isfinite(config_values).all() or np.any(config_values < 0.) or cfg.damping_mm_per_compass <= 0.:
        raise ValueError('Task weights/limits must be finite and nonnegative; damping must be positive')
    q = _array(motor, (2, 2), 'motor').reshape(4)
    reference = np.zeros(4) if q_reference is None else _array(q_reference, (2, 2), 'q_reference').reshape(4)
    error = _array(position_error_local, (3,), 'position_error_local')
    axis = _array(desired_axis_local, (3,), 'desired_axis_local')
    jp = _array(observation['tip_position_jacobian_local'], (3, 4), 'tip_position_jacobian_local')
    jr = _array(observation['tip_angular_jacobian_local'], (3, 4), 'tip_angular_jacobian_local')[:2]
    projector = np.eye(3)[:2] if position_projector is None else np.asarray(position_projector, dtype=float)
    if projector.ndim != 2 or projector.shape[1] != 3 or not 1 <= len(projector) <= 3 or not np.isfinite(projector).all():
        raise ValueError('position_projector must be a finite Kx3 matrix, K in 1..3')
    position_j = projector@jp
    raw_position_error = projector@error
    position_target = _clip_norm(raw_position_error, cfg.max_position_error_mm)
    angular_error, heading_rad, antipodal = _axis_error(axis, error)
    angular_target = _clip_norm(angular_error, math.radians(cfg.max_orientation_error_deg))

    shape_count = 0
    shape_j = np.empty((0, 3, 4))
    raw_shape_errors = shape_targets = np.empty((0, 3))
    shape_weights = np.empty(0)
    if shape_errors_local is not None:
        errors = np.asarray(shape_errors_local, dtype=float)
        if errors.ndim != 2 or errors.shape[1] != 3 or not np.isfinite(errors).all():
            raise ValueError('shape_errors_local must have finite shape (N,3)')
        shape_count = len(errors)
        original_j = _array(observation['shape_position_jacobians_local'], (shape_count, 3, 4),
                            'shape_position_jacobians_local')
        projectors = shape_projectors_local
        if projectors is None:
            projectors = observation.get('shape_projectors_local')
        if projectors is None:
            projectors = np.repeat(np.eye(3)[None], shape_count, axis=0)
        projectors = _array(projectors, (shape_count, 3, 3), 'shape_projectors_local')
        shape_j = np.einsum('nij,njk->nik', projectors, original_j)
        raw_shape_errors = np.einsum('nij,nj->ni', projectors, errors)
        shape_targets = raw_shape_errors*np.minimum(1., cfg.max_position_error_mm/
            np.maximum(np.linalg.norm(raw_shape_errors, axis=1), 1e-12))[:, None]
        weights = shape_point_weights
        if weights is None:
            weights = observation.get('shape_point_weights', np.ones(shape_count))
        weights = _array(weights, (shape_count,), 'shape_point_weights')
        if np.any(weights < 0.):
            raise ValueError('shape_point_weights must be nonnegative')
        total = float(weights.sum())
        shape_weights = np.zeros(shape_count) if total == 0. else cfg.shape_weight*weights/total
    elif shape_point_weights is not None:
        raise ValueError('shape_point_weights requires shape_errors_local')

    posture_target = _SECTION_MAP@(reference-q)
    weighted_shape_j = np.sqrt(shape_weights)[:, None, None]*shape_j
    weighted_shape_target = np.sqrt(shape_weights)[:, None]*shape_targets
    matrix = np.vstack([position_j, cfg.orientation_length_mm*jr,
                        weighted_shape_j.reshape(-1, 4), cfg.posture_length_mm_per_compass*_SECTION_MAP])
    target = np.concatenate([position_target, cfg.orientation_length_mm*angular_target,
                             weighted_shape_target.ravel(), cfg.posture_length_mm_per_compass*posture_target])
    delta = np.linalg.solve(matrix.T@matrix+cfg.damping_mm_per_compass**2*np.eye(4), matrix.T@target)
    largest = max(float(np.linalg.norm(delta.reshape(2, 2), axis=1).max()),
                  float(np.linalg.norm((_SECTION_MAP@delta).reshape(2, 2), axis=1).max()))
    scale = min(1., cfg.trust_radius_compass/max(largest, 1e-12))
    delta *= scale

    residual = matrix@delta-target
    shape_motion = np.einsum('nij,j->ni', shape_j, delta)
    residuals = dict(
        tip_position=_residual_summary(-position_target, position_j@delta-position_target, 'mm'),
        tip_orientation=_residual_summary(-angular_target, jr@delta-angular_target, 'rad'),
        shape=_residual_summary(-shape_targets, shape_motion-shape_targets, 'mm'),
        posture=_residual_summary(-posture_target, _SECTION_MAP@delta-posture_target, 'normalized section-like command'),
    )
    diagnostics = dict(
        solve_mode='joint_weighted_path_shape_dls',
        position_task_rows=len(projector), shape_task_points=shape_count,
        heading_error_deg=math.degrees(heading_rad), heading_antipodal=bool(antipodal),
        orientation_error_used_rad=angular_target.tolist(),
        position_error_projected_raw_mm=raw_position_error.tolist(),
        shape_errors_projected_raw_mm=raw_shape_errors.tolist(),
        shape_point_weights=shape_weights.tolist(),
        orientation_length_mm=float(cfg.orientation_length_mm),
        posture_length_mm_per_compass=float(cfg.posture_length_mm_per_compass),
        residuals=residuals,
        weighted_residual_before_mm=(-target).tolist(),
        predicted_weighted_residual_mm=residual.tolist(),
        weighted_residual_before_norm_mm=float(np.linalg.norm(target)),
        predicted_weighted_residual_norm_mm=float(np.linalg.norm(residual)),
        weighted_objective_before=float(target@target),
        predicted_weighted_objective_after=float(residual@residual+cfg.damping_mm_per_compass**2*(delta@delta)),
        task_singular_values_mm_per_compass=np.linalg.svd(matrix, compute_uv=False).tolist(),
        task_rank=int(np.linalg.matrix_rank(matrix)), step_scale=float(scale),
        motor_delta_norms=np.linalg.norm(delta.reshape(2, 2), axis=1).tolist(),
        section_like_delta_norms=np.linalg.norm((_SECTION_MAP@delta).reshape(2, 2), axis=1).tolist(),
        trust_radius_compass=float(cfg.trust_radius_compass),
        coordinate_frame='current physical tip/probe axes; motor command columns',
        residual_scope='clipped projected task targets; linear prediction, not observed physical response',
    )
    return dict(delta_motor=delta.reshape(2, 2), proposal_motor=(q+delta).reshape(2, 2), diagnostics=diagnostics)
