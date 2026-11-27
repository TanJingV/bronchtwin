"""Smallest legal compass change restoring two force-active tendons.

This uses the affine, unclipped actuator law at the measured pose, not a
nonzero task Jacobian for a saturated tendon. Recheck after each control step.
"""
from itertools import combinations, product
import numpy as np


def reentry_delta(law, section, pair=None, admissible=lambda delta: True, margin_n=.1):
    raw = np.asarray(law['raw_force_n'])
    gain = np.asarray(law['raw_force_motor_jacobian_n'])
    bounds = np.asarray(law['force_bounds_n'])
    control = np.asarray(law['actual_ctrl_m'])
    control_gain = np.asarray(law['ctrl_motor_jacobian_m'])
    control_bounds = np.asarray(law['control_bounds_m'])
    disabled = np.asarray(law['disabled'], dtype=bool)
    limited = np.asarray(law['control_limited'], dtype=bool)
    columns = slice(2*section, 2*section+2)
    choices = [tuple(pair)] if pair is not None else combinations(range(3*section, 3*section+3), 2)
    best = None
    for indices in choices:
        ids = np.asarray(indices)
        if np.any(disabled[ids]) or not np.all(np.asarray(law['control_active'])[ids]):
            continue
        matrix = gain[ids, columns]
        if abs(np.linalg.det(matrix)) < 1e-10:
            continue
        inset = np.minimum(margin_n, .1*(bounds[ids, 1]-bounds[ids, 0]))
        lower = bounds[ids, 0]+inset-raw[ids]
        upper = bounds[ids, 1]-inset-raw[ids]
        candidates = [np.zeros(2)]
        for edge in product(*zip(lower, upper)):
            candidates.append(np.linalg.solve(matrix, edge))
        for row, lo, hi in zip(matrix, lower, upper):
            candidates.extend(row*edge/np.dot(row, row) for edge in (lo, hi))
        for value in candidates:
            change = matrix@value
            if not np.isfinite(value).all() or np.any(change < lower-1e-8) or np.any(change > upper+1e-8):
                continue
            delta = np.zeros(4)
            delta[columns] = value
            predicted = control+control_gain@delta
            if np.any(limited & ((predicted < control_bounds[:, 0]) | (predicted > control_bounds[:, 1]))):
                continue
            # Never tighten a tendon that is already beyond its tensile limit.
            if np.any((raw < bounds[:, 0]) & (gain@delta < -1e-8)) or not admissible(delta):
                continue
            cost = float(np.linalg.norm(delta))
            if best is None or cost < best[0]:
                best = cost, delta.reshape(2, 2), tuple(indices)
    return None if best is None else best[1:]
