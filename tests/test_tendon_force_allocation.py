"""Compare batched force-box edges with the previous scalar allocator."""
from pathlib import Path
import json
import statistics
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mujoco_desktop_system.two_segment_tdcr_opencr.tendon_reaction_compensation import bounded_triplet_forces


def scalar_reference(moment, torque, anchor, lower, upper):
    """Original allocation, retained here to detect force-law regressions."""
    gram = moment @ moment.T
    if np.linalg.det(gram) <= 1e-12 * float(np.trace(gram))**2:
        return anchor.copy()
    force = moment.T @ np.linalg.solve(gram, torque)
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
    best, best_error = anchor.copy(), np.inf
    for free in range(3):
        fixed = [i for i in range(3) if i != free]
        axis = moment[:, free]
        norm2 = float(axis @ axis)
        for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)):
            trial = lower.copy()
            trial[fixed] = [upper[fixed[0]] if x else lower[fixed[0]],
                            upper[fixed[1]] if y else lower[fixed[1]]]
            trial[free] = 0.
            value = float(axis @ (torque-moment @ trial))/norm2 if norm2 > 1e-24 else anchor[free]
            trial[free] = min(max(value, lower[free]), upper[free])
            error = float(np.sum((moment @ trial-torque)**2))
            if error < best_error:
                best, best_error = trial, error
    return best


class ForceAllocationTests(unittest.TestCase):
    def compare(self, moment, torque, anchor, lower, upper):
        inputs = (moment, torque, anchor, lower, upper)
        saved = [x.copy() for x in inputs]
        expected = scalar_reference(*inputs)
        result = bounded_triplet_forces(*inputs)
        self.assertTrue(np.all(result >= lower-1e-12))
        self.assertTrue(np.all(result <= upper+1e-12))
        # Different edges can tie at the same boundary moment. Compare the
        # attained moment and objective, not arbitrary null-space tension.
        scale = max(1., np.linalg.norm(torque), np.linalg.norm(moment)*np.linalg.norm(upper-lower))
        np.testing.assert_allclose(moment @ result, moment @ expected, atol=1e-10*scale, rtol=1e-10)
        self.assertAlmostEqual(float(np.linalg.norm(moment @ result-torque)/scale),
                               float(np.linalg.norm(moment @ expected-torque)/scale), places=11)
        for original, copy in zip(inputs, saved):
            np.testing.assert_array_equal(original, copy)
        return result, expected

    def test_random_feasible_preserves_nearest_anchor(self):
        rng = np.random.default_rng(1063)
        for _ in range(600):
            moment = rng.normal(size=(2, 3))*10**rng.uniform(-3, 2)
            lower = -rng.uniform(.01, 20., 3)
            upper = rng.uniform(0., 3., 3)
            anchor = rng.uniform(lower, upper)
            torque = moment @ rng.uniform(lower, upper)
            result, expected = self.compare(moment, torque, anchor, lower, upper)
            np.testing.assert_array_equal(result, expected)
            np.testing.assert_allclose(moment @ result, torque, atol=1e-9, rtol=1e-10)

    def test_random_outside_force_box_preserves_closest_moment(self):
        rng = np.random.default_rng(651)
        for _ in range(1800):
            moment = rng.normal(size=(2, 3))*10**rng.uniform(-3, 2)
            lower = -rng.uniform(.01, 20., 3)
            upper = rng.uniform(0., 3., 3)
            anchor = rng.uniform(lower, upper)
            direction = rng.normal(size=2)
            direction /= np.linalg.norm(direction)
            torque = direction*8*np.linalg.norm(moment)*max(np.linalg.norm(lower), np.linalg.norm(upper))
            self.compare(moment, torque, anchor, lower, upper)

    def test_degenerate_moment_keeps_anchor(self):
        lower, upper = -15.*np.ones(3), np.zeros(3)
        anchor = np.array([-4., -11., -2.])
        for moment in (np.zeros((2, 3)), np.array([[1., 2., 3.], [2., 4., 6.]]),
                       np.array([[1., 2., 3.], [1e-8, 2e-8, 3e-8]])):
            result, _ = self.compare(moment, np.array([4., -7.]), anchor, lower, upper)
            np.testing.assert_array_equal(result, anchor)

    def test_zero_axis_saturation_and_fixed_forces(self):
        rng = np.random.default_rng(91)
        for moment in (np.array([[1., 0., 0.], [0., 1., 0.]]),
                       np.array([[1., 0., 1.], [0., 1., 0.]]),
                       np.array([[1., 1e-13, 0.], [0., 1e-13, 1.]])):
            for lower, upper in ((np.array([-15., -15., -15.]), np.zeros(3)),
                                 (np.array([-10., -3., -7.]), np.array([-10., -3., -7.])),
                                 (np.array([-15., -4., -15.]), np.array([0., -4., 0.]))):
                for _ in range(40):
                    self.compare(moment, rng.uniform(-40., 40., 2), rng.uniform(lower, upper), lower, upper)


def benchmark():
    """Small CPU-only microbenchmark; never creates a physics model."""
    rng = np.random.default_rng(31)
    lower, upper = -15.*np.ones(3), np.zeros(3)
    saturated = [(rng.normal(size=(2, 3))*.01, rng.uniform(5., 10., 2),
                  rng.uniform(lower, upper), lower, upper) for _ in range(128)]
    feasible = [(m, m @ rng.uniform(lower, upper), a, lo, hi) for m, _, a, lo, hi in saturated]
    result = {}
    for label, cases in (('infeasible', saturated), ('feasible', feasible)):
        timings = {name: [] for name in ('scalar', 'batched')}
        for _ in range(5):
            for name, fn in (('scalar', scalar_reference), ('batched', bounded_triplet_forces)):
                start = time.perf_counter()
                for _ in range(8):
                    for case in cases:
                        fn(*case)
                timings[name].append((time.perf_counter()-start)/1024*1e6)
        times = {name: statistics.median(values) for name, values in timings.items()}
        result[label] = dict(microseconds_per_call=times, speedup=times['scalar']/times['batched'])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    if '--benchmark' in sys.argv:
        benchmark()
    else:
        unittest.main()
