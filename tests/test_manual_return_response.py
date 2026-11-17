"""Controller-only return regression; no simulator or hardware is started."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mujoco_desktop_system.modeling_v2.manual_bend_response import bend_motor_command


class ManualReturnResponseTests(unittest.TestCase):
    def test_large_bends_have_bounded_restoring_commands_in_any_direction(self):
        for angle in np.linspace(0., 2*np.pi, 25):
            direction = np.array([np.cos(angle), np.sin(angle)])
            for magnitude in (0., .001, .02, .25, .7, 1., 2.):
                measured = magnitude*direction
                correction = np.array([.2, -.1])
                result = bend_motor_command(np.zeros(2), measured, correction,
                    np.array([.4, .2]), .004, return_gain=.7, return_limit=.3)
                expected = -min(.7*magnitude, .3)*direction
                np.testing.assert_allclose(result, expected, atol=1e-15)
                self.assertLessEqual(float(np.linalg.norm(result)), .3+1e-15)
                self.assertLessEqual(float(result @ measured), 1e-15)
                np.testing.assert_array_equal(correction, np.zeros(2))

    def test_neutral_has_no_integral_memory_or_elapsed_time_dependence(self):
        target = np.zeros(2)
        measured = np.array([.5, -.4])
        saved = measured.copy()
        correction = np.array([.2, -.1])
        expected = -.3*measured/np.linalg.norm(measured)
        for elapsed in (0., .0002, .004, .1, 10.)*10:
            result = bend_motor_command(target, measured, correction, target,
                                       elapsed, return_gain=.7)
            np.testing.assert_allclose(result, expected, atol=1e-15)
            np.testing.assert_array_equal(correction, np.zeros(2))
        np.testing.assert_array_equal(measured, saved)
        np.testing.assert_array_equal(target, np.zeros(2))

    def test_zero_return_gain_or_limit_has_no_restoring_command(self):
        for kwargs in ({'return_gain': 0.}, {'return_gain': .7, 'return_limit': 0.}):
            result = bend_motor_command([0., 0.], [.4, -.1], np.ones(2), None, .004, **kwargs)
            np.testing.assert_array_equal(result, np.zeros(2))

    def test_target_redirection_discards_previous_elastic_trim(self):
        target = np.array([.35, -.2])
        measured = np.array([-.25, .2])  # outside the integral gate
        for previous in (None, np.array([-.35, .2])):
            correction = np.array([.2, -.1])
            result = bend_motor_command(target, measured, correction, previous,
                                       .004, return_gain=.7)
            np.testing.assert_array_equal(correction, np.zeros(2))
            np.testing.assert_allclose(result, target+.7*(target-measured))
        # A newly selected target inside the gate integrates only its fresh
        # small error, not the trim left over from the earlier bend.
        measured = target-np.array([.01, -.02])
        correction = np.array([.2, -.1])
        bend_motor_command(target, measured, correction, -target, .004, return_gain=.7)
        np.testing.assert_allclose(correction, 15*.004*(target-measured))

    def test_default_neutral_response_remains_the_original_fade(self):
        for measured in (np.array([0., 0.]), np.array([.003, -.004]),
                         np.array([.012, -.016]), np.array([.4, -.6])):
            for gain in (.3, .7, 1.2):
                correction = np.array([.2, -.1])
                result = bend_motor_command(np.zeros(2), measured, correction,
                    np.zeros(2), .004, proportional_gain=gain)
                expected = -gain*max(0., 1.-float(measured @ measured)/.02**2)*measured
                np.testing.assert_array_equal(result, expected)
                np.testing.assert_array_equal(correction, np.zeros(2))

    def test_non_neutral_behavior_and_integrator_are_unchanged(self):
        rng = np.random.default_rng(804)
        for i in range(250):
            target = rng.uniform(-.7, .7, 2)
            measured = target+rng.uniform(-1., 1., 2)*(0.03 if i % 2 else .5)
            previous = target.copy() if i % 3 else -target
            correction = rng.uniform(-.4, .4, 2)
            candidate_correction = correction.copy()
            elapsed = (0., .0002, .004, .1)[i % 4]
            reference = bend_motor_command(target, measured, correction, previous, elapsed)
            candidate = bend_motor_command(target, measured, candidate_correction, previous,
                elapsed, return_gain=.7, return_limit=.3)
            np.testing.assert_array_equal(candidate, reference)
            np.testing.assert_array_equal(candidate_correction, correction)
            self.assertLessEqual(float(np.linalg.norm(correction)), .3+1e-15)


if __name__ == '__main__':
    unittest.main()
