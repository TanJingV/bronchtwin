import unittest
from types import SimpleNamespace

import numpy as np

from integration.controls import SharedControls


def panel():
    return SimpleNamespace(segments=[{'ctrl_vec': np.zeros(2)}, {'ctrl_vec': np.zeros(2)}],
                           dragging=None, virtual_feed=0, virtual_hold=False,
                           input_mode='ui', auto_action=None, sync_zeroing=False,
                           navigation_failure_hold=False)


class SharedInputTests(unittest.TestCase):
    def test_same_compass_state_and_default_release(self):
        p, c = panel(), SharedControls()
        c.receive({'seq': 1, 'keys': ['W', 'L', 'UP_ARROW']}, now=0.)
        c.apply(p, 0.); c.apply(p, .05)
        np.testing.assert_allclose(p.segments[0]['ctrl_vec'], [0., .05])
        np.testing.assert_allclose(p.segments[1]['ctrl_vec'], [.05, 0.])
        self.assertEqual(p.virtual_feed, 1)
        c.receive({'seq': 2, 'keys': []}, now=.06); c.apply(p, .06)
        np.testing.assert_array_equal(p.segments[0]['ctrl_vec'], [0., 0.])
        self.assertEqual(p.virtual_feed, 0)

    def test_hold_and_idle_do_not_overwrite_mouse(self):
        p, c = panel(), SharedControls(); p.virtual_hold = True
        c.receive({'seq': 1, 'keys': ['D']}, 0.); c.apply(p, 0.); c.apply(p, .05)
        c.receive({'seq': 2, 'keys': []}, .06); c.apply(p, .06)
        self.assertAlmostEqual(p.segments[0]['ctrl_vec'][0], .05)
        p.segments[0]['ctrl_vec'][:] = [.4, .2]
        c.receive({'seq': 2, 'keys': []}, .1); c.apply(p, .1)
        np.testing.assert_allclose(p.segments[0]['ctrl_vec'], [.4, .2])

    def test_gui_drag_wins_until_new_keypress(self):
        p, c = panel(), SharedControls()
        c.receive({'seq': 1, 'keys': ['D']}, 0.); c.apply(p, 0.); c.apply(p, .05)
        p.dragging = 0; p.segments[0]['ctrl_vec'][:] = [.2, .3]
        c.apply(p, .1); p.dragging = None
        c.receive({'seq': 1, 'keys': ['D']}, .11); c.apply(p, .15)
        np.testing.assert_allclose(p.segments[0]['ctrl_vec'], [.2, .3])
        c.receive({'seq': 2, 'keys': []}, .16); c.apply(p, .16)
        c.receive({'seq': 3, 'keys': ['D']}, .17); c.apply(p, .20)
        self.assertGreater(p.segments[0]['ctrl_vec'][0], .2)

    def test_duplicate_event_only_once(self):
        p, c = panel(), SharedControls()
        packet = {'seq': 1, 'keys': [], 'event': 'reset'}
        c.receive(packet, 0.); self.assertEqual(c.apply(p, 0.), 'reset')
        c.receive(packet, .1); self.assertIsNone(c.apply(p, .1))
        self.assertEqual(c.ack, 1)

    def test_timeout_releases_feed_without_touching_new_mouse_target(self):
        p, c = panel(), SharedControls()
        c.receive({'seq': 1, 'keys': ['D', 'UP_ARROW']}, 0.)
        c.apply(p, 0.); c.apply(p, .05)
        p.segments[0]['ctrl_vec'][:] = [.7, .2]
        c.apply(p, .5)
        np.testing.assert_allclose(p.segments[0]['ctrl_vec'], [.7, .2])
        self.assertEqual(p.virtual_feed, 0)

    def test_normalized_radius_and_auto_ownership(self):
        p, c = panel(), SharedControls()
        p.segments[0]['ctrl_vec'][:] = [.8, .5]
        for i in range(30):
            now = i*.05
            c.receive({'seq': 1, 'keys': ['D', 'W']}, now); c.apply(p, now)
        self.assertLessEqual(np.linalg.norm(p.segments[0]['ctrl_vec']), 1.+1e-12)
        p.auto_action = {}; p.segments[0]['ctrl_vec'][:] = [.6, .1]
        c.apply(p, 1.55)
        np.testing.assert_allclose(p.segments[0]['ctrl_vec'], [.6, .1])

    def test_reset_available_during_navigation_but_motion_ignored(self):
        p, c = panel(), SharedControls(); p.auto_action = {'forward_speed_mm_s': 1.}
        c.receive({'seq': 1, 'keys': ['W']}, 0.); c.apply(p, 0.)
        np.testing.assert_array_equal(p.segments[0]['ctrl_vec'], [0., 0.])
        c.receive({'seq': 2, 'keys': [], 'event': 'reset'}, .1)
        self.assertEqual(c.apply(p, .1), 'reset')
        c.receive({'seq': 2, 'keys': [], 'event': 'reset'}, .2)
        self.assertIsNone(c.apply(p, .2))

    def test_feed_release_anchors_target_to_measured_position(self):
        p, c = panel(), SharedControls()
        p.data = SimpleNamespace(qpos=np.array([.012]))
        p.slider_qpos_adr = 0; p.slider_val = .1; p.slider_command = .06
        c.receive({'seq': 1, 'keys': ['UP_ARROW']}, 0.); c.apply(p, 0.)
        c.receive({'seq': 2, 'keys': []}, .05); c.apply(p, .05)
        self.assertEqual(p.virtual_feed, 0)
        self.assertAlmostEqual(p.slider_val*.577, .012)
        self.assertAlmostEqual(p.slider_command, .012)


if __name__ == '__main__':
    unittest.main()
