"""Gym reset/step/render contract using a fake Blender transport, no GPU."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime
configure_runtime()

import numpy as np
from integration.gym_view import GymView
from mujoco_desktop_system.agent_nav.bronchoscope_nav_env import BronchoscopeNavEnv


class FakeSession:
    """Return stale and current frames like the asynchronous shared mailbox."""
    instances = []

    def __init__(self, sim):
        self.sim, self.frame = sim, 0
        self.closed = False
        self.is_running = False
        self.deliveries = []
        self.published = []
        self.instances.append(self)

    def start(self):
        self.is_running = True

    def publish(self):
        self.frame += 1
        self.published.append((self.frame, float(self.sim.data.time)))
        bgr = np.zeros((4, 5, 3), np.uint8)
        bgr[:] = (17, 43, 91)
        self.deliveries.extend([
            {'tip': (bgr, dict(frame=self.frame-1, sim_time=self.sim.data.time))},
            {'tip': (bgr, dict(frame=self.frame, sim_time=self.sim.data.time-.1))},
            {'tip': (bgr, dict(frame=self.frame, sim_time=self.sim.data.time))},
        ])

    def poll_images(self):
        return self.deliveries.pop(0) if self.deliveries else {}

    def close(self):
        self.closed = True
        self.is_running = False


class GymViewTests(unittest.TestCase):
    def setUp(self):
        FakeSession.instances.clear()
        self.transport = patch('integration.gym_view.BlenderSession', FakeSession)
        self.transport.start()

    def tearDown(self):
        self.transport.stop()

    def test_stale_frames_rejected_and_rgb_returned(self):
        model = SimpleNamespace(joint=lambda _: SimpleNamespace(qposadr=[0]))
        data = SimpleNamespace(qpos=np.array([.02]), ncon=3, time=.125)
        view = GymView(model, data)
        try:
            rgb = view.render()
            np.testing.assert_array_equal(rgb[0, 0], [91, 43, 17])
            self.assertTrue(view.warmed)
            self.assertEqual(view.last_metadata, dict(frame=1, sim_time=.125))
            self.assertEqual(view.sim.worker_snapshot['state']['ncon'], 3)
            self.assertAlmostEqual(view.sim.physics_panel.slider_val*.577, .02)
            self.assertEqual(view.session.deliveries, [])
            data.time = 0.  # Reset must wait for a new publication, not time alone.
            view.render()
            self.assertEqual(view.last_metadata, dict(frame=2, sim_time=0.))
        finally:
            view.close()
        self.assertTrue(view.session.closed)

    def test_stopped_renderer_raises_instead_of_returning_old_image(self):
        model = SimpleNamespace(joint=lambda _: SimpleNamespace(qposadr=[0]))
        data = SimpleNamespace(qpos=np.array([0.]), ncon=0, time=0.)
        view = GymView(model, data)
        view.session.is_running = False
        try:
            with self.assertRaisesRegex(RuntimeError, 'renderer stopped'):
                view.render()
        finally:
            view.close()

    def test_failed_renderer_start_closes_owned_session(self):
        with patch.object(FakeSession, 'start', side_effect=RuntimeError('missing Blender')):
            with self.assertRaisesRegex(RuntimeError, 'missing Blender'):
                GymView(None, None)
        self.assertTrue(FakeSession.instances[-1].closed)

    def test_real_environment_reset_step_and_render_contract(self):
        with patch.dict(os.environ, {'BRONCHTWIN': '1'}):
            env = BronchoscopeNavEnv(render_mode='rgb_array')
            try:
                self.assertEqual(Path(env.config.xml_path).resolve(),
                                 Path(os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML']).resolve())
                observation, info = env.reset(seed=7)
                self.assertTrue(env.observation_space.contains(observation))
                self.assertTrue(np.isfinite(observation).all())
                before = env.data.time
                observation, reward, terminated, truncated, info = env.step(np.zeros(3))
                self.assertGreater(env.data.time, before)
                self.assertTrue(np.isfinite(observation).all())
                self.assertTrue(np.isfinite(reward))
                self.assertEqual(len(env.current_ctrl), 7)
                rgb = env.render()
                self.assertEqual(rgb.shape, (4, 5, 3))
                self.assertEqual(rgb.dtype, np.uint8)
                self.assertEqual(env._renderer.last_metadata['sim_time'], env.data.time)
                self.assertIsInstance(terminated, (bool, np.bool_))
                self.assertIsInstance(truncated, (bool, np.bool_))
            finally:
                env.close()
            self.assertIsNone(env._renderer)
            self.assertTrue(FakeSession.instances[-1].closed)


if __name__ == '__main__':
    unittest.main()
