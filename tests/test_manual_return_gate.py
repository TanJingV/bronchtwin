"""Exercise the real panel return gate without loading GUI or physics models."""
import ast
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mujoco_desktop_system.modeling_v2.native_rotation import native_rotation_vector


def control_methods():
    # Compile the existing method bodies, avoiding simulation_window's GUI and
    # hardware imports. No controller implementation is copied into the test.
    source = ROOT/'mujoco_desktop_system/window/simulation_window.py'
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    panel = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == 'MujocoPhysicsControlPanel')
    methods = [node for node in panel.body if isinstance(node, ast.FunctionDef)
               and node.name in ('_manual_motor_vectors', '_clamp_motor_feedback')]
    isolated = ast.ClassDef(name='ControlMethods', bases=[], keywords=[],
                           body=methods, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[isolated], type_ignores=[]))
    namespace = dict(np=np, math=math, native_rotation_vector=native_rotation_vector)
    exec(compile(module, str(source), 'exec'), namespace)
    return namespace['ControlMethods']


ControlMethods = control_methods()


def fake_panel(*, fixed=True, remaining=0, enabled=True, touching=False):
    panel = ControlMethods()
    contact = SimpleNamespace(remaining_steps=remaining, enabled=enabled,
                              _touching_active_tip=Mock(return_value=touching))
    panel.simulator = SimpleNamespace(fixed_control_period=fixed, contact_regularizer=contact)
    panel.manual_compass_motor_map = np.eye(2)
    panel.base_site_id, panel.interface_site_id = 0, 1
    angle = math.radians(40.)
    interface = np.array([[math.cos(angle), -math.sin(angle), 0.],
                          [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]])
    panel.data = SimpleNamespace(site_xmat=np.array([np.eye(3).ravel(), interface.ravel()]))
    panel.tendon_controller = SimpleNamespace(max_bend_deg=160.,
        compensate_distal_vector=lambda vector: (vector.copy(), np.zeros(3)))
    panel.proximal_feedback_correction = np.array([.2, -.1])
    panel.distal_feedback_correction = np.array([-.1, .2])
    panel.proximal_feedback_integral_gain = panel.distal_feedback_integral_gain = .06
    panel.proximal_feedback_limit = panel.distal_feedback_limit = .3
    panel._last_manual_proximal_target = panel._last_manual_distal_target = None
    panel._measured_distal_kinematic_vector = lambda: np.array([0., .5])
    return panel


class ManualReturnGateTests(unittest.TestCase):
    def assert_mode(self, panel, fast):
        near, far = panel._manual_motor_vectors(np.zeros(2), np.zeros(2))
        np.testing.assert_allclose(near, [-.125, 0.] if fast else [0., 0.], atol=1e-14)
        np.testing.assert_allclose(far, [0., -.25] if fast else [0., 0.], atol=1e-14)
        np.testing.assert_array_equal(panel.proximal_feedback_correction, np.zeros(2))
        np.testing.assert_array_equal(panel.distal_feedback_correction, np.zeros(2))

    def test_free_fixed_cycle_enables_both_sections(self):
        panel = fake_panel()
        self.assert_mode(panel, fast=True)
        panel.simulator.contact_regularizer._touching_active_tip.assert_called_once_with()

    def test_contact_tail_retains_old_response_then_releases_without_memory(self):
        panel = fake_panel(remaining=50)
        contact = panel.simulator.contact_regularizer
        self.assert_mode(panel, fast=False)
        contact.remaining_steps = 1
        self.assert_mode(panel, fast=False)
        contact._touching_active_tip.assert_not_called()
        contact.remaining_steps = 0
        self.assert_mode(panel, fast=True)
        contact._touching_active_tip.assert_called_once_with()

    def test_new_contact_blocks_fast_return_before_inertia_counter_is_armed(self):
        panel = fake_panel(remaining=0, touching=True)
        self.assert_mode(panel, fast=False)
        panel.simulator.contact_regularizer._touching_active_tip.assert_called_once_with()

    def test_disabled_regularizer_does_not_query_stale_contact_geometry(self):
        panel = fake_panel(enabled=False, touching=True)
        self.assert_mode(panel, fast=True)
        panel.simulator.contact_regularizer._touching_active_tip.assert_not_called()

    def test_classic_model_keeps_old_response_without_extra_contact_queries(self):
        for remaining in (0, 50):
            panel = fake_panel(fixed=False, remaining=remaining, touching=True)
            self.assert_mode(panel, fast=False)
            panel.simulator.contact_regularizer._touching_active_tip.assert_not_called()


if __name__ == '__main__':
    unittest.main()
