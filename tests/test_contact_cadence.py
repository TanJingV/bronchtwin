"""Adaptive contact timing must preserve physical time and control boundaries."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mujoco_desktop_system.modeling_v2.manual_step_cadence import ManualStepCadence


def fake_sim():
    data = SimpleNamespace(time=0., qpos=np.zeros(4), qvel=np.zeros(4),
                           solver_niter=np.zeros(20, dtype=int),
                           contact=SimpleNamespace(dist=np.empty(0)),
                           warning=SimpleNamespace(number=np.zeros(8, dtype=int)))
    guard = SimpleNamespace(enabled=True, stability_fault=None, fallback_steps=0,
                            rejected_steps=0, subdivisions=0, last_rejection=None)
    guard._wall_contact_indices = lambda: np.arange(len(data.contact.dist), dtype=int)
    guard._wall_penetration = lambda ids: max(0., -float(np.min(data.contact.dist[ids]))) if len(ids) else 0.
    guard.invalidate = lambda: None
    return SimpleNamespace(data=data,
        model=SimpleNamespace(opt=SimpleNamespace(timestep=.0002, iterations=500), njnt=0),
        navigation_contact_guard=guard,
        navigation_failure_hold=False,
        contact_regularizer=SimpleNamespace(release_steps=150, remaining_steps=0),
        physics_panel=SimpleNamespace(auto_action=None, auto_hold_vectors=None,
            segments=[{'ctrl_vec': np.array([.4, 0.])}, {'ctrl_vec': np.array([0., .2])}]),
        _physics_steps_pending=0, control_steps_per_frame=20)


def advance(cadence, sim):
    """Drive the public cadence like the worker; numerical dynamics are irrelevant here."""
    cadence.prepare(sim)
    if not sim._physics_steps_pending:
        sim._physics_steps_pending = sim.control_steps_per_frame
    cadence.prepare(sim)
    dt = float(sim.model.opt.timestep)
    sim.data.time += dt
    sim._physics_steps_pending -= 1
    return dt


class ContactCadenceTests(unittest.TestCase):
    def setUp(self):
        self.sim = fake_sim()

    def candidate(self):
        return ManualStepCadence(.0002, .004, contact_timestep_s=.0005)

    def test_normal_contact_uses_half_ms_and_keeps_four_ms_boundary(self):
        cadence = self.candidate()
        self.sim.data.contact.dist = np.array([-.0002, -.0001])
        steps = [advance(cadence, self.sim) for _ in range(8)]
        np.testing.assert_allclose(steps, .0005, rtol=0., atol=1e-15)
        self.assertAlmostEqual(self.sim.data.time, .004, places=12)
        self.assertEqual(self.sim._physics_steps_pending, 0)

    def test_free_return_and_automatic_free_keep_requested_intervals(self):
        cadence = self.candidate()
        self.assertAlmostEqual(advance(cadence, self.sim), .002)
        self.sim.physics_panel.segments[0]['ctrl_vec'][:] = 0.
        self.sim.physics_panel.segments[1]['ctrl_vec'][:] = 0.
        self.assertAlmostEqual(advance(cadence, self.sim), .001)
        self.assertAlmostEqual(advance(cadence, self.sim), .001)
        self.assertAlmostEqual(self.sim.data.time, .004)
        self.sim.physics_panel.auto_action = {'steering_distal': [.1, 0.]}
        self.assertAlmostEqual(advance(cadence, self.sim), .002)

    def test_urgent_midframe_refinement_never_gains_or_loses_time(self):
        for completed in range(1, 8):
            with self.subTest(completed_half_ms_steps=completed):
                sim, cadence = fake_sim(), self.candidate()
                sim.data.contact.dist = np.array([-.0002])
                for _ in range(completed):
                    self.assertAlmostEqual(advance(cadence, sim), .0005)
                sim.data.contact.dist[:] = -.001
                next_dt = advance(cadence, sim)
                # Odd half-ms phases need a 0.1 ms alignment step before 0.2 ms.
                self.assertAlmostEqual(next_dt, .0001 if completed % 2 else .0002)
                remaining_steps = []
                for _ in range(40):
                    if not sim._physics_steps_pending:
                        break
                    remaining_steps.append(advance(cadence, sim))
                self.assertEqual(sim._physics_steps_pending, 0)
                np.testing.assert_allclose(remaining_steps, .0002, rtol=0., atol=1e-15)
                self.assertAlmostEqual(sim.data.time, .004, places=12)

    def test_deep_contact_solver_cap_and_fallback_use_fine_cooldown(self):
        for reason in ('depth', 'solver_cap', 'fallback'):
            with self.subTest(reason=reason):
                sim, cadence = fake_sim(), self.candidate()
                sim.data.contact.dist = np.array([-.0002])
                cadence.prepare(sim)
                if reason == 'depth':
                    sim.data.contact.dist[:] = -.001
                elif reason == 'solver_cap':
                    sim.data.solver_niter[0] = 500
                else:
                    sim.navigation_contact_guard.fallback_steps += 1
                self.assertAlmostEqual(advance(cadence, sim), .0002)
                sim.data.contact.dist[:] = -.0002
                sim.data.solver_niter[:] = 0
                while sim.data.time < .02 - 1e-12:
                    self.assertAlmostEqual(advance(cadence, sim), .0002)
                while sim.data.time < .044 - 1e-12:
                    advance(cadence, sim)
                self.assertAlmostEqual(advance(cadence, sim), .0005)

    def test_regularizer_release_duration_survives_refinement(self):
        sim, cadence = self.sim, self.candidate()
        self.assertAlmostEqual(advance(cadence, sim), .002)
        sim.contact_regularizer.remaining_steps = 5
        cadence.prepare(sim)
        self.assertAlmostEqual(sim.model.opt.timestep, .0005)
        self.assertAlmostEqual(sim.contact_regularizer.release_steps * sim.model.opt.timestep, .03)
        self.assertAlmostEqual(sim.contact_regularizer.remaining_steps * sim.model.opt.timestep, .01)

    def test_default_constructor_preserves_legacy_contact_and_auto_policy(self):
        for automatic in (False, True):
            sim = fake_sim()
            cadence = ManualStepCadence(.0002, .004)
            if automatic:
                sim.physics_panel.auto_action = {}
            else:
                sim.data.contact.dist = np.array([-.0001])
            self.assertAlmostEqual(advance(cadence, sim), .0002)

    def test_invalid_contact_interval_is_rejected(self):
        for interval in (.0006, 0., float('nan')):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                ManualStepCadence(.0002, .004, contact_timestep_s=interval)


if __name__ == '__main__':
    unittest.main(verbosity=2)
