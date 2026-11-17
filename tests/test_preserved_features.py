"""Real-model regressions for the V1 control chain used by BronchTwin.

Runs without opening Blender, a viewer, or physical equipment.
"""
from pathlib import Path
import os
import sys
import time
import unittest
from unittest.mock import patch
import json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime
configure_runtime()

import mujoco
import numpy as np
from mujoco_desktop_system.runtime_v2.original_backend import OriginalWorkbenchBackend
from mujoco_desktop_system.runtime_v2.client import RuntimeClient
from mujoco_desktop_system.runtime_v2.protocol import RuntimeConfig


def command(vectors=None, **extra):
    result = dict(vectors=vectors or [[0., 0.], [0., 0.]], slider_val=0., virtual_feed=0,
                  dragging=None, sync_zeroing=False, auto_action=None, input_mode='ui',
                  gamepad=None, sent_ns=time.perf_counter_ns())
    result.update(extra)
    return result


class PreservedFeatures(unittest.TestCase):
    def setUp(self):
        self.model_path = os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML']
        self.backend = OriginalWorkbenchBackend({'model_path': self.model_path}, .0002)

    def tearDown(self):
        self.backend.close()

    def test_original_compass_range_and_model_supports(self):
        b = self.backend
        p = b.sim.physics_panel
        self.assertAlmostEqual(np.linalg.norm(p._manual_bend_vector([1., 0.], 0))
                               * p.tendon_controller.max_bend_deg, 60.)
        self.assertAlmostEqual(np.linalg.norm(p._manual_bend_vector([0., 1.], 0))
                               * p.tendon_controller.max_bend_deg, 60.)
        self.assertAlmostEqual(np.linalg.norm(p._manual_bend_vector([0., .5], 0))
                               * p.tendon_controller.max_bend_deg, 30.)
        self.assertEqual(len(b.sim.get_motor_command_values()), 7)
        self.assertFalse(b.metadata()['hardware_connected'])
        self.assertIsNone(b.sim.renderer)
        cam = mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_CAMERA, 'tip_camera')
        np.testing.assert_allclose(b.model.cam_pos[cam], [-.001, 0., 0.], atol=1e-12)
        sleeve = [b.model.tendon(i).name for i in range(b.model.ntendon)
                  if (b.model.tendon(i).name or '').startswith('sleeve_continuity_')]
        self.assertEqual(len(sleeve), 44)

    def test_reject_invalid_compass_before_mutating_state(self):
        b = self.backend
        state = b.data.ctrl.copy()
        with self.assertRaises(ValueError):
            b.set_manual(command([[float('nan'), 0.], [0., 0.]]))
        with self.assertRaises(ValueError):
            b.set_manual(command([[1., 1.], [0., 0.]]))
        np.testing.assert_array_equal(b.data.ctrl, state)

    def test_observation_records_applied_not_merely_received_input(self):
        b = self.backend
        first = command([[.1, 0.], [0., .2]])
        b.set_manual(first)
        self.assertIsNone(b.observe()['applied_input'])
        self.assertIsNone(b.advance('manual'))
        self.assertEqual(b.observe()['applied_input'], first)
        second = command([[.2, 0.], [0., .3]])
        b.set_manual(second)
        self.assertEqual(b.observe()['applied_input'], first)
        np.testing.assert_allclose(
            [s['ctrl_vec'] for s in b.sim.physics_panel.segments], first['vectors'])
        self.assertIsNone(b.advance('manual'))
        # A new command received mid-frame is applied at the next 4 ms
        # control boundary, not retroactively attached to the previous step.
        self.assertEqual(b.observe()['applied_input'], first)
        np.testing.assert_allclose(
            [s['ctrl_vec'] for s in b.sim.physics_panel.segments], first['vectors'])
        self.assertIsNone(b.advance('manual'))
        self.assertEqual(b.observe()['applied_input'], second)
        np.testing.assert_allclose(
            [s['ctrl_vec'] for s in b.sim.physics_panel.segments], second['vectors'])

    def test_same_control_frames_as_original_desktop_step(self):
        b = self.backend
        reference = b.ui.MujocoDualScopeSimulator(self.model_path, headless=True)
        try:
            reference.physics_panel = b.ui.MujocoPhysicsControlPanel(reference.model, reference.data, reference)
            reference._qt_dispatches_highgui = True
            reference.physics_budget_s = 10.
            reference._physics_pacer.frame_due = lambda _: True
            reference.render_tip_camera = lambda: None
            reference.render_viewer_camera = lambda: None
            reference.physics_panel.draw_ui = lambda *_: None
            reference.set_robot_initial_pose(np.zeros(3), np.zeros(3))
            for sim in (b.sim, reference):
                sim.set_lung_model_enabled(False)
                sim.lung_breathing.configure(enabled=False, rate_bpm=15., amplitude_mm=4., sway_deg=1.)
            for vectors in ([[.3, .1], [.1, .2]], [[.3, .1], [.1, .2]], [[0., 0.], [0., 0.]]):
                b.set_manual(command(vectors))
                for segment, vector in zip(reference.physics_panel.segments, vectors):
                    segment['ctrl_vec'] = np.asarray(vector)
                reference.step()
                frame = b.frames
                for _ in range(100):
                    self.assertIsNone(b.advance('manual'))
                    if b.frames != frame:
                        break
                self.assertEqual(b.frames, frame + 1)
                self.assertAlmostEqual(b.data.time, reference.data.time, places=10)
                np.testing.assert_allclose(b.data.ctrl, reference.data.ctrl, rtol=1e-9, atol=1e-11)
                np.testing.assert_allclose(b.data.qpos, reference.data.qpos, rtol=1e-8, atol=1e-10)
                np.testing.assert_allclose(b.data.qvel, reference.data.qvel, rtol=1e-7, atol=1e-9)
        finally:
            reference.close()

    def test_dynamic_cadence_and_contact_snapshot(self):
        b = self.backend
        b.sim.set_lung_model_enabled(False)
        b.set_manual(command([[.25, 0.], [0., .4]]))
        self.assertIsNone(b.advance('manual'))
        self.assertAlmostEqual(b.last_advance_sim_s, .002)
        self.assertAlmostEqual(b.model.opt.timestep, .002)
        self.assertAlmostEqual(b.metadata()['control_period_s'], .004)
        # Normal contact refines the remaining frame to the candidate 0.5 ms
        # cadence, preserving the 4 ms boundary and physical state.
        b.sim.contact_regularizer.remaining_steps = 5
        before = b.data.time
        self.assertIsNone(b.advance('manual'))
        self.assertAlmostEqual(b.data.time - before, .0005)
        self.assertAlmostEqual(b.model.opt.timestep, .0005)
        for _ in range(30):
            if b.frames:
                break
            self.assertIsNone(b.advance('manual'))
        self.assertEqual(b.frames, 1)
        self.assertAlmostEqual(b.data.time, .004)
        snapshot = b.observe()
        for name in ('ncon', 'wall_contact_count', 'min_contact_dist', 'contact_force_norm',
                     'effective_timestep_s', 'cadence_mode', 'motor_command_values'):
            self.assertIn(name, snapshot)
        self.assertTrue(np.isfinite(snapshot['contact_force_norm']))
        self.assertFalse(snapshot['hardware_connected'])

    def test_parameters_reset_and_auto_wait_for_feedback(self):
        b = self.backend
        b.set_parameters(dict(method='breathing.configure', args=[], kwargs=dict(
            enabled=False, rate_bpm=12., amplitude_mm=3., sway_deg=.5)))
        self.assertEqual(b.sim.lung_breathing.rate_bpm, 12.)
        b.sim.set_lung_model_enabled(False)
        b.set_manual(command(auto_action={'steering_proximal': [0., 0.],
                                          'steering_distal': [.1, 0.], 'insertion_delta': 0.}))
        for _ in range(100):
            self.assertIsNone(b.advance('manual'))
            if b.frames:
                break
        self.assertEqual(b.frames, 1)
        self.assertAlmostEqual(b.model.opt.timestep, .002)
        stamp = b.data.time
        self.assertIsNone(b.advance('manual'))
        self.assertEqual(b.data.time, stamp)
        self.assertEqual(b.last_advance_sim_s, 0.)
        b.reset()
        self.assertAlmostEqual(b.data.time, 0.)
        self.assertEqual(b.sim._physics_steps_pending, 0)

    def test_failed_contact_trial_rolls_back_and_retries_exact_duration(self):
        b = self.backend
        b.sim.set_lung_model_enabled(False)
        b.sim.lung_breathing.configure(enabled=False, rate_bpm=15., amplitude_mm=4., sway_deg=1.)
        b.model.opt.timestep = .0005
        guard = b.sim.navigation_contact_guard
        guard.invalidate()
        original_trial = guard._stable_trial
        attempts = []
        initial_time = float(b.data.time)
        initial_position = b.data.qpos.copy()

        def fail_first(dt, *args, **kwargs):
            attempts.append(dt)
            if len(attempts) == 1:
                # Emulate a failed integration that already changed state.
                b.data.qpos[:] += .5
                b.data.time += .0003
                return False
            if len(attempts) == 2:
                self.assertAlmostEqual(b.data.time, initial_time)
                np.testing.assert_allclose(b.data.qpos, initial_position, rtol=0., atol=1e-14)
            return original_trial(dt, *args, **kwargs)

        with patch.object(guard, '_stable_trial', side_effect=fail_first):
            self.assertTrue(guard.step())
        self.assertEqual(len(attempts), 4)
        self.assertAlmostEqual(attempts[0], .0005)
        self.assertTrue(all(dt <= .0002 for dt in attempts[1:]))
        self.assertAlmostEqual(sum(attempts[1:]), .0005, places=12)
        self.assertAlmostEqual(b.data.time - initial_time, .0005, places=12)
        self.assertAlmostEqual(b.model.opt.timestep, .0005)
        self.assertEqual(guard.fallback_steps, 1)
        self.assertIsNone(guard.stability_fault)

    def test_reset_discards_commands_waiting_for_next_control_frame(self):
        b = self.backend
        b.set_manual(command([[.1, 0.], [0., .2]]))
        self.assertIsNone(b.advance('manual'))
        b.set_manual(command([[.9, 0.], [0., .9]], virtual_feed=1))
        b.reset()
        self.assertIsNone(b.advance('manual'))
        np.testing.assert_allclose([s['ctrl_vec'] for s in b.sim.physics_panel.segments], 0.)
        self.assertEqual(b.sim.physics_panel.virtual_feed, 0)
        self.assertIsNone(b.observe()['applied_input'])

    def test_blender_lung_rest_shift_survives_breathing_and_reset(self):
        b = self.backend
        if Path(self.model_path).name != 'bronchtwin.xml':
            self.skipTest('Blender candidate is not selected')
        original = mujoco.MjModel.from_xml_path(str(
            ROOT/'mujoco_desktop_system/meshes/cable_robot_bronch_final_seg2.xml'))
        reference = mujoco.MjData(original)
        mujoco.mj_resetDataKeyframe(original, reference, original.key('home').id)
        reference.qpos[original.joint('lung_breath_translation').qposadr[0]] = .05
        mujoco.mj_forward(original, reference)
        expected = reference.xpos[original.body('pipe').id].copy()
        pipe = b.model.body('pipe').id
        np.testing.assert_allclose(b.data.xpos[pipe], expected, atol=1e-12)
        b.set_manual(command())
        for _ in range(5):
            self.assertIsNone(b.advance('manual'))
        b.reset()
        np.testing.assert_allclose(b.data.xpos[pipe], expected, atol=1e-12)
        # Respiratory motion stays relative to the translated model rest pose.
        b.sim.lung_breathing.reset()
        mujoco.mj_forward(b.model, b.data)
        np.testing.assert_allclose(b.data.xpos[pipe], expected, atol=1e-12)


class IsolatedWorker(unittest.TestCase):
    def test_real_spawn_start_step_stop(self):
        client = RuntimeClient(RuntimeConfig(
            backend_factory='mujoco_desktop_system.runtime_v2.original_backend:OriginalWorkbenchBackend',
            backend_options=dict(model_path=os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'], input_timeout_s=2.),
            control_period_s=.0002, snapshot_hz=30., realtime=True))
        try:
            ready = client.start(timeout=40.)
            self.assertFalse(ready['metadata']['hardware_connected'])
            self.assertTrue(client.request('manual', command([[.1, 0.], [0., .2]]))['accepted'])
            deadline = time.monotonic() + 5
            snapshot = None
            while time.monotonic() < deadline:
                snapshot = client.poll_snapshot()
                if snapshot and snapshot['state']['sim_time_s'] > .004:
                    break
                time.sleep(.01)
            self.assertIsNotNone(snapshot)
            self.assertGreater(snapshot['state']['sim_time_s'], .004)
            self.assertEqual(snapshot['state']['warnings'], 0)
            self.assertTrue(client.request('stop')['accepted'])
        finally:
            client.close()
        self.assertFalse(client.process.is_alive())


def compare_models():
    """Equal 0.9 s command schedule on each wall, at both lung offsets."""
    rows = []
    baseline = mujoco.MjModel.from_xml_path(str(
        ROOT/'mujoco_desktop_system/meshes/cable_robot_bronch_final_seg2.xml'))
    pipe_rest = baseline.body_pos[baseline.body('pipe').id].copy()
    output = ROOT/'data/validation/model_compare.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    for label, filename in [('v1', 'cable_robot_bronch_final_seg2.xml'), ('blender_wall', 'bronchtwin.xml')]:
        for offset in (0., .05):
            b = OriginalWorkbenchBackend({'model_path': str(ROOT/'mujoco_desktop_system/meshes'/filename)}, .0002)
            try:
                # Both offsets are relative to the original V1 rest pose. The
                # promoted candidate already translates the pipe body by 50 mm.
                b.model.body_pos[b.model.body('pipe').id] = pipe_rest
                b.sim.lung_breathing.apply()
                if offset:
                    breath = b.sim.lung_breathing
                    original_apply = breath.apply
                    def apply_with_offset():
                        original_apply()
                        b.data.qpos[breath.qpos[0]] += offset
                    breath.apply = apply_with_offset
                    b.sim.navigation_contact_guard.kinematic_update = apply_with_offset
                    breath.apply()
                mujoco.mj_forward(b.model, b.data)
                b.sim.navigation_contact_guard.invalidate()
                start = time.perf_counter()
                next_sample = 0.
                samples, steps, counts = [], 0, {}
                deepest = 0.
                failure = None
                while b.data.time < .9-1e-10 and time.perf_counter()-start < 90:
                    ts = b.data.time
                    vectors = [[.25, 0.], [0., .4]] if .3 <= ts < .6 else [[0., 0.], [0., 0.]]
                    b.set_manual(command(vectors, slider_val=.02/.577))
                    failure = b.advance('manual')
                    if failure:
                        break
                    steps += 1
                    dt = float(b.model.opt.timestep)
                    counts[dt] = counts.get(dt, 0) + 1
                    indices = b.sim.navigation_contact_guard._wall_contact_indices()
                    if len(indices):
                        deepest = min(deepest, float(np.min(b.data.contact.dist[indices])))
                    if b.data.time >= next_sample:
                        state = b.observe()
                        samples.append(dict(time_s=state['sim_time_s'], wall_contacts=state['wall_contact_count'],
                                            min_contact_dist_m=state['min_contact_dist'], wall_force_norm_n=state['contact_force_norm'],
                                            feed_m=float(b.data.qpos[b.sim.physics_panel.slider_qpos_adr]),
                                            angles=[s.get('real_angle') for s in state['panel_segments']]))
                        next_sample += .02
                row = dict(model=label, lung_joint_offset_m=offset, sim_s=float(b.data.time),
                           wall_s=time.perf_counter()-start, steps=steps, timesteps=counts,
                           min_contact_dist_m=deepest, sampled_max_wall_force_norm_n=max((s['wall_force_norm_n'] for s in samples), default=0),
                           sampled_max_wall_contacts=max((s['wall_contacts'] for s in samples), default=0),
                           warnings=int(b.data.warning.number.sum()), failure=failure, samples=samples)
                row['rtf'] = row['sim_s']/row['wall_s']
                row['completed'] = row['sim_s'] >= .9-1e-10 and not failure and row['warnings'] == 0
                rows.append(row)
                output.write_text(json.dumps({'schedule': '0-.3s feed20mm; .3-.6s prox15deg/dist64deg; .6-.9s center, feed held20mm',
                                              'force_sampling_period_s':.02, 'results': rows}, indent=2), encoding='utf-8')
                print(json.dumps({k:v for k,v in row.items() if k!='samples'}), flush=True)
            finally:
                b.close()


if __name__ == '__main__':
    if '--compare-models' in sys.argv:
        compare_models()
    else:
        unittest.main(verbosity=2)
