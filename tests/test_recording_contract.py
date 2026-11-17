"""VLA samples must describe the rendered frame, not newer display state."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import csv
import io
import json
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mujoco_desktop_system.desktop_launcher.bootstrap import configure_runtime
configure_runtime()

import numpy as np
from mujoco_desktop_system.window import simulation_automation_mixin as automation


class Recorder(automation.SimulationAutomationMixin):
    def __init__(self, capture_action):
        selected = dict(real_image=False, mujoco_image=True, mask=False, raw_pose=False,
                        model_pose=False, axis=True, action=capture_action,
                        path_state=False, calibration=False)
        self.vla_capture_checks = {
            key: SimpleNamespace(isChecked=lambda value=value: value)
            for key, value in selected.items()}
        self.vla_jsonl_file, self.vla_csv_file = io.StringIO(), io.StringIO()
        self.vla_csv_writer = csv.DictWriter(self.vla_csv_file,
            fieldnames=['sample_index', 'environment', 'action', 'axis_control', 'simulation_timing'])
        self.vla_sample_index = 0
        self.is_simulation_mode = True
        self.auto_nav_state = 'running'
        self.auto_nav_progress = .6
        self.auto_nav_target_index = 2
        self.current_axis_values = [99.] * 7
        self.auto_nav_action = {'steering_distal': [.9, 0.], 'insertion_delta': .01}
        self.status_messages = []
        self.vla_status_label = SimpleNamespace(setText=self.status_messages.append)
        self.saved_images = []
        self.mujoco_simulator = SimpleNamespace(
            data=SimpleNamespace(time=9.), model=SimpleNamespace(opt=SimpleNamespace(timestep=.0002)),
            realtime_factor=.8,
            lung_breathing=SimpleNamespace(metadata=lambda: {'simulation_time_s': 9.}),
            latest_tip_frame_bgr=np.full((2, 3, 3), 73, np.uint8),
            latest_tip_frame_metadata={'session_id': 'recording-test', 'frame': 12, 'sim_time': .25},
            latest_tip_frame_state={
                'sim_time': .25,
                'state': {'effective_timestep_s': .002, 'qpos': np.array([.01, .02]),
                          'breathing': {'simulation_time_s': .25, 'rate_bpm': 15.},
                          'applied_input': {'auto_action': {
                              'steering_distal': [.2, 0.], 'insertion_delta': .001}}},
                'keypoint_poses': {'tip': np.array([1., 2., 3.])},
                'tools': {'scope': [1., 2., 3.]},
                'motor_command_values': list(range(7)),
            })

    def _save_vla_image(self, category, image):
        self.saved_images.append((category, image.copy()))
        return f'{category}/test.png'


class RecordingContractTests(unittest.TestCase):
    def setUp(self):
        # The production UI normally supplies these globals; no Qt window or
        # hardware stack is needed to exercise this recording method.
        self.globals = patch.dict(automation.__dict__,
            {'json': json, 'time': time, 'np': np, 'MainWindow': Recorder})
        self.globals.start()

    def tearDown(self):
        self.globals.stop()

    def test_image_state_action_and_timing_share_the_rendered_frame(self):
        owner = Recorder(capture_action=True)
        owner._record_vla_sample()
        self.assertEqual(owner.vla_sample_index, 1)
        sample = json.loads(owner.vla_jsonl_file.getvalue())
        self.assertEqual(sample['environment'], 'bronchtwin')
        self.assertEqual(sample['simulation_timing']['simulation_time_s'], .25)
        self.assertEqual(sample['simulation_timing']['timestep_s'], .002)
        self.assertEqual(sample['simulation_timing']['respiratory']['simulation_time_s'], .25)
        self.assertEqual(sample['action']['steering_distal'], [.2, 0.])
        self.assertEqual(sample['guidance_at_capture']['steering_distal'], [.9, 0.])
        self.assertEqual(sample['axis_control'], list(range(7)))
        self.assertEqual(sample['observation_state']['qpos'], [.01, .02])
        self.assertEqual(sample['observation_keypoints']['tip'], [1., 2., 3.])
        self.assertFalse(sample['processing_outputs_synchronized'])
        self.assertEqual(len(owner.saved_images), 1)
        row = next(csv.DictReader(io.StringIO(owner.vla_csv_file.getvalue()),
                                 fieldnames=owner.vla_csv_writer.fieldnames))
        self.assertEqual(json.loads(row['action']), sample['action'])
        self.assertEqual(json.loads(row['simulation_timing']), sample['simulation_timing'])
        # Polling the same shared-memory publication cannot duplicate a sample.
        owner._record_vla_sample()
        self.assertEqual(owner.vla_sample_index, 1)
        self.assertEqual(len(owner.saved_images), 1)

    def test_action_checkbox_is_respected_and_no_frame_is_not_recorded(self):
        owner = Recorder(capture_action=False)
        owner._record_vla_sample()
        self.assertEqual(owner.vla_sample_index, 1)
        sample = json.loads(owner.vla_jsonl_file.getvalue())
        self.assertNotIn('action', sample)
        self.assertNotIn('guidance_at_capture', sample)
        self.assertEqual(sample['simulation_timing']['timestep_s'], .002)
        waiting = Recorder(capture_action=True)
        waiting.mujoco_simulator.latest_tip_frame_metadata = None
        waiting._record_vla_sample()
        self.assertEqual(waiting.vla_sample_index, 0)
        self.assertEqual(waiting.saved_images, [])
        self.assertEqual(waiting.vla_jsonl_file.getvalue(), '')


if __name__ == '__main__':
    unittest.main()
