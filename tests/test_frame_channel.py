"""Shared-memory image exchange, without Blender or a GPU."""
from pathlib import Path
import multiprocessing
from types import SimpleNamespace
import struct
import sys
import unittest
import uuid

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from integration.frame_channel import FrameReader, FrameWriter
from integration.session import BlenderSession


def publish_from_child(name, width, height):
    writer = FrameWriter(name, width, height)
    try:
        writer.write(np.full((height, width, 3), 117, np.uint8), 1.25, 9,
                     [.1, .2, .3], [1., 0., 0., 0.])
    finally:
        writer.close()


class FrameChannelTests(unittest.TestCase):
    def setUp(self):
        self.name = 'bronchtwin_test_' + uuid.uuid4().hex
        self.reader = FrameReader(self.name, width=8, height=6, create=True)
        self.writer = FrameWriter(self.name, width=8, height=6)

    def tearDown(self):
        self.writer.close()
        self.reader.close()

    def test_rgb_metadata_roundtrip_and_latest_only(self):
        self.assertIsNone(self.reader.read())
        first = np.arange(6*8*3, dtype=np.uint8).reshape(6, 8, 3)
        self.writer.write(first, .25, 5, [1., 2., 3.], [.5, .5, .5, .5])
        received = self.reader.read()
        np.testing.assert_array_equal(received['rgb'], first)
        self.assertEqual(received['sim_time'], .25)
        self.assertEqual(received['frame'], 5)
        self.assertEqual(received['camera_pos'], [1., 2., 3.])
        self.assertEqual(received['camera_quat'], [.5, .5, .5, .5])
        self.assertIsNone(self.reader.read())
        # Readers own a copy: a later publication cannot mutate their image.
        self.writer.write(np.zeros_like(first), .3, 6)
        self.writer.write(np.full_like(first, 2), .4, 7)
        np.testing.assert_array_equal(received['rgb'], first)
        latest = self.reader.read()
        self.assertEqual(latest['frame'], 7)
        self.assertTrue(np.all(latest['rgb'] == 2))

    def test_incomplete_write_and_invalid_shape_are_not_delivered(self):
        struct.pack_into('<Q', self.reader.memory.buf, 0, 1)
        self.assertIsNone(self.reader.read())
        with self.assertRaises(ValueError):
            self.writer.write(np.zeros((6, 8, 4), np.uint8), 0., 1)
        self.assertIsNone(self.reader.read())
        self.writer.write(np.zeros((6, 8, 3), np.uint8), 0., 2)
        self.assertEqual(self.reader.read()['frame'], 2)

    def test_separate_process_attachment_does_not_unlink_owner(self):
        child = multiprocessing.get_context('spawn').Process(
            target=publish_from_child, args=(self.name, 8, 6))
        child.start()
        child.join(timeout=10.)
        if child.is_alive():
            child.terminate()
            child.join()
        self.assertEqual(child.exitcode, 0)
        received = self.reader.read()
        self.assertEqual(received['frame'], 9)
        self.assertTrue(np.all(received['rgb'] == 117))
        attached = FrameReader(self.name, width=8, height=6)
        try:
            self.assertEqual(attached.read()['sim_time'], 1.25)
        finally:
            attached.close()

    def test_session_packet_uses_worker_contact_state_not_mirror(self):
        sent = []
        actuator_names = ['act_slid_M', 'act_t1', 'act_t2', 'act_t3', 'act_t4', 'act_t5', 'act_t6']
        model = SimpleNamespace(jnt_qposadr=[0],
            actuator=lambda name: SimpleNamespace(id=actuator_names.index(name)))
        data = SimpleNamespace(time=.25, qpos=np.array([.02]), ncon=0,
            xpos=np.zeros((2, 3)), xquat=np.tile([1., 0., 0., 0.], (2, 1)),
            site_xpos=np.zeros((1, 3)), ctrl=np.arange(7), ten_length=np.ones(6),
            actuator_force=np.zeros(7), geom_xpos=np.zeros((1, 3)),
            geom_xmat=np.eye(3).reshape(1, 9))
        panel = SimpleNamespace(segments=[{'ctrl_vec': np.zeros(2)} for _ in range(2)], slider_val=.1)
        session = BlenderSession.__new__(BlenderSession)
        session.closed = False
        session.frame = 0
        session.state_port = 1234
        session.manifest = {'tube_geoms': [{'geom_id': 0}], 'tip_site_id': 0}
        session.sender = SimpleNamespace(sendto=lambda packet, address: sent.append(packet))
        session.sim = SimpleNamespace(model=model, data=data, physics_panel=panel, slider_joint_id=0,
            worker_snapshot={'generation': 2, 'state': {'ncon': 7, 'min_contact_dist': 0.}})
        session.publish()
        header = struct.unpack_from('<8d', sent[0])
        self.assertEqual(header[2], 7.)
        self.assertEqual(header[7], 0.)
        self.assertEqual(header[5], .02)
        self.assertEqual(session.frame, 1)


if __name__ == '__main__':
    unittest.main()
