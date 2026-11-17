"""Full-FOV camera presentation at different aspect ratios, without rendering."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PyQt5.QtWidgets import QApplication, QWidget
from mujoco_desktop_system.window.camera_display import (
    CameraLabelContainer, camera_frame_size, fit_camera_frame, show_camera_frame)


class CameraDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_compass_preview_keeps_all_edges_without_added_black_bands(self):
        frame = np.full((480, 640, 3), 180, dtype=np.uint8)
        frame[:16] = [20, 30, 200]
        frame[-16:] = [40, 210, 60]
        frame[:, :16] = [200, 50, 30]
        frame[:, -16:] = [80, 90, 210]
        before = frame.copy()
        preview = fit_camera_frame(frame, 240, 240)
        self.assertEqual(preview.shape, (180, 240, 3))
        for y, x, expected in ((2, 120, [20, 30, 200]), (177, 120, [40, 210, 60]),
                               (90, 2, [200, 50, 30]), (90, 237, [80, 90, 210])):
            np.testing.assert_array_equal(preview[y, x], expected)
        self.assertTrue(preview.any(axis=2).all())
        np.testing.assert_array_equal(frame, before)

    def test_source_aspect_changes_fill_label_and_keep_overlay_coordinates(self):
        container = CameraLabelContainer()
        overlays = (QWidget(container.label), QWidget(container.label))
        container.show()
        try:
            # Includes the square simulation camera, legacy 4:3 captures and
            # wide/portrait external cameras. No assumption about camera type.
            for frame_w, frame_h in ((640, 480), (480, 480), (1920, 1080), (480, 640)):
                frame = np.full((frame_h, frame_w, 3), 127, dtype=np.uint8)
                for width, height in ((241, 241), (701, 350), (317, 610)):
                    container.resize(width, height)
                    self.app.processEvents()
                    rect = show_camera_frame(container.label, frame, overlays)
                    label = container.label
                    pixmap = label.pixmap()
                    self.assertEqual(pixmap.size(), label.contentsRect().size())
                    self.assertEqual(rect, label.contentsRect())
                    self.assertAlmostEqual(label.width()/label.height(), frame_w/frame_h)
                    self.assertLessEqual(abs(label.x()*2+label.width()-container.width()), 1)
                    self.assertLessEqual(abs(label.y()*2+label.height()-container.height()), 1)
                    for overlay in overlays:
                        self.assertEqual(overlay.geometry(), rect)
        finally:
            container.close()

    def test_tiny_and_unusual_sensor_sizes_remain_valid(self):
        for width, height in ((1, 1), (1, 200), (301, 401)):
            size = camera_frame_size(853, 480, width, height)
            self.assertGreaterEqual(size.width(), 1)
            self.assertGreaterEqual(size.height(), 1)
            self.assertLessEqual(size.width(), width)
            self.assertLessEqual(size.height(), height)


if __name__ == '__main__':
    unittest.main()
