"""Coupled body-shape feedback with the established speed-scaled tip preview."""
import numpy as np
from path_shape_navigation import PathShapeNavigator, configure_lab


class PreviewShapeNavigator(PathShapeNavigator):
    def tracking_preview_distance(self, action):
        return self.steering_preview_distance(action['cruise_speed_mm_s'])

    def position_task_projector(self, desired_axis, terminal):
        return np.eye(3) if terminal else np.eye(3)[:2]
