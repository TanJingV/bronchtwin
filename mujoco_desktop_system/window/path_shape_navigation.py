"""Experimental coupled path-shape controller; awaiting whole-tree validation."""
from task_space_navigation import TaskSpaceNavigator, configure_lab
from path_shape_steering import PathShapeSteeringConfig, solve_path_shape_steering


class PathShapeNavigator(TaskSpaceNavigator):
    def reset(self, path=None, position=None, rotation=None):
        super().reset(path, position, rotation)
        self.task_solver_config = PathShapeSteeringConfig()

    def solve_steering(self, *args, **kwargs):
        return solve_path_shape_steering(*args, **kwargs)
