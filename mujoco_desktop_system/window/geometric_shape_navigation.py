"""Experimental route-shape reference plus measured tip/body feedback.

Not a desktop default: the reference is evaluated in private kinematic data,
then tracked using the real six tendons. It never projects the live robot onto
the path or bypasses contacts. Whole-tree dynamic validation is required.
"""
import numpy as np

from tension_shape_navigation import TensionShapeNavigator
from path_shape_steering import PathShapeSteeringConfig


class GeometricShapeNavigator(TensionShapeNavigator):
    def reset(self, path=None, position=None, rotation=None):
        super().reset(path, position, rotation)
        self.geometric_motor_reference = np.zeros((2, 2))
        self.geometric_reference_diagnostics = None
        self.task_solver_config = PathShapeSteeringConfig(
            posture_length_mm_per_compass=5.)

    def solve_steering(self, *args, **kwargs):
        kwargs['q_reference'] = self.geometric_motor_reference
        return super().solve_steering(*args, **kwargs)


def configure_lab(lab):
    from geometric_cc_feedforward import GeometricCCFeedforward
    from two_segment_tdcr_opencr.tension_aware_task_jacobian import TensionAwareTaskObserver
    helper = GeometricCCFeedforward(lab.tendon)
    observer = TensionAwareTaskObserver(lab.tendon)
    original_action = lab.automatic_action
    last_reference_time = -np.inf

    def observed_action():
        nonlocal last_reference_time
        lab.nav.task_observation = observer.sample()
        if lab.d.time - last_reference_time >= .04 - 1e-9:
            position, _ = lab.pose()
            progress = lab.nav.control_progress_mm
            if progress is None:
                progress = lab.nav.projection(position)[0]

            def sample_world(s):
                p = lab.nav.extended_point(s)
                return 1000. * lab.model_origin + lab.model_rotation @ p

            result = helper.reference(sample_world, progress,
                max_section_bend_norm=lab.nav.feedback.max_section_bend_norm)
            lab.nav.geometric_motor_reference = result['geometric_motor_reference']
            lab.nav.geometric_reference_diagnostics = result
            last_reference_time = float(lab.d.time)
        action = original_action()
        if action is not None:
            action['geometric_motor_reference'] = lab.nav.geometric_motor_reference.tolist()
            action['geometric_reference_fit'] = lab.nav.geometric_reference_diagnostics['fit']
        return action

    lab.automatic_action = observed_action
    return dict(reference='two-section route shape with actual rigid spacers',
                reference_interval_s=.04, live_pose_projection=False,
                tendon_force_limit_n=30., feed_force_limit_n=3000.)
