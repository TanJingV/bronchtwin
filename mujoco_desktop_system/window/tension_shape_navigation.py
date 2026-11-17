"""Experimental preview-and-shape control using actual unilateral tendon state."""
from preview_shape_navigation import PreviewShapeNavigator


class TensionShapeNavigator(PreviewShapeNavigator):
    pass


def configure_lab(lab):
    from two_segment_tdcr_opencr.tension_aware_task_jacobian import TensionAwareTaskObserver
    observer = TensionAwareTaskObserver(lab.tendon)
    automatic_action = lab.automatic_action

    def observed_action():
        lab.nav.task_observation = observer.sample()
        return automatic_action()

    lab.automatic_action = observed_action
