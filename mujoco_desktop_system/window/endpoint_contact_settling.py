"""Bounded contact unloading before accepting a navigation endpoint."""
from copy import deepcopy


class EndpointContactSettler:
    def __init__(self, timeout_s=1.):
        self.timeout_s = float(timeout_s)
        self.started_at = None
        self.saved_action = None

    def update(self, action, is_final, contact, now):
        reached = bool(is_final and action.get('waypoint_reached', False))
        if self.started_at is None:
            if not reached or contact['completion_safe']:
                return 'continue'
            self.started_at = float(now)
            self.saved_action = deepcopy(action)
        if contact['completion_safe']:
            # The caller rechecks the current waypoint, never the saved pose.
            self.started_at = self.saved_action = None
            return 'continue'
        if float(now) - self.started_at >= self.timeout_s:
            return 'blocked'
        return 'settling'

    def hold_action(self):
        action = deepcopy(self.saved_action)
        action.update(insertion_step_mm=0., insertion_delta=0.,
                      endpoint_contact_settling=True, waypoint_reached=False)
        return action
