"""Bounded contact unloading before accepting a navigation endpoint."""
from collections import deque
from copy import deepcopy
import numpy as np


def terminal_capture_state(position, route, tolerance):
    """Stop inside the target or at its final plane; never advance past that plane."""
    endpoint = np.asarray(route[-1])
    to_target = endpoint - np.asarray(position)
    distance = np.linalg.norm(to_target)
    if not np.isfinite(distance):
        return 'missed'
    if distance <= min(2., tolerance):
        return 'capture'
    for previous in reversed(route[:-1]):
        direction = endpoint - previous
        if np.dot(direction, direction) > 1e-12:
            if np.dot(to_target, direction) <= 0.:
                return 'capture' if distance <= tolerance else 'missed'
            break
    return 'track'


class EndpointContactSettler:
    def __init__(self, timeout_s=1.):
        self.timeout_s = float(timeout_s)
        self.started_at = None
        self.saved_action = None
        self.parked_at = None
        self.park_samples = deque()

    def park(self, action, position, endpoint, tolerance, contact, now):
        """Verify a stationary, unloaded command against the original model-space target."""
        offset = np.asarray(position, dtype=float) - endpoint
        distance = np.linalg.norm(offset)
        if distance > tolerance or not np.isfinite(distance):
            self.parked_at = None
            self.park_samples.clear()
            return 'track'
        if self.parked_at is None:
            if not action.get('waypoint_reached'):
                return 'track'
            self.parked_at = now
            self.saved_action = deepcopy(action)
        if not contact['completion_safe']:
            self.park_samples.clear()
            return 'blocked' if now - self.parked_at >= self.timeout_s else 'hold'
        speed = contact.get('measured_forward_speed_mm_s', np.nan)
        if speed is None or not np.isfinite(speed) or abs(speed) > 1.:
            self.park_samples.clear()
            return 'hold'
        samples = self.park_samples
        if samples and now <= samples[-1][0]:
            if now < samples[-1][0]:
                samples.clear()
            else:
                samples.pop()
        samples.append((now, offset, distance))
        cutoff = now - .25
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        if samples[0][0] > cutoff:
            return 'hold'
        offsets = np.array([sample[1] for sample in samples])
        radii = np.array([sample[2] for sample in samples])
        # Every outward excursion must remain small, especially at the edge.
        outward_limits = np.clip((tolerance - radii) * .5, .25, .75)
        if np.any(radii - np.minimum.accumulate(radii) > outward_limits):
            return 'hold'
        # A bounding-box diagonal bounds the full 3D excursion, including
        # intermediate lateral and breathing motion. Only inward progress
        # earns extra room, with a 1 mm absolute ceiling over the whole dwell.
        inward_progress = max(0., radii[0] - radii[-1])
        excursion_limit = min(1., outward_limits[-1] + inward_progress)
        excursion = np.linalg.norm(np.ptp(offsets, axis=0))
        return 'arrived' if excursion <= excursion_limit else 'hold'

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
        action.update(insertion_step_mm=0., insertion_delta=0., forward_speed_mm_s=0.,
                      endpoint_contact_settling=True, waypoint_reached=False)
        return action
