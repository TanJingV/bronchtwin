"""Axis 6 feed settings in physical units, shared by navigation and sync UI.

The local NDI feed calibration
measured -9.896364508247062 mm/native unit at UNITS=4000. Reverse(6) advances.
This scale estimates feed speed; it is not a whole-robot shape calibration.
Navigation uses the user's requested cruise speed independently of this readback.
"""
import math


CALIBRATED_UNITS = 4000.
FEED_MM_PER_NATIVE = 9.896364508247062
DEFAULT_FEED_SPEED_NATIVE_S = .5
DEFAULT_FEED_ACCEL_NATIVE_S2 = 20.
DEFAULT_NAVIGATION_FEED_SPEED_MM_S = 24.


def convert_feed_settings(speed, units, acceleration, deceleration):
    values = [float(v) for v in (speed, units, acceleration, deceleration)]
    if not all(math.isfinite(v) for v in values) or any(v < 0 for v in values) or values[1] == 0:
        raise ValueError('导轨速度、加速度或单位无效')
    # SPEED is in controller user units/s, UNITS is counts/user unit.
    scale = FEED_MM_PER_NATIVE * values[1] / CALIBRATED_UNITS
    return dict(speed_mm_s=values[0]*scale,
                acceleration_mm_s2=values[2]*scale, deceleration_mm_s2=values[3]*scale)


def connected_feed_reference(owner):
    """No I/O on the UI thread; use the worker's periodically refreshed settings."""
    if not getattr(owner, 'is_simulation_mode', False):
        return None
    worker = getattr(owner, 'real_sync_worker', None)
    state = worker.state() if worker is not None else {}
    if not state.get('connected'):
        return None
    return state.get('feed_reference')
