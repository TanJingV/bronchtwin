"""Independent physical axis feedback shared by calibration and the real UI."""
import math


def read_seven_axes(connection):
    demand, measured = [float('nan')]*7, [float('nan')]*7
    for axis in range(7):
        for target, parameter in ((demand, 'DPOS'), (measured, 'MPOS')):
            try:
                value = float(getattr(connection, 'GetAxisParameter_'+parameter)(axis))
                target[axis] = value if math.isfinite(value) else float('nan')
            except Exception:
                pass
    valid = [math.isfinite(v) for v in measured]
    selected = [m if ok else d for m, d, ok in zip(measured, demand, valid)]
    return demand, measured, valid, selected
