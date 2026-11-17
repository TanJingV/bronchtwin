"""NDI roles confirmed by the operator: both probes move with the robot."""
import numpy as np

PROBE_ROLES = {'10': 'robot tip', '11': 'moving active-section point; model arclength unknown'}


def check_world_envelope(current, initial, translation_mm=10., angle_deg=20.):
    """Do not cancel common robot translation by treating probe 11 as fixed."""
    for port in PROBE_ROLES:
        pose = np.asarray(current[port], dtype=float)
        origin = np.asarray(initial[port], dtype=float)
        if pose.shape != (4,4) or origin.shape != (4,4) or not np.isfinite([pose,origin]).all():
            raise RuntimeError(f'Invalid NDI world pose at probe {port}')
        distance = float(np.linalg.norm(pose[:3,3]-origin[:3,3]))
        angle = float(np.degrees(np.arccos(np.clip((np.trace(origin[:3,:3].T@pose[:3,:3])-1)/2,-1,1))))
        if distance > translation_mm or angle > angle_deg:
            raise RuntimeError(f'NDI world envelope exceeded at probe {port}: {distance:.2f} mm, {angle:.2f} deg')
