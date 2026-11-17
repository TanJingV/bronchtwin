"""Measure the proximal part of each distal tendon in the current pose.

The distal wires traverse section 1. Their length change must follow actual
section-1 motion, not a requested bend which has not happened yet. This helper
only reads kinematic outputs; it never assigns joints or modifies the model.
"""
from __future__ import annotations

import mujoco
import numpy as np


class DistalRoutingCompensation:
    def __init__(self, model, actuator_ids, home_key_id=-1):
        self.paths = []
        self.reference = np.zeros(3)
        boundary = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, 'interface_center')
        if boundary < 0:
            return
        boundary_body = int(model.site_bodyid[boundary])
        for aid in actuator_ids:
            tendon = int(model.actuator_trnid[aid, 0])
            start, count = int(model.tendon_adr[tendon]), int(model.tendon_num[tendon])
            kinds = model.wrap_type[start:start+count]
            sites = np.asarray(model.wrap_objid[start:start+count], dtype=int)
            # This platform uses straight spans through eyelets. A wrapped or
            # pulley route needs its own analytic compensation, not a guess.
            if not np.all(kinds == int(mujoco.mjtWrap.mjWRAP_SITE)):
                self.paths = []
                return
            at_interface = np.flatnonzero(model.site_bodyid[sites] == boundary_body)
            if not len(at_interface):
                self.paths = []
                return
            self.paths.append(sites[:int(at_interface[-1])+1].copy())
        if len(self.paths) != 3:
            self.paths = []
            return
        reference_data = mujoco.MjData(model)
        if home_key_id >= 0:
            mujoco.mj_resetDataKeyframe(model, reference_data, home_key_id)
        mujoco.mj_kinematics(model, reference_data)
        self.reference[:] = self.lengths(reference_data)

    @property
    def available(self):
        return len(self.paths) == 3

    def lengths(self, data):
        # update_control and apply_physics can read the same routed pose in
        # one callback. Key the actual ordered site coordinates, not time or
        # qpos: viewer/reset/kinematic writes must also invalidate this reuse.
        positions = tuple(data.site_xpos[sites] for sites in self.paths)
        key = tuple((p.shape, p.dtype.str, p.tobytes()) for p in positions)
        if key == getattr(self, '_length_pose_key', None):
            return self._length_pose_value.copy()
        result = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
                           for p in positions])
        self._length_pose_key = key
        self._length_pose_value = result.copy()
        return result

    def length_change(self, data):
        return self.lengths(data)-self.reference if self.available else np.zeros(3)
