"""Shared physical setup for the evaluated coordinated navigation candidate.

This simulation material profile is not a calibration of a physical robot.
It changes fourteen existing passive joints, adds no actuator and preserves
the original targets, contact geometry, guide constraints and force limits.
"""
import numpy as np


def apply_compliant_navigation_profile(model, follower, guard):
    changed = []
    for joint in follower.joint_ids:
        joint = int(joint)
        dof = int(model.jnt_dofadr[joint])
        before = dict(stiffness_nm_rad=float(model.jnt_stiffness[joint]),
            limit_rad=model.jnt_range[joint].tolist(),
            damping=model.dof_damping[dof:dof+3].tolist())
        model.jnt_stiffness[joint] = min(model.jnt_stiffness[joint], .3)
        model.jnt_range[joint, 1] = max(model.jnt_range[joint, 1], np.deg2rad(20.))
        model.dof_damping[dof:dof+3] = np.minimum(model.dof_damping[dof:dof+3], .03)
        changed.append(dict(joint=model.joint(joint).name, before=before,
            after=dict(stiffness_nm_rad=float(model.jnt_stiffness[joint]),
                limit_rad=model.jnt_range[joint].tolist(),
                damping=model.dof_damping[dof:dof+3].tolist())))
    # Preserve the follower coupling parameters and its original rest-angle
    # caps, exactly as in the frozen v14 experiment. Only physical stops relax.
    guard.invalidate()
    return dict(changed_passive_joints=changed, geometry_changed=False,
        actuator_added=False, force_limits_changed=False, real_robot_material_calibrated=False)
