"""Model/API compatibility for the existing desktop and its control chain.

No UI, navigation policy, gains or input mappings are defined here.
"""
import mujoco
import numpy as np


def validate_legacy_control_layout(model):
    """The existing scalar controls index ctrl by actuator ID.

    MuJoCo 4 permits several inputs per actuator. The migrated seven-input
    model deliberately retains the old one-input layout; reject incompatible
    custom layouts instead of writing another actuator's control slot.
    """
    if hasattr(model, 'actuator_ctrladr'):
        if (not np.array_equal(model.actuator_ctrladr, np.arange(model.nu))
                or not np.all(model.actuator_ctrlnum == 1)):
            raise ValueError('当前界面需要每个执行器一个输入；所选模型的控制通道布局不兼容')


def configure_legacy_model(model):
    """Retain legacy timing while honoring native-rod integrator requirements."""
    native_rod = bool(hasattr(mujoco.mjtIntegrator, 'mjINT_DISCRETE')
                      and np.any(model.flex_dim == 1))
    model.opt.integrator = (mujoco.mjtIntegrator.mjINT_DISCRETE if native_rod
                            else mujoco.mjtIntegrator.mjINT_IMPLICITFAST)
    model.opt.timestep = min(float(model.opt.timestep), .0002)
    model.opt.impratio = max(float(model.opt.impratio), 100.)
    return native_rod
