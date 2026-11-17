"""Physics adapters; instantiated only inside the simulation process.

Controller factories receive (model, data, options), and implement start(task),
compute(dt), reset(), get_state(), set_state(state). compute returns a controls
mapping by actuator name, plus optional reached/failure evidence. Controllers
must validate parameter transactions before mutating their own state.
"""
from copy import deepcopy
import hashlib
from pathlib import Path

import mujoco
import numpy as np

from .worker import load_factory
from .provenance import engine_identity, model_identity


def integration_spec():
    return int(mujoco.mjtState.mjSTATE_INTEGRATION) | int(getattr(mujoco.mjtState, "mjSTATE_PLASTIC", 0))


def encode_arrays(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): encode_arrays(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode_arrays(v) for v in value]
    return value


class MujocoBackend:
    """Version-neutral native MuJoCo stepping with semantic actuator addresses."""
    def __init__(self, options, control_period_s):
        self.options = deepcopy(options)
        path = options.get("model_path")
        xml = options.get("model_xml")
        if bool(path) == bool(xml):
            raise ValueError("Specify exactly one of model_path or model_xml")
        if path:
            self.model_path = str(Path(path).resolve())
            self.model = mujoco.MjModel.from_xml_path(self.model_path)
            self.model_hash = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            self.provenance = model_identity(path)
        else:
            self.model_path = None
            self.model = mujoco.MjModel.from_xml_string(xml)
            self.model_hash = hashlib.sha256(xml.encode()).hexdigest()
            self.provenance = dict(model_sha256=self.model_hash, model_assets_sha256=self.model_hash, model_files=[])
        self.data = mujoco.MjData(self.model)
        self.period = float(control_period_s)
        steps = self.period/self.model.opt.timestep
        if abs(steps-round(steps)) > 1e-7 or steps < 1:
            raise ValueError("control_period_s must be an integer multiple of physics timestep")
        self.steps = int(round(steps))
        self.controller = None
        self.parameters = {"control_rate_limit": float(options.get("control_rate_limit", 1000.))}
        self.parameters = self._validate_parameters(self.parameters)
        self._initial_mutable_model = self._mutable_model_state()
        self.reset()
        spec = options.get("controller_factory")
        if spec:
            self.controller = load_factory(spec)(self.model, self.data, options.get("controller_options", {}))
            self.controller.reset()

    def metadata(self):
        return dict(backend=type(self).__name__, **engine_identity(),
                    model_path=self.model_path, **self.provenance,
                    nq=self.model.nq, nv=self.model.nv, nu=self.model.nu,
                    physics_timestep_s=float(self.model.opt.timestep), control_period_s=self.period,
                    state_spec=integration_spec(), hardware_connected=False)

    def _mutable_model_state(self):
        return {name: getattr(self.model, name).copy() for name in (
            "dof_armature", "dof_damping", "jnt_stiffness", "jnt_range", "actuator_gainprm",
            "actuator_biasprm", "actuator_forcerange", "actuator_ctrlrange")}

    def reset(self):
        for name, value in self._initial_mutable_model.items():
            getattr(self.model, name)[:] = value
        home = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, self.options.get("home_key", "home"))
        if home >= 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, home)
        else:
            mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.target_control = self.data.ctrl.copy()
        if self.controller:
            self.controller.reset()

    def _controls(self, mapping):
        if not isinstance(mapping, dict):
            raise ValueError("controls must map actuator names to finite values")
        target = self.target_control.copy()
        for name, value in mapping.items():
            actuator = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if actuator < 0:
                raise ValueError(f"Unknown actuator: {name}")
            address = int(self.model.actuator_ctrladr[actuator]) if hasattr(self.model, "actuator_ctrladr") else actuator
            count = int(self.model.actuator_ctrlnum[actuator]) if hasattr(self.model, "actuator_ctrlnum") else 1
            array = np.atleast_1d(np.asarray(value, dtype=float))
            if array.shape != (count,) or not np.isfinite(array).all():
                raise ValueError(f"{name} requires {count} finite control input(s)")
            # 4.0 control limits may be per-input; single-input 3.x uses actuator rows.
            if hasattr(self.model, "actuator_ctrladr"):
                low, high = self.model.actuator_ctrlrange[address:address+count].T
                limited = self.model.actuator_ctrllimited[address:address+count].astype(bool)
            else:
                low, high = self.model.actuator_ctrlrange[actuator]
                limited = bool(self.model.actuator_ctrllimited[actuator])
            array = np.where(limited, np.clip(array, low, high), array)
            target[address:address+count] = array
        return target

    def set_manual(self, payload):
        if set(payload) != {"controls"}:
            raise ValueError("manual requires controls only")
        target = self._controls(payload["controls"])
        self.target_control = target

    def start_auto(self, task):
        if self.controller is None:
            raise ValueError("Automatic navigation requires controller_factory")
        self.controller.start(deepcopy(task))

    def hold(self):
        # Worker stops advancing. No position jump and no physical-device command.
        self.target_control = self.data.ctrl.copy()

    def _validate_parameters(self, patch):
        if set(patch)-{"control_rate_limit"}:
            raise ValueError("Unsupported parameter; configure a controller-specific adapter")
        values = dict(self.parameters) if hasattr(self, "parameters") else {}
        values.update(patch)
        if not np.isfinite(values["control_rate_limit"]) or values["control_rate_limit"] <= 0:
            raise ValueError("control_rate_limit must be finite and positive")
        return values

    def set_parameters(self, patch):
        self.parameters = self._validate_parameters(patch)

    def advance(self, mode):
        if mode == "auto":
            action = self.controller.compute(self.period)
            if action.get("reached") or action.get("failure"):
                return encode_arrays(action)
            self.target_control = self._controls(action["controls"])
        maximum = self.parameters["control_rate_limit"]*self.model.opt.timestep
        for _ in range(self.steps):
            self.data.ctrl[:] += np.clip(self.target_control-self.data.ctrl, -maximum, maximum)
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("Non-finite MuJoCo state")
        if self.data.warning.number.sum():
            raise FloatingPointError("MuJoCo numerical/capacity warning")
        return None

    def observe(self):
        tip_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, self.options.get("tip_site", "tip_center"))
        return dict(sim_time_s=float(self.data.time), qpos=self.data.qpos.tolist(),
                    qvel=self.data.qvel.tolist(), ctrl=self.data.ctrl.tolist(),
                    actuator_force=self.data.actuator_force.tolist(),
                    body_position_m=self.data.xpos.tolist(), body_quaternion=self.data.xquat.tolist(),
                    tip_world_m=self.data.site_xpos[tip_id].tolist() if tip_id >= 0 else None,
                    contact_count=int(self.data.ncon), warnings=int(self.data.warning.number.sum()),
                    parameters=dict(self.parameters), hardware_connected=False)

    def checkpoint(self):
        spec = integration_spec()
        state = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, state, spec)
        return encode_arrays(dict(schema_version=1, **engine_identity(),
            **self.provenance, state_spec=spec, integration=state,
            mutable_model=self._mutable_model_state(), target_control=self.target_control,
            parameters=self.parameters, controller=self.controller.get_state() if self.controller else None))

    def restore(self, saved):
        if (saved.get("model_sha256") != self.model_hash or saved.get("engine_version") != mujoco.__version__
                or saved.get("engine_binary_sha256") != engine_identity()["engine_binary_sha256"]):
            raise ValueError("Checkpoint model/engine mismatch")
        if saved.get("model_assets_sha256") != self.provenance["model_assets_sha256"]:
            raise ValueError("Checkpoint model assets differ")
        spec = saved.get("state_spec")
        if spec != integration_spec():
            raise ValueError("Incomplete checkpoint state specification")
        state = np.asarray(saved["integration"], dtype=float)
        target = np.asarray(saved["target_control"], dtype=float)
        if state.shape != (mujoco.mj_stateSize(self.model, spec),) or not np.isfinite(state).all():
            raise ValueError("Invalid integration state")
        if target.shape != self.data.ctrl.shape or not np.isfinite(target).all():
            raise ValueError("Invalid control state")
        mutable = {}
        if set(saved["mutable_model"]) != set(self._initial_mutable_model):
            raise ValueError("Incomplete mutable model state")
        for name, value in saved["mutable_model"].items():
            value = np.asarray(value)
            if value.shape != getattr(self.model, name).shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid model state: {name}")
            mutable[name] = value
        parameters = self._validate_parameters(saved["parameters"])
        if self.controller:
            self.controller.set_state(deepcopy(saved["controller"]))
        for name, value in mutable.items():
            getattr(self.model, name)[:] = value
        mujoco.mj_setState(self.model, self.data, state, spec)
        self.target_control = target.copy()
        self.parameters = parameters
        mujoco.mj_forward(self.model, self.data)

    def close(self):
        pass
