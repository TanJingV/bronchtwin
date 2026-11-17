import importlib.util
import os
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parent.parent / "window" / "simulation_window.py"
ROOT_DIR = MODULE_PATH.parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def load_ui_module(model_path=None):
    """Load the existing workbench, optionally selecting a different XML model."""
    spec = importlib.util.spec_from_file_location("dual_scope_sim_ui", str(MODULE_PATH))
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载界面文件: {MODULE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if model_path:
        selected = Path(model_path).expanduser().resolve()
        if not selected.is_file():
            raise FileNotFoundError(f"MuJoCo model does not exist: {selected}")
        module.DEFAULT_MUJOCO_XML = str(selected)
        model_global = {"DEFAULT_MUJOCO_XML": str(selected)}
        module.bind_automation_runtime_globals(model_global)
        module.bind_simulation_runtime_globals(model_global)
    return module


def main():
    module = load_ui_module(os.environ.get("BRONCHOSCOPE_MUJOCO_MODEL_XML"))
    if os.environ.get('BRONCHTWIN') == '1':
        from integration.workbench import install
        install(module)
    elif os.environ.get('BRONCHOSCOPE_PROCESS_PHYSICS') == '1':
        from mujoco_desktop_system.runtime_v2.original_ui import install
        install(module)
    module.main()


if __name__ == "__main__":
    main()
