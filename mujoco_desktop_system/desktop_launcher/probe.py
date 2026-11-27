"""Read-only runtime check for the EXE. Never opens or connects a device."""
import json
import os
from pathlib import Path
import sys


def main():
    import importlib
    import cv2
    import mujoco
    import pyvista
    from PyQt5 import QtCore
    required = ('scipy', 'pyvistaqt', 'vtk', 'torch', 'torchvision', 'stl',
                'serial', 'pyiges', 'trimesh', 'keyboard', 'sksurgerynditracker',
                'Trio_UnifiedApi', 'mujoco.viewer', 'mujoco.mjrf')
    unavailable = []
    for name in required:
        try:
            importlib.import_module(name)
        except ImportError as error:
            unavailable.append(f'{name}: {error}')
    if unavailable:
        raise RuntimeError('运行依赖不完整：\n' + '\n'.join(unavailable))
    from mujoco_desktop_system.modeling_v2.engine_identity import engine_identity
    from mujoco_desktop_system.modeling_v2.legacy_compat import (
        configure_legacy_model, validate_legacy_control_layout,
    )
    root = Path(__file__).resolve().parents[2]
    profile = json.loads((root/'mujoco_desktop_system/modeling_v2/legacy_model_profile.json').read_text(encoding='utf-8'))
    from .bootstrap import engine_manifest_path
    manifest = json.loads(engine_manifest_path(profile).read_text(encoding='utf-8'))
    identity = engine_identity()
    if identity['binary_sha256'] != manifest['binary_sha256']:
        raise RuntimeError('实际加载的物理引擎与当前配置不一致')
    model_path = Path(os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'])
    model = mujoco.MjModel.from_xml_path(str(model_path))
    validate_legacy_control_layout(model)
    configure_legacy_model(model)
    result = dict(ok=True, python=sys.executable, engine=identity,
                  model=str(model_path), timestep_s=model.opt.timestep,
                  qt=QtCore.QT_VERSION_STR, opencv=cv2.__version__, pyvista=pyvista.__version__,
                  process_physics=os.environ.get('BRONCHOSCOPE_PROCESS_PHYSICS'),
                  hardware_connected=False)
    if os.environ.get('BRONCHTWIN') == '1':
        from integration.processes import find_blender
        result['blender'] = str(find_blender())
        result['display'] = 'Blender + original V1 workbench'
        if result['process_physics'] != '1':
            raise RuntimeError('BronchTwin 需要独立物理进程')
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
