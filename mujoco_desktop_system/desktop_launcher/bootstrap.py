"""One runtime configuration shared by EXE, Python module and direct entry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
_configured = False
_dll_handles = []


def engine_manifest_path(profile):
    path = ROOT/profile['engine_manifest']
    if sys.platform == 'linux' and os.uname().machine == 'x86_64':
        return path.parent/'linux-x86_64'/path.name
    return path


def configure_runtime():
    global _configured
    if _configured:
        return
    supported_os = os.name == 'nt' or (sys.platform == 'linux' and os.uname().machine == 'x86_64')
    if not supported_os or sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8:
        raise RuntimeError('BronchTwin 需要 Windows x64 或 Linux x86_64 的 Python 3.12 环境。')
    profile = json.loads((ROOT/'mujoco_desktop_system/modeling_v2/legacy_model_profile.json').read_text(encoding='utf-8'))
    manifest_path = engine_manifest_path(profile)
    if not manifest_path.is_file():
        raise RuntimeError(f'缺少本平台的 MuJoCo 引擎清单：{manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    engine = manifest_path.parent/'python'
    binary = engine/'mujoco'/manifest.get('library', 'mujoco.dll')
    model = ROOT/profile['model']
    for path, expected in ((binary, manifest['binary_sha256']), (model, profile['model_sha256'])):
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'发布文件缺失或与配置不一致：{path}')
    loaded = sys.modules.get('mujoco')
    if loaded is not None and Path(loaded.__file__).resolve().parent != (engine/'mujoco').resolve():
        raise RuntimeError('当前 Python 已加载其他 MuJoCo。请在新进程中使用 launch.py 或 python -m mujoco_desktop_system。')
    sys.dont_write_bytecode = True
    for path in (ROOT, engine):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    os.environ.pop('PYTHONHOME', None)
    os.environ['PYTHONPATH'] = os.pathsep.join((str(engine), str(ROOT)))
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.environ['PYTHONIOENCODING'] = 'utf-8'
    os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'] = str(model)
    os.environ.setdefault('BRONCHOSCOPE_PROCESS_PHYSICS', '0')
    os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
    if os.name == 'nt':
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('BronchTwin.Workbench.App')
        except Exception:
            pass
        directories = (engine/'mujoco', Path(sys.base_prefix), Path(sys.base_prefix)/'Library/bin',
                       Path(sys.base_prefix)/'DLLs')
        existing = [str(p) for p in directories if p.is_dir()]
        for path in existing:
            _dll_handles.append(os.add_dll_directory(path))
        os.environ['PATH'] = os.pathsep.join(existing + [os.environ.get('PATH', '')])
    _configured = True


def main(argv=None):
    configure_runtime()
    parser = argparse.ArgumentParser(description='BronchTwin 支气管机器人仿真平台')
    parser.add_argument('--classic', action='store_true', help='使用保留的 V1 显示环境')
    parser.add_argument('--check', action='store_true', help='检查依赖、模型与内置引擎，不连接设备')
    parser.add_argument('--training', action='store_true', help='打开原有训练控制中心')
    parser.add_argument('--console', action='store_true', help='兼容入口：原平台与原生 Blender 控制窗口')
    parser.add_argument('--render-profile', choices=('original', 'enhanced', 'filament'))
    args, forwarded = parser.parse_known_args(argv)
    if args.console and (args.classic or args.training):
        parser.error('--console 不能与 --classic 或 --training 同时使用')
    os.environ['BRONCHTWIN'] = '0' if args.classic else '1'
    # The operator console now lives inside Blender; the original platform UI
    # and its environment-selection dialog remain the only Qt entry.
    os.environ['BRONCHOSCOPE_PROCESS_PHYSICS'] = '0' if args.classic else '1'
    if args.classic:
        profile = json.loads((ROOT/'mujoco_desktop_system/modeling_v2/legacy_model_profile.json').read_text(encoding='utf-8'))
        old_model = ROOT/profile['classic_model']
        if hashlib.sha256(old_model.read_bytes()).hexdigest() != profile['classic_model_sha256']:
            raise RuntimeError('V1 回退模型校验失败')
        os.environ['BRONCHOSCOPE_MUJOCO_MODEL_XML'] = str(old_model)
        # The classic compass opens its own OpenCV GUI. Keep the Qt builds
        # for that window and the workbench separate on Linux.
        gui_packages = ROOT/'runtime/opencv-linux-gui'
        if sys.platform == 'linux' and gui_packages.is_dir():
            from PyQt5.QtCore import QLibraryInfo
            sys.path.insert(0, str(gui_packages))
            if '-platformpluginpath' not in forwarded:
                forwarded.extend(['-platformpluginpath', QLibraryInfo.location(QLibraryInfo.PluginsPath)])
    if '--original-model' in forwarded:
        parser.error('v1 只包含当前正式模型，不包含历史候选模型。')
    if args.render_profile:
        os.environ['BRONCHOSCOPE_RENDER_PROFILE'] = args.render_profile
    sys.argv = [sys.argv[0], *forwarded]
    if args.check:
        from .probe import main as check
        check()
        return 0
    if args.training:
        runpy.run_module('mujoco_desktop_system.UI', run_name='__main__', alter_sys=True)
    else:
        from mujoco_desktop_system.main import main as application
        application()
    return 0
