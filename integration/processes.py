"""Blender discovery and ownership-scoped process cleanup."""
import os
from pathlib import Path
import shutil
import subprocess
CREATE_NO_WINDOW=getattr(subprocess,"CREATE_NO_WINDOW",0)

def registry_blenders():
    """Find installer locations without assuming Blender is on drive C:."""
    if os.name != 'nt':
        return
    import winreg
    uninstall = r'SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall'
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, uninstall, 0, winreg.KEY_READ | view) as root:
                    for index in range(winreg.QueryInfoKey(root)[0]):
                        try:
                            with winreg.OpenKey(root, winreg.EnumKey(root, index)) as key:
                                name = winreg.QueryValueEx(key, 'DisplayName')[0]
                                if str(name).lower().startswith('blender'):
                                    yield Path(winreg.QueryValueEx(key, 'InstallLocation')[0])/'blender.exe'
                        except OSError:
                            continue
            except OSError:
                continue

def find_blender(explicit=None):
    requested = explicit or os.environ.get('BLENDER_EXE')
    if requested:
        path = Path(requested).expanduser()
        if not path.is_file():
            raise RuntimeError(f'Blender 路径不存在：{path}')
        return path.resolve()
    candidates = []
    if os.name == 'posix':
        candidates.append(Path(__file__).resolve().parents[1]/'runtime/blender-linux/blender')
    command = shutil.which('blender')
    if command:
        candidates.append(Path(command))
    candidates.extend(registry_blenders())
    for directory in (os.environ.get('ProgramFiles'), os.environ.get('ProgramFiles(x86)')):
        if directory:
            candidates.extend(sorted((Path(directory)/'Blender Foundation').glob('Blender */blender.exe'), reverse=True))
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise RuntimeError('未找到 Blender。请安装 Blender，或设置 BLENDER_EXE 为其可执行文件的完整路径。')

def child_environment():
    env = os.environ.copy()
    # Keep Conda's Python overrides out of the project venv and Blender.
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    env['PYTHONIOENCODING'] = 'utf-8'
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    return env

def stop_owned_process(process):
    """Windows venv python.exe delegates to a child: stop this owned tree."""
    if process is None or process.poll() is not None:
        return
    if os.name == 'nt':
        subprocess.run(['taskkill', '/PID', str(process.pid), '/T', '/F'],
                       capture_output=True, creationflags=CREATE_NO_WINDOW)
    else:
        process.terminate()
    try:
        process.wait(timeout=8)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=8)
