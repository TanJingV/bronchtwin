"""Use the bundled release engine for both qualified and legacy CLI modules."""
from pathlib import Path
import sys

_root = Path(__file__).resolve().parents[2]
for _path in (_root / 'mujoco_desktop_system', _root):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
import mujoco_desktop_system  # configure the release before importing native modules

from .bronchoscope_nav_env import BronchoscopeNavEnv

del _root, _path
