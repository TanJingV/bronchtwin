"""Run with Windows x64 Python 3.12; see setup.ps1 for a new installation."""
import sys

sys.dont_write_bytecode = True
from mujoco_desktop_system.desktop_launcher.bootstrap import main

if __name__ == '__main__':
    raise SystemExit(main())
