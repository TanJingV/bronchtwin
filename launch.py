"""Start the BronchTwin workbench with its platform-specific Python 3.12 runtime."""
import sys

sys.dont_write_bytecode = True
from mujoco_desktop_system.desktop_launcher.bootstrap import main

if __name__ == '__main__':
    raise SystemExit(main())
