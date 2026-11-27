# Windows launcher

Double-click `BronchTwin.exe` or run `python launch.py` from the project root. After simulation mode is selected, the workbench and native Blender window open. Use `python launch.py --classic` for the original V1 model and display. See the root README for the Chinese usage guide.

The EXE, `launch.py`, package entry and navigation CLI all select the bundled engine through `bootstrap.py`. No path to the original project is required.

The EXE finds Python in this order: `--python`, `BRONCHOSCOPE_PYTHON`, local `.venv-mujoco4`, active `Bronchoscope` environment, registered `Bronchoscope` environments, another active Conda environment, then `PATH`. Automatic discovery skips interpreters that fail a Windows x64 Python 3.12 check. An explicitly selected incompatible interpreter reports an error. The selected environment must also have the release dependencies installed. Run root `setup.ps1` for a local environment.

`--check` verifies the engine, model and required imports without connecting hardware. The EXE writes launch diagnostics under `data/logs/desktop_launcher/`. Use `python launch.py --training` to open the learning control center.

Rebuild the EXE with `powershell -ExecutionPolicy Bypass -File mujoco_desktop_system/desktop_launcher/build.ps1`. `Launcher.cs` implements the splash, runtime selection and process lifecycle; `app.ico` and `launcher.manifest` are build inputs. `make_icon.py` regenerates the optional icon asset.
