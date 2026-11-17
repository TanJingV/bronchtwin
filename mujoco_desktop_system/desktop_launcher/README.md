# Windows launcher

BronchTwin defaults to Blender display with a single V1 physics worker. Use root `launch.py --classic` for the original V1 model/display. The rebuilt executable is `BronchTwin.exe`; the main Chinese usage guide is the root README.

The EXE, `launch.py`, package entry and navigation CLI all select the bundled engine through `bootstrap.py`. No path to the original project is required.

The EXE finds Python in this order: `--python`, `BRONCHOSCOPE_PYTHON`, local `.venv-mujoco4`, active `Bronchoscope` environment, registered `Bronchoscope` environments, another active Conda environment, then `PATH`. Automatic discovery skips interpreters that fail a Windows x64 Python 3.12 check. An explicitly selected incompatible interpreter reports an error. The selected environment must also have the release dependencies installed. Run root `setup.ps1` for a local environment.

`--check` verifies the engine, model and required imports without connecting hardware. The EXE writes diagnostics under root `data/logs/desktop_launcher/` at runtime. Python entry additionally accepts `--training` to open the learning control center.

Rebuild the EXE with `powershell -ExecutionPolicy Bypass -File mujoco_desktop_system/desktop_launcher/build.ps1`. `Launcher.cs` implements the splash, runtime selection and process lifecycle; `app.ico` and `launcher.manifest` are build inputs. `make_icon.py` regenerates the optional icon asset.
