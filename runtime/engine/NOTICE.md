# Bundled engine

This Windows x64 / CPython 3.12 runtime preserves the project's verified custom MuJoCo build. Its API reports **4.0.0**. It includes the upstream sparse Cholesky fix and the project's rigid-cache parallelization, exact rod solver, and fused BVH changes described in `manifest.json`. It is not an unmodified PyPI 4.0.1 installation.

The runtime DLL is identified by SHA-256 in `manifest.json`. Startup verifies that identity and the selected model before loading the application. Do not replace individual native modules with binaries from a different release.

The Studio and Filament components are from the official `mujoco-studio==4.0.0` CPython 3.12 Windows x64 wheel (SHA-256 `32f8337a1d10e43c833df4b05742e49ff220920481827d88fef94b72405bc1d2`). They complement, and do not replace, the custom physics DLL. Unused tests, examples, headers and system-identification tools are omitted.

MuJoCo and the included Studio components retain their Apache 2.0 notices. Their license and third-party attribution files are in `licenses/`. Other Python dependencies are installed separately by `setup.ps1` under their respective licenses.
