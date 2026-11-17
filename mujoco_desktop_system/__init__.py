"""Self-contained MuJoCo desktop system for the bronchoscope robot."""

from .desktop_launcher.bootstrap import configure_runtime as _configure_runtime

_configure_runtime()
del _configure_runtime

