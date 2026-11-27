"""Identify the loaded engine binary; version strings cannot identify a patch."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys

import mujoco

OFFICIAL_FIX = "9ae9bad0100d586646ab69b7aef9050e63e2f878"


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def engine_identity():
    package = Path(mujoco.__file__).resolve().parent
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        kernel.GetModuleHandleW.restype = ctypes.c_void_p
        kernel.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        kernel.GetModuleFileNameW.restype = ctypes.c_uint
        handle = kernel.GetModuleHandleW("mujoco.dll")
        buffer = ctypes.create_unicode_buffer(32768)
        if not handle or not kernel.GetModuleFileNameW(handle, buffer, len(buffer)):
            raise RuntimeError("Cannot identify the loaded MuJoCo DLL")
        binary = Path(buffer.value).resolve()
    elif sys.platform == 'linux':
        mapped = set()
        for line in Path('/proc/self/maps').read_text().splitlines():
            fields = line.split(maxsplit=5)
            if len(fields) == 6 and Path(fields[5]).name.startswith('libmujoco.so'):
                mapped.add(Path(fields[5]).resolve())
        if len(mapped) != 1:
            raise RuntimeError('Cannot uniquely identify the loaded MuJoCo shared library')
        binary = mapped.pop()
        if binary.parent != package:
            raise RuntimeError(f'MuJoCo loaded a shared library outside its package: {binary}')
    else:
        candidates = list(package.glob("libmujoco.so*")) + list(package.glob("libmujoco*.dylib"))
        if len(candidates) != 1:
            raise RuntimeError("Cannot uniquely identify MuJoCo shared library")
        binary = candidates[0].resolve()
    return {"version": mujoco.__version__, "python_package": str(package),
            "loaded_binary": str(binary), "binary_sha256": sha256(binary)}


def require_sparse_newton_fix(manifest_path):
    if manifest_path is None:
        raise ValueError("Sparse Newton requires a verified official-fix engine manifest")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    identity = engine_identity()
    fixed_source_build = manifest.get('patch_commit') == OFFICIAL_FIX
    official_401 = (manifest.get('distribution') == 'official_pypi_wheels'
                    and manifest.get('version') == identity['version'] == '4.0.1'
                    and all(manifest.get('packages', {}).get(name) == '4.0.1'
                            for name in ('mujoco', 'mujoco-core', 'mujoco-studio', 'mujoco-studio-wasm'))
                    and manifest.get('includes_sparse_newton_fix') is True)
    if not (fixed_source_build or official_401) or manifest.get("binary_sha256") != identity["binary_sha256"]:
        raise ValueError("Loaded MuJoCo DLL does not match the official sparse Cholesky fix manifest")
    return identity
