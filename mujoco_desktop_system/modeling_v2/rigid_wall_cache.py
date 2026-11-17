"""Opt in to the isolated engine's exact rigid-wall geometry cache.

Unsupported/legacy engines retain their normal behavior. The engine owns cache
lifetimes and clears entries when mjData or mjModel is destroyed. No ctypes
struct layouts or private integration buffers are used.
"""
import ctypes
from functools import lru_cache
import os

from .engine_identity import engine_identity


@lru_cache(maxsize=1)
def _library():
    try:
        lib = ctypes.CDLL(engine_identity()['loaded_binary'])
        lib.mj_setRigidFlexCache.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.mj_setRigidFlexCache.restype = ctypes.c_int
        lib.mj_getRigidFlexCacheStats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
        lib.mj_getRigidFlexCacheStats.restype = ctypes.c_int
        lib.mju_threadpool.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.mju_threadpool.restype = None
        lib.mju_numThread.argtypes = [ctypes.c_void_p]
        lib.mju_numThread.restype = ctypes.c_int
        return lib
    except (AttributeError, OSError):
        return None


def available():
    return _library() is not None


def set_enabled(model, data, enabled=True):
    lib = _library()
    if lib is None:
        return False
    return bool(lib.mj_setRigidFlexCache(model._address, data._address, int(enabled)))


def enable_for_model(model, data):
    if os.environ.get('BRONCHOSCOPE_RIGID_WALL_CACHE', '1') == '0':
        return False
    enabled = set_enabled(model, data)
    if enabled:
        workers = max(0, min(7, int(os.environ.get('BRONCHOSCOPE_PHYSICS_WORKERS', '3'))))
        _library().mju_threadpool(data._address, workers)
    return enabled


def statistics(data):
    lib = _library()
    values = (ctypes.c_ulonglong*3)()
    if lib is None or not lib.mj_getRigidFlexCacheStats(data._address, values):
        return None
    return dict(hits=int(values[0]), misses=int(values[1]), captures=int(values[2]),
                threads=int(lib.mju_numThread(data._address)))


def release(model, data):
    lib = _library()
    if lib is not None:
        lib.mj_setRigidFlexCache(model._address, data._address, 0)
        lib.mju_threadpool(data._address, 0)
