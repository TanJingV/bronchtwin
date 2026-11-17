"""Keep NDI reception outside the SDK/rendering process's Python GIL.

The shared sample retains the acquisition host timestamp, so a stopped sensor
or collector still expires at the same 150 ms threshold. Parent reads have a
bounded lock timeout and fail closed; there is no replay/heartbeat timestamp.
"""
import multiprocessing as mp
import time
from types import SimpleNamespace
import numpy as np


def _collect(config, values, lock, stop, ready, errors):
    from ndi_source import NdiEmSource
    source = NdiEmSource(config)
    try:
        source.connect()
        if not source.wait_until_ready(25):
            raise RuntimeError(source.error or 'NDI initialization timeout')
        previous = None
        while not stop.is_set():
            frame = source.latest()
            if frame is not None and frame.sequence != previous:
                packed = np.zeros(36)
                packed[0:2] = [frame.host_ns, frame.sequence]
                for tool in frame.tools:
                    port = str(tool.port_handle)
                    if port in ('10', '11'):
                        index = int(port)-10
                        packed[2+index] = bool(tool.valid)
                        packed[4+16*index:20+16*index] = np.asarray(tool.transform).ravel()
                if lock.acquire(timeout=.01):
                    try:
                        np.frombuffer(values, dtype=np.float64)[:] = packed
                    finally:
                        lock.release()
                    previous = frame.sequence
                    ready.set()
            stop.wait(.003)
    except Exception as exc:
        errors.put(str(exc))
        ready.set()
    finally:
        source.close()


class SharedNdiSource:
    def __init__(self, config):
        context = mp.get_context('spawn')
        self.values = context.RawArray('d', 36)
        self.lock = context.Lock()
        self.stop = context.Event()
        self.ready = context.Event()
        self.errors = context.Queue()
        self.process = context.Process(target=_collect, args=(config, self.values, self.lock, self.stop, self.ready, self.errors))
        self.error = None

    def connect(self):
        self.process.start()

    def wait_until_ready(self, timeout):
        if not self.ready.wait(timeout):
            self.error = 'Independent NDI collector initialization timeout'
            return False
        try:
            self.error = self.errors.get_nowait()
            return False
        except Exception:
            return self.latest() is not None

    def latest(self):
        if not self.lock.acquire(timeout=.005):
            return None
        try:
            packed = np.frombuffer(self.values, dtype=np.float64).copy()
        finally:
            self.lock.release()
        if packed[0] <= 0:
            return None
        return SimpleNamespace(host_ns=int(packed[0]), sequence=int(packed[1]), tools=[
            SimpleNamespace(port_handle=10+index, valid=bool(packed[2+index]),
                            transform=packed[4+16*index:20+16*index].reshape(4, 4)) for index in range(2)])

    def close(self):
        self.stop.set()
        if self.process.pid is not None:
            self.process.join(timeout=5)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=2)
