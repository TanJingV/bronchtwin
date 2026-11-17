"""UI-independent client. Exposes messages and snapshots, never MjData."""
from collections import deque
import multiprocessing as mp
import queue
import time

from .protocol import Command, RuntimeConfig
from .worker import worker_main


class RuntimeClient:
    def __init__(self, config: RuntimeConfig, source="ui"):
        config.validate()
        self.config, self.source = config, source
        self.generation = self.sequence = 0
        self.pending_events = deque()
        self.latest_snapshot = None
        context = mp.get_context("spawn")
        self.commands = context.Queue(maxsize=256)
        self.snapshots = context.Queue(maxsize=2)
        self.events = context.Queue()
        self.process = context.Process(target=worker_main,
            args=(config, self.commands, self.events, self.snapshots), name="mujoco-physics")
        self._started = False
        self._closed = False

    def start(self, timeout=60.):
        if self._started:
            raise RuntimeError("A runtime client starts once")
        self._started = True
        self.process.start()
        event = self._receive(timeout)
        if event["kind"] != "ready":
            self.close()
            raise RuntimeError(event)
        return event

    def _receive(self, timeout=0.):
        try:
            event = self.events.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError("No simulation event before deadline")
        self.generation = max(self.generation, event.get("generation", self.generation))
        return event

    def send(self, kind, payload=None):
        if not self._started or self._closed:
            raise RuntimeError("Runtime is not open")
        self.sequence += 1
        command = Command(kind, self.source, self.sequence, self.generation, payload or {})
        self.commands.put(command, timeout=1.)
        return command.sequence

    def request(self, kind, payload=None, timeout=60.):
        sequence = self.send(kind, payload)
        deadline = time.monotonic()+timeout
        while True:
            event = self._receive(max(0., deadline-time.monotonic()))
            if event["kind"] == "ack" and event["source"] == self.source and event["sequence"] == sequence:
                return event
            if event["kind"] == "fatal":
                raise RuntimeError(event)
            self.pending_events.append(event)

    def try_send(self, kind, payload=None):
        """Nonblocking UI submission; queue saturation never stalls rendering."""
        if not self._started or self._closed:
            raise RuntimeError("Runtime is not open")
        sequence = self.sequence + 1
        try:
            self.commands.put_nowait(Command(kind, self.source, sequence, self.generation, payload or {}))
        except queue.Full:
            return None
        self.sequence = sequence
        return sequence

    def poll_events(self):
        result = list(self.pending_events)
        self.pending_events.clear()
        while True:
            try:
                result.append(self._receive())
            except (EOFError, TimeoutError):
                break
        return result

    def poll_snapshot(self):
        while True:
            try:
                value = self.snapshots.get_nowait()
            except queue.Empty:
                break
            # Ignore frames from a task invalidated by a newer acknowledged command.
            if value["generation"] >= self.generation:
                self.latest_snapshot = value
                self.generation = value["generation"]
        if self.latest_snapshot and self.latest_snapshot["generation"] < self.generation:
            return None
        return self.latest_snapshot

    def close(self, timeout=10.):
        if self._closed:
            return
        if self._started and self.process.is_alive():
            try:
                ack = self.request("shutdown", timeout=timeout)
                if not ack["accepted"]:
                    self.request("shutdown", timeout=timeout)
            except (TimeoutError, EOFError, BrokenPipeError):
                pass
            # Read reliable events while joining so the child cannot wait on a full pipe.
            deadline = time.monotonic()+timeout
            while self.process.is_alive() and time.monotonic() < deadline:
                self.poll_events()
                self.process.join(timeout=.02)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=5.)
                raise RuntimeError("Simulation did not close cleanly; process terminated")
        self._closed = True
        self.events.close()
        self.commands.close()
        self.commands.cancel_join_thread()
        self.snapshots.close()
        self.snapshots.cancel_join_thread()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.close()
