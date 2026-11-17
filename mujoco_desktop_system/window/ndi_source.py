"""Non-blocking NDI Aurora acquisition with the original hardware timestamps.

The serial driver runs in a child process; UI readers use the latest complete
frame. No device connection is opened when this module is imported.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np


@dataclass(frozen=True)
class EmToolPose:
    port_handle: int
    tracker_timestamp_s: float
    frame_number: int
    transform: np.ndarray
    quality: float
    valid: bool


@dataclass(frozen=True)
class EmFrame:
    sequence: int
    host_ns: int
    tools: tuple[EmToolPose, ...]
    status: str = "ok"


def _scalar(values: Any, index: int, default: float = math.nan) -> float:
    try:
        value = values[index]
        array = np.asarray(value, dtype=float).reshape(-1)
        return float(array[0]) if array.size else float(default)
    except Exception:
        return float(default)


def _integer(values: Any, index: int, default: int = -1) -> int:
    value = _scalar(values, index, float(default))
    return int(value) if np.isfinite(value) else int(default)


def _put_latest(target_queue, value) -> None:
    """Publish without ever blocking the hardware acquisition loop."""

    try:
        target_queue.put_nowait(value)
        return
    except queue.Full:
        pass
    try:
        target_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        target_queue.put_nowait(value)
    except queue.Full:
        pass


def _ndi_process_main(settings: dict[str, Any], frame_queue, status_queue, stop_event) -> None:
    """Own the serial driver in a child process so it cannot stall camera/UI threads."""

    tracker = None
    failed = False
    try:
        from sksurgerynditracker.nditracker import NDITracker

        tracker = NDITracker(settings)
        tracker.start_tracking()
        _put_latest(status_queue, ("tracking", ""))
        sequence = 0
        while not stop_event.is_set():
            handles, timestamps, frame_numbers, tracking, quality = tracker.get_frame()
            host_ns = time.perf_counter_ns()
            tools: list[EmToolPose] = []
            for index, handle in enumerate(handles or []):
                try:
                    matrix = np.asarray(tracking[index], dtype=float)
                except Exception:
                    matrix = np.full((4, 4), np.nan, dtype=float)
                valid = matrix.shape == (4, 4) and bool(np.isfinite(matrix).all())
                if matrix.shape != (4, 4):
                    matrix = np.full((4, 4), np.nan, dtype=float)
                else:
                    matrix = matrix.copy()
                tools.append(
                    EmToolPose(
                        port_handle=int(handle),
                        tracker_timestamp_s=_scalar(timestamps, index),
                        frame_number=_integer(frame_numbers, index),
                        transform=matrix,
                        quality=_scalar(quality, index),
                        valid=valid,
                    )
                )
            sequence += 1
            _put_latest(frame_queue, EmFrame(sequence, host_ns, tuple(tools)))
    except Exception as exc:
        failed = True
        _put_latest(status_queue, ("error", str(exc)))
    finally:
        if tracker is not None:
            try:
                tracker.stop_tracking()
            except Exception:
                pass
            try:
                tracker.close()
            except Exception:
                pass
        if not failed:
            _put_latest(status_queue, ("disconnected", ""))


class NdiEmSource:
    """Non-blocking owner of an NDI Aurora child process."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._receiver_stop = threading.Event()
        self._receiver_thread: threading.Thread | None = None
        self._process = None
        self._process_stop = None
        self._frame_queue = None
        self._status_queue = None
        self._closing = False
        self._latest: EmFrame | None = None
        self._state = "disconnected"
        self._error: str | None = None
        self._sequence = 0
        self._frame_times_ns: list[int] = []
        self.serial_port = str(config.get("serial_port", ""))
        self.rom_files = [str(item) for item in config.get("rom_files", [])]
        self.baud_rate = int(config.get("baud_rate", 9600))

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def error(self) -> str | None:
        with self._lock:
            return self._error

    @property
    def connected(self) -> bool:
        return self.state == "tracking"

    @property
    def active(self) -> bool:
        return self.state in {"connecting", "tracking"}

    def connect(
        self,
        serial_port: str | None = None,
        rom_files: Iterable[str | Path] | None = None,
        baud_rate: int | None = None,
    ) -> None:
        if self.active:
            return
        port = str(serial_port or self.serial_port).strip()
        if not port:
            raise ValueError("请选择NDI串口")
        raw_roms = list(rom_files) if rom_files is not None else list(self.rom_files)
        resolved_roms = [str(Path(item).expanduser().resolve()) for item in raw_roms if str(item).strip()]
        missing = [path for path in resolved_roms if not Path(path).is_file()]
        if not resolved_roms:
            raise ValueError("请选择至少一个NDI工具ROM文件")
        if missing:
            raise FileNotFoundError(f"NDI ROM文件不存在: {missing[0]}")
        self.serial_port = port
        self.rom_files = resolved_roms
        self.baud_rate = int(baud_rate or self.baud_rate)
        self.config.update(
            serial_port=self.serial_port,
            rom_files=list(self.rom_files),
            baud_rate=self.baud_rate,
        )
        self._receiver_stop.clear()
        self._closing = False
        with self._lock:
            self._state = "connecting"
            self._error = None
            self._latest = None
            self._sequence = 0
            self._frame_times_ns = []
        settings = {
            "tracker type": "aurora",
            "serial port": self.serial_port,
            "baud rate": self.baud_rate,
            "tool ports": None,
            "romfiles": list(self.rom_files),
        }
        context = mp.get_context("spawn")
        self._frame_queue = context.Queue(maxsize=4)
        self._status_queue = context.Queue(maxsize=8)
        self._process_stop = context.Event()
        self._process = context.Process(
            target=_ndi_process_main,
            args=(settings, self._frame_queue, self._status_queue, self._process_stop),
            name="ndi-aurora-process",
            daemon=True,
        )
        self._receiver_thread = threading.Thread(
            target=self._receive, name="ndi-aurora-receiver", daemon=True
        )
        self._receiver_thread.start()
        try:
            self._process.start()
        except Exception:
            self._receiver_stop.set()
            self._receiver_thread.join(timeout=1.0)
            self._receiver_thread = None
            raise

    def _receive(self) -> None:
        while not self._receiver_stop.is_set():
            received = False
            if self._status_queue is not None:
                while True:
                    try:
                        state, error = self._status_queue.get_nowait()
                    except queue.Empty:
                        break
                    received = True
                    with self._lock:
                        self._state = str(state)
                        self._error = str(error) if error else None
            if self._frame_queue is not None:
                newest = None
                while True:
                    try:
                        newest = self._frame_queue.get_nowait()
                    except queue.Empty:
                        break
                if newest is not None:
                    received = True
                    with self._lock:
                        self._latest = newest
                        self._sequence = int(newest.sequence)
                        self._frame_times_ns.append(int(newest.host_ns))
                        if len(self._frame_times_ns) > 240:
                            del self._frame_times_ns[:-240]
            process = self._process
            if (
                process is not None and process.pid is not None and not process.is_alive()
                and not self._closing
            ):
                with self._lock:
                    if self._state not in {"error", "disconnected"}:
                        self._state = "error"
                        self._error = f"NDI采集进程异常退出（exit code {process.exitcode}）"
                return
            if not received:
                self._receiver_stop.wait(0.005)

    def latest(self) -> EmFrame | None:
        with self._lock:
            return self._latest

    def device_rate_hz(self) -> float:
        with self._lock:
            times = tuple(self._frame_times_ns)
        if len(times) < 2 or times[-1] <= times[0]:
            return 0.0
        return (len(times) - 1) * 1e9 / (times[-1] - times[0])

    def wait_until_ready(self, timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            if self.state == "tracking":
                return True
            if self.state == "error":
                return False
            time.sleep(0.02)
        return self.state == "tracking"

    def close(self) -> None:
        self._closing = True
        if self._process_stop is not None:
            self._process_stop.set()
        process = self._process
        if process is not None:
            process.join(timeout=3.0)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
            process.close()
        self._receiver_stop.set()
        if self._receiver_thread is not None:
            self._receiver_thread.join(timeout=1.0)
        self._receiver_thread = None
        for output_queue in (self._frame_queue, self._status_queue):
            if output_queue is not None:
                try:
                    output_queue.close()
                    output_queue.join_thread()
                except Exception:
                    pass
        self._frame_queue = None
        self._status_queue = None
        self._process_stop = None
        self._process = None
        with self._lock:
            self._state = "disconnected"
            self._error = None
        self._closing = False
