"""Nonblocking JSONL writer; dropped records are always counted explicitly."""
import json
from pathlib import Path
import queue
import threading


class AsyncRecorder:
    def __init__(self, path, capacity=2048):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.queue = queue.Queue(maxsize=capacity)
        self.dropped = 0
        self.error = None
        self.thread = threading.Thread(target=self._write, name="simulation-recording", daemon=True)
        self.thread.start()

    def submit(self, record):
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1

    def _write(self):
        try:
            # Unique run directories are required: never silently truncate a recording.
            with self.path.open("x", encoding="utf8") as stream:
                while True:
                    item = self.queue.get()
                    if item is None:
                        stream.write(json.dumps({"kind": "recording_closed", "dropped": self.dropped}) + "\n")
                        break
                    stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
        except Exception as exc:
            self.error = repr(exc)

    def close(self):
        if self.thread.is_alive():
            self.queue.put(None, timeout=2.)
            self.thread.join(timeout=5.)
