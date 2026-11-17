"""Independent endoscope capture; it never replaces the simulation camera."""
import threading
import time

import cv2


class EndoscopeCamera(threading.Thread):
    def __init__(self,index):
        super().__init__(daemon=True)
        self.index = int(index)
        self.stop_event = threading.Event()
        self.latest = None
        self.error = None

    def run(self):
        capture = cv2.VideoCapture(self.index,cv2.CAP_DSHOW)
        try:
            if not capture.isOpened():
                raise RuntimeError('无法打开内窥镜相机')
            sequence = 0
            failures = 0
            while not self.stop_event.is_set():
                ok,image = capture.read()
                if not ok:
                    failures += 1
                    if failures>=5:
                        raise RuntimeError('内窥镜图像读取中断')
                    self.stop_event.wait(.03)
                    continue
                failures = 0
                sequence += 1
                self.latest = (sequence,time.monotonic(),image.copy())
        except Exception as exc:
            self.error = str(exc)
        finally:
            capture.release()

    def close(self):
        self.stop_event.set()
        if self.ident is not None:
            self.join(timeout=1.)
