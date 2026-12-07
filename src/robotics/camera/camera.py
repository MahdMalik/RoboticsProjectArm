import threading
import time

import cv2

# how long to let the robot stop wobbling after a move before trusting a frame
SETTLE_SECONDS = 0.15
# how long get_frame waits for a new enough frame before giving up
FRAME_TIMEOUT = 2.0
# reads in a row that can fail before the camera counts as dead
MAX_READ_FAILURES = 30


class Camera:
    """
    Reads the camera nonstop on a background thread and keeps only the newest frame,
    so frames never pile up in the driver queue while the robot is moving.

    Each frame is stamped with the time its read started. A read that starts after
    time t can only return a frame exposed after about t, because the thread keeps
    the driver queue empty.
    """

    def __init__(self, camera_id=0, first_frame_timeout=5.0):
        self.camera = cv2.VideoCapture(camera_id)

        if not self.camera.isOpened():
            raise RuntimeError("Could not open camera")

        # backup only, some drivers ignore it, the thread is the real fix
        self.camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cond = threading.Condition()
        self._frame = None
        self._frame_time = 0.0
        self._error = None
        self._running = True

        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

        # fail now, not in the middle of a run, if the camera gives nothing
        try:
            self.get_frame(timeout=first_frame_timeout)
        except RuntimeError:
            self.release()
            raise

    def _reader(self):
        failures = 0
        while self._running:
            started = time.time()
            success, frame = self.camera.read()
            with self._cond:
                if success:
                    self._frame = frame
                    self._frame_time = started
                    failures = 0
                    self._cond.notify_all()
                else:
                    failures += 1
                    if failures >= MAX_READ_FAILURES:
                        self._error = "Could not capture image"
                        self._cond.notify_all()
                        return
            if not success:
                time.sleep(0.01)

    def get_frame(self, after=None, timeout=FRAME_TIMEOUT):
        """
        Return a copy of the newest frame.
        after: a time.time() value, waits for a frame whose read started after it.
        """
        deadline = time.time() + timeout
        with self._cond:
            while True:
                if not self._running:
                    raise RuntimeError("Camera was released")
                if self._frame is not None and (after is None or self._frame_time > after):
                    return self._frame.copy()
                if self._error is not None:
                    raise RuntimeError(self._error)
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise RuntimeError("Timed out waiting for a camera frame")
                self._cond.wait(remaining)

    def get_fresh_frame(self, settle=SETTLE_SECONDS, timeout=FRAME_TIMEOUT):
        """Call right after a move finishes: waits out the settle time, then returns a frame from after it."""
        return self.get_frame(after=time.time() + settle, timeout=settle + timeout)

    def release(self):
        """Stop the reader thread and release the camera."""
        with self._cond:
            self._running = False
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
