# -----------------------
# cube_tracker.py
# Watches the cube on a background thread while the rover drives.
#
# The mover (approach.py) hands the tracker a `check` function and starts driving. The tracker
# runs YOLO on every new camera frame and calls check(observation). As soon as check returns an
# event name (e.g. "off_center", "low", "lost") the tracker stops watching and hands that event
# to the mover, which is waiting in wait_event(). The mover then stops the rover and reacts.
#
#   tracker = CubeTracker(camera, detect)
#   tracker.watch(check)            # start watching
#   event = tracker.wait_event(1.0) # None = nothing happened in that second
#   tracker.pause()                 # stop watching, safe to use the detector from this thread
#   tracker.close()
#
# Make ONE tracker and keep it for the whole run (approach.get_tracker does). The first YOLO call
# on a new thread is slow (2.4 s seen on the Jetson: CUDA/cuDNN set themselves up per thread),
# so the thread warms the model up once when it starts, before anyone can watch with it.
# -----------------------
import queue
import threading
import time

# a cube missing from this many frames in a row counts as lost. One missed frame is usually
# motion blur or YOLO flickering, not the cube actually being gone
LOST_FRAMES = 3
# how long to wait for a camera frame before trying again (a dead camera raises in get_frame)
FRAME_WAIT_SECONDS = 1.0


class Observation:
    """What the tracker saw in one frame."""

    def __init__(self, detection, width, height, misses, taken):
        self.detection = detection      # approach.get_detection() result, None = no cube
        self.width = width
        self.height = height
        self.misses = misses            # frames in a row without the cube (0 when seen)
        self.taken = taken              # time.time() the frame was asked for

    @property
    def center(self):
        x1, y1, x2, y2 = self.detection["bbox"]
        return (x1 + x2) / 2, (y1 + y2) / 2


class CubeTracker:
    def __init__(self, camera, detect, lost_frames=LOST_FRAMES):
        """detect(frame) -> detection dict or None. Only called on the tracker thread while watching."""
        self.camera = camera
        self.detect = detect
        self.lost_frames = lost_frames
        self.latest = None              # newest Observation, also while paused (last one seen)
        self.last_seen = None           # newest Observation that had the cube
        self.error = None               # exception that killed the thread, re-raised by wait_event
        self.frames = 0                 # frames processed since watch(), for the timing printout
        self.last_update = 0.0          # time.time() the newest observation finished
        self.ready = threading.Event()  # set once the warm-up detection on this thread is done

        self._check = None
        self._misses = 0
        self._events = queue.Queue()
        self._active = threading.Event()
        self._closed = False
        # held while one frame is being processed, pause() waits on it so the detector is
        # never used by two threads at once
        self._busy = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="cube-tracker", daemon=True)
        self._thread.start()

    # ---- used by the mover ----
    def watch(self, check):
        """Start watching. check(Observation) returns an event name, or None to keep going."""
        self.pause()
        self._check = check
        self._events = queue.Queue()
        self.frames = 0
        self._misses = 0
        self._watch_started = time.time()
        self._active.set()

    def wait_event(self, timeout):
        """The event that stopped the watching, or None if nothing happened within timeout."""
        try:
            event = self._events.get(timeout=timeout)
        except queue.Empty:
            event = None
        if self.error is not None:
            raise RuntimeError(f"cube tracker crashed: {self.error!r}") from self.error
        return event

    def pause(self):
        """Stop watching. When this returns no frame is in the middle of being processed."""
        self._active.clear()
        with self._busy:
            pass

    def fps(self):
        seconds = time.time() - getattr(self, "_watch_started", time.time())
        return self.frames / seconds if seconds > 0 else 0.0

    def close(self):
        self._closed = True
        self.pause()
        self._active.set()  # wake the thread so it sees _closed
        self._thread.join(timeout=2.0)

    # ---- the thread ----
    def wait_ready(self, timeout):
        """True once the tracker thread has done its warm-up detection."""
        return self.ready.wait(timeout)

    def _run(self):
        try:
            # warm-up: the first detection on this thread is slow, do it now, standing still
            started = time.time()
            with self._busy:
                self.detect(self.camera.get_frame(timeout=FRAME_WAIT_SECONDS * 5))
            print(f"[tracker] warmed up in {time.time() - started:.1f} s")
            self.ready.set()
            while not self._closed:
                if not self._active.wait(timeout=0.2):
                    continue
                with self._busy:
                    if self._closed or not self._active.is_set():
                        continue
                    # a frame whose read started after now: never one from before the last stop
                    taken = time.time()
                    try:
                        frame = self.camera.get_frame(after=taken, timeout=FRAME_WAIT_SECONDS)
                    except RuntimeError as e:
                        if "Timed out" in str(e):
                            continue
                        raise
                    detection = self.detect(frame)
                    self._misses = 0 if detection is not None else self._misses + 1
                    height, width = frame.shape[:2]
                    obs = Observation(detection, width, height, self._misses, taken)
                    self.latest = obs
                    if detection is not None:
                        self.last_seen = obs
                    self.frames += 1
                    self.last_update = time.time()
                    if not self._active.is_set():
                        continue  # paused while this frame was being processed: no events
                    event = self._check(obs)
                    if event is not None:
                        # one event per watch(): the mover reacts, then watches again
                        self._active.clear()
                        self._events.put(event)
        except Exception as e:  # surfaced to the mover by wait_event
            self.error = e
            self.ready.set()  # don't leave anyone waiting for a thread that died
            self._active.clear()
            self._events.put("error")
