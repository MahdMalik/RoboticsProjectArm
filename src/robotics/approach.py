import time

from arduino_comm import ArduinoComm, BAUD_RATE, PORT
import scanning
import align_robot
from camera.camera import Camera
from cube_tracker import CubeTracker

# -------------
# CONFIGURATION
# -------------
# one shared YOLO model, see align_robot
detector = scanning.detector
# how many times one approach may stop to re-center before giving up
MAX_REALIGNS = 8

# ---- continuous approach (drive while watching the cube, see cube_tracker.py) ----
# The rover drives forward nonstop while a background thread runs YOLO on every frame. It
# stops the moment the cube's position in the image says so:
#   drifts left/right   -> stop, turn to re-center (align_robot), drive on
#   reaches LOW_Y       -> stop, tilt the wrist down a step (the cube moves back up), drive on
#   wrist all the way down -> final positioning: short fixed moves forward/back until the cube
#                          sits in the middle of the image (FINAL_Y_MIN..FINAL_Y_MAX), done
#   lost                -> stop, look further down / back up (it most likely went under the camera)
# box center height, as a fraction of the image height (0 = top), where the cube counts as "low"
# Same line while driving and standing still: a different line would make it stop, decide to
# drive, and stop again right away, over and over. (It coasts ~1-2 cm past it after the stop:
# YOLO + serial + braking take ~0.1-0.2 s, the next look-down step takes care of that.)
LOW_Y = 0.5
# with the wrist all the way down: box center below this = overran it, back up
# ---- final positioning (wrist all the way down, right before the grasp) ----
# The grasp model learned from demos where the cube's box center sat around the middle of the
# image (median 52% down, 52% across, grasp_data/grasps.csv), so it ends there: inside
# FINAL_Y_MIN..FINAL_Y_MAX, nudged with short fixed moves instead of the continuous drive.
# (The continuous drive coasts past where it was told to stop by 10-25% of the image height,
# fine while the wrist can still tilt to make up for it, too much for the last bit.)
# Tuned on the robot: 60% was clearly too close (4 misses in a row), 54% still a bit too close
# and the arm does worse there. The live grasps that DID work had the cube at a median of 41%
# (grasp_data/inference_results.csv). Each 2 cm backup moves the cube ~8% up the image.
FINAL_Y_MIN = 0.30
FINAL_Y_MAX = 0.45
# above this the cube is still far: continuous drive, stopping early enough that the coast
# lands it around FINAL_Y_MIN instead of past the middle
FINAL_DRIVE_STOP_Y = 0.15
# the return target (class_id 1) ends closer: lower in the image. Each 2 cm forward moves it
# ~8% down. Raise both to stop closer still, lower them to stop farther away
RETURN_FINAL_Y_MIN = 0.45
RETURN_FINAL_Y_MAX = 0.60
RETURN_FINAL_DRIVE_STOP_Y = 0.30
FINE_STEP_CM = 2
MAX_FINE_STEPS = 10
BACKUP_CM = 3
MAX_BACKUPS = 4
# standing still, how far off center (% of width) the cube may be. Not the 4% scanning uses:
# the rover's smallest reliable turn (align_robot.MIN_ANGLE, 5 deg) moves the cube ~10% of the
# width, so 4% could never be hit and it just swung back and forth (seen on the robot)
APPROACH_CENTER_TOLERANCE_PERCENT = 8.0
# while driving, how far off center (% of width) before stopping to turn. Wider than the 4% used
# when standing still, so small wobble doesn't stop it every half second
DRIVE_CENTER_TOLERANCE_PERCENT = 8.0
# the Arduino stops a run-until-STOP move by itself after 5 s (safety). Resend the move this
# often while driving, the firmware treats it as a keep-alive
KEEPALIVE_SECONDS = 1.0
# longest one drive may last before stopping for a fresh look anyway (about 1 m on carpet)
MAX_DRIVE_SECONDS = 8.0
# overall cap on stop -> look -> act rounds, so a confused approach can't run forever
MAX_ROUNDS = 40
# never drive blind: no new tracker frame for this long while driving -> stop and look again.
# (The first run drove 2.6 s on a single 2.4 s YOLO call and ran over the cube.) At ~85 ms per
# frame this only trips when YOLO really stalls
MAX_BLIND_SECONDS = 0.4
# how often the driving loop checks for events / blindness
DRIVE_POLL_SECONDS = 0.05
# first startup of the tracker thread (warm-up detection), see cube_tracker.py
TRACKER_READY_SECONDS = 15.0

# -----------------
# HELPER FUNCTIONS
# -----------------
def get_detection(frame, class_id=0):
    detection = None
    detections = detector.detect(frame)
    if detections is None:
        return None

    if isinstance(detections, dict):
        if detections["class_id"] != class_id:
            return None

        detection = detections

    elif isinstance(detections, list):
        correct_detections = [
            item for item in detections
            if item["class_id"] == class_id
        ]

        if not correct_detections:
            return None

        detection = max(correct_detections, key=lambda d: d["confidence"])

    x1, y1, x2, y2 = detection["bbox"]
    return {
            "bbox": (x1, y1, x2, y2),
            "confidence": detection["confidence"],
            "class_id": detection["class_id"]
            }

def capture_detection(camera, class_id=0):
    # waits out the settle time after the last move, then takes a frame from after it
    frame = camera.get_fresh_frame()
    detection = get_detection(frame, class_id)
    return frame, detection

TARGET_ANGLE = 50
ANGLE_INCREMENT = 5
ANGLE_TOLERANCE = 2.5


def next_wrist_angle(current_angle, target=TARGET_ANGLE):
    """Next look-down angle, on a 5 degree grid (46.3 -> 50, not 51.3)."""
    step = (current_angle + ANGLE_TOLERANCE) // ANGLE_INCREMENT * ANGLE_INCREMENT + ANGLE_INCREMENT
    return min(step, target)


def look_down_to(angle):
    """Tilt the wrist to `angle`. Returns the angle to plan with: the one read back, but never
    counted as more than ANGLE_TOLERANCE short of the command, so a wrist that sags a few degrees
    under load still counts as having reached the last step (no endless re-tilting)."""
    scanning.move_smooth({"wrist_flex": angle})
    return max(scanning.read_positions()["wrist_flex"], angle - ANGLE_TOLERANCE)


def box_center(detection):
    x1, y1, x2, y2 = detection["bbox"]
    return (x1 + x2) / 2, (y1 + y2) / 2


def wrist_all_the_way_down(angle, target=TARGET_ANGLE):
    """target: the lowest the wrist goes for this object (run_algorithm's target_angle)."""
    return angle >= target - ANGLE_TOLERANCE


# event names from drive_watching
LOST = "lost"
OFF_CENTER = "off_center"
LOW = "low"
TIMEOUT = "timeout"
BLIND = "blind"  # the tracker stopped delivering frames, never drive without them

# one tracker (and one thread) for the whole run, so its slow warm-up happens only once
_tracker = None
# class the tracker looks for, set by run_algorithm (0 = cube, 1 = the return target)
_watch_class_id = 0


def get_tracker(camera):
    """The shared CubeTracker, started (and warmed up) on first use."""
    global _tracker
    if _tracker is None or _tracker.camera is not camera or _tracker.error is not None:
        close_tracker()
        # looks for whichever object the running approach is after (_watch_class_id)
        _tracker = CubeTracker(camera, lambda frame: get_detection(frame, _watch_class_id))
    if not _tracker.wait_ready(TRACKER_READY_SECONDS):
        raise RuntimeError("cube tracker didn't warm up in time")
    if _tracker.error is not None:
        raise RuntimeError(f"cube tracker crashed: {_tracker.error!r}") from _tracker.error
    return _tracker


def close_tracker():
    """Stop the tracker thread. Call before releasing the camera (controller.py does)."""
    global _tracker
    if _tracker is not None:
        _tracker.close()
        _tracker = None


def drive_watching(comm, tracker, low_y=LOW_Y):
    """
    Drive forward until the tracker sees something worth stopping for. Returns the event.
    The rover is always stopped when this returns, also on an error.
    """
    def check(obs):
        if obs.detection is None:
            return LOST if obs.misses >= tracker.lost_frames else None
        cx, cy = obs.center
        if abs(cx - obs.width / 2) > obs.width * DRIVE_CENTER_TOLERANCE_PERCENT / 100:
            return OFF_CENTER
        if cy >= obs.height * low_y:
            return LOW
        return None

    tracker.watch(check)
    # wait for the tracker's first frame BEFORE moving: if it's slow, the rover waits, not drives
    first = None
    deadline = time.time() + MAX_BLIND_SECONDS * 5
    while first is None and tracker.frames == 0 and time.time() < deadline:
        first = tracker.wait_event(DRIVE_POLL_SECONDS)
    if first is not None or tracker.frames == 0:
        tracker.pause()
        event = first if first is not None else BLIND
        print(f"Not driving: {event} before the first move")
        return event
    started = time.time()
    last_keepalive = started
    event = TIMEOUT
    try:
        comm.Forward(0)  # 0 = run until Stop
        while True:
            got = tracker.wait_event(DRIVE_POLL_SECONDS)
            now = time.time()
            if got is not None:
                event = got
                break
            if now - tracker.last_update > MAX_BLIND_SECONDS:
                event = BLIND
                break
            if now - started > MAX_DRIVE_SECONDS:
                break
            if now - last_keepalive >= KEEPALIVE_SECONDS:
                comm.Forward(0)  # keep-alive
                last_keepalive = now
    finally:
        comm.Stop()
        seconds = time.time() - started
        tracker.pause()
    print(f"Drove {seconds:.1f} s, stopped: {event} "
          f"(tracker {tracker.frames} frames, {tracker.fps():.1f} fps)")
    return event


# --------------------
# MAIN ALGORITHM
# --------------------
def run_algorithm(camera, comm=None, class_id = 0):
    """
    Drive toward the object while watching it, looking down and re-centering as it gets closer.
    Every decision is made standing still on a fresh frame; the driving in between is continuous
    and stops as soon as the cube's position in the image calls for it (drive_watching).
    Pass an open ArduinoComm to reuse it, opening a new one reboots the Arduino (about 3 s).
    """
    if class_id == 1:
        target_angle = 30
        final_y_min, final_y_max, final_drive_stop_y = \
            RETURN_FINAL_Y_MIN, RETURN_FINAL_Y_MAX, RETURN_FINAL_DRIVE_STOP_Y
    else:
        target_angle = TARGET_ANGLE
        final_y_min, final_y_max, final_drive_stop_y = FINAL_Y_MIN, FINAL_Y_MAX, FINAL_DRIVE_STOP_Y
    in_range = False
    realigns = 0
    backups = 0
    fine_steps = 0
    # right after a re-align, trust it for one frame, otherwise an alignment that settled
    # for "close enough" after oscillating would just be retried over and over
    just_realigned = False
    own_comm = comm is None
    if own_comm:
        comm = ArduinoComm(BAUD_RATE, PORT)
    global _watch_class_id
    _watch_class_id = class_id
    tracker = get_tracker(camera)
    try:
        if own_comm:
            if not comm.Handshake():
                print("Error: Arduino did not respond to handshake.")
                return False
            print("handshake accepted")
        current_angle = scanning.read_positions()["wrist_flex"]
        # where the cube was the last time it was seen, standing still or while driving
        last_seen_y = None

        for round_number in range(1, MAX_ROUNDS + 1):
            # -----------------------------------------
            # 1. LOOK (standing still, fresh frame)
            # -----------------------------------------
            frame, detection = capture_detection(camera, class_id)
            height, width = frame.shape[:2]
            if detection is not None:
                last_seen_y = box_center(detection)[1] / height

            # -----------------------------------------
            # 2. LOST: look further down, or back up
            # -----------------------------------------
            if detection is None:
                if not wrist_all_the_way_down(current_angle, target_angle):
                    print("Object not visible. Looking further down.")
                    current_angle = look_down_to(next_wrist_angle(current_angle, target_angle))
                    continue
                # wrist already down: if it was last seen low it went under the camera
                if last_seen_y is not None and last_seen_y >= LOW_Y and backups < MAX_BACKUPS:
                    backups += 1
                    print(f"Object lost below the image, backing up {BACKUP_CM} cm "
                          f"({backups}/{MAX_BACKUPS})")
                    comm.Backward(BACKUP_CM)
                    continue
                print("Unable to obtain a suitable detection at maximum wrist angle.")
                break

            # -----------------------------------------
            # 3. RE-ALIGN IF THE OBJECT IS OFF CENTER
            # -----------------------------------------
            # runs before every "in range" exit below, so the approach finishes on a centered
            # frame, unless the last re-align settled for "close enough" after oscillating
            image_center = width / 2
            if just_realigned:
                just_realigned = False
            elif not scanning.is_centered(detection["bbox"], image_center,
                                          APPROACH_CENTER_TOLERANCE_PERCENT):
                realigns += 1
                if realigns > MAX_REALIGNS:
                    print(f"Object still off center after {MAX_REALIGNS} re-alignments.")
                    break
                error_px = box_center(detection)[0] - image_center
                turn = align_robot.pixel_offset_to_degrees(error_px, width)
                print(f"Object off center by {error_px:.1f}px, re-aligning "
                      f"({turn:+.1f} deg, attempt {realigns}/{MAX_REALIGNS})")

                if not align_robot.run_algorithm(camera, turn, comm, class_id, tolerance_percent=APPROACH_CENTER_TOLERANCE_PERCENT):
                    print("Re-alignment failed.")
                    break
                just_realigned = True
                continue

            # -----------------------------------------
            # 4. LOW IN THE IMAGE: look down, or done
            # -----------------------------------------
            cy = box_center(detection)[1] / height
            print(f"Wrist {current_angle:.1f} deg, box center at {100 * cy:.0f}% of the image height")
            if not wrist_all_the_way_down(current_angle, target_angle):
                if cy >= LOW_Y:
                    print("Object is low in the image. Looking further down.")
                    current_angle = look_down_to(next_wrist_angle(current_angle, target_angle))
                    continue
                drive_stop_y = LOW_Y
            else:
                # -------------------------------------
                # 4b. FINAL POSITIONING: cube in the middle of the image
                # -------------------------------------
                if final_y_min <= cy <= final_y_max:
                    print("Object is within Range, centered for the grasp!")
                    in_range = True
                    break
                if fine_steps >= MAX_FINE_STEPS:
                    # close enough to try: the grasp model still gets the real box position
                    print(f"Couldn't get the cube into {100 * final_y_min:.0f}-{100 * final_y_max:.0f}% "
                          f"in {MAX_FINE_STEPS} small moves, grasping from here.")
                    in_range = True
                    break
                if cy > final_y_max:
                    fine_steps += 1
                    print(f"Too close, backing up {FINE_STEP_CM} cm ({fine_steps}/{MAX_FINE_STEPS})")
                    comm.Backward(FINE_STEP_CM)
                    continue
                if cy >= final_drive_stop_y:
                    fine_steps += 1
                    print(f"Almost there, forward {FINE_STEP_CM} cm ({fine_steps}/{MAX_FINE_STEPS})")
                    comm.Forward(FINE_STEP_CM)
                    continue
                drive_stop_y = final_drive_stop_y

            # -----------------------------------------
            # 5. DRIVE, watching the cube the whole way
            # -----------------------------------------
            event = drive_watching(comm, tracker, drive_stop_y)
            if tracker.last_seen is not None:
                last_seen_y = tracker.last_seen.center[1] / tracker.last_seen.height
            # whatever stopped it, the next round looks again standing still and decides
        else:
            print(f"Approach gave up after {MAX_ROUNDS} rounds.")

        print("Approach algorithm finished.")
    finally:
        tracker.pause()
        comm.Stop()
        if own_comm:
            comm.Cleanup()
    return in_range
