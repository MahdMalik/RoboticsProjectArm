# ------------------------
# scanning.py
# Author: Stephen Belcher
# ------------------------
import json
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode
from lerobot.motors.motors_bus import MotorCalibration
from camera.camera import Camera, SETTLE_SECONDS, FRAME_TIMEOUT
from vision.object_detection import ObjectDetector

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

PORT = "/dev/ttyACM0"
CALIBRATION_FILE = "include/robot-config.json"
CAMERA_INDEX = 0

# Scanning configuration
WRIST_SCANNING_POSITION = 25.0  # Alpha (degrees)
WRIST_SCANNING_POSITIONS = [5.0, 25.0, 49.0]  # Alpha (degrees)
RETURN_WRIST_POSITIONS = [5.0, 25.0, 35.0]  # Alpha (degrees); the last position is lower than the scanning position to avoid collisions with the object when returning to sender

PAN_INCREMENT = 15.0             # Degrees per scanning step
PAN_MIN_INCREMENT = 1.0
PAN_MIN = -75.0                 # Left scanning limit
PAN_MAX = 75.0                  # Right scanning limit

MOVE_DURATION = 0.3             # Seconds per movement
MOVE_STEPS = 20                 # Interpolation steps
POLL_DELAY = 0.0

TOLERANCE = 2.0
TIMEOUT = 3.0

# Peripherals
detector = ObjectDetector("src/robotics/models/weights.pt")

# Centering configuration
CENTER_TOLERANCE_PERCENT = 4.0 #% of frame width the box's center column may be from the image's center column, each side
MAX_CENTERING_STEPS = 15 #prevents endless loops
MAX_OSCILLATIONS = 5 #direction reversals allowed before settling for the closest position seen


def is_centered(bbox, image_center, tolerance_percent=CENTER_TOLERANCE_PERCENT):
    """True when the bounding box's center column is within tolerance_percent of the
    frame width from the image center column, so it works at any camera resolution."""
    x1, y1, x2, y2 = bbox
    center_x = (x1 + x2) / 2
    frame_width = image_center * 2
    tolerance_px = frame_width * tolerance_percent / 100
    return abs(center_x - image_center) <= tolerance_px


# ------------------------------------------------------------
# Motor configuration
# ------------------------------------------------------------

MOTORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

bus = FeetechMotorsBus(
    port=PORT,
    motors={
        "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
        "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
        "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
        "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
        "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
        "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
    },
)

# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------

def load_calibration(path):
    with open(path, "r") as f:
        data = json.load(f)
    return {
        name: MotorCalibration(
            id=v["id"],
            drive_mode=v["drive_mode"],
            homing_offset=v["homing_offset"],
            range_min=v["range_min"],
            range_max=v["range_max"],
        )
        for name, v in data.items()
    }

def read_positions():
    return {m: bus.read("Present_Position", m) for m in MOTORS}

def move_smooth(target, duration=MOVE_DURATION, steps=MOVE_STEPS):
    """
    Smoothly interpolate all joints from their current positions
    to the target positions.
    """

    starts = read_positions()

    for i in range(steps + 1):
        t = i / steps
        eased = t * t * (3 - 2 * t)

        for m in target:
            position = starts[m] + (target[m] - starts[m]) * eased
            bus.write("Goal_Position", m, position)

        time.sleep(duration / steps)

    # Wait for the motors to reach their targets
    start_time = time.perf_counter()

    while True:
        current = read_positions()

        reached = all(
            abs(current[m] - target[m]) <= TOLERANCE
            for m in target
        )

        if reached:
            return True

        if time.perf_counter() - start_time > TIMEOUT:
            print("WARNING: Movement timed out.")
            return False

        time.sleep(POLL_DELAY)
        

def get_detection(frame, class_id=0):

    """
    Run YOLO and return the detected bounding box and
    horizontal center.

    Expected detector output:
        {
            "bbox": (x1, y1, x2, y2),
            "confidence": ...,
            "class_id": ...
        }

    Returns None if no object is detected.
    """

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
            # the scanning printout uses it (main had it, the merge with return_to_sender lost it)
            "center_x": (x1 + x2) / 2,
            "confidence": detection["confidence"],
            "class_id": detection["class_id"]
            }

def capture_detection(camera, class_id=0):
    # only take a frame from after the settle time, so it matches the pan readings around it
    frame_after = time.time() + SETTLE_SECONDS

    pan_before = bus.read(
            "Present_Position",
            "shoulder_pan"
            )
    frame = camera.get_frame(after=frame_after, timeout=SETTLE_SECONDS + FRAME_TIMEOUT)
    pan_after = bus.read(
            "Present_Position",
            "shoulder_pan"
            )
    current_pan = (pan_before + pan_after) / 2
    detection = get_detection(frame, class_id)

    print(
    f"Captured image | "
    f"Pan before: {pan_before:.2f}° | "
    f"Pan after: {pan_after:.2f}°"
    )

    return frame, detection, current_pan



def opposite_direction(direction):
    return "LEFT" if direction == "RIGHT" else "RIGHT"



def direction_from_position(center_x, image_center):
    if center_x < image_center:
        return "LEFT"
    return "RIGHT"

# ------------------------------------------------------------
# Scanning algorithm
# ------------------------------------------------------------

def scanning(camera, class_id=0):
    
    print("\nStarting scanning algorithm...")

    direction = "RIGHT"
    increment = PAN_INCREMENT
    pan_hold = True
    vertical_direction = "DOWN"
    wrist_pos = 0

    current_pan = bus.read("Present_Position", "shoulder_pan")

    last_move_direction = direction
    last_move_vertical_direction = vertical_direction

    found = False

    # --------------------------------------------------------
    # 1. Move wrist to scanning configuration
    # --------------------------------------------------------

    print("Moving wrist to scanning position...")

    move_smooth({
        "wrist_flex": WRIST_SCANNING_POSITIONS[wrist_pos]
    })

    print("Wrist reached scanning position.")

    # --------------------------------------------------------
    # 2. Scanning loop
    # --------------------------------------------------------

    while not found:
        # Run YOLO
        frame, detection, current_pan = capture_detection(camera, class_id)

        if detection is not None:
            found = True
            print("\nOBJECT DETECTED!")
            print(f"Bounding box: {detection['bbox']}")
            print(f"Object center: {detection['center_x']:.1f}")
            print(f"Shoulder Pan: {current_pan}")
            image_center = frame.shape[1] / 2
            return detection, image_center, current_pan, last_move_direction, last_move_vertical_direction

        if pan_hold:
            # Index 0 is the highest wrist view and the final index is the
            # lowest. Do not wrap: an endpoint must be followed by a pan move.
            wrist_step = 1 if vertical_direction == "DOWN" else -1
            next_wrist_pos = wrist_pos + wrist_step
            if not 0 <= next_wrist_pos < len(WRIST_SCANNING_POSITIONS):
                raise RuntimeError("Invalid wrist scan state: attempted to move beyond a wrist endpoint.")
            if class_id == 0:
                next_wrist = WRIST_SCANNING_POSITIONS[next_wrist_pos]
            else:
                next_wrist = RETURN_WRIST_POSITIONS[next_wrist_pos]
            print(
                f"Moving wrist position to {next_wrist:.1f}° | "
                f"Direction: {vertical_direction}"
            )
            success = move_smooth({
                "wrist_flex": next_wrist
            })
            if not success:
                print("ERROR: Wrist failed to reach target.")
                continue

            wrist_pos = next_wrist_pos
            last_move_vertical_direction = vertical_direction

            # Finish this vertical brush at an endpoint, then pan exactly once.
            if wrist_pos == len(WRIST_SCANNING_POSITIONS) - 1:
                vertical_direction = "UP"
                pan_hold = False
            elif wrist_pos == 0:
                vertical_direction = "DOWN"
                pan_hold = False
        else:
            next_pan = (
                min(current_pan + increment, PAN_MAX)
                if direction == "RIGHT"
                else max(current_pan - increment, PAN_MIN)
            )
            print(
                f"Moving shoulder pan to {next_pan:.1f}° | "
                f"Direction: {direction}"
            )
            success = move_smooth({"shoulder_pan": next_pan})
            if not success:
                print("ERROR: Shoulder pan failed to reach target.")
                continue

            current_pan = next_pan
            last_move_direction = direction
            if current_pan >= PAN_MAX:
                direction = "LEFT"
            elif current_pan <= PAN_MIN:
                direction = "RIGHT"
            pan_hold = True

        print(
            f"Scanning | Pan: {current_pan:.1f}° | "
            f"Direction: {direction}"
        )

    return None, None, current_pan, direction, vertical_direction
# ------------------------------------------------------------
# CENTERING
# ------------------------------------------------------------

def settle_on_best_pan(oscillations, best_pan, current_pan):
    """
    Called when centering keeps overshooting: go back to the pan where the object was
    closest to center and treat it as centered, so the run moves on to the next step.
    """
    print(
        f"\nCentering reversed {oscillations} times without settling. "
        f"Using closest pan {best_pan:.2f}° and moving on."
    )
    if abs(best_pan - current_pan) > TOLERANCE:
        move_smooth({"shoulder_pan": best_pan})
    found = True
    centered = True
    return found, centered, best_pan


def centering(camera, detection, image_center,
              current_pan, previous_direction, class_id=0):

    print("\nStarting centering algorithm...")

    centered = False
    found = True

    increment = PAN_INCREMENT

    # Maximum consecutive missed detections
    MAX_LOST_STEPS = 5

    lost_steps = 0
    centering_steps = 0
    oscillations = 0

    # Use the ORIGINAL detection as the starting position
    x1, y1, x2, y2 = detection["bbox"]

    previous_center = (x1 + x2) / 2

    # closest the object has been to the image center, and the pan it happened at
    best_pan = current_pan
    best_error = abs(previous_center - image_center)

    while not centered:

        # ----------------------------------------------------
        # a. Retrieve current detection
        # ----------------------------------------------------

        if detection is not None:

            x1, y1, x2, y2 = detection["bbox"]

            current_center = (x1 + x2) / 2

            error = current_center - image_center

            print(
                f"Bounding box: [{x1:.1f}, {x2:.1f}] | "
                f"Image center: {image_center:.1f} | "
                f"Error: {error:.1f}px"
            )

            # Reset lost counter when object is detected
            lost_steps = 0

            if abs(error) < best_error:
                best_error = abs(error)
                best_pan = current_pan

            # ------------------------------------------------
            # b. Check if the box's center column is near the image center column
            # ------------------------------------------------

            if is_centered(detection["bbox"], image_center):

                centered = True

                print("\nOBJECT CENTERED!")

                return found, centered, current_pan

            # ------------------------------------------------
            # c. Check whether object crossed image center
            # ------------------------------------------------

            previous_error = previous_center - image_center

            crossed_center = previous_error * error < 0

            if crossed_center:

                previous_direction = opposite_direction(
                    previous_direction
                )

                increment = max(
                    increment / 2,
                    PAN_MIN_INCREMENT
                )

                oscillations += 1

                print(
                    f"Overshoot detected! "
                    f"New increment: {increment:.1f}° | "
                    f"Oscillation {oscillations}/{MAX_OSCILLATIONS}"
                )

                if oscillations >= MAX_OSCILLATIONS:
                    return settle_on_best_pan(oscillations, best_pan, current_pan)

            else:

                previous_direction = direction_from_position(
                    current_center,
                    image_center
                )

            previous_center = current_center

        # ----------------------------------------------------
        # d. Handle lost detection
        # ----------------------------------------------------

        else:

            lost_steps += 1

            print(
                f"Object not detected. "
                f"Lost attempt: {lost_steps}/{MAX_LOST_STEPS}"
            )

            if lost_steps >= MAX_LOST_STEPS:

                print("\nAssuming overshoot occurred!")

                previous_direction = opposite_direction(
                    previous_direction
                )

                increment = max(
                    increment / 2,
                    PAN_MIN_INCREMENT
                )

                lost_steps = 0
                oscillations += 1

                print(
                    f"Reversing direction. "
                    f"New increment: {increment:.1f}° | "
                    f"Oscillation {oscillations}/{MAX_OSCILLATIONS}"
                )

                if oscillations >= MAX_OSCILLATIONS:
                    return settle_on_best_pan(oscillations, best_pan, current_pan)

        # ----------------------------------------------------
        # e. Calculate next shoulder pan position
        # ----------------------------------------------------

        if previous_direction == "RIGHT":

            next_pan = min(
                current_pan + increment,
                PAN_MAX + 15 # a little bit of extra room
            )

        else:

            next_pan = max(
                current_pan - increment,
                PAN_MIN + 15 #gives it a little bit of room
            )

        # ----------------------------------------------------
        # f. Rotate shoulder pan
        # ----------------------------------------------------

        if next_pan == current_pan:

            print("Reached pan limit during centering.")

            found = False
            return found, centered, current_pan

        move_smooth({
            "shoulder_pan": next_pan
        })

        current_pan = next_pan

        # ----------------------------------------------------
        # g. Capture next detection
        # ----------------------------------------------------

        frame, detection, current_pan = capture_detection(camera, class_id)

        centering_steps += 1

        print(
            f"Centering step {centering_steps} | "
            f"Pan: {current_pan:.1f}° | "
            f"Direction: {previous_direction}"
        )

        # ----------------------------------------------------
        # h. Maximum centering attempts (safety limit)
        # ----------------------------------------------------

        if centering_steps >= MAX_CENTERING_STEPS:

            print("\nMaximum centering steps reached.")

            found = False
            return found, centered, current_pan

    return found, centered, current_pan

# ------------------------------------------------------------
# MAIN SCANNING / CENTERING CONTROL
# ------------------------------------------------------------

def run_algorithm(camera, original_pan, class_id = 0):

    found = False
    centered = False

    centered_pan = None

    while not centered:

        # ----------------------------------------------------
        # SCANNING
        # ----------------------------------------------------

        if not found:

            detection, image_center, current_pan, direction, _vertical_direction = scanning(camera, class_id)

            # get_detection already keeps only class_id's boxes. (A check `detection != class_id`
            # used to be here: a dict never equals a number, so every find was thrown away and
            # the scan restarted forever.)
            if detection is None:
                continue

            found = True

        # ----------------------------------------------------
        # CENTERING
        # ----------------------------------------------------

        found, centered, current_pan = centering(
            camera,
            detection,
            image_center,
            current_pan,
            direction, 
            class_id
        )

        if centered:

            centered_pan = current_pan

            print(
                f"\nObject centered at shoulder pan: "
                f"{centered_pan:.2f}°"
            )

        else:

            print("\nReturning to scanning...")

    return centered_pan



