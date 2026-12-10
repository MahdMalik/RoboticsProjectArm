# -----------------------
# align_robot.py
# author: Stephen Belcher
# -----------------------

from arduino_comm import ArduinoComm, BAUD_RATE, PORT
import scanning
from scanning import is_centered, MAX_OSCILLATIONS

from camera.camera import Camera

# -----------------------------------------------
# CONFIGURATION
# -----------------------------------------------
# one shared YOLO model, loading it once per module was 3x the memory and warmup
detector = scanning.detector

# horizontal field of view of the camera in degrees, used to turn a pixel offset into a turn angle.
# 60 is a guess for a typical USB webcam, set it from the camera's spec sheet
CAMERA_HFOV_DEG = 60.0
MIN_ANGLE = 5


def pixel_offset_to_degrees(error_px, frame_width):
    """Turn angle for an object error_px right (+) or left (-) of the image center."""
    return error_px / frame_width * CAMERA_HFOV_DEG

# -----------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------
def get_detection(frame, class_id=0):
    """
    Run YOLO and return the detected bounding box and horizontal center
    Expected detector output:
    {
        "bbox": (x1, y1, x2, y2)
        "confidence": ...,
        "class_id": ...
    }
    Returns None if no objected is detected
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
            "confidence": detection["confidence"],
            "class_id": detection["class_id"]
            }

def capture_detection(camera, class_id):
    """ 
    gets the image from the detector and runs get_detection
    waits for a frame taken after the robot settles (see Camera.get_fresh_frame)
    """
    # waits out the settle time after the last move, then takes a frame from after it
    frame = camera.get_fresh_frame()
    detection = get_detection(frame, class_id)
    return frame, detection

# --------------------------------------------------------
# MAIN ALIGNMENT ALGORITHM
# --------------------------------------------------------

def run_algorithm(camera, angle, comm=None, class_id=0, tolerance_percent=None):
    """
    Turn the rover until the object is centered. angle > 0 turns right first.
    Pass an open ArduinoComm to reuse it, opening a new one reboots the Arduino (about 3 s).
    """
    aligned = False

    own_comm = comm is None
    if own_comm:
        comm = ArduinoComm(BAUD_RATE, PORT)
    try:
        if own_comm:
            # Arduino handshake
            if not comm.Handshake():
                print("Error: Arduino did not respond to handshake.")
                return False

            print("Arduino connected.")

        # preserve initial turning direction
        direction = 1 if angle > 0 else -1
        # turns under MIN_ANGLE barely move the rover, so start at least there
        angle = max(abs(angle), MIN_ANGLE)
        MAX_ALIGN_STEPS = 15
        oscillations = 0
        steps = 0
        # commanded heading relative to the start (+ is right), and the one that came closest
        heading = 0.0
        best_heading = None
        best_error = None

        while not aligned:
            steps += 1
            if steps > MAX_ALIGN_STEPS:
                print("Maximum alignment steps reached.")
                break
            # ----------------------------
            # A. Move in desired direction
            # ----------------------------
            # Determine direction
            if direction > 0:
                print(f"Turning right {angle} degrees...")
                result = comm.Right(int(angle))
                heading += int(angle)
            else:
                print(f"Turning left {angle} degrees...")
                result = comm.Left(int(angle))
                heading -= int(angle)

            print("Movement result:", result)
            # ---------------------------
            # B. Detect the object
            # ---------------------------
            frame, detection = capture_detection(camera, class_id)
            if detection is None:
                print("Failed to identify object")
                break
            # Object detected
            # Retrieve image center
            image_center = frame.shape[1]/2
            # Retrieve bounding box center column
            x1, y1, x2, y2 = detection["bbox"]
            error = (x1 + x2) / 2 - image_center
            if best_error is None or abs(error) < best_error:
                best_error = abs(error)
                best_heading = heading
            print(f"Box center error: {error:.1f}px ({100 * error / frame.shape[1]:.1f}% of width)")
            # ---------------------------------------------
            # C. Object is detected, check if it's aligned
            # ---------------------------------------------
            # tolerance_percent None = scanning's default (4% of the width)
            centered = is_centered(detection["bbox"], image_center) if tolerance_percent is None \
                else is_centered(detection["bbox"], image_center, tolerance_percent)
            if centered:
                aligned = True
                print("\nObject Aligned")
                break
            # -------------------------------------------
            # D. Check for Overshoots
            # -------------------------------------------
            # turning right slides the object left in the image, so ending up
            # left of center means we went too far (and the mirror for left)
            overshot = (direction > 0 and error < 0) or (direction < 0 and error > 0)
            if overshot:
                direction = -direction
                oscillations += 1
                print(f"Overshoot detected. Reversing direction "
                      f"(oscillation {oscillations}/{MAX_OSCILLATIONS})")
                if oscillations >= MAX_OSCILLATIONS:
                    # it keeps hopping over the center: go back to the closest heading seen
                    # and move on to the next step instead of failing
                    back = best_heading - heading
                    print(f"Alignment reversed {oscillations} times without settling. "
                          f"Returning to closest heading ({best_error:.1f}px off) and moving on.")
                    if back >= 1:
                        comm.Right(int(round(back)))
                    elif back <= -1:
                        comm.Left(int(round(-back)))
                    aligned = True
                    break
            # -------------------------------------------
            # E. Reduce turning angle
            # -------------------------------------------
            angle = max(angle/2, MIN_ANGLE)
    # -------------
    # F. Clean up
    # -------------
    finally:
        comm.Stop()
        if own_comm:
            comm.Cleanup()
    return aligned
