# -----------------------
# align_robot.py
# author: Stephen Belcher
# -----------------------

from arduino_comm import ArduinoComm, BAUD_RATE, PORT
from scanning import is_centered, OscillationLimitReached, MAX_OSCILLATIONS

from camera.camera import Camera
from vision.object_detection import ObjectDetector

# -----------------------------------------------
# CONFIGURATION
# -----------------------------------------------
detector = ObjectDetector("src/robotics/models/weights.pt")

# -----------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------
def get_detection(frame):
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
    detections = detector.detect(frame)
    if not detections:
        return None
    if isinstance(detections, list):
        detection = max(detections, key = lambda d: d["confidence"])
    else:
        detection = detections

    x1, y1, x2, y2 = detection["bbox"]
    center_x = (x1 + x2) / 2
    return {
            "bbox": (x1, y1, x2, y2),
            "center_x": center_x,
            "confidence": detection["confidence"],
            "class_id": detection["class_id"]
            }

def capture_detection(camera):
    """ 
    gets the image from the detector and runs get_detection
    waits for a frame taken after the robot settles (see Camera.get_fresh_frame)
    """
    # waits out the settle time after the last move, then takes a frame from after it
    frame = camera.get_fresh_frame()
    detection = get_detection(frame)
    return frame, detection

# --------------------------------------------------------
# MAIN ALIGNMENT ALGORITHM
# --------------------------------------------------------

def run_algorithm(camera, angle):
    aligned = False

    comm = ArduinoComm(BAUD_RATE, PORT)
    try:
        # Arduino handshake
        if not comm.Handshake():
            print("Error: Arduino did not respond to handshake.")
            return False

        print("Arduino connected.")

        # preserve initial turning direction
        direction = 1 if angle > 0 else -1
        angle = abs(angle)
        MIN_ANGLE = 5
        MAX_ALIGN_STEPS = 15
        oscillations = 0
        steps = 0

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
            else:
                print(f"Turning left {angle} degrees...")
                result = comm.Left(int(angle))

            print("Movement result:", result)
            # ---------------------------
            # B. Detect the object
            # ---------------------------
            frame, detection = capture_detection(camera)
            if detection is None:
                print("Failed to identify object")
                break
            # Object detected
            # Retrieve image center
            image_center = frame.shape[1]/2
            # Retrieve bounding box center column
            x1, y1, x2, y2 = detection["bbox"]
            error = (x1 + x2) / 2 - image_center
            print(f"Box center error: {error:.1f}px ({100 * error / frame.shape[1]:.1f}% of width)")
            # ---------------------------------------------
            # C. Object is detected, check if it's aligned
            # ---------------------------------------------
            if is_centered(detection["bbox"], image_center):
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
                    raise OscillationLimitReached(
                        f"Rover alignment reversed {oscillations} times without settling."
                    )
            # -------------------------------------------
            # E. Reduce turning angle
            # -------------------------------------------
            angle = max(angle/2, MIN_ANGLE)
    # -------------
    # F. Clean up
    # -------------
    finally:
        comm.Stop()
        comm.Cleanup()
    return aligned
