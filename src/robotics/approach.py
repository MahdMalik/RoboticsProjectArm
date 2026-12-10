from arduino_comm import ArduinoComm, BAUD_RATE, PORT
import scanning
import align_robot
from camera.camera import Camera

# -------------
# CONFIGURATION
# -------------
# one shared YOLO model, see align_robot
detector = scanning.detector
# how many times one approach may stop to re-center before giving up
MAX_REALIGNS = 5
WRIST_ANGLE_DISTANCE = {
    10: 50,
    15: 40,
    20: 30,
    25: 25,
    30: 20,
    35: 15,
    40: 10,
    45: 5,
    50: 0
}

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

# when the next drive would be this short or less and the wrist can still look further down,
# tilt the wrist the rest of the way instead of driving: the last small drive overshot, the
# cube ended up too close to grasp
LAST_DRIVE_CM = 5
TARGET_ANGLE = 50
ANGLE_INCREMENT = 5
ANGLE_TOLERANCE = 2.5


def next_wrist_angle(current_angle):
    """Next look-down angle, on the 5 degree grid of WRIST_ANGLE_DISTANCE (46.3 -> 50, not 51.3)."""
    step = (current_angle + ANGLE_TOLERANCE) // ANGLE_INCREMENT * ANGLE_INCREMENT + ANGLE_INCREMENT
    return min(step, TARGET_ANGLE)


def look_down_to(angle):
    """Tilt the wrist to `angle`. Returns the angle to plan with: the one read back, but never
    counted as more than ANGLE_TOLERANCE short of the command, so a wrist that sags a few degrees
    under load still counts as having reached the last step (no endless re-tilting)."""
    scanning.move_smooth({"wrist_flex": angle})
    return max(scanning.read_positions()["wrist_flex"], angle - ANGLE_TOLERANCE)


def get_minimum_distance(wrist_angle):
    closest_angle = min(
        WRIST_ANGLE_DISTANCE.keys(),
        key=lambda angle: abs(angle - wrist_angle)
    )

    return WRIST_ANGLE_DISTANCE[closest_angle]

IMAGE_HEIGHT = 480
BOTTOM_THRESHOLD = 0.75  # Bottom 25% of image
def is_detection_too_low(detection, image_height):

    x1, y1, x2, y2 = detection["bbox"]
    print("Bounding Box")
    print("X1: ", x1)
    print("Y1: ", y1)
    print("X2: ", x2)
    print("Y2: ", y2)

    bbox_center_y = (y1 + y2) / 2

    #return bbox_center_y >= image_height * BOTTOM_THRESHOLD
    return bbox_center_y >= image_height/2

# --------------------
# MAIN ALGORITHM
# --------------------
def run_algorithm(camera, comm=None, class_id = 0):
    """
    Drive toward the object, looking down and re-centering as it gets closer.
    Pass an open ArduinoComm to reuse it, opening a new one reboots the Arduino (about 3 s).
    """
    if class_id == 1:
        target_angle = 30
    else:
        target_angle = TARGET_ANGLE
    in_range = False
    realigns = 0
    # right after a re-align, trust it for one frame, otherwise an alignment that settled
    # for "close enough" after oscillating would just be retried over and over
    just_realigned = False
    own_comm = comm is None
    if own_comm:
        comm = ArduinoComm(BAUD_RATE, PORT)
    try:
        if own_comm:
            # Arduino Handshake
            if not comm.Handshake():
                print("Error: Arduino did not respond to handshake.")
                return False
            print("handshake accepted")
        current_config = scanning.read_positions()
        current_angle = current_config["wrist_flex"]

        while True:

            # -----------------------------------------
            # 1. CAPTURE IMAGE AND CHECK FOR DETECTION
            # -----------------------------------------

            frame, detection = capture_detection(camera, class_id)

            # -----------------------------------------
            # 2. DETERMINE IF WE NEED TO LOOK DOWN
            # -----------------------------------------
            if detection is None:
                if current_angle >= target_angle - ANGLE_TOLERANCE:
                    print("Unable to obtain a suitable detection at maximum wrist angle.")
                    break
                else:
                    print("Object not visible. Looking further down.")
                    current_angle = look_down_to(next_wrist_angle(current_angle))
                    continue

            # -----------------------------------------
            # 2b. RE-ALIGN IF THE OBJECT DRIFTED OFF CENTER
            # -----------------------------------------
            # this runs before every "in range" exit below, so the approach finishes on a
            # centered frame, unless the last re-align settled for "close enough" after oscillating
            frame_width = frame.shape[1]
            image_center = frame_width / 2
            if just_realigned:
                just_realigned = False
            elif not scanning.is_centered(detection["bbox"], image_center):
                realigns += 1
                if realigns > MAX_REALIGNS:
                    print(f"Object still off center after {MAX_REALIGNS} re-alignments.")
                    break

                x1, y1, x2, y2 = detection["bbox"]
                error_px = (x1 + x2) / 2 - image_center
                turn = align_robot.pixel_offset_to_degrees(error_px, frame_width)
                print(f"Object off center by {error_px:.1f}px, re-aligning "
                      f"({turn:+.1f} deg, attempt {realigns}/{MAX_REALIGNS})")

                if not align_robot.run_algorithm(camera, turn, comm, class_id):
                    print("Re-alignment failed.")
                    break
                just_realigned = True
                # look again from the new heading before deciding to drive
                continue

            if is_detection_too_low(detection, IMAGE_HEIGHT): #object found, but is too low in image
                if current_angle >= target_angle - ANGLE_TOLERANCE:
                    print("Object is within Range!")
                    in_range = True
                    break
                else:
                    print("Object is too low in image. Looking further down")
                    current_angle = look_down_to(next_wrist_angle(current_angle))
                    continue

            # -----------------------------------------
            # 3. MOVE ROBOT FORWARD
            # -----------------------------------------

            # wrist all the way down = the grasp pose's camera view, the cube is close enough
            # (47.5 is as near the 45 row as the 50 one, it must not count as "5 cm more")
            safe_distance = 0 if current_angle >= target_angle - ANGLE_TOLERANCE \
                else get_minimum_distance(current_angle)
            if safe_distance == 0:
                in_range = True
                break
            if safe_distance <= LAST_DRIVE_CM and current_angle < TARGET_ANGLE - ANGLE_TOLERANCE:
                print(f"Wrist angle: {current_angle:.2f} degrees, only {safe_distance} cm left: "
                      "looking further down instead of driving closer")
                current_angle = look_down_to(target_angle)
                continue
            print(f"Wrist angle: {current_angle:.2f} degrees")
            print(f"Attempting to move {safe_distance} cm")

            result = comm.Forward(safe_distance)

            print("Result: ", result)

        print("Approach algorithm finished.")
    finally:
        comm.Stop()
        if own_comm:
            comm.Cleanup()
    return in_range
