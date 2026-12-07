from arduino_comm import ArduinoComm, BAUD_RATE, PORT
import scanning
from camera.camera import Camera
from vision.object_detection import ObjectDetector

# -------------
# CONFIGURATION
# -------------
detector = ObjectDetector("src/robotics/models/weights.pt")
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
def get_detection(frame):
    detections = detector.detect(frame)
    if not detections:
        return None
    if isinstance(detections, list):
        detection = max(detections, key = lambda d: d["confidence"])
    else:
        detection = detections

    x1, y1, x2, y2 = detection["bbox"]
    return {
            "bbox": (x1, y1, x2, y2),
            "confidence": detection["confidence"],
            "class_id": detection["class_id"]
            }

def capture_detection(camera):
    # Buffer frames
    for _ in range(5):
        camera.get_frame()
    frame = camera.get_frame()
    detection = get_detection(frame)
    return frame, detection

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
def run_algorithm(camera):
    in_range = False
    comm = ArduinoComm(BAUD_RATE, PORT)
    try:
        
        # Arduino Handshake
        comm.SendPacket(0x00, [0x67])
        response = comm.ReceivePacket()
        if response[0] is None:
            print("Error: Arduino did not respond to handshake.")
            return False
        print("handshake accepted")
        # Loop:
        TARGET_ANGLE = 50
        ANGLE_INCREMENT = 5
        ANGLE_TOLERANCE = 2.5

        current_config = scanning.read_positions()
        current_angle = current_config["wrist_flex"]

        while True:

            # -----------------------------------------
            # 1. CAPTURE IMAGE AND CHECK FOR DETECTION
            # -----------------------------------------

            frame, detection = capture_detection(camera)

            # -----------------------------------------
            # 2. DETERMINE IF WE NEED TO LOOK DOWN
            # -----------------------------------------
            if detection is None:
                if current_angle >= TARGET_ANGLE - ANGLE_TOLERANCE:
                    print("Unable to obtain a suitable detection at maximum wrist angle.")
                    break
                else:
                    print("Object not visible. Looking further down.")
                    next_angle = min(current_angle + ANGLE_INCREMENT, TARGET_ANGLE)
                    scanning.move_smooth({"wrist_flex": next_angle})
                    current_config = scanning.read_positions()
                    current_angle = current_config["wrist_flex"]
                    continue
            elif is_detection_too_low(detection, IMAGE_HEIGHT): #object found, but is too low in image
                if current_angle >= TARGET_ANGLE - ANGLE_TOLERANCE:
                    print("Object is within Range!")
                    in_range = True
                    break
                else:
                    print("Object is too low in image. Looking further down")
                    next_angle = min(current_angle + ANGLE_INCREMENT, TARGET_ANGLE)

                    scanning.move_smooth({"wrist_flex": next_angle})

                    # Read actual joint position after movement
                    current_config = scanning.read_positions()
                    current_angle = current_config["wrist_flex"]

                    continue

            # -----------------------------------------
            # 3. MOVE ROBOT FORWARD
            # -----------------------------------------

            safe_distance = get_minimum_distance(current_angle)
            if safe_distance == 0:
                in_range = True
                break
            print(f"Wrist angle: {current_angle:.2f} degrees")
            print(f"Attempting to move {safe_distance} cm")

            result = comm.Forward(safe_distance)

            print("Result: ", result)

        print("Approach algorithm finished.")
    finally:
        comm.Stop()
        comm.Cleanup()
    return in_range
