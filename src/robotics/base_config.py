# -------------------------------------------
# base_config.py
# AUTHOR: STEPHEN BELCHER + ASHRAFUL ISLAM
# PURPOSE:
# define a program to reach base configuration, check for arm connection then move, thats it
#
# -------------------------------------------

# --------
# IMPORTS
# --------
from camera.camera import Camera
from vision.object_detection import ObjectDetector
import scanning
import argparse
import sys
import time
import tty
import termios
import select
import store_data

BASE_CONFIGURATION = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -100.0,
        "elbow_flex": 115.0,
        "wrist_flex": 50.0,
        "wrist_roll": 10.0,
        "gripper": 50.0,
        }

DROPPING_POSE = {
        "shoulder_pan": 0.0,
        "shoulder_lift": 10,
        "elbow_flex": 20,
        "wrist_flex": 50,
        "wrist_roll": 10,
        }

STEP_SIZE = 2.0
# share scanning's YOLO model instead of loading a second copy
detector = scanning.detector


def get_detection(frame):
    detections = detector.detect(frame)
    if not detections:
        print("Failed to Identify object")
        return None
    if isinstance(detections, list):
        detection = max(detections, key = lambda d: d["confidence"])
    else:
        detection = detections
    x1, y1, x2, y2 = detection["bbox"]
    return {
            "bbox": (x1, y1, x2, y2)
        }

def capture_detection(camera):
    # waits out the settle time after the last move, then takes a frame from after it
    frame = camera.get_fresh_frame()
    detection = get_detection(frame)
    return frame, detection

# -----
# MAIN
# -----
def main():
    # ----------------------------
    # 1. Connect to Camera and Arm
    # ----------------------------
    # camera = Camera()
    bus = scanning.bus
    # print("Camera connected")
    bus.connect()
    print("Bus Connected")
    bus.calibration = scanning.load_calibration(scanning.CALIBRATION_FILE)
    print("Loaded calibration file.")
    for m in scanning.MOTORS:
        scanning.bus.write("Torque_Enable", m, 1)
    print("Torque Enabled")
    try:
        scanning.move_smooth(BASE_CONFIGURATION, duration=1)
    except KeyboardInterrupt:
        print("\nProgram Interrupted")
    finally:
        for m in scanning.MOTORS:
            bus.write("Torque_Enable", m, 0)
        bus.disconnect()
        print("Bus Disconnected")


if __name__ == "__main__":
    main()
