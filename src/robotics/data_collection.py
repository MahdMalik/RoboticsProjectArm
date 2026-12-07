# -------------------------------------------
# data_collection.py
# AUTHOR: STEPHEN BELCHER
# PURPOSE:
# define a program to collect bounding boxes
# and grasping poses to later train a NN on
# -------------------------------------------

# --------
# IMPORTS
# --------
from camera.camera import Camera
from vision.object_detection import ObjectDetector
import scanning
import sys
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

JOINT_KEYS = {
    'q': ("shoulder_pan", -1),
    'e': ("shoulder_pan", 1),

    'a': ("shoulder_lift", -1),
    'd': ("shoulder_lift", 1),

    'z': ("elbow_flex", 1),
    'c': ("elbow_flex", -1),

    't': ("wrist_flex", 1),
    'u': ("wrist_flex", -1),

    'g': ("wrist_roll", 1),
    'j': ("wrist_roll", -1),

    'b': ("gripper", 1),
    'm': ("gripper", -1),
}

STEP_SIZE = 2.0
detector = ObjectDetector("src/robotics/models/weights.pt")

# get_key
def get_key():
    """Read one keyboard character without requiring Enter."""

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)

    try:
        tty.setraw(fd)

        if select.select([sys.stdin], [], [], 0.1)[0]:
            return sys.stdin.read(1)

        return None
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

def manipulate_pose(bus, positions):
    """
    Allows manual manipulation of robot joints.

    Parameters:
        bus: Connected motor bus.
        positions: Dictionary containing current joint positions.

    Returns:
        Updated positions dictionary.
    """

    print("\n--- Manual Pose Manipulation ---")
    print("Q/E: Shoulder Pan")
    print("A/D: Shoulder Lift")
    print("Z/C: Elbow Flex")
    print("T/U: Wrist Flex")
    print("G/J: Wrist Roll")
    print("B/M: Gripper")
    print("ENTER: Finish and return")
    print("ESC: Finish and return")
    print(f"Movement increment: {STEP_SIZE} degrees\n")

    while True:

        key = get_key()

        if key is None:
            continue

        if key in ('\r', '\n', '\x1b'):
            break

        if key not in JOINT_KEYS:
            continue

        motor, direction = JOINT_KEYS[key]

        positions[motor] += direction * STEP_SIZE

        bus.write(
            "Goal_Position",
            motor,
            positions[motor]
        )

        #print(f"{motor}: {positions[motor]:.2f}")

    print("\nManual manipulation finished.")

    return positions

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

def wait_for_key(key='p'):
    print(f"Press '{key}' to continue...")

    while True:
        pressed = get_key()

        if pressed and pressed.lower() == key.lower():
            break

# -----
# MAIN
# -----
def main():
    # ----------------------------
    # 1. Connect to Camera and Arm
    # ----------------------------
    camera = Camera()
    bus = scanning.bus
    print("Camera connected")
    bus.connect()
    print("Bus Connected")
    bus.calibration = scanning.load_calibration(scanning.CALIBRATION_FILE)
    print("Loaded calibration file.")
    for m in scanning.MOTORS:
        scanning.bus.write("Torque_Enable", m, 1)
    print("Torque Enabled")
    try:
        while True:
            scanning.move_smooth(BASE_CONFIGURATION, duration=1)
            original_positions = {
                    motor: bus.read("Present_Position", motor)
                    for motor in scanning.MOTORS
                    }
            wait_for_key()
            print("Capturing Image")
            frame, detection = capture_detection(camera)
            print(detection)
            if detection:
                print("Image Detected, Move to Grasping Pose")
<<<<<<< HEAD
                final_positions = manipulate_pose(bus, original_positions.copy())
=======
                # pass a copy: manipulate_pose edits the dict in place, which used to overwrite
                # original_positions with the final pose (every row before this fix has original == final)
                final_positions = manipulate_pose(bus, dict(original_positions))
>>>>>>> 0ce3624f675b39709ae75f31bdf64c79479b66b6
                print("Final Positions")
                for p in final_positions:
                    print(p, final_positions[p])
                print("Next Step Close Gripper")
                wait_for_key()
                print("Closing Gripper")
                scanning.move_smooth({"gripper":50})
                print("Gripping Closed")
                print("Next Step: Returning to Base Configuration")
                wait_for_key()
                scanning.move_smooth({"wrist_flex":25})
                scanning.move_smooth(BASE_CONFIGURATION, duration=1)
                success = input("Success? (y/n): ").lower() == 'y'
                if success:
                    print("Success!")
                else:
                    print("Failure")
                store_data.store_sample(
                        image = frame,
                        bbox = detection["bbox"],
                        original_positions = original_positions,
                        joint_positions = final_positions,
                        success = success
                        )
                if success:
                    print("Resetting -- Dropping Cube")
                    scanning.move_smooth(DROPPING_POSE, duration = 1)
                    scanning.move_smooth({"gripper": 75})
                another = input("Wanna do it again? (y/n)").lower() == 'y'
                if not another:
                    scanning.move_smooth(BASE_CONFIGURATION)
                    break
            else:
                continue
    except KeyboardInterrupt:
        print("\nProgram Interrupted")
    finally:
        for m in scanning.MOTORS:
            bus.write("Torque_Enable", m, 0)
        bus.disconnect()
        camera.release()
        print("Bus Disconnected")


if __name__ == "__main__":
    main()
