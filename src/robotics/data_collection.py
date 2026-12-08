# -------------------------------------------
# data_collection.py
# AUTHOR: STEPHEN BELCHER
# PURPOSE:
# define a program to collect bounding boxes
# and grasping poses to later train a NN on
#
#   python src/robotics/data_collection.py          # keyboard keys move the arm (default)
#   python src/robotics/data_collection.py false    # same, keyboard keys
#   python src/robotics/data_collection.py true     # move the arm by hand (torque off), B/M still drive the gripper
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
# share scanning's YOLO model instead of loading a second copy
detector = scanning.detector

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

# joints that go limp in hand mode, the gripper stays powered and is driven with B/M
HAND_GUIDED_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
# how often the live joint readout refreshes in hand mode
HAND_PRINT_INTERVAL = 0.3

def enable_torque_where_it_is(bus, motors):
    """Turn torque back on without the arm jumping.

    With torque off the servo keeps its old Goal_Position, so enabling torque straight away
    would snap the joint back there at full speed. Set the goal to where it is now first."""
    for m in motors:
        bus.write("Goal_Position", m, bus.read("Present_Position", m))
    for m in motors:
        bus.write("Torque_Enable", m, 1)

def guide_pose_by_hand(bus, positions):
    """
    Lets you move the arm by hand with torque off; the encoders keep reading positions.

    Parameters:
        bus: Connected motor bus.
        positions: Dictionary containing current joint positions.

    Returns:
        Joint positions read from the motors when you press ENTER.
    """
    print("\n--- Hand-Guided Pose ---")
    print("HOLD THE ARM: shoulder and elbow drop as soon as torque turns off.")
    wait_for_key()
    for m in HAND_GUIDED_JOINTS:
        bus.write("Torque_Enable", m, 0)

    print("Torque off: move the arm into the grasp pose by hand (slowly, the gears are stiff).")
    print("B/M: Gripper")
    print("ENTER / ESC: done, the arm holds where it is\n")

    try:
        last_print = 0.0
        while True:
            key = get_key()

            if key in ('\r', '\n', '\x1b'):
                break

            if key in ('b', 'm'):
                motor, direction = JOINT_KEYS[key]
                positions[motor] += direction * STEP_SIZE
                bus.write("Goal_Position", motor, positions[motor])

            if time.perf_counter() - last_print > HAND_PRINT_INTERVAL:
                last_print = time.perf_counter()
                live = " | ".join(f"{m} {bus.read('Present_Position', m):7.1f}" for m in HAND_GUIDED_JOINTS)
                print(f"\r{live}   ", end="", flush=True)
    finally:
        # whatever happened (even Ctrl+C), hold the arm where it is instead of letting it fall
        enable_torque_where_it_is(bus, HAND_GUIDED_JOINTS)

    final = {m: bus.read("Present_Position", m) for m in scanning.MOTORS}
    print("\nTorque back on, arm holding. Hand-guided pose finished.")
    return final

def parse_bool(text):
    value = text.strip().lower()
    if value in ("true", "t", "1", "yes", "y", "hand", "manual"):
        return True
    if value in ("false", "f", "0", "no", "n", "keys", "keyboard"):
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got '{text}'")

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
    parser = argparse.ArgumentParser(description="Collect grasp demos")
    parser.add_argument("hand_guided", nargs="?", type=parse_bool, default=False,
                        help="true = move the arm by hand with torque off, false = keyboard keys (default)")
    args = parser.parse_args()
    print(f"Control mode: {'HAND-GUIDED (torque off)' if args.hand_guided else 'KEYBOARD KEYS'}")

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
                # pass a copy: both edit/return a dict and must not touch original_positions
                if args.hand_guided:
                    final_positions = guide_pose_by_hand(bus, dict(original_positions))
                else:
                    final_positions = manipulate_pose(bus, dict(original_positions))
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
                if store_data.pose_unchanged(original_positions, final_positions):
                    print("WARNING: the final pose is the same as the start pose, the arm never moved"
                          " (or the overwrite bug is back). This demo will NOT be saved.")
                success = input("Success? (y/n): ").lower() == 'y'
                if success:
                    print("Success!")
                else:
                    print("Failure")
                try:
                    store_data.store_sample(
                            image = frame,
                            bbox = detection["bbox"],
                            original_positions = original_positions,
                            joint_positions = final_positions,
                            success = success
                            )
                except (ValueError, RuntimeError, IOError) as e:
                    # loud, but keep the session going (the arm still holds the cube below)
                    print(f"\n!!! SAMPLE NOT SAVED: {e}\n")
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
