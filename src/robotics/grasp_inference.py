# -------------------------------------------
# grasp_inference.py
# Same setup as data_collection.py, but the trained grasp model picks the pose:
#   base pose -> see the cube -> predict grasp joints -> hover -> descend -> close gripper -> lift
# Every attempt is logged to grasp_data/inference_results.csv so you get a real success rate.
#
#   python src/robotics/grasp_inference.py              # asks before every move (start with this)
#   python src/robotics/grasp_inference.py --no-step    # only asks before the descend
#
# Keys while it waits: p = go on, x = abort this attempt (arm goes back to base)
# -------------------------------------------
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

import cv2

import scanning
import store_data
from camera.camera import Camera
from data_collection import BASE_CONFIGURATION, DROPPING_POSE, capture_detection, get_key
from grasp_policy import GraspPolicy, DEFAULT_MODEL_PATH, JOINTS
from vision.cube_angle import cube_angle, angle_to_csv

RESULTS_DIR = store_data.DATA_DIR / "inference"
RESULTS_CSV = store_data.DATA_DIR / "inference_results.csv"

# gripper values from data_collection: 50 is closed, the demos opened it to about 57-92
GRIPPER_CLOSED = 50.0
# open at least this wide before going down, wider than the model's guess if needed
GRIPPER_MIN_OPEN = 80.0
# hover pose: shoulder_lift held back this many degrees toward the base pose, so the arm
# arrives above the cube and then comes straight down instead of sweeping in low
HOVER_LIFT_DEG = 10.0
# predictions are kept inside the demos' range plus this margin
RANGE_MARGIN_DEG = 5.0
# slower moves near the cube
DESCEND_DURATION = 1.5
MOVE_DURATION = 1.0


# ------------------------------------------------
# HELPERS
# ------------------------------------------------
def ask(message, step_mode, always=False):
    """Wait for p (go on) or x (abort). Skipped when not in step mode, unless always=True."""
    if not step_mode and not always:
        return True
    print(f"{message}  [p = go, x = abort]")
    while True:
        key = get_key()
        if key is None:
            continue
        if key.lower() == "p":
            return True
        if key.lower() == "x":
            print("Aborted.")
            return False


def clamp_to_demos(pose, policy):
    """Keep every joint inside what the demos ever did, so a bad guess can't send the arm somewhere new."""
    if policy.joint_ranges is None:
        print("WARNING: model has no joint ranges saved (retrain it), predictions are not clamped.")
        return pose
    clamped = {}
    for joint, value in pose.items():
        low, high = policy.joint_ranges[joint]
        low, high = low - RANGE_MARGIN_DEG, high + RANGE_MARGIN_DEG
        clamped[joint] = min(max(value, low), high)
        if clamped[joint] != value:
            print(f"  {joint}: predicted {value:.1f} is outside the demos, clamped to {clamped[joint]:.1f}")
    return clamped


def hover_pose(target):
    """Target with shoulder_lift pulled back toward the base pose by HOVER_LIFT_DEG."""
    hover = dict(target)
    base = BASE_CONFIGURATION["shoulder_lift"]
    step = HOVER_LIFT_DEG if base > target["shoulder_lift"] else -HOVER_LIFT_DEG
    if abs(base - target["shoulder_lift"]) > HOVER_LIFT_DEG:
        hover["shoulder_lift"] = target["shoulder_lift"] + step
    return hover


def log_attempt(frame, bbox, angle, predicted, commanded, success):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    attempt_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = RESULTS_DIR / f"{attempt_id}.jpg"
    cv2.imwrite(str(image_path), frame)

    fieldnames = (["attempt_id", "image_path", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "cube_angle"]
                  + [f"predicted_{j}" for j in JOINTS] + [f"commanded_{j}" for j in JOINTS] + ["success"])
    row = {
        "attempt_id": attempt_id,
        "image_path": str(image_path.relative_to(store_data.DATA_DIR)),
        "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3],
        "cube_angle": angle_to_csv(angle),
        **{f"predicted_{j}": predicted[j] for j in JOINTS},
        **{f"commanded_{j}": commanded[j] for j in JOINTS},
        "success": success,
    }
    new_file = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()
        writer.writerow(row)

    with open(RESULTS_CSV, newline="") as f:
        results = [r["success"] == "True" for r in csv.DictReader(f)]
    print(f"Logged attempt {attempt_id}. Success rate so far: "
          f"{sum(results)}/{len(results)} ({100 * sum(results) / len(results):.0f}%)")


# ------------------------------------------------
# ONE GRASP ATTEMPT
# ------------------------------------------------
def attempt_grasp(camera, policy, step_mode):
    """Returns True if an attempt was made (and logged), False if it was skipped or aborted."""
    scanning.move_smooth(BASE_CONFIGURATION, duration=MOVE_DURATION)

    print("\nCapturing image...")
    frame, detection = capture_detection(camera)
    if not detection:
        print("No cube detected, move it into view and try again.")
        return False
    bbox = detection["bbox"]
    angle = cube_angle(frame, bbox)
    print(f"Box: {[round(v, 1) for v in bbox]} | cube angle: "
          f"{'unknown' if angle is None else f'{angle:+.1f} deg'}")

    # ---- predict ----
    predicted = policy.predict(bbox, frame_shape=None, current_joints=BASE_CONFIGURATION,frame=frame, cube_angle=angle)
    target = clamp_to_demos(predicted, policy)
    target["gripper"] = max(target["gripper"], GRIPPER_MIN_OPEN)
    hover = hover_pose(target)
    print("Grasp pose: " + ", ".join(f"{j} {target[j]:.1f}" for j in JOINTS))

    # ---- 1. turn toward the cube and open, arm still up ----
    if not ask("Next: pan / roll toward the cube and open the gripper.", step_mode):
        return False
    scanning.move_smooth({j: target[j] for j in ("shoulder_pan", "wrist_roll", "gripper")},
                         duration=MOVE_DURATION)

    # ---- 2. hover above it ----
    if not ask("Next: move to the hover pose above the cube.", step_mode):
        return False
    scanning.move_smooth({j: hover[j] for j in ("shoulder_lift", "elbow_flex", "wrist_flex")},
                         duration=MOVE_DURATION)

    # ---- 3. descend (always asks, this is the move that can hit the table) ----
    if not ask("Next: descend onto the cube.", step_mode, always=True):
        return False
    scanning.move_smooth({"shoulder_lift": target["shoulder_lift"]}, duration=DESCEND_DURATION)

    # ---- 4. grasp ----
    if not ask("Next: close the gripper.", step_mode):
        return False
    print("Closing gripper (a held cube stops it early, a timeout warning there is normal)")
    scanning.move_smooth({"gripper": GRIPPER_CLOSED})

    # ---- 5. lift back up ----
    print("Lifting...")
    scanning.move_smooth({"shoulder_lift": hover["shoulder_lift"]}, duration=DESCEND_DURATION)
    scanning.move_smooth({j: v for j, v in BASE_CONFIGURATION.items() if j != "gripper"},
                         duration=MOVE_DURATION)

    success = input("Is the cube in the gripper? (y/n): ").strip().lower() == "y"
    log_attempt(frame, bbox, angle, predicted, target, success)

    if success:
        print("Dropping the cube...")
        scanning.move_smooth(DROPPING_POSE, duration=MOVE_DURATION)
        scanning.move_smooth({"gripper": 75})
    else:
        scanning.move_smooth({"gripper": GRIPPER_MIN_OPEN})
    return True


# ------------------------------------------------
# MAIN
# ------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run the trained grasp model on the arm")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--no-step", action="store_true",
                        help="don't ask before every move (it still asks before descending)")
    args = parser.parse_args()
    step_mode = not args.no_step

    policy = GraspPolicy.load(args.model)
    print(f"Loaded {args.model}: learns {', '.join(policy.predicted_joints)}"
          + (f", fixed {policy.fixed_joints}" if policy.fixed_joints else "")
          + (", uses cube angle" if policy.use_angle else ""))

    camera = Camera()
    bus = scanning.bus
    bus.connect()
    bus.calibration = scanning.load_calibration(scanning.CALIBRATION_FILE)
    for m in scanning.MOTORS:
        bus.write("Torque_Enable", m, 1)
    print("Camera and arm connected, torque on.")

    try:
        while True:
            print("\nPlace the cube in view of the camera.")
            if not ask("Ready to try a grasp?", step_mode, always=True):
                break
            try:
                attempt_grasp(camera, policy, step_mode)
            finally:
                # whatever happened, leave the arm in a known safe pose
                scanning.move_smooth({j: v for j, v in BASE_CONFIGURATION.items() if j != "gripper"},
                                     duration=MOVE_DURATION)
            if input("Another attempt? (y/n): ").strip().lower() != "y":
                break
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        scanning.move_smooth(BASE_CONFIGURATION, duration=MOVE_DURATION)
        time.sleep(0.2)
        for m in scanning.MOTORS:
            bus.write("Torque_Enable", m, 0)
        bus.disconnect()
        camera.release()
        print("Arm and camera released.")


if __name__ == "__main__":
    main()
