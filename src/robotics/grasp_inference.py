# -------------------------------------------
# grasp_inference.py
# Same setup as data_collection.py, but the trained grasp model picks the pose:
#   base pose -> see the cube -> predict grasp joints -> straight to the grasp pose (or hover ->
#   descend, APPROACH = "hover") -> close gripper -> back to base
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
from vision.cube_angle import cube_angle, angle_to_csv, ANGLE_METHOD

RESULTS_DIR = store_data.DATA_DIR / "inference"
RESULTS_CSV = store_data.DATA_DIR / "inference_results.csv"

# gripper values from data_collection: 50 is closed, the demos opened it to about 57-92
GRIPPER_CLOSED = 50.0
# open at least this wide before going down, wider than the model's guess if needed
GRIPPER_MIN_OPEN = 80.0
# how the arm gets from the base pose to the grasp pose:
#   "direct": pan toward the cube first, then every joint moves straight to the predicted grasp
#             pose in one smooth move (like the hand-guided demos), and back to base after
#   "hover":  first a pose above the cube, then straight down, then back up the same way
APPROACH = "direct"
# hover pose: shoulder_lift held back this many degrees toward the base pose, so the arm
# arrives above the cube and then comes straight down instead of sweeping in low
HOVER_LIFT_DEG = 10.0
# predictions are kept inside the demos' range plus this margin
RANGE_MARGIN_DEG = 5.0
# slower moves near the cube
DESCEND_DURATION = 1.5
MOVE_DURATION = 1.0
# judge="gripper": after lifting, a gripper still this far above GRIPPER_CLOSED means the
# cube is between the fingers (an empty gripper closes all the way to ~50)
GRIPPER_HELD_MARGIN = 3.0

# ---- gentle closing ----
# STS3215 torque cap for the gripper, 0-1000 = 0-100% of max (lerobot's SO-100 uses 50%).
# Keeps a stalled gripper from cooking itself or tripping the servo's overload protection.
GRIPPER_TORQUE_LIMIT = 500
# close in steps of this much every GRIPPER_STEP_DELAY seconds
GRIPPER_CLOSE_STEP = 2.0
GRIPPER_STEP_DELAY = 0.05
# fingers moved less than this for GRIPPER_STALL_CHECKS checks in a row = they hit the cube
GRIPPER_STALL_MOVE = 0.5
GRIPPER_STALL_CHECKS = 4
# once stalled on the cube, hold the goal this far past where the fingers stopped: that gap is
# what sets the squeeze (bigger = firmer grip, more strain). Raise it if the cube slips out.
GRIPPER_SQUEEZE = 3.0
GRIPPER_CLOSE_TIMEOUT = 4.0

# what attempt_grasp returns
SUCCESS = "success"
FAILED = "failed"        # grasped and lifted, but nothing in the gripper
NO_CUBE = "no_cube"      # the camera didn't see a cube, nothing moved toward it
ABORTED = "aborted"      # a person pressed x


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

    fieldnames = (["attempt_id", "image_path", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
                   "cube_angle", "cube_angle_method"]
                  + [f"predicted_{j}" for j in JOINTS] + [f"commanded_{j}" for j in JOINTS] + ["success"])
    row = {
        "attempt_id": attempt_id,
        "image_path": str(image_path.relative_to(store_data.DATA_DIR)),
        "bbox_x1": bbox[0], "bbox_y1": bbox[1], "bbox_x2": bbox[2], "bbox_y2": bbox[3],
        "cube_angle": angle_to_csv(angle),
        "cube_angle_method": ANGLE_METHOD,
        **{f"predicted_{j}": predicted[j] for j in JOINTS},
        **{f"commanded_{j}": commanded[j] for j in JOINTS},
        "success": success,
    }
    new_file = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    if not new_file:
        # a log written with fewer columns gets them added (empty for old rows), so new rows line up
        with open(RESULTS_CSV, newline="") as f:
            reader = csv.DictReader(f)
            old_fields, old_rows = reader.fieldnames, list(reader)
        if old_fields != fieldnames:
            fieldnames = list(fieldnames) + [c for c in old_fields if c not in fieldnames]
            with open(RESULTS_CSV, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
                writer.writeheader()
                writer.writerows(old_rows)
    with open(RESULTS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval="")
        if new_file:
            writer.writeheader()
        writer.writerow(row)

    with open(RESULTS_CSV, newline="") as f:
        results = [r["success"].strip().lower() in ("true", "1", "yes") for r in csv.DictReader(f)]
    print(f"Logged attempt {attempt_id}. Success rate so far: "
          f"{sum(results)}/{len(results)} ({100 * sum(results) / len(results):.0f}%)")


# ------------------------------------------------
# ONE GRASP ATTEMPT
# ------------------------------------------------
def limit_gripper_torque():
    """Cap the gripper's torque (RAM register, resets when the servo loses power)."""
    try:
        scanning.bus.write("Torque_Limit", "gripper", GRIPPER_TORQUE_LIMIT)
    except Exception as e:
        print(f"WARNING: couldn't set the gripper torque limit ({e}), it will close at full force.")


def read_gripper_load():
    """Present_Load in 0.1% of max torque (sign bit dropped), None if it can't be read."""
    try:
        return abs(scanning.bus.read("Present_Load", "gripper")) % 1024
    except Exception:
        return None


def close_gripper():
    """Close in small steps and stop pushing once the fingers stall on the cube.

    Commanding the gripper straight to GRIPPER_CLOSED with a cube in the way leaves the motor
    stalled against it at full effort until something gives (overload trip, hot servo).
    Instead, when the fingers stop moving, the goal is parked GRIPPER_SQUEEZE past where they
    stopped, so the servo holds the cube with a small, steady force.
    Returns where the fingers ended up."""
    position = scanning.bus.read("Present_Position", "gripper")
    goal = position
    still = 0
    start = time.perf_counter()

    while time.perf_counter() - start < GRIPPER_CLOSE_TIMEOUT:
        if goal > GRIPPER_CLOSED:
            goal = max(goal - GRIPPER_CLOSE_STEP, GRIPPER_CLOSED)
            scanning.bus.write("Goal_Position", "gripper", goal)
        time.sleep(GRIPPER_STEP_DELAY)

        new_position = scanning.bus.read("Present_Position", "gripper")
        still = still + 1 if abs(new_position - position) < GRIPPER_STALL_MOVE else 0
        position = new_position

        if position <= GRIPPER_CLOSED + 1.0:
            print(f"Gripper closed all the way ({position:.1f}), nothing in the way.")
            return position
        if still >= GRIPPER_STALL_CHECKS and goal < position - GRIPPER_SQUEEZE:
            break
    else:
        print("WARNING: gripper close timed out.")

    hold = max(position - GRIPPER_SQUEEZE, GRIPPER_CLOSED)
    scanning.bus.write("Goal_Position", "gripper", hold)
    print(f"Gripper stopped on something at {position:.1f}, holding with goal {hold:.1f} "
          f"(load {read_gripper_load()})")
    return position


def gripper_holds_something():
    """After the lift: fingers still held apart by the cube = success.

    If the servo tripped its overload protection it drops torque, the fingers can sit wherever
    they stopped and the position alone would look like a grasp. So a trip (torque off, or the
    servo answering with an error) counts as a miss, and torque is turned back on."""
    try:
        torque_on = scanning.bus.read("Torque_Enable", "gripper") == 1
        position = scanning.bus.read("Present_Position", "gripper")
    except Exception as e:
        torque_on, position = False, None
        print(f"Gripper servo reported an error ({e}).")

    if not torque_on:
        print("Gripper torque is OFF (overload protection tripped?), counting this as a miss.")
        try:
            scanning.bus.write("Torque_Enable", "gripper", 1)
            limit_gripper_torque()
        except Exception as e:
            print(f"WARNING: couldn't turn the gripper back on ({e}).")
        return False

    held = position > GRIPPER_CLOSED + GRIPPER_HELD_MARGIN
    print(f"Gripper at {position:.1f} (closed is {GRIPPER_CLOSED:.0f}), load {read_gripper_load()} -> "
          f"{'something is held' if held else 'empty'}")
    return held


def attempt_grasp(camera, policy, step_mode, confirm_descend=True, judge="ask", drop_on_success=True,
                  approach=None):
    """One grasp from the data-collection base pose.

    step_mode       ask before every move
    confirm_descend ask before the move down to the cube even when step_mode is off
    judge           "ask" = a person types y/n, "gripper" = decide from the gripper position
    drop_on_success put the cube down at DROPPING_POSE, otherwise keep holding it
    approach        "direct" or "hover" (see APPROACH, which is the default)

    Returns SUCCESS, FAILED, NO_CUBE or ABORTED. SUCCESS and FAILED are logged."""
    approach = approach or APPROACH
    if approach not in ("direct", "hover"):
        raise ValueError(f'approach must be "direct" or "hover", got {approach!r}')
    limit_gripper_torque()
    scanning.move_smooth(BASE_CONFIGURATION, duration=MOVE_DURATION)

    print("\nCapturing image...")
    frame, detection = capture_detection(camera)
    if not detection:
        print("No cube detected.")
        return NO_CUBE
    bbox = detection["bbox"]
    angle = cube_angle(frame, bbox)
    print(f"Box: {[round(v, 1) for v in bbox]} | cube angle: "
          f"{'unknown' if angle is None else f'{angle:+.1f} deg'}")

    # ---- predict ----
    predicted = policy.predict(bbox, frame_shape=None, current_joints=BASE_CONFIGURATION,frame=frame, cube_angle=angle)
    target = clamp_to_demos(predicted, policy)
    target["gripper"] = max(target["gripper"], GRIPPER_MIN_OPEN)
    hover = hover_pose(target)
    print("Grasp pose: " + ", ".join(f"{j} {target[j]:.1f}" for j in JOINTS) + f"  ({approach} approach)")

    if approach == "direct":
        # ---- 1. pan toward the cube, arm still up ----
        if not ask("Next: pan toward the cube.", step_mode):
            return ABORTED
        scanning.move_smooth({"shoulder_pan": target["shoulder_pan"]}, duration=MOVE_DURATION)

        # ---- 2. straight to the grasp pose, all other joints at once (the move that can hit the table) ----
        if not ask("Next: move straight to the grasp pose.", step_mode, always=confirm_descend):
            return ABORTED
        scanning.move_smooth({j: target[j] for j in JOINTS}, duration=DESCEND_DURATION)
    else:
        # ---- 1. turn toward the cube and open, arm still up ----
        if not ask("Next: pan / roll toward the cube and open the gripper.", step_mode):
            return ABORTED
        scanning.move_smooth({j: target[j] for j in ("shoulder_pan", "wrist_roll", "gripper")},
                             duration=MOVE_DURATION)

        # ---- 2. hover above it ----
        if not ask("Next: move to the hover pose above the cube.", step_mode):
            return ABORTED
        scanning.move_smooth({j: hover[j] for j in ("shoulder_lift", "elbow_flex", "wrist_flex")},
                             duration=MOVE_DURATION)

        # ---- 3. descend (the move that can hit the table) ----
        if not ask("Next: descend onto the cube.", step_mode, always=confirm_descend):
            return ABORTED
        scanning.move_smooth({"shoulder_lift": target["shoulder_lift"]}, duration=DESCEND_DURATION)

    # ---- grasp ----
    if not ask("Next: close the gripper.", step_mode):
        return ABORTED
    print("Closing gripper...")
    close_gripper()

    # ---- lift back up ----
    print("Lifting...")
    if approach == "hover":
        scanning.move_smooth({"shoulder_lift": hover["shoulder_lift"]}, duration=DESCEND_DURATION)
    scanning.move_smooth({j: v for j, v in BASE_CONFIGURATION.items() if j != "gripper"},
                         duration=DESCEND_DURATION if approach == "direct" else MOVE_DURATION)

    if judge == "gripper":
        success = gripper_holds_something()
    else:
        success = input("Is the cube in the gripper? (y/n): ").strip().lower() == "y"
    log_attempt(frame, bbox, angle, predicted, target, success)

    if success:
        if drop_on_success:
            print("Dropping the cube...")
            scanning.move_smooth(DROPPING_POSE, duration=MOVE_DURATION)
            scanning.move_smooth({"gripper": 75})
        return SUCCESS
    scanning.move_smooth({"gripper": GRIPPER_MIN_OPEN})
    return FAILED


# ------------------------------------------------
# MAIN
# ------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Run the trained grasp model on the arm")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--no-step", action="store_true",
                        help="don't ask before every move (it still asks before going down to the cube)")
    parser.add_argument("--approach", choices=["direct", "hover"], default=APPROACH,
                        help="direct: straight to the grasp pose; hover: above the cube first, then down")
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
                attempt_grasp(camera, policy, step_mode, approach=args.approach)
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
