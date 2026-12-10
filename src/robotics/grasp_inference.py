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

# gripper values from data_collection: 50 was closed, the demos opened it to about 57-92.
# Only the starting guess now: find_gripper_closed() measures the real empty-closed point at
# startup (controller.py) and stores it in gripper_closed, everything below uses that.
GRIPPER_CLOSED = 50.0
gripper_closed = GRIPPER_CLOSED
# never command the gripper below this, whatever happens (0-100 scale)
GRIPPER_FLOOR = 15.0
# open at least this wide before going down, wider than the model's guess if needed
GRIPPER_MIN_OPEN = 80.0
# how far the gripper opens to let go of the cube (same as data_collection's drop)
DROP_GRIPPER_OPEN = 75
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
# judge="gripper": after lifting, a gripper still this far above gripper_closed means the
# cube is between the fingers (an empty gripper closes all the way to gripper_closed)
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
# ...or the servo's load (0.1% of max torque) is above this = pushing against something.
# The torque limit is 500, so a stall reads around there. The load is printed on every close,
# tune it from those numbers if it stops too early (lower = more sensitive)
GRIPPER_STALL_LOAD = 350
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


def _close_until_resistance(floor, closed_at=None):
    """Step the gripper goal down toward `floor` until the fingers meet resistance (they stop
    moving, or the servo's load climbs) or reach the floor.
    closed_at: the known empty-closed point, reaching it ends the close at once (no resistance,
    nothing in the way) instead of the fingers pushing on each other until the timeout.
    Returns (position, met_resistance)."""
    position = scanning.bus.read("Present_Position", "gripper")
    goal = position
    still = 0
    peak_load = 0
    start = time.perf_counter()
    while time.perf_counter() - start < GRIPPER_CLOSE_TIMEOUT:
        if goal > floor:
            goal = max(goal - GRIPPER_CLOSE_STEP, floor)
            scanning.bus.write("Goal_Position", "gripper", goal)
        time.sleep(GRIPPER_STEP_DELAY)

        new_position = scanning.bus.read("Present_Position", "gripper")
        load = read_gripper_load() or 0
        peak_load = max(peak_load, load)
        still = still + 1 if abs(new_position - position) < GRIPPER_STALL_MOVE else 0
        position = new_position

        if closed_at is not None and position <= closed_at + 1.0:
            return position, False
        # the goal is already past the fingers: they're being held back by something
        pushing = goal < position - GRIPPER_SQUEEZE
        if pushing and (still >= GRIPPER_STALL_CHECKS or load >= GRIPPER_STALL_LOAD):
            why = "load" if load >= GRIPPER_STALL_LOAD else "stopped moving"
            print(f"Gripper met resistance at {position:.1f} ({why}, load {load}, peak {peak_load})")
            return position, True
        if goal <= floor and abs(position - floor) < 1.0:
            print(f"Gripper reached {position:.1f} with no resistance (peak load {peak_load})")
            return position, False
    print(f"WARNING: gripper close timed out at {position:.1f} (peak load {peak_load}).")
    return position, True


def find_gripper_closed():
    """Measure where the EMPTY gripper's fingers meet: close until resistance and remember that
    position in gripper_closed. Call with nothing in the gripper (controller.py does it at
    startup, in the base pose). Afterwards the base poses use it as their gripper value."""
    global gripper_closed
    limit_gripper_torque()
    position, met = _close_until_resistance(GRIPPER_FLOOR)
    # hold right where they met, no squeeze: fingers pushing on each other is what tripped
    # the overload protection before
    scanning.bus.write("Goal_Position", "gripper", position)
    if not met:
        print(f"WARNING: the gripper closed down to the floor ({GRIPPER_FLOOR}) without the fingers "
              "meeting anything. Check it, using that as closed for now.")
    gripper_closed = position
    # the grasp base pose (shared with data_collection) closes the gripper too
    BASE_CONFIGURATION["gripper"] = gripper_closed
    print(f"Empty gripper closes at {gripper_closed:.1f} (was assumed {GRIPPER_CLOSED:.0f})")
    return gripper_closed


def close_gripper():
    """Close until the fingers meet resistance, instead of driving to a fixed value.

    Commanding the gripper straight to closed with a cube in the way leaves the motor stalled
    against it at full effort until something gives (overload trip, hot servo). Instead, when
    the fingers stop moving or the load climbs, the goal is parked GRIPPER_SQUEEZE past where
    they stopped, so the servo holds the cube with a small, steady force.
    Returns where the fingers ended up."""
    position, met = _close_until_resistance(gripper_closed, closed_at=gripper_closed)
    if position <= gripper_closed + 1.0:
        scanning.bus.write("Goal_Position", "gripper", gripper_closed)
        print(f"Gripper closed all the way ({position:.1f}, empty closes at {gripper_closed:.1f}), "
              "nothing in the way.")
        return position
    hold = max(position - GRIPPER_SQUEEZE, gripper_closed)
    scanning.bus.write("Goal_Position", "gripper", hold)
    print(f"Gripper stopped on something at {position:.1f}, holding with goal {hold:.1f} "
          f"(load {read_gripper_load()})")
    return position


def gripper_holds_something():
    """After the lift: fingers still held apart by the cube = success.

    The position alone isn't enough: if the cube slips out during the lift, the fingers only
    close to the parked goal (a few units past where they first stopped) and still look "apart".
    So it closes again until resistance: reaching the empty-closed point = the cube is gone.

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

    # squeeze again: a cube still there stops the fingers, an empty gripper closes all the way
    position, met = _close_until_resistance(gripper_closed, closed_at=gripper_closed)
    held = met and position > gripper_closed + GRIPPER_HELD_MARGIN
    hold = max(position - GRIPPER_SQUEEZE, gripper_closed) if held else gripper_closed
    scanning.bus.write("Goal_Position", "gripper", hold)
    print(f"Gripper re-checked after the lift: at {position:.1f} (empty closes at {gripper_closed:.1f}), "
          f"load {read_gripper_load()} -> {'something is held' if held else 'empty (it fell out)'}")
    return held


def drop_cube():
    """Put the held cube down: the same drop data collection and drop_on_success use
    (DROPPING_POSE, then open the gripper)."""
    print("Dropping the cube...")
    scanning.move_smooth(DROPPING_POSE, duration=MOVE_DURATION)
    scanning.move_smooth({"gripper": DROP_GRIPPER_OPEN})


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
            drop_cube()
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
