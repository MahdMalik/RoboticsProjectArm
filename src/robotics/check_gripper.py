# -----------------------
# check_gripper.py
# Finds out what gripper reading "fully closed" really is right now.
#
#   python src/robotics/check_gripper.py
#
# 1. Compares the calibration stored IN THE SERVOS (EEPROM) with include/robot-config.json.
#    The code normalizes with the file, the servo moves by its own EEPROM values; if they
#    disagree every reading is shifted.
# 2. Turns torque off on the GRIPPER ONLY (the rest of the arm keeps holding its pose) and
#    prints the gripper reading live while you squeeze the fingers shut by hand and open them.
#    The smallest reading with the fingers just touching = the real "closed" value. Put it in
#    GRIPPER_CLOSED (grasp_inference.py).
# Doesn't import scanning, so YOLO isn't loaded. Torque is turned back on at the end.
# -----------------------
import json
import time

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import MotorCalibration

ARM_PORT = "/dev/ttyACM0"
CALIBRATION_FILE = "include/robot-config.json"
WATCH_SECONDS = 20
MOTORS = {
    "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
    "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
    "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
    "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
    "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
    "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
}


def load_calibration(path):
    with open(path) as f:
        data = json.load(f)
    return {name: MotorCalibration(**value) for name, value in data.items()}


def main():
    file_cal = load_calibration(CALIBRATION_FILE)
    bus = FeetechMotorsBus(port=ARM_PORT, motors=MOTORS, calibration=file_cal)
    bus.connect()
    torque_off = False
    try:
        # ---- 1. servo EEPROM vs the file ----
        print("Calibration: servo EEPROM vs robot-config.json")
        servo_cal = bus.read_calibration()
        mismatches = 0
        for name in MOTORS:
            s, f = servo_cal[name], file_cal[name]
            same = (s.homing_offset, s.range_min, s.range_max) == (f.homing_offset, f.range_min, f.range_max)
            mismatches += not same
            print(f"  {name:14s} servo offset {s.homing_offset:6d} min {s.range_min:5d} max {s.range_max:5d} | "
                  f"file offset {f.homing_offset:6d} min {f.range_min:5d} max {f.range_max:5d}  "
                  f"{'ok' if same else '<-- DIFFERENT'}")
        if mismatches:
            print("  -> the servos don't match the file. Readings and goals are shifted for those motors.")

        # ---- 2. live gripper reading, torque off on the gripper only ----
        print(f"\nGripper torque OFF for {WATCH_SECONDS} s (the rest of the arm stays on).")
        print("Squeeze the fingers shut by hand (just touching), then open them all the way.\n")
        bus.write("Torque_Enable", "gripper", 0)
        torque_off = True
        low = high = None
        end = time.time() + WATCH_SECONDS
        while time.time() < end:
            raw = bus.read("Present_Position", "gripper", normalize=False)
            value = bus.read("Present_Position", "gripper")
            low = value if low is None else min(low, value)
            high = value if high is None else max(high, value)
            print(f"\r  gripper {value:6.1f}  (raw {raw:5d})   lowest {low:6.1f}  highest {high:6.1f}   ",
                  end="", flush=True)
            time.sleep(0.1)
        print("\n")
        f = file_cal["gripper"]
        print(f"Lowest reading: {low:.1f}  (the code currently treats 50 as closed)")
        if low <= 0.5:
            print(f"  It hit 0 = the calibration's range_min ({f.range_min} raw): readings below that are "
                  "cut off, so the real closed point is at or past the end of the calibrated range.\n"
                  "  The gripper needs recalibrating (range_min) before a closed value can be trusted.")
        else:
            print(f"  -> set GRIPPER_CLOSED = {round(low + 1)} in grasp_inference.py "
                  "(1 above the touching point, so the servo isn't pushing the fingers into each other)")
        if high >= 99.5:
            print(f"  Fully open hit 100 = the calibration's range_max ({f.range_max} raw), readings above "
                  "that are cut off too.")
    finally:
        if torque_off:
            try:
                # hold where the fingers are now instead of snapping to an old goal
                bus.write("Goal_Position", "gripper", bus.read("Present_Position", "gripper"))
                bus.write("Torque_Enable", "gripper", 1)
                print("Gripper torque back ON.")
            except Exception as e:
                print(f"WARNING: couldn't turn gripper torque back on ({e}).")
        # keep the arm holding its pose, same as test_connections.py
        bus.disconnect(disable_torque=False)


if __name__ == "__main__":
    main()
