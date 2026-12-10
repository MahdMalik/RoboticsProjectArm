# -------------------------------------------
# base_config.py
# PURPOSE:
# Verify that the arm is reachable, then move it safely to its base pose.
# -------------------------------------------

import json
import time
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import MotorCalibration


PORT = "/dev/ttyACM0"
CALIBRATION_FILE = Path(__file__).resolve().parents[2] / "include" / "robot-config.json"
MOTORS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

BASE_CONFIGURATION = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -100.0,
    "elbow_flex": 115.0,
    "wrist_flex": 50.0,
    "wrist_roll": 10.0,
    "gripper": 50.0,
}

MOVE_DURATION = 1.0
MOVE_STEPS = 20
POSITION_TOLERANCE = 2.0
POSITION_TIMEOUT = 3.0
RETRIES = 2


def create_bus() -> FeetechMotorsBus:
    """Create the arm bus without importing scanning, camera, or YOLO code."""
    return FeetechMotorsBus(
        port=PORT,
        motors={
            "shoulder_pan": Motor(1, "sts3215", MotorNormMode.DEGREES),
            "shoulder_lift": Motor(2, "sts3215", MotorNormMode.DEGREES),
            "elbow_flex": Motor(3, "sts3215", MotorNormMode.DEGREES),
            "wrist_flex": Motor(4, "sts3215", MotorNormMode.DEGREES),
            "wrist_roll": Motor(5, "sts3215", MotorNormMode.DEGREES),
            "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
        },
    )


def load_calibration(path: Path) -> dict[str, MotorCalibration]:
    with path.open() as file:
        data = json.load(file)
    return {
        name: MotorCalibration(
            id=value["id"],
            drive_mode=value["drive_mode"],
            homing_offset=value["homing_offset"],
            range_min=value["range_min"],
            range_max=value["range_max"],
        )
        for name, value in data.items()
    }


def read_positions(bus: FeetechMotorsBus) -> dict[str, float]:
    return {
        motor: bus.read("Present_Position", motor, num_retry=RETRIES)
        for motor in MOTORS
    }


def verify_arm_connection(bus: FeetechMotorsBus) -> dict[str, float]:
    """Require a read response from every joint before sending movement commands."""
    positions = {}
    failures = []
    for motor in MOTORS:
        try:
            positions[motor] = bus.read("Present_Position", motor, num_retry=RETRIES)
        except (ConnectionError, RuntimeError) as error:
            failures.append(f"{motor}: {error}")

    if failures:
        raise ConnectionError("Arm preflight failed; no movement was sent.\n" + "\n".join(failures))

    return positions


def enable_torque_safely(bus: FeetechMotorsBus, positions: dict[str, float]) -> None:
    """Hold the current pose, enable torque without write acknowledgements, and verify it."""
    # Sync writes do not request a status packet. This is required because ID 4 does
    # not return write acknowledgements even though it can answer read requests.
    bus.sync_write("Goal_Position", positions, num_retry=RETRIES)
    bus.sync_write("Torque_Enable", {motor: 1 for motor in MOTORS}, num_retry=RETRIES)

    time.sleep(0.05)
    disabled = [
        motor
        for motor in MOTORS
        if bus.read("Torque_Enable", motor, num_retry=RETRIES) != 1
    ]
    if disabled:
        raise RuntimeError(f"Torque verification failed for: {', '.join(disabled)}")


def move_to_base_configuration(bus: FeetechMotorsBus, starts: dict[str, float]) -> None:
    """Move all joints together, without requiring a write response from each servo."""
    for step in range(1, MOVE_STEPS + 1):
        progress = step / MOVE_STEPS
        eased = progress * progress * (3.0 - 2.0 * progress)
        positions = {
            motor: starts[motor] + (BASE_CONFIGURATION[motor] - starts[motor]) * eased
            for motor in MOTORS
        }
        bus.sync_write("Goal_Position", positions, num_retry=RETRIES)
        time.sleep(MOVE_DURATION / MOVE_STEPS)

    deadline = time.monotonic() + POSITION_TIMEOUT
    while time.monotonic() < deadline:
        current = read_positions(bus)
        if all(abs(current[motor] - BASE_CONFIGURATION[motor]) <= POSITION_TOLERANCE for motor in MOTORS):
            print("Base configuration reached.")
            return
        time.sleep(0.05)

    raise TimeoutError("Arm did not reach the base configuration before the timeout.")


def main() -> None:
    bus = create_bus()
    connected = False
    try:
        bus.connect()
        connected = True
        print("Bus connected.")
        bus.calibration = load_calibration(CALIBRATION_FILE)
        print("Calibration loaded.")

        starts = verify_arm_connection(bus)
        print("Arm connection verified.")
        enable_torque_safely(bus, starts)
        print("Torque enabled and verified.")
        move_to_base_configuration(bus, starts)
    except KeyboardInterrupt:
        print("\nProgram interrupted.")
    finally:
        if connected:
            try:
                # This also does not wait for status packets, so cleanup is attempted
                # even if a motor stopped acknowledging writes.
                bus.sync_write("Torque_Enable", {motor: 0 for motor in MOTORS}, num_retry=RETRIES)
                print("Torque disable command sent.")
            except (ConnectionError, RuntimeError) as error:
                print(f"WARNING: Could not send torque-disable command: {error}")
            finally:
                bus.disconnect()
                print("Bus disconnected.")


if __name__ == "__main__":
    main()
