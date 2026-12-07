import json

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus
from lerobot.motors.motors_bus import MotorCalibration

PORT = "/dev/ttyACM0"
CALIBRATION_FILE = "include/robot-config.json"


def load_calibration(path):
    with open(path, "r") as f:
        data = json.load(f)
    return {
        name: MotorCalibration(
            id=v["id"],
            drive_mode=v["drive_mode"],
            homing_offset=v["homing_offset"],
            range_min=v["range_min"],
            range_max=v["range_max"],
        )
        for name, v in data.items()
    }


bus = FeetechMotorsBus(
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

bus.connect()
bus.calibration = load_calibration(CALIBRATION_FILE)
print("connected")

for m in bus.motors:
    print(m, bus.read("Present_Position", m))

bus.disconnect()
print("done")
