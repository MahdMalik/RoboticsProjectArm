# ------------------------
# test_connections.py
# Checks every USB connection controller.py uses (arm servo bus, rover Arduino, camera),
# then closes each one cleanly so controller.py can be started right after.
#
#   python src/robotics/test_connections.py
#
# Nothing moves: the arm is only read (torque is left exactly as it was), the rover only gets a
# handshake and a STOP, and the camera grabs one frame. Exit code 0 = everything OK.
#
# Why it's safe to run controller.py afterwards:
#   - every port is closed in a `finally`, even on errors or Ctrl+C, and the process then exits,
#     so the OS frees anything left over
#   - the Arduino is never left in its bootloader: opening the port resets it (same as
#     controller.py does), and the test waits for the real sketch to answer the handshake.
#     Nothing is sent that the bootloader would treat as an upload, so it always times out and
#     starts the sketch. Closing the port may reset it once more, which is harmless:
#     controller.py resets it again anyway when it opens the port and retries its handshake.
#   - YOLO / the grasp model are never loaded, so it's quick and doesn't touch the GPU
# ------------------------
import os
import sys
import time

from serial.tools import list_ports

from arduino_comm import ArduinoComm, BAUD_RATE, PORT as ARDUINO_PORT, find_arduino_port

# same values as scanning.py (importing scanning would load YOLO, which this test avoids)
ARM_PORT = "/dev/ttyACM0"
ARM_MOTORS = {
    "shoulder_pan": 1,
    "shoulder_lift": 2,
    "elbow_flex": 3,
    "wrist_flex": 4,
    "wrist_roll": 5,
    "gripper": 6,
}
CAMERA_INDEX = 0

# servo supply voltage below this (volts) is suspicious for the SO-100's STS3215s
LOW_SERVO_VOLTS = 4.5
HOT_SERVO_CELSIUS = 60


def port_users(path):
    """PIDs + command lines of processes that have `path` open (Linux only, best effort)."""
    users = []
    try:
        target = os.path.realpath(path)
    except OSError:
        return users
    for pid in os.listdir("/proc") if os.path.isdir("/proc") else []:
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        fd_dir = f"/proc/{pid}/fd"
        try:
            for fd in os.listdir(fd_dir):
                if os.path.realpath(os.path.join(fd_dir, fd)) == target:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                    users.append(f"PID {pid}: {cmd}")
                    break
        except (PermissionError, FileNotFoundError, ProcessLookupError):
            continue
    return users


def check_not_busy(path, name):
    """A port another process still holds (e.g. a controller.py that never exited) fails later in
    confusing ways, so name the culprit up front."""
    users = port_users(path)
    if users:
        print(f"  {name}: {path} is already open by another process:")
        for u in users:
            print(f"    {u}")
        print(f"  Stop it first (e.g. `kill <PID>`), then run this test again.")
        return False
    return True


def list_serial_ports():
    print("USB serial ports the system sees:")
    ports = [p for p in list_ports.comports() if p.vid is not None]
    if not ports:
        print("  (none: check cables / power, and `sudo dmesg | tail`)")
    for p in ports:
        print(f"  {p.device:15s} {p.vid:04x}:{p.pid:04x}  {p.description}")
    print()


# ------------------------------------------------
# ARM (Feetech servo bus)
# ------------------------------------------------
def test_arm():
    print("== Arm servo bus ==")
    if not os.path.exists(ARM_PORT):
        print(f"  FAIL: {ARM_PORT} doesn't exist (arm board unplugged, or it came back as another "
              "ttyACM number after a USB drop: unplug/replug it or reboot)")
        return False
    if not check_not_busy(ARM_PORT, "arm"):
        return False

    from lerobot.motors import Motor, MotorNormMode
    from lerobot.motors.feetech import FeetechMotorsBus

    bus = FeetechMotorsBus(
        port=ARM_PORT,
        motors={
            name: Motor(i, "sts3215", MotorNormMode.RANGE_0_100 if name == "gripper" else MotorNormMode.DEGREES)
            for name, i in ARM_MOTORS.items()
        },
    )
    connected = False
    ok = True
    try:
        try:
            # handshake=True pings all 6 ids, the same check controller.py's connect() does
            bus.connect()
            connected = True
        except Exception as e:
            print(f"  FAIL: {e}")
            print("  The board answers on USB but the servos don't: check the servo power supply, "
                  "the board's USB/ESP32 jumper, and the servo cable chain.")
            return False

        # raw reads only (no calibration needed, nothing written, torque untouched)
        for name in ARM_MOTORS:
            try:
                pos = bus.read("Present_Position", name, normalize=False, num_retry=2)
                volts = bus.read("Present_Voltage", name, normalize=False, num_retry=2) / 10
                temp = bus.read("Present_Temperature", name, normalize=False, num_retry=2)
                torque = bus.read("Torque_Enable", name, normalize=False, num_retry=2)
            except Exception as e:
                ok = False
                msg = str(e)
                hint = (" -> overload protection tripped: power-cycle the arm"
                        if "Overload" in msg else "")
                print(f"  FAIL {name:13s} {msg.splitlines()[-1]}{hint}")
                continue
            notes = []
            if volts < LOW_SERVO_VOLTS:
                notes.append("LOW VOLTAGE")
            if temp >= HOT_SERVO_CELSIUS:
                notes.append("HOT")
            print(f"  ok   {name:13s} pos {pos:5d} raw | {volts:4.1f} V | {temp:3d} C | "
                  f"torque {'on ' if torque else 'off'}" + (f"  <- {', '.join(notes)}" if notes else ""))
        print("  PASS" if ok else "  FAIL: some servos didn't answer cleanly")
        return ok
    finally:
        if connected:
            try:
                # leave torque exactly as it was (True would drop an arm that's holding something)
                bus.disconnect(disable_torque=False)
            except Exception as e:
                print(f"  WARNING: closing the arm port reported: {e}")
        print()


# ------------------------------------------------
# ROVER (Arduino)
# ------------------------------------------------
def test_arduino():
    print("== Rover Arduino ==")
    comm = None
    try:
        try:
            # same choice as controller.py: auto-detect, never the arm's port
            port = ARDUINO_PORT or find_arduino_port(exclude=[ARM_PORT])
        except Exception as e:
            print(f"  FAIL: {e}")
            return False
        if not check_not_busy(port, "rover"):
            return False
        try:
            comm = ArduinoComm(BAUD_RATE, port)
        except Exception as e:
            print(f"  FAIL: couldn't open {port}: {e}")
            return False
        # the board reboots when the port opens and calibrates its gyro: keep it still
        if not comm.Handshake():
            print("  FAIL: no handshake reply (sketch not running? wrong firmware? try replugging)")
            return False
        print("  handshake ok")
        result = comm.Stop()
        print(f"  stop -> {result}")
        print("  PASS")
        return True
    finally:
        if comm is not None:
            try:
                comm.Cleanup()
            except Exception as e:
                print(f"  WARNING: closing the Arduino port reported: {e}")
        print()


# ------------------------------------------------
# CAMERA
# ------------------------------------------------
def test_camera():
    print("== Camera ==")
    from camera.camera import Camera

    camera = None
    try:
        try:
            camera = Camera(CAMERA_INDEX)
            frame = camera.get_frame()
        except Exception as e:
            print(f"  FAIL: {e} (is another program using /dev/video{CAMERA_INDEX}?)")
            if os.path.exists(f"/dev/video{CAMERA_INDEX}"):
                for u in port_users(f"/dev/video{CAMERA_INDEX}"):
                    print(f"    held by {u}")
            return False
        print(f"  frame {frame.shape[1]}x{frame.shape[0]}")
        print("  PASS")
        return True
    finally:
        if camera is not None:
            camera.release()
        print()


def main():
    list_serial_ports()
    results = {}
    try:
        results["arm"] = test_arm()
        results["rover"] = test_arduino()
        results["camera"] = test_camera()
    except KeyboardInterrupt:
        print("\nInterrupted (every port opened so far was closed).")
        return 1

    print("== Summary ==")
    for name, ok in results.items():
        print(f"  {name:7s} {'PASS' if ok else 'FAIL'}")
    if all(results.values()):
        # give the Arduino a moment to finish the reboot the port close may trigger
        time.sleep(0.5)
        print("\nAll connections OK, everything closed. Safe to run controller.py now.")
        return 0
    print("\nFix the FAILs above before running controller.py.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
