# ------------------------
# controller.py
# Author: Stephen Belcher
# ------------------------
import scanning
import align_robot
import approach

from arduino_comm import ArduinoComm, BAUD_RATE, PORT
from camera.camera import Camera

BASE_CONFIGURATION = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -100.0,
        "elbow_flex": 115.0,
        "wrist_flex": 20.0,
        "wrist_roll": 10.0,
        "gripper": 20.0,
        }


def main():

    camera = None
    comm = None
    connected = False

    try:

        # ------------------------------------------------
        # 1. INITIALIZE HARDWARE
        # ------------------------------------------------

        scanning.bus.connect()
        connected = True
        print("Successfully connected to motor bus.")

        scanning.bus.calibration = scanning.load_calibration(scanning.CALIBRATION_FILE)
        print("Loaded calibration file.")

        for m in scanning.MOTORS:

            scanning.bus.write(
                "Operating_Mode",
                m,
                scanning.OperatingMode.POSITION.value
            )

            scanning.bus.write("Torque_Enable", m, 1)

        scanning.move_smooth(BASE_CONFIGURATION)

        camera = Camera()
        print("Camera connected.")

        original_pan = scanning.bus.read(
            "Present_Position",
            "shoulder_pan"
        )

        print(f"Original shoulder pan: {original_pan:.2f}°")

        # one rover connection for the whole run, opening the port reboots the Arduino
        comm = ArduinoComm(BAUD_RATE, PORT)
        if not comm.Handshake():
            print("Error: Arduino did not respond to handshake.")
            return
        print("Arduino connected.")
        scanned = False
        aligned = False
        in_range = False
        # ------------------------------------------------
        # 2. SCANNING / CENTERING
        # ------------------------------------------------
        while not scanned or not aligned or not in_range:
            print("\nStarting scanning and centering...")

            centered_pan = scanning.run_algorithm(
                camera,
                original_pan
            )

            print("\nSCANNING COMPLETE")
            scanned = True
            print(f"Centered pan angle: {centered_pan:.2f}°")

            scanning.move_smooth({"shoulder_pan": 0.0})
            print("Shoulder pan returned to 0 degrees.")
            # ------------------------------------------------
            # 3. Robot Alignment
            # ------------------------------------------------

            if abs(centered_pan) >= 1:
                aligned = align_robot.run_algorithm(camera, centered_pan, comm)
            else:
                aligned = True
            if aligned:
                print("\nROBOT ALIGNMENT COMPLETE")
            else:
                print("\nROBOT ALIGNMENT FAILED")
                scanned = False
                continue

            # ----------------
            # 4. Approach
            # ----------------
            in_range = approach.run_algorithm(camera, comm)
            if in_range:
                print("\nAPPROACH SUCCESSFUL")
            else:
                print("\nAPPROACH FAILED")
                scanned = False
                aligned = False
                continue
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")

    except scanning.OscillationLimitReached as e:
        # keeps overshooting back and forth, stop everything instead of looping forever
        print(f"\nSTOPPING: {e}")

    finally:

        if camera is not None:
            camera.release()
        if comm is not None:
            comm.Stop()
            comm.Cleanup()
        #disconnect hardware
        if connected:
        # Disable torque
            for m in scanning.MOTORS:
                scanning.bus.write("Torque_Enable", m, 0)

            scanning.bus.disconnect()

            print("Disconnected.")
        print("\nController finished.")

if __name__ == "__main__":
    main()
