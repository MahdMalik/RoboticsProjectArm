# ------------------------
# controller.py
# Author: Stephen Belcher
# ------------------------
import faulthandler
import os
import sys
import time

# must run before ANY import that pulls in ultralytics / huggingface (`import scanning` loads
# YOLO), setting them after that is too late. vision/object_detection.py sets them too.
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# this PyTorch has no ready-made GPU code for the Orin (compute capability 8.7, see the warning at
# startup), so CUDA compiles it on the fly at startup (the 10 s in the YOLO warm-up) and caches
# the result on disk. A bigger cache (4 GB) so it isn't thrown out and recompiled every run.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))

# ---- startup timing: find what makes startup slow ----
# every step prints how long since the program started. If startup is still going after
# STARTUP_HANG_DUMP_SECONDS, Python prints the stack of every thread (repeating), which shows
# exactly which line it's stuck on. It's switched off once the Arduino handshake is done.
STARTUP_HANG_DUMP_SECONDS = 10
_START = time.perf_counter()


def startup_step(message):
    print(f"[startup {time.perf_counter() - _START:5.1f}s] {message}", flush=True)


faulthandler.dump_traceback_later(STARTUP_HANG_DUMP_SECONDS, repeat=True, file=sys.stderr)

startup_step("importing scanning (torch, lerobot, YOLO load + warmup)...")
import scanning
startup_step("importing align_robot / approach / grasp_inference...")
import align_robot
import approach
import grasp_inference

from arduino_comm import ArduinoComm, BAUD_RATE, PORT
from camera.camera import Camera
from grasp_policy import GraspPolicy, DEFAULT_MODEL_PATH
startup_step("imports done")

# how many real grasps (arm went down and closed) to try in ONE visit to the grasp state. After a
# miss the arm goes back to the grasp base pose and looks again: cube still in view -> grasp
# again right there, cube gone (knocked away) -> search for it again (scan -> align -> approach).
# All misses used up -> also search again. The count starts over every time the grasp state is
# entered, so each fresh approach gets the full number of tries.
MAX_GRASP_ATTEMPTS = 5
# how many times to go back to searching from the grasp state (cube not visible from the grasp
# pose, or MAX_GRASP_ATTEMPTS misses in a row) before giving up on the whole run
MAX_RESEARCHES = 1
# True: press p before the arm descends onto the cube (x skips it). False: fully hands-off run
CONFIRM_DESCEND = False
# after a successful grasp everything stops (rover stopped, no more searching) and the program
# ends with the arm still holding the cube: torque is left on, so the arm stays where it is.
# False = old behavior: hold HOLD_SECONDS, then torque off (the arm goes limp, the cube drops).
KEEP_HOLDING = True
HOLD_SECONDS = 5

BASE_CONFIGURATION = {
        "shoulder_pan": 0.0,
        "shoulder_lift": -100.0,
        "elbow_flex": 115.0,
        "wrist_flex": 20.0,
        "wrist_roll": 10.0,
        # 50 is fully closed (the fingers touch). Anything lower makes the servo push the
        # fingers into each other until its overload protection trips ("Overload error!" on
        # id 6). This used to be 20, which is what crashed the run after a missed grasp.
        "gripper": grasp_inference.GRIPPER_CLOSED,
        }


def main():

    camera = None
    comm = None
    connected = False
    grasped = False
    # True once the cube has been let go of (delivered, or it fell out on the way back): nothing
    # left to hold, so the joints are released at the end instead of staying locked
    released_cube = False
    trials = [] #Record of trials for data collection

    try:

        # load the grasp model first so a missing/broken model fails before anything moves
        startup_step("loading grasp model...")
        policy = GraspPolicy.load(DEFAULT_MODEL_PATH)
        print(f"Loaded grasp model {DEFAULT_MODEL_PATH}")

        # ------------------------------------------------
        # 1. INITIALIZE HARDWARE
        # ------------------------------------------------

        startup_step("connecting arm servo bus...")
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

        startup_step("moving arm to base pose...")
        scanning.move_smooth(BASE_CONFIGURATION)

        # where the empty gripper's fingers actually meet: "closed" moved since the demos (50
        # left them open), so it's measured every run instead of trusted. Nothing is held yet.
        startup_step("measuring the closed gripper...")
        BASE_CONFIGURATION["gripper"] = grasp_inference.find_gripper_closed()

        startup_step("opening camera...")
        camera = Camera()
        print("Camera connected.")
        # start the approach's cube tracker now: its first YOLO run on its own thread is slow
        # (seconds), better here than with the rover already moving
        startup_step("warming up the cube tracker thread...")
        approach.get_tracker(camera)

        original_pan = scanning.bus.read(
            "Present_Position",
            "shoulder_pan"
        )

        print(f"Original shoulder pan: {original_pan:.2f}°")

        # one rover connection for the whole run, opening the port reboots the Arduino
        # PORT None = find the Arduino automatically, never picking the arm's servo bus port
        startup_step("opening Arduino port (the board reboots, about 2 s)...")
        comm = ArduinoComm(BAUD_RATE, PORT, exclude_ports=[scanning.PORT])
        startup_step("Arduino handshake...")
        if not comm.Handshake():
            print("Error: Arduino did not respond to handshake.")
            return
        print("Arduino connected.")
        faulthandler.cancel_dump_traceback_later()
        startup_step("startup done")
        researches = 0
        grasped = False
        stop = False
        centered_pan = 0.0
        # ------------------------------------------------
        # 2. SCANNING / CENTERING
        # ------------------------------------------------
        #start loop: scan -> align -> approach -> grasp, repeat until keyboard interrupt
        while True:
            while not grasped and not stop:
                print("\nStarting scanning and centering...")

                centered_pan = scanning.run_algorithm(
                    camera,
                    original_pan,
                    0
                )

                print("\nSCANNING COMPLETE")
                print(f"Centered pan angle: {centered_pan:.2f}°")

                scanning.move_smooth({"shoulder_pan": 0.0})
                print("Shoulder pan returned to 0 degrees.")
                # ------------------------------------------------
                # 3. Robot Alignment
                # ------------------------------------------------

                if abs(centered_pan) >= 1:
                    aligned = align_robot.run_algorithm(camera, centered_pan, comm, 0)
                else:
                    aligned = True
                if aligned:
                    print("\nROBOT ALIGNMENT COMPLETE")
                else:
                    print("\nROBOT ALIGNMENT FAILED")
                    continue

                # ----------------
                # 4. Approach
                # ----------------
                in_range = approach.run_algorithm(camera, comm)
                if in_range:
                    print("\nAPPROACH SUCCESSFUL")
                else:
                    print("\nAPPROACH FAILED")
                    continue

                # ----------------
                # 5. Grasp (retry in place while the cube is still in view)
                # ----------------
                # attempt_grasp starts by moving to the grasp base pose and looking for the cube, so
                # calling it again after a miss IS the "go back to base and check" step: it returns
                # NO_CUBE without moving toward anything if the cube is no longer visible.
                # misses are counted per visit to this state, every new approach starts from 0
                grasp_attempts = 0
                research = False
                while True:
                    print(f"\nGRASP (attempts used {grasp_attempts}/{MAX_GRASP_ATTEMPTS})")
                    result = grasp_inference.attempt_grasp(
                        camera, policy,
                        step_mode=False,
                        confirm_descend=CONFIRM_DESCEND,
                        judge="gripper",
                        drop_on_success=False,
                    )
                    grasp_attempts += 1

                    if result == grasp_inference.SUCCESS:
                        grasped = True
                        # stop everything right away: the rover, and no more searching or grasping
                        comm.Stop()
                        print("\nGRASP SUCCESSFUL, holding the cube. Stopping everything.")
                        break
                    if result == grasp_inference.ABORTED:
                        print("\nGRASP ABORTED by user, stopping.")
                        trials.append([ "Aborted", grasp_attempts])
                        stop = True
                        break
                    if result == grasp_inference.NO_CUBE:
                        print("\nCUBE NOT VISIBLE from the grasp pose.")
                        research = True
                        break

                    # FAILED: the gripper closed on nothing
                    print(f"\nGRASP FAILED ({grasp_attempts}/{MAX_GRASP_ATTEMPTS} this visit)")
                    if grasp_attempts >= MAX_GRASP_ATTEMPTS:
                        print(f"{MAX_GRASP_ATTEMPTS} misses in a row from here.")
                        trials.append(["Missed", grasp_attempts])
                        research = True
                        break
                    print("Back to the grasp base pose to look for the cube again...")

                # leaving the grasp state to search again (scan -> align -> approach), the next
                # visit starts with a fresh grasp_attempts count
                if research:
                    researches += 1
                    if researches >= MAX_RESEARCHES:
                        print(f"Giving up after going back to searching {MAX_RESEARCHES} times.")
                        trials.append(["Lost", grasp_attempts])
                        stop = True
                    else:
                        print(f"Searching for the cube again ({researches}/{MAX_RESEARCHES})")

                if not grasped and not stop:
                    # back to the scanning pose before searching again
                    scanning.move_smooth(BASE_CONFIGURATION)

            if grasped:
                print("\nDONE: cube picked up, stopping.")
                if KEEP_HOLDING:
                    print("The arm keeps holding the cube (torque stays on after the program ends). "
                        "To release it, run a script that turns torque off, or power-cycle the arm.")
                else:
                    # turning torque off below lets the arm go limp and drop the cube
                    print(f"Holding the cube for {HOLD_SECONDS} s, then releasing the arm "
                        "(torque off, the cube will drop)...")
                    time.sleep(HOLD_SECONDS)

            #------------------
            # Return Algorithm
            # -----------------
            fetch = True
            # No matter what, return back
            if fetch:
                comm.Right(180)
                return_pan = scanning.run_algorithm(camera, original_pan, 1)
                print("\nSCANNING COMPLETE")
                print(f"Return pan angle: {return_pan:.2f}°")
                
                scanning.move_smooth({"shoulder_pan": 0.0})

                if abs(return_pan) >= 1:
                    return_aligned = align_robot.run_algorithm(camera, return_pan, comm, 1)
                else:
                    return_aligned = True
                if return_aligned:
                    print("\nROBOT ALIGNMENT COMPLETE")
                else:
                    print("\nROBOT ALIGNMENT FAILED")
                in_return_range = approach.run_algorithm(camera, comm, 1)
                if in_return_range:
                    print("\nAPPROACH SUCCESSFUL")
                    comm.Stop()
                    # the cube may have slipped out on the way back: squeeze again first (same check
                    # as after the lift), only drop and call it delivered if it's still there
                    if grasp_inference.gripper_holds_something():
                        # same drop as data collection: DROPPING_POSE, then open the gripper
                        grasp_inference.drop_cube()
                        print("\nDONE: cube delivered to the return target.")
                        trials.append(["Delivered", grasp_attempts])
                    else:
                        print("\nThe cube fell out somewhere on the way back, nothing to drop.")
                        trials.append(["Dropped", grasp_attempts])
                        # wait 3 seconds so the user can pick up the cube before the arm folds back to the base pose and releases torque
                        time.sleep(3)
                    released_cube = True
                    # fold back to the base pose before the torque goes off at the end, so the arm
                    # settles from there instead of dropping from the outstretched drop pose
                    #print("Moving to the base pose, then releasing the joints.")
                    scanning.move_smooth(BASE_CONFIGURATION)
                else:
                    print("\nAPPROACH FAILED, still holding the cube")
                    trials.append(["Held", grasp_attempts])
                comm.Left(180) #turn back around to original orientation
                #reset all variables for next run
                grasped = False
                released_cube = False
                stop = False
                researches = 0
                grasp_attempts = 0
                in_range = False
                centered_pan = 0.0
        
    except KeyboardInterrupt:
        print("\nProgram interrupted by user.")
        #print the trials for data collection
        print("\nTrials:")
        for trial in trials:
            print(f"Result: {trial[0]}, Grasp Attempts: {trial[1]}")

    finally:
        faulthandler.cancel_dump_traceback_later()

        # the tracker thread reads the camera, stop it first
        try:
            approach.close_tracker()
        except Exception as e:
            print(f"WARNING: couldn't stop the cube tracker ({e}).")
        if camera is not None:
            camera.release()
        if comm is not None:
            comm.Stop()
            comm.Cleanup()
        #disconnect hardware
        if connected:
            holding = grasped and KEEP_HOLDING and not released_cube
            if not holding:
                # Disable torque. One at a time and never raising: a servo that tripped its
                # overload protection answers every packet with an error, and that must not
                # stop the others from being turned off (or hide the real error above).
                for m in scanning.MOTORS:
                    try:
                        scanning.bus.write("Torque_Enable", m, 0)
                    except Exception as e:
                        print(f"WARNING: couldn't turn torque off on {m} ({e}).")

            # disconnect() turns torque off by default, which would drop a held cube
            try:
                scanning.bus.disconnect(disable_torque=not holding)
            except Exception as e:
                print(f"WARNING: disconnect reported an error ({e}).")

            print("Disconnected.")
        print("\nController finished.")

if __name__ == "__main__":
    main()
