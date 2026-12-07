import cv2

camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Error: Could not open camera")
    exit()

print("Camera connected.")

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Error: Could not capture image")
            break

        # Print image dimensions
        height, width, channels = frame.shape

        print(f"Captured image: {width}x{height}")

        # Save one image for inspection
        cv2.imwrite("images/camera_test.jpg", frame)

        break

finally:
    camera.release()

print("Camera test complete.")
