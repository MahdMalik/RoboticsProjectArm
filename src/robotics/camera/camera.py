import cv2


class Camera:

    def __init__(self, camera_id=0):
        self.camera = cv2.VideoCapture(camera_id)

        if not self.camera.isOpened():
            raise RuntimeError("Could not open camera")

    def get_frame(self):
        """Capture and return one image."""
        success, frame = self.camera.read()

        if not success:
            raise RuntimeError("Could not capture image")

        return frame

    def release(self):
        """Release the camera."""
        if self.camera is not None:
            self.camera.release()
            self.camera = None
