import os
# Ultralytics checks whether it's online (and sends usage stats) when it loads. With Wi-Fi up but
# no internet (hotspot mode) every check hangs until a timeout. These must be set BEFORE the
# ultralytics import below, and living here covers every script that uses the detector.
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
# bigger CUDA compile cache, see controller.py (must be set before torch starts CUDA)
os.environ.setdefault("CUDA_CACHE_MAXSIZE", str(4 * 1024 ** 3))

from ultralytics import YOLO
import cv2
import time
from datetime import datetime

import numpy as np
from torch_device import pick_device


class ObjectDetector:

    def __init__(self, model_path, confidence=0.5, device=None):
        self.model = YOLO(model_path)
        self.confidence = confidence
        # None picks automatically, or pass "cpu" / "cuda:0" to force one
        self.device = device if device is not None else pick_device("YOLO")
        # half precision roughly doubles speed on the GPU, the CPU does not support it
        self.half = self.device.startswith("cuda")
        #debug image directory
        self.debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_images")
        os.makedirs(self.debug_dir, exist_ok=True)
        # set False to skip writing an annotated jpg for every detection
        self.save_debug_images = True
        # prints how long each detection takes, to see where the time goes
        self.print_timing = True

        # the first predict is much slower (model and GPU setup), pay for it now instead of mid run
        self.model.predict(
            source=np.zeros((480, 640, 3), dtype=np.uint8),
            device=self.device,
            half=self.half,
            verbose=False
        )

    def detect(self, image):
        start = time.perf_counter()
        results = self.model.predict(
            source=image,
            conf=self.confidence,
            device=self.device,
            half=self.half,
            verbose=False
        )

        detections = []

        for result in results:
            for box in result.boxes:

                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])

                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "confidence": confidence,
                    "class_id": class_id
                })
        inference_ms = (time.perf_counter() - start) * 1000

        debug_ms = 0.0
        if len(detections) > 0 and self.save_debug_images:
            debug_start = time.perf_counter()
            self.debug(image, detections)
            debug_ms = (time.perf_counter() - debug_start) * 1000

        if self.print_timing:
            print(f"[TIMING] YOLO {inference_ms:.0f} ms on {self.device} | debug image {debug_ms:.0f} ms")

        return detections

    def debug(self, image, detections):
        """
        Save an annotated image showing all detections.
        """

        annotated = image.copy()

        for detection in detections:

            x1, y1, x2, y2 = detection["bbox"]
            #convert to integers
            x1 = int(round(float(x1)))
            y1 = int(round(float(y1)))
            x2 = int(round(float(x2)))
            y2 = int(round(float(y2)))
            confidence = detection["confidence"]
            class_id = detection["class_id"]

            class_name = self.model.names[class_id]

            # Draw bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Draw class and confidence
            label = f"{class_name}: {confidence:.2f}"

            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        # Generate unique filename using timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"detection_{timestamp}.jpg"

        save_path = os.path.join(self.debug_dir, filename)

        cv2.imwrite(save_path, annotated)

        print(f"[DEBUG] Saved detection image: {save_path}")
    
