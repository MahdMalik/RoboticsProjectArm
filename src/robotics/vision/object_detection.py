from ultralytics import YOLO
import cv2
import os
from datetime import datetime


class ObjectDetector:

    def __init__(self, model_path, confidence=0.5):
        self.model = YOLO(model_path)
        self.confidence = confidence
        #debug image directory
        self.debug_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_images")
        os.makedirs(self.debug_dir, exist_ok=True)

    def detect(self, image):
        results = self.model.predict(
            source=image,
            conf=self.confidence,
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
        if (len(detections) > 0):
            self.debug(image, detections)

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
    
