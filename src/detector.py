import numpy as np
from ultralytics import YOLO

from src.config import (
    MODEL_PATH,
    PERSON_CLASS_ID,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    IMAGE_SIZE,
    DEVICE
)


class PersonDetector:

    def __init__(self):
        self.model = YOLO(str(MODEL_PATH))
    # Loads the pretrained model when a PersonDetector object is created.
    
    def detect(self, frame: np.ndarray) -> list[dict]:

        results = self.model.predict(
            source=frame,
            classes=[PERSON_CLASS_ID],
            conf=CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False
        )

        detections = []

        for box in results[0].boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "class_id": class_id
            })

        return detections