import numpy as np
from ultralytics import YOLO

from download_model import download_model

from src.config import (
    MODEL_PATH,
    TRACKER_CONFIG,
    PERSON_CLASS_ID,
    TRACKING_CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    IMAGE_SIZE,
    DEVICE
)


class PersonTracker:

    def __init__(self):

        if not MODEL_PATH.exists():
            download_model()

        self.model = YOLO(str(MODEL_PATH))

    def track(self, frame: np.ndarray) -> list[dict]:

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=str(TRACKER_CONFIG),
            classes=[PERSON_CLASS_ID],
            conf=TRACKING_CONFIDENCE_THRESHOLD,
            iou=IOU_THRESHOLD,
            imgsz=IMAGE_SIZE,
            device=DEVICE,
            verbose=False
        )

        tracked_people = []

        boxes = results[0].boxes

        if boxes is None or boxes.id is None:
            return tracked_people

        for box in boxes:

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            track_id = int(box.id.item())
            confidence = float(box.conf.item())

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            bottom_center_x = center_x
            bottom_center_y = y2

            tracked_people.append({
                "track_id": track_id,
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "center": (center_x, center_y),
                "bottom_center": (
                    bottom_center_x,
                    bottom_center_y
                )
            })

        return tracked_people

    def reset(self):

        self.model = YOLO(str(MODEL_PATH))