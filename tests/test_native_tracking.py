import cv2
from ultralytics import YOLO

from src.config import MODEL_PATH, TRACKER_CONFIG, BASE_DIR

model = YOLO(str(MODEL_PATH))

results = model.track(
    source=str(BASE_DIR /"models" /"assets" / "data" / "input" / "test1.mp4"),
    tracker=str(TRACKER_CONFIG),
    persist=True,
    stream=True,
    classes=[0],
    conf=0.10,
    iou=0.45,
    imgsz=640,
    device="cpu",
    verbose=False
)

for frame_number, result in enumerate(results, start=1):
    boxes = result.boxes

    if boxes is not None and boxes.id is not None:
        ids = boxes.id.int().cpu().tolist()
    else:
        ids = []

    print(f"Frame {frame_number}: IDs {ids}")

    annotated_frame = result.plot()

    cv2.imshow("Native Tracking Test", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()