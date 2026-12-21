import cv2

from src.detector import PersonDetector

detector = PersonDetector()

image = cv2.imread("models/assets/data/input/test1.jpg")

if image is None:
    raise FileNotFoundError("Test image not found")

detections = detector.detect(image)

for detection in detections:

    x1, y1, x2, y2 = detection["bbox"]
    confidence = detection["confidence"]

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        f"Person: {confidence:.2f}",
        (x1, max(20, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

print(f"Detected people: {len(detections)}")

cv2.imshow("Person Detection", image)

cv2.waitKey(0)

cv2.destroyAllWindows()