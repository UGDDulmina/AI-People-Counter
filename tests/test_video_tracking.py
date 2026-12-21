import cv2

from src.tracker import PersonTracker

tracker = PersonTracker()

cap = cv2.VideoCapture("models/assets/data/input/test1.mp4")

if not cap.isOpened():
    raise RuntimeError("Unable to open video")

try:

    while True:

        success, frame = cap.read()

        if not success:
            break

        tracked_people = tracker.track(frame)

        for person in tracked_people:

            x1, y1, x2, y2 = person["bbox"]

            track_id = person["track_id"]

            confidence = person["confidence"]

            center = person["center"]

            bottom_center = person["bottom_center"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"ID: {track_id} | {confidence:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                center,
                4,
                (255, 0, 0),
                -1
            )

            cv2.circle(
                frame,
                bottom_center,
                5,
                (0, 0, 255),
                -1
            )

        cv2.putText(
            frame,
            f"Active Tracks: {len(tracked_people)}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Person Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()

    cv2.destroyAllWindows()