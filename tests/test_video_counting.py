import cv2

from src.config import BASE_DIR, COUNTING_MARGIN
from src.tracker import PersonTracker
from src.counter import BidirectionalCounter


video_path = BASE_DIR / "models"/ "assets" / "data" / "input" / "test2.mp4"

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Unable to open input video")

tracker = PersonTracker()

frame_width = int(
    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
)

frame_height = int(
    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
)

line_y = frame_height // 2

line_start = (0, line_y)
line_end = (frame_width - 1, line_y)

counter = BidirectionalCounter(
    line_start=line_start,
    line_end=line_end,
    margin=COUNTING_MARGIN,
    entry_direction="negative_to_positive"
)

frame_number = 0

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        people = tracker.track(frame)

        for person in people:

            track_id = person["track_id"]
            position = person["bottom_center"]

            event = counter.update(
                track_id=track_id,
                position=position,
                frame_number=frame_number
            )

            x1, y1, x2, y2 = person["bbox"]

            color = (0, 255, 0)

            if event == "IN":
                color = (0, 255, 255)

            elif event == "OUT":
                color = (255, 0, 255)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.circle(
                frame,
                position,
                5,
                (0, 0, 255),
                -1
            )

            label = f"ID: {track_id}"

            if event:

                label += f" | {event}"

                print(
                    f"Frame: {frame_number} | "
                    f"ID: {track_id} | "
                    f"Event: {event}"
                )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        counter.cleanup(frame_number)

        cv2.line(
            frame,
            line_start,
            line_end,
            (0, 0, 255),
            3
        )

        cv2.line(
            frame,
            (0, line_y - COUNTING_MARGIN),
            (frame_width - 1, line_y - COUNTING_MARGIN),
            (0, 255, 255),
            1
        )

        cv2.line(
            frame,
            (0, line_y + COUNTING_MARGIN),
            (frame_width - 1, line_y + COUNTING_MARGIN),
            (0, 255, 255),
            1
        )

        counts = counter.get_counts()

        cv2.rectangle(
            frame,
            (10, 10),
            (270, 130),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"IN: {counts['in']}",
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"OUT: {counts['out']}",
            (25, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"TOTAL: {counts['total_crossings']}",
            (25, 115),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Bidirectional People Counting",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("\nCounting Results")
    print("--------------------")
    print(f"IN: {counter.in_count}")
    print(f"OUT: {counter.out_count}")
    print(
        f"Total Crossings: "
        f"{counter.in_count + counter.out_count}"
    )