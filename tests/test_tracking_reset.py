import cv2

from src.tracker import PersonTracker

tracker = PersonTracker()


def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Unable to open video")

    track_ids = set()

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            people = tracker.track(frame)

            for person in people:
                track_ids.add(person["track_id"])

    finally:

        cap.release()

    return sorted(track_ids)


first_ids = process_video("models/assets/data/input/test2.mp4")

print("First video IDs:", first_ids)

tracker.reset()

second_ids = process_video("models/assets/data/input/test1.mp4")

print("Second video IDs:", second_ids)