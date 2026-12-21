import math

from pathlib import Path
from dataclasses import dataclass

import cv2

from src.config import (
    MAX_FILE_SIZE_MB,
    MAX_VIDEO_DURATION,
    MIN_VIDEO_WIDTH,
    MIN_VIDEO_HEIGHT,
    MAX_VIDEO_WIDTH,
    MAX_VIDEO_HEIGHT,
    MAX_VIDEO_FPS,
    MAX_COUNTING_MARGIN,
    ALLOWED_EXTENSIONS,
    ALLOWED_ENTRY_DIRECTIONS
)


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class VideoMetadata:

    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    file_size: int


class VideoValidator:

    @staticmethod
    def validate_upload(
        filename: str,
        file_size: int
    ) -> None:

        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:

            raise ValidationError(
                "Only MP4 video files are supported."
            )

        if file_size <= 0:

            raise ValidationError(
                "The uploaded video is empty."
            )

        maximum_size = (
            MAX_FILE_SIZE_MB * 1024 * 1024
        )

        if file_size > maximum_size:

            raise ValidationError(
                f"Video size must not exceed "
                f"{MAX_FILE_SIZE_MB} MB."
            )

    @staticmethod
    def validate_metadata(
        width: int,
        height: int,
        fps: float,
        frame_count: int
    ) -> None:

        if not (
            MIN_VIDEO_WIDTH <= width <= MAX_VIDEO_WIDTH
            and MIN_VIDEO_HEIGHT <= height <= MAX_VIDEO_HEIGHT
        ):

            raise ValidationError(
                f"Unsupported video resolution: "
                f"{width} x {height}."
            )

        if (
            not math.isfinite(fps)
            or fps <= 0
            or fps > MAX_VIDEO_FPS
        ):

            raise ValidationError(
                "The video has an invalid or "
                "unsupported frame rate."
            )

        if frame_count <= 0:

            raise ValidationError(
                "No valid video frames were found."
            )

        duration = frame_count / fps

        if duration > MAX_VIDEO_DURATION:

            raise ValidationError(
                f"Video duration must not exceed "
                f"{MAX_VIDEO_DURATION} seconds."
            )

    @classmethod
    def validate_video(
        cls,
        video_path: str | Path
    ) -> VideoMetadata:

        video_path = Path(video_path)

        if not video_path.is_file():

            raise ValidationError(
                "The video file does not exist."
            )

        file_size = video_path.stat().st_size

        cls.validate_upload(
            video_path.name,
            file_size
        )

        cap = cv2.VideoCapture(str(video_path))

        try:

            if not cap.isOpened():

                raise ValidationError(
                    "The video is corrupted or "
                    "uses an unsupported codec."
                )

            fps = float(
                cap.get(cv2.CAP_PROP_FPS)
            )

            raw_frame_count = cap.get(
                cv2.CAP_PROP_FRAME_COUNT
            )

            if not math.isfinite(raw_frame_count):

                raise ValidationError(
                    "Invalid video frame count."
                )

            frame_count = int(raw_frame_count)

            success, frame = cap.read()

            if not success or frame is None:

                raise ValidationError(
                    "Unable to decode the video."
                )

            height, width = frame.shape[:2]

            cls.validate_metadata(
                width,
                height,
                fps,
                frame_count
            )

            return VideoMetadata(
                width=width,
                height=height,
                fps=fps,
                frame_count=frame_count,
                duration=frame_count / fps,
                file_size=file_size
            )

        finally:

            cap.release()

    @staticmethod
    def validate_boundary(
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        width: int,
        height: int,
        margin: float,
        entry_direction: str
    ) -> None:

        if line_start == line_end:

            raise ValidationError(
                "Counting line start and end "
                "points must be different."
            )

        for x, y in (line_start, line_end):

            if not (
                0 <= x < width
                and 0 <= y < height
            ):

                raise ValidationError(
                    "Counting boundary must be "
                    "inside the video frame."
                )

        if (
            not math.isfinite(margin)
            or not 0 <= margin <= MAX_COUNTING_MARGIN
        ):

            raise ValidationError(
                f"Counting margin must be between "
                f"0 and {MAX_COUNTING_MARGIN} pixels."
            )

        if entry_direction not in ALLOWED_ENTRY_DIRECTIONS:

            raise ValidationError(
                "Invalid entry direction."
            )