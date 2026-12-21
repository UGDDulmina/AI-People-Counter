import math
import subprocess
import time

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable
from uuid import uuid4
from src.validator import VideoValidator

import cv2
import imageio_ffmpeg
import torch

from src.config import (
    COUNTING_MARGIN,
    DEFAULT_ENTRY_DIRECTION,
    OUTPUT_CODEC,
    EVENT_DISPLAY_FRAMES,
    DEVICE,
    FRAME_STRIDE
)

from src.tracker import PersonTracker
from src.counter import BidirectionalCounter
from src.annotator import VideoAnnotator


@dataclass
class ProcessingResult:

    output_path: str
    in_count: int
    out_count: int
    total_crossings: int
    processed_frames: int
    video_duration: float
    processing_time: float
    average_processing_fps: float
    source_fps: float
    width: int
    height: int
    device: str
    hardware: str
    events: list[dict]

    def to_dict(self) -> dict:

        return asdict(self)


class VideoProcessor:

    def __init__(self):

        self.annotator = VideoAnnotator()

    def get_hardware(self) -> str:

        if DEVICE != "cpu" and torch.cuda.is_available():

            return torch.cuda.get_device_name(0)

        import platform

        return platform.processor() or platform.machine()

    def convert_video(
        self,
        input_path: Path,
        output_path: Path
    ) -> None:

        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg_path,
            "-y",
            "-i", str(input_path),
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(output_path)
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0:

            raise RuntimeError(
                f"Video encoding failed: {result.stderr}"
            )

    def process(
        self,
        input_path: str | Path,
        output_path: str | Path,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        margin: float = COUNTING_MARGIN,
        entry_direction: str = DEFAULT_ENTRY_DIRECTION,
        progress_callback: Callable[[float, str], None] | None = None
    ) -> ProcessingResult:

        start_time = time.perf_counter()

        input_path = Path(input_path).resolve()

        output_path = Path(output_path).resolve()
        
        metadata = VideoValidator.validate_video(
            input_path
        )

        VideoValidator.validate_boundary(
            line_start=line_start,
            line_end=line_end,
            width=metadata.width,
            height=metadata.height,
            margin=margin,
            entry_direction=entry_direction
        )
        if input_path == output_path:

            raise ValueError(
                "Input and output paths must be different"
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        temporary_path = output_path.with_name(
            f"{output_path.stem}_{uuid4().hex}_temp.mp4"
        )

        encoded_path = output_path.with_name(
            f"{output_path.stem}_{uuid4().hex}_encoded.mp4"
        )

        cap = cv2.VideoCapture(str(input_path))

        writer = None

        processed_frames = 0

        analyzed_frames = 0

        people = []

        events = []

        recent_events = {}

        try:

            if not cap.isOpened():

                raise RuntimeError(
                    "Unable to open input video"
                )

            fps = float(
                cap.get(cv2.CAP_PROP_FPS)
            )

            width = int(
                cap.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            total_frames = int(
                cap.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if not math.isfinite(fps) or fps <= 0:

                raise ValueError(
                    "Invalid video frame rate"
                )

            if width <= 0 or height <= 0:

                raise ValueError(
                    "Invalid video dimensions"
                )

            for x, y in (line_start, line_end):

                if not (0 <= x < width and 0 <= y < height):

                    raise ValueError(
                        "Counting line is outside the video"
                    )

            if progress_callback:

                progress_callback(
                    0.0,
                    "Initializing tracking model"
                )

            tracker = PersonTracker()

            counter = BidirectionalCounter(
                line_start=line_start,
                line_end=line_end,
                margin=margin,
                entry_direction=entry_direction
            )

            fourcc = cv2.VideoWriter_fourcc(
                *OUTPUT_CODEC
            )

            writer = cv2.VideoWriter(
                str(temporary_path),
                fourcc,
                fps,
                (width, height)
            )

            if not writer.isOpened():

                raise RuntimeError(
                    "Unable to initialize video writer"
                )

            while True:

                success, frame = cap.read()

                if not success:
                    break

                processed_frames += 1

                timestamp = (
                    processed_frames - 1
                ) / fps

                should_analyze = (
                    (processed_frames - 1) % FRAME_STRIDE == 0
                )

                if should_analyze:

                    people = tracker.track(frame)

                    analyzed_frames += 1

                for person in people:

                    track_id = person["track_id"]

                    position = person["bottom_center"]

                    event = None

                    if should_analyze:

                        event = counter.update(
                            track_id=track_id,
                            position=position,
                            frame_number=processed_frames
                        )
                    if event:

                        events.append({
                            "frame": processed_frames,
                            "timestamp": round(timestamp, 3),
                            "track_id": track_id,
                            "direction": event
                        })

                        recent_events[track_id] = (
                            event,
                            processed_frames
                        )

                    display_event = None

                    if track_id in recent_events:

                        previous_event, event_frame = (
                            recent_events[track_id]
                        )

                        if (
                            processed_frames - event_frame
                            < EVENT_DISPLAY_FRAMES
                        ):

                            display_event = previous_event

                    self.annotator.draw_person(
                        frame,
                        person,
                        display_event
                    )

                recent_events = {
                    track_id: value
                    for track_id, value in recent_events.items()
                    if processed_frames - value[1]
                    < EVENT_DISPLAY_FRAMES
                }

                counter.cleanup(processed_frames)

                self.annotator.draw_boundary(
                    frame,
                    line_start,
                    line_end,
                    margin
                )

                self.annotator.draw_direction(
                    frame,
                    line_start,
                    line_end,
                    entry_direction,
                    margin
                )

                self.annotator.draw_counts(
                    frame,
                    counter.get_counts(),
                    len(people)
                )

                self.annotator.draw_timestamp(
                    frame,
                    timestamp
                )

                writer.write(frame)

                if progress_callback:

                    progress = (
                        min(
                            processed_frames / total_frames,
                            1.0
                        ) * 0.90
                        if total_frames > 0
                        else 0.0
                    )

                    progress_callback(
                        progress,
                        f"Processing frame {processed_frames}"
                    )

            if processed_frames == 0:

                raise RuntimeError(
                    "No video frames were processed"
                )

            writer.release()

            writer = None

            cap.release()

            if progress_callback:

                progress_callback(
                    0.95,
                    "Encoding output video"
                )

            self.convert_video(
                temporary_path,
                encoded_path
            )

            encoded_path.replace(output_path)

            processing_time = (
                time.perf_counter() - start_time
            )

            counts = counter.get_counts()

            result = ProcessingResult(
                output_path=str(output_path),
                in_count=counts["in"],
                out_count=counts["out"],
                total_crossings=counts["total_crossings"],
                processed_frames=processed_frames,
                video_duration=round(
                    processed_frames / fps, 2
                ),
                processing_time=round(
                    processing_time, 2
                ),
                average_processing_fps=round(
                    processed_frames / processing_time, 2
                ),
                source_fps=round(fps, 2),
                width=width,
                height=height,
                device=DEVICE,
                hardware=self.get_hardware(),
                events=events
            )

            if progress_callback:

                progress_callback(
                    1.0,
                    "Processing completed"
                )

            return result

        finally:

            cap.release()

            if writer is not None:

                writer.release()

            temporary_path.unlink(missing_ok=True)

            encoded_path.unlink(missing_ok=True)