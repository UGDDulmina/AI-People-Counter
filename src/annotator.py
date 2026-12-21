from math import hypot

import cv2
import numpy as np

from src.config import (
    BBOX_COLOR,
    BOUNDARY_COLOR,
    MARGIN_COLOR,
    REFERENCE_POINT_COLOR,
    IN_EVENT_COLOR,
    OUT_EVENT_COLOR,
    TEXT_COLOR
)


class VideoAnnotator:

    def draw_person(
        self,
        frame: np.ndarray,
        person: dict,
        event: str | None = None
    ) -> None:

        x1, y1, x2, y2 = person["bbox"]

        track_id = person["track_id"]

        confidence = person["confidence"]

        position = person["bottom_center"]

        color = BBOX_COLOR

        if event == "IN":
            color = IN_EVENT_COLOR

        elif event == "OUT":
            color = OUT_EVENT_COLOR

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
            4,
            REFERENCE_POINT_COLOR,
            -1
        )

        label = f"ID: {track_id} | {confidence:.2f}"

        if event:
            label += f" | {event}"

        font = cv2.FONT_HERSHEY_SIMPLEX

        text_size, baseline = cv2.getTextSize(
            label,
            font,
            0.5,
            1
        )

        text_width, text_height = text_size

        label_y = max(
            y1,
            text_height + baseline + 8
        )

        cv2.rectangle(
            frame,
            (x1, label_y - text_height - baseline - 8),
            (x1 + text_width + 8, label_y),
            color,
            -1
        )

        cv2.putText(
            frame,
            label,
            (x1 + 4, label_y - baseline - 4),
            font,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    def draw_boundary(
        self,
        frame: np.ndarray,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        margin: float
    ) -> None:

        x1, y1 = line_start
        x2, y2 = line_end

        dx = x2 - x1
        dy = y2 - y1

        length = hypot(dx, dy)

        if length == 0:
            return

        normal_x = -dy / length
        normal_y = dx / length

        for direction in (-1, 1):

            offset_x = normal_x * margin * direction

            offset_y = normal_y * margin * direction

            margin_start = (
                round(x1 + offset_x),
                round(y1 + offset_y)
            )

            margin_end = (
                round(x2 + offset_x),
                round(y2 + offset_y)
            )

            cv2.line(
                frame,
                margin_start,
                margin_end,
                MARGIN_COLOR,
                1,
                cv2.LINE_AA
            )

        cv2.line(
            frame,
            line_start,
            line_end,
            BOUNDARY_COLOR,
            3,
            cv2.LINE_AA
        )

    def draw_direction(
        self,
        frame: np.ndarray,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        entry_direction: str,
        margin: float
    ) -> None:

        x1, y1 = line_start
        x2, y2 = line_end

        dx = x2 - x1
        dy = y2 - y1

        length = hypot(dx, dy)

        if length == 0:
            return

        normal_x = -dy / length
        normal_y = dx / length

        if entry_direction == "positive_to_negative":
            normal_x *= -1
            normal_y *= -1

        midpoint_x = (x1 + x2) / 2
        midpoint_y = (y1 + y2) / 2

        arrow_length = max(40, margin + 20)

        start = (
            round(midpoint_x - normal_x * arrow_length),
            round(midpoint_y - normal_y * arrow_length)
        )

        end = (
            round(midpoint_x + normal_x * arrow_length),
            round(midpoint_y + normal_y * arrow_length)
        )

        cv2.arrowedLine(
            frame,
            start,
            end,
            (0, 255, 0),
            3,
            tipLength=0.2
        )

        cv2.putText(
            frame,
            "IN",
            (end[0] + 5, end[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    def draw_counts(
        self,
        frame: np.ndarray,
        counts: dict,
        active_tracks: int
    ) -> None:

        height, width = frame.shape[:2]

        panel_width = min(290, width - 20)
        panel_height = min(155, height - 20)

        overlay = frame.copy()

        cv2.rectangle(
            overlay,
            (10, 10),
            (10 + panel_width, 10 + panel_height),
            (0, 0, 0),
            -1
        )

        cv2.addWeighted(
            overlay,
            0.75,
            frame,
            0.25,
            0,
            frame
        )

        labels = [
            (
                f"IN: {counts['in']}",
                (0, 255, 0)
            ),
            (
                f"OUT: {counts['out']}",
                (255, 255, 0)
            ),
            (
                f"TOTAL: {counts['total_crossings']}",
                TEXT_COLOR
            ),
            (
                f"ACTIVE TRACKS: {active_tracks}",
                TEXT_COLOR
            )
        ]

        for index, (label, color) in enumerate(labels):

            cv2.putText(
                frame,
                label,
                (25, 42 + index * 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA
            )

    def draw_timestamp(
        self,
        frame: np.ndarray,
        timestamp: float
    ) -> None:

        height = frame.shape[0]

        cv2.putText(
            frame,
            f"Time: {timestamp:.2f}s",
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TEXT_COLOR,
            2,
            cv2.LINE_AA
        )