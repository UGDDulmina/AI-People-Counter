from dataclasses import dataclass
from math import hypot
from typing import Optional

from src.config import (
    COUNTING_MARGIN,
    MAX_TRACK_AGE,
    DEFAULT_ENTRY_DIRECTION
)


@dataclass
class TrackState:
    stable_side: Optional[int] = None
    last_position: Optional[tuple[float, float]] = None
    last_seen: int = 0
    crossed_boundary: bool = False
    last_nonzero_side: Optional[int] = None
    last_nonzero_position: Optional[tuple[float, float]] = None


class BidirectionalCounter:

    def __init__(
        self,
        line_start: tuple[int, int],
        line_end: tuple[int, int],
        margin: float = COUNTING_MARGIN,
        entry_direction: str = DEFAULT_ENTRY_DIRECTION,
        max_track_age: int = MAX_TRACK_AGE
    ):
        if line_start == line_end:
            raise ValueError("Counting line must have two different points")

        if margin < 0:
            raise ValueError("Margin cannot be negative")

        if max_track_age < 1:
            raise ValueError("Maximum track age must be positive")

        if entry_direction not in (
            "negative_to_positive",
            "positive_to_negative"
        ):
            raise ValueError("Invalid entry direction")

        self.line_start = line_start
        self.line_end = line_end
        self.margin = margin
        self.entry_direction = entry_direction
        self.max_track_age = max_track_age

        self.in_count = 0
        self.out_count = 0
        self.tracks: dict[int, TrackState] = {}

    def signed_distance(
        self,
        point: tuple[float, float]
    ) -> float:

        x1, y1 = self.line_start
        x2, y2 = self.line_end
        x, y = point

        dx = x2 - x1
        dy = y2 - y1

        return (
            dx * (y - y1) - dy * (x - x1)
        ) / hypot(dx, dy)

    def get_side(
        self,
        point: tuple[float, float]
    ) -> int:

        distance = self.signed_distance(point)

        if distance > self.margin:
            return 1

        if distance < -self.margin:
            return -1

        return 0

    def crosses_line_segment(
        self,
        previous: tuple[float, float],
        current: tuple[float, float]
    ) -> bool:

        d1 = self.signed_distance(previous)
        d2 = self.signed_distance(current)

        if d1 == d2 or d1 * d2 > 0:
            return False

        t = d1 / (d1 - d2)

        if not 0 <= t <= 1:
            return False

        cross_x = previous[0] + t * (
            current[0] - previous[0]
        )

        cross_y = previous[1] + t * (
            current[1] - previous[1]
        )

        x1, y1 = self.line_start
        x2, y2 = self.line_end

        dx = x2 - x1
        dy = y2 - y1

        projection = (
            (cross_x - x1) * dx +
            (cross_y - y1) * dy
        ) / (dx * dx + dy * dy)

        return 0 <= projection <= 1

    def get_direction(
        self,
        previous_side: int,
        current_side: int
    ) -> str:

        negative_to_positive = (
            previous_side == -1 and current_side == 1
        )

        if self.entry_direction == "negative_to_positive":
            return "IN" if negative_to_positive else "OUT"

        return "OUT" if negative_to_positive else "IN"

    def update(
            self,
            track_id: int,
            position: tuple[float, float],
            frame_number: int
        ) -> Optional[str]:

        state = self.tracks.get(track_id)

        if (
            state is None or
            frame_number - state.last_seen > self.max_track_age
        ):
            state = TrackState()
            self.tracks[track_id] = state

        current_side = self.get_side(position)
        current_distance = self.signed_distance(position)
        event = None

        if current_distance != 0:

            current_line_side = (
                1 if current_distance > 0 else -1
            )

            if (
                state.last_nonzero_side is not None
                and state.last_nonzero_position is not None
                and state.last_nonzero_side != current_line_side
            ):
                state.crossed_boundary = (
                    self.crosses_line_segment(
                        state.last_nonzero_position,
                        position
                    )
                )

            state.last_nonzero_side = current_line_side
            state.last_nonzero_position = position

        state.last_position = position
        state.last_seen = frame_number

        if current_side == 0:
            return None

        if state.stable_side is None:
            state.stable_side = current_side
            state.crossed_boundary = False

            return None

        if current_side == state.stable_side:
            state.crossed_boundary = False

            return None

        if state.crossed_boundary:

            event = self.get_direction(
                state.stable_side,
                current_side
            )

            if event == "IN":
                self.in_count += 1
            else:
                self.out_count += 1

        state.stable_side = current_side
        state.crossed_boundary = False

        return event
    def cleanup(self, frame_number: int) -> None:

        expired_ids = [
            track_id
            for track_id, state in self.tracks.items()
            if frame_number - state.last_seen > self.max_track_age
        ]

        for track_id in expired_ids:
            del self.tracks[track_id]

    def get_counts(self) -> dict[str, int]:

        return {
            "in": self.in_count,
            "out": self.out_count,
            "total_crossings": self.in_count + self.out_count
        }

    def reset(self) -> None:

        self.in_count = 0
        self.out_count = 0
        self.tracks.clear()