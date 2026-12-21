import json

import cv2

from src.config import INPUT_DIR, OUTPUT_DIR

from src.video_processor import VideoProcessor


def show_progress(
    progress: float,
    message: str
) -> None:

    print(
        f"\r{progress * 100:6.2f}% | {message}",
        end="",
        flush=True
    )


def main():

    input_path = INPUT_DIR / "test3.mp4"

    output_path = OUTPUT_DIR / "processed_test.mp4"

    cap = cv2.VideoCapture(str(input_path))

    try:

        if not cap.isOpened():

            raise RuntimeError(
                "Unable to open test video"
            )

        width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

    finally:

        cap.release()

    line_y = height // 2

    processor = VideoProcessor()

    result = processor.process(
        input_path=input_path,
        output_path=output_path,
        line_start=(0, line_y),
        line_end=(width - 1, line_y),
        margin=15,
        entry_direction="negative_to_positive",
        progress_callback=show_progress
    )

    print("\n\nProcessing Results\n")

    print(
        json.dumps(
            result.to_dict(),
            indent=4
        )
    )

    assert output_path.exists()

    assert output_path.stat().st_size > 0

    assert result.processed_frames > 0

    assert result.total_crossings == (
        result.in_count + result.out_count
    )

    assert len(result.events) == result.total_crossings

    output_cap = cv2.VideoCapture(str(output_path))

    try:

        success, frame = output_cap.read()

        assert success

        assert frame is not None

    finally:

        output_cap.release()

    print("\nPipeline verification passed")


if __name__ == "__main__":

    main()