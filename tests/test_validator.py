import pytest

from src.validator import (
    VideoValidator,
    ValidationError
)

from src.config import MAX_FILE_SIZE_MB


def test_valid_upload():

    VideoValidator.validate_upload(
        "test.mp4",
        1024
    )


def test_uppercase_extension():

    VideoValidator.validate_upload(
        "test.MP4",
        1024
    )


def test_invalid_extension():

    with pytest.raises(ValidationError):

        VideoValidator.validate_upload(
            "test.avi",
            1024
        )


def test_empty_file():

    with pytest.raises(ValidationError):

        VideoValidator.validate_upload(
            "test.mp4",
            0
        )


def test_large_file():

    with pytest.raises(ValidationError):

        VideoValidator.validate_upload(
            "test.mp4",
            MAX_FILE_SIZE_MB * 1024 * 1024 + 1
        )


def test_maximum_file_size():

    VideoValidator.validate_upload(
        "test.mp4",
        MAX_FILE_SIZE_MB * 1024 * 1024
    )


def test_valid_metadata():

    VideoValidator.validate_metadata(
        1280,
        720,
        30,
        450
    )


def test_invalid_resolution():

    with pytest.raises(ValidationError):

        VideoValidator.validate_metadata(
            0,
            720,
            30,
            450
        )


def test_invalid_fps():

    with pytest.raises(ValidationError):

        VideoValidator.validate_metadata(
            1280,
            720,
            0,
            450
        )


def test_nan_fps():

    with pytest.raises(ValidationError):

        VideoValidator.validate_metadata(
            1280,
            720,
            float("nan"),
            450
        )


def test_invalid_frame_count():

    with pytest.raises(ValidationError):

        VideoValidator.validate_metadata(
            1280,
            720,
            30,
            0
        )


def test_excessive_duration():

    with pytest.raises(ValidationError):

        VideoValidator.validate_metadata(
            1280,
            720,
            30,
            6000
        )


def test_valid_boundary():

    VideoValidator.validate_boundary(
        (0, 360),
        (1279, 360),
        1280,
        720,
        15,
        "negative_to_positive"
    )


def test_identical_boundary_points():

    with pytest.raises(ValidationError):

        VideoValidator.validate_boundary(
            (100, 100),
            (100, 100),
            1280,
            720,
            15,
            "negative_to_positive"
        )


def test_boundary_outside_frame():

    with pytest.raises(ValidationError):

        VideoValidator.validate_boundary(
            (0, 360),
            (1500, 360),
            1280,
            720,
            15,
            "negative_to_positive"
        )


def test_invalid_margin():

    with pytest.raises(ValidationError):

        VideoValidator.validate_boundary(
            (0, 360),
            (1279, 360),
            1280,
            720,
            -5,
            "negative_to_positive"
        )


def test_invalid_direction():

    with pytest.raises(ValidationError):

        VideoValidator.validate_boundary(
            (0, 360),
            (1279, 360),
            1280,
            720,
            15,
            "invalid"
        )


def test_missing_video(tmp_path):

    with pytest.raises(ValidationError):

        VideoValidator.validate_video(
            tmp_path / "missing.mp4"
        )


def test_corrupted_video(tmp_path):

    video_path = tmp_path / "corrupted.mp4"

    video_path.write_bytes(
        b"invalid video content"
    )

    with pytest.raises(ValidationError):

        VideoValidator.validate_video(
            video_path
        )