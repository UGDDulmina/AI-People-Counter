
import hashlib
import tempfile

from pathlib import Path

import cv2
import pandas as pd
import streamlit as st
import logging

from src.annotator import VideoAnnotator
from src.config import COUNTING_MARGIN
from src.video_processor import VideoProcessor

from src.validator import (
    VideoValidator,
    ValidationError
)

st.set_page_config(
    page_title="AI People Counter",
    layout="wide",
    initial_sidebar_state="expanded"
)


def initialize_state():

    defaults = {
        "video_hash": None,
        "video_bytes": None,
        "result": None,
        "output_video": None,
        "processed_settings": None
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            st.session_state[key] = value


def reset_results():

    st.session_state.result = None

    st.session_state.output_video = None

    st.session_state.processed_settings = None


def reset_application():

    reset_results()

    st.session_state.video_hash = None

    st.session_state.video_bytes = None


def read_video_information(video_bytes):

    with tempfile.TemporaryDirectory() as directory:

        video_path = Path(directory) / "input.mp4"

        video_path.write_bytes(video_bytes)

        metadata = VideoValidator.validate_video(
            video_path
        )

        cap = cv2.VideoCapture(str(video_path))

        try:

            success, frame = cap.read()

            if not success or frame is None:

                raise ValidationError(
                    "Unable to generate video preview."
                )

            return {
                "width": metadata.width,
                "height": metadata.height,
                "fps": metadata.fps,
                "frame_count": metadata.frame_count,
                "duration": metadata.duration,
                "first_frame": frame
            }

        finally:

            cap.release() 


def configure_boundary(width, height):

    st.sidebar.header("Boundary configuration")

    line_type = st.sidebar.selectbox(
        "Counting line type",
        [
            "Horizontal",
            "Vertical",
            "Custom"
        ]
    )

    if line_type == "Horizontal":

        position = st.sidebar.slider(
            "Vertical position (%)",
            5,
            95,
            50
        )

        line_y = round(
            (height - 1) * position / 100
        )

        line_start = (0, line_y)

        line_end = (width - 1, line_y)

        directions = {
            "Top to bottom": "negative_to_positive",
            "Bottom to top": "positive_to_negative"
        }

    elif line_type == "Vertical":

        position = st.sidebar.slider(
            "Horizontal position (%)",
            5,
            95,
            50
        )

        line_x = round(
            (width - 1) * position / 100
        )

        line_start = (line_x, 0)

        line_end = (line_x, height - 1)

        directions = {
            "Right to left": "negative_to_positive",
            "Left to right": "positive_to_negative"
        }

    else:

        st.sidebar.caption(
            "Configure the start and end points."
        )

        start_x = st.sidebar.slider(
            "Start X (%)",
            0,
            100,
            10
        )

        start_y = st.sidebar.slider(
            "Start Y (%)",
            0,
            100,
            30
        )

        end_x = st.sidebar.slider(
            "End X (%)",
            0,
            100,
            90
        )

        end_y = st.sidebar.slider(
            "End Y (%)",
            0,
            100,
            70
        )

        line_start = (
            round((width - 1) * start_x / 100),
            round((height - 1) * start_y / 100)
        )

        line_end = (
            round((width - 1) * end_x / 100),
            round((height - 1) * end_y / 100)
        )

        directions = {
            "Negative to positive": "negative_to_positive",
            "Positive to negative": "positive_to_negative"
        }

    direction_label = st.sidebar.selectbox(
        "Entry direction",
        list(directions.keys())
    )

    entry_direction = directions[direction_label]

    margin = st.sidebar.slider(
        "Counting margin (pixels)",
        min_value=0,
        max_value=50,
        value=COUNTING_MARGIN
    )

    st.sidebar.caption(
        "A person must move beyond both sides of the "
        "neutral zone to confirm a crossing."
    )

    return {
        "line_start": line_start,
        "line_end": line_end,
        "entry_direction": entry_direction,
        "margin": margin
    }


def create_boundary_preview(frame, settings):

    preview = frame.copy()

    annotator = VideoAnnotator()

    annotator.draw_boundary(
        preview,
        settings["line_start"],
        settings["line_end"],
        settings["margin"]
    )

    annotator.draw_direction(
        preview,
        settings["line_start"],
        settings["line_end"],
        settings["entry_direction"],
        settings["margin"]
    )

    return cv2.cvtColor(
        preview,
        cv2.COLOR_BGR2RGB
    )


def display_video_information(metadata, file_size):

    st.subheader("Video information")

    columns = st.columns(4)

    columns[0].metric(
        "Resolution",
        f"{metadata['width']} × {metadata['height']}"
    )

    columns[1].metric(
        "Duration",
        f"{metadata['duration']:.2f} s"
    )

    columns[2].metric(
        "Frame rate",
        f"{metadata['fps']:.2f} FPS"
    )

    columns[3].metric(
        "File size",
        f"{file_size / (1024 * 1024):.2f} MB"
    )


def process_video(video_bytes, settings):

    reset_results()

    progress_bar = st.progress(
        0,
        text="Preparing video"
    )

    status = st.empty()

    def update_progress(progress, message):

        percentage = min(
            100,
            max(0, int(progress * 100))
        )

        progress_bar.progress(
            percentage,
            text=message
        )

        status.caption(message)

    with tempfile.TemporaryDirectory() as directory:

        input_path = Path(directory) / "input.mp4"

        output_path = Path(directory) / "output.mp4"

        input_path.write_bytes(video_bytes)

        processor = VideoProcessor()

        result = processor.process(
            input_path=input_path,
            output_path=output_path,
            line_start=settings["line_start"],
            line_end=settings["line_end"],
            margin=settings["margin"],
            entry_direction=settings["entry_direction"],
            progress_callback=update_progress
        )

        output_video = output_path.read_bytes()

        result_data = result.to_dict()

        result_data.pop("output_path", None)

        st.session_state.result = result_data

        st.session_state.output_video = output_video

        st.session_state.processed_settings = settings.copy()

    status.empty()

    st.success("Video processing completed successfully")


def display_results():

    result = st.session_state.result

    output_video = st.session_state.output_video

    if result is None or output_video is None:

        return

    st.divider()

    st.header("Counting results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "People IN",
        result["in_count"],
        border=True
    )

    col2.metric(
        "People OUT",
        result["out_count"],
        border=True
    )

    col3.metric(
        "Total crossings",
        result["total_crossings"],
        border=True
    )

    st.subheader("Annotated video")

    st.video(
        output_video,
        format="video/mp4"
    )

    st.download_button(
        label="Download annotated video",
        data=output_video,
        file_name="annotated_people_counting.mp4",
        mime="video/mp4",
        use_container_width=True
    )

    st.caption(
        "The counters displayed inside the video "
        "are synchronized with the video frames. "
        "The metrics above represent final totals."
    )

    st.subheader("Processing performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Processing time",
        f"{result['processing_time']:.2f} s"
    )

    col2.metric(
        "Processed frames",
        result["processed_frames"]
    )

    col3.metric(
        "Processing FPS",
        result["average_processing_fps"]
    )

    col4.metric(
        "Video duration",
        f"{result['video_duration']:.2f} s"
    )

    st.write(
        f"**Processing device:** {result['device'].upper()}"
    )

    st.write(
        f"**Hardware:** {result['hardware']}"
    )

    with st.expander("Crossing event log"):

        events = pd.DataFrame(
            result["events"],
            columns=[
                "frame",
                "timestamp",
                "track_id",
                "direction"
            ]
        )

        if events.empty:

            st.info(
                "No completed crossing events were detected."
            )

        else:

            st.dataframe(
                events,
                use_container_width=True,
                hide_index=True
            )

        st.download_button(
            label="Download event log",
            data=events.to_csv(index=False),
            file_name="crossing_events.csv",
            mime="text/csv",
            use_container_width=True
        )

def read_preview_frame(
    video_bytes,
    timestamp
):

    with tempfile.TemporaryDirectory() as directory:

        video_path = Path(directory) / "input.mp4"

        video_path.write_bytes(video_bytes)

        cap = cv2.VideoCapture(str(video_path))

        try:

            cap.set(
                cv2.CAP_PROP_POS_MSEC,
                timestamp * 1000
            )

            success, frame = cap.read()

            if not success or frame is None:

                raise ValidationError(
                    "Unable to read the selected preview frame."
                )

            return frame

        finally:

            cap.release()


def main():

    initialize_state()

    st.title("AI People Counter")

    st.caption(
        "Person detection, multi-object tracking "
        "and bidirectional counting"
    )

    st.sidebar.title("Application settings")

    st.sidebar.info(
        "Upload a video, configure the counting boundary "
        "and select the entry direction."
    )

    uploaded_file = st.file_uploader(
        "Upload an MP4 video",
        type=["mp4"],
        accept_multiple_files=False
    )

    if uploaded_file is None:

        reset_application()

        st.info(
            "Upload an MP4 video to begin."
        )

        return

    try:

        VideoValidator.validate_upload(
            uploaded_file.name,
            uploaded_file.size
        )

        video_bytes = uploaded_file.getvalue()

    except ValidationError as error:

        reset_application()

        st.error(str(error))

        return 

    if not video_bytes:

        reset_application()

        st.error("The uploaded file is empty.")

        return

    video_hash = hashlib.sha256(
        video_bytes
    ).hexdigest()

    if video_hash != st.session_state.video_hash:

        reset_results()

        st.session_state.video_hash = video_hash

        st.session_state.video_bytes = video_bytes

    try:

        metadata = read_video_information(
            video_bytes
        )

    except Exception as error:

        reset_results()

        st.error(
            f"Unable to read video: {error}"
        )

        return

    display_video_information(
        metadata,
        len(video_bytes)
    )

    settings = configure_boundary(
        metadata["width"],
        metadata["height"]
    )

    try:

        VideoValidator.validate_boundary(
            line_start=settings["line_start"],
            line_end=settings["line_end"],
            width=metadata["width"],
            height=metadata["height"],
            margin=settings["margin"],
            entry_direction=settings["entry_direction"]
        )

    except ValidationError as error:

        reset_results()

        st.error(str(error))

        return
        

    if (
        st.session_state.processed_settings is not None
        and st.session_state.processed_settings != settings
    ):

        reset_results()

        st.info(
            "Boundary settings changed. "
            "Process the video again to update results."
        )

    left, right = st.columns(2)

    with left:

        st.subheader("Original video")

        st.video(
            video_bytes,
            format="video/mp4"
        )

    with right:

        st.subheader("Boundary preview")

        maximum_timestamp = max(
            0.0,
            (
                metadata["frame_count"] - 1
            ) / metadata["fps"]
        )

        timestamp = 0.0

        if maximum_timestamp > 0:

            timestamp = st.slider(
                "Preview timestamp (seconds)",
                min_value=0.0,
                max_value=float(maximum_timestamp),
                value=min(
                    5.0,
                    float(maximum_timestamp)
                ),
                step=0.1
            )

        try:

            preview_frame = read_preview_frame(
                video_bytes,
                timestamp
            )

        except ValidationError as error:

            st.warning(str(error))

            preview_frame = metadata["first_frame"]

        preview = create_boundary_preview(
            preview_frame,
            settings
        )

        st.image(
            preview,
            use_container_width=True
        )

        st.caption(
            "Red: counting boundary. "
            "Yellow: neutral zone. "
            "Green arrow: entry direction."
        )

    if st.button(
        "Process video",
        type="primary",
        use_container_width=True
    ):

        try:

            process_video(
                video_bytes,
                settings
            )

        except ValidationError as error:

            reset_results()

            st.error(str(error))

        except Exception:

            reset_results()

            logging.exception(
                "Video processing failed"
            )

            st.error(
                "Video processing failed. "
                "Please try another video or "
                "check the application configuration."
            )

    display_results()

    st.divider()

    st.caption(
        "AI People Counter | YOLO | Multi-object tracking | "
        "Custom bidirectional counting"
    )


if __name__ == "__main__":

    main()
