# AI People Counter

An AI-powered computer vision web application for person detection, multi-object tracking and bidirectional people counting using uploaded video footage.

## Live Application

- Hosted Application: https://ai-people-counter-htluumxt7bsvqgyjaemraz.streamlit.app/
- GitHub Repository: https://github.com/UGDDulmina/AI-People-Counter
 

## 1. Project Overview

The AI People Counter is designed to automatically detect, track and count people crossing a configurable virtual boundary in video footage.

The system combines pretrained YOLO object detection, multi-object tracking and a custom bidirectional counting algorithm to identify completed crossings and classify them as IN or OUT events.

The application can support scenarios such as retail store entrances, building access points, pedestrian monitoring and occupancy analysis.

## 2. Project Objectives

- Detect people using a pretrained object detection model.
- Maintain individual tracking identities across video frames.
- Count completed crossings in both directions.
- Allow users to configure the counting boundary and entry direction.
- Minimize duplicate counts and false crossing events.
- Generate annotated videos with synchronized counting information.
- Provide an accessible web interface for video analysis.

## 3. Key Features

- Person detection using YOLO11n.
- Multi-object tracking using BoT-SORT and configurable ByteTrack support.
- Custom bidirectional counting algorithm.
- Horizontal, vertical and custom counting boundaries.
- Configurable entry direction.
- Adjustable counting margin.
- Configurable frame stride.
- Video frame preview and boundary configuration.
- Separate IN and OUT counters.
- Bounding boxes and tracking IDs.
- Crossing event logs.
- Annotated MP4 video generation and download.
- CSV event log export.
- Video processing progress indicators.
- Processing time and hardware information.
- Input validation and error handling.
- Automatic reset when a new video is uploaded.

## 4. Technology Stack

Python - Core application development 
YOLO11n - Person detection 
Ultralytics - Model inference and tracking integration 
PyTorch - Deep learning inference 
BoT-SORT - Multi-object tracking 
ByteTrack - Alternative tracking configuration 
OpenCV - Video processing and annotation 
NumPy - Numerical operations 
Pandas - Crossing event data management 
Streamlit - Interactive web application 
FFmpeg - Browser-compatible video encoding 
Pytest - Automated unit testing 
Docker - Containerized execution option 
Git and GitHub - Version control 
Streamlit Community Cloud - Application hosting 

## 5. System Architecture

The application follows a modular architecture that separates detection, tracking, counting, annotation, validation and presentation responsibilities.


User Video Upload
        |
        v
Input Validation
        |
        v
Boundary Configuration
        |
        v
OpenCV Frame Extraction
        |
        v
YOLO Person Detection
        |
        v
Multi-Object Tracking
        |
        v
Bidirectional Counting
        |
        v
Frame Annotation
        |
        v
FFmpeg Video Encoding
        |
        v
Results and Event Logs


## 6. Project Structure


ai-people-counter/
├── .streamlit/
│   └── config.toml
├── configs/
│   ├── botsort.yaml
│   └── bytetrack.yaml
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── detector.py
│   ├── tracker.py
│   ├── counter.py
│   ├── annotator.py
│   ├── video_processor.py
│   ├── validator.py
│   └── evaluator.py
├── tests/
│   ├── test_counter.py
│   ├── test_validator.py
│   ├── test_evaluator.py
│   └── test_video_processor.py
├── docs/
│   └── test_results.md
├── app.py
├── download_model.py
├── requirements.txt
├── packages.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md


## 7. Technical Implementation

### 7.1 Person Detection

The application uses a pretrained YOLO11n model through the Ultralytics framework.

Inference is restricted to the person class from the COCO dataset. Configurable confidence thresholds and inference resolution allow adjustment of detection performance.

YOLO11n was selected because its lightweight architecture is suitable for CPU-based inference.

### 7.2 Multi-Object Tracking

The application integrates multi-object tracking through Ultralytics.

BoT-SORT is used as the primary tracking approach, with ByteTrack available as an alternative configuration.

The tracker associates detected people across consecutive analyzed frames and assigns individual tracking IDs.

Tracking information includes:

- Tracking ID
- Bounding box coordinates
- Detection confidence
- Bounding box center
- Bottom-center reference point

Tracking persistence is enabled throughout each video processing session.

### 7.3 Bidirectional Counting Algorithm

The application implements a custom line-crossing algorithm based on signed perpendicular distance and per-track state management.

For a counting line defined by points A and B, the signed distance of a tracked reference point P is calculated as:


d = (dx * (py - ay) - dy * (px - ax))
    / sqrt(dx² + dy²)


The signed distance determines which side of the counting boundary the tracked person occupies.

A configurable margin creates a neutral zone around the boundary.

The algorithm maintains three states:

- Negative side
- Neutral zone
- Positive side

A crossing is counted when a tracked person transitions between opposite stable sides and intersects the configured finite counting line.

The crossing direction is classified as IN or OUT according to the user-selected entry direction.

The same person can generate multiple valid crossing events when entering and exiting repeatedly.

### 7.4 Duplicate Count Prevention

The algorithm maintains individual tracking states to reduce duplicate counts.

The neutral zone helps prevent repeated counting caused by small movements around the counting boundary.

A person who approaches the boundary and returns to the original side without completing a crossing should not generate a counting event.

Inactive tracking states are removed after a configurable expiration period.

### 7.5 Finite Boundary Intersection

The counting algorithm verifies that the movement trajectory intersects the actual configured line segment rather than only its infinite mathematical extension.

This reduces incorrect counting when people move around the endpoints of the counting boundary.

### 7.6 Frame Stride Optimization

Frame stride allows the application to reduce the number of frames passed through the detection and tracking pipeline.

A stride of 1 analyzes every frame, while a stride of 2 analyzes every second frame.

The application preserves the original video playback frame rate and duration by reusing the latest tracking information on skipped frames.

Counting updates are performed only on analyzed frames.

Higher frame strides can improve processing speed but may reduce tracking stability and crossing accuracy.

### 7.7 Video Annotation

OpenCV is used to generate visual annotations containing:

- Person bounding boxes
- Tracking IDs
- Detection confidence
- Counting reference points
- Configurable counting boundaries
- Entry direction indicators
- IN and OUT counters
- Video timestamps
- Crossing event indicators

FFmpeg converts the processed video into an H.264 MP4 format suitable for browser playback.

### 7.8 Input Validation

The application validates uploaded video files and counting configurations before processing.

Current application limits:

Supported video format - MP4 
Maximum file size - 30 MB 
Maximum duration - 120 seconds 
Minimum resolution - 160 × 120 
Maximum resolution - 1920 × 1920 
Maximum frame rate - 120 FPS 

The application also validates counting boundary coordinates, counting margins and entry direction settings.

## 8. Local Installation

### Prerequisites

- Python 3.11 recommended
- Git
- Internet connection for the initial model download

### Clone the Repository

git clone https://github.com/UGDDulmina/AI-People-Counter

cd ai-people-counter


### Create a Virtual Environment


python -m venv venv


Windows:


venv\Scripts\activate


Linux or macOS:

source venv/bin/activate


### Install Dependencies

python -m pip install --upgrade pip
pip install -r requirements.txt


On Linux, additional system dependencies listed in `packages.txt` may need to be installed.

### Download the Model


python download_model.py


### Run the Application


python -m streamlit run app.py


Open the application at:


http://localhost:8501


## 9. How to Use the Application

1. Open the application.
2. Upload an MP4 video.
3. Review the video information.
4. Select a suitable preview timestamp.
5. Configure a horizontal, vertical or custom counting boundary.
6. Select the entry direction.
7. Adjust the counting margin if necessary.
8. Start video processing.
9. Review the annotated video and final IN and OUT counts.
10. Download the processed video or crossing event log if required.

## 10. Configuration

Application configuration is maintained in `src/config.py`.


MODEL_PATH - Pretrained model location 
TRACKER_CONFIG - Tracking configuration 
TRACKING_CONFIDENCE_THRESHOLD - Minimum tracking detection confidence 
IOU_THRESHOLD - Detection overlap threshold 
IMAGE_SIZE - Model inference resolution 
DEVICE - Inference device 
FRAME_STRIDE - Frame sampling interval
COUNTING_MARGIN - Neutral zone around the counting line 
MAX_TRACK_AGE - Tracking state expiration 
MAX_FILE_SIZE_MB - Maximum upload size 
MAX_VIDEO_DURATION - Maximum video duration 

Tracker-specific settings are maintained separately in the `configs` directory.

## 11. Testing and Evaluation

The project includes automated tests for:

- Bidirectional crossing detection.
- Duplicate count prevention.
- Turnback handling.
- Multiple simultaneous crossings.
- Fast crossings.
- Temporary tracking disappearance.
- Horizontal, vertical and diagonal boundaries.
- Finite boundary intersection.
- Tracking state expiration.
- Input validation.
- Counting accuracy calculations.

Install Pytest if it is not already available:


pip install pytest


Run the unit tests:


python -m pytest tests/test_counter.py tests/test_validator.py tests/test_evaluator.py -v


Video-based evaluation compares manually observed ground-truth counts against the application's predicted IN and OUT counts.

Detailed evaluation results are available in:

[Testing and Evaluation Results](docs/test_results.md)

## 12. Deployment

The application is deployed using Streamlit Community Cloud with GitHub integration.

Python dependencies are managed through `requirements.txt`, while Linux system dependencies are specified in `packages.txt`.

The pretrained model can be downloaded automatically when required.

A Dockerfile is also provided as an alternative containerized execution option.

## 13. Known Limitations

- Tracking IDs may change during complex movement or prolonged occlusion.
- Counting accuracy depends on camera position and boundary placement.
- Poor lighting and low-resolution footage may reduce detection accuracy.
- Crowded scenes can cause missed detections or tracking association errors.
- Higher frame strides may miss fast crossing events.
- Bounding boxes may temporarily lag on skipped frames.
- CPU-based inference can require significant processing time.
- Long tracking gaps may lead to incorrect trajectory interpolation.
- Free cloud hosting resources may limit processing performance.
- Generated videos do not preserve the original audio.

## 14. Future Improvements

- Improved tracking identity association.
- Adaptive frame sampling.
- Event-level precision, recall and F1-score evaluation.
- GPU-accelerated inference.
- Real-time webcam and CCTV stream support.
- Multiple counting boundaries.
- Occupancy estimation.
- Advanced tracking performance benchmarking.

## 15. AI Assistance Disclosure

Generative AI tools were used during development for technical guidance, code generation, debugging assistance, test case preparation, deployment configuration and documentation.

The project integrates pretrained detection models and tracking implementations provided by the Ultralytics framework.

The custom counting logic was developed with AI-assisted guidance, including signed-distance calculations, per-track state management, finite boundary intersection and duplicate count prevention.

The application was implemented and tested by the developer, with configuration decisions adjusted according to observed application behavior.

## 16. Privacy and Data Handling

Uploaded videos are processed using temporary application files.

The application does not require a database or user authentication.

Private CCTV footage, generated videos, credentials and pretrained model weights are excluded from the source code repository.

Users should only upload footage they are authorized to process.

## 17. Developer

Name: UGDDulmina

Project: AI People Counter

Purpose: Software Engineer Intern Technical Assessment

## 18. Acknowledgements

- Ultralytics YOLO
- BoT-SORT
- ByteTrack
- OpenCV
- PyTorch
- Streamlit
- FFmpeg

This project uses third-party open-source libraries and pretrained models. Their respective licenses and usage conditions apply.
