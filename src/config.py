from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "yolo11n.pt"

TRACKER_CONFIG = BASE_DIR / "configs" / "bytetrack.yaml"
# Location of BoT-SORT configuration

PERSON_CLASS_ID = 0
# Detect only people

CONFIDENCE_THRESHOLD = 0.35
# Minimum accepted detection confidence

TRACKING_CONFIDENCE_THRESHOLD = 0.10
# Minimum detection confidence during tracking

IOU_THRESHOLD = 0.45
# Helps suppress overlapping duplicate detections

IMAGE_SIZE = 640
# Model inference image size

DEVICE = "cpu"
# Hardware used for inference

COUNTING_MARGIN = 15
# Neutral zone distance on either side of the line

MAX_TRACK_AGE = 120
# Number of frames after which inactive counting histories can be removed

DEFAULT_ENTRY_DIRECTION = "negative_to_positive"
# Default movement direction considered IN

DATA_DIR = BASE_DIR /"models" /"assets"/ "data"

INPUT_DIR = DATA_DIR / "input"

OUTPUT_DIR = DATA_DIR / "output"

OUTPUT_CODEC = "mp4v"

BBOX_COLOR = (0, 255, 0)

BOUNDARY_COLOR = (0, 0, 255)

MARGIN_COLOR = (0, 255, 255)

REFERENCE_POINT_COLOR = (0, 0, 255)

IN_EVENT_COLOR = (0, 255, 255)

OUT_EVENT_COLOR = (255, 0, 255)

TEXT_COLOR = (255, 255, 255)

EVENT_DISPLAY_FRAMES = 15

FRAME_STRIDE = 1

MAX_FILE_SIZE_MB = 30

MAX_VIDEO_DURATION = 120

MIN_VIDEO_WIDTH = 160

MIN_VIDEO_HEIGHT = 120

MAX_VIDEO_WIDTH = 1920

MAX_VIDEO_HEIGHT = 1920

MAX_VIDEO_FPS = 120

MAX_COUNTING_MARGIN = 50

ALLOWED_EXTENSIONS = (".mp4",)

ALLOWED_ENTRY_DIRECTIONS = (
    "negative_to_positive",
    "positive_to_negative"
)