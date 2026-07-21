import os

# ==============================
# Project Paths
# ==============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "models", "best.pt")

VIDEO_PATH = os.path.join(
    BASE_DIR,
    "videos",
    "WhatsApp Video 2026-07-20 at 11.05.54 AM.mp4"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

OUTPUT_VIDEO = os.path.join(
    OUTPUT_DIR,
    "traffic_detection.mp4"
)

# ==============================
# Detection Settings
# ==============================

CONFIDENCE_THRESHOLD = 0.28
IOU_THRESHOLD = 0.55

# A larger inference size retains more detail for distant motorcycles/people.
# Lower this to 640 when throughput is more important than small-object recall.
IMAGE_SIZE = 768

# Detector-side class filtering prevents unrelated model classes from becoming
# transient DeepSORT tracks. Names are matched only when present in the model.
ALLOWED_CLASSES = {"car", "bus", "truck", "motorcycle", "motorbike", "bike", "person"}

LINE_THICKNESS = 2

SHOW_LABELS = True

SHOW_CONFIDENCE = True

# ==============================
# Tracking Settings
# ==============================

# Keep a predicted track briefly through detector-skipped frames or occlusion.
MAX_TRACK_AGE = 45
MIN_TRACK_HITS = 2
MAX_COSINE_DISTANCE = 0.30
MAX_IOU_DISTANCE = 0.70
NN_BUDGET = 100
NMS_MAX_OVERLAP = 0.85

# Class association and speed calibration
CLASS_MATCH_IOU_THRESHOLD = 0.20
SPEED_HISTORY_FRAMES = 8
PIXELS_PER_METER = 20.0
