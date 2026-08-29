from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path("/mnt/projects/dev/photo-analytics")
TAKEOUT_RAW = PROJECT_ROOT / "takeout" / "raw"
TAKEOUT_EXTRACTED = PROJECT_ROOT / "takeout" / "extracted"
DATA_DIR = PROJECT_ROOT / "data"
STATE_DIR = DATA_DIR / "state"

GCS_LANCEDB_URI = os.environ.get(
    "PHOTO_ANALYTICS_LANCEDB_URI", "gs://hivemind-travis-memory-eu/"
)

PHOTOS_TABLE = "photos"
FACES_TABLE = "faces"
TRIPS_TABLE = "trips"
PEOPLE_TABLE = "people"

SIGLIP_MODEL = "ViT-L-16-SigLIP2-384"
SIGLIP_PRETRAINED = "webli"
SIGLIP_BATCH = 64

FACE_MODEL_PACK = "buffalo_l"
FACE_BATCH = 32
FACE_DET_SIZE = (640, 640)
FACE_MIN_CONFIDENCE = 0.5

PHASH_HAMMING_THRESHOLD = 4

HDBSCAN_FACES_MIN_CLUSTER = 4
HDBSCAN_TRIPS_MIN_CLUSTER = 6
TRIP_TIME_SCALE_KM_PER_DAY = 50.0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".3gp", ".m4v"}

for _d in (TAKEOUT_RAW, TAKEOUT_EXTRACTED, DATA_DIR, STATE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
