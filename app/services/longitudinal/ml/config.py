"""Filesystem and readiness configuration for Component 3 model development."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "component3"
REPORT_DIR = BASE_DIR / "reports" / "component3"

FIRST_STUDY_WEEK = 1
LAST_STUDY_WEEK = 6
MIN_COMPLETED_WEEKS_FOR_TRAINING = 4
DEFAULT_CV_SPLITS = 5

MODEL_FILE = MODEL_DIR / "best_model.joblib"
MODEL_METADATA_FILE = MODEL_DIR / "metadata.json"
