"""Filesystem and readiness configuration for Component 3 model development."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models" / "component3"
REPORT_DIR = BASE_DIR / "reports" / "component3"

FIRST_STUDY_WEEK = 1
LAST_STUDY_WEEK = 6
MIN_COMPLETED_WEEKS_FOR_TRAINING = 5
DEFAULT_CV_SPLITS = 5
MIN_TEMPORAL_VALIDATION_FOLDS = 3
MIN_VALIDATION_PARTICIPANTS_PER_FOLD = 20

ML_TARGET_COLUMN = "next_week_ai_study_share"
ML_TARGET_DEFINITION = (
    "Observed AI Study Share (%) for the same participant in the "
    "immediately following study week."
)
MODEL_FILE = MODEL_DIR / "best_model.joblib"
MODEL_METADATA_FILE = MODEL_DIR / "model_metadata.json"
ML_DATASET_FILE = PROCESSED_DATA_DIR / "component3_ml_dataset.csv"
ML_DATASET_REPORT_FILE = REPORT_DIR / "ml_dataset_report.json"
MODEL_COMPARISON_REPORT_FILE = REPORT_DIR / "model_comparison_report.json"
PREPROCESSING_METADATA_FILE = REPORT_DIR / "preprocessing_metadata.json"
FEATURE_EXPLANATION_FILE = REPORT_DIR / "feature_explanations.json"
TRAINING_REPORT_FILE = REPORT_DIR / "component3_training_report.md"
