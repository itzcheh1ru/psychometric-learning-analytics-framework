"""Build model inputs only from the consent-aware real research pipeline."""

from pathlib import Path

import pandas as pd

from app.services.longitudinal import prepare_dataset
from app.services.longitudinal.feature_engineering import build_feature_dataset
from app.services.longitudinal.ml.config import (
    FIRST_STUDY_WEEK,
    LAST_STUDY_WEEK,
    MIN_COMPLETED_WEEKS_FOR_TRAINING,
    RAW_DATA_DIR,
)


class InsufficientResearchWeeksError(RuntimeError):
    """Raised when the real research dataset is not ready for model training."""


def available_real_weeks(raw_dir: Path = RAW_DATA_DIR) -> list[int]:
    """Return week numbers for exact REAL survey filenames found on disk."""
    return [
        week
        for week in range(FIRST_STUDY_WEEK, LAST_STUDY_WEEK + 1)
        if (raw_dir / f"Week_{week:02d}_REAL.xlsx").is_file()
    ]


def get_training_readiness(raw_dir: Path = RAW_DATA_DIR) -> dict:
    """Describe training readiness without implying that a model was trained."""
    available_weeks = available_real_weeks(raw_dir)
    completed_weeks = []
    for week in range(FIRST_STUDY_WEEK, LAST_STUDY_WEEK + 1):
        if week not in available_weeks:
            break
        completed_weeks.append(week)

    ready = len(completed_weeks) >= MIN_COMPLETED_WEEKS_FOR_TRAINING
    return {
        "available_weeks": available_weeks,
        "completed_weeks": completed_weeks,
        "completed_week_count": len(completed_weeks),
        "minimum_completed_weeks": MIN_COMPLETED_WEEKS_FOR_TRAINING,
        "training_ready": ready,
        "status": "ready" if ready else "pending",
        "message": (
            "Research dataset has enough consecutive real weekly exports for "
            "candidate evaluation."
            if ready
            else "Research model training pending: insufficient completed weeks."
        ),
    }


def build_research_dataset() -> pd.DataFrame:
    """Refresh clean and engineered research data from available REAL exports."""
    clean = prepare_dataset.build_dataset()
    if clean.empty:
        return clean
    return build_feature_dataset()


def build_training_dataset(
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Build training rows only after the minimum consecutive real weeks exist."""
    readiness = get_training_readiness(raw_dir)
    if not readiness["training_ready"]:
        raise InsufficientResearchWeeksError(readiness["message"])

    if raw_dir != RAW_DATA_DIR:
        raise ValueError(
            "Training data must be built from the configured research data directory."
        )

    features = build_research_dataset()
    observed_weeks = set(
        pd.to_numeric(features["study_week"], errors="coerce")
        .dropna()
        .astype(int)
    )
    required_weeks = set(readiness["completed_weeks"])
    if not required_weeks.issubset(observed_weeks):
        missing_weeks = sorted(required_weeks - observed_weeks)
        raise InsufficientResearchWeeksError(
            f"Research exports did not produce usable records for weeks: "
            f"{missing_weeks}."
        )
    return features
