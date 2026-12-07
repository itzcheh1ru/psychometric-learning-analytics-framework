"""Build model inputs only from the consent-aware real research pipeline."""

import json
import re
from pathlib import Path

import pandas as pd

from app.services.longitudinal import prepare_dataset
from app.services.longitudinal.feature_engineering import (
    build_feature_dataset,
    engineer_behavioral_features,
)
from app.services.longitudinal.ml.config import (
    FIRST_STUDY_WEEK,
    LAST_STUDY_WEEK,
    ML_DATASET_FILE,
    ML_DATASET_REPORT_FILE,
    ML_TARGET_COLUMN,
    ML_TARGET_DEFINITION,
    MIN_COMPLETED_WEEKS_FOR_TRAINING,
    RAW_DATA_DIR,
)
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)

TARGET_COLUMN = ML_TARGET_COLUMN
PAIR_METADATA_COLUMNS = (
    "participant_reference",
    "current_study_week",
    "target_study_week",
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
            else (
                "Model training is pending until sufficient REAL longitudinal "
                "observations are available."
            )
        ),
    }


def build_research_dataset() -> pd.DataFrame:
    """Refresh clean and engineered research data from available REAL exports."""
    clean = prepare_dataset.build_dataset()
    if clean.empty:
        return clean
    return build_feature_dataset(include_participant_features=True)


def _week_number(value) -> int | None:
    if pd.isna(value):
        return None
    match = re.search(r"\d+", str(value))
    if match is None:
        return None
    week = int(match.group())
    return week if FIRST_STUDY_WEEK <= week <= LAST_STUDY_WEEK else None


def _build_observed_week_pairs(
    records: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Create exact N-to-N+1 pairs, using predictors from week N only."""
    pipeline = Component3FeaturePipeline()
    feature_names = pipeline.feature_names
    if TARGET_COLUMN in feature_names:
        raise ValueError("The target column must not be part of the feature schema.")

    engineered = engineer_behavioral_features(records)
    if not {"participant_reference", "study_week"}.issubset(engineered.columns):
        raise ValueError(
            "Research records must include participant_reference and study_week."
        )
    transformed = pipeline.transform(engineered)
    if len(engineered) != len(transformed):
        raise ValueError("Feature transformation changed the research row count.")

    week_numbers = engineered["study_week"].map(_week_number)
    participants = engineered["participant_reference"].astype("string").str.strip()
    usable_identity = participants.notna() & participants.ne("") & week_numbers.notna()
    keys = pd.DataFrame(
        {
            "participant_reference": participants,
            "study_week": week_numbers,
        },
        index=engineered.index,
    )
    keys = keys.loc[usable_identity]
    duplicate_keys = keys.duplicated(
        ["participant_reference", "study_week"],
        keep=False,
    )
    if duplicate_keys.any():
        duplicates = keys.loc[duplicate_keys].drop_duplicates().to_dict("records")
        raise ValueError(
            "Research records contain duplicate participant-week keys: "
            f"{duplicates}."
        )

    row_by_key = {
        (str(row.participant_reference), int(row.study_week)): row_index
        for row_index, row in keys.iterrows()
    }
    pairs = []
    for (participant, current_week), current_index in row_by_key.items():
        target_index = row_by_key.get((participant, current_week + 1))
        if target_index is None:
            continue
        target = pd.to_numeric(
            pd.Series([engineered.loc[target_index, "ai_study_share"]]),
            errors="coerce",
        ).iloc[0]
        if pd.isna(target) or not 0 <= target <= 100:
            continue

        pair = {
            "participant_reference": participant,
            "current_study_week": current_week,
            "target_study_week": current_week + 1,
        }
        pair.update(transformed.loc[current_index, feature_names].to_dict())
        pair[TARGET_COLUMN] = float(target)
        pairs.append(pair)

    columns = [*PAIR_METADATA_COLUMNS, *feature_names, TARGET_COLUMN]
    dataset = pd.DataFrame(pairs, columns=columns)
    if TARGET_COLUMN in feature_names or set(feature_names).intersection(
        {
            "participant_reference",
            "study_week",
            "current_study_week",
            "target_study_week",
        }
    ):
        raise ValueError("Pair metadata and target must remain outside model inputs.")

    pair_counts = dataset["participant_reference"].value_counts()
    target_values = pd.to_numeric(dataset[TARGET_COLUMN], errors="coerce")
    target_bins = pd.cut(
        target_values,
        bins=[0, 20, 40, 60, 80, 100],
        labels=["0-20", "20-40", "40-60", "60-80", "80-100"],
        include_lowest=True,
    )
    missing_counts = {
        column: int(count)
        for column, count in dataset[
            [*feature_names, TARGET_COLUMN]
        ].isna().sum().items()
    }
    weeks_represented = sorted(
        set(dataset.get("current_study_week", pd.Series(dtype=int)).tolist())
        | set(dataset.get("target_study_week", pd.Series(dtype=int)).tolist())
    )
    report = {
        "total_student_week_pairs": int(len(dataset)),
        "unique_participants": int(dataset["participant_reference"].nunique()),
        "weeks_represented": weeks_represented,
        "current_weeks_represented": sorted(
            set(dataset.get("current_study_week", pd.Series(dtype=int)).tolist())
        ),
        "target_weeks_represented": sorted(
            set(dataset.get("target_study_week", pd.Series(dtype=int)).tolist())
        ),
        "feature_count": int(len(feature_names)),
        "feature_names": list(feature_names),
        "target_column": TARGET_COLUMN,
        "target_definition": ML_TARGET_DEFINITION,
        "target_distribution": {
            "count": int(target_values.notna().sum()),
            "mean": (
                float(target_values.mean())
                if target_values.notna().any()
                else None
            ),
            "standard_deviation": (
                float(target_values.std()) if target_values.notna().sum() > 1 else None
            ),
            "minimum": (
                float(target_values.min()) if target_values.notna().any() else None
            ),
            "median": (
                float(target_values.median()) if target_values.notna().any() else None
            ),
            "maximum": (
                float(target_values.max()) if target_values.notna().any() else None
            ),
            "histogram_counts": {
                str(label): int(count)
                for label, count in target_bins.value_counts(sort=False).items()
            },
        },
        "missing_values": {
            "by_column": missing_counts,
            "total": int(sum(missing_counts.values())),
        },
        "participants_contributing_multiple_training_pairs": int(
            pair_counts.gt(1).sum()
        ),
        "pairs_per_participant_distribution": {
            str(pair_count): int(participant_count)
            for pair_count, participant_count in (
                pair_counts.value_counts().sort_index().items()
            )
        },
    }
    return dataset, report


def build_longitudinal_dataset() -> pd.DataFrame:
    """Build and report genuine current-week to next-week research pairs."""
    records = build_research_dataset()
    dataset, report = _build_observed_week_pairs(records)
    readiness = get_training_readiness()
    ready_for_training = readiness["training_ready"] and not dataset.empty
    report.update(
        {
            "available_weeks": readiness["available_weeks"],
            "completed_weeks": readiness["completed_weeks"],
            "minimum_completed_weeks": readiness["minimum_completed_weeks"],
            "training_ready": ready_for_training,
            "training_status": "ready" if ready_for_training else "pending",
            "training_message": (
                "Research dataset has enough consecutive real weekly exports for "
                "candidate evaluation."
                if ready_for_training
                else (
                    "Model training is pending until sufficient REAL longitudinal "
                    "observations are available."
                )
            ),
            "final_model_trained": False,
        }
    )
    ML_DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
    ML_DATASET_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(ML_DATASET_FILE, index=False)
    ML_DATASET_REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return dataset


def build_training_dataset(
    raw_dir: Path = RAW_DATA_DIR,
) -> pd.DataFrame:
    """Build paired training rows only after real-week readiness is satisfied."""
    readiness = get_training_readiness(raw_dir)
    if not readiness["training_ready"]:
        raise InsufficientResearchWeeksError(readiness["message"])

    if raw_dir != RAW_DATA_DIR:
        raise ValueError(
            "Training data must be built from the configured research data directory."
        )

    dataset = build_longitudinal_dataset()
    if dataset.empty:
        raise InsufficientResearchWeeksError(
            "No valid observed current-week to next-week target pairs are available."
        )
    return dataset
