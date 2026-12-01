"""Versioned storage boundary for explicitly selected Component 3 models."""

import json
from pathlib import Path

import pandas as pd
from tempfile import NamedTemporaryFile

import joblib

from app.services.longitudinal.ml.config import (
    MODEL_FILE,
    MODEL_METADATA_FILE,
    MIN_TEMPORAL_VALIDATION_FOLDS,
    MIN_VALIDATION_PARTICIPANTS_PER_FOLD,
    RAW_DATA_DIR,
)
from app.services.longitudinal.ml.dataset_builder import get_training_readiness

MIN_VALID_WEEKS_FOR_LONGITUDINAL_PREDICTION = 3


class ModelNotAvailableError(RuntimeError):
    """Raised when there is no registered Component 3 model to serve."""


def _validated_metadata(metadata: dict) -> bool:
    """Fail closed unless stored metadata proves all registration gates passed."""
    if not isinstance(metadata, dict):
        return False
    if metadata.get("validation_status") != "passed":
        return False
    training_weeks = metadata.get("training_weeks")
    if not isinstance(training_weeks, list):
        return False
    try:
        normalized_training_weeks = {
            int(week) for week in training_weeks
        }
    except (TypeError, ValueError):
        return False
    if len(normalized_training_weeks) < 5:
        return False
    validation = metadata.get("validation")
    if not isinstance(validation, dict):
        return False
    reliability = validation.get("reliability", {})
    if not isinstance(reliability, dict) or not reliability.get("sufficient"):
        return False
    candidates = validation.get("candidates", {})
    model_type = metadata.get("model_type")
    evaluation = candidates.get(model_type) if isinstance(candidates, dict) else None
    baseline = validation.get("baseline_metrics", {})
    if not isinstance(evaluation, dict) or not isinstance(baseline, dict):
        return False
    minimum_folds = reliability.get(
        "minimum_temporal_folds",
        MIN_TEMPORAL_VALIDATION_FOLDS,
    )
    if (
        not isinstance(evaluation.get("fold_count"), int)
        or not isinstance(minimum_folds, int)
        or evaluation["fold_count"] < MIN_TEMPORAL_VALIDATION_FOLDS
        or evaluation["fold_count"] < minimum_folds
    ):
        return False
    if not evaluation.get("all_folds_meet_participant_minimum"):
        return False
    folds = evaluation.get("folds")
    if not isinstance(folds, list) or len(folds) < MIN_TEMPORAL_VALIDATION_FOLDS:
        return False
    if any(
        not isinstance(fold, dict)
        or fold.get("validation_participants", 0)
        < MIN_VALIDATION_PARTICIPANTS_PER_FOLD
        for fold in folds
    ):
        return False
    if any(
        evaluation.get(metric) is None or baseline.get(metric) is None
        for metric in ("mae", "rmse", "r2")
    ):
        return False
    try:
        metrics_pass = (
            evaluation["mae"] <= baseline["mae"]
            and evaluation["rmse"] <= baseline["rmse"]
            and evaluation["r2"] >= baseline["r2"]
            and any(
                evaluation[metric] < baseline[metric]
                for metric in ("mae", "rmse", "r2")
            )
        )
    except TypeError:
        return False
    metadata_metrics = metadata.get("evaluation_metrics", {})
    return bool(
        metrics_pass
        and isinstance(metadata_metrics, dict)
        and all(
            metadata_metrics.get(metric) == evaluation.get(metric)
            for metric in ("mae", "rmse", "r2")
        )
    )


def _valid_observed_weeks() -> list[int]:
    """Count weeks containing at least one valid positive-hour observation."""
    from app.services.longitudinal.analysis_service import analysis_service

    df = analysis_service.get_dataset()
    required = {
        "study_week",
        "ai_study_hours",
        "independent_study_hours",
    }
    if df.empty or not required.issubset(df.columns):
        return []
    ai_hours = pd.to_numeric(
        df["ai_study_hours"],
        errors="coerce",
    )
    independent_hours = pd.to_numeric(
        df["independent_study_hours"],
        errors="coerce",
    )
    weeks = pd.to_numeric(df["study_week"], errors="coerce")
    valid = df.loc[
        ai_hours.notna()
        & independent_hours.notna()
        & (ai_hours + independent_hours).gt(0)
        & weeks.notna(),
        ["study_week"],
    ].copy()
    valid["study_week"] = weeks.loc[valid.index].astype(int)
    return sorted(valid["study_week"].unique().tolist())


def get_model_status(raw_dir: Path = RAW_DATA_DIR) -> dict:
    readiness = get_training_readiness(raw_dir)
    observed_weeks = _valid_observed_weeks()
    data_analysis_available = bool(observed_weeks)
    model_version = None
    metadata = {}
    metadata_read_error = None
    if MODEL_METADATA_FILE.is_file():
        try:
            with MODEL_METADATA_FILE.open("r", encoding="utf-8") as metadata_file:
                metadata = json.load(metadata_file)
        except (OSError, json.JSONDecodeError) as error:
            metadata_read_error = str(error)
    files_registered = MODEL_FILE.is_file() and MODEL_METADATA_FILE.is_file()
    registered = bool(files_registered and _validated_metadata(metadata))
    model_available = bool(
        registered and len(observed_weeks) >= MIN_VALID_WEEKS_FOR_LONGITUDINAL_PREDICTION
    )

    if model_available:
        status = "ready"
        message = (
            "ML MODEL READY: a registered model passed rolling-origin "
            "validation and has sufficient observed research weeks."
        )
        model_version = metadata.get("model_version")
    elif metadata_read_error:
        status = "invalid_registration"
        message = (
            "ML MODEL NOT READY: registered model metadata could not be read; "
            "predictions are disabled."
        )
    elif files_registered and not registered:
        status = "invalid_registration"
        message = (
            "ML MODEL NOT READY: registered metadata does not satisfy the "
            "current validation and training-week requirements."
        )
    elif len(observed_weeks) < MIN_VALID_WEEKS_FOR_LONGITUDINAL_PREDICTION:
        status = "pending"
        message = (
            "DATA ANALYSIS AVAILABLE: descriptive analysis can use the "
            f"{len(observed_weeks)} valid observed week(s). ML MODEL NOT READY: "
            "longitudinal prediction requires at least 3 valid observed weeks "
            "and successful temporal validation."
            if data_analysis_available
            else (
                "DATA ANALYSIS PENDING: no valid observed research weeks are "
                "available. ML MODEL NOT READY: at least 3 valid observed "
                "weeks and successful temporal validation are required."
            )
        )
        if not readiness["training_ready"]:
            message += " " + readiness["message"]
    elif not readiness["training_ready"]:
        status = "pending"
        message = (
            "DATA ANALYSIS AVAILABLE. ML MODEL NOT READY: sufficient valid "
            "weeks for descriptive analysis exist, but the REAL research "
            "training dataset has not met the configured rolling-validation "
            "readiness gate. " + readiness["message"]
        )
    else:
        status = "not_trained"
        message = (
            "DATA ANALYSIS AVAILABLE. ML MODEL NOT READY: research data meet "
            "the training-readiness gate, but training and validation have "
            "not produced a registered model."
        )

    metrics = metadata.get("evaluation_metrics", {}) if model_available else {}

    return {
        **readiness,
        "data_analysis_available": data_analysis_available,
        "valid_observed_weeks": observed_weeks,
        "valid_observed_week_count": len(observed_weeks),
        "longitudinal_prediction_eligible": (
            len(observed_weeks) >= MIN_VALID_WEEKS_FOR_LONGITUDINAL_PREDICTION
        ),
        "model_available": model_available,
        "ml_model_ready": model_available,
        "future_user_mode": (
            "production_inference" if model_available else "descriptive_only"
        ),
        "model_status": status,
        "message": message,
        "readiness_message": message,
        "model_version": model_version,
        "training_weeks": metadata.get("training_weeks", []) if model_available else [],
        "training_participants": (
            metadata.get("number_of_participants") if model_available else None
        ),
        "training_pairs": (
            metadata.get("number_of_student_week_pairs")
            if model_available
            else None
        ),
        "validation_method": (
            metadata.get("validation_method") if model_available else None
        ),
        "MAE": metrics.get("mae"),
        "RMSE": metrics.get("rmse"),
        "R2": metrics.get("r2"),
        "trained_at": (
            metadata.get("training_timestamp") if model_available else None
        ),
    }


def load_registered_model():
    if not MODEL_FILE.is_file() or not MODEL_METADATA_FILE.is_file():
        raise ModelNotAvailableError(
            "No validated Component 3 research model is registered."
        )
    with MODEL_METADATA_FILE.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if not _validated_metadata(metadata):
        raise ModelNotAvailableError(
            "Registered Component 3 model has not passed the current "
            "validation and training-week readiness gates."
        )
    if len(_valid_observed_weeks()) < MIN_VALID_WEEKS_FOR_LONGITUDINAL_PREDICTION:
        raise ModelNotAvailableError(
            "At least 3 valid observed research weeks are required before "
            "future-user predictions can be served."
        )
    return joblib.load(MODEL_FILE), metadata


def register_validated_model(
    model,
    metadata: dict,
    *,
    model_file: Path = MODEL_FILE,
    metadata_file: Path = MODEL_METADATA_FILE,
) -> None:
    """Persist only a candidate that passed temporal and baseline validation."""
    required_fields = {
        "model_version",
        "target_name",
        "target_column",
        "feature_names",
        "feature_columns",
        "preprocessing_version",
        "model_type",
        "training_data_version",
        "validation_method",
        "evaluation_metrics",
        "training_timestamp",
        "number_of_participants",
        "number_of_student_week_pairs",
        "training_weeks",
        "validation_status",
        "validation",
    }
    missing_fields = required_fields - set(metadata)
    if missing_fields:
        raise ValueError(
            f"Model metadata is missing required fields: {sorted(missing_fields)}."
        )
    if metadata["validation_status"] != "passed":
        raise ValueError(
            "Only a candidate that passed rolling-origin validation can be registered."
        )
    validation = metadata["validation"]
    evaluation = validation.get("candidates", {}).get(metadata["model_type"])
    baseline = validation.get("baseline_metrics", {})
    if (
        not validation.get("reliability", {}).get("sufficient")
        or not isinstance(evaluation, dict)
        or evaluation.get("fold_count", 0) < 3
        or not evaluation.get("all_folds_meet_participant_minimum")
        or not isinstance(baseline, dict)
        or any(
            evaluation.get(metric) is None or baseline.get(metric) is None
            for metric in ("mae", "rmse", "r2")
        )
        or evaluation["mae"] > baseline["mae"]
        or evaluation["rmse"] > baseline["rmse"]
        or evaluation["r2"] < baseline["r2"]
        or not any(
            evaluation[metric] < baseline[metric]
            for metric in ("mae", "rmse", "r2")
        )
    ):
        raise ValueError(
            "Model registration requires reliable rolling-origin evidence that "
            "is no worse than the persistence baseline on MAE, RMSE, and R²."
        )
    if (
        not isinstance(metadata["feature_columns"], list)
        or not metadata["feature_columns"]
        or metadata["feature_columns"] != metadata["feature_names"]
        or metadata["target_column"] in metadata["feature_columns"]
        or metadata["target_name"] != metadata["target_column"]
    ):
        raise ValueError(
            "Model metadata must define predictors separately from its target."
        )

    model_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file.parent.mkdir(parents=True, exist_ok=True)
    model_temp_path = None
    metadata_temp_path = None
    try:
        with NamedTemporaryFile(
            dir=model_file.parent,
            suffix=".joblib.tmp",
            delete=False,
        ) as model_stream:
            model_temp_path = Path(model_stream.name)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=metadata_file.parent,
            suffix=".json.tmp",
            delete=False,
        ) as metadata_stream:
            metadata_temp_path = Path(metadata_stream.name)

        joblib.dump(model, model_temp_path)
        metadata_temp_path.write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        model_temp_path.replace(model_file)
        metadata_temp_path.replace(metadata_file)
    finally:
        for temporary_path in (model_temp_path, metadata_temp_path):
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
