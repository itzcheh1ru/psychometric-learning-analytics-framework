"""Versioned storage boundary for explicitly selected Component 3 models."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib

from app.services.longitudinal.ml.config import (
    MODEL_FILE,
    MODEL_METADATA_FILE,
    RAW_DATA_DIR,
)
from app.services.longitudinal.ml.dataset_builder import get_training_readiness


class ModelNotAvailableError(RuntimeError):
    """Raised when there is no registered Component 3 model to serve."""


def get_model_status(raw_dir: Path = RAW_DATA_DIR) -> dict:
    readiness = get_training_readiness(raw_dir)
    registered = MODEL_FILE.is_file() and MODEL_METADATA_FILE.is_file()
    if registered:
        message = "A Component 3 research model is registered."
        status = "available"
    elif not readiness["training_ready"]:
        message = readiness["message"]
        status = "pending"
    else:
        message = (
            "Research model training has not been run; no final model is registered."
        )
        status = "not_trained"

    return {
        **readiness,
        "model_available": registered,
        "model_status": status,
        "message": message,
    }


def load_registered_model():
    if not MODEL_FILE.is_file() or not MODEL_METADATA_FILE.is_file():
        raise ModelNotAvailableError(
            "No validated Component 3 research model is registered."
        )
    with MODEL_METADATA_FILE.open("r", encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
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
