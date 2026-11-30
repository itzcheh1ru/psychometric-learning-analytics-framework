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


def register_validated_model(model, metadata: dict) -> None:
    """Persist only an explicitly approved candidate with grouped-CV evidence.

    Research owners must make the model-selection decision; this registry does
    not infer acceptable performance thresholds or select a champion itself.
    """
    required_fields = {
        "model_version",
        "target_column",
        "feature_columns",
        "selection_rationale",
        "validation_status",
        "evaluation",
    }
    missing_fields = required_fields - set(metadata)
    if missing_fields:
        raise ValueError(
            f"Model metadata is missing required fields: {sorted(missing_fields)}."
        )
    if metadata["validation_status"] != "approved":
        raise ValueError(
            "Only a research-owner-approved model can be registered."
        )
    evaluation = metadata["evaluation"]
    if (
        not isinstance(evaluation, dict)
        or not evaluation.get("participant_grouped")
        or evaluation.get("fold_count", 0) < 2
        or not evaluation.get("fold_scores")
    ):
        raise ValueError(
            "Model registration requires participant-grouped evaluation evidence."
        )
    if (
        not isinstance(metadata["feature_columns"], list)
        or not metadata["feature_columns"]
        or metadata["target_column"] in metadata["feature_columns"]
    ):
        raise ValueError(
            "Model metadata must define predictors separately from its target."
        )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model_temp_path = None
    metadata_temp_path = None
    try:
        with NamedTemporaryFile(
            dir=MODEL_FILE.parent,
            suffix=".joblib.tmp",
            delete=False,
        ) as model_file:
            model_temp_path = Path(model_file.name)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=MODEL_METADATA_FILE.parent,
            suffix=".json.tmp",
            delete=False,
        ) as metadata_file:
            metadata_temp_path = Path(metadata_file.name)

        joblib.dump(model, model_temp_path)
        metadata_temp_path.write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        model_temp_path.replace(MODEL_FILE)
        metadata_temp_path.replace(MODEL_METADATA_FILE)
    finally:
        for temporary_path in (model_temp_path, metadata_temp_path):
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
