"""Inference boundary for a separately stored preliminary research model."""

import json
import math
import re

import joblib
import pandas as pd

from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)
from app.services.longitudinal.ml.preliminary_experiment import (
    PRELIMINARY_METADATA_FILE,
    PRELIMINARY_MODEL_FILE,
    PREDICTION_WARNING,
    get_preliminary_model_status,
)
from app.services.longitudinal.validation import validate_weekly_record


class PreliminaryPredictionUnavailableError(RuntimeError):
    """Raised when no currently eligible preliminary prediction is available."""


def _week_number(record: dict) -> int:
    match = re.search(r"\d+", str(record.get("study_week", "")))
    if match is None:
        raise ValueError("A valid study week is required for preliminary inference.")
    return int(match.group())


def predict_preliminary_for_user(records: list[dict]) -> dict:
    """Predict from one user's observed history without storing it."""
    status = get_preliminary_model_status()
    if not status["preliminary_model_available"]:
        raise PreliminaryPredictionUnavailableError(status["message"])
    if not isinstance(records, list) or not records:
        raise ValueError("At least one weekly record is required.")

    sanitized = []
    for index, record in enumerate(records):
        result = validate_weekly_record(record)
        if not result.is_valid:
            raise ValueError(
                f"Weekly record {index + 1} is invalid: "
                + "; ".join(result.errors)
            )
        sanitized.append(result.sanitized)

    participants = {
        record["participant_reference"] for record in sanitized
    }
    weeks = [_week_number(record) for record in sanitized]
    if len(participants) != 1:
        raise ValueError("Preliminary inference accepts one user at a time.")
    if len(set(weeks)) != len(weeks):
        raise ValueError("Only one user record per study week is permitted.")
    sanitized.sort(key=_week_number)

    pipeline = Component3FeaturePipeline()
    metadata = json.loads(
        PRELIMINARY_METADATA_FILE.read_text(encoding="utf-8")
    )
    feature_names = metadata.get("feature_names")
    if feature_names != pipeline.feature_names:
        raise PreliminaryPredictionUnavailableError(
            "The preliminary model feature schema no longer matches the "
            "student check-in transformation."
        )
    transformed = pipeline.transform(pd.DataFrame(sanitized))
    latest_index = len(sanitized) - 1
    current_features = transformed.iloc[[-1]].reindex(
        columns=feature_names
    )
    model = joblib.load(PRELIMINARY_MODEL_FILE)
    prediction = float(model.predict(current_features)[0])
    if not math.isfinite(prediction) or not 0 <= prediction <= 100:
        raise PreliminaryPredictionUnavailableError(
            "The preliminary model returned a value outside the valid "
            "0–100% AI Study Share range; no prediction is shown."
        )

    return {
        "status": "preliminary_prediction",
        "prediction_label": "Preliminary research prediction",
        "target": "next_week_ai_study_share",
        "prediction": prediction,
        "based_on_week": sanitized[latest_index]["study_week"],
        "model_version": metadata.get("model_version"),
        "model_type": metadata.get("model_type"),
        "validation_status": "preliminary_only",
        "evaluation_metrics": metadata.get("evaluation_metrics"),
        "baseline_metrics": metadata.get("baseline_metrics"),
        "important_features": metadata.get("important_features", []),
        "explanation": (
            "The model was fit using only the Week 01→02 training transition. "
            "Feature importance is exploratory training-set permutation "
            "importance, not causal evidence."
        ),
        "warning": PREDICTION_WARNING,
        "final_model": False,
        "persistence": False,
        "research_training_data": False,
    }


__all__ = [
    "PreliminaryPredictionUnavailableError",
    "predict_preliminary_for_user",
]
