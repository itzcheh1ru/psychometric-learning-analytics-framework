"""Model inference boundary for future student-facing predictions."""

import math
import re

import pandas as pd

from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)
from app.services.longitudinal.ml.model_registry import (
    ModelNotAvailableError,
    load_registered_model,
)
from app.services.longitudinal.validation import validate_weekly_record


def predict_student_outcome(features: dict) -> dict:
    """Return a registered model prediction without persisting user data."""
    model, metadata = load_registered_model()
    feature_columns = metadata.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("Registered model metadata has no feature contract.")
    missing_features = set(feature_columns) - set(features)
    if missing_features:
        raise ValueError(
            f"Prediction input is missing features: {sorted(missing_features)}."
        )
    ordered_features = {name: features[name] for name in feature_columns}
    for name, value in ordered_features.items():
        if (
            value is None
            or isinstance(value, (bool, dict, list))
            or (
                isinstance(value, float)
                and not math.isfinite(value)
            )
        ):
            raise ValueError(
                f"Prediction feature '{name}' must be a finite JSON scalar."
            )
    prediction = model.predict(pd.DataFrame([ordered_features]))[0]
    return {
        "prediction": prediction.item()
        if hasattr(prediction, "item")
        else prediction,
        "model_version": metadata.get("model_version"),
    }


def predict_next_week_for_user(records: list[dict]) -> dict:
    """Transform one user's validated history and predict from its latest week."""
    if not isinstance(records, list) or not records:
        raise ValueError("At least one user weekly record is required.")

    sanitized_records = []
    for index, record in enumerate(records):
        validation = validate_weekly_record(record)
        if not validation.is_valid:
            raise ValueError(
                f"Weekly record {index + 1} is invalid: "
                f"{'; '.join(validation.errors)}"
            )
        sanitized_records.append(validation.sanitized)

    participants = {
        record["participant_reference"] for record in sanitized_records
    }
    if len(participants) != 1:
        raise ValueError("Prediction accepts one user's records at a time.")
    if len({record["study_week"] for record in sanitized_records}) != len(
        sanitized_records
    ):
        raise ValueError("Prediction accepts only one record per study week.")

    model, metadata = load_registered_model()
    feature_columns = metadata.get(
        "feature_names",
        metadata.get("feature_columns"),
    )
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("Registered model metadata has no feature contract.")

    pipeline = Component3FeaturePipeline()
    if feature_columns != pipeline.feature_names:
        raise ValueError(
            "Registered model feature schema does not match the current "
            "student-input transformation."
        )
    transformed = pipeline.transform(pd.DataFrame(sanitized_records))
    current_features = transformed.iloc[[-1]].reindex(columns=feature_columns)
    latest_record = max(
        sanitized_records,
        key=lambda record: int(
            re.search(r"\d+", record["study_week"]).group()
        ),
    )
    prediction = float(model.predict(current_features)[0])
    model_factors = []
    reference_values = metadata.get("feature_reference_values")
    if isinstance(reference_values, dict):
        for feature in feature_columns:
            reference = reference_values.get(feature)
            if reference is None or pd.isna(reference):
                continue
            altered = current_features.copy()
            altered.loc[altered.index[0], feature] = reference
            alternative_prediction = float(model.predict(altered)[0])
            effect = prediction - alternative_prediction
            if abs(effect) > 1e-8:
                model_factors.append(
                    {
                        "feature": feature,
                        "current_value": (
                            float(current_features.iloc[0][feature])
                            if pd.notna(current_features.iloc[0][feature])
                            else None
                        ),
                        "training_reference_value": float(reference),
                        "prediction_change_from_reference": effect,
                        "absolute_sensitivity": abs(effect),
                    }
                )
        model_factors.sort(
            key=lambda factor: factor["absolute_sensitivity"],
            reverse=True,
        )
    top_factors = model_factors[:5]
    if top_factors:
        explanation = (
            "Top factors are one-at-a-time model sensitivities relative to "
            "training-set feature medians. They describe model behavior, not "
            "causal effects or guaranteed outcomes."
        )
    else:
        explanation = (
            "A prediction was produced, but this model has no stored reference "
            "values for a feature-sensitivity explanation."
        )
    return {
        "status": "predicted",
        "target": "next_week_ai_study_share",
        "prediction": prediction,
        "based_on_week": latest_record["study_week"],
        "model_version": metadata.get("model_version"),
        "model_type": metadata.get("model_type"),
        "validation_status": metadata.get("validation_status"),
        "validation_method": metadata.get("validation_method"),
        "evaluation_metrics": metadata.get("evaluation_metrics"),
        "explanation": explanation,
        "model_factors": top_factors,
    }


__all__ = [
    "ModelNotAvailableError",
    "predict_next_week_for_user",
    "predict_student_outcome",
]
