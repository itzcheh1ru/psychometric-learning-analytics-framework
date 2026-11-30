"""Model inference boundary for future student-facing predictions."""

import math

from app.services.longitudinal.ml.model_registry import load_registered_model
import pandas as pd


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
