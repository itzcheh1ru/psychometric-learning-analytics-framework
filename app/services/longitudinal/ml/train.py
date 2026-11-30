"""Explicit, participant-aware candidate training; never runs on import."""

from sklearn.base import clone

from app.services.longitudinal.ml.dataset_builder import build_training_dataset
from app.services.longitudinal.ml.evaluate import evaluate_candidate


IDENTIFIER_COLUMNS = {"participant_reference"}


def train_candidate(
    estimator,
    target_column: str,
    feature_columns: list[str],
    scoring: str,
    n_splits: int = 5,
) -> tuple[object, dict]:
    """Evaluate a configured candidate, then fit it on the real research rows.

    No target, feature set, estimator, or scoring metric is selected by default.
    Calling this function requires explicit research-design decisions.
    """
    if not target_column:
        raise ValueError("An explicit research outcome column is required.")
    if not feature_columns:
        raise ValueError("An explicit predictor feature list is required.")
    if target_column in feature_columns:
        raise ValueError("The target column cannot also be a predictor.")
    if IDENTIFIER_COLUMNS.intersection(feature_columns):
        raise ValueError("Participant identifiers cannot be model predictors.")

    dataset = build_training_dataset()
    missing_columns = set([target_column, *feature_columns]) - set(dataset.columns)
    if missing_columns:
        raise ValueError(
            f"Configured model columns are absent from the research dataset: "
            f"{sorted(missing_columns)}."
        )

    model_data = dataset[[*feature_columns, target_column, "participant_reference"]]
    if model_data.isna().any().any():
        missing_counts = model_data.isna().sum()
        missing_counts = missing_counts[missing_counts.gt(0)].to_dict()
        raise ValueError(
            "Missing values require an explicit preprocessing strategy before "
            f"training: {missing_counts}."
        )

    features = model_data[feature_columns]
    target = model_data[target_column]
    groups = model_data["participant_reference"]
    evaluation = evaluate_candidate(
        estimator,
        features,
        target,
        groups,
        scoring,
        n_splits,
    )
    fitted_estimator = clone(estimator).fit(features, target)
    evaluation.update(
        {
            "target_column": target_column,
            "feature_columns": list(feature_columns),
            "training_rows": int(len(model_data)),
        }
    )
    return fitted_estimator, evaluation
