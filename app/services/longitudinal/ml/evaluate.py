"""Participant-grouped cross-validation for longitudinal model candidates."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_validate

from app.services.longitudinal.ml.config import DEFAULT_CV_SPLITS


def evaluate_candidate(
    estimator,
    features: pd.DataFrame,
    target: pd.Series,
    participant_groups: pd.Series,
    scoring: str,
    n_splits: int = DEFAULT_CV_SPLITS,
) -> dict:
    """Evaluate an estimator without placing a participant in multiple folds."""
    if n_splits < 2:
        raise ValueError("At least two cross-validation folds are required.")
    if not scoring:
        raise ValueError("An explicit scikit-learn scoring metric is required.")
    if not (
        len(features) == len(target) == len(participant_groups)
    ):
        raise ValueError("Features, target, and participant groups must align.")
    if features.empty:
        raise ValueError("Candidate evaluation requires non-empty features.")
    if target.isna().any() or participant_groups.isna().any():
        raise ValueError(
            "Missing target or participant-group values must be resolved "
            "before evaluation."
        )

    unique_groups = participant_groups.nunique()
    fold_count = min(n_splits, unique_groups)
    if fold_count < 2:
        raise ValueError(
            "Participant-grouped evaluation requires at least two participants."
        )

    splitter = GroupKFold(n_splits=fold_count)
    results = cross_validate(
        estimator,
        features,
        target,
        groups=participant_groups,
        cv=splitter,
        scoring=scoring,
        return_train_score=False,
        error_score="raise",
    )
    scores = results["test_score"].astype(float)
    if not np.isfinite(scores).all():
        raise ValueError("Cross-validation produced non-finite scores.")

    return {
        "scoring": scoring,
        "fold_count": fold_count,
        "participant_count": int(unique_groups),
        "participant_grouped": True,
        "fold_scores": scores.tolist(),
        "mean_score": float(scores.mean()),
        "standard_deviation": float(scores.std(ddof=1)) if fold_count > 1 else 0.0,
    }
