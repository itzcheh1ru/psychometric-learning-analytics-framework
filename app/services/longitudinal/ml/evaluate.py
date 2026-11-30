"""Chronological rolling-origin evaluation for Component 3 regression models."""

import math

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.services.longitudinal.ml.config import (
    MIN_TEMPORAL_VALIDATION_FOLDS,
    MIN_VALIDATION_PARTICIPANTS_PER_FOLD,
    ML_TARGET_COLUMN,
)

CURRENT_WEEK_COLUMN = "current_study_week"
TARGET_WEEK_COLUMN = "target_study_week"
PARTICIPANT_COLUMN = "participant_reference"
BASELINE_FEATURE = "ai_study_share"


def rolling_origin_folds(dataset: pd.DataFrame) -> list[dict]:
    """Split by current transition week; training targets never extend past validation."""
    required = {
        CURRENT_WEEK_COLUMN,
        TARGET_WEEK_COLUMN,
        PARTICIPANT_COLUMN,
        ML_TARGET_COLUMN,
        BASELINE_FEATURE,
    }
    missing = required - set(dataset.columns)
    if missing:
        raise ValueError(f"Longitudinal dataset is missing columns: {sorted(missing)}.")
    if dataset.duplicated([PARTICIPANT_COLUMN, CURRENT_WEEK_COLUMN]).any():
        raise ValueError("Dataset contains duplicate participant/current-week pairs.")

    weeks = sorted(
        pd.to_numeric(dataset[CURRENT_WEEK_COLUMN], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
    )
    folds = []
    for validation_week in weeks:
        training = dataset.loc[
            pd.to_numeric(dataset[CURRENT_WEEK_COLUMN], errors="coerce")
            .lt(validation_week)
        ]
        validation = dataset.loc[
            pd.to_numeric(dataset[CURRENT_WEEK_COLUMN], errors="coerce")
            .eq(validation_week)
        ]
        validation = validation.loc[
            pd.to_numeric(validation[BASELINE_FEATURE], errors="coerce").notna()
        ]
        if training.empty or validation.empty:
            continue

        latest_training_target_week = int(
            pd.to_numeric(training[TARGET_WEEK_COLUMN]).max()
        )
        if latest_training_target_week > validation_week:
            raise ValueError(
                "Temporal validation leakage: a training target occurs after "
                "the validation prediction week."
            )
        folds.append(
            {
                "validation_current_week": int(validation_week),
                "training_indices": training.index,
                "validation_indices": validation.index,
                "training_pairs": int(len(training)),
                "validation_pairs": int(len(validation)),
                "training_participants": int(
                    training[PARTICIPANT_COLUMN].nunique()
                ),
                "validation_participants": int(
                    validation[PARTICIPANT_COLUMN].nunique()
                ),
                "overlapping_participants": int(
                    len(
                        set(training[PARTICIPANT_COLUMN])
                        & set(validation[PARTICIPANT_COLUMN])
                    )
                ),
            }
        )
    return folds


def _metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    actual_values = np.asarray(actual, dtype=float)
    predictions = np.asarray(predicted, dtype=float)
    if len(actual_values) != len(predictions) or not len(actual_values):
        raise ValueError("Metrics require aligned, non-empty actual and predicted values.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predictions).all():
        raise ValueError("Metrics require finite actual and predicted values.")
    return {
        "mae": float(mean_absolute_error(actual_values, predictions)),
        "rmse": float(math.sqrt(mean_squared_error(actual_values, predictions))),
        "r2": (
            float(r2_score(actual_values, predictions))
            if len(actual_values) >= 2
            else None
        ),
    }


def evaluate_temporal_candidates(
    dataset: pd.DataFrame,
    feature_names: list[str],
    estimators: dict[str, object],
) -> dict:
    """Evaluate every candidate on shared, strictly forward validation folds."""
    dataset = dataset.reset_index(drop=True)
    missing_features = set(feature_names) - set(dataset.columns)
    if missing_features:
        raise ValueError(
            f"Model feature columns are absent from the dataset: "
            f"{sorted(missing_features)}."
        )
    protected_columns = {
        ML_TARGET_COLUMN,
        PARTICIPANT_COLUMN,
        CURRENT_WEEK_COLUMN,
        TARGET_WEEK_COLUMN,
    }
    if protected_columns.intersection(feature_names):
        raise ValueError(
            "Target and pair metadata columns cannot be model predictors."
        )
    if ML_TARGET_COLUMN in feature_names:
        raise ValueError("Target leakage: target is included in model features.")

    folds = rolling_origin_folds(dataset)
    candidates = {}
    for name in estimators:
        predictions = []
        actuals = []
        fold_metrics = []
        for fold in folds:
            train = dataset.loc[fold["training_indices"]]
            validation = dataset.loc[fold["validation_indices"]]
            actual = pd.to_numeric(validation[ML_TARGET_COLUMN], errors="coerce")
            if actual.isna().any():
                raise ValueError("Validation targets must not be missing.")

            if name == "Persistence Baseline (current AI Study Share)":
                predicted = pd.to_numeric(
                    validation[BASELINE_FEATURE],
                    errors="coerce",
                ).to_numpy(dtype=float)
            else:
                estimator = clone(estimators[name])
                estimator.fit(
                    train[feature_names].apply(pd.to_numeric, errors="coerce"),
                    pd.to_numeric(train[ML_TARGET_COLUMN], errors="coerce"),
                )
                predicted = estimator.predict(
                    validation[feature_names].apply(pd.to_numeric, errors="coerce")
                )

            metrics = _metrics(actual, predicted)
            predictions.extend(np.asarray(predicted, dtype=float).tolist())
            actuals.extend(actual.astype(float).tolist())
            fold_metrics.append(
                {
                    "validation_current_week": fold["validation_current_week"],
                    "training_pairs": fold["training_pairs"],
                    "validation_pairs": fold["validation_pairs"],
                    "training_participants": fold["training_participants"],
                    "validation_participants": fold["validation_participants"],
                    "overlapping_participants": fold["overlapping_participants"],
                    **metrics,
                }
            )

        aggregate = (
            _metrics(pd.Series(actuals), np.asarray(predictions, dtype=float))
            if actuals
            else {"mae": None, "rmse": None, "r2": None}
        )
        candidates[name] = {
            **aggregate,
            "fold_count": len(fold_metrics),
            "validation_pairs": len(actuals),
            "folds": fold_metrics,
            "all_folds_meet_participant_minimum": bool(fold_metrics)
            and all(
                fold["validation_participants"]
                >= MIN_VALIDATION_PARTICIPANTS_PER_FOLD
                for fold in fold_metrics
            ),
        }

    baseline_name = "Persistence Baseline (current AI Study Share)"
    baseline_metrics = candidates[baseline_name]
    reliability = {
        "policy": (
            "Require at least three later-week validation transitions with "
            "at least 20 unique participants in each transition."
        ),
        "minimum_temporal_folds": MIN_TEMPORAL_VALIDATION_FOLDS,
        "minimum_validation_participants_per_fold": (
            MIN_VALIDATION_PARTICIPANTS_PER_FOLD
        ),
        "temporal_folds_available": len(folds),
        "sufficient": len(folds) >= MIN_TEMPORAL_VALIDATION_FOLDS
        and all(
            fold["validation_participants"]
            >= MIN_VALIDATION_PARTICIPANTS_PER_FOLD
            for fold in folds
        ),
    }
    return {
        "validation_method": (
            "Expanding-window rolling-origin by current study week. Each "
            "validation transition is later than every training transition; "
            "participant overlap is permitted only for their already-observed "
            "past weeks. No random row split is used."
        ),
        "folds": [
            {
                "validation_current_week": fold["validation_current_week"],
                "training_pairs": fold["training_pairs"],
                "validation_pairs": fold["validation_pairs"],
                "training_participants": fold["training_participants"],
                "validation_participants": fold["validation_participants"],
                "overlapping_participants": fold["overlapping_participants"],
                "latest_training_target_week": int(
                    pd.to_numeric(
                        dataset.loc[fold["training_indices"], TARGET_WEEK_COLUMN]
                    ).max()
                ),
            }
            for fold in folds
        ],
        "reliability": reliability,
        "baseline_name": baseline_name,
        "baseline_metrics": baseline_metrics,
        "candidates": candidates,
    }


def candidate_passes_baseline(candidate: dict, baseline: dict) -> bool:
    """Require reliable folds and non-inferiority on every requested metric."""
    if (
        candidate.get("mae") is None
        or candidate.get("rmse") is None
        or candidate.get("r2") is None
        or baseline.get("mae") is None
        or baseline.get("rmse") is None
        or baseline.get("r2") is None
        or candidate.get("fold_count", 0) < MIN_TEMPORAL_VALIDATION_FOLDS
        or not candidate.get("all_folds_meet_participant_minimum")
    ):
        return False
    no_worse = (
        candidate["mae"] <= baseline["mae"]
        and candidate["rmse"] <= baseline["rmse"]
        and candidate["r2"] >= baseline["r2"]
    )
    strictly_better = (
        candidate["mae"] < baseline["mae"]
        or candidate["rmse"] < baseline["rmse"]
        or candidate["r2"] > baseline["r2"]
    )
    return no_worse and strictly_better
