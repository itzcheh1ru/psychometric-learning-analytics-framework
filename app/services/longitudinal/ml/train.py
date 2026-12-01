"""Chronological model comparison and guarded final-model registration."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from app.services.longitudinal.ml.config import (
    ML_TARGET_COLUMN,
    MODEL_COMPARISON_REPORT_FILE,
    MODEL_FILE,
    MODEL_METADATA_FILE,
)
from app.services.longitudinal.ml.dataset_builder import (
    PAIR_METADATA_COLUMNS,
    build_longitudinal_dataset,
)
from app.services.longitudinal.ml.evaluate import (
    candidate_passes_baseline,
    evaluate_temporal_candidates,
)
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)
from app.services.longitudinal.ml.model_registry import register_validated_model

PREPROCESSING_VERSION = "component3-fold-local-median-imputer-v1"
BASELINE_NAME = "Persistence Baseline (current AI Study Share)"
IMPUTER_CONFIGURATION = {
    "strategy": "median, fit independently within each training fold",
    "empty_training_column": (
        "kept by SimpleImputer and replaced with 0 only for model fitting"
    ),
}


def _candidate_estimators() -> dict:
    return {
        "Linear Regression": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                ("regressor", LinearRegression()),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=300,
                        min_samples_leaf=5,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting Regressor": Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(strategy="median", keep_empty_features=True),
                ),
                (
                    "regressor",
                    HistGradientBoostingRegressor(
                        max_iter=100,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def _training_configuration(name: str) -> dict:
    if name == BASELINE_NAME:
        return {
            "type": "persistence baseline",
            "prediction": "current-week AI Study Share",
        }
    if name == "Linear Regression":
        return {
            "estimator": "sklearn.linear_model.LinearRegression",
            "parameters": {},
            "preprocessing": IMPUTER_CONFIGURATION,
        }
    if name == "Random Forest Regressor":
        return {
            "estimator": "sklearn.ensemble.RandomForestRegressor",
            "parameters": {
                "n_estimators": 300,
                "min_samples_leaf": 5,
                "random_state": 42,
                "n_jobs": -1,
            },
            "preprocessing": IMPUTER_CONFIGURATION,
        }
    return {
        "estimator": "sklearn.ensemble.HistGradientBoostingRegressor",
        "parameters": {
            "max_iter": 100,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0,
            "random_state": 42,
        },
        "preprocessing": IMPUTER_CONFIGURATION,
    }


def _data_version(dataset: pd.DataFrame) -> str:
    canonical = dataset.to_csv(
        index=False,
        float_format="%.12g",
        na_rep="<NA>",
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _empty_result(name: str, training_pairs: int, reason: str) -> dict:
    return {
        "model_name": name,
        "training_configuration": _training_configuration(name),
        "validation_method": (
            "Expanding-window rolling-origin by current study week"
        ),
        "mae": None,
        "rmse": None,
        "r2": None,
        "number_of_training_pairs": int(training_pairs),
        "number_of_validation_pairs": 0,
        "fold_count": 0,
        "folds": [],
        "status": "not_evaluated",
        "reason": reason,
    }


def run_training_pipeline(
    dataset: pd.DataFrame | None = None,
    *,
    model_file: Path = MODEL_FILE,
    metadata_file: Path = MODEL_METADATA_FILE,
    report_file: Path = MODEL_COMPARISON_REPORT_FILE,
) -> dict:
    """Run rolling-origin evaluation and register only a validated winner."""
    if dataset is None:
        dataset = build_longitudinal_dataset()
    dataset = dataset.copy()
    pipeline = Component3FeaturePipeline()
    feature_names = pipeline.feature_names
    expected_columns = {
        *PAIR_METADATA_COLUMNS,
        *feature_names,
        ML_TARGET_COLUMN,
    }
    missing_columns = expected_columns - set(dataset.columns)
    if missing_columns:
        raise ValueError(
            f"Training dataset is missing required columns: "
            f"{sorted(missing_columns)}."
        )
    if dataset.duplicated(
        ["participant_reference", "current_study_week"]
    ).any():
        raise ValueError("Training dataset contains duplicate participant-week pairs.")
    if dataset.empty:
        reason = "No valid real current-week to next-week pairs are available."
        report = {
            "status": "insufficient_data",
            "message": reason,
            "target_name": ML_TARGET_COLUMN,
            "feature_names": feature_names,
            "number_of_participants": 0,
            "number_of_student_week_pairs": 0,
            "validation": None,
            "models": [
                _empty_result(name, 0, reason)
                for name in (
                    BASELINE_NAME,
                    *_candidate_estimators().keys(),
                )
            ],
            "selected_model": None,
            "model_saved": False,
        }
        _write_report(report_file, report)
        return report

    if dataset[ML_TARGET_COLUMN].isna().any():
        raise ValueError("Training targets must not be missing.")
    if not pd.to_numeric(dataset[ML_TARGET_COLUMN], errors="coerce").between(
        0,
        100,
    ).all():
        raise ValueError("AI Study Share targets must be between 0 and 100.")

    estimators = {
        BASELINE_NAME: None,
        **_candidate_estimators(),
    }
    validation = evaluate_temporal_candidates(
        dataset,
        feature_names,
        estimators,
    )
    reliable = validation["reliability"]["sufficient"]
    baseline = validation["baseline_metrics"]
    report_models = []
    passing_candidates = []
    for name, result in validation["candidates"].items():
        passes = (
            name != BASELINE_NAME
            and reliable
            and candidate_passes_baseline(result, baseline)
        )
        if passes:
            passing_candidates.append(name)
        report_models.append(
            {
                "model_name": name,
                "training_configuration": _training_configuration(name),
                "validation_method": validation["validation_method"],
                "mae": result["mae"],
                "rmse": result["rmse"],
                "r2": result["r2"],
                "number_of_training_pairs": int(len(dataset)),
                "number_of_validation_pairs": result["validation_pairs"],
                "fold_count": result["fold_count"],
                "folds": result["folds"],
                "status": (
                    "passed_validation"
                    if passes
                    else (
                        "baseline"
                        if name == BASELINE_NAME
                        else "not_selected"
                    )
                ),
                "reason": (
                    "Passed all reliability gates and was no worse than the "
                    "persistence baseline on MAE, RMSE, and R²."
                    if passes
                    else (
                        "Baseline reference; not a trained model."
                        if name == BASELINE_NAME
                        else (
                            "Insufficient chronological validation evidence."
                            if not reliable
                            else (
                                "Did not improve or match the persistence "
                                "baseline on all required metrics."
                            )
                        )
                    )
                ),
            }
        )

    selected_name = None
    selected_metrics = None
    if passing_candidates:
        selected_name = sorted(
            passing_candidates,
            key=lambda name: (
                validation["candidates"][name]["mae"],
                validation["candidates"][name]["rmse"],
                -validation["candidates"][name]["r2"],
            ),
        )[0]
        selected_metrics = validation["candidates"][selected_name]

    report = {
        "status": "validated" if selected_name else (
            "insufficient_data" if not reliable else "no_candidate_passed"
        ),
        "message": (
            "A candidate passed rolling-origin validation and beat the "
            "persistence baseline."
            if selected_name
            else (
                "Model training is pending until sufficient REAL longitudinal "
                "observations are available."
                if not reliable
                else (
                    "No candidate met the persistence-baseline validation "
                    "criteria; no model was selected or saved."
                )
            )
        ),
        "target_name": ML_TARGET_COLUMN,
        "feature_names": feature_names,
        "preprocessing_version": PREPROCESSING_VERSION,
        "training_data_version": _data_version(dataset),
        "number_of_participants": int(dataset["participant_reference"].nunique()),
        "number_of_student_week_pairs": int(len(dataset)),
        "validation": validation,
        "models": report_models,
        "selected_model": selected_name,
        "model_saved": False,
    }

    if selected_name is not None and selected_metrics is not None:
        final_model = _candidate_estimators()[selected_name]
        final_model.fit(
            dataset[feature_names].apply(pd.to_numeric, errors="coerce"),
            pd.to_numeric(dataset[ML_TARGET_COLUMN], errors="coerce"),
        )
        trained_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "model_version": (
                f"component3-{trained_at.replace(':', '').replace('-', '')}-"
                f"{report['training_data_version'][:8]}"
            ),
            "target_name": ML_TARGET_COLUMN,
            "target_column": ML_TARGET_COLUMN,
            "feature_names": feature_names,
            "feature_columns": feature_names,
            "preprocessing_version": PREPROCESSING_VERSION,
            "model_type": selected_name,
            "training_data_version": report["training_data_version"],
            "validation_method": validation["validation_method"],
            "evaluation_metrics": {
                "mae": selected_metrics["mae"],
                "rmse": selected_metrics["rmse"],
                "r2": selected_metrics["r2"],
            },
            "training_timestamp": trained_at,
            "number_of_participants": report["number_of_participants"],
            "number_of_student_week_pairs": len(dataset),
            "training_weeks": sorted(
                {
                    int(week)
                    for column in ("current_study_week", "target_study_week")
                    for week in pd.to_numeric(
                        dataset[column],
                        errors="coerce",
                    ).dropna().unique()
                }
            ),
            "feature_reference_values": {
                name: (
                    float(value)
                    if pd.notna(value)
                    else None
                )
                for name, value in dataset[feature_names]
                .apply(pd.to_numeric, errors="coerce")
                .median()
                .items()
            },
            "training_configuration": _training_configuration(selected_name),
            "validation": validation,
            "validation_status": "passed",
            "selection_rationale": (
                "Selected by lowest rolling-origin MAE, then RMSE, then highest "
                "R² among models that met the reliability gates and were no "
                "worse than the persistence baseline on all three metrics."
            ),
        }
        register_validated_model(
            final_model,
            metadata,
            model_file=model_file,
            metadata_file=metadata_file,
        )
        report["model_saved"] = True
        report["model_metadata"] = metadata

    _write_report(report_file, report)
    return report


if __name__ == "__main__":
    result = run_training_pipeline()
    print(result["message"])
    print(f"Comparison report: {MODEL_COMPARISON_REPORT_FILE}")
    if result["model_saved"]:
        print(f"Selected model: {result['selected_model']}")
        print(f"Saved model: {MODEL_FILE}")
        print(f"Saved metadata: {MODEL_METADATA_FILE}")
