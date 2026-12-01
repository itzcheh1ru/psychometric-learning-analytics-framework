"""Chronological model comparison and guarded final-model registration."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from app.services.longitudinal.ml.config import (
    FEATURE_EXPLANATION_FILE,
    ML_TARGET_COLUMN,
    MODEL_COMPARISON_REPORT_FILE,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    PREPROCESSING_METADATA_FILE,
    RAW_DATA_DIR,
    REPORT_DIR,
    TRAINING_REPORT_FILE,
)
from app.services.longitudinal.ml.dataset_builder import (
    PAIR_METADATA_COLUMNS,
    build_longitudinal_dataset,
    get_training_readiness,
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


def _feature_explanations(
    model,
    dataset: pd.DataFrame,
    feature_names: list[str],
) -> dict:
    """Describe global permutation importance without implying causality."""
    importance = permutation_importance(
        model,
        dataset[feature_names].apply(pd.to_numeric, errors="coerce"),
        pd.to_numeric(dataset[ML_TARGET_COLUMN], errors="coerce"),
        scoring="neg_mean_absolute_error",
        n_repeats=3,
        random_state=42,
    )
    ranked = sorted(
        (
            {
                "feature": feature,
                "mean_mae_increase_when_permuted": float(mean),
                "standard_deviation": float(std),
            }
            for feature, mean, std in zip(
                feature_names,
                importance.importances_mean,
                importance.importances_std,
            )
        ),
        key=lambda item: item["mean_mae_increase_when_permuted"],
        reverse=True,
    )
    return {
        "status": "available",
        "method": "Global permutation importance on the final training dataset",
        "metric": "Increase in MAE after permuting one feature",
        "features": ranked,
        "interpretation_note": (
            "Exploratory model contribution ranking; it is not causal evidence, "
            "and correlated features can share or obscure importance."
        ),
    }


def _write_markdown_report(
    path: Path,
    report: dict,
    readiness: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    validation = report.get("validation") or {}
    reliability = validation.get("reliability", {})
    lines = [
        "# Component 3 Model Training Report",
        "",
        f"- **Status:** {report['status']}",
        f"- **Message:** {report['message']}",
        f"- **Target:** {ML_TARGET_COLUMN}",
        f"- **Feature count:** {len(report.get('feature_names', []))}",
        f"- **REAL weekly files found:** "
        f"{', '.join(f'Week {week}' for week in readiness['available_weeks']) or 'none'}",
        f"- **Consecutive completed weeks:** "
        f"{', '.join(f'Week {week}' for week in readiness['completed_weeks']) or 'none'}",
        f"- **Required completed weeks:** {readiness['minimum_completed_weeks']}",
        f"- **Training pairs:** {report['number_of_student_week_pairs']}",
        f"- **Participants:** {report['number_of_participants']}",
        f"- **Validation method:** "
        f"{validation.get('validation_method', 'not run')}",
        f"- **Temporal folds available:** "
        f"{reliability.get('temporal_folds_available', 0)} "
        f"(minimum required: {reliability.get('minimum_temporal_folds', 'n/a')})",
        f"- **Selected model:** {report.get('selected_model') or 'none'}",
        f"- **Model saved:** {'yes' if report.get('model_saved') else 'no'}",
        "",
        "## Candidate comparison",
        "",
        "| Model | Status | MAE | RMSE | R² | Validation pairs |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for model in report.get("models", []):
        lines.append(
            "| {model_name} | {status} | {mae} | {rmse} | {r2} | {pairs} |".format(
                model_name=model["model_name"],
                status=model["status"],
                mae=model["mae"] if model["mae"] is not None else "n/a",
                rmse=model["rmse"] if model["rmse"] is not None else "n/a",
                r2=model["r2"] if model["r2"] is not None else "n/a",
                pairs=model["number_of_validation_pairs"],
            )
        )
    lines.extend(
        [
            "",
            "## Reproducibility and integrity",
            "",
            "- Source inputs are exact `Week_01_REAL.xlsx` through "
            "`Week_06_REAL.xlsx` files found in the configured raw-data folder.",
            "- Only validated, observed current-week → immediately-next-week "
            "participant pairs are used.",
            "- Missing weeks and observations are not synthesized or imputed in "
            "the research dataset.",
            "- Model selection uses expanding-window rolling-origin validation.",
            "- An existing model is not replaced unless a candidate passes all "
            "registration gates.",
            "",
            "## Generated artifacts",
            "",
            f"- Canonical data quality: `{REPORT_DIR / 'data_quality_report.json'}`",
            f"- Feature schema and summary: `{REPORT_DIR / 'feature_schema.json'}`, "
            f"`{REPORT_DIR / 'feature_summary.json'}`",
            f"- Training dataset report: `{REPORT_DIR / 'ml_dataset_report.json'}`",
            f"- Preprocessing metadata: `{PREPROCESSING_METADATA_FILE}`",
            f"- Model comparison: `{MODEL_COMPARISON_REPORT_FILE}`",
            f"- Feature explanations: `{FEATURE_EXPLANATION_FILE}`",
            f"- Model: `{MODEL_FILE}`",
            f"- Model metadata: `{MODEL_METADATA_FILE}`",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_reproducible_training_command() -> dict:
    """Run ingestion, feature creation, pair validation, evaluation, and reporting."""
    readiness = get_training_readiness(RAW_DATA_DIR)
    if not readiness["available_weeks"]:
        raise FileNotFoundError(
            f"No REAL weekly Excel exports found in {RAW_DATA_DIR}."
        )

    # This refreshes the canonical dataset, quality report, feature dataset,
    # feature schema, feature summary, and genuine observed-week pair dataset.
    dataset = build_longitudinal_dataset()
    report = run_training_pipeline(dataset)

    preprocessing = Component3FeaturePipeline().metadata()
    preprocessing.update(
        {
            "preprocessing_version": PREPROCESSING_VERSION,
            "training_imputation": IMPUTER_CONFIGURATION,
            "source_files": [
                f"Week_{week:02d}_REAL.xlsx"
                for week in readiness["available_weeks"]
            ],
            "training_target": ML_TARGET_COLUMN,
        }
    )
    _write_report(PREPROCESSING_METADATA_FILE, preprocessing)

    explanations = report.get("feature_explanations") or {
        "status": "unavailable",
        "reason": (
            "No model passed the required temporal validation gates; "
            "feature explanations are not generated for an unvalidated model."
        ),
        "features": [],
    }
    _write_report(FEATURE_EXPLANATION_FILE, explanations)

    if report.get("model_saved"):
        with MODEL_METADATA_FILE.open("r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        metadata["preprocessing_metadata_file"] = str(
            PREPROCESSING_METADATA_FILE
        )
        metadata["feature_explanation_file"] = str(FEATURE_EXPLANATION_FILE)
        _write_report(MODEL_METADATA_FILE, metadata)

    _write_markdown_report(TRAINING_REPORT_FILE, report, readiness)
    report["readiness"] = readiness
    report["artifacts"] = {
        "preprocessing_metadata": str(PREPROCESSING_METADATA_FILE),
        "feature_explanations": str(FEATURE_EXPLANATION_FILE),
        "training_report": str(TRAINING_REPORT_FILE),
        "comparison_report": str(MODEL_COMPARISON_REPORT_FILE),
    }
    return report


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
    if not dataset["target_study_week"].eq(
        dataset["current_study_week"] + 1
    ).all():
        raise ValueError(
            "Training rows must contain observed immediately-next-week targets."
        )
    if dataset["participant_reference"].isna().any():
        raise ValueError("Training participants must have anonymized references.")
    numeric_features = dataset[feature_names].apply(
        pd.to_numeric,
        errors="coerce",
    )
    if numeric_features.isin([float("inf"), float("-inf")]).any().any():
        raise ValueError("Training features must not contain infinite values.")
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
            numeric_features,
            pd.to_numeric(dataset[ML_TARGET_COLUMN], errors="coerce"),
        )
        explanations = _feature_explanations(
            final_model,
            dataset,
            feature_names,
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
            "feature_explanations": explanations,
        }
        register_validated_model(
            final_model,
            metadata,
            model_file=model_file,
            metadata_file=metadata_file,
        )
        report["model_saved"] = True
        report["model_metadata"] = metadata
        report["feature_explanations"] = explanations

    _write_report(report_file, report)
    return report


if __name__ == "__main__":
    result = run_reproducible_training_command()
    print(result["message"])
    print(f"Comparison report: {MODEL_COMPARISON_REPORT_FILE}")
    print(f"Training report: {TRAINING_REPORT_FILE}")
    if result["model_saved"]:
        print(f"Selected model: {result['selected_model']}")
        print(f"Saved model: {MODEL_FILE}")
        print(f"Saved metadata: {MODEL_METADATA_FILE}")
    else:
        raise SystemExit(2)
