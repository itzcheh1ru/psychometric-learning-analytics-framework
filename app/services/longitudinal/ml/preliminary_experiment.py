"""Separate, exploratory Week 01-to-03 model-development experiment."""

import hashlib
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance

from app.services.longitudinal.ml.config import (
    MIN_COMPLETED_WEEKS_FOR_TRAINING,
    MIN_VALIDATION_PARTICIPANTS_PER_FOLD,
    MODEL_DIR,
    MODEL_FILE,
    MODEL_METADATA_FILE,
    ML_TARGET_COLUMN,
    ML_TARGET_DEFINITION,
    PROCESSED_DATA_DIR,
    REPORT_DIR,
)
from app.services.longitudinal.ml.dataset_builder import (
    _build_observed_week_pairs,
)
from app.services.longitudinal.ml.evaluate import evaluate_temporal_candidates
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)
from app.services.longitudinal.ml.train import (
    BASELINE_NAME,
    _candidate_estimators,
    _training_configuration,
)
from app.services.longitudinal.data_quality import validate_dataset

PRELIMINARY_MODEL_DIR = MODEL_DIR / "preliminary"
PRELIMINARY_MODEL_FILE = PRELIMINARY_MODEL_DIR / "preliminary_model.joblib"
PRELIMINARY_METADATA_FILE = PRELIMINARY_MODEL_DIR / "model_metadata.json"
PRELIMINARY_REPORT_JSON = REPORT_DIR / "preliminary_model_development.json"
PRELIMINARY_REPORT_MARKDOWN = (
    REPORT_DIR / "preliminary_model_development_report.md"
)
CANONICAL_DATA_FILE = PROCESSED_DATA_DIR / "component3_weekly_clean.csv"

PRELIMINARY_TRAIN_CURRENT_WEEK = 1
PRELIMINARY_TEST_CURRENT_WEEK = 2
MIN_PRELIMINARY_PAIRS = MIN_VALIDATION_PARTICIPANTS_PER_FOLD
PRELIMINARY_LABEL = "PRELIMINARY MODEL DEVELOPMENT RESULTS"
PREDICTION_WARNING = (
    "This prediction is generated from the currently available three-week "
    "research observations. It is intended for prototype evaluation and is "
    "not the final validated model."
)
LIMITATIONS = [
    "Only three weeks are currently available.",
    "Only two observed transitions are available.",
    "This preliminary experiment is not the final model evaluation.",
    (
        "The final model requires the planned 4–6 week longitudinal dataset "
        "and the existing readiness criteria."
    ),
    (
        "The results should not be interpreted as evidence of generalisable "
        "predictive performance."
    ),
    (
        "All training and evaluation participants overlap; this is a "
        "within-participant temporal experiment, not independent-subject "
        "validation."
    ),
    (
        "Candidate selection and the reported metrics use the same single "
        "held-out transition, so the comparison is exploratory and subject "
        "to selection optimism."
    ),
]


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def _dataset_version(dataset: pd.DataFrame) -> str:
    serialized = dataset.to_csv(
        index=False,
        float_format="%.12g",
        na_rep="<NA>",
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _beats_baseline(candidate: dict, baseline: dict) -> bool:
    metrics = ("mae", "rmse", "r2")
    if any(
        candidate.get(metric) is None or baseline.get(metric) is None
        for metric in metrics
    ):
        return False
    no_worse = (
        candidate["mae"] <= baseline["mae"]
        and candidate["rmse"] <= baseline["rmse"]
        and candidate["r2"] >= baseline["r2"]
    )
    strictly_better = any(
        candidate[metric] < baseline[metric] for metric in metrics
    )
    return no_worse and strictly_better


def _atomic_save_model(model, model_file: Path, metadata: dict) -> None:
    _ensure_preliminary_model_paths(model_file)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    metadata_file = model_file.parent / "model_metadata.json"
    model_temp = None
    metadata_temp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=model_file.parent,
            suffix=".joblib.tmp",
            delete=False,
        ) as stream:
            model_temp = Path(stream.name)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=model_file.parent,
            suffix=".json.tmp",
            delete=False,
        ) as stream:
            metadata_temp = Path(stream.name)
            json.dump(metadata, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        joblib.dump(model, model_temp)
        model_temp.replace(model_file)
        metadata_temp.replace(metadata_file)
    finally:
        for temporary_file in (model_temp, metadata_temp):
            if temporary_file is not None and temporary_file.exists():
                temporary_file.unlink()


def _ensure_preliminary_model_paths(model_file: Path) -> None:
    resolved_model_file = model_file.resolve()
    resolved_metadata_file = (
        model_file.parent / "model_metadata.json"
    ).resolve()
    if (
        resolved_model_file == MODEL_FILE.resolve()
        or resolved_metadata_file == MODEL_METADATA_FILE.resolve()
    ):
        raise ValueError(
            "Preliminary artifacts must not overwrite final production model "
            "or metadata files."
        )


def _markdown_report(report: dict) -> str:
    lines = [
        f"# {PRELIMINARY_LABEL}",
        "",
        "> Exploratory research/progress-presentation results only. This is not "
        "the final validated model.",
        "",
        "## Dataset and split",
        "",
        f"- Canonical student-week records: {report['dataset_size']}",
        f"- Available research weeks: {report['available_weeks']}",
        f"- Participants in paired dataset: {report['number_of_participants']}",
        (
            "- Week 01 → Week 02 transitions: "
            f"{report['week_01_to_02_transition_count']}"
        ),
        (
            "- Week 02 → Week 03 transitions: "
            f"{report['week_02_to_03_transition_count']}"
        ),
        f"- Total observed transitions: {report['number_of_student_week_pairs']}",
        f"- Training period: {report['training_period']}",
        f"- Evaluation period: {report['evaluation_period']}",
        f"- Target: `{report['target_name']}` — {report['target_definition']}",
        f"- Feature count: {len(report['feature_names'])}",
        "",
        "## Temporal candidate comparison",
        "",
        "| Model | Train pairs | Test pairs | MAE | RMSE | R² | Status |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for model in report["models"]:
        values = []
        for metric in ("mae", "rmse", "r2"):
            value = model.get(metric)
            values.append("n/a" if value is None else f"{value:.4f}")
        lines.append(
            f"| {model['model_name']} | "
            f"{model['number_of_training_pairs']} | "
            f"{model['number_of_validation_pairs']} | "
            f"{values[0]} | {values[1]} | {values[2]} | "
            f"{model['status']} |"
        )
    lines.extend(
        [
            "",
            f"- Baseline: **{report['baseline_name']}**",
            (
                "- Participant overlap between train and test: "
                f"{report['participant_overlap']['overlapping_participants']} "
                "of "
                f"{report['participant_overlap']['training_participants']} "
                "training and "
                f"{report['participant_overlap']['evaluation_participants']} "
                "evaluation participants."
            ),
            f"- Selected preliminary model: {report['selected_model'] or 'None'}",
            f"- Preliminary model saved: {str(report['model_saved']).lower()}",
            f"- Final production model available: {str(report['final_model_available']).lower()}",
            "",
            "## Feature set",
            "",
            *[f"- `{feature}`" for feature in report["feature_names"]],
            "",
            "## Interpretation and limitations",
            "",
            report["message"],
            "",
            *[f"- {limitation}" for limitation in report["limitations"]],
            "",
            (
                "No result here establishes accuracy, reliability, causality, "
                "production readiness, or generalisable predictive performance."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _empty_models(feature_names: list[str], reason: str) -> list[dict]:
    candidates = {BASELINE_NAME: None, **_candidate_estimators()}
    return [
        {
            "model_name": name,
            "training_configuration": _training_configuration(name),
            "mae": None,
            "rmse": None,
            "r2": None,
            "number_of_training_pairs": 0,
            "number_of_validation_pairs": 0,
            "status": "not_evaluated",
            "reason": reason,
        }
        for name in candidates
    ]


def run_preliminary_experiment(
    records: pd.DataFrame | None = None,
    *,
    model_file: Path = PRELIMINARY_MODEL_FILE,
    report_json: Path = PRELIMINARY_REPORT_JSON,
    report_markdown: Path = PRELIMINARY_REPORT_MARKDOWN,
) -> dict:
    """Run the fixed Week 01→02 / Week 02→03 experiment without altering data."""
    _ensure_preliminary_model_paths(model_file)
    if records is None:
        if not CANONICAL_DATA_FILE.is_file():
            raise FileNotFoundError(
                f"Canonical research dataset not found: {CANONICAL_DATA_FILE}"
            )
        records = pd.read_csv(CANONICAL_DATA_FILE)
    else:
        records = records.copy()

    validation = validate_dataset(records)
    if not validation["valid"]:
        raise ValueError(
            "Canonical research dataset failed validation: "
            + "; ".join(validation["errors"])
        )
    available_weeks = sorted(
        pd.to_numeric(records["study_week"], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    dataset, pair_report = _build_observed_week_pairs(records)
    dataset = dataset.loc[
        dataset["current_study_week"].isin(
            [PRELIMINARY_TRAIN_CURRENT_WEEK, PRELIMINARY_TEST_CURRENT_WEEK]
        )
    ].reset_index(drop=True)
    train = dataset.loc[
        dataset["current_study_week"].eq(PRELIMINARY_TRAIN_CURRENT_WEEK)
    ]
    evaluation = dataset.loc[
        dataset["current_study_week"].eq(PRELIMINARY_TEST_CURRENT_WEEK)
    ]
    feature_names = Component3FeaturePipeline().feature_names
    train_participants = int(train["participant_reference"].nunique())
    evaluation_participants = int(
        evaluation["participant_reference"].nunique()
    )
    overlapping_participants = int(
        len(
            set(train["participant_reference"])
            & set(evaluation["participant_reference"])
        )
    )
    preliminary_requirements_met = bool(
        available_weeks[:3] == [1, 2, 3]
        and len(train) >= MIN_PRELIMINARY_PAIRS
        and len(evaluation) >= MIN_PRELIMINARY_PAIRS
        and train_participants >= MIN_PRELIMINARY_PAIRS
        and evaluation_participants >= MIN_PRELIMINARY_PAIRS
    )

    report = {
        "title": PRELIMINARY_LABEL,
        "status": "not_evaluated",
        "message": "",
        "experiment_type": "preliminary_research_temporal_holdout",
        "dataset_size": int(len(records)),
        "number_of_participants": int(
            dataset["participant_reference"].nunique()
        ),
        "available_weeks": available_weeks,
        "week_01_to_02_transition_count": int(len(train)),
        "week_02_to_03_transition_count": int(len(evaluation)),
        "number_of_student_week_pairs": int(len(dataset)),
        "target_name": ML_TARGET_COLUMN,
        "target_definition": ML_TARGET_DEFINITION,
        "feature_names": feature_names,
        "training_period": "Week 01 → Week 02 (current week 1, target week 2)",
        "evaluation_period": "Week 02 → Week 03 (current week 2, target week 3)",
        "validation_method": (
            "Single fixed forward temporal holdout: train only on observed "
            "Week 01→02 pairs; evaluate only on observed Week 02→03 pairs. "
            "No random split and no Week 03 target."
        ),
        "participant_overlap": {
            "training_participants": train_participants,
            "evaluation_participants": evaluation_participants,
            "overlapping_participants": overlapping_participants,
            "independent_subject_validation": False,
        },
        "preliminary_requirements": {
            "minimum_pairs_per_period": MIN_PRELIMINARY_PAIRS,
            "minimum_participants_per_period": MIN_PRELIMINARY_PAIRS,
            "requirements_met": preliminary_requirements_met,
            "existing_final_temporal_fold_requirement": 3,
            "existing_final_week_requirement": MIN_COMPLETED_WEEKS_FOR_TRAINING,
        },
        "dataset_version": _dataset_version(dataset),
        "baseline_name": BASELINE_NAME,
        "baseline_performance": None,
        "models": _empty_models(
            feature_names,
            "The fixed preliminary training/evaluation requirements were not met.",
        ),
        "selected_model": None,
        "model_saved": False,
        "final_model_available": False,
        "important_features": [],
        "limitations": LIMITATIONS,
        "message": "",
    }

    if preliminary_requirements_met:
        estimators = {
            BASELINE_NAME: None,
            **_candidate_estimators(),
        }
        validation_results = evaluate_temporal_candidates(
            dataset,
            feature_names,
            estimators,
        )
        fold = next(
            (
                item
                for item in validation_results["folds"]
                if item["validation_current_week"]
                == PRELIMINARY_TEST_CURRENT_WEEK
            ),
            None,
        )
        if (
            fold is None
            or fold["training_pairs"] != len(train)
            or fold["validation_pairs"] != len(evaluation)
            or int(fold["latest_training_target_week"]) != 2
        ):
            raise ValueError(
                "The evaluator did not produce the required Week 01→02 "
                "training / Week 02→03 evaluation split."
            )
        report["validation"] = validation_results
        report["participant_overlap"] = {
            **report["participant_overlap"],
            "latest_training_target_week": fold["latest_training_target_week"],
        }
        baseline = validation_results["baseline_metrics"]
        report["baseline_performance"] = baseline
        models = []
        passing_candidates = []
        for name, result in validation_results["candidates"].items():
            if name != BASELINE_NAME and _beats_baseline(result, baseline):
                passing_candidates.append(name)
            models.append(
                {
                    "model_name": name,
                    "training_configuration": _training_configuration(name),
                    "mae": result["mae"],
                    "rmse": result["rmse"],
                    "r2": result["r2"],
                    "number_of_training_pairs": int(
                        result["folds"][0]["training_pairs"]
                    ) if result["folds"] else 0,
                    "number_of_validation_pairs": int(
                        result["validation_pairs"]
                    ),
                    "fold_count": int(result["fold_count"]),
                    "folds": result["folds"],
                    "status": (
                        "baseline"
                        if name == BASELINE_NAME
                        else (
                            "passed_preliminary_baseline_comparison"
                            if name in passing_candidates
                            else "not_selected"
                        )
                    ),
                    "reason": (
                        "Persistence reference; not a trained model."
                        if name == BASELINE_NAME
                        else (
                            "No worse than the persistence baseline on MAE, "
                            "RMSE, and R², with at least one strict improvement."
                            if name in passing_candidates
                            else (
                                "Did not improve or match the persistence "
                                "baseline on all three metrics."
                            )
                        )
                    ),
                }
            )
        report["models"] = models

        if passing_candidates:
            selected_name = min(
                passing_candidates,
                key=lambda name: (
                    validation_results["candidates"][name]["mae"],
                    validation_results["candidates"][name]["rmse"],
                    -validation_results["candidates"][name]["r2"],
                ),
            )
            estimator = clone(estimators[selected_name])
            train_x = train[feature_names].apply(pd.to_numeric, errors="coerce")
            train_y = pd.to_numeric(train[ML_TARGET_COLUMN], errors="coerce")
            estimator.fit(train_x, train_y)
            importance_result = permutation_importance(
                estimator,
                train_x,
                train_y,
                scoring="neg_mean_absolute_error",
                n_repeats=3,
                random_state=42,
            )
            important_features = sorted(
                (
                    {
                        "feature": feature,
                        "mean_mae_increase_when_permuted": float(mean),
                        "standard_deviation": float(std),
                    }
                    for feature, mean, std in zip(
                        feature_names,
                        importance_result.importances_mean,
                        importance_result.importances_std,
                    )
                ),
                key=lambda item: item[
                    "mean_mae_increase_when_permuted"
                ],
                reverse=True,
            )[:10]
            timestamp = datetime.now(timezone.utc).isoformat()
            selected_metrics = validation_results["candidates"][selected_name]
            metadata = {
                "experiment_label": PRELIMINARY_LABEL,
                "experiment_type": "preliminary_research_temporal_holdout",
                "model_version": (
                    f"component3-preliminary-{timestamp.replace(':', '').replace('-', '')}-"
                    f"{report['dataset_version'][:8]}"
                ),
                "model_type": selected_name,
                "target_name": ML_TARGET_COLUMN,
                "target_definition": ML_TARGET_DEFINITION,
                "feature_names": feature_names,
                "training_data_version": report["dataset_version"],
                "training_weeks": [1, 2],
                "evaluation_weeks": [2, 3],
                "validation_method": report["validation_method"],
                "evaluation_metrics": {
                    metric: selected_metrics[metric]
                    for metric in ("mae", "rmse", "r2")
                },
                "baseline_metrics": baseline,
                "training_pairs": int(len(train)),
                "evaluation_pairs": int(len(evaluation)),
                "participant_overlap": report["participant_overlap"],
                "training_timestamp": timestamp,
                "validation_status": "preliminary_only",
                "registered_as_final_model": False,
                "important_features": important_features,
                "prediction_warning": PREDICTION_WARNING,
                "training_configuration": _training_configuration(selected_name),
            }
            _atomic_save_model(estimator, model_file, metadata)
            report["selected_model"] = selected_name
            report["model_saved"] = True
            report["important_features"] = important_features

    if not preliminary_requirements_met:
        report["status"] = "insufficient_preliminary_evaluation_data"
        report["message"] = (
            "The preliminary temporal split did not meet its minimum pair and "
            "participant counts. No model was selected, saved, or exposed for prediction."
        )
    elif report["selected_model"] is None:
        report["status"] = "no_candidate_passed_baseline"
        report["message"] = (
            "The single forward temporal evaluation was computable, but no "
            "candidate improved on the persistence baseline across MAE, RMSE, "
            "and R². No preliminary model was saved or exposed for prediction."
        )
    else:
        report["status"] = "preliminary_model_available"
        report["message"] = (
            "A candidate passed the preliminary one-transition baseline "
            "comparison. This exploratory result is not the final model."
        )

    report["model_saved"] = bool(report["model_saved"])
    report["final_model_available"] = False
    _write_json(report_json, report)
    report_markdown.parent.mkdir(parents=True, exist_ok=True)
    report_markdown.write_text(
        _markdown_report(report),
        encoding="utf-8",
    )
    return report


def get_preliminary_model_status(
    *,
    model_file: Path = PRELIMINARY_MODEL_FILE,
    report_json: Path = PRELIMINARY_REPORT_JSON,
) -> dict:
    """Return preliminary availability without affecting production model status."""
    if not report_json.is_file():
        return {
            "preliminary_model_available": False,
            "status": "not_run",
            "message": (
                "The preliminary experiment has not been run; no preliminary "
                "prediction is available."
            ),
            "warning": PREDICTION_WARNING,
            "important_features": [],
        }
    try:
        report = json.loads(report_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {
            "preliminary_model_available": False,
            "status": "invalid_report",
            "message": (
                "The preliminary experiment report could not be read; "
                "preliminary prediction is unavailable."
            ),
            "warning": PREDICTION_WARNING,
            "important_features": [],
        }

    metadata_file = model_file.parent / "model_metadata.json"
    metadata = {}
    if metadata_file.is_file():
        try:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = {}
    available = bool(
        report.get("model_saved") is True
        and report.get("selected_model")
        and model_file.is_file()
        and metadata.get("experiment_label") == PRELIMINARY_LABEL
        and metadata.get("registered_as_final_model") is False
        and metadata.get("training_data_version")
        == report.get("dataset_version")
        and metadata.get("feature_names")
        == Component3FeaturePipeline().feature_names
    )
    return {
        "preliminary_model_available": available,
        "status": report.get("status", "invalid_report"),
        "message": report.get("message", "Preliminary status is unavailable."),
        "model_version": metadata.get("model_version") if available else None,
        "model_type": report.get("selected_model") if available else None,
        "evaluation_metrics": (
            metadata.get("evaluation_metrics") if available else None
        ),
        "baseline_performance": report.get("baseline_performance"),
        "important_features": (
            metadata.get("important_features", []) if available else []
        ),
        "training_pairs": report.get("week_01_to_02_transition_count", 0),
        "evaluation_pairs": report.get("week_02_to_03_transition_count", 0),
        "participant_overlap": report.get("participant_overlap", {}),
        "warning": PREDICTION_WARNING,
    }


if __name__ == "__main__":
    result = run_preliminary_experiment()
    print(PRELIMINARY_LABEL)
    print(result["message"])
    print(f"Report: {PRELIMINARY_REPORT_MARKDOWN}")
    print(f"JSON: {PRELIMINARY_REPORT_JSON}")
    if result["model_saved"]:
        print(f"Preliminary model: {PRELIMINARY_MODEL_FILE}")
