"""Stage a Component 1 model using approved development cohorts only.

This runner accepts a blinded reservation manifest before fitting. The reserved
responses stay with their independent custodian. Assign each participant the
same pseudonymous study_id across the historical roster, development records,
and reserved evaluation cohort. Keep inputs, the shared HMAC key, and the
candidate directory private and out of Git.

Prepared CSV files must contain study_id, consent, the 68 V4 feature names, and
co_score. Prepare the features without fitting transforms or filling missing
values across cohorts. Training leaves partially observed Forms composites
missing and imputes them within the development partition. Evaluate the separate
production 20-input feature mapping through the candidate evaluator. For .xlsx,
use a reviewed JSON schema with `columns`
(canonical field name to exact Forms header, with `submission_id` mapped to the
Forms response ID), `ignored_headers` (explicit
unused export headers), and, optionally, `sheet`, `degree_aliases` and
`extra_multiselect_choices`. Unnumbered headers require the researcher's
verification against the questionnaire. Use the candidate evaluation script
only after the model and analysis decisions have been frozen.
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, log_loss, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.cognitive_offloading.integration_service import Component1IntegrationServiceV4  # noqa: E402
from component1_streamlit_v4.scripts.cohort_provenance import (  # noqa: E402
    DIGEST_ALGORITHM, STUDY_ID_NORMALIZATION, cohort_key_id, file_sha256, parse_manifest_digests,
    read_cohort_key, read_cohort_roster,
)
from component1_streamlit_v4.scripts.final_training_intake import load_development_data  # noqa: E402

DEFAULT_CUTOFFS = (2.667, 3.500)
TARGET_MAPPING = {"Low": 0, "Medium": 1, "High": 2}
CLASSES = list(TARGET_MAPPING.values())
RIDGE_ALPHAS = (10.0, 30.0, 60.0, 100.0)
BASELINE_PATHS = {
    "thresholded_ridge": REPO_ROOT / "models" / "thresholded_ridge_v4.joblib",
    "continuous_regressor": REPO_ROOT / "models" / "continuous_regressor_v4.joblib",
    "metadata": REPO_ROOT / "models" / "pipeline_metadata_v4.json",
}
SELECTION_CRITERION = (
    "Highest mean macro-F1 among deployable Ridge models, then highest High-Risk recall, "
    "then lowest log loss, then lowest alpha. All comparisons use unrounded fold means."
)


def _cutoffs(scores, mode):
    if mode == "preserve-v4":
        return DEFAULT_CUTOFFS
    if mode != "training-tertiles":
        raise ValueError("Use preserve-v4 or training-tertiles for thresholds_mode.")
    low, high = np.quantile(scores, [1.0 / 3.0, 2.0 / 3.0]).round(3)
    if not 1.0 < low < high < 5.0:
        raise ValueError("Development tertiles do not yield distinct cutoffs inside the 1–5 score scale.")
    return float(low), float(high)


def _classes(scores, cutoffs):
    low, high = cutoffs
    return np.where(scores <= low, 0, np.where(scores <= high, 1, 2)).astype(int)


def _fit_ridge(features, scores, alpha):
    regressor = Ridge(alpha=alpha).fit(features, scores)
    residual_std = float(np.std(scores - regressor.predict(features)))
    return regressor, residual_std if residual_std > 1e-6 else 0.585


def _ridge_probabilities(scores, sigma, cutoffs):
    low, high = cutoffs
    cumulative_low = norm.cdf(low, loc=scores, scale=sigma)
    cumulative_high = norm.cdf(high, loc=scores, scale=sigma)
    return np.column_stack((cumulative_low, cumulative_high - cumulative_low, 1 - cumulative_high))


def _benchmark(folds, random_state):
    comparators = {
        "Baseline (Majority)": lambda: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression (L2)": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=1000, random_state=random_state)
        ),
        "SVM (RBF Kernel)": lambda: make_pipeline(
            StandardScaler(), SVC(C=1.0, kernel="rbf", probability=True, random_state=random_state)
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=3, random_state=random_state
        ),
        "Extra Trees": lambda: ExtraTreesClassifier(
            n_estimators=150, max_depth=6, min_samples_leaf=2, random_state=random_state
        ),
        "HistGradientBoosting": lambda: HistGradientBoostingClassifier(
            max_iter=80, max_depth=3, learning_rate=0.03, random_state=random_state
        ),
    }
    candidate_rows = []
    choices = [(f"Thresholded Ridge (alpha={alpha:g})", alpha) for alpha in RIDGE_ALPHAS]
    choices.extend((name, None) for name in comparators)
    for name, alpha in choices:
        fold_metrics = []
        for train, validation, scores, train_labels, validation_labels, cuts in folds:
            if alpha is None:
                model = comparators[name]().fit(train, train_labels)
                predicted = model.predict(validation)
                probabilities = model.predict_proba(validation)
            else:
                model, sigma = _fit_ridge(train, scores, alpha)
                predicted_scores = model.predict(validation)
                predicted = _classes(predicted_scores, cuts)
                probabilities = _ridge_probabilities(predicted_scores, sigma, cuts)
            _, medium_recall, high_recall = recall_score(
                validation_labels, predicted, labels=CLASSES, average=None, zero_division=0
            )
            fold_metrics.append((
                accuracy_score(validation_labels, predicted),
                f1_score(validation_labels, predicted, labels=CLASSES, average="macro", zero_division=0),
                medium_recall,
                high_recall,
                log_loss(validation_labels, probabilities, labels=CLASSES),
            ))
        accuracy, macro_f1, medium_recall, high_recall, loss = np.mean(fold_metrics, axis=0)
        candidate_rows.append({
            "model": name, "eligible_for_export": alpha is not None, "alpha": alpha,
            "cv_accuracy_mean": float(accuracy), "cv_macro_f1_mean": float(macro_f1),
            "cv_medium_recall_mean": float(medium_recall), "cv_high_recall_mean": float(high_recall),
            "cv_log_loss_mean": float(loss),
        })
    return candidate_rows


def _training_medians(features):
    medians = features.median()
    missing = list(medians[medians.isna()].index)
    if missing:
        raise ValueError(f"A training partition has no observed values for: {', '.join(missing)}.")
    return medians


def _fit_from_development(features, scores, thresholds_mode, random_state):
    # V4 categories stratify development records only. Any proposed new cutoff
    # is derived independently within each CV fold and applied to its validation targets.
    stratification = _classes(scores, DEFAULT_CUTOFFS)
    n_splits = min(5, int(np.bincount(stratification, minlength=3).min()))
    if n_splits < 2:
        raise ValueError("Repeated stratified CV requires at least two development records in each Version 4 risk class.")
    splitter = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=5, random_state=random_state)
    folds = []
    for train_indices, validation_indices in splitter.split(features, stratification):
        train = features.iloc[train_indices]
        medians = _training_medians(train)
        train_scores = scores[train_indices]
        cuts = _cutoffs(train_scores, thresholds_mode)
        train_labels = _classes(train_scores, cuts)
        if len(set(train_labels)) != len(CLASSES):
            raise ValueError("A CV training fold lacks one or more risk classes under its own cutoffs.")
        folds.append((
            train.fillna(medians), features.iloc[validation_indices].fillna(medians),
            train_scores, train_labels, _classes(scores[validation_indices], cuts), cuts,
        ))

    benchmark = _benchmark(folds, random_state)
    winner = min(
        (row for row in benchmark if row["eligible_for_export"]),
        key=lambda row: (-row["cv_macro_f1_mean"], -row["cv_high_recall_mean"],
                         row["cv_log_loss_mean"], row["alpha"]),
    )
    medians = _training_medians(features)
    regressor, sigma = _fit_ridge(features.fillna(medians), scores, winner["alpha"])
    return regressor, sigma, medians, winner, benchmark, n_splits


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _read_reservation(path, cohort_key, training_started):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or (
        manifest.get("manifest_version") != 1
        or manifest.get("cohort_type") != "reserved_final_evaluation"
        or manifest.get("untouched_cohort_confirmed") is not True
        or manifest.get("digest_algorithm") != DIGEST_ALGORITHM
        or manifest.get("study_id_normalization") != STUDY_ID_NORMALIZATION
        or manifest.get("cohort_key_id") != cohort_key_id(cohort_key)
    ):
        raise ValueError("Use a confirmed blinded final evaluation reservation made with the same cohort key.")
    cohort_sha256 = manifest.get("cohort_sha256")
    if not isinstance(cohort_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", cohort_sha256):
        raise ValueError("Evaluation reservation must bind the private cohort file by SHA-256.")
    try:
        reserved_at = datetime.fromisoformat(manifest["manifest_created_at_utc"])
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("Final evaluation reservation requires a valid timestamp with timezone.") from exc
    if reserved_at.tzinfo is None or reserved_at >= training_started:
        raise ValueError("The reserved evaluation cohort must be registered before training starts.")
    baseline = {name: file_sha256(artifact) for name, artifact in BASELINE_PATHS.items()}
    if manifest.get("baseline_artifact_sha256") != baseline:
        raise ValueError("Reservation must bind the tracked preliminary Version 4 baseline artifacts.")
    return parse_manifest_digests(manifest, "reserved_participant_digests"), hashlib.sha256(raw).hexdigest()


def _stage_artifacts(output_dir, version_tag, regressor, sigma, cutoffs, metadata, manifest, summary):
    names = {
        "thresholded_ridge": f"thresholded_ridge_{version_tag}.joblib",
        "continuous_regressor": f"continuous_regressor_{version_tag}.joblib",
        "metadata": f"pipeline_metadata_{version_tag}.json",
        "development_manifest": f"development_manifest_{version_tag}.json",
        "summary_report": f"training_summary_{version_tag}.json",
    }
    low, high = cutoffs
    with TemporaryDirectory(prefix=".component1-candidate-", dir=output_dir.parent) as scratch:
        scratch_dir = Path(scratch)
        paths = {name: scratch_dir / filename for name, filename in names.items()}
        joblib.dump({
            "model_type": metadata["champion_model"], "estimator": regressor,
            "alpha": regressor.alpha, "cut1": low, "cut2": high, "residual_std": sigma,
            "feature_names": metadata["feature_names"], "target_mapping": TARGET_MAPPING,
            "version_tag": version_tag,
        }, paths["thresholded_ridge"])
        joblib.dump(regressor, paths["continuous_regressor"])
        _write_json(paths["metadata"], metadata)
        Component1IntegrationServiceV4.from_paths(
            model_file=paths["thresholded_ridge"], meta_file=paths["metadata"],
            continuous_file=paths["continuous_regressor"], data_file=None,
        )
        manifest["candidate_artifact_sha256"] = {
            name: file_sha256(paths[name]) for name in ("thresholded_ridge", "continuous_regressor", "metadata")
        }
        _write_json(paths["development_manifest"], manifest)
        summary["generated_artifacts"] = {name: str(output_dir / filename) for name, filename in names.items()}
        _write_json(paths["summary_report"], summary)
        if output_dir.exists():
            raise FileExistsError("Candidate output directory already exists. Choose a new directory.")
        scratch_dir.rename(output_dir)
    return summary


def run_final_training_workflow(
    input_path: Path, output_dir: Path, *, historical_roster: Path, cohort_key_file: Path,
    reservation_manifest: Path,
    historical_development: Path | None = None, forms_schema: Path | None = None,
    historical_forms_schema: Path | None = None, version_tag: str = "final_candidate",
    random_state: int = 42, thresholds_mode: str = "preserve-v4", min_samples: int = 30,
):
    """Stage a compatible candidate without reading or fitting on a reserved cohort."""
    training_started = datetime.now(timezone.utc)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", version_tag) or version_tag.lower() in {
        "v4", "v4_performance_experiments",
    }:
        raise ValueError("Use a distinct candidate version tag containing only letters, numbers, dots, underscores or hyphens.")
    output_dir = output_dir.resolve()
    if output_dir.is_relative_to(REPO_ROOT):
        raise ValueError("Stage candidate artifacts and their private manifest outside the repository.")
    if output_dir.exists():
        raise FileExistsError("Candidate output directory already exists. Choose a new directory.")
    if not output_dir.parent.is_dir():
        raise ValueError("Candidate output directory must have an existing parent folder.")
    if historical_development is None and historical_forms_schema is not None:
        raise ValueError("Historical Forms schema requires a historical development workbook.")
    if thresholds_mode not in {"preserve-v4", "training-tertiles"}:
        raise ValueError("Use preserve-v4 or training-tertiles for thresholds_mode.")

    v4_metadata = json.loads(BASELINE_PATHS["metadata"].read_text(encoding="utf-8"))
    feature_order = v4_metadata["feature_names"]
    key = read_cohort_key(cohort_key_file)
    prior_ids = read_cohort_roster(historical_roster, key)
    reserved_ids, reservation_sha256 = _read_reservation(reservation_manifest, key, training_started)
    if reserved_ids & prior_ids:
        raise ValueError("Reserved evaluation membership overlaps with the historical roster.")
    features, target, new_ids, new_audit = load_development_data(
        input_path, feature_order, key, forms_schema, forbidden_ids=prior_ids | reserved_ids,
    )

    historical_ids = set()
    historical_audit = None
    if historical_development is not None:
        prior_features, prior_target, historical_ids, historical_audit = load_development_data(
            historical_development, feature_order, key, historical_forms_schema, required_roster=prior_ids,
        )
        features = pd.concat([prior_features, features], ignore_index=True)
        target = pd.concat([prior_target, target], ignore_index=True)
    if len(features) < min_samples:
        raise ValueError(f"Development data contains {len(features)} valid records, below min_samples={min_samples}.")

    scores = target.to_numpy()
    cutoffs = _cutoffs(scores, thresholds_mode)
    regressor, sigma, medians, winner, benchmark, n_splits = _fit_from_development(
        features, scores, thresholds_mode, random_state
    )
    low, high = cutoffs
    fitted_reference_means = features.fillna(medians).mean()
    metadata = {
        "project": v4_metadata["project"], "pipeline_version": version_tag,
        "data_collection_status": "candidate_staged", "is_preliminary": True,
        "n_samples_total": len(features), "n_samples_train": len(features), "n_features": len(feature_order),
        "champion_model": "Calibrated Thresholded Ridge Regressor (Ordinal)",
        "selection_protocol": f"Development-only {n_splits}x5 Repeated Stratified CV",
        "selection_criterion": SELECTION_CRITERION, "selected_ridge_alpha": regressor.alpha,
        "training_cv_accuracy_mean": winner["cv_accuracy_mean"],
        "training_cv_macro_f1_mean": winner["cv_macro_f1_mean"],
        "training_cv_medium_recall": winner["cv_medium_recall_mean"],
        "training_cv_high_recall": winner["cv_high_recall_mean"],
        "training_cv_log_loss": winner["cv_log_loss_mean"],
        "residual_std": sigma, "feature_names": feature_order, "target_mapping": TARGET_MAPPING,
        "tertile_thresholds": {"low": f"<= {low}", "medium": f"{low} < score <= {high}", "high": f"> {high}"},
        "reference_medians": medians.to_dict(), "reference_means": fitted_reference_means.to_dict(),
    }
    manifest = {
        "manifest_version": 1, "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_started_at_utc": training_started.isoformat(),
        "candidate_version": version_tag, "digest_algorithm": DIGEST_ALGORITHM,
        "study_id_normalization": STUDY_ID_NORMALIZATION, "cohort_key_id": cohort_key_id(key),
        "historically_examined_digests": sorted(prior_ids),
        "development_digests": sorted(new_ids | historical_ids),
        "historical_development_count": len(historical_ids), "new_development_count": len(new_ids),
        "reservation_manifest_sha256": reservation_sha256,
    }
    summary = {
        "preprocessing_audit": {"new_development": new_audit, "historical_development": historical_audit},
        "thresholds": {"cut1": low, "cut2": high, "mode": thresholds_mode},
        "development_record_count": len(features), "evaluation_status": "reserved_evaluation_pending",
        "selection_criterion": SELECTION_CRITERION, "selected_candidate": winner,
        "train_only_cv_benchmark": benchmark,
    }
    return _stage_artifacts(output_dir, version_tag, regressor, sigma, cutoffs, metadata, manifest, summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", dest="input_path", type=Path, required=True, help="New development records (.csv or .xlsx).")
    parser.add_argument("--historical-roster", type=Path, required=True,
                        help="Private one-column study_id CSV for all previously examined respondents.")
    parser.add_argument("--historical-development", type=Path, help="Historical development records (.csv or .xlsx).")
    parser.add_argument("--cohort-key-file", type=Path, required=True, help="Private key file with 32 or more random bytes.")
    parser.add_argument("--reservation-manifest", type=Path, required=True,
                        help="Pre-registered, blinded final evaluation membership and artifact bindings.")
    parser.add_argument("--forms-schema", type=Path, help="Reviewed Forms schema for the new .xlsx input.")
    parser.add_argument("--historical-forms-schema", type=Path, help="Reviewed schema for a historical .xlsx input.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New private directory outside the repository.")
    parser.add_argument("--version-tag", default="final_candidate")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--thresholds-mode", choices=("preserve-v4", "training-tertiles"), default="preserve-v4",
                        help="Preserve V4 cutoffs or use supervisor-approved development-only tertiles.")
    args = parser.parse_args(argv)
    try:
        summary = run_final_training_workflow(**vars(args))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Training preparation failed: {exc}\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
