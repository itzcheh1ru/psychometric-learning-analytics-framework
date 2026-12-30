"""Reserve a private holdout and compare staged Component 1 artifacts with V4.

The reservation must be made before training. Only the evaluator opens the
reserved records, and it uses the same 20 inputs and inference service as the
Flask assessment. Section E supplies the reference construct separately.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.services.cognitive_offloading.integration_service import (  # noqa: E402
    CHAMPION_MODEL_FILE,
    CONTINUOUS_REG_FILE,
    METADATA_FILE,
    Component1IntegrationServiceV4,
)
from component1_streamlit_v4.scripts.cohort_provenance import (  # noqa: E402
    DIGEST_ALGORITHM,
    STUDY_ID_NORMALIZATION,
    cohort_key_id,
    file_sha256,
    parse_manifest_digests,
    read_cohort_key,
    read_cohort_roster,
    study_id_digests,
)
from component1_streamlit_v4.scripts.evaluate_independent_cohort import (  # noqa: E402
    CLASS_NAMES,
    SECTION_E_REFERENCE_KEYS,
    TARGET_MAP,
    UI_PREDICTOR_KEYS,
    assign_reference_risk,
    compute_cronbach_alpha,
    parse_multi_value,
    validate_cohort_schema,
)

V4_ARTIFACTS = {
    "thresholded_ridge": CHAMPION_MODEL_FILE,
    "continuous_regressor": CONTINUOUS_REG_FILE,
    "metadata": METADATA_FILE,
}
CLASS_IDS = list(range(len(CLASS_NAMES)))
MULTI_SELECT_KEYS = {"tools_used", "tasks_delegated"}
TOP_FACTORS = 5


def _artifact_hashes(artifacts: dict[str, Path]) -> dict[str, str]:
    return {name: file_sha256(path) for name, path in artifacts.items()}


def _load_model(artifacts: dict[str, Path]) -> Component1IntegrationServiceV4:
    return Component1IntegrationServiceV4.from_paths(
        model_file=artifacts["thresholded_ridge"],
        continuous_file=artifacts["continuous_regressor"],
        meta_file=artifacts["metadata"],
        data_file=None,
    )


def reserve_cohort(input_path: Path, roster_path: Path, key: bytes) -> dict:
    """Fingerprint the reserved cohort bytes without parsing participant records."""
    if input_path.suffix.lower() not in {".csv", ".json"}:
        raise ValueError("The reserved cohort must be a CSV or JSON file.")
    return {
        "manifest_version": 1,
        "cohort_type": "reserved_final_evaluation",
        "untouched_cohort_confirmed": True,
        "cohort_key_id": cohort_key_id(key),
        "digest_algorithm": DIGEST_ALGORITHM,
        "study_id_normalization": STUDY_ID_NORMALIZATION,
        "reserved_participant_digests": sorted(read_cohort_roster(roster_path, key)),
        "cohort_sha256": file_sha256(input_path),
        "baseline_artifact_sha256": _artifact_hashes(V4_ARTIFACTS),
        "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def _unique_json_keys(pairs: list[tuple[str, object]]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("JSON contains duplicate fields.")
    return values


def _parse_manifest(contents: bytes) -> dict:
    try:
        value = json.loads(contents.decode("utf-8"), object_pairs_hook=_unique_json_keys)
    except (UnicodeError, ValueError):
        raise ValueError("A provenance manifest is invalid JSON.") from None
    if not isinstance(value, dict) or value.get("manifest_version") != 1:
        raise ValueError("Unsupported provenance manifest version.")
    return value


def _manifest_time(manifest: dict, field: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(manifest[field])
    except (KeyError, TypeError, ValueError):
        raise ValueError("Provenance manifests require a UTC creation time.") from None
    if timestamp.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Provenance manifest creation times must be in UTC.")
    return timestamp


def _verify_provenance(
    cohort_bytes: bytes,
    key: bytes,
    reservation: dict,
    reservation_hash: str,
    development: dict,
    candidate_artifacts: dict[str, Path],
) -> tuple[set[str], dict[str, str]]:
    if reservation.get("cohort_type") != "reserved_final_evaluation" or (
        reservation.get("untouched_cohort_confirmed") is not True
    ):
        raise ValueError("The evaluation cohort requires a confirmed holdout reservation.")
    key_id = cohort_key_id(key)
    if reservation.get("cohort_key_id") != key_id or development.get("cohort_key_id") != key_id:
        raise ValueError("The reservation, development manifest, and key must use the same cohort key.")
    reserved_at = _manifest_time(reservation, "manifest_created_at_utc")
    started_at = _manifest_time(development, "training_started_at_utc")
    finished_at = _manifest_time(development, "manifest_created_at_utc")
    if not (reserved_at < started_at <= finished_at):
        raise ValueError("The evaluation reservation must predate candidate training.")
    if hashlib.sha256(cohort_bytes).hexdigest() != reservation.get("cohort_sha256"):
        raise ValueError("The evaluation file has changed since the reservation was created.")
    if reservation.get("baseline_artifact_sha256") != _artifact_hashes(V4_ARTIFACTS):
        raise ValueError("The current V4 artifacts do not match the reserved baseline.")
    for manifest in (reservation, development):
        if manifest.get("digest_algorithm") != DIGEST_ALGORITHM or (
            manifest.get("study_id_normalization") != STUDY_ID_NORMALIZATION
        ):
            raise ValueError("A manifest uses an unsupported cohort digest format.")
    if development.get("reservation_manifest_sha256") != reservation_hash:
        raise ValueError("Candidate development did not use the supplied reservation manifest.")

    historical = parse_manifest_digests(development, "historically_examined_digests")
    trained = parse_manifest_digests(development, "development_digests")
    historical_count = len(historical & trained)
    if development.get("historical_development_count") != historical_count or (
        development.get("new_development_count") != len(trained) - historical_count
    ):
        raise ValueError("The development manifest cohort counts do not reconcile.")

    candidate_hashes = _artifact_hashes(candidate_artifacts)
    if development.get("candidate_artifact_sha256") != candidate_hashes:
        raise ValueError("The candidate artifacts do not match the development manifest.")
    return historical | trained, candidate_hashes


def _load_cohort(cohort_bytes: bytes, suffix: str) -> pd.DataFrame:
    try:
        text = cohort_bytes.decode("utf-8-sig")
        if suffix == ".csv":
            rows = csv.reader(io.StringIO(text, newline=""), strict=True)
            header = next(rows)
            records = [row for row in rows if row]
            if len(set(header)) != len(header) or any(len(row) != len(header) for row in records):
                raise ValueError("Inconsistent reserved cohort CSV columns.")
            return pd.DataFrame(records, columns=header)
        if suffix == ".json":
            records = json.loads(text, object_pairs_hook=_unique_json_keys)
            if isinstance(records, dict) and set(records) == {"records"}:
                records = records["records"]
            if isinstance(records, list) and all(isinstance(row, dict) for row in records):
                return pd.DataFrame(records)
    except (UnicodeError, ValueError, csv.Error, StopIteration):
        pass
    raise ValueError("The reserved cohort must be a well-formed UTF-8 CSV or JSON file with unique fields.")


def _browser_inputs(cohort: pd.DataFrame, feature_names: list[str]) -> tuple[list[dict], pd.DataFrame]:
    try:
        missing_ref, warnings = validate_cohort_schema(cohort, feature_names)
    except (ValueError, TypeError, AssertionError):
        raise ValueError("Reserved records must match the 27-column assessment schema and valid response encodings.") from None
    if missing_ref or warnings:
        raise ValueError("Reserved records require all 20 assessment responses and all six Section E items.")

    payloads = []
    for _, row in cohort[UI_PREDICTOR_KEYS].iterrows():
        payload = {}
        for field, value in row.items():
            if field in MULTI_SELECT_KEYS:
                selections = parse_multi_value(value)
                if not selections or len(selections) != len(set(selections)):
                    raise ValueError("Both assessment multiselect inputs require unique selections.")
                payload[field] = selections
            elif field == "degree_field":
                payload[field] = value.strip()
            else:
                if isinstance(value, (bool, np.bool_)):
                    raise ValueError("Reserved ordinal responses must use integer assessment choices.")
                payload[field] = int(float(value))
        payloads.append(payload)
    return payloads, cohort[SECTION_E_REFERENCE_KEYS].apply(pd.to_numeric)


def _classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=CLASS_IDS, zero_division=0,
    )
    per_class = {
        name: {"precision": float(p), "recall": float(r) if n else None, "f1": float(f), "support": int(n)}
        for name, p, r, f, n in zip(CLASS_NAMES, precision, recall, f1, support, strict=True)
    }
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=CLASS_IDS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels, predictions, labels=CLASS_IDS, average="weighted", zero_division=0)),
        "high_risk_recall": per_class["High"]["recall"],
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(labels, predictions, labels=CLASS_IDS).tolist(),
    }


def _probability_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    # The API rounds each probability to four decimals.
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    outcomes = np.eye(len(CLASS_IDS))[labels]
    bin_boundaries = np.linspace(0.0, 1.0, 11)
    per_class = {}
    for index, name in enumerate(CLASS_NAMES):
        target = outcomes[:, index]
        scores = probabilities[:, index]
        bins = np.searchsorted(bin_boundaries[1:-1], scores, side="right")
        reliability = []
        for bin_id in np.unique(bins):
            mask = bins == bin_id
            reliability.append({
                "lower_bound": float(bin_boundaries[bin_id]),
                "upper_bound": float(bin_boundaries[bin_id + 1]),
                "n": int(mask.sum()),
                "mean_probability": float(scores[mask].mean()),
                "observed_frequency": float(target[mask].mean()),
            })
        per_class[name] = {
            "roc_auc_ovr": float(roc_auc_score(target, scores)) if len(set(target)) == 2 else None,
            "brier_score": float(np.mean((scores - target) ** 2)),
            "reliability_bins": reliability,
        }
    auc_scores = [metrics["roc_auc_ovr"] for metrics in per_class.values()]
    return {
        "roc_auc_ovr_macro": float(np.mean(auc_scores)) if all(x is not None for x in auc_scores) else None,
        "log_loss": float(log_loss(labels, probabilities, labels=CLASS_IDS)),
        "multiclass_brier_score": float(np.mean(np.sum((probabilities - outcomes) ** 2, axis=1))),
        "per_class": per_class,
    }


def _verify_shap(
    predictor: Component1IntegrationServiceV4, payload: dict, result: dict,
) -> tuple[float, float]:
    if predictor.coefficients is None:
        raise ValueError("The loaded model does not provide Ridge coefficients for LinearSHAP.")
    features, _ = predictor.transform_inputs(payload, [])
    coefficients = np.asarray(predictor.coefficients, dtype=float).ravel()
    means = np.asarray([predictor.background_means[name] for name in predictor.feature_names], dtype=float)
    values = features.iloc[0].to_numpy(dtype=float)
    contributions = coefficients * (values - means)
    base = float(np.asarray(predictor.intercept).item() + means @ coefficients)
    prediction = float(predictor.model.predict(features)[0])
    error = abs(base + float(contributions.sum()) - prediction)
    if not np.isclose(error, 0.0, atol=1e-8) or not np.isclose(
        prediction, result["raw_regression_score"], rtol=0.0, atol=0.0005 + 1e-12,
    ):
        raise ValueError("The LinearSHAP baseline and contributions do not reconstruct the model score.")

    top_indices = np.argsort(np.abs(contributions))[::-1][:TOP_FACTORS]
    factors = result.get("top_contributing_factors", [])
    if len(factors) != len(top_indices):
        raise ValueError("The model response omitted expected LinearSHAP factors.")
    for index, factor in zip(top_indices, factors, strict=True):
        value = float(contributions[index])
        if (
            factor["feature_name"] != predictor.feature_names[index]
            or factor["student_value"] != round(float(values[index]), 2)
            or factor["linear_shap_contribution"] != round(value, 4)
            or factor["effect"] != ("increases predicted risk" if value > 0 else "mitigates predicted risk")
            or not factor["plain_explanation"]
        ):
            raise ValueError("A returned top LinearSHAP factor disagrees with the model explanation.")
    return prediction, error


def _risk_labels(scores: np.ndarray, cutoffs: tuple[float, float]) -> np.ndarray:
    return np.array([TARGET_MAP[assign_reference_risk(score, *cutoffs)] for score in scores])


def _score_model(
    predictor: Component1IntegrationServiceV4,
    payloads: list[dict],
    reference_scores: np.ndarray,
    common_cutoffs: tuple[float, float],
) -> dict:
    tiers, raw_scores, displayed_scores, probabilities, shap_errors = [], [], [], [], []
    for payload in payloads:
        result = predictor.predict(payload, top_factors_count=TOP_FACTORS)
        if result.get("status") != "success":
            raise ValueError("Component 1 inference failed on a reserved assessment.")
        tiers.append(TARGET_MAP[result["predicted_category"]])
        displayed_scores.append(float(result["continuous_risk_score"]))
        probabilities.append([result["probabilities"][name.lower()] for name in CLASS_NAMES])
        raw_score, shap_error = _verify_shap(predictor, payload, result)
        raw_scores.append(raw_score)
        shap_errors.append(shap_error)

    raw_scores = np.asarray(raw_scores)
    displayed_scores = np.asarray(displayed_scores)
    probabilities = np.asarray(probabilities)
    if not (
        np.isfinite(raw_scores).all()
        and np.isfinite(displayed_scores).all()
        and np.isfinite(probabilities).all()
        and ((0.0 <= probabilities) & (probabilities <= 1.0)).all()
        and np.allclose(probabilities.sum(axis=1), 1.0, atol=0.0002, rtol=0.0)
    ):
        raise ValueError("The model returned an invalid score or probability distribution.")

    operational_predictions = np.asarray(tiers)
    native_cutoffs = (predictor.cut1, predictor.cut2)
    common_labels = _risk_labels(reference_scores, common_cutoffs)
    native_labels = _risk_labels(reference_scores, native_cutoffs)
    calibrated = _probability_metrics(native_labels, probabilities)
    common_predictions = _risk_labels(raw_scores, common_cutoffs)
    same_thresholds = native_cutoffs == common_cutoffs
    return {
        "version": predictor.metadata["pipeline_version"],
        "model_cutoffs": list(native_cutoffs),
        "common_reference_classification": _classification_metrics(common_labels, common_predictions),
        "operational_classification_against_common_reference": _classification_metrics(
            common_labels, operational_predictions,
        ),
        "common_reference_probabilities": calibrated if same_thresholds else None,
        "native_reference": None if same_thresholds else {
            "classification": _classification_metrics(native_labels, operational_predictions),
            "probabilities": calibrated,
        },
        "continuous_metrics": {
            "raw_rmse": float(np.sqrt(np.mean((raw_scores - reference_scores) ** 2))),
            "raw_mae": float(np.mean(np.abs(raw_scores - reference_scores))),
            "raw_r2": float(r2_score(reference_scores, raw_scores)) if np.ptp(reference_scores) > 0 else None,
            "displayed_rmse": float(np.sqrt(np.mean((displayed_scores - reference_scores) ** 2))),
            "displayed_mae": float(np.mean(np.abs(displayed_scores - reference_scores))),
        },
        "linear_shap": {"rows_verified": len(shap_errors), "max_additivity_error": max(shap_errors)},
    }


def evaluate_candidate(
    input_path: Path,
    key: bytes,
    reservation_path: Path,
    development_manifest_path: Path,
    candidate_artifacts: dict[str, Path],
) -> dict:
    """Return an aggregate comparison of trusted candidate and V4 artifacts."""
    reservation_bytes = reservation_path.read_bytes()
    reservation = _parse_manifest(reservation_bytes)
    development = _parse_manifest(development_manifest_path.read_bytes())
    cohort_bytes = input_path.read_bytes()
    excluded, candidate_hashes = _verify_provenance(
        cohort_bytes, key, reservation, hashlib.sha256(reservation_bytes).hexdigest(), development, candidate_artifacts,
    )
    cohort = _load_cohort(cohort_bytes, input_path.suffix.lower())
    if "study_id" not in cohort or cohort.empty:
        raise ValueError("The reserved cohort must include records with stable study_id values.")
    reserved = set(study_id_digests(cohort["study_id"], key))
    if reserved & excluded:
        raise ValueError("Reserved cohort overlaps with historically examined or development participants.")
    if reserved != parse_manifest_digests(reservation, "reserved_participant_digests"):
        raise ValueError("Reserved records do not match the approved participant roster.")

    baseline = _load_model(V4_ARTIFACTS)
    candidate = _load_model(candidate_artifacts)
    if candidate.metadata.get("pipeline_version") != development.get("candidate_version"):
        raise ValueError("The candidate version does not match the development manifest.")
    if any(model.target_mapping != TARGET_MAP for model in (baseline, candidate)) or (
        candidate.feature_names != baseline.feature_names
    ):
        raise ValueError("The candidate must preserve the active 68-feature and risk-tier schema.")

    payloads, references = _browser_inputs(cohort, baseline.feature_names)
    scores = references.mean(axis=1).to_numpy(dtype=float)
    common_cutoffs = baseline.cut1, baseline.cut2
    return {
        "cohort_type": "reserved_final_evaluation",
        "n_evaluated": len(payloads),
        "reference_scale_cronbach_alpha": compute_cronbach_alpha(references),
        "class_order": CLASS_NAMES,
        "common_reference_cutoffs": list(common_cutoffs),
        "reservation_manifest_sha256": development["reservation_manifest_sha256"],
        "candidate_artifact_sha256": candidate_hashes,
        "baseline_artifact_sha256": reservation["baseline_artifact_sha256"],
        "baseline_v4": _score_model(baseline, payloads, scores, common_cutoffs),
        "candidate": _score_model(candidate, payloads, scores, common_cutoffs),
    }


def _private_output_path(path: Path) -> Path:
    resolved = path.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise ValueError("Write evaluation reports and provenance manifests outside the repository.")
    if path.is_symlink() or resolved.exists():
        raise ValueError("The evaluation output path must be a new file.")
    if not resolved.parent.is_dir():
        raise ValueError("The evaluation output parent must be an existing directory.")
    return resolved


def _write_private_json(path: Path, value: dict) -> None:
    contents = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", opener=lambda name, flags: os.open(name, flags, 0o600)) as handle:
        handle.write(contents)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    reserve = commands.add_parser("reserve", help="Seal the approved holdout before training.")
    evaluate = commands.add_parser("evaluate", help="Compare isolated, trusted candidate and V4 artifacts.")
    for command in (reserve, evaluate):
        command.add_argument("--input", required=True, type=Path, help="Private reserved cohort CSV or JSON.")
        command.add_argument("--cohort-key-file", required=True, type=Path)
    reserve.add_argument("--out-manifest", required=True, type=Path)
    reserve.add_argument("--reserved-roster", required=True, type=Path, help="Private CSV with only a study_id column.")
    reserve.add_argument(
        "--confirm-untouched", required=True, action="store_true",
        help="Confirm consent, stable pseudonyms, and that the cohort has been kept out of development.",
    )
    evaluate.add_argument("--reservation-manifest", required=True, type=Path)
    evaluate.add_argument("--development-manifest", required=True, type=Path)
    evaluate.add_argument("--candidate-model", required=True, type=Path, help="Trusted staged Ridge joblib.")
    evaluate.add_argument("--candidate-continuous-model", required=True, type=Path, help="Trusted staged continuous joblib.")
    evaluate.add_argument("--candidate-metadata", required=True, type=Path)
    evaluate.add_argument("--out-json", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        output = _private_output_path(args.out_manifest if args.command == "reserve" else args.out_json)
        key = read_cohort_key(args.cohort_key_file)
        if args.command == "reserve":
            _write_private_json(output, reserve_cohort(args.input, args.reserved_roster, key))
        else:
            report = evaluate_candidate(args.input, key, args.reservation_manifest, args.development_manifest, {
                "thresholded_ridge": args.candidate_model,
                "continuous_regressor": args.candidate_continuous_model,
                "metadata": args.candidate_metadata,
            })
            _write_private_json(output, report)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
