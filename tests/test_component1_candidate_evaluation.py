"""Exercise the reserved evaluator with software-only records and no fitting."""

from datetime import datetime, timedelta
import json
from pathlib import Path
from shutil import copyfile

import joblib
import pytest

from component1_streamlit_v4.scripts import evaluate_candidate as evaluator
from component1_streamlit_v4.scripts.cohort_provenance import (
    DIGEST_ALGORITHM,
    STUDY_ID_NORMALIZATION,
    cohort_key_id,
    file_sha256,
    study_id_digests,
)
from component1_streamlit_v4.scripts.evaluate_independent_cohort import (
    NUMERIC_UI_BOUNDS,
    SECTION_E_REFERENCE_KEYS,
)

KEY = bytes(range(32))


def _write_json(path: Path, data: dict | list) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def evaluation_files(tmp_path):
    input_path = tmp_path / "software_fixture_holdout.json"
    records = []
    for index, rating in enumerate((1, 3, 5), start=1):
        records.append({
            "study_id": f"EVAL-FIXTURE-{index}",
            "degree_field": "Computing_IT",
            "tools_used": ["ChatGPT"],
            "tasks_delegated": ["Explaining concepts"],
            **{name: low for name, (low, _) in NUMERIC_UI_BOUNDS.items()},
            **dict.fromkeys(SECTION_E_REFERENCE_KEYS, rating),
        })
    _write_json(input_path, records)
    roster_path = tmp_path / "reserved_ids.csv"
    ids = "\n".join(row["study_id"] for row in records)
    roster_path.write_text(f"study_id\n{ids}\n", encoding="utf-8")
    reservation_path = tmp_path / "reservation.json"
    reservation = evaluator.reserve_cohort(input_path, roster_path, KEY)
    _write_json(reservation_path, reservation)

    artifacts = {name: tmp_path / source.name for name, source in evaluator.V4_ARTIFACTS.items()}
    for name, source in evaluator.V4_ARTIFACTS.items():
        copyfile(source, artifacts[name])
    metadata = json.loads(artifacts["metadata"].read_text(encoding="utf-8"))
    metadata["pipeline_version"] = "evaluation_fixture"
    _write_json(artifacts["metadata"], metadata)

    reservation_time = datetime.fromisoformat(reservation["manifest_created_at_utc"])
    manifest_path = tmp_path / "development_manifest.json"
    manifest = {
        "manifest_version": 1,
        "training_started_at_utc": (reservation_time + timedelta(seconds=1)).isoformat(),
        "manifest_created_at_utc": (reservation_time + timedelta(seconds=2)).isoformat(),
        "reservation_manifest_sha256": file_sha256(reservation_path),
        "cohort_key_id": cohort_key_id(KEY),
        "digest_algorithm": DIGEST_ALGORITHM,
        "study_id_normalization": STUDY_ID_NORMALIZATION,
        "historically_examined_digests": study_id_digests(["HISTORY-FIXTURE-1"], KEY),
        "development_digests": study_id_digests(["HISTORY-FIXTURE-1", "DEV-FIXTURE-1"], KEY),
        "historical_development_count": 1,
        "new_development_count": 1,
        "candidate_artifact_sha256": {name: file_sha256(path) for name, path in artifacts.items()},
        "candidate_version": metadata["pipeline_version"],
    }
    _write_json(manifest_path, manifest)
    return input_path, KEY, reservation_path, manifest_path, artifacts


def test_scoring_uses_same_cohort_and_reports_calibration_and_shap(evaluation_files):
    report = evaluator.evaluate_candidate(*evaluation_files)
    candidate, baseline = report["candidate"], report["baseline_v4"]
    assert report["n_evaluated"] == 3
    assert report["class_order"] == ["Low", "Medium", "High"]
    assert candidate["version"] == "evaluation_fixture"
    assert candidate["common_reference_classification"] == baseline["common_reference_classification"]
    assert candidate["common_reference_probabilities"] == baseline["common_reference_probabilities"]
    assert candidate["continuous_metrics"] == baseline["continuous_metrics"]
    assert candidate["linear_shap"]["rows_verified"] == 3
    assert candidate["linear_shap"]["max_additivity_error"] < 1e-8
    assert "EVAL-FIXTURE" not in json.dumps(report, allow_nan=False)


def test_reserved_payload_matches_flask_prediction(evaluation_files, client):
    input_path, *_ = evaluation_files
    cohort = evaluator._load_cohort(input_path.read_bytes(), input_path.suffix)
    baseline = evaluator._load_model(evaluator.V4_ARTIFACTS)
    payloads, _ = evaluator._browser_inputs(cohort, baseline.feature_names)
    for payload in payloads:
        assert len(payload) == 20 and "study_id" not in payload
        response = client.post("/api/component1/predict", json={"user_inputs": payload, "top_factors_count": 5})
        assert response.status_code == 200
        assert response.get_json() == baseline.predict(payload, top_factors_count=5)


def test_probabilities_are_reported_only_against_their_own_cutoffs(evaluation_files):
    _, _, _, manifest_path, artifacts = evaluation_files
    model = joblib.load(artifacts["thresholded_ridge"])
    model.update(cut1=1.9, cut2=3.5)
    joblib.dump(model, artifacts["thresholded_ridge"])
    metadata = json.loads(artifacts["metadata"].read_text(encoding="utf-8"))
    metadata["tertile_thresholds"].update(low="<= 1.9", medium="1.9 < score <= 3.500")
    _write_json(artifacts["metadata"], metadata)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["candidate_artifact_sha256"] = {name: file_sha256(path) for name, path in artifacts.items()}
    _write_json(manifest_path, manifest)

    report = evaluator.evaluate_candidate(*evaluation_files)
    assert report["common_reference_cutoffs"] == [2.667, 3.5]
    candidate, baseline = report["candidate"], report["baseline_v4"]
    assert candidate["common_reference_classification"] == baseline["common_reference_classification"]
    assert candidate["operational_classification_against_common_reference"]["confusion_matrix"] != (
        baseline["operational_classification_against_common_reference"]["confusion_matrix"]
    )
    assert candidate["common_reference_probabilities"] is None
    assert candidate["native_reference"]["probabilities"]["roc_auc_ovr_macro"] is not None


def test_shared_cutoff_comparison_uses_unrounded_scores(evaluation_files):
    input_path, *_ = evaluation_files
    cohort = evaluator._load_cohort(input_path.read_bytes(), input_path.suffix)
    baseline = evaluator._load_model(evaluator.V4_ARTIFACTS)
    payloads, references = evaluator._browser_inputs(cohort, baseline.feature_names)
    transformed, _ = baseline.transform_inputs(payloads[0], [])
    raw_score = float(baseline.model.predict(transformed)[0])
    rounded_score = baseline.predict(payloads[0])["raw_regression_score"]
    cutoff = (raw_score + rounded_score) / 2
    assert raw_score < cutoff < rounded_score

    model_report = evaluator._score_model(
        baseline, payloads, references.mean(axis=1).to_numpy(), (cutoff, 3.5),
    )
    assert model_report["common_reference_classification"]["confusion_matrix"] == [[1, 0, 0]] * 3


@pytest.mark.parametrize("cohort_role", ["historically_examined_digests", "development_digests"])
def test_overlap_guard_blocks_before_loading_model(evaluation_files, monkeypatch, cohort_role):
    _, _, _, manifest_path, _ = evaluation_files
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[cohort_role].extend(study_id_digests([" eval-fixture-1 "], KEY))
    if cohort_role == "development_digests":
        manifest["new_development_count"] += 1
    _write_json(manifest_path, manifest)
    monkeypatch.setattr(evaluator, "_load_model", lambda _: pytest.fail("Loaded a model before verifying overlap"))
    with pytest.raises(ValueError, match="Reserved cohort overlaps"):
        evaluator.evaluate_candidate(*evaluation_files)


def test_evaluator_rejects_cohort_modified_after_reservation(evaluation_files):
    input_path, *_ = evaluation_files
    input_path.write_text(input_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed since the reservation"):
        evaluator.evaluate_candidate(*evaluation_files)


def test_evaluator_rejects_reservation_replaced_during_handoff(evaluation_files):
    _, _, reservation_path, *_ = evaluation_files
    reservation_path.write_text(reservation_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="did not use the supplied reservation"):
        evaluator.evaluate_candidate(*evaluation_files)


def test_evaluator_rejects_different_hmac_key(evaluation_files):
    input_path, _, *remaining = evaluation_files
    with pytest.raises(ValueError, match="same cohort key"):
        evaluator.evaluate_candidate(input_path, b"a different private key for the fixture", *remaining)


def test_reservation_must_predate_training_start(evaluation_files):
    _, _, reservation_path, manifest_path, _ = evaluation_files
    reservation = json.loads(reservation_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["training_started_at_utc"] = reservation["manifest_created_at_utc"]
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="predate candidate training"):
        evaluator.evaluate_candidate(*evaluation_files)


def test_evaluator_rejects_misbound_artifacts(evaluation_files):
    *_, artifacts = evaluation_files
    artifacts["metadata"].write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="candidate artifacts do not match"):
        evaluator.evaluate_candidate(*evaluation_files)


def test_evaluator_requires_complete_browser_payload(evaluation_files):
    input_path, _, reservation_path, manifest_path, _ = evaluation_files
    records = json.loads(input_path.read_text(encoding="utf-8"))
    records[0]["tools_used"] = []
    _write_json(input_path, records)
    reservation = json.loads(reservation_path.read_text(encoding="utf-8"))
    reservation["cohort_sha256"] = file_sha256(input_path)
    _write_json(reservation_path, reservation)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["reservation_manifest_sha256"] = file_sha256(reservation_path)
    _write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="multiselect inputs require unique selections"):
        evaluator.evaluate_candidate(*evaluation_files)


@pytest.mark.parametrize("command", ["reserve", "evaluate"])
@pytest.mark.parametrize("invalid_output", ["existing", "no_parent", "repository"])
def test_cli_preflights_output_before_reading_inputs(tmp_path, monkeypatch, capsys, command, invalid_output):
    output = tmp_path / "existing.json"
    output.write_text("existing", encoding="utf-8")
    if invalid_output == "no_parent":
        output = tmp_path / "missing" / "report.json"
    elif invalid_output == "repository":
        output = evaluator.REPO_ROOT / "private_evaluation_test_report.json"
    monkeypatch.setattr(evaluator, "read_cohort_key", lambda _: pytest.fail("Read an input before output preflight"))

    args = [command, "--input", "ignored.csv", "--cohort-key-file", "ignored.key"]
    if command == "reserve":
        args += ["--reserved-roster", "ignored.csv", "--out-manifest", str(output), "--confirm-untouched"]
    else:
        args += [
            "--reservation-manifest", "ignored.json", "--development-manifest", "ignored.json",
            "--candidate-model", "ignored.joblib", "--candidate-continuous-model", "ignored.joblib",
            "--candidate-metadata", "ignored.json", "--out-json", str(output),
        ]
    with pytest.raises(SystemExit) as error:
        evaluator.main(args)
    assert error.value.code == 1
    assert "evaluation" in capsys.readouterr().err
