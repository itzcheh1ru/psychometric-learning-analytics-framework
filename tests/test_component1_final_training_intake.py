"""Regression tests for future intake and membership safeguards using software fixtures."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest
from openpyxl import Workbook

from component1_streamlit_v4.scripts import run_final_training_pipeline as training
from component1_streamlit_v4.scripts.cohort_provenance import (
    DIGEST_ALGORITHM, STUDY_ID_NORMALIZATION, cohort_key_id, file_sha256, study_id_digests,
)
from component1_streamlit_v4.scripts.final_training_intake import (
    ID_AND_CONSENT, MULTISELECT, ORDINAL_ENCODINGS, SECTION_E_ITEMS, load_development_data,
)


FIXTURE_KEY = b"software fixture key only; never use for participant data"
METADATA_PATH = Path(__file__).resolve().parents[1] / "models" / "pipeline_metadata_v4.json"


@pytest.fixture
def metadata():
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@pytest.fixture
def forms_fixture(metadata):
    canonical = [
        *ID_AND_CONSENT, "submission_id", "degree_field", *ORDINAL_ENCODINGS, *SECTION_E_ITEMS,
        *MULTISELECT, *(key for key in metadata["feature_names"] if key.startswith("Q")),
    ]
    columns = {field: f"Fixture header {field}" for field in canonical}
    columns.update({field: field for field in canonical if field.startswith("Q")})
    schema = {
        "sheet": "Forms Fixture", "columns": columns, "ignored_headers": ["Ignored fixture field"],
        "degree_aliases": {"Fixture degree": "Business_Economics"},
    }
    row = dict.fromkeys(columns, 3)
    row.update({
        "study_id": "fixture-forms-001", "consent": "I agree to participate", "submission_id": "FX01",
        "degree_field": "Fixture degree", "age_group": "21–23", "Q1_direct_use_freq": None, "Q2_verify_info": None,
        "ai_tools_used": "ChatGPT;Perplexity AI", "ai_purposes": "Understanding concepts",
        "tasks_delegated_types": "Explaining concepts",
    })
    return schema, row


def _write_forms_fixture(tmp_path, schema, rows, header_replacement=None):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = schema["sheet"]
    # The matcher must use exact headers even when the exported column order changes.
    columns = list(reversed(schema["columns"]))
    headers = [schema["columns"][column] for column in columns] + schema["ignored_headers"]
    if header_replacement:
        headers[0] = header_replacement
    sheet.append(headers)
    for row in rows:
        sheet.append([row.get(column) for column in columns] + [None])
    workbook_path = tmp_path / "software_test_fixture.xlsx"
    workbook.save(workbook_path)
    workbook.close()
    schema_path = tmp_path / "reviewed_software_schema_fixture.json"
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    return workbook_path, schema_path


def test_forms_uses_reviewed_headers_and_preserves_missing_predictors(tmp_path, metadata, forms_fixture):
    schema, row = forms_fixture
    refused = {"consent": "I do not agree to participate", "submission_id": "FX02"}
    path, mapping = _write_forms_fixture(tmp_path, schema, [row, refused])
    features, scores, digests, audit = load_development_data(path, metadata["feature_names"], FIXTURE_KEY, mapping)
    assert scores.tolist() == [3.0]
    assert digests == set(study_id_digests([row["study_id"]], FIXTURE_KEY))
    assert audit["n_non_consenting_removed"] == 1
    assert pd.isna(features.iloc[0]["Q1_direct_use_freq"])
    assert pd.isna(features.iloc[0]["composite_verification"])
    assert features.iloc[0]["age_group"] == 2
    assert features.iloc[0]["faculty_Business_Economics"] == 1
    assert features.iloc[0]["count_tools_used"] == 2
    assert features.iloc[0]["tool_perplexity"] == 1


@pytest.mark.parametrize(("change", "error"), [
    ("unverified_schema", "reviewed Forms schema"),
    ("missing_header", "headers differ"),
    ("duplicate_header", "Duplicate dataset headers"),
    ("swapped_question", "question number disagrees"),
    ("invalid_rating", "Invalid response encoding"),
    ("missing_reference", "Missing required value"),
    ("duplicate_submission", "duplicate Forms submission_id"),
    ("missing_consent", "consent response"),
])
def test_forms_rejects_unverified_or_invalid_inputs(tmp_path, metadata, forms_fixture, change, error):
    schema, row = forms_fixture
    headers = list(schema["columns"].values())
    header_replacement = None
    rows = [row]
    if change == "missing_header":
        header_replacement = "Renamed Forms field"
    elif change == "duplicate_header":
        header_replacement = headers[0].upper()
    elif change == "swapped_question":
        schema["columns"]["Q18_ai_efficiency"] = "Q88 Different question"
    elif change == "invalid_rating":
        row["Q10_rely_memory"] = 6
    elif change == "missing_reference":
        row["Q11_avoid_mental_effort"] = None
    elif change == "duplicate_submission":
        rows.append({**row, "study_id": "fixture-forms-002"})
    elif change == "missing_consent":
        row["consent"] = None
    path, mapping = _write_forms_fixture(tmp_path, schema, rows, header_replacement)
    with pytest.raises(ValueError, match=error):
        load_development_data(
            path, metadata["feature_names"], FIXTURE_KEY,
            forms_schema=None if change == "unverified_schema" else mapping,
        )


def test_normalized_duplicate_ids_rejected_with_different_responses(tmp_path, metadata):
    row = {**metadata["reference_medians"], "co_score": 3, "consent": "I agree to participate"}
    path = tmp_path / "duplicate_csv_fixture.csv"
    pd.DataFrame([
        {**row, "study_id": "fixture-duplicate-001"},
        {**row, "study_id": " FIXTURE-DUPLICATE-001 ", "co_score": 4},
    ]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Duplicate participant study_id"):
        load_development_data(path, metadata["feature_names"], FIXTURE_KEY)


def test_reserved_member_rejected_before_feature_preprocessing(tmp_path, metadata, monkeypatch):
    row = {
        **metadata["reference_medians"], "co_score": 3, "consent": "I agree to participate",
        "study_id": "fixture-reserved-001", "Q1_direct_use_freq": "invalid_fixture_value",
    }
    csv_path = tmp_path / "development_input_fixture.csv"
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    key_path = tmp_path / "software_test_key.txt"
    key_path.write_bytes(FIXTURE_KEY)
    history = tmp_path / "historical_roster_fixture.csv"
    history.write_text("study_id\nfixture-previously-examined-001\n", encoding="utf-8")
    reservation = tmp_path / "reservation_fixture.json"
    reservation.write_text(json.dumps({
        "manifest_version": 1, "cohort_type": "reserved_final_evaluation", "untouched_cohort_confirmed": True,
        "manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
        "cohort_key_id": cohort_key_id(FIXTURE_KEY), "digest_algorithm": DIGEST_ALGORITHM,
        "study_id_normalization": STUDY_ID_NORMALIZATION,
        "reserved_participant_digests": study_id_digests([row["study_id"]], FIXTURE_KEY),
        "cohort_sha256": "a" * 64,
        "baseline_artifact_sha256": {name: file_sha256(path) for name, path in training.BASELINE_PATHS.items()},
    }), encoding="utf-8")
    monkeypatch.setattr(training, "_fit_from_development", lambda *args: pytest.fail("Unexpected model fit"))
    output = tmp_path / "candidate_fixture"
    with pytest.raises(ValueError, match="restricted historical or reserved cohort"):
        training.run_final_training_workflow(
            csv_path, output, historical_roster=history, cohort_key_file=key_path,
            reservation_manifest=reservation,
        )
    assert not output.exists()
