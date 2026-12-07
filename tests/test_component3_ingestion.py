import json
from pathlib import Path

import pandas as pd
import pytest

from app.services.longitudinal import prepare_dataset
from app.services.longitudinal.data_quality import validate_dataset
from app.services.longitudinal.ml.dataset_builder import available_real_weeks
from app.services.longitudinal.schema_normalization import (
    SchemaNormalizationError,
    normalize_week_export,
)


def test_normalization_detects_aliases_week_and_removes_source_identifiers(
    monkeypatch,
    tmp_path,
):
    source = pd.DataFrame(
        [
            {
                "Email": "research@example.invalid",
                "Name": "Not retained",
                "ID": "raw-123",
                "Completion time": "2026-01-01",
                "Do you agree to participate in this research study?": "Yes, I agree",
                "Anonymous participant code": " p 0007 ",
                "AI-assisted study hours": 2.5,
                "Hours studied independently without GenAI assistance this week": 5,
                "Main learning activity": "Concept learning",
                "Academic prompt count": 4,
                "Primary prompt purpose": "Concept explanation",
                "Prompt usage change": "Increased slightly",
                "Prompt change reason": "Increased workload",
            }
        ]
    )
    monkeypatch.setattr(prepare_dataset.pd, "read_excel", lambda _path: source)

    frame, quality = normalize_week_export(
        tmp_path / "Week_03_REAL.xlsx",
    )

    assert frame.loc[0, "participant_reference"] == "P0007"
    assert frame.loc[0, "study_week"] == 3
    assert frame.loc[0, "ai_study_hours"] == 2.5
    assert frame.loc[0, "prompt_change"] == "Increased slightly"
    assert "Email" not in frame.columns
    assert "Name" not in frame.columns
    assert "ID" not in frame.columns
    assert "Completion time" not in frame.columns
    assert "follow_up_prompt_behaviour" in quality["missing_fields"]
    assert quality["valid_records"] == 1


def test_missing_optional_fields_remain_missing_and_are_reported(
    monkeypatch,
    tmp_path,
):
    source = pd.DataFrame(
        [
            {
                prepare_dataset.CONSENT_COLUMN: "Yes, I agree",
                "Participant code": "p10",
                "AI-assisted study hours": 1,
                "Independent study hours": 2,
                "Main learning activity": "Concept learning",
                "Academic prompt count": 0,
                "Primary prompt purpose": "No prompts this week",
            }
        ]
    )
    monkeypatch.setattr(prepare_dataset.pd, "read_excel", lambda _path: source)

    frame, quality = normalize_week_export(
        tmp_path / "Week_01_REAL.xlsx",
    )

    assert pd.isna(frame.loc[0, "ai_sessions"])
    assert pd.isna(frame.loc[0, "study_methods"])
    assert quality["missing_value_counts"]["ai_sessions"] == 1
    assert "ai_sessions" in quality["missing_fields"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("AI-assisted study hours", -1),
        ("Independent study hours", 169),
        ("Academic prompt count", 2001),
        ("Academic prompt count", 2.5),
        ("Prompt detail rating", 6),
        ("Main learning activity", "Unmapped activity"),
    ],
)
def test_invalid_values_exclude_records_and_are_reported(
    monkeypatch,
    tmp_path,
    field,
    value,
):
    row = {
        prepare_dataset.CONSENT_COLUMN: "Yes, I agree",
        "Participant code": "P11",
        "AI-assisted study hours": 1,
        "Independent study hours": 2,
        "Main learning activity": "Concept learning",
        "Academic prompt count": 2,
        "Primary prompt purpose": "Concept explanation",
    }
    row[field] = value
    source = pd.DataFrame([row])
    monkeypatch.setattr(prepare_dataset.pd, "read_excel", lambda _path: source)

    frame, quality = normalize_week_export(
        tmp_path / "Week_01_REAL.xlsx",
    )

    assert frame.empty
    assert quality["invalid_records"] == 1
    assert quality["invalid_record_reasons"][0]["reasons"]


def test_duplicate_normalized_participant_week_keeps_first_source_row(
    monkeypatch,
    tmp_path,
):
    base = {
        prepare_dataset.CONSENT_COLUMN: "Yes, I agree",
        "Participant code": "P12",
        "AI-assisted study hours": 1,
        "Independent study hours": 2,
        "Main learning activity": "Concept learning",
        "Academic prompt count": 2,
        "Primary prompt purpose": "Concept explanation",
    }
    duplicate = {**base, "Participant code": " p12 ", "AI-assisted study hours": 9}
    monkeypatch.setattr(
        prepare_dataset.pd,
        "read_excel",
        lambda _path: pd.DataFrame([base, duplicate]),
    )

    frame, quality = normalize_week_export(
        tmp_path / "Week_01_REAL.xlsx",
    )

    assert len(frame) == 1
    assert frame.loc[0, "ai_study_hours"] == 1
    assert quality["duplicate_records"] == 1
    assert quality["conflicting_duplicate_groups"] == 1
    assert quality["duplicate_conflicting_fields"] == ["ai_study_hours"]


def test_week_filename_mismatch_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        prepare_dataset.pd,
        "read_excel",
        lambda _path: pd.DataFrame(),
    )

    with pytest.raises(SchemaNormalizationError, match="identifies Week 2"):
        normalize_week_export(tmp_path / "Week_02_REAL.xlsx", week_number=1)


def test_build_dataset_writes_quality_report_and_preserves_original_files(
    monkeypatch,
    tmp_path,
):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    report_dir = tmp_path / "reports" / "component3"
    raw_dir.mkdir()
    processed_dir.mkdir()
    week_one_path = raw_dir / "Week_01_REAL.xlsx"
    week_two_path = raw_dir / "Week_02_REAL.xlsx"
    week_one_path.write_bytes(b"week-one-source")
    week_two_path.write_bytes(b"week-two-source")
    week_one = pd.DataFrame(
        [
            {
                prepare_dataset.CONSENT_COLUMN: "Yes, I agree",
                "Participant code": "P20",
                "AI-assisted study hours": 1,
                "Independent study hours": 2,
                "Main learning activity": "Concept learning",
                "Academic prompt count": 2,
                "Primary prompt purpose": "Concept explanation",
            }
        ]
    )
    week_two = pd.DataFrame(
        [
            {
                "Participant code": "P20",
                "AI-assisted study hours": 3,
                "Independent study hours": 1,
                "Main learning activity": "Assignment",
                "Academic prompt count": 4,
                "Primary prompt purpose": "Assignment support",
            }
        ]
    )
    exports = {
        week_one_path.name: week_one,
        week_two_path.name: week_two,
    }
    monkeypatch.setattr(prepare_dataset, "RAW_DIR", raw_dir)
    monkeypatch.setattr(prepare_dataset, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(
        prepare_dataset,
        "_workbook_provenance",
        lambda _path: {
            "worksheet_names": ["Sheet1"],
            "creator_metadata_present": False,
            "created_timestamp_present": False,
            "modified_timestamp_present": False,
        },
    )
    monkeypatch.setattr(
        prepare_dataset,
        "COVERAGE_REPORT_FILE",
        report_dir / "coverage_report.json",
    )
    monkeypatch.setattr(
        prepare_dataset,
        "TRAJECTORY_REPORT_FILE",
        report_dir / "participant_trajectory_report.csv",
    )
    monkeypatch.setattr(
        prepare_dataset,
        "QUALITY_REPORT_FILE",
        report_dir / "data_quality_report.json",
    )
    monkeypatch.setattr(
        prepare_dataset.pd,
        "read_excel",
        lambda path: exports[Path(path).name].copy(),
    )

    result = prepare_dataset.build_dataset()
    report = json.loads(
        (report_dir / "data_quality_report.json").read_text(encoding="utf-8")
    )
    coverage = json.loads(
        (report_dir / "coverage_report.json").read_text(encoding="utf-8")
    )
    trajectories = pd.read_csv(
        report_dir / "participant_trajectory_report.csv"
    )

    assert result["study_week"].tolist() == [1, 2]
    assert report["raw_records"] == 2
    assert report["valid_records"] == 2
    assert report["participants"] == 1
    assert report["repeated_participants"] == 1
    assert report["available_weeks"] == [1, 2]
    assert report["records_per_week"]["Week 1"]["valid_records"] == 1
    assert report["source_files"][0]["worksheet_names"] == ["Sheet1"]
    assert report["privacy_checks"]["participant_reference_preserved"] is True
    assert coverage["total_student_week_records"] == 2
    assert coverage["weekly_coverage"]["Week 2"]["student_week_records"] == 1
    assert trajectories["weeks_observed"].tolist() == ["1;2"]
    assert trajectories["complete_six_week_trajectory"].tolist() == [False]
    assert week_one_path.read_bytes() == b"week-one-source"
    assert week_two_path.read_bytes() == b"week-two-source"


def test_available_real_weeks_discovers_only_present_real_exports(tmp_path):
    for filename in (
        "Week_01_REAL.xlsx",
        "Week_02_REAL.xlsx",
        "Week_04_REAL.xlsx",
        "Week_06_REAL.xlsx",
        "Week_03_SYNTHETIC.xlsx",
        "Week_07_REAL.xlsx",
    ):
        (tmp_path / filename).touch()

    assert available_real_weeks(tmp_path) == [1, 2, 4, 6]


def test_build_dataset_ingests_future_weeks_with_variable_schemas(
    monkeypatch,
    tmp_path,
):
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    report_dir = tmp_path / "reports" / "component3"
    raw_dir.mkdir()
    processed_dir.mkdir()
    exports = {}
    for week in range(1, 7):
        source_path = raw_dir / f"Week_{week:02d}_REAL.xlsx"
        source_path.write_bytes(f"original-week-{week}".encode("ascii"))
        row = {
            "Participant code": (
                " p 0042 " if week == 1 else "p0042"
            ),
            "Email": "not-retained@example.invalid",
            "Name": "Not retained",
            "Response ID": f"raw-{week}",
        }
        if week == 1:
            row[prepare_dataset.CONSENT_COLUMN] = "Yes, I agree"
            row.update(
                {
                    "AI-assisted study hours": week,
                    "Independent study hours": 10 - week,
                    "Main learning activity": "Concept learning",
                    "Academic prompt count": week,
                    "Primary prompt purpose": "Concept explanation",
                }
            )
        elif week % 2:
            row.update(
                {
                    "Hours studied with AI assistance this week": week,
                    (
                        "Hours studied independently without GenAI assistance "
                        "this week"
                    ): 10 - week,
                    "Main academic activity this week": "Concept learning",
                    "Academic GenAI prompt count this week": week,
                    "Main purpose of academic GenAI prompts this week": (
                        "Concept explanation"
                    ),
                }
            )
        else:
            row.update(
                {
                    "GenAI-assisted study hours": week,
                    "Independent study hours": 10 - week,
                    "Main learning activity": "Concept learning",
                    "Academic prompt count": week,
                    "Primary prompt purpose": "Concept explanation",
                }
            )
        exports[source_path.name] = pd.DataFrame([row])

    monkeypatch.setattr(prepare_dataset, "RAW_DIR", raw_dir)
    monkeypatch.setattr(prepare_dataset, "PROCESSED_DIR", processed_dir)
    monkeypatch.setattr(
        prepare_dataset,
        "_workbook_provenance",
        lambda _path: {
            "worksheet_names": ["Sheet1"],
            "creator_metadata_present": False,
            "created_timestamp_present": False,
            "modified_timestamp_present": False,
        },
    )
    monkeypatch.setattr(
        prepare_dataset,
        "QUALITY_REPORT_FILE",
        report_dir / "data_quality_report.json",
    )
    monkeypatch.setattr(
        prepare_dataset,
        "COVERAGE_REPORT_FILE",
        report_dir / "coverage_report.json",
    )
    monkeypatch.setattr(
        prepare_dataset,
        "TRAJECTORY_REPORT_FILE",
        report_dir / "participant_trajectory_report.csv",
    )
    monkeypatch.setattr(
        prepare_dataset.pd,
        "read_excel",
        lambda path: exports[Path(path).name].copy(),
    )

    result = prepare_dataset.build_dataset()
    report = json.loads(
        (report_dir / "data_quality_report.json").read_text(encoding="utf-8")
    )

    assert result["study_week"].tolist() == [1, 2, 3, 4, 5, 6]
    assert result["participant_reference"].tolist() == ["P0042"] * 6
    assert result["ai_study_hours"].tolist() == [1, 2, 3, 4, 5, 6]
    assert report["available_weeks"] == [1, 2, 3, 4, 5, 6]
    assert report["repeated_participants"] == 1
    assert not {"Email", "Name", "Response ID"}.intersection(result.columns)
    for week in range(1, 7):
        assert (
            raw_dir / f"Week_{week:02d}_REAL.xlsx"
        ).read_bytes() == f"original-week-{week}".encode("ascii")


def test_canonical_validator_checks_categories_ranges_and_uniqueness():
    dataset = pd.DataFrame(
        [
            {
                "participant_reference": "BAD!",
                "study_week": 7,
                "ai_study_hours": -1,
                "independent_study_hours": 3,
                "prompt_count": 1.5,
                "prompt_detail": 8,
                "learning_activity": "Not an activity",
            },
            {
                "participant_reference": "BAD!",
                "study_week": 7,
                "ai_study_hours": 1,
                "independent_study_hours": 3,
                "prompt_count": 1,
                "prompt_detail": 2,
                "learning_activity": "Concept learning",
            },
        ]
    )

    result = validate_dataset(dataset)

    assert result["valid"] is False
    assert result["duplicate_records"] == 2
    assert len(result["errors"]) >= 5
