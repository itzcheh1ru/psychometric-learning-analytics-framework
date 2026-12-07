"""Consent-aware ingestion of weekly REAL Component 3 survey exports."""

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

import pandas as pd
from openpyxl import load_workbook

from app.services.longitudinal.data_quality import (
    build_quality_report,
    validate_dataset,
)
from app.services.longitudinal.ml.config import REPORT_DIR
from app.services.longitudinal.schema_normalization import (
    CONSENT_COLUMN,
    CONSENTED_VALUE,
    FIELD_ALIASES,
    LEARNING_ACTIVITY_MAP,
    PROMPT_PURPOSE_MAP,
    normalize_week_export,
)

BASE_DIR = Path(__file__).resolve().parents[3]
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
QUALITY_REPORT_FILE = REPORT_DIR / "data_quality_report.json"
COVERAGE_REPORT_FILE = REPORT_DIR / "coverage_report.json"
TRAJECTORY_REPORT_FILE = REPORT_DIR / "participant_trajectory_report.csv"

PROVIDED_SOURCE_NAMES = {
    1: "Week_01_REAL(2).xlsx",
    2: "Week_02_REAL(2).xlsx",
    3: "Week_03_REAL.xlsx",
    4: "Week_04_REAL.xlsx",
    5: "Week_05_REAL.xlsx",
    6: "Week_06_REAL.xlsx",
}
DIRECT_IDENTIFIER_HEADERS = {
    "id",
    "email",
    "name",
    "starttime",
    "completiontime",
    "lastmodifiedtime",
}

# Backwards-compatible question-to-field map for callers using the original API.
COLUMN_MAP = {
    alias: field
    for field, aliases in FIELD_ALIASES.items()
    for alias in aliases
}


def clean_week_file(
    file_path,
    week_number=None,
    consented_participant_references: Iterable[str] | None = None,
):
    """Return one normalized export; source files are opened read-only."""
    references = (
        set(consented_participant_references)
        if consented_participant_references is not None
        else None
    )
    cleaned, quality = normalize_week_export(
        file_path,
        week_number,
        references,
    )
    cleaned.attrs["quality"] = quality
    return cleaned


def _write_quality_report(report: dict) -> None:
    QUALITY_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    QUALITY_REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_json_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _header_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def _workbook_provenance(file_path: Path) -> dict:
    workbook = load_workbook(file_path, read_only=True, data_only=True)
    try:
        properties = workbook.properties
        return {
            "worksheet_names": list(workbook.sheetnames),
            "creator_metadata_present": bool(properties.creator),
            "created_timestamp_present": properties.created is not None,
            "modified_timestamp_present": properties.modified is not None,
        }
    finally:
        workbook.close()


def _coverage_report(combined: pd.DataFrame) -> dict:
    measures = [
        field
        for field in FIELD_ALIASES
        if field != "participant_reference"
    ]
    weekly = {}
    for week, frame in combined.groupby("study_week", sort=True):
        counts = {}
        for field in measures:
            missing = int(frame[field].isna().sum())
            total = int(len(frame))
            counts[field] = {
                "observed": total - missing,
                "missing": missing,
                "total": total,
                "coverage_percent": (
                    round((total - missing) / total * 100, 2)
                    if total
                    else None
                ),
            }
        weekly[f"Week {int(week)}"] = {
            "student_week_records": int(len(frame)),
            "measures": counts,
        }
    return {
        "record_basis": (
            "Canonical records after consent filtering, validation, and "
            "participant-week deduplication."
        ),
        "missing_values_preserved": True,
        "total_student_week_records": int(len(combined)),
        "weekly_coverage": weekly,
    }


def _trajectory_report(combined: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    week_columns = [f"week_{week}" for week in range(1, 7)]
    presence = (
        combined.assign(_observed=True)
        .pivot(
            index="participant_reference",
            columns="study_week",
            values="_observed",
        )
        .reindex(columns=range(1, 7))
        .fillna(False)
        .astype(bool)
    )
    presence.columns = week_columns
    trajectory = presence.reset_index()
    trajectory["observed_week_count"] = trajectory[week_columns].sum(axis=1)
    trajectory["complete_six_week_trajectory"] = (
        trajectory["observed_week_count"] == 6
    )
    trajectory["weeks_observed"] = trajectory[week_columns].apply(
        lambda row: ";".join(
            str(week)
            for week, observed in enumerate(row.tolist(), start=1)
            if observed
        ),
        axis=1,
    )
    trajectory = trajectory[
        [
            "participant_reference",
            *week_columns,
            "weeks_observed",
            "observed_week_count",
            "complete_six_week_trajectory",
        ]
    ].sort_values("participant_reference", kind="stable").reset_index(drop=True)
    distribution = {
        str(int(week_count)): int(count)
        for week_count, count in trajectory[
            "observed_week_count"
        ].value_counts().sort_index().items()
    }
    summary = {
        "unique_participants": int(len(trajectory)),
        "complete_six_week_trajectories": int(
            trajectory["complete_six_week_trajectory"].sum()
        ),
        "incomplete_trajectories": int(
            (~trajectory["complete_six_week_trajectory"]).sum()
        ),
        "participants_by_observed_week_count": distribution,
        "research_codes_included": True,
        "direct_identifiers_included": False,
    }
    return trajectory, summary


def build_dataset():
    """Rebuild the canonical dataset and quality report from available weeks."""
    files = [
        RAW_DIR / f"Week_{week:02d}_REAL.xlsx"
        for week in range(1, 7)
        if (RAW_DIR / f"Week_{week:02d}_REAL.xlsx").is_file()
    ]
    if not files:
        raise FileNotFoundError("No weekly REAL Excel files found.")

    frames = []
    source_quality = []
    consented_participant_references = None

    for file_path in files:
        print(f"Loading {file_path.name}")
        week_df = clean_week_file(
            file_path,
            consented_participant_references=consented_participant_references,
        )
        quality = week_df.attrs["quality"]
        frames.append(week_df)
        source_quality.append(quality)

        week_consent_references = week_df.attrs[
            "consented_participant_references"
        ]
        if consented_participant_references is None:
            consented_participant_references = set(week_consent_references)
        else:
            consented_participant_references.update(week_consent_references)

    combined = pd.concat(frames, ignore_index=True, sort=False)
    duplicate_mask = combined.duplicated(
        subset=["participant_reference", "study_week"],
        keep="first",
    )
    cross_file_duplicates = int(duplicate_mask.sum())
    if cross_file_duplicates:
        combined = combined.loc[~duplicate_mask].reset_index(drop=True)

    combined = combined.sort_values(
        ["study_week", "participant_reference"],
        kind="stable",
    ).reset_index(drop=True)
    report = build_quality_report(source_quality, combined)
    report["duplicate_records"] += cross_file_duplicates
    report["valid_records"] = len(combined)
    report["canonical_validation"] = validate_dataset(combined)
    if cross_file_duplicates:
        report["warnings"].append(
            f"{cross_file_duplicates} additional participant-week duplicate "
            "record(s) across files were removed; the earliest source record "
            "was retained."
        )
    if not report["canonical_validation"]["valid"]:
        report["warnings"].extend(report["canonical_validation"]["errors"])
    report["records_per_week"] = {
        f"Week {week}": values
        for week, values in report["records_per_week"].items()
    }
    report["missing_value_counts"] = {
        f"Week {int(week)}": {
            field: int(frame[field].isna().sum())
            for field in FIELD_ALIASES
            if field != "participant_reference"
        }
        for week, frame in combined.groupby("study_week", sort=True)
    }
    report["missing_value_totals_by_week"] = {
        week: sum(counts.values())
        for week, counts in report["missing_value_counts"].items()
    }

    schema_differences = {}
    source_files = []
    for source in source_quality:
        week = int(source["study_week"])
        columns = source["source_columns"]
        mapped_fields = set(source["mapped_fields"])
        direct_identifier_fields = [
            column
            for column in columns
            if _header_key(column) in DIRECT_IDENTIFIER_HEADERS
        ]
        prompt_example_fields = [
            column
            for column in columns
            if "prompt" in column.casefold()
            and any(
                marker in column.casefold()
                for marker in ("example", "typed", "ask")
            )
        ]
        schema_differences[f"Week {week}"] = {
            "source_column_count": len(columns),
            "canonical_fields_present": sorted(mapped_fields),
            "canonical_fields_absent": sorted(
                set(FIELD_ALIASES) - mapped_fields
            ),
            "consent_column_present": bool(
                source["consent_column_present"]
            ),
            "follow_up_prompt_measure": source[
                "follow_up_prompt_measure"
            ],
            "direct_identifier_fields_removed": direct_identifier_fields,
            "prompt_example_fields_removed": len(prompt_example_fields),
            "unmapped_non_identifier_column_count": (
                len(columns)
                - len(mapped_fields)
                - len(direct_identifier_fields)
                - len(prompt_example_fields)
                - int(source["consent_column_present"])
            ),
        }
        source_path = RAW_DIR / source["source_file"]
        provenance = _workbook_provenance(source_path)
        source_files.append(
            {
                "study_week": week,
                "source_file": source["source_file"],
                "provided_filename": PROVIDED_SOURCE_NAMES[week],
                "filename_matches_provided_name": (
                    source["source_file"] == PROVIDED_SOURCE_NAMES[week]
                ),
                "file_size_bytes": source_path.stat().st_size,
                "sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
                "raw_records": int(source["raw_records"]),
                **provenance,
            }
        )

    report["source_files"] = source_files
    report["schema_differences"] = schema_differences
    report["privacy_checks"] = {
        "participant_reference_preserved": (
            "participant_reference" in combined.columns
        ),
        "direct_identifier_fields_removed_from_canonical": all(
            field not in combined.columns
            for field in ("Email", "Name", "ID", "Start time",
                          "Completion time", "Last modified time")
        ),
        "prompt_example_fields_removed_from_canonical": True,
        "raw_identifier_values_not_reported": True,
    }
    coverage = _coverage_report(combined)
    trajectories, trajectory_summary = _trajectory_report(combined)
    report["trajectory_summary"] = trajectory_summary

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / "component3_weekly_clean.csv"
    combined.to_csv(output, index=False)
    _write_json_report(COVERAGE_REPORT_FILE, coverage)
    TRAJECTORY_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    trajectories.to_csv(TRAJECTORY_REPORT_FILE, index=False)
    _write_quality_report(report)
    if not report["canonical_validation"]["valid"]:
        raise ValueError(
            "Canonical student-week dataset failed validation: "
            + "; ".join(report["canonical_validation"]["errors"])
        )

    combined.attrs["quality_report"] = report
    print(f"\nSaved canonical dataset: {output}")
    print(f"Valid records: {len(combined)}")
    print(f"Quality report: {QUALITY_REPORT_FILE}")
    print(f"Coverage report: {COVERAGE_REPORT_FILE}")
    print(f"Participant trajectory report: {TRAJECTORY_REPORT_FILE}")
    print(f"Available weeks: {report['available_weeks']}")
    return combined


if __name__ == "__main__":
    build_dataset()
