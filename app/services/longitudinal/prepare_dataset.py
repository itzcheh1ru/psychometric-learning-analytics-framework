"""Consent-aware ingestion of weekly REAL Component 3 survey exports."""

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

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

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    output = PROCESSED_DIR / "component3_weekly_clean.csv"
    combined.to_csv(output, index=False)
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
    print(f"Available weeks: {report['available_weeks']}")
    return combined


if __name__ == "__main__":
    build_dataset()
