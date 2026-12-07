"""Structured data-quality validation and reporting for weekly research rows."""

import pandas as pd

from app.services.longitudinal.schemas import (
    LEARNING_ACTIVITIES,
    PARTICIPANT_REFERENCE_PATTERN,
    PRODUCTIVITY_RATINGS,
    PROMPT_PURPOSES,
    STUDY_METHODS,
    WORKLOAD_PRESSURES,
)
from app.services.longitudinal.schema_normalization import (
    FOLLOW_UP_BEHAVIOUR_VALUES,
    PROMPT_CHANGE_REASON_VALUES,
    PROMPT_CHANGE_VALUES,
    PROMPT_DETAIL_CHANGE_VALUES,
)


def build_quality_report(source_reports: list[dict], valid_records: pd.DataFrame) -> dict:
    """Aggregate per-export quality details without exposing direct identifiers."""
    records_per_week = {}
    missing_fields = {}
    missing_value_counts = {}
    warnings = []
    invalid_record_reasons = []

    for source in source_reports:
        week = int(source["study_week"])
        week_label = f"Week {week}"
        records_per_week[week] = {
            "raw_records": int(source["raw_records"]),
            "valid_records": int(source["valid_records"]),
            "duplicate_records": int(source["duplicate_records"]),
            "invalid_records": int(source["invalid_records"]),
        }
        missing_fields[week_label] = list(source["missing_fields"])
        missing_value_counts[week_label] = dict(
            source["missing_value_counts"]
        )
        warnings.extend(source["warnings"])
        invalid_record_reasons.extend(
            {
                "study_week": week,
                **reason,
            }
            for reason in source["invalid_record_reasons"]
        )

    participant_week_duplicates = int(
        valid_records.duplicated(
            subset=["participant_reference", "study_week"],
            keep=False,
        ).sum()
    )
    participant_week_unique = participant_week_duplicates == 0
    participants_per_week = (
        valid_records.groupby("study_week")["participant_reference"].nunique()
        if not valid_records.empty
        else pd.Series(dtype="int64")
    )
    repeated_participants = (
        int(
            valid_records.groupby("participant_reference")["study_week"]
            .nunique()
            .ge(2)
            .sum()
        )
        if not valid_records.empty
        else 0
    )
    for week, counts in records_per_week.items():
        counts["participants"] = int(participants_per_week.get(week, 0))

    return {
        "deduplication_rule": (
            "Within each weekly export, normalize participant codes then retain "
            "the first source row for each participant-week; exclude later "
            "duplicates. If a duplicate spans files, retain the earliest week "
            "file/source occurrence."
        ),
        "raw_records": sum(
            int(source["raw_records"]) for source in source_reports
        ),
        "valid_records": int(len(valid_records)),
        "duplicate_records": sum(
            int(source["duplicate_records"]) for source in source_reports
        ),
        "duplicate_participant_week_groups": sum(
            int(source["duplicate_participant_week_groups"])
            for source in source_reports
        ),
        "conflicting_duplicate_groups": sum(
            int(source["conflicting_duplicate_groups"])
            for source in source_reports
        ),
        "duplicate_conflicting_fields": sorted(
            {
                field
                for source in source_reports
                for field in source["duplicate_conflicting_fields"]
            }
        ),
        "invalid_records": sum(
            int(source["invalid_records"]) for source in source_reports
        ),
        "excluded_consent_records": sum(
            int(source["excluded_consent_records"])
            for source in source_reports
        ),
        "missing_fields": missing_fields,
        "missing_value_counts": missing_value_counts,
        "participants": int(valid_records["participant_reference"].nunique())
        if not valid_records.empty
        else 0,
        "repeated_participants": repeated_participants,
        "available_weeks": sorted(int(week) for week in records_per_week),
        "records_per_week": records_per_week,
        "participant_week_unique": participant_week_unique,
        "participant_week_duplicate_rows": participant_week_duplicates,
        "warnings": warnings,
        "invalid_record_reasons": invalid_record_reasons,
    }


def validate_dataset(df: pd.DataFrame) -> dict:
    """Validate canonical ranges and uniqueness for downstream callers."""
    errors = []
    required = {"participant_reference", "study_week"}
    missing_required = sorted(required - set(df.columns))
    if missing_required:
        errors.append(f"Missing identity columns: {missing_required}")
        return {
            "valid": False,
            "errors": errors,
            "duplicate_records": 0,
        }

    duplicate_mask = df.duplicated(
        subset=["participant_reference", "study_week"],
        keep=False,
    )
    duplicate_records = int(duplicate_mask.sum())
    if duplicate_records:
        errors.append(
            f"{duplicate_records} rows violate participant-week uniqueness."
        )
    invalid_references = df["participant_reference"].map(
        lambda value: not isinstance(value, str)
        or PARTICIPANT_REFERENCE_PATTERN.fullmatch(value) is None
    )
    if invalid_references.any():
        errors.append(
            f"{int(invalid_references.sum())} invalid participant references."
        )
    invalid_weeks = ~pd.to_numeric(
        df["study_week"], errors="coerce"
    ).isin(range(1, 7))
    if invalid_weeks.any():
        errors.append(f"{int(invalid_weeks.sum())} invalid study weeks.")

    for column in ("ai_study_hours", "independent_study_hours"):
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce")
            invalid = values.notna() & ~values.between(0, 168)
            if invalid.any():
                errors.append(
                    f"{int(invalid.sum())} invalid values in {column}; "
                    "expected 0 through 168 hours."
                )

    for column in ("ai_sessions", "prompt_count"):
        if column in df:
            values = pd.to_numeric(df[column], errors="coerce")
            invalid = values.notna() & (
                values.lt(0)
                | values.gt(2000)
                | values.mod(1).ne(0)
            )
            if invalid.any():
                errors.append(
                    f"{int(invalid.sum())} invalid values in {column}; "
                    "expected an integer from 0 through 2000."
                )

    if "prompt_detail" in df:
        values = pd.to_numeric(df["prompt_detail"], errors="coerce")
        invalid = values.notna() & ~values.between(1, 5)
        if invalid.any():
            errors.append(
                f"{int(invalid.sum())} invalid prompt_detail ratings; "
                "expected 1 through 5."
            )

    category_fields = {
        "learning_activity": LEARNING_ACTIVITIES,
        "workload_pressure": WORKLOAD_PRESSURES,
        "perceived_productivity": set(PRODUCTIVITY_RATINGS),
        "prompt_purpose": PROMPT_PURPOSES,
        "prompt_change": PROMPT_CHANGE_VALUES,
        "prompt_change_reason": PROMPT_CHANGE_REASON_VALUES,
        "follow_up_prompt_behaviour": FOLLOW_UP_BEHAVIOUR_VALUES,
        "prompt_detail_change": PROMPT_DETAIL_CHANGE_VALUES,
    }
    for column, allowed in category_fields.items():
        if column in df:
            invalid = df[column].notna() & ~df[column].isin(allowed)
            if invalid.any():
                errors.append(
                    f"{int(invalid.sum())} unsupported categories in {column}."
                )

    for column, allowed in (
        ("study_methods", STUDY_METHODS),
        ("other_prompt_purposes", PROMPT_PURPOSES),
    ):
        if column in df:
            def contains_invalid_category(value):
                if pd.isna(value):
                    return False
                return any(
                    item not in allowed
                    for item in str(value).split(";")
                )

            invalid = df[column].map(contains_invalid_category)
            if invalid.any():
                errors.append(
                    f"{int(invalid.sum())} unsupported categories in {column}."
                )

    return {
        "valid": not errors,
        "errors": errors,
        "duplicate_records": duplicate_records,
    }
