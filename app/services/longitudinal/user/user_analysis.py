"""Descriptive analysis over one user's submitted weekly records only."""

from collections.abc import Iterable
import re

from app.services.longitudinal.validation import validate_weekly_record


class UserRecordValidationError(ValueError):
    """Raised when user-entered weekly records are invalid or inconsistent."""


def analyze_user_records(records: Iterable[dict]) -> dict:
    """Compute personal weekly measures without loading or storing research rows."""
    validated_records = []
    for index, record in enumerate(records):
        result = validate_weekly_record(record)
        if not result.is_valid:
            raise UserRecordValidationError(
                f"Weekly record {index + 1} is invalid: {'; '.join(result.errors)}"
            )
        validated_records.append(result.sanitized)

    if not validated_records:
        raise UserRecordValidationError(
            "At least one validated weekly record is required."
        )

    participant_references = {
        record["participant_reference"] for record in validated_records
    }
    if len(participant_references) != 1:
        raise UserRecordValidationError(
            "Student analysis accepts records for one participant at a time."
        )

    def week_number(record):
        match = re.search(r"\d+", record["study_week"])
        return int(match.group()) if match else 0

    ordered_records = sorted(validated_records, key=week_number)
    if len({record["study_week"] for record in ordered_records}) != len(
        ordered_records
    ):
        raise UserRecordValidationError(
            "Only one record per study week is permitted."
        )

    weekly = []
    previous_ai_share = None
    for record in ordered_records:
        total_hours = (
            record["ai_study_hours"] + record["independent_study_hours"]
        )
        ai_share = (
            record["ai_study_hours"] / total_hours * 100
            if total_hours > 0
            else None
        )
        weekly.append(
            {
                "study_week": record["study_week"],
                "total_study_hours": total_hours,
                "ai_study_share": ai_share,
                "independent_study_share": (
                    100 - ai_share if ai_share is not None else None
                ),
                "prompt_count": record["prompt_count"],
                "change_in_ai_study_share": (
                    ai_share - previous_ai_share
                    if ai_share is not None and previous_ai_share is not None
                    else None
                ),
            }
        )
        if ai_share is not None:
            previous_ai_share = ai_share

    return {"weekly": weekly}
