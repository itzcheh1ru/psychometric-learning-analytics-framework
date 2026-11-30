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
    previous_valid_week = None
    previous_ai_share = None
    previous_independent_share = None
    for record in ordered_records:
        total_hours = (
            record["ai_study_hours"] + record["independent_study_hours"]
        )
        ai_share = (
            record["ai_study_hours"] / total_hours * 100
            if total_hours > 0
            else None
        )
        independent_share = (
            100 - ai_share if ai_share is not None else None
        )
        share_change = (
            ai_share - previous_ai_share
            if ai_share is not None and previous_ai_share is not None
            else None
        )
        independent_share_change = (
            independent_share - previous_independent_share
            if (
                independent_share is not None
                and previous_independent_share is not None
            )
            else None
        )
        shift = (
            (abs(share_change) + abs(independent_share_change)) / 2
            if (
                share_change is not None
                and independent_share_change is not None
            )
            else None
        )
        weekly.append(
            {
                "study_week": record["study_week"],
                "total_study_hours": total_hours,
                "ai_study_hours": record["ai_study_hours"],
                "independent_study_hours": record["independent_study_hours"],
                "ai_sessions": record.get("ai_sessions"),
                "ai_study_share": ai_share,
                "independent_study_share": independent_share,
                "prompt_count": record["prompt_count"],
                "prompt_frequency": record["prompt_count"],
                "learning_activity": record["learning_activity"],
                "workload_pressure": record.get("workload_pressure"),
                "study_methods": record.get("study_methods", []),
                "perceived_productivity": record.get("perceived_productivity"),
                "prompt_purpose": record["prompt_purpose"],
                "other_prompt_purposes": record.get(
                    "other_prompt_purposes",
                    "",
                ),
                "prompt_detail": record.get("prompt_detail"),
                "follow_up_prompt_behaviour": record.get(
                    "follow_up_prompt_behaviour"
                ),
                "previous_available_week": (
                    previous_valid_week if ai_share is not None else None
                ),
                "change_in_ai_study_share": share_change,
                "change_in_independent_study_share": independent_share_change,
                "study_pattern_change": shift,
            }
        )
        if ai_share is not None:
            previous_ai_share = ai_share
            previous_independent_share = independent_share
            previous_valid_week = record["study_week"]

    latest = weekly[-1]
    return {
        "weekly": weekly,
        "latest": {
            "study_week": latest["study_week"],
            "total_study_hours": latest["total_study_hours"],
            "ai_study_share": latest["ai_study_share"],
            "independent_study_share": latest["independent_study_share"],
            "prompt_frequency": latest["prompt_frequency"],
            "change_in_ai_study_share": latest["change_in_ai_study_share"],
            "study_pattern_change": latest["study_pattern_change"],
        },
        "data_scope": "user_data",
        "research_training_data": False,
    }
