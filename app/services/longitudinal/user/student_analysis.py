"""Student-scoped longitudinal analysis of explicitly submitted weekly records."""

from __future__ import annotations

from typing import Any

import pandas as pd

from app.services.longitudinal.pattern_evolution import (
    analyze_pattern_evolution,
)
from app.services.longitudinal.recommendations.student_recommendation_engine import (
    generate_student_recommendations,
)
from app.services.longitudinal.user.user_analysis import (
    UserRecordValidationError,
    analyze_user_records,
)
from app.services.longitudinal.validation import validate_weekly_record

TIMELINE_FIELDS = (
    "ai_study_hours",
    "independent_study_hours",
    "total_study_hours",
    "ai_study_share",
    "independent_study_share",
    "ai_sessions",
    "prompt_frequency",
    "workload_pressure",
    "perceived_productivity",
    "learning_activity",
    "study_methods",
    "prompt_purpose",
    "prompt_detail",
    "follow_up_prompt_behaviour",
)

NUMERIC_SUMMARY_LABELS = {
    "ai_study_share": "AI-assisted study share",
    "independent_study_share": "Independent study share",
    "total_study_hours": "Total study time",
    "prompt_frequency": "Prompt frequency",
    "ai_study_hours": "AI-assisted study hours",
    "independent_study_hours": "Independent study hours",
}

CATEGORICAL_SUMMARY_LABELS = {
    "workload_pressure": "Workload/Academic Pressure",
    "perceived_productivity": "Perceived Productivity",
    "prompt_purpose": "Prompt Purpose",
    "prompt_detail": "Prompt Detail",
    "learning_activity": "Learning Activity",
    "study_methods": "Study Methods",
}

SAFE_CHANGE_FIELDS = (
    "indicator",
    "previous_value",
    "current_value",
    "absolute_change",
    "signed_change",
    "percentage_change",
    "direction",
    "from_week",
    "to_week",
    "unit",
    "added_categories",
    "removed_categories",
    "substantial_change",
    "interpretation",
)


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    if pd.isna(value):
        return None
    return value


def _week_label(week: int | None) -> str | None:
    return f"Week {int(week):02d}" if week is not None else None


def _numeric_summary(summary: dict[str, Any]) -> dict[str, Any]:
    slope = summary.get("trend_slope_per_week")
    trend_direction = summary.get("trend_direction")
    return {
        "first_observed": {
            "week": _week_label(summary.get("first_observed_week")),
            "value": _json_value(summary.get("first_observed_value")),
        },
        "latest_observed": {
            "week": _week_label(summary.get("latest_observed_week")),
            "value": _json_value(summary.get("latest_observed_value")),
        },
        "first_to_latest_change": _json_value(
            summary.get("first_to_last_change")
        ),
        "trend": {
            "status": (
                "calculated"
                if trend_direction is not None
                else "not_calculated"
            ),
            "direction": trend_direction,
            "slope_per_week": _json_value(slope),
            "evidence_rule": summary.get("trend_evidence_rule"),
        },
        "mean": _json_value(summary.get("mean")),
        "median": _json_value(summary.get("median")),
        "minimum": _json_value(summary.get("minimum")),
        "maximum": _json_value(summary.get("maximum")),
        "variability_standard_deviation": _json_value(
            summary.get("variability_standard_deviation")
        ),
        "valid_observation_count": int(
            summary.get("valid_observation_count", 0)
        ),
        "observed_weeks": [
            f"Week {int(week):02d}"
            for week in summary.get("observed_weeks", [])
        ],
    }


def _categorical_summary(
    summary: dict[str, Any],
    *,
    ordinal: bool = False,
) -> dict[str, Any]:
    return {
        "first_observed": {
            "week": _week_label(summary.get("first_observed_week")),
            "category": _json_value(summary.get("first_observed_value")),
        },
        "latest_observed": {
            "week": _week_label(summary.get("latest_observed_week")),
            "category": _json_value(summary.get("latest_observed_value")),
        },
        "category_counts": _json_value(summary.get("category_counts", {})),
        "valid_observation_count": int(
            summary.get("valid_observation_count", 0)
        ),
        "observed_weeks": [
            f"Week {int(week):02d}"
            for week in summary.get("observed_weeks", [])
        ],
        "trend": {
            "status": "not_calculated",
            "reason": (
                "Ordinal responses are summarized as categories, not as "
                "interval-scaled numeric trends."
                if ordinal
                else
                "Categorical responses are summarized as counts and transitions."
            ),
        },
    }


def _safe_changes(changes: Any) -> list[dict[str, Any]]:
    if not isinstance(changes, list):
        return []
    return [
        {
            key: _json_value(change[key])
            for key in SAFE_CHANGE_FIELDS
            if key in change
        }
        for change in changes
        if isinstance(change, dict)
    ]


def _safe_transition_evidence(evidence: Any) -> dict[str, Any] | None:
    if not isinstance(evidence, dict):
        return None
    return {
        "pattern": evidence.get("pattern"),
        "evidence_level": evidence.get("evidence_level"),
        "weeks_used": [
            _week_label(week) for week in evidence.get("weeks_used", [])
        ],
        "supporting_indicators": list(
            evidence.get("supporting_indicators", [])
        ),
        "observed_series": _json_value(evidence.get("observed_series", [])),
        "changes": _safe_changes(evidence.get("changes", [])),
        "explanation": evidence.get("explanation"),
        "limitations": list(evidence.get("limitations", [])),
    }


def _pattern_transitions(profile: dict[str, Any]) -> list[dict[str, Any]]:
    transitions = profile.get("pattern_transitions", [])
    safe_transitions = []
    if not isinstance(transitions, list):
        return safe_transitions
    for transition in transitions:
        if not isinstance(transition, dict):
            continue
        raw_indicators = transition.get("indicators_responsible", "")
        indicators = (
            [item.strip() for item in raw_indicators.split(";") if item.strip()]
            if isinstance(raw_indicators, str)
            else []
        )
        safe_transitions.append(
            {
                "transition_week": _week_label(
                    transition.get("transition_week")
                ),
                "from_week": _week_label(transition.get("from_week")),
                "to_week": _week_label(transition.get("to_week")),
                "previous_pattern": transition.get("previous_pattern"),
                "current_pattern": transition.get("current_pattern"),
                "indicators_responsible": indicators,
                "changes": _safe_changes(
                    transition.get("magnitude_of_change", [])
                ),
                "evidence": _safe_transition_evidence(
                    transition.get("evidence")
                ),
                "interpretation": transition.get(
                    "transition_interpretation"
                ),
            }
        )
    return safe_transitions


def _timeline(profile: dict[str, Any]) -> list[dict[str, Any]]:
    timeline = []
    for slot in profile.get("chronological_weeks", []):
        if not isinstance(slot, dict):
            continue
        values = slot.get("values")
        safe_values = (
            {
                field: _json_value(values.get(field))
                for field in TIMELINE_FIELDS
            }
            if isinstance(values, dict)
            else None
        )
        timeline.append(
            {
                "study_week": int(slot["study_week"]),
                "week_label": slot["week_label"],
                "observed": bool(slot["observed"]),
                "pattern_state": slot.get("pattern_state"),
                "values": safe_values,
            }
        )
    return timeline


def _recommendations(
    profile: dict[str, Any],
) -> dict[str, Any]:
    result = generate_student_recommendations(profile)
    output = []
    for item in result.get("recommendations", [])[:3]:
        output.append(
            {
                "recommendation_id": item["recommendation_id"],
                "category": item["category"],
                "title": item["title"],
                "focus_dimension": item["focus_dimension"],
                "recommendation": item["action"],
                "why": item["why_this_was_suggested"],
                "supporting_indicators": list(
                    item["supporting_indicators"]
                ),
                "supporting_evidence": list(
                    item["supporting_evidence"]
                ),
                "supporting_weeks": list(item["supporting_weeks"]),
                "evidence_level": item["evidence_level"],
                "evidence_basis": list(item["evidence_basis"]),
                "limitations": list(item["limitations"]),
                "next_week_goal_options": list(
                    item["next_week_goal_options"]
                ),
                "priority": item["priority"],
                "expected_purpose": item["expected_purpose"],
                "first_supported_week": item.get("first_supported_week"),
                "last_supported_week": item.get("last_supported_week"),
                "remains_relevant": item.get("remains_relevant", True),
                "recommendation_status": item.get(
                    "status",
                    "currently_relevant",
                ),
                "supporting_behaviour_changed": item.get(
                    "supporting_behaviour_changed",
                    False,
                ),
            }
        )
    return {
        "status": result["status"],
        "message": result.get("message"),
        "additional_information_that_would_help": result.get(
            "additional_information_that_would_help"
        ),
        "items": output,
        "memory": result.get("recommendation_memory", {}),
        "profile": result.get("recommendation_profile"),
    }


def _empty_student_analysis() -> dict[str, Any]:
    missing_weeks = [f"Week {week:02d}" for week in range(1, 7)]
    return {
        "status": "available",
        "data_scope": "submitted_student_records",
        "persistence": False,
        "research_training_data": False,
        "ml_clusters_used": False,
        "data_coverage": {
            "available_weeks": [],
            "number_of_observations": 0,
            "trajectory_complete": False,
            "missing_weeks": missing_weeks,
            "missing_values_by_indicator": {},
            "zero_study_weeks": [],
        },
        "study_summary": {
            "ai_assisted_study": None,
            "ai_assisted_study_hours": None,
            "independent_study": None,
            "independent_study_hours": None,
            "total_study_time": None,
            "prompt_behaviour": None,
            "workload": None,
            "productivity": None,
            "learning_activity": None,
            "study_methods": None,
        },
        "observed_pattern": {
            "current_pattern": "Insufficient Evidence",
            "current_pattern_week": None,
            "overall_six_week_pattern": "Insufficient Evidence",
            "transitions": [],
            "evidence_level": "Insufficient Evidence",
        },
        "why_this_pattern": {
            "pattern": "Insufficient Evidence",
            "explanation": (
                "No weekly observations were provided, so a study pattern "
                "cannot be inferred."
            ),
            "evidence_level": "Insufficient Evidence",
            "weeks_used": [],
            "supporting_indicators": [],
            "observed_series": [],
            "changes": [],
            "limitations": [
                "No observed weekly values are available to support an "
                "interpretation."
            ],
        },
        "timeline": [
            {
                "study_week": week,
                "week_label": f"Week {week:02d}",
                "observed": False,
                "pattern_state": "Insufficient Evidence",
                "values": None,
            }
            for week in range(1, 7)
        ],
        "recommendation_status": "insufficient_evidence",
        "recommendation_message": (
            "A personalised recommendation is not available until weekly "
            "observations are provided."
        ),
        "recommendation_profile": {
            "title": "Baseline Study Profile",
            "main_observation": (
                "No weekly study indicators are available yet."
            ),
            "evidence_level": "Insufficient Evidence",
            "unavailable_indicators": [],
        },
        "recommendation_memory": {},
        "additional_information_that_would_help": (
            "Add an observed weekly check-in. Missing weeks are not "
            "reconstructed."
        ),
        "recommendations": [],
        "limitations": [
            "No weekly observations were provided; no pattern or "
            "recommendation can be supported.",
            "Missing weeks remain unobserved and are not imputed: "
            + ", ".join(missing_weeks)
            + ".",
            "Only records explicitly submitted for this request are analyzed.",
        ],
    }


def analyze_student_longitudinal_records(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Analyze only one student's explicitly submitted weekly records.

    The participant reference is used internally to validate and group the
    submitted rows. It is never included in the returned response. No research
    dataset, cohort profile, or ML assignment is loaded.
    """
    if not isinstance(records, list):
        raise UserRecordValidationError(
            "Student analysis requires a list of weekly records."
        )
    if not records:
        return _empty_student_analysis()
    analyze_user_records(records)

    sanitized_records = []
    for index, record in enumerate(records):
        validation = validate_weekly_record(record)
        if not validation.is_valid:
            raise UserRecordValidationError(
                f"Weekly record {index + 1} is invalid: "
                f"{'; '.join(validation.errors)}"
            )
        sanitized_records.append(validation.sanitized)

    weekly = pd.DataFrame(sanitized_records)
    weekly["participant_reference"] = sanitized_records[0][
        "participant_reference"
    ]
    weekly["follow_up_prompt_measure"] = weekly["study_week"].map(
        lambda week: (
            "frequency"
            if week == "Week 1"
            else "agreement"
        )
    )
    report = analyze_pattern_evolution(weekly)
    participants = report["participant_pattern_evolution"]
    if len(participants) != 1:
        raise RuntimeError(
            "Validated student records did not produce exactly one profile."
        )
    profile = participants[0]
    states = profile.get("weekly_pattern_states", [])
    latest_state = states[-1] if states else {}
    summaries = profile.get("indicator_summaries", {})
    observed_week_count = int(profile["evidence_coverage"]["observed_week_count"])
    missing_value_counts = {}
    for indicator, summary in summaries.items():
        valid_count = int(summary.get("valid_observation_count", 0))
        missing_value_counts[indicator] = {
            "valid_observation_count": valid_count,
            "missing_or_undefined_count": max(
                observed_week_count - valid_count,
                0,
            ),
            "observed_weeks": [
                f"Week {int(week):02d}"
                for week in summary.get("observed_weeks", [])
            ],
        }

    numeric_summaries = {
        indicator: _numeric_summary(summaries[indicator])
        for indicator in NUMERIC_SUMMARY_LABELS
        if indicator in summaries
    }
    categorical_summaries = {
        indicator: _categorical_summary(
            summaries[indicator],
            ordinal=indicator
            in {
                "workload_pressure",
                "perceived_productivity",
                "prompt_detail",
            },
        )
        for indicator in CATEGORICAL_SUMMARY_LABELS
        if indicator in summaries
    }
    follow_up_summary = summaries.get("follow_up_prompt_behaviour", {})

    why = latest_state.get("explanation", {})
    recommendations = _recommendations(profile)
    timeline = _timeline(profile)
    zero_study_weeks = [
        item["week_label"]
        for item in timeline
        if item["observed"]
        and item["values"] is not None
        and item["values"].get("total_study_hours") == 0
    ]
    missing_weeks = [
        f"Week {int(week):02d}"
        for week in profile.get("missing_weeks", [])
    ]

    limitations = list(profile.get("limitations", []))
    if missing_weeks:
        limitations.append(
            "Missing weeks remain unobserved and are not imputed: "
            + ", ".join(missing_weeks)
            + "."
        )
    if any(
        item["missing_or_undefined_count"] > 0
        for item in missing_value_counts.values()
    ):
        limitations.append(
            "Some item values are missing or undefined; summaries use only "
            "valid observed responses."
        )
    if zero_study_weeks:
        limitations.append(
            "Study shares are undefined for zero-total-study weeks and are "
            "not treated as zero."
        )
    limitations.extend(
        [
            "Only records explicitly submitted for this request were analyzed; "
            "no other participant or cohort profile was queried.",
            "The existing prototype has no server-authenticated student "
            "session, so ownership of browser-submitted records cannot be "
            "independently verified.",
            "The student's records alone do not provide the 20 reference "
            "pairs required for cohort-relative substantial-change fences; "
            "threshold-dependent states may therefore remain unavailable.",
            "Recommendations are deterministic research-stage suggestions, "
            "not validated educational outcomes.",
        ]
    )
    if latest_state.get("pattern_state") == "Insufficient Evidence":
        limitations.append(
            "The latest observed week does not contain enough longitudinal "
            "evidence to assign a descriptive pattern."
        )

    workload_summary = categorical_summaries.get("workload_pressure", {})
    productivity_summary = categorical_summaries.get(
        "perceived_productivity",
        {},
    )
    prompt_summary = {
        "frequency": numeric_summaries.get("prompt_frequency"),
        "purpose": categorical_summaries.get("prompt_purpose"),
        "detail": categorical_summaries.get("prompt_detail"),
        "follow_up_behaviour": {
            "category_counts_by_measure": _json_value(
                follow_up_summary.get("category_counts_by_measure", {})
            ),
            "valid_observation_count": int(
                follow_up_summary.get("valid_observation_count", 0)
            ),
            "trend": {
                "status": "not_calculated",
                "reason": follow_up_summary.get(
                    "trend_not_calculated_reason",
                    "Follow-up prompting uses distinct questionnaire measures.",
                ),
            },
        },
    }

    return {
        "status": "available",
        "data_scope": "submitted_student_records",
        "persistence": False,
        "research_training_data": False,
        "ml_clusters_used": False,
        "data_coverage": {
            "available_weeks": [
                f"Week {int(week):02d}"
                for week in profile["observed_weeks"]
            ],
            "number_of_observations": observed_week_count,
            "trajectory_complete": bool(
                profile["complete_six_week_trajectory"]
            ),
            "missing_weeks": missing_weeks,
            "missing_values_by_indicator": missing_value_counts,
            "zero_study_weeks": zero_study_weeks,
        },
        "study_summary": {
            "ai_assisted_study": numeric_summaries.get("ai_study_share"),
            "ai_assisted_study_hours": numeric_summaries.get(
                "ai_study_hours"
            ),
            "independent_study": numeric_summaries.get(
                "independent_study_share"
            ),
            "independent_study_hours": numeric_summaries.get(
                "independent_study_hours"
            ),
            "total_study_time": numeric_summaries.get("total_study_hours"),
            "prompt_behaviour": prompt_summary,
            "workload": workload_summary,
            "productivity": productivity_summary,
            "learning_activity": categorical_summaries.get(
                "learning_activity"
            ),
            "study_methods": categorical_summaries.get("study_methods"),
        },
        "observed_pattern": {
            "current_pattern": latest_state.get(
                "pattern_state",
                "Insufficient Evidence",
            ),
            "current_pattern_week": _week_label(
                latest_state.get("study_week")
            ),
            "overall_six_week_pattern": profile.get(
                "dominant_observed_pattern",
                "Insufficient Evidence",
            ),
            "transitions": _pattern_transitions(profile),
            "evidence_level": latest_state.get(
                "evidence_level",
                "Insufficient Evidence",
            ),
        },
        "why_this_pattern": {
            "pattern": why.get("pattern", "Insufficient Evidence"),
            "explanation": why.get(
                "explanation",
                "Insufficient evidence is available to describe a pattern.",
            ),
            "evidence_level": why.get(
                "evidence_level",
                "Insufficient Evidence",
            ),
            "weeks_used": [
                f"Week {int(week):02d}"
                for week in why.get("weeks_used", [])
            ],
            "supporting_indicators": list(
                why.get("supporting_indicators", [])
            ),
            "observed_series": _json_value(
                why.get("observed_series", [])
            ),
            "changes": _safe_changes(why.get("changes", [])),
            "limitations": list(why.get("limitations", [])),
        },
        "timeline": timeline,
        "recommendation_status": recommendations["status"],
        "recommendation_message": (
            recommendations["message"]
            if recommendations["status"] != "available"
            else None
        ),
        "additional_information_that_would_help": recommendations[
            "additional_information_that_would_help"
        ],
        "recommendations": recommendations["items"],
        "recommendation_profile": recommendations["profile"],
        "recommendation_memory": recommendations["memory"],
        "limitations": list(dict.fromkeys(limitations)),
    }
