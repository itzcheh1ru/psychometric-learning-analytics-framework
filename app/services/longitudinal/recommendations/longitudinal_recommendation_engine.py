"""Evidence-bounded recommendations from participant-level six-week profiles."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MAX_RECOMMENDATIONS = 3

EVIDENCE_RANK = {
    "Stronger Evidence": 3,
    "Moderate Evidence": 2,
    "Limited Evidence": 1,
    "Insufficient Evidence": 0,
}
PRIORITY_RANK = {"high": 0, "medium": 1, "low": 2}

BASE_LIMITATIONS = (
    "These are self-reported study-diary observations, not verified study logs.",
    "Observed associations do not establish causes or predict academic performance.",
    "The recommendation is an optional reflection prompt, not a diagnosis or guarantee.",
)

GOAL_LIBRARY = {
    "independent_first": (
        "I will attempt a task independently before using GenAI."
    ),
    "consistent_schedule": (
        "I will maintain a consistent study schedule next week."
    ),
    "focused_genai": (
        "I will use GenAI mainly for explanation or feedback."
    ),
    "weekly_reflection": (
        "I will review my study approach at the end of the week."
    ),
    "review_study_balance": (
        "I will review my AI-assisted and independent study balance next week."
    ),
}


@dataclass(frozen=True)
class RuleMatch:
    why: str
    indicators: tuple[str, ...]
    weeks: tuple[int, ...]
    evidence_basis: tuple[str, ...]
    consistency: float | None
    additional_limitations: tuple[str, ...] = ()


@dataclass(frozen=True)
class LongitudinalRecommendationRule:
    recommendation_id: str
    category: str
    title: str
    action: str
    trigger_condition: str
    required_evidence: tuple[str, ...]
    priority: str
    limitations: tuple[str, ...]
    goal_ids: tuple[str, ...]
    evaluator: Callable[[dict[str, Any]], RuleMatch | None]


def _states(profile: dict[str, Any]) -> list[dict[str, Any]]:
    states = profile.get("weekly_pattern_states")
    if not isinstance(states, list):
        return []
    return sorted(
        (
            state
            for state in states
            if isinstance(state, dict) and state.get("observed", True)
        ),
        key=lambda state: int(state.get("study_week", 0)),
    )


def _summaries(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    value = profile.get("indicator_summaries")
    return value if isinstance(value, dict) else {}


def _observed_weeks(profile: dict[str, Any]) -> list[int]:
    weeks = profile.get("observed_weeks", [])
    if not isinstance(weeks, list):
        return []
    return sorted({int(week) for week in weeks})


def _current_state(profile: dict[str, Any]) -> dict[str, Any] | None:
    states = _states(profile)
    return states[-1] if states else None


def _current_evidence_level(profile: dict[str, Any]) -> str:
    state = _current_state(profile)
    if state is None:
        return "Insufficient Evidence"
    evidence_level = state.get("evidence_level", "Insufficient Evidence")
    if evidence_level not in EVIDENCE_RANK:
        return "Insufficient Evidence"
    if (
        profile.get("trajectory_status") != "complete"
        and evidence_level == "Stronger Evidence"
    ):
        return "Moderate Evidence"
    return evidence_level


def _has_longitudinal_evidence(profile: dict[str, Any]) -> bool:
    return EVIDENCE_RANK[_current_evidence_level(profile)] >= EVIDENCE_RANK[
        "Moderate Evidence"
    ]


def _summary(profile: dict[str, Any], indicator: str) -> dict[str, Any]:
    return _summaries(profile).get(indicator, {})


def _latest_prefix_trends(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    state = _current_state(profile)
    if state is None or not isinstance(state.get("prefix_trends"), dict):
        return {}
    return state["prefix_trends"]


def _consistent_direction(profile: dict[str, Any], indicator: str) -> bool:
    trend = _latest_prefix_trends(profile).get(indicator, {})
    ratio = trend.get("direction_consistency_ratio")
    return ratio is not None and float(ratio) >= 1.0 - 1e-9


def _valid_weeks(profile: dict[str, Any], indicator: str) -> list[int]:
    summary = _summary(profile, indicator)
    weeks = summary.get("observed_weeks", [])
    if not isinstance(weeks, list):
        return []
    return sorted({int(week) for week in weeks})


def _series_values(
    profile: dict[str, Any],
    indicator: str,
) -> list[tuple[int, float | str]]:
    output = []
    for week in profile.get("chronological_weeks", []):
        if not isinstance(week, dict) or not week.get("observed"):
            continue
        values = week.get("values")
        if not isinstance(values, dict):
            continue
        value = values.get(indicator)
        if value is not None:
            output.append((int(week["study_week"]), value))
    return output


def _format_value(indicator: str, value: float | str) -> str:
    if indicator.endswith("_share"):
        return f"{float(value):.1f}%"
    if isinstance(value, (int, float)):
        return f"{float(value):.1f}"
    return str(value)


def _series_text(profile: dict[str, Any], indicator: str, label: str) -> str:
    values = _series_values(profile, indicator)
    if not values:
        return f"{label}: no valid values were recorded."
    points = " → ".join(
        f"Week {week:02d} {_format_value(indicator, value)}"
        for week, value in values
    )
    return f"{label}: {points}."


def _change_rows(profile: dict[str, Any]) -> list[dict[str, Any]]:
    changes = []
    for state in _states(profile):
        week_changes = state.get("week_changes", [])
        if isinstance(week_changes, list):
            changes.extend(
                change for change in week_changes if isinstance(change, dict)
            )
    return changes


def _directional_change_count(
    profile: dict[str, Any],
    indicator: str,
    direction: str,
) -> int:
    return sum(
        change.get("indicator") == indicator
        and change.get("direction") == direction
        and change.get("to_week") == change.get("from_week", -2) + 1
        for change in _change_rows(profile)
    )


def _basis(
    profile: dict[str, Any],
    weeks: tuple[int, ...],
) -> tuple[str, ...]:
    basis = []
    if len(weeks) == 1:
        basis.append("one observed week")
    elif weeks:
        basis.append("multiple observed weeks")
        consecutive_pairs = sum(
            right == left + 1
            for left, right in zip(weeks, weeks[1:])
        )
        if consecutive_pairs:
            basis.append("exact consecutive-week changes")
        if len(weeks) >= 2:
            basis.append("first-to-last change")
    if len(_observed_weeks(profile)) >= 4:
        basis.append("overall available longitudinal pattern")
    return tuple(dict.fromkeys(basis))


def _evidence_level_for_match(
    profile: dict[str, Any],
    weeks: tuple[int, ...],
) -> str:
    state = _current_state(profile)
    level = _current_evidence_level(profile)
    if not weeks or state is None:
        return "Insufficient Evidence"
    return level


def _match(
    profile: dict[str, Any],
    *,
    why: str,
    indicators: tuple[str, ...],
    weeks: set[int] | list[int],
    consistency: float | None,
    additional_limitations: tuple[str, ...] = (),
) -> RuleMatch | None:
    ordered_weeks = tuple(sorted({int(week) for week in weeks}))
    if not ordered_weeks:
        return None
    return RuleMatch(
        why=why,
        indicators=indicators,
        weeks=ordered_weeks,
        evidence_basis=_basis(profile, ordered_weeks),
        consistency=consistency,
        additional_limitations=additional_limitations,
    )


def _match_ai_share_increase(profile: dict[str, Any]) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    current = _current_state(profile)
    ai = _summary(profile, "ai_study_share")
    independent = _summary(profile, "independent_study_share")
    corroborating_indicators = (
        "ai_study_hours",
        "prompt_frequency",
    )
    corroborating_labels = {
        "ai_study_hours": "AI Study Hours",
        "prompt_frequency": "Prompt Frequency",
    }
    corroborated_by = [
        indicator
        for indicator in corroborating_indicators
        if (
            current is not None
            and corroborating_labels[indicator]
            in current.get("supporting_indicators", [])
            and _summary(profile, indicator).get(
                "valid_observation_count",
                0,
            ) >= 4
            and _summary(profile, indicator).get("trend_direction") == "increased"
            and _consistent_direction(profile, indicator)
            and _directional_change_count(profile, indicator, "increased") >= 2
        )
    ]
    if (
        current is None
        or current.get("pattern_state") != "AI-Assisted Study Increasing"
        or ai.get("valid_observation_count", 0) < 4
        or independent.get("valid_observation_count", 0) < 4
        or _directional_change_count(
            profile,
            "ai_study_share",
            "increased",
        ) < 2
        or _directional_change_count(
            profile,
            "independent_study_share",
            "decreased",
        ) < 2
        or not corroborated_by
        or ai.get("trend_direction") != "increased"
        or independent.get("trend_direction") != "decreased"
        or (ai.get("first_to_last_change") or 0) <= 0
        or (independent.get("first_to_last_change") or 0) >= 0
        or not _consistent_direction(profile, "ai_study_share")
        or not _consistent_direction(profile, "independent_study_share")
    ):
        return None
    weeks = set(_valid_weeks(profile, "ai_study_share"))
    weeks.update(_valid_weeks(profile, "independent_study_share"))
    weeks.update(
        week
        for indicator in corroborated_by
        for week in _valid_weeks(profile, indicator)
    )
    why = (
        "Across the available observations, AI-assisted study share increased "
        "while independent-study share decreased. "
        + _series_text(profile, "ai_study_share", "AI Study Share")
        + " "
        + _series_text(
            profile,
            "independent_study_share",
            "Independent Study Share",
        )
        + " "
        + " ".join(
            _series_text(
                profile,
                indicator,
                {
                    "ai_study_hours": "AI Study Hours",
                    "prompt_frequency": "Prompt Frequency",
                }[indicator],
            )
            for indicator in corroborated_by
        )
    )
    return _match(
        profile,
        why=why,
        indicators=(
            "AI Study Share",
            "Independent Study Share",
            *(
                ("AI Study Hours",)
                if "ai_study_hours" in corroborated_by
                else ()
            ),
            *(
                ("Prompt Frequency",)
                if "prompt_frequency" in corroborated_by
                else ()
            ),
        ),
        weeks=weeks,
        consistency=1.0,
        additional_limitations=(
            "The two study-share measures are mathematical complements, not independent corroboration.",
        ),
    )


def _match_prompt_frequency_increase(
    profile: dict[str, Any],
) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    current = _current_state(profile)
    summary = _summary(profile, "prompt_frequency")
    substantial_increases = [
        change
        for change in _change_rows(profile)
        if change.get("indicator") == "prompt_frequency"
        and change.get("direction") == "increased"
        and change.get("substantial_change") is True
        and change.get("to_week") == change.get("from_week", -2) + 1
    ]
    if (
        current is None
        or summary.get("valid_observation_count", 0) < 4
        or summary.get("trend_direction") != "increased"
        or not _consistent_direction(profile, "prompt_frequency")
        or _directional_change_count(
            profile,
            "prompt_frequency",
            "increased",
        ) < 2
        or not substantial_increases
        or not any(
            indicator in {"Prompt Frequency", "prompt_frequency"}
            for indicator in current.get("supporting_indicators", [])
        )
    ):
        return None
    weeks = set(_valid_weeks(profile, "prompt_frequency"))
    for change in substantial_increases:
        weeks.update((int(change["from_week"]), int(change["to_week"])))
    first = summary.get("first_observed_value")
    latest = summary.get("latest_observed_value")
    first_text = f"{first:g}" if first is not None else "not available"
    latest_text = f"{latest:g}" if latest is not None else "not available"
    why = (
        "Your reported academic prompt frequency increased across the "
        f"available history (first observed {first_text}, latest observed "
        f"{latest_text}). "
        + _series_text(profile, "prompt_frequency", "Prompt Frequency")
        + " At least one exact adjacent-week increase exceeded the existing "
        "empirical substantial-change reference."
    )
    ratio = _latest_prefix_trends(profile).get(
        "prompt_frequency", {}
    ).get("direction_consistency_ratio")
    return _match(
        profile,
        why=why,
        indicators=("Prompt Frequency",),
        weeks=weeks,
        consistency=float(ratio) if ratio is not None else None,
        additional_limitations=(
            "The empirical change reference is cohort-relative, not a validated prompt-use threshold.",
        ),
    )


def _match_variable_study_time(profile: dict[str, Any]) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    current = _current_state(profile)
    trend = _latest_prefix_trends(profile).get("total_study_hours", {})
    summary = _summary(profile, "total_study_hours")
    if (
        current is None
        or current.get("pattern_state") != "Inconsistent Study Behaviour"
        or "Total Study Hours" not in current.get("supporting_indicators", [])
        or summary.get("valid_observation_count", 0) < 4
        or trend.get("direction_reversal_count", 0) < 2
    ):
        return None
    weeks = set(_valid_weeks(profile, "total_study_hours"))
    reversals = int(trend["direction_reversal_count"])
    why = (
        "Your total recorded study time changed direction "
        f"{reversals} times across the observed consecutive-week comparisons. "
        + _series_text(profile, "total_study_hours", "Total Study Hours")
    )
    return _match(
        profile,
        why=why,
        indicators=("Total Study Hours",),
        weeks=weeks,
        consistency=0.0,
        additional_limitations=(
            f"The pattern is based on {reversals} observed direction reversals in a short self-reported series.",
        ),
    )


def _paired_workload_events(
    profile: dict[str, Any],
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    workload_order = {"Low": 1, "Moderate": 2, "High": 3}
    pairs = []
    for state in _states(profile):
        changes = state.get("week_changes", [])
        if not isinstance(changes, list):
            continue
        workload_events = [
            change
            for change in changes
            if change.get("indicator") == "workload_pressure"
            and workload_order.get(change.get("current_value"), 0)
            > workload_order.get(change.get("previous_value"), 0)
        ]
        relevant_events = [
            change
            for change in changes
            if (
                change.get("substantial_change") is True
                and change.get("indicator")
                in {
                    "ai_study_hours",
                    "independent_study_hours",
                    "total_study_hours",
                    "ai_study_share",
                    "independent_study_share",
                    "prompt_frequency",
                }
            )
            or (
                change.get("indicator") == "perceived_productivity"
                and change.get("direction") == "changed"
            )
        ]
        for workload in workload_events:
            for relevant in relevant_events:
                if (
                    workload.get("from_week") == relevant.get("from_week")
                    and workload.get("to_week") == relevant.get("to_week")
                    and workload.get("to_week")
                    == workload.get("from_week", -2) + 1
                ):
                    pairs.append((workload, relevant))
    return pairs


def _match_workload_change(profile: dict[str, Any]) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    events = _paired_workload_events(profile)
    if not events:
        return None
    workload, related = events[-1]
    label = {
        "ai_study_hours": "AI Study Hours",
        "independent_study_hours": "Independent Study Hours",
        "total_study_hours": "Total Study Hours",
        "ai_study_share": "AI Study Share",
        "independent_study_share": "Independent Study Share",
        "prompt_frequency": "Prompt Frequency",
        "perceived_productivity": "Perceived Productivity",
    }.get(related["indicator"], related["indicator"])
    weeks = {
        int(workload["from_week"]),
        int(workload["to_week"]),
        *_valid_weeks(profile, "workload_pressure"),
    }
    related_indicator = related["indicator"]
    related_weeks = _valid_weeks(profile, related_indicator)
    weeks.update(related_weeks)
    why = (
        f"Reported workload increased from {workload['previous_value']} to "
        f"{workload['current_value']} between Week {workload['from_week']:02d} "
        f"and Week {workload['to_week']:02d}. A change in {label} was observed "
        "in the same interval. This is temporal co-occurrence and does not "
        "show that workload caused the other change."
    )
    return _match(
        profile,
        why=why,
        indicators=("Workload/Academic Pressure", label),
        weeks=weeks,
        consistency=None,
        additional_limitations=(
            "The paired observations do not establish a causal relationship.",
        ),
    )


def _match_balanced_study(profile: dict[str, Any]) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    current = _current_state(profile)
    ai = _summary(profile, "ai_study_share")
    independent = _summary(profile, "independent_study_share")
    if (
        current is None
        or current.get("pattern_state") != "Balanced and Consistent"
        or ai.get("valid_observation_count", 0) < 4
        or independent.get("valid_observation_count", 0) < 4
    ):
        return None
    weeks = set(_valid_weeks(profile, "ai_study_share"))
    weeks.update(_valid_weeks(profile, "independent_study_share"))
    why = (
        "Your recorded AI-assisted and independent study balance remained "
        "relatively stable across the available weeks. "
        + _series_text(profile, "ai_study_share", "AI Study Share")
        + " "
        + _series_text(
            profile,
            "independent_study_share",
            "Independent Study Share",
        )
    )
    return _match(
        profile,
        why=why,
        indicators=("AI Study Share", "Independent Study Share"),
        weeks=weeks,
        consistency=1.0,
        additional_limitations=(
            "Balanced describes a stable observed split; it is not an ideal or target ratio.",
        ),
    )


def _match_independent_increase(profile: dict[str, Any]) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    current = _current_state(profile)
    hours = _summary(profile, "independent_study_hours")
    share = _summary(profile, "independent_study_share")
    if (
        current is None
        or current.get("pattern_state") != "Independent Study Increasing"
        or hours.get("valid_observation_count", 0) < 4
        or share.get("valid_observation_count", 0) < 4
        or hours.get("trend_direction") != "increased"
        or share.get("trend_direction") != "increased"
        or _directional_change_count(
            profile,
            "independent_study_hours",
            "increased",
        ) < 2
        or _directional_change_count(
            profile,
            "independent_study_share",
            "increased",
        ) < 2
        or (hours.get("first_to_last_change") or 0) <= 0
        or (share.get("first_to_last_change") or 0) <= 0
        or not _consistent_direction(profile, "independent_study_hours")
        or not _consistent_direction(profile, "independent_study_share")
    ):
        return None
    weeks = set(_valid_weeks(profile, "independent_study_hours"))
    weeks.update(_valid_weeks(profile, "independent_study_share"))
    why = (
        "Independent study hours and share increased across the available "
        "observations. "
        + _series_text(
            profile,
            "independent_study_hours",
            "Independent Study Hours",
        )
        + " "
        + _series_text(
            profile,
            "independent_study_share",
            "Independent Study Share",
        )
    )
    return _match(
        profile,
        why=why,
        indicators=("Independent Study Hours", "Independent Study Share"),
        weeks=weeks,
        consistency=1.0,
    )


def _match_changing_behaviour(profile: dict[str, Any]) -> RuleMatch | None:
    if not _has_longitudinal_evidence(profile):
        return None
    states = [
        state
        for state in _states(profile)
        if state.get("pattern_state") == "Study Behaviour Changing"
        and EVIDENCE_RANK.get(state.get("evidence_level"), 0)
        >= EVIDENCE_RANK["Moderate Evidence"]
    ]
    candidates = [
        change
        for state in states
        for change in state.get("week_changes", [])
        if change.get("substantial_change") is True
        and change.get("to_week") == change.get("from_week", -2) + 1
    ]
    distinct_transitions = {
        (change["from_week"], change["to_week"])
        for change in candidates
    }
    if len(distinct_transitions) < 2:
        return None
    change = candidates[-1]
    labels = {
        "ai_study_hours": "AI Study Hours",
        "independent_study_hours": "Independent Study Hours",
        "total_study_hours": "Total Study Hours",
        "ai_study_share": "AI Study Share",
        "independent_study_share": "Independent Study Share",
        "prompt_frequency": "Prompt Frequency",
    }
    indicator = str(change["indicator"])
    label = labels.get(indicator, indicator)
    weeks = set(_valid_weeks(profile, indicator))
    weeks.update((int(change["from_week"]), int(change["to_week"])))
    previous_value = change["previous_value"]
    current_value = change["current_value"]
    why = (
        f"{label} changed from {previous_value} to {current_value} between "
        f"Week {change['from_week']:02d} and Week {change['to_week']:02d}; "
        "this change exceeded the existing empirical substantial-change "
        "reference. Other observed weeks are included in the longitudinal "
        "profile and are not replaced by this single interval."
    )
    consistency = _latest_prefix_trends(profile).get(indicator, {}).get(
        "direction_consistency_ratio"
    )
    return _match(
        profile,
        why=why,
        indicators=(label,),
        weeks=weeks,
        consistency=float(consistency) if consistency is not None else None,
        additional_limitations=(
            "The empirical change reference is dataset-relative, not a validated educational threshold.",
        ),
    )


LONGITUDINAL_RECOMMENDATION_RULES = (
    LongitudinalRecommendationRule(
        recommendation_id="increasing-ai-assisted-study",
        category="increasing_ai_assisted_study",
        title="Try an independent-first approach",
        action=(
            "You could try an independent first attempt on a selected task, "
            "then use GenAI for a specific explanation or feedback."
        ),
        trigger_condition=(
            "The latest longitudinal state is AI-Assisted Study Increasing; "
            "AI Study Share has a consistent positive trend and Independent "
            "Study Share a consistent negative trend, each across at least "
            "four valid weeks, with at least two observed adjacent-week changes "
            "and corroborating increase in AI Study Hours or Prompt Frequency."
        ),
        required_evidence=(
            "At least four valid observations for both shares.",
            "At least two increasing exact adjacent-week changes in AI share and two decreasing changes in independent share.",
            "At least four valid observations and a consistent increase in AI Study Hours or Prompt Frequency.",
            "Moderate or Stronger Evidence from the longitudinal profile.",
        ),
        priority="medium",
        limitations=(
            "The two share measures are mathematical complements.",
            "The observation is descriptive and does not imply dependence on AI.",
        ),
        goal_ids=("independent_first", "focused_genai"),
        evaluator=_match_ai_share_increase,
    ),
    LongitudinalRecommendationRule(
        recommendation_id="increasing-prompt-frequency",
        category="increasing_prompt_frequency",
        title="Use GenAI in shorter, more purposeful interactions",
        action=(
            "Consider pausing to name the specific help you need before "
            "starting another GenAI interaction."
        ),
        trigger_condition=(
            "Prompt Frequency has a consistent positive trend across at least "
            "four valid weeks and at least one exact adjacent-week increase "
            "exceeds the existing empirical substantial-change reference; at "
            "least two exact adjacent-week increases and a prompt-supported "
            "longitudinal state are required."
        ),
        required_evidence=(
            "At least four valid prompt-frequency observations.",
            "Consistent positive direction across observed adjacent weeks.",
            "At least two positive exact adjacent-week changes and a pattern state that supports prompt frequency.",
            "At least one substantial increase under the pre-existing empirical reference.",
        ),
        priority="medium",
        limitations=(
            "Prompt counts do not measure prompt quality, usefulness, or learning.",
        ),
        goal_ids=("focused_genai", "weekly_reflection"),
        evaluator=_match_prompt_frequency_increase,
    ),
    LongitudinalRecommendationRule(
        recommendation_id="variable-total-study-time",
        category="variable_study_time",
        title="Experiment with a steadier weekly study schedule",
        action=(
            "You could choose a realistic weekly study time and review "
            "whether that routine fits your workload."
        ),
        trigger_condition=(
            "The longitudinal state is Inconsistent Study Behaviour because "
            "Total Study Hours show at least two observed direction reversals."
        ),
        required_evidence=(
            "At least four valid total-study-hour observations.",
            "At least two direction reversals on exact adjacent-week comparisons.",
            "Moderate or Stronger Evidence from the longitudinal profile.",
        ),
        priority="medium",
        limitations=(
            "Changing hours do not establish that a schedule will improve outcomes.",
        ),
        goal_ids=("consistent_schedule", "weekly_reflection"),
        evaluator=_match_variable_study_time,
    ),
    LongitudinalRecommendationRule(
        recommendation_id="workload-associated-change",
        category="workload_associated_change",
        title="Break a high-workload period into smaller study sessions",
        action=(
            "Consider dividing one high-workload task into smaller sessions "
            "and choosing where independent practice or targeted AI support fits."
        ),
        trigger_condition=(
            "Reported workload increases on an exact adjacent-week pair and "
            "a substantial study/prompt change or productivity-category change "
            "is observed in that same pair."
        ),
        required_evidence=(
            "Both workload and study/productivity endpoints are observed in the same consecutive weeks.",
            "A study/prompt change meets the existing empirical reference, or perceived productivity changes.",
            "At least Moderate Evidence from the available longitudinal history.",
        ),
        priority="high",
        limitations=(
            "Workload and study behaviour are observed together; causality is not established.",
            "Perceived productivity is self-reported.",
        ),
        goal_ids=("consistent_schedule", "weekly_reflection"),
        evaluator=_match_workload_change,
    ),
    LongitudinalRecommendationRule(
        recommendation_id="stable-study-balance",
        category="stable_balanced_study_behaviour",
        title="Continue reviewing your study balance",
        action=(
            "If this approach fits your tasks, you could continue it and "
            "review the balance periodically."
        ),
        trigger_condition=(
            "The latest state is Balanced and Consistent, supported by at "
            "least four valid observations for both study shares."
        ),
        required_evidence=(
            "At least four valid observations for AI and independent study shares.",
            "Available empirical share-change assessments show no substantial change.",
            "Moderate or Stronger Evidence from the longitudinal profile.",
        ),
        priority="low",
        limitations=(
            "Balanced is descriptive, not an ideal target or a 50/50 threshold.",
        ),
        goal_ids=("review_study_balance", "weekly_reflection"),
        evaluator=_match_balanced_study,
    ),
    LongitudinalRecommendationRule(
        recommendation_id="increasing-independent-study",
        category="increasing_independent_study",
        title="Build on your independent study approach",
        action=(
            "You could continue attempting selected tasks independently "
            "before seeking AI assistance, then use feedback to check your understanding."
        ),
        trigger_condition=(
            "The latest state is Independent Study Increasing, with consistent "
            "positive trends in independent-study hours and share across at "
            "least four valid weeks."
        ),
        required_evidence=(
            "At least four valid observations for independent hours and share.",
            "Consistent positive first-to-last and weekly directions.",
            "Moderate or Stronger Evidence from the longitudinal profile.",
        ),
        priority="low",
        limitations=(
            "Increasing independent study does not show that one study mode is always preferable.",
        ),
        goal_ids=("independent_first", "weekly_reflection"),
        evaluator=_match_independent_increase,
    ),
    LongitudinalRecommendationRule(
        recommendation_id="changing-study-behaviour",
        category="changing_study_behaviour",
        title="Review what changed and choose one small experiment",
        action=(
            "Consider reviewing the weeks where study behaviour changed and "
            "choosing one approach to try or maintain next week."
        ),
        trigger_condition=(
            "A Study Behaviour Changing state is supported by a substantial "
            "observed adjacent-week change across at least two distinct "
            "consecutive-week intervals and Moderate or Stronger Evidence."
        ),
        required_evidence=(
            "Substantial changes on at least two exact adjacent-week pairs.",
            "The relevant measure has multiple observed weeks.",
            "Moderate or Stronger Evidence from the longitudinal profile.",
        ),
        priority="medium",
        limitations=(
            "A substantial change is a dataset-relative flag and is not inherently positive or negative.",
        ),
        goal_ids=("weekly_reflection",),
        evaluator=_match_changing_behaviour,
    ),
)


def _available_goals(
    rule: LongitudinalRecommendationRule,
) -> list[dict[str, str]]:
    return [
        {"goal_id": goal_id, "text": GOAL_LIBRARY[goal_id]}
        for goal_id in rule.goal_ids
    ]


def _make_recommendation(
    rule: LongitudinalRecommendationRule,
    match: RuleMatch,
    profile: dict[str, Any],
) -> dict[str, Any]:
    evidence_level = _evidence_level_for_match(profile, match.weeks)
    missing_weeks = profile.get("missing_weeks", [])
    missing_limitations = (
        (
            "Trajectory incomplete: "
            + ", ".join(f"Week {int(week):02d}" for week in missing_weeks)
            + " remains unobserved; no value was imputed.",
        )
        if profile.get("trajectory_status") != "complete"
        else ()
    )
    limitations = list(
        dict.fromkeys(
            (
                *BASE_LIMITATIONS,
                *rule.limitations,
                *match.additional_limitations,
                *missing_limitations,
            )
        )
    )
    return {
        "recommendation_id": rule.recommendation_id,
        "category": rule.category,
        "title": rule.title,
        "action": rule.action,
        "why_this_was_suggested": match.why,
        "supporting_indicators": list(match.indicators),
        "supporting_weeks": [f"Week {week:02d}" for week in match.weeks],
        "evidence_level": evidence_level,
        "evidence_basis": list(match.evidence_basis),
        "priority": rule.priority.capitalize(),
        "ranking_relevance": _ranking_relevance(rule, profile),
        "ranking_actionability": rule.priority.capitalize(),
        "trigger_condition": rule.trigger_condition,
        "required_evidence": list(rule.required_evidence),
        "limitations": limitations,
        "next_week_goal_options": _available_goals(rule),
        "_evidence_rank": EVIDENCE_RANK[evidence_level],
        "_consistency_rank": (
            match.consistency
            if match.consistency is not None
            else -1.0
        ),
        "_relevance_rank": _ranking_relevance_rank(rule, profile),
        "_priority_rank": PRIORITY_RANK[rule.priority],
        "_rule_order": LONGITUDINAL_RECOMMENDATION_RULES.index(rule),
    }


def _ranking_relevance_rank(
    rule: LongitudinalRecommendationRule,
    profile: dict[str, Any],
) -> int:
    current = _current_state(profile)
    if current is None:
        return 0
    if (
        rule.recommendation_id == "increasing-prompt-frequency"
        and any(
            indicator in {"Prompt Frequency", "prompt_frequency"}
            for indicator in current.get("supporting_indicators", [])
        )
    ):
        return 2
    pattern_for_rule = {
        "increasing-ai-assisted-study": "AI-Assisted Study Increasing",
        "variable-total-study-time": "Inconsistent Study Behaviour",
        "workload-associated-change": "Workload-Associated Change",
        "stable-study-balance": "Balanced and Consistent",
        "increasing-independent-study": "Independent Study Increasing",
        "changing-study-behaviour": "Study Behaviour Changing",
    }
    if current.get("pattern_state") == pattern_for_rule.get(
        rule.recommendation_id
    ):
        return 2
    if any(
        state.get("pattern_state") == pattern_for_rule.get(
            rule.recommendation_id
        )
        for state in _states(profile)
    ):
        return 1
    return 0


def _ranking_relevance(
    rule: LongitudinalRecommendationRule,
    profile: dict[str, Any],
) -> str:
    rank = _ranking_relevance_rank(rule, profile)
    return {
        2: "Directly aligned with the latest observed pattern state",
        1: "Supported by an earlier observed pattern state",
        0: "Supported by longitudinal indicators; not the latest pattern state",
    }[rank]


def _insufficient_response(profile: dict[str, Any]) -> dict[str, Any]:
    observed_weeks = _observed_weeks(profile)
    missing_weeks = profile.get("missing_weeks", [])
    if not isinstance(missing_weeks, list):
        missing_weeks = []
    additional = (
        "Continue recording the weekly study-hour split, prompt frequency, "
        "workload, perceived productivity, learning activities, and study methods."
        if len(observed_weeks) < 4
        else
        "Continue recording the same measures in future weeks so a supported "
        "pattern can be distinguished from a single change."
    )
    if missing_weeks:
        additional += (
            " Missing weeks are not reconstructed; only future actual "
            "observations can add coverage."
        )
    return {
        "status": "insufficient_evidence",
        "message": "Not enough evidence for a personalised recommendation yet.",
        "recommendations": [],
        "additional_information_that_would_help": additional,
        "observed_weeks": [f"Week {week:02d}" for week in observed_weeks],
        "missing_weeks": [f"Week {int(week):02d}" for week in missing_weeks],
        "student_ui_exposure": False,
        "instructor_access": False,
        "ml_clusters_used": False,
    }


def generate_longitudinal_recommendations(
    participant_profile: dict[str, Any],
) -> dict[str, Any]:
    """Recommend optional actions from one participant's longitudinal profile.

    The input is one item from ``participant_pattern_evolution``. Identifiers
    and exploratory ML fields are not read or returned.
    """
    if not isinstance(participant_profile, dict):
        raise TypeError("A single participant longitudinal profile is required.")
    if not isinstance(participant_profile.get("indicator_summaries"), dict):
        raise ValueError("The profile is missing indicator_summaries.")

    if not _has_longitudinal_evidence(participant_profile):
        return _insufficient_response(participant_profile)

    recommendations = []
    for rule in LONGITUDINAL_RECOMMENDATION_RULES:
        match = rule.evaluator(participant_profile)
        if match is not None:
            recommendations.append(
                _make_recommendation(rule, match, participant_profile)
            )
    if not recommendations:
        return _insufficient_response(participant_profile)

    recommendations.sort(
        key=lambda item: (
            -item["_evidence_rank"],
            -item["_consistency_rank"],
            -item["_relevance_rank"],
            item["_priority_rank"],
            item["_rule_order"],
        )
    )
    selected = recommendations[:MAX_RECOMMENDATIONS]
    for item in selected:
        for key in (
            "_evidence_rank",
            "_consistency_rank",
            "_relevance_rank",
            "_priority_rank",
            "_rule_order",
        ):
            item.pop(key)
    return {
        "status": "available",
        "recommendations": selected,
        "student_ui_exposure": False,
        "instructor_access": False,
        "ml_clusters_used": False,
        "ranking_basis": [
            "Evidence Level",
            "cross-week direction consistency when measurable",
            "alignment with latest or earlier observed pattern states",
            "predefined action priority",
        ],
        "trajectory_status": participant_profile.get(
            "trajectory_status",
            "incomplete",
        ),
        "missing_weeks": [
            f"Week {int(week):02d}"
            for week in participant_profile.get("missing_weeks", [])
        ],
        "recommendation_limit": MAX_RECOMMENDATIONS,
    }


def recommendation_rule_manifest() -> list[dict[str, Any]]:
    """Return the deterministic rule mapping for research review."""
    return [
        {
            "recommendation_id": rule.recommendation_id,
            "category": rule.category,
            "trigger_condition": rule.trigger_condition,
            "required_evidence": list(rule.required_evidence),
            "action": rule.action,
            "priority": rule.priority.capitalize(),
            "limitations": list(rule.limitations),
        }
        for rule in LONGITUDINAL_RECOMMENDATION_RULES
    ]
