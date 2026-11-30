"""Deterministic, explainable rules for personal study reflection."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecommendationRule:
    """A rule evaluates one profile and returns a recommendation or None."""

    rule_id: str
    evaluate: Callable[[dict[str, Any]], dict[str, Any] | None]


# Operational display thresholds only; they are not validated educational cut-offs.
AI_SHARE_CHANGE_THRESHOLD_PP = 5.0
STABLE_SHARE_CHANGE_THRESHOLD_PP = 5.0
BALANCED_SHARE_MIN_PERCENT = 35.0
BALANCED_SHARE_MAX_PERCENT = 65.0
PROMPT_HISTORY_MIN_WEEKS = 3
PROMPT_HISTORY_QUANTILE = 0.75
VERY_LOW_PROMPT_DETAIL_MAX = 2


def _history(profile: dict) -> list[dict]:
    return [
        week for week in profile.get("weekly", [])
        if week.get("ai_study_share") is not None
    ]


def _latest(profile: dict) -> dict:
    return profile.get("latest", {})


def _share_change(profile: dict) -> float | None:
    change = _latest(profile).get("change_in_ai_study_share")
    return float(change) if change is not None else None


def _increase_with_declining_independent(profile: dict) -> dict | None:
    history = _history(profile)
    change = _share_change(profile)
    latest = _latest(profile)
    if (
        len(history) < 2
        or change is None
        or change <= AI_SHARE_CHANGE_THRESHOLD_PP
        or (
            _latest(profile).get("workload_pressure") == "High"
        )
    ):
        return None

    previous_week = latest.get("previous_available_week", "previous available week")
    return {
        "category": "increasing_ai_assisted_study",
        "title": "Plan a brief independent-first step",
        "guidance": (
            "Consider trying the task independently first, then using GenAI "
            "for clarification, feedback, or checking your reasoning."
        ),
        "reason": (
            f"From {previous_week} to {latest.get('study_week', 'your latest week')}, "
            f"your AI Study Share changed by {change:.1f} percentage points, "
            "increasing, "
            "and your Independent Study Share decreased by the same amount. "
            "The 5-point trigger is an operational dashboard threshold, not "
            "a validated learning cutoff."
        ),
        "trigger_condition": (
            "At least two valid study-share observations are available and "
            "AI Study Share increased by more than 5 percentage points from "
            "the previous available valid week."
        ),
        "source_id": "roediger-karpicke-2006",
        "priority": "medium",
        "applicable_user_pattern": (
            "increasing AI-assisted study; decreasing independent study"
        ),
    }


def _high_prompt_frequency(profile: dict) -> dict | None:
    history = _history(profile)
    latest = _latest(profile)
    if len(history) < PROMPT_HISTORY_MIN_WEEKS:
        return None
    prior_counts = [
        float(week["prompt_frequency"])
        for week in history[:-1]
        if week.get("prompt_frequency") is not None
    ]
    current_count = latest.get("prompt_frequency")
    if len(prior_counts) < PROMPT_HISTORY_MIN_WEEKS or current_count is None:
        return None

    import numpy as np

    prior_q3 = float(np.quantile(prior_counts, PROMPT_HISTORY_QUANTILE))
    if float(current_count) <= prior_q3:
        return None
    return {
        "category": "high_prompt_frequency",
        "title": "Pause and check what each prompt is helping you do",
        "guidance": (
            "Your prompt count is above your prior-week pattern. You may want "
            "to pause before another prompt, try recalling or outlining the "
            "next step yourself, and then use GenAI for a specific check."
        ),
        "reason": (
            f"You recorded {int(current_count)} prompts in "
            f"{latest.get('study_week', 'your latest week')}, above your "
            f"previous-weeks' 75th-percentile reference of {prior_q3:.1f}. "
            "This is a personal tracking signal, not a validated risk cutoff."
        ),
        "trigger_condition": (
            "At least three previous valid study weeks are available and "
            "the latest prompt count is above the 75th percentile of those "
            "previous weeks."
        ),
        "source_id": "risko-gilbert-2016",
        "priority": "medium",
        "applicable_user_pattern": "prompt frequency above personal history",
    }


def _very_low_prompt_detail(profile: dict) -> dict | None:
    latest = _latest(profile)
    rating = latest.get("prompt_detail")
    if rating is None or int(rating) > VERY_LOW_PROMPT_DETAIL_MAX:
        return None
    return {
        "category": "very_low_prompt_detail",
        "title": "Try a more specific prompt as a small experiment",
        "guidance": (
            "For one task, state your goal, the relevant context, and what "
            "kind of help you want. Then check the explanation against your "
            "course materials and note whether it was useful."
        ),
        "reason": (
            f"You rated prompt detail {int(rating)} out of 5 in "
            f"{latest.get('study_week', 'your latest week')}. Ratings 1-2 "
            "are grouped as low for reflection; this is not a validated "
            "educational cutoff."
        ),
        "trigger_condition": (
            "The latest self-reported prompt-detail rating is 1 or 2 on "
            "the 1-5 scale."
        ),
        "source_id": "zimmerman-2002",
        "priority": "low",
        "applicable_user_pattern": "low self-reported prompt detail",
    }


def _high_workload_with_ai_increase(profile: dict) -> dict | None:
    latest = _latest(profile)
    change = _share_change(profile)
    if (
        len(_history(profile)) < 2
        or latest.get("workload_pressure") != "High"
        or change is None
        or change <= AI_SHARE_CHANGE_THRESHOLD_PP
    ):
        return None
    return {
        "category": "high_workload_with_increased_ai_use",
        "title": "Make a small plan for a high-pressure week",
        "guidance": (
            "Consider breaking one task into a short independent attempt, a "
            "specific question for GenAI, and a final check against your "
            "course materials. Choose the sequence that fits your task."
        ),
        "reason": (
            f"You reported High workload pressure in "
            f"{latest.get('study_week', 'your latest week')} and your AI Study "
            f"Share changed by {change:.1f} percentage points, increasing from the "
            "previous available valid week. This co-occurrence does not show "
            "that workload caused the change. The 5-point trigger is an "
            "operational dashboard threshold, not a validated learning cutoff."
        ),
        "trigger_condition": (
            "The latest workload rating is High and AI Study Share increased "
            "by more than 5 percentage points from a previous valid week."
        ),
        "source_id": "zimmerman-2002",
        "priority": "high",
        "applicable_user_pattern": "high workload; increasing AI-assisted study",
    }


def _stable_balanced_study(profile: dict) -> dict | None:
    latest = _latest(profile)
    history = _history(profile)
    change = _share_change(profile)
    share = latest.get("ai_study_share")
    if (
        len(history) < 2
        or change is None
        or abs(change) > STABLE_SHARE_CHANGE_THRESHOLD_PP
        or share is None
        or not BALANCED_SHARE_MIN_PERCENT
        <= float(share)
        <= BALANCED_SHARE_MAX_PERCENT
    ):
        return None
    return {
        "category": "stable_balanced_study_behaviour",
        "title": "Keep checking whether your study split fits the task",
        "guidance": (
            "Your recent study-share pattern has been steady and within the "
            "dashboard's broad 35-65% range. If it is working for you, "
            "consider keeping a short retrieval attempt and using support "
            "where it adds value."
        ),
        "reason": (
            f"Your latest AI Study Share is {float(share):.1f}% and changed "
            f"by {change:.1f} percentage points from the previous available "
            "valid week. The 35-65% band is a descriptive dashboard rule, "
            "not a research-validated ideal balance."
        ),
        "trigger_condition": (
            "At least two valid study-share observations are available; the "
            "latest AI Study Share is 35-65% and changed by no more than "
            "5 percentage points."
        ),
        "source_id": "dunlosky-2013",
        "priority": "low",
        "applicable_user_pattern": "stable study-share pattern within the descriptive band",
    }


def _increasing_independent_study(profile: dict) -> dict | None:
    history = _history(profile)
    change = _share_change(profile)
    latest = _latest(profile)
    if (
        len(history) < 2
        or change is None
        or change >= -AI_SHARE_CHANGE_THRESHOLD_PP
    ):
        return None
    return {
        "category": "increasing_independent_study",
        "title": "Build on your increased independent study time",
        "guidance": (
            "A useful next step may be to use retrieval practice: try "
            "explaining or recalling the key idea before checking notes or "
            "asking GenAI, then use feedback to find gaps."
        ),
        "reason": (
            f"From {latest.get('previous_available_week', 'your previous week')} "
            f"to {latest.get('study_week', 'your latest week')}, your "
            f"Independent Study Share increased by {abs(change):.1f} "
            "percentage points. The 5-point trigger is an operational "
            "dashboard threshold, not a validated learning cutoff."
        ),
        "trigger_condition": (
            "At least two valid study-share observations are available and "
            "AI Study Share decreased by more than 5 percentage points from "
            "the previous available valid week."
        ),
        "source_id": "roediger-karpicke-2006",
        "priority": "medium",
        "applicable_user_pattern": "increasing independent study",
    }


def _insufficient_evidence(profile: dict) -> dict | None:
    history = _history(profile)
    if len(history) >= 2 and _share_change(profile) is not None:
        return None
    return {
        "category": "insufficient_evidence",
        "title": "Keep recording weekly check-ins before reading a trend",
        "guidance": (
            "Consider adding another weekly check-in. Until two valid "
            "study-share observations are available, the dashboard will "
            "avoid interpreting change over time."
        ),
        "reason": (
            f"There are {len(history)} valid study-share observation(s) "
            "available, so a week-to-week pattern cannot yet be assessed."
        ),
        "trigger_condition": (
            "Fewer than two valid study-share observations are available, "
            "or no comparison with a previous valid observation can be made."
        ),
        "source_id": "zimmerman-2002",
        "priority": "high",
        "applicable_user_pattern": "insufficient longitudinal evidence",
    }


RECOMMENDATION_RULES: tuple[RecommendationRule, ...] = (
    RecommendationRule("high-workload-ai-increase", _high_workload_with_ai_increase),
    RecommendationRule("increasing-ai-share", _increase_with_declining_independent),
    RecommendationRule("increasing-independent-study", _increasing_independent_study),
    RecommendationRule("high-prompt-frequency", _high_prompt_frequency),
    RecommendationRule("very-low-prompt-detail", _very_low_prompt_detail),
    RecommendationRule("stable-balanced-study", _stable_balanced_study),
    RecommendationRule("insufficient-evidence", _insufficient_evidence),
)

PERSONAL_REFLECTION_RULES: tuple[RecommendationRule, ...] = ()
