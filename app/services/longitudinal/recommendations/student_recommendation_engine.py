"""Progressive, evidence-linked study recommendations for student records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from app.services.longitudinal.recommendations.longitudinal_recommendation_engine import (
    GOAL_LIBRARY,
)

MAX_RECOMMENDATIONS = 3

INDICATOR_LABELS = {
    "ai_study_hours": "AI-assisted study hours",
    "independent_study_hours": "Independent study hours",
    "ai_study_share": "AI Study Share",
    "independent_study_share": "Independent Study Share",
    "total_study_hours": "Total study time",
    "ai_sessions": "AI-supported study sessions",
    "prompt_frequency": "Prompt frequency",
    "prompt_purpose": "Prompt purpose",
    "prompt_detail": "Self-reported prompt-detail rating",
    "follow_up_prompt_behaviour": "Follow-up prompt behaviour",
    "learning_activity": "Learning activity",
    "study_methods": "Study methods",
    "workload_pressure": "Reported workload",
    "perceived_productivity": "Perceived productivity",
}


@dataclass(frozen=True)
class CandidateMatch:
    """Observed evidence that supports one recommendation candidate."""

    indicators: tuple[str, ...]
    weeks: tuple[int, ...]
    primary_signals: int
    corroborating_dimensions: tuple[str, ...]
    repeated_changes: int
    why: str
    evidence_level: str
    evidence_basis: tuple[str, ...]
    support_values: dict[str, Any]


@dataclass(frozen=True)
class RecommendationDefinition:
    recommendation_id: str
    category: str
    title: str
    action: str
    focus_dimension: str
    expected_purpose: str
    priority: str
    suitable_behaviour_states: tuple[str, ...]
    evidence_requirements: tuple[str, ...]
    contraindications: tuple[str, ...]
    goal_ids: tuple[str, ...]
    evaluator: Callable[[dict[str, Any]], CandidateMatch | None]


def _observed_weeks(profile: dict[str, Any]) -> list[dict[str, Any]]:
    weeks = profile.get("chronological_weeks", [])
    if not isinstance(weeks, list):
        return []
    return sorted(
        [
            week for week in weeks
            if (
                isinstance(week, dict)
                and week.get("observed") is True
                and isinstance(week.get("values"), dict)
            )
        ],
        key=lambda week: int(week.get("study_week", 0)),
    )


def _value(week: dict[str, Any] | None, key: str) -> Any:
    if week is None:
        return None
    values = week.get("values")
    return values.get(key) if isinstance(values, dict) else None


def _label_week(week: int) -> str:
    return f"Week {week:02d}"


def _evidence_level(weeks: tuple[int, ...]) -> str:
    if len(weeks) == 1:
        return "Baseline Evidence"
    if len(weeks) == 2:
        return "Limited Evidence"
    if len(weeks) >= 4:
        return "Longitudinal Evidence"
    return "Developing Evidence"


def _series(
    profile: dict[str, Any],
    indicator: str,
) -> list[tuple[int, Any]]:
    return [
        (int(week["study_week"]), _value(week, indicator))
        for week in _observed_weeks(profile)
        if _value(week, indicator) is not None
    ]


def _adjacent_changes(
    profile: dict[str, Any],
    indicator: str,
) -> list[tuple[int, int, float]]:
    values = _series(profile, indicator)
    changes = []
    for (from_week, previous), (to_week, current) in zip(values, values[1:]):
        if to_week == from_week + 1 and isinstance(previous, (int, float)) and isinstance(
            current, (int, float)
        ):
            changes.append((from_week, to_week, float(current) - float(previous)))
    return changes


def _format_observed(value: Any, indicator: str) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if indicator.endswith("_share"):
            return f"{float(value):.1f}%"
        if indicator in {"ai_study_hours", "independent_study_hours", "total_study_hours"}:
            return f"{float(value):.1f} hours"
        return f"{float(value):g}"
    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item) for item in value)
    return str(value)


def _match(
    profile: dict[str, Any],
    *,
    indicators: tuple[str, ...],
    primary_signals: int,
    corroborating_dimensions: tuple[str, ...],
    why: str,
    supporting_values: dict[str, Any],
    repeated_changes: int = 0,
    weeks: tuple[int, ...] | None = None,
) -> CandidateMatch:
    available_weeks = {
        int(week["study_week"]) for week in _observed_weeks(profile)
    }
    evidence_weeks = (
        tuple(sorted(set(weeks) & available_weeks))
        if weeks is not None
        else tuple(sorted(available_weeks)[-1:])
    )
    observed_count = len(_observed_weeks(profile))
    basis = ["reported weekly values"]
    if observed_count == 1:
        basis.append(
            "Week 01 baseline profile"
            if evidence_weeks == (1,)
            else "one available baseline week"
        )
    if len(evidence_weeks) > 1:
        basis.append("only the listed observed weeks")
    if repeated_changes:
        basis.append(f"{repeated_changes} observed adjacent-week changes in the same direction")
    return CandidateMatch(
        indicators=indicators,
        weeks=evidence_weeks,
        primary_signals=primary_signals,
        corroborating_dimensions=corroborating_dimensions,
        repeated_changes=repeated_changes,
        why=why,
        evidence_level=_evidence_level(evidence_weeks),
        evidence_basis=tuple(basis),
        support_values=supporting_values,
    )


def _latest_pair(profile: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    weeks = _observed_weeks(profile)
    if len(weeks) < 2:
        return None
    previous, latest = weeks[-2], weeks[-1]
    if int(latest["study_week"]) != int(previous["study_week"]) + 1:
        return None
    return previous, latest


def _match_independent_first(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    ai_share = _value(latest, "ai_study_share")
    independent_share = _value(latest, "independent_study_share")
    if (
        ai_share is None
        or independent_share is None
        or float(ai_share) <= float(independent_share)
    ):
        return None
    prompt_detail = _value(latest, "prompt_detail")
    productivity = _value(latest, "perceived_productivity")
    corroborating_values = {}
    corroborating_indicators = []
    corroborating_dimensions = []
    if isinstance(prompt_detail, (int, float)) and prompt_detail <= 2:
        corroborating_values["prompt_detail"] = prompt_detail
        corroborating_indicators.append(
            "Self-reported prompt-detail rating"
        )
        corroborating_dimensions.append("prompt self-rating")
    if productivity in {"Very unproductive", "Somewhat unproductive"}:
        corroborating_values["perceived_productivity"] = productivity
        corroborating_indicators.append("Perceived productivity")
        corroborating_dimensions.append("self-reported productivity")
    if not corroborating_values:
        return None
    values = {
        "ai_study_share": ai_share,
        "independent_study_share": independent_share,
        **corroborating_values,
    }
    evidence_weeks = (int(latest["study_week"]),)
    detail = (
        f"In {_label_week(int(latest['study_week']))}, reported AI Study Share "
        f"was {_format_observed(ai_share, 'ai_study_share')} and Independent "
        f"Study Share was {_format_observed(independent_share, 'independent_study_share')}. "
    )
    if prompt_detail in corroborating_values:
        detail += (
            f"You also rated prompt detail "
            f"{_format_observed(prompt_detail, 'prompt_detail')} out of 5. "
        )
    if productivity in corroborating_values:
        detail += (
            f"You also reported {productivity.lower()} perceived productivity. "
        )
    detail += (
        "If useful, try one independent-first task and reflect on the experience. "
        "These co-occurring self-reports do not show that one caused the other "
        "or that AI-assisted study is harmful."
    )
    return _match(
        profile,
        indicators=(
            "AI Study Share",
            "Independent Study Share",
            *corroborating_indicators,
        ),
        primary_signals=1,
        corroborating_dimensions=(
            "study-time allocation",
            *corroborating_dimensions,
        ),
        why=detail,
        supporting_values=values,
        weeks=evidence_weeks,
    )


def _match_independent_dominant(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    ai_share = _value(latest, "ai_study_share")
    independent_share = _value(latest, "independent_study_share")
    if (
        ai_share is None
        or independent_share is None
        or float(independent_share) <= float(ai_share)
    ):
        return None
    return _match(
        profile,
        indicators=("Independent Study Share", "AI Study Share"),
        primary_signals=1,
        corroborating_dimensions=("study-time allocation",),
        why=(
            f"In {_label_week(int(latest['study_week']))}, more of your "
            "reported study time was independent than AI-assisted. This "
            "describes your current balance; it does not mean you need to "
            "increase AI use."
        ),
        supporting_values={
            "independent_study_share": independent_share,
            "ai_study_share": ai_share,
        },
    )


def _match_balanced_share(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    share = _value(latest, "ai_study_share")
    independent = _value(latest, "independent_study_share")
    if (
        share is None
        or independent is None
        or (
            float(share) != float(independent)
            and latest.get("pattern_state") != "Balanced and Consistent"
        )
    ):
        return None
    return _match(
        profile,
        indicators=("AI Study Share", "Independent Study Share"),
        primary_signals=1,
        corroborating_dimensions=("study-time allocation",),
        why=(
            f"In {_label_week(int(latest['study_week']))}, AI Study Share was "
            f"{_format_observed(share, 'ai_study_share')} and Independent "
            f"Study Share was {_format_observed(independent, 'independent_study_share')}. "
            "This is an observed descriptive balance, not an ideal or target."
        ),
        supporting_values={
            "ai_study_share": share,
            "independent_study_share": independent,
        },
    )


def _match_increasing_ai_share(profile: dict[str, Any]) -> CandidateMatch | None:
    changes = _adjacent_changes(profile, "ai_study_share")
    positive = [(start, end, change) for start, end, change in changes if change > 0]
    if len(positive) < 2:
        return None
    series = _series(profile, "ai_study_share")
    independent_series = _series(profile, "independent_study_share")
    latest = series[-1][1]
    evidence_weeks = tuple(sorted({
        week for week, _ in (*series, *independent_series)
    }))
    return _match(
        profile,
        indicators=("AI Study Share", "Independent Study Share"),
        primary_signals=1,
        corroborating_dimensions=("repeated week-to-week change",),
        why=(
            "AI Study Share increased across at least two observed consecutive-week "
            "comparisons. The available values are "
            + " → ".join(
                f"{_label_week(week)} {_format_observed(value, 'ai_study_share')}"
                for week, value in series
            )
            + ". This does not establish that the change is harmful or caused by any factor."
            + (
                " Observed Independent Study Share: "
                + " → ".join(
                    f"{_label_week(week)} {_format_observed(value, 'independent_study_share')}"
                    for week, value in independent_series
                )
                + "."
                if independent_series
                else ""
            )
        ),
        supporting_values={
            "ai_study_share": latest,
            "independent_study_share": (
                independent_series[-1][1] if independent_series else None
            ),
        },
        repeated_changes=min(len(positive), 2),
        weeks=evidence_weeks,
    )


def _match_workload(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    workload = _value(latest, "workload_pressure")
    if workload != "High":
        return None
    values = {"workload_pressure": workload}
    indicators = ["Reported workload"]
    dimensions: list[str] = []
    pair = _latest_pair(profile)
    if pair:
        previous, current = pair
        previous_hours = _value(previous, "total_study_hours")
        current_hours = _value(current, "total_study_hours")
        if previous_hours is not None and current_hours is not None:
            values["total_study_hours"] = current_hours
            indicators.append("Total study time")
            dimensions.append("study-time change")
    evidence_weeks = (
        (int(pair[0]["study_week"]), int(pair[1]["study_week"]))
        if pair and "total_study_hours" in values
        else (int(latest["study_week"]),)
    )
    time_change = ""
    if pair and "total_study_hours" in values:
        previous, current = pair
        time_change = (
            f" Total recorded study time changed from "
            f"{_format_observed(_value(previous, 'total_study_hours'), 'total_study_hours')} "
            f"in {_label_week(int(previous['study_week']))} to "
            f"{_format_observed(_value(current, 'total_study_hours'), 'total_study_hours')} "
            f"in {_label_week(int(current['study_week']))}; this co-occurrence "
            "does not show that workload caused the change."
        )
    return _match(
        profile,
        indicators=tuple(indicators),
        primary_signals=1,
        corroborating_dimensions=tuple(dimensions),
        why=(
            f"You reported High workload in {_label_week(int(latest['study_week']))}."
            + (
                time_change
                if dimensions
                else " This is a one-week report, not a workload trend."
            )
        ),
        supporting_values=values,
        weeks=evidence_weeks,
    )


def _match_productivity_reflection(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    productivity = _value(latest, "perceived_productivity")
    if productivity not in {"Very unproductive", "Somewhat unproductive"}:
        return None
    values = {"perceived_productivity": productivity}
    indicators = ["Perceived productivity"]
    methods = _value(latest, "study_methods")
    if methods:
        indicators.append("Study methods")
        values["study_methods"] = methods
    methods_detail = (
        " Your reported study methods were "
        + _format_observed(methods, "study_methods")
        + "."
        if methods
        else ""
    )
    return _match(
        profile,
        indicators=tuple(indicators),
        primary_signals=1,
        corroborating_dimensions=("reported study approach",) if methods else (),
        why=(
            f"You reported “{productivity}” perceived productivity in "
            f"{_label_week(int(latest['study_week']))}. This is your own "
            "rating, not an objective productivity measure."
            + methods_detail
        ),
        supporting_values=values,
    )


def _match_prompt_detail(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    detail = _value(latest, "prompt_detail")
    if detail is None or int(detail) > 2:
        return None
    purpose = _value(latest, "prompt_purpose")
    values = {"prompt_detail": detail}
    indicators = ["Self-reported prompt-detail rating"]
    if purpose is not None:
        values["prompt_purpose"] = purpose
        indicators.append("Prompt purpose")
    purpose_detail = (
        f" Your reported primary prompt purpose was “{purpose}”."
        if purpose
        else ""
    )
    return _match(
        profile,
        indicators=tuple(indicators),
        primary_signals=1,
        corroborating_dimensions=("reported prompt purpose",) if purpose else (),
        why=(
            f"You rated prompt detail {int(detail)} out of 5 in "
            f"{_label_week(int(latest['study_week']))}. This reflects your "
            "self-rating and is not an independently measured prompt-quality score."
            + purpose_detail
        ),
        supporting_values=values,
    )


def _match_task_specific_ai(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    ai_hours = _value(latest, "ai_study_hours")
    prompt_count = _value(latest, "prompt_frequency")
    purpose = _value(latest, "prompt_purpose")
    if not (
        (isinstance(ai_hours, (int, float)) and ai_hours > 0)
        or (isinstance(prompt_count, (int, float)) and prompt_count > 0)
    ):
        return None
    values = {}
    indicators = []
    if ai_hours is not None:
        values["ai_study_hours"] = ai_hours
        indicators.append("AI-assisted study hours")
    if prompt_count is not None:
        values["prompt_frequency"] = prompt_count
        indicators.append("Prompt frequency")
    if purpose:
        values["prompt_purpose"] = purpose
        indicators.append("Prompt purpose")
    why = (
        f"You reported AI-assisted study or academic prompts in "
        f"{_label_week(int(latest['study_week']))}."
    )
    if purpose:
        why += f" Your reported primary purpose was “{purpose}”."
    if ai_hours is not None:
        why += (
            f" You reported {_format_observed(ai_hours, 'ai_study_hours')} "
            "of AI-assisted study."
        )
    if prompt_count is not None:
        why += (
            f" You reported {_format_observed(prompt_count, 'prompt_frequency')} "
            "academic prompts."
        )
    return _match(
        profile,
        indicators=tuple(indicators),
        primary_signals=1,
        corroborating_dimensions=("reported AI interaction",) if purpose else (),
        why=why + " The questionnaire does not measure whether you verify AI outputs.",
        supporting_values=values,
    )


def _match_practice_activity(profile: dict[str, Any]) -> CandidateMatch | None:
    weeks = _observed_weeks(profile)
    if not weeks:
        return None
    latest = weeks[-1]
    purpose = _value(latest, "prompt_purpose")
    activity = _value(latest, "learning_activity")
    methods = _value(latest, "study_methods")
    purpose_supports = purpose in {"Exam revision", "Concept explanation"}
    activity_supports = activity == "Revision / exam preparation"
    method_supports = isinstance(methods, (list, tuple, set)) and (
        "Practice problems/past papers" in methods
        or "Flashcards/active recall" in methods
    )
    if not (purpose_supports or activity_supports or method_supports):
        return None
    indicators = []
    values = {}
    if purpose_supports:
        indicators.append("Prompt purpose")
        values["prompt_purpose"] = purpose
    if activity_supports:
        indicators.append("Learning activity")
        values["learning_activity"] = activity
    if method_supports:
        indicators.append("Study methods")
        values["study_methods"] = list(methods)
    reported_values = "; ".join(
        f"{INDICATOR_LABELS.get(key, key)}: {_format_observed(value, key)}"
        for key, value in values.items()
    )
    return _match(
        profile,
        indicators=tuple(indicators),
        primary_signals=1,
        corroborating_dimensions=tuple(indicators[1:]),
        why=(
            f"In {_label_week(int(latest['study_week']))}, {reported_values}. "
            "These reported details are compatible with a short retrieval-practice "
            "experiment. The recommendation is optional and is not evidence "
            "that the current method is ineffective."
        ),
        supporting_values=values,
    )


RECOMMENDATION_KNOWLEDGE_BASE: tuple[RecommendationDefinition, ...] = (
    RecommendationDefinition(
        "independent-first-practice",
        "independent_learning",
        "Try an independent-first approach",
        "Attempt one part of a task on your own first, then use AI for a specific explanation or feedback.",
        "study_balance",
        "Preserve an opportunity to attempt the task independently before seeking AI support.",
        "high",
        ("AI-assisted share exceeds independent share", "AI share increased repeatedly"),
        (
            "Current AI and independent study shares and either a low "
            "prompt-detail self-rating or low perceived productivity must "
            "be observed.",
        ),
        ("Do not frame AI-assisted study as inherently harmful.",),
        ("independent_first", "focused_genai"),
        _match_independent_first,
    ),
    RecommendationDefinition(
        "maintain-independent-strength",
        "independent_learning",
        "Build on your independent study approach",
        "Continue attempting selected tasks independently; if useful, use AI afterward to check reasoning or request another explanation.",
        "study_balance",
        "Recognise and preserve the larger independent-study share without encouraging unnecessary AI use.",
        "medium",
        ("Independent study share exceeds AI-assisted share",),
        ("Current AI and independent study shares must both be observed.",),
        ("Do not describe independent study as a problem that needs correction.",),
        ("independent_first", "weekly_reflection"),
        _match_independent_dominant,
    ),
    RecommendationDefinition(
        "task-fit-balanced-study",
        "study_balance",
        "Keep matching study methods to the task",
        "For a selected task, make an independent attempt and use AI only where explanation or feedback adds value.",
        "study_balance",
        "Maintain a descriptively balanced split while allowing study needs to vary by task.",
        "low",
        (
            "The shares are equal or the observed longitudinal state is "
            "Balanced and Consistent.",
        ),
        ("Both study-share values must be defined.",),
        ("The descriptive range is not a validated ideal or target.",),
        ("review_study_balance", "weekly_reflection"),
        _match_balanced_share,
    ),
    RecommendationDefinition(
        "review-repeated-ai-share-change",
        "study_balance",
        "Review how AI fits your study this week",
        "Notice which tasks used more AI support and whether an independent attempt or targeted feedback would fit those tasks.",
        "study_balance",
        "Reflect on a repeated observed change without treating it as inherently positive or negative.",
        "high",
        ("AI Study Share increased on at least two adjacent observed week pairs",),
        ("At least two actual consecutive-week increases are required.",),
        ("A rising share does not establish dependence, harm, or cause.",),
        ("review_study_balance", "weekly_reflection"),
        _match_increasing_ai_share,
    ),
    RecommendationDefinition(
        "plan-high-workload-week",
        "workload_balance",
        "Break a high-workload week into manageable study sessions",
        "Choose one priority task, divide it into smaller sessions, and decide where independent practice or targeted AI support fits.",
        "workload",
        "Offer a planning option when high workload is explicitly reported.",
        "high",
        ("High workload is reported in the latest observed week",),
        ("A reported workload value is required; comparisons require adjacent observed weeks.",),
        ("Workload and study behaviour do not establish a causal relationship.",),
        ("consistent_schedule", "weekly_reflection"),
        _match_workload,
    ),
    RecommendationDefinition(
        "reflect-on-perceived-productivity",
        "study_methods",
        "Try a small study-method adjustment",
        "Choose one study session to include a short recall or practice attempt, then note whether that approach felt useful.",
        "productivity",
        "Offer a low-risk reflection experiment when low perceived productivity is reported.",
        "medium",
        ("Very unproductive or Somewhat unproductive is reported",),
        ("A latest-week perceived-productivity response is required.",),
        ("Perceived productivity is self-reported and does not establish learning outcomes.",),
        ("weekly_reflection",),
        _match_productivity_reflection,
    ),
    RecommendationDefinition(
        "make-prompts-more-specific",
        "genai_interaction",
        "Try making one prompt more specific",
        "For one task, state your goal, relevant context, and the kind of help you want; then check whether the response addresses that request.",
        "prompt_behaviour",
        "Offer a prompt-writing experiment when the student gives a low self-rating for prompt detail.",
        "medium",
        ("Self-reported prompt-detail rating is 1 or 2 out of 5",),
        ("A valid prompt-detail self-rating is required.",),
        ("A self-rating is not an independent assessment of prompt quality.",),
        ("focused_genai",),
        _match_prompt_detail,
    ),
    RecommendationDefinition(
        "use-ai-for-feedback-not-substitution",
        "genai_interaction",
        "Use AI for a focused explanation or feedback",
        "After trying a step yourself, ask AI to explain a concept, give feedback on your reasoning, or offer another example; check important information against course materials.",
        "prompt_behaviour",
        "Support purposeful AI use without assuming that current use is ineffective.",
        "low",
        ("AI-assisted hours or academic prompts are reported",),
        ("Reported AI use or prompt activity is required.",),
        ("The questionnaire does not measure verification behaviour; do not infer that it is weak or strong.",),
        ("focused_genai", "independent_first"),
        _match_task_specific_ai,
    ),
    RecommendationDefinition(
        "use-retrieval-practice",
        "learning_methods",
        "Add a short retrieval-practice step",
        "Try recalling the key idea or answering a practice question before checking notes or asking AI; then use feedback to identify what to review.",
        "learning_methods",
        "Offer a practice method connected to the reported learning activity, prompt purpose, or selected study method.",
        "medium",
        ("Reported activity or method is compatible with revision or practice",),
        ("At least one compatible reported activity, purpose, or method is required.",),
        ("The suggestion is an optional experiment, not a diagnosis of study quality.",),
        ("weekly_reflection",),
        _match_practice_activity,
    ),
)

KNOWLEDGE_BASE_MEASURES = {
    "independent-first-practice": {
        "raw_variables": (
            "ai_study_hours",
            "independent_study_hours",
            "prompt_detail",
            "perceived_productivity",
        ),
        "supporting_indicators": (
            "AI Study Share",
            "Independent Study Share",
            "Self-reported prompt-detail rating",
            "Perceived productivity",
        ),
    },
    "maintain-independent-strength": {
        "raw_variables": ("ai_study_hours", "independent_study_hours"),
        "supporting_indicators": (
            "Independent Study Share",
            "AI Study Share",
        ),
    },
    "task-fit-balanced-study": {
        "raw_variables": ("ai_study_hours", "independent_study_hours"),
        "supporting_indicators": (
            "AI Study Share",
            "Independent Study Share",
        ),
    },
    "review-repeated-ai-share-change": {
        "raw_variables": ("ai_study_hours", "independent_study_hours"),
        "supporting_indicators": (
            "AI Study Share",
            "Independent Study Share",
        ),
    },
    "plan-high-workload-week": {
        "raw_variables": ("workload_pressure", "ai_study_hours", "independent_study_hours"),
        "supporting_indicators": ("Reported workload", "Total study time"),
    },
    "reflect-on-perceived-productivity": {
        "raw_variables": ("perceived_productivity", "study_methods"),
        "supporting_indicators": ("Perceived productivity", "Study methods"),
    },
    "make-prompts-more-specific": {
        "raw_variables": ("prompt_detail", "prompt_purpose"),
        "supporting_indicators": (
            "Self-reported prompt-detail rating",
            "Prompt purpose",
        ),
    },
    "use-ai-for-feedback-not-substitution": {
        "raw_variables": ("ai_study_hours", "prompt_count", "prompt_purpose"),
        "supporting_indicators": (
            "AI-assisted study hours",
            "Prompt frequency",
            "Prompt purpose",
        ),
    },
    "use-retrieval-practice": {
        "raw_variables": ("learning_activity", "prompt_purpose", "study_methods"),
        "supporting_indicators": (
            "Learning activity",
            "Prompt purpose",
            "Study methods",
        ),
    },
}


def _candidate_score(match: CandidateMatch) -> int:
    """Primary evidence counts twice; distinct corroboration and repeated
    adjacent-week evidence count once each, capped at two repeated changes.
    """
    return (
        2 * match.primary_signals
        + len(set(match.corroborating_dimensions))
        + min(match.repeated_changes, 2)
    )


def _all_candidate_records(profile: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = []
    for order, definition in enumerate(RECOMMENDATION_KNOWLEDGE_BASE):
        match = definition.evaluator(profile)
        if match is None or not match.weeks:
            continue
        score = _candidate_score(match)
        candidates.append(
            {
                "definition": definition,
                "match": match,
                "score": score,
                "order": order,
            }
        )
    candidates.sort(
        key=lambda item: (
            -item["score"],
            {"high": 0, "medium": 1, "low": 2}[item["definition"].priority],
            item["order"],
        )
    )
    return candidates


def _candidate_records(profile: dict[str, Any]) -> list[dict[str, Any]]:
    selected = []
    dimensions = set()
    for candidate in _all_candidate_records(profile):
        definition = candidate["definition"]
        if definition.focus_dimension in dimensions:
            continue
        selected.append(candidate)
        dimensions.add(definition.focus_dimension)
        if len(selected) == MAX_RECOMMENDATIONS:
            break
    return selected


def _candidate_history(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    selected_by_week: dict[str, list[dict[str, Any]]] = {}
    for week in _observed_weeks(profile):
        week_number = int(week["study_week"])
        prefix = {
            **profile,
            "chronological_weeks": [
                item for item in profile["chronological_weeks"]
                if int(item.get("study_week", 0)) <= week_number
            ],
        }
        for candidate in _candidate_records(prefix):
            recommendation_id = candidate["definition"].recommendation_id
            selected_by_week.setdefault(recommendation_id, []).append(
                {"week": week_number, "match": candidate["match"]}
            )
    observed = _observed_weeks(profile)
    latest = observed[-1] if observed else None
    latest_week = int(latest["study_week"]) if latest else None
    latest_selected_ids = {
        candidate["definition"].recommendation_id
        for candidate in _candidate_records(profile)
    }
    latest_candidate_ids = {
        candidate["definition"].recommendation_id
        for candidate in _all_candidate_records(profile)
    }
    memory = {}
    for recommendation_id, history in selected_by_week.items():
        suggested_weeks = [item["week"] for item in history]
        previous_match = history[-1]["match"]
        support_changed = False
        if latest is not None and latest_week != suggested_weeks[-1]:
            latest_values = latest.get("values", {})
            for key, previous_value in previous_match.support_values.items():
                current_value = latest_values.get(key)
                if (
                    previous_value is not None
                    and current_value is not None
                    and previous_value != current_value
                ):
                    support_changed = True
                    break
        selected_now = recommendation_id in latest_selected_ids
        supported_now = recommendation_id in latest_candidate_ids
        memory[recommendation_id] = {
            "first_supported_week": _label_week(suggested_weeks[0]),
            "last_supported_week": _label_week(suggested_weeks[-1]),
            "remains_relevant": supported_now,
            "status": (
                "currently_relevant"
                if selected_now
                else "still_relevant_not_selected"
                if supported_now
                else "retired"
            ),
            "supporting_behaviour_changed": support_changed,
        }
    return memory


def _study_profile(profile: dict[str, Any]) -> dict[str, Any]:
    weeks = _observed_weeks(profile)
    if not weeks:
        return {
            "title": "Baseline Study Profile",
            "main_observation": "No weekly study indicators are available yet.",
            "evidence_level": "Insufficient Evidence",
            "unavailable_indicators": list(INDICATOR_LABELS.values()),
        }
    first, latest = weeks[0], weeks[-1]
    values = latest["values"]
    ai_share = values.get("ai_study_share")
    independent_share = values.get("independent_study_share")
    if ai_share is None or independent_share is None:
        observation = (
            f"Your study-time balance cannot be calculated for "
            f"{_label_week(int(latest['study_week']))} because the reported "
            "total study time was zero "
            "or a study-hour value was missing."
        )
    elif float(ai_share) > float(independent_share):
        observation = (
            f"Your reported study time in {_label_week(int(latest['study_week']))} "
            "was more AI-assisted than independent."
        )
    elif float(independent_share) > float(ai_share):
        observation = (
            f"Most of your reported study time in "
            f"{_label_week(int(latest['study_week']))} was independent."
        )
    else:
        observation = (
            f"Your reported AI-assisted and independent study time in "
            f"{_label_week(int(latest['study_week']))} was equal."
        )

    changes = []
    pair = _latest_pair(profile)
    if pair:
        previous, current = pair
        for key in (
            "ai_study_share",
            "independent_study_share",
            "total_study_hours",
            "prompt_frequency",
        ):
            previous_value = _value(previous, key)
            current_value = _value(current, key)
            if (
                previous_value is None
                or current_value is None
                or not isinstance(previous_value, (int, float))
                or not isinstance(current_value, (int, float))
            ):
                continue
            delta = float(current_value) - float(previous_value)
            direction = (
                "increased" if delta > 0
                else "decreased" if delta < 0
                else "was unchanged"
            )
            changes.append(
                f"{INDICATOR_LABELS[key]} {direction} from "
                f"{_format_observed(previous_value, key)} in "
                f"{_label_week(int(previous['study_week']))} to "
                f"{_format_observed(current_value, key)} in "
                f"{_label_week(int(current['study_week']))}"
            )
    if changes:
        observation += " Since the previous observed consecutive week, " + "; ".join(changes) + "."

    baseline_values = first["values"]
    baseline_observation = (
        "AI-assisted and independent study shares are unavailable for the "
        "baseline week."
        if (
            baseline_values.get("ai_study_share") is None
            or baseline_values.get("independent_study_share") is None
        )
        else (
            f"Baseline AI Study Share was "
            f"{_format_observed(baseline_values['ai_study_share'], 'ai_study_share')} "
            f"and Independent Study Share was "
            f"{_format_observed(baseline_values['independent_study_share'], 'independent_study_share')}."
        )
    )
    unavailable = [
        label for key, label in INDICATOR_LABELS.items()
        if values.get(key) is None
    ]
    unavailable.append("Verification behaviour (not measured by this questionnaire)")
    count = len(weeks)
    evidence_level = (
        "Baseline Evidence" if count == 1
        else "Limited Evidence" if count == 2
        else "Developing Evidence" if count == 3
        else "Longitudinal Evidence"
    )
    return {
        "title": (
            "Your Week 01 Study Profile"
            if count == 1 and int(first["study_week"]) == 1
            else f"Current Study Profile · {_label_week(int(latest['study_week']))}"
        ),
        "main_observation": observation,
        "baseline_week": _label_week(int(first["study_week"])),
        "baseline_observation": baseline_observation,
        "current_week": _label_week(int(latest["study_week"])),
        "evidence_level": evidence_level,
        "unavailable_indicators": list(dict.fromkeys(unavailable)),
    }


def _supporting_evidence(
    profile: dict[str, Any],
    match: CandidateMatch,
) -> list[dict[str, str]]:
    evidence = []
    for week in _observed_weeks(profile):
        study_week = int(week["study_week"])
        if study_week not in match.weeks:
            continue
        for key in match.support_values:
            value = _value(week, key)
            if value is None:
                continue
            evidence.append(
                {
                    "indicator": INDICATOR_LABELS.get(key, key),
                    "week": _label_week(study_week),
                    "value": _format_observed(value, key),
                }
            )
    return evidence


def generate_student_recommendations(
    participant_profile: dict[str, Any],
) -> dict[str, Any]:
    """Generate evidence-scored guidance from only supplied weekly values."""
    if not isinstance(participant_profile, dict):
        raise TypeError("One student longitudinal profile is required.")
    if not isinstance(participant_profile.get("chronological_weeks"), list):
        raise ValueError("The profile is missing chronological weekly observations.")

    observed = _observed_weeks(participant_profile)
    candidates = _candidate_records(participant_profile)
    memory = _candidate_history(participant_profile)
    memory_by_id = {
        candidate["definition"].recommendation_id:
            memory.get(candidate["definition"].recommendation_id, {})
        for candidate in candidates
    }
    output = []
    for candidate in candidates:
        definition: RecommendationDefinition = candidate["definition"]
        match: CandidateMatch = candidate["match"]
        life = memory_by_id.get(definition.recommendation_id, {})
        output.append(
            {
                "recommendation_id": definition.recommendation_id,
                "category": definition.category,
                "title": definition.title,
                "action": definition.action,
                "focus_dimension": definition.focus_dimension,
                "why_this_was_suggested": match.why,
                "supporting_indicators": list(match.indicators),
                "supporting_evidence": _supporting_evidence(
                    participant_profile,
                    match,
                ),
                "supporting_weeks": [
                    _label_week(week) for week in match.weeks
                ],
                "evidence_level": match.evidence_level,
                "evidence_basis": list(match.evidence_basis),
                "priority": definition.priority.capitalize(),
                "expected_purpose": definition.expected_purpose,
                "suitable_behaviour_states": list(
                    definition.suitable_behaviour_states
                ),
                "trigger_condition": "; ".join(
                    definition.suitable_behaviour_states
                ),
                "required_evidence": list(definition.evidence_requirements),
                "contraindications": list(definition.contraindications),
                "limitations": [
                    "Weekly values are self-reported and do not establish causes or learning outcomes.",
                    *(
                        ["Verification behaviour is not measured; this recommendation does not imply a verification deficit."]
                        if definition.recommendation_id
                        == "use-ai-for-feedback-not-substitution"
                        else []
                    ),
                    *(
                        ["Missing weeks and missing values remain unobserved; no values were imputed."]
                        if participant_profile.get("missing_weeks")
                        else []
                    ),
                ],
                "next_week_goal_options": [
                    {"goal_id": goal_id, "text": GOAL_LIBRARY[goal_id]}
                    for goal_id in definition.goal_ids
                ],
                "selection_score": candidate["score"],
                "selection_reason": (
                    "Ranked from a directly matched reported behaviour, "
                    "distinct corroborating dimensions, and repeated adjacent-week "
                    "evidence where available; selected within its focus dimension."
                ),
                **life,
            }
        )

    available = bool(output)
    return {
        "status": "available" if available else "insufficient_evidence",
        "message": (
            None
            if available
            else "Your available weekly indicators do not yet support a specific personalised recommendation."
        ),
        "recommendations": output,
        "recommendation_memory": memory,
        "recommendation_profile": _study_profile(participant_profile),
        "additional_information_that_would_help": (
            None
            if available
            else (
                "Continue recording the weekly study-hour split and any available "
                "workload, perceived productivity, prompt, activity, and study-method "
                "responses. Verification behaviour is not currently measured."
            )
        ),
        "observed_weeks": [
            _label_week(int(week["study_week"])) for week in observed
        ],
        "missing_weeks": [
            _label_week(int(week))
            for week in participant_profile.get("missing_weeks", [])
        ],
        "recommendation_limit": MAX_RECOMMENDATIONS,
        "ranking_methodology": {
            "formula": (
                "2 × directly matched primary signal + 1 per distinct "
                "corroborating dimension + 1 per repeated same-direction "
                "adjacent-week change (maximum 2)."
            ),
            "tie_breakers": [
                "higher stated priority",
                "stable knowledge-base order",
            ],
            "selection_constraints": [
                "maximum three recommendations",
                "at most one recommendation per focus dimension",
                "unsupported candidates are excluded rather than used to fill the limit",
            ],
            "longitudinal_comparison": (
                "Only actual consecutive observed weeks are compared; trends "
                "or changes are not bridged across missing weeks."
            ),
        },
        "ml_clusters_used": False,
    }


def student_recommendation_knowledge_base() -> list[dict[str, Any]]:
    """Return inspectable metadata for the student-facing action catalogue."""
    return [
        {
            "recommendation_id": item.recommendation_id,
            "category": item.category,
            "title": item.title,
            "action": item.action,
            "focus_dimension": item.focus_dimension,
            "suitable_behaviour_states": list(item.suitable_behaviour_states),
            "raw_variables": list(
                KNOWLEDGE_BASE_MEASURES[item.recommendation_id]["raw_variables"]
            ),
            "supporting_indicators": list(
                KNOWLEDGE_BASE_MEASURES[item.recommendation_id][
                    "supporting_indicators"
                ]
            ),
            "longitudinal_indicators": [
                "first observed value",
                "latest observed value",
                "observed adjacent-week change when consecutive weeks are available",
                "repeated same-direction changes when supported by at least two observed adjacent-week pairs",
            ],
            "evidence_requirements": list(item.evidence_requirements),
            "priority": item.priority.capitalize(),
            "expected_purpose": item.expected_purpose,
            "contraindications": list(item.contraindications),
            "explanation_template": (
                "Recommendation: {action} Why: {observed evidence}. "
                "Evidence: {supporting_indicators} during {supporting_weeks}. "
                "Evidence level: {evidence_level}."
            ),
        }
        for item in RECOMMENDATION_KNOWLEDGE_BASE
    ]
