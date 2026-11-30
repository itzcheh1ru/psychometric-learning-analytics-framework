"""Evidence-bounded behavioural insights from observed user-week records."""

from collections.abc import Sequence
from typing import Any

STUDY_SHARE_CHANGE_THRESHOLD_PP = 5.0
STABLE_HOURS_THRESHOLD = 1.0
MAX_INSIGHTS = 5


def _observed_status(observation_count: int) -> tuple[str, str]:
    if observation_count <= 1:
        return "descriptive", "single_week"
    if observation_count == 2:
        return "preliminary", "week_to_week"
    if observation_count < 4:
        return "preliminary", "early_longitudinal"
    return "longitudinal_descriptive", "research_longitudinal"


def _number(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number else None


def _values(
    rows: Sequence[dict[str, Any]],
    indicators: Sequence[str],
) -> list[dict[str, Any]]:
    return [
        {
            "week": row["study_week"],
            "values": {
                indicator: _number(row, indicator)
                if indicator not in ("workload_pressure",)
                else row.get(indicator)
                for indicator in indicators
            },
        }
        for row in rows
    ]


def _insight(
    insight_id: str,
    title: str,
    statement: str,
    why: str,
    rows: Sequence[dict[str, Any]],
    indicators: Sequence[str],
    confidence: str,
    status: str,
) -> dict[str, Any]:
    return {
        "insight_id": insight_id,
        "title": title,
        "statement": statement,
        "evidence": {
            "why_generated": why,
            "values": _values(rows, indicators),
        },
        "observed_weeks": [row["study_week"] for row in rows],
        "confidence": confidence,
        "status": status,
        "related_indicators": list(indicators),
    }


def generate_key_behavioural_insights(
    weekly: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Create concise findings without imputing weeks or implying causality."""
    observed = [
        row for row in weekly
        if _number(row, "ai_study_share") is not None
        and _number(row, "independent_study_share") is not None
    ]
    observed = sorted(
        observed,
        key=lambda row: int("".join(
            character
            for character in str(row.get("study_week", ""))
            if character.isdigit()
        ) or 0),
    )
    if not observed:
        return []

    confidence, status = _observed_status(len(observed))
    insights: list[dict[str, Any]] = []
    latest = observed[-1]

    if len(observed) == 1:
        insights.append(
            _insight(
                "single-week-study-shares",
                "Current reported study split",
                (
                    f"In {latest['study_week']}, your AI-assisted study share "
                    f"was {_number(latest, 'ai_study_share'):.1f}% and your "
                    "independent study share was "
                    f"{_number(latest, 'independent_study_share'):.1f}%."
                ),
                "One valid study-week observation is available; no change or trend is inferred.",
                [latest],
                ["ai_study_share", "independent_study_share"],
                confidence,
                status,
            )
        )
        return insights

    previous = observed[-2]
    ai_change = (
        _number(latest, "ai_study_share")
        - _number(previous, "ai_study_share")
    )
    independent_change = (
        _number(latest, "independent_study_share")
        - _number(previous, "independent_study_share")
    )
    prompt_previous = _number(previous, "prompt_frequency")
    prompt_latest = _number(latest, "prompt_frequency")
    workload_latest = latest.get("workload_pressure")

    if abs(ai_change) > 0.01:
        direction = "increased" if ai_change > 0 else "decreased"
        independent_direction = (
            "decreased" if independent_change < 0 else "increased"
        )
        insights.append(
            _insight(
                "latest-ai-share-comparison",
                "Change in reported study split",
                (
                    f"Your AI-assisted study share {direction} by "
                    f"{abs(ai_change):.1f} percentage points from "
                    f"{previous['study_week']} to {latest['study_week']}; "
                    f"your independent study share {independent_direction}."
                ),
                (
                    "The comparison uses the latest two available valid "
                    "study-share observations. It does not infer a cause."
                ),
                [previous, latest],
                ["ai_study_share", "independent_study_share"],
                confidence,
                status,
            )
        )

    if (
        prompt_previous is not None
        and prompt_latest is not None
        and prompt_latest > prompt_previous
        and workload_latest == "High"
    ):
        insights.append(
            _insight(
                "prompt-increase-high-workload-cooccurrence",
                "Prompt frequency and reported workload",
                (
                    f"Your prompt frequency increased from "
                    f"{prompt_previous:.0f} to {prompt_latest:.0f} between "
                    f"{previous['study_week']} and {latest['study_week']}; "
                    f"you reported High workload in {latest['study_week']}."
                ),
                (
                    "Prompt counts rose between the two available "
                    "observations, and workload was reported as High in the "
                    "later week. This co-occurrence does not establish that "
                    "workload caused the prompt increase."
                ),
                [previous, latest],
                ["prompt_frequency", "workload_pressure"],
                confidence,
                status,
            )
        )

    latest_independent_hours = _number(latest, "independent_study_hours")
    previous_independent_hours = _number(previous, "independent_study_hours")
    independent_hours_change = (
        latest_independent_hours - previous_independent_hours
        if (
            latest_independent_hours is not None
            and previous_independent_hours is not None
        )
        else None
    )
    if (
        ai_change > 0
        and independent_hours_change is not None
        and abs(independent_hours_change) <= STABLE_HOURS_THRESHOLD
    ):
        insights.append(
            _insight(
                "independent-hours-stable-ai-share-increased",
                "Independent study hours stayed similar",
                (
                    "Your AI-assisted study share increased while your "
                    "reported independent study hours remained within "
                    f"{STABLE_HOURS_THRESHOLD:.1f} hour between "
                    f"{previous['study_week']} and {latest['study_week']}."
                ),
                (
                    f"AI Study Share changed by {ai_change:.1f} percentage "
                    f"points and independent study hours changed by "
                    f"{independent_hours_change:.1f} hour across these "
                    "observations. The hour threshold is descriptive, not a "
                    "validated learning cutoff."
                ),
                [previous, latest],
                ["ai_study_share", "independent_study_hours"],
                confidence,
                status,
            )
        )

    if len(observed) >= 3:
        last_three = observed[-3:]
        shares = [
            _number(row, "ai_study_share")
            for row in last_three
        ]
        changes = [shares[1] - shares[0], shares[2] - shares[1]]
        if all(change > STUDY_SHARE_CHANGE_THRESHOLD_PP for change in changes):
            insights.append(
                _insight(
                    "ai-share-increased-two-observed-intervals",
                    "AI-assisted study share rose across observed weeks",
                    (
                        "Your AI-assisted study share increased across two "
                        "consecutive observed intervals: "
                        f"{last_three[0]['study_week']} → "
                        f"{last_three[1]['study_week']} → "
                        f"{last_three[2]['study_week']}."
                    ),
                    (
                        "Each observed interval increased by more than "
                        f"{STUDY_SHARE_CHANGE_THRESHOLD_PP:.0f} percentage "
                        "points. Only actual available observations are used; "
                        "missing calendar weeks are not filled."
                    ),
                    last_three,
                    ["ai_study_share"],
                    confidence,
                    status,
                )
            )
        all_changes = [
            _number(observed[index], "ai_study_share")
            - _number(observed[index - 1], "ai_study_share")
            for index in range(1, len(observed))
        ]
        if all(abs(change) <= STUDY_SHARE_CHANGE_THRESHOLD_PP for change in all_changes):
            insights.append(
                _insight(
                    "ai-share-stable-across-observations",
                    "Study-share pattern remained relatively stable",
                    (
                        "Your AI-assisted study share remained within "
                        f"{STUDY_SHARE_CHANGE_THRESHOLD_PP:.0f} percentage "
                        "points across the available observations."
                    ),
                    (
                        "Every observed week-to-week change was within the "
                        f"descriptive ±{STUDY_SHARE_CHANGE_THRESHOLD_PP:.0f} "
                        "percentage-point stability band. This is not a "
                        "validated threshold."
                    ),
                    observed,
                    ["ai_study_share", "independent_study_share"],
                    confidence,
                    status,
                )
            )

    if len(observed) >= 4 and len(observed) <= 6:
        insights.append(
            _insight(
                "four-to-six-week-observation-window",
                "Longitudinal observation window",
                (
                    f"You have {len(observed)} valid observed study weeks "
                    "available for longitudinal review."
                ),
                (
                    "This finding is enabled only with four to six actual "
                    "valid observations. It describes the observation window "
                    "and does not by itself establish a lasting pattern."
                ),
                observed,
                ["ai_study_share", "independent_study_share"],
                confidence,
                status,
            )
        )
        all_shares = [
            _number(row, "ai_study_share")
            for row in observed
        ]
        all_interval_changes = [
            all_shares[index] - all_shares[index - 1]
            for index in range(1, len(all_shares))
        ]
        if all(
            change > STUDY_SHARE_CHANGE_THRESHOLD_PP
            for change in all_interval_changes
        ):
            insights.append(
                _insight(
                    "ai-share-increased-across-longitudinal-window",
                    "AI-assisted study share increased across the observation window",
                    (
                        f"Your AI-assisted study share increased at each "
                        f"observed interval across {len(observed)} available "
                        "study weeks."
                    ),
                    (
                        "Every adjacent pair of available valid observations "
                        f"increased by more than "
                        f"{STUDY_SHARE_CHANGE_THRESHOLD_PP:.0f} percentage "
                        "points. The conclusion applies only to the observed "
                        "weeks; missing weeks are not imputed and this is not "
                        "an established long-term finding."
                    ),
                    observed,
                    ["ai_study_share"],
                    confidence,
                    status,
                )
            )

    return insights[:MAX_INSIGHTS]
