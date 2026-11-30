"""Rule contracts; no unsupported recommendation rules are enabled by default."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecommendationRule:
    """A rule must return evidence-backed, explainable guidance or None."""

    rule_id: str
    evaluate: Callable[[dict[str, Any]], dict[str, Any] | None]


RECOMMENDATION_RULES: tuple[RecommendationRule, ...] = ()


def _share_change(profile: dict) -> dict | None:
    latest = profile.get("latest", {})
    change = latest.get("change_in_ai_study_share")
    if change is None:
        return None
    return {
        "title": "Reflect on this week's study balance",
        "guidance": (
            "Compare this change with your learning goals. Note one task where "
            "AI support helped, and one part you want to practise independently."
        ),
        "evidence": (
            f"Your AI Study Share changed by {float(change):.1f} percentage "
            "points from your previous available valid week."
        ),
    }


def _high_workload(profile: dict) -> dict | None:
    latest = profile.get("latest", {})
    if latest.get("workload_pressure") != "High":
        return None
    return {
        "title": "Make a small plan for a high-pressure week",
        "guidance": (
            "Choose one specific study task for your next check-in and record "
            "how you split it between AI-supported and independent study."
        ),
        "evidence": (
            f"You reported High workload pressure in {latest.get('study_week', 'your latest week')}."
        ),
    }


def _prompt_detail_reflection(profile: dict) -> dict | None:
    latest = profile.get("latest", {})
    rating = latest.get("prompt_detail")
    if rating is None or rating > 2:
        return None
    return {
        "title": "Try a more specific prompt as a small experiment",
        "guidance": (
            "For one task next week, include the goal, relevant context, and "
            "what kind of explanation or output would help. Then compare your "
            "own productivity rating."
        ),
        "evidence": (
            f"You rated prompt detail {rating} out of 5 in "
            f"{latest.get('study_week', 'your latest week')}."
        ),
    }


def _model_factor_reflection(profile: dict) -> dict | None:
    factors = profile.get("model_factors", [])
    if not factors:
        return None
    factor = factors[0]
    return {
        "title": "Check the strongest model signal against your experience",
        "guidance": (
            "Use this factor as a reflection prompt: consider whether it "
            "matches your experience this week before deciding what, if "
            "anything, to change."
        ),
        "evidence": (
            f"The validated model was most sensitive to "
            f"'{factor['feature']}' for your current check-in. This is not a "
            "causal explanation."
        ),
    }


PERSONAL_REFLECTION_RULES: tuple[RecommendationRule, ...] = (
    RecommendationRule("model-sensitivity-reflection", _model_factor_reflection),
    RecommendationRule("observed-study-share-change", _share_change),
    RecommendationRule("reported-high-workload", _high_workload),
    RecommendationRule("reported-prompt-detail", _prompt_detail_reflection),
)
