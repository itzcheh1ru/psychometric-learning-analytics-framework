"""Evaluate explicitly configured, explainable recommendation rules."""

from app.services.longitudinal.recommendations.recommendation_rules import (
    PERSONAL_REFLECTION_RULES,
    RECOMMENDATION_RULES,
    RecommendationRule,
)


class RecommendationUnavailableError(RuntimeError):
    """Raised when no approved recommendation rules have been configured."""


REQUIRED_EXPLANATION_FIELDS = {"title", "guidance", "evidence"}


def generate_recommendations(
    student_profile: dict,
    rules: tuple[RecommendationRule, ...] | None = None,
) -> list[dict]:
    """Generate reflection prompts tied directly to this user's reported data."""
    selected_rules = (
        PERSONAL_REFLECTION_RULES + RECOMMENDATION_RULES
        if rules is None
        else rules
    )

    recommendations = []
    for rule in selected_rules:
        result = rule.evaluate(student_profile)
        if result is None:
            continue
        missing_fields = REQUIRED_EXPLANATION_FIELDS - set(result)
        if missing_fields:
            raise ValueError(
                f"Recommendation rule '{rule.rule_id}' lacks explanation fields: "
                f"{sorted(missing_fields)}."
            )
        recommendations.append(
            {
                "rule_id": rule.rule_id,
                "title": result["title"],
                "guidance": result["guidance"],
                "evidence": result["evidence"],
                "basis": "personal self-reported data; reflective, not causal advice",
            }
        )
    return recommendations[:3]
