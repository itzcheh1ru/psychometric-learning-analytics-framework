"""Evaluate explicitly configured, explainable recommendation rules."""

from app.services.longitudinal.recommendations.recommendation_rules import (
    RECOMMENDATION_RULES,
    RecommendationRule,
)


class RecommendationUnavailableError(RuntimeError):
    """Raised when no approved recommendation rules have been configured."""


REQUIRED_EXPLANATION_FIELDS = {"title", "guidance", "evidence"}


def generate_recommendations(
    student_profile: dict,
    rules: tuple[RecommendationRule, ...] = RECOMMENDATION_RULES,
) -> list[dict]:
    """Generate transparent recommendations without inventing default advice."""
    if not rules:
        raise RecommendationUnavailableError(
            "No evidence-reviewed Component 3 recommendation rules are configured."
        )

    recommendations = []
    for rule in rules:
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
            }
        )
    return recommendations
