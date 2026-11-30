"""Evaluate cited, deterministic personal study-reflection rules."""

from app.services.longitudinal.recommendations.recommendation_rules import (
    PERSONAL_REFLECTION_RULES,
    RECOMMENDATION_RULES,
    RecommendationRule,
)
from app.services.longitudinal.recommendations.recommendation_sources import (
    RECOMMENDATION_SOURCES,
)

PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}
MAX_RECOMMENDATIONS = 3


class RecommendationUnavailableError(RuntimeError):
    """Raised when no approved recommendation rules have been configured."""


def generate_recommendations(
    student_profile: dict,
    rules: tuple[RecommendationRule, ...] | None = None,
) -> list[dict]:
    """Return up to three deterministic recommendations with traceable sources."""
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

        source_id = result.get("source_id")
        source = RECOMMENDATION_SOURCES.get(source_id)
        if source is None:
            raise ValueError(
                f"Recommendation rule '{rule.rule_id}' references unknown "
                f"source_id '{source_id}'."
            )
        required_fields = {
            "category",
            "title",
            "guidance",
            "reason",
            "trigger_condition",
            "priority",
            "applicable_user_pattern",
        }
        missing_fields = required_fields - set(result)
        if missing_fields:
            raise ValueError(
                f"Recommendation rule '{rule.rule_id}' lacks fields: "
                f"{sorted(missing_fields)}."
            )
        if result["priority"] not in PRIORITY_ORDER:
            raise ValueError(
                f"Recommendation rule '{rule.rule_id}' has invalid priority "
                f"'{result['priority']}'."
            )

        # Keep legacy display fields as aliases while the response/UI contract
        # transitions to explicit recommendation and evidence fields.
        recommendation = {
            "recommendation_id": rule.rule_id,
            "rule_id": rule.rule_id,
            "category": result["category"],
            "trigger_condition": result["trigger_condition"],
            "recommendation_text": result["guidance"],
            "reason": result["reason"],
            "supporting_evidence": source["evidence_summary"],
            "source_id": source_id,
            "source": source,
            "priority": result["priority"],
            "applicable_user_pattern": result["applicable_user_pattern"],
            "title": result["title"],
            "guidance": result["guidance"],
            "evidence": result["reason"],
            "basis": (
                "Evidence-informed reflection prompt; not a diagnosis, "
                "causal conclusion, or guaranteed intervention."
            ),
        }
        recommendations.append(recommendation)

    recommendations.sort(
        key=lambda recommendation: (
            PRIORITY_ORDER[recommendation["priority"]],
            next(
                index
                for index, rule in enumerate(selected_rules)
                if rule.rule_id == recommendation["recommendation_id"]
            ),
        )
    )
    return recommendations[:MAX_RECOMMENDATIONS]
