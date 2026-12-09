"""Explainable recommendation interfaces for future student-facing use."""

from app.services.longitudinal.recommendations.recommendation_engine import (
    RecommendationUnavailableError,
    generate_recommendations,
)
from app.services.longitudinal.recommendations.longitudinal_recommendation_engine import (
    generate_longitudinal_recommendations,
    recommendation_rule_manifest,
)
from app.services.longitudinal.recommendations.feedback_store import (
    RecommendationFeedbackStore,
    privacy_protect_feedback_group_counts,
)
from app.services.longitudinal.recommendations.student_recommendation_engine import (
    generate_student_recommendations,
    student_recommendation_knowledge_base,
)

__all__ = [
    "RecommendationUnavailableError",
    "RecommendationFeedbackStore",
    "generate_longitudinal_recommendations",
    "generate_recommendations",
    "generate_student_recommendations",
    "privacy_protect_feedback_group_counts",
    "recommendation_rule_manifest",
    "student_recommendation_knowledge_base",
]
