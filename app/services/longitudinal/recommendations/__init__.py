"""Explainable recommendation interfaces for future student-facing use."""

from app.services.longitudinal.recommendations.recommendation_engine import (
    RecommendationUnavailableError,
    generate_recommendations,
)

__all__ = [
    "RecommendationUnavailableError",
    "generate_recommendations",
]
