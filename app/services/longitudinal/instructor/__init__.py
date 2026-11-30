"""Aggregated, non-identifying instructor dashboard services."""

from app.services.longitudinal.instructor.instructor_dashboard import (
    InstructorDashboardFilterError,
    get_aggregated_dashboard,
)

__all__ = [
    "InstructorDashboardFilterError",
    "get_aggregated_dashboard",
]
