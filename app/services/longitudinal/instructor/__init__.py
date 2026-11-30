"""Aggregated, non-identifying instructor dashboard services."""

from app.services.longitudinal.instructor.instructor_dashboard import (
    get_aggregated_dashboard,
)

__all__ = ["get_aggregated_dashboard"]
