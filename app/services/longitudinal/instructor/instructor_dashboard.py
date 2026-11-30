"""Aggregated research summaries; participant-level records are not returned."""

from app.services.longitudinal.analysis_service import analysis_service


def get_aggregated_dashboard() -> dict:
    return {
        "status": analysis_service.get_status(),
        "study_share": analysis_service.get_weekly_study_share(),
        "prompt_frequency": analysis_service.get_weekly_prompt_frequency(),
        "prompt_purposes": analysis_service.get_prompt_purposes(),
        "productivity": analysis_service.get_weekly_productivity(),
        "study_methods": analysis_service.get_weekly_study_methods(),
        "workload_comparison": (
            analysis_service.get_weekly_workload_comparison()
        ),
        "data_coverage": analysis_service.get_weekly_data_coverage(),
        "study_shift": analysis_service.get_weekly_shift(),
    }
