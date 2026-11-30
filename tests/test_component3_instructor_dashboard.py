import pandas as pd
import pytest

from app.services.longitudinal.instructor import (
    InstructorDashboardFilterError,
    get_aggregated_dashboard,
)


def cohort_frame(size=10, *, metadata=False):
    rows = []
    for participant in range(size):
        increasing = participant < 5
        share_week_1 = 40
        share_week_2 = 55 if increasing else 40
        productivity = (
            "Very productive" if participant < size // 2 else "Neutral"
        )
        workload = "High" if participant < size // 2 else "Low"
        purpose = (
            "Concept explanation"
            if participant < size // 2
            else "Writing support"
        )
        for week, share in ((1, share_week_1), (2, share_week_2)):
            row = {
                "participant_reference": f"research-{participant:03}",
                "study_week": week,
                "ai_study_hours": share,
                "independent_study_hours": 100 - share,
                "prompt_count": 4 + participant,
                "prompt_purpose": purpose,
                "other_prompt_purposes": "",
                "perceived_productivity": productivity,
                "workload_pressure": workload,
            }
            if metadata:
                row["academic_year"] = "2026"
                row["faculty"] = "Computing"
                row["programme"] = "Data Science"
            rows.append(row)
    return pd.DataFrame(rows)


def test_dashboard_returns_only_aggregate_fields_and_suppresses_small_cells(
    monkeypatch,
):
    from app.services.longitudinal.instructor import instructor_dashboard

    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: cohort_frame(),
    )

    result = get_aggregated_dashboard()

    assert result["status"] == "available"
    assert result["active_students"]["value"] == 10
    assert result["weekly"][0]["average_ai_study_share"]["value"] == 40
    assert result["weekly"][1]["average_ai_study_share"]["value"] == 47.5
    assert result["behaviour_distribution"]["status"] == "available"
    assert {
        item["category"]: item["percentage"]
        for item in result["behaviour_distribution"]["categories"]
    } == {
        "increasing_ai_assisted_study": 50,
        "decreasing_ai_assisted_study": 0,
        "stable": 50,
    }
    assert "participant_reference" not in repr(result)
    assert "research-000" not in repr(result)
    assert result["privacy"]["individual_records_included"] is False
    assert result["privacy"]["direct_identifiers_included"] is False


def test_dashboard_suppresses_cohort_statistics_below_minimum_size(monkeypatch):
    from app.services.longitudinal.instructor import instructor_dashboard

    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: cohort_frame(4),
    )

    result = get_aggregated_dashboard()

    assert result["status"] == "suppressed"
    assert result["active_students"]["status"] == "suppressed"
    assert result["active_students"]["value"] is None
    assert all(row["status"] == "suppressed" for row in result["weekly"])
    assert result["productivity_distribution"]["status"] == "suppressed"
    assert result["workload_distribution"]["status"] == "suppressed"
    assert result["prompt_purpose_distribution"]["status"] == "suppressed"
    assert result["behaviour_distribution"]["status"] == "suppressed"


def test_dashboard_withholds_dimension_when_any_category_is_under_five(
    monkeypatch,
):
    from app.services.longitudinal.instructor import instructor_dashboard

    frame = cohort_frame()
    frame.loc[
        frame["participant_reference"].isin(
            ["research-000", "research-001", "research-002", "research-003"]
        ),
        "workload_pressure",
    ] = "Moderate"
    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: frame,
    )

    result = get_aggregated_dashboard()

    assert result["active_students"]["value"] == 10
    assert result["workload_distribution"]["status"] == "suppressed"
    assert result["workload_distribution"]["categories"] == []


def test_week_filter_returns_week_aggregate_and_transition_summary(monkeypatch):
    from app.services.longitudinal.instructor import instructor_dashboard

    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: cohort_frame(),
    )

    result = get_aggregated_dashboard(week="Week 2")

    assert result["filters"]["selected"]["study_week"] == 2
    assert [row["study_week"] for row in result["weekly"]] == [2]
    assert result["active_students"]["value"] == 10
    assert result["behaviour_distribution"]["participants"] == 10
    assert result["key_insights"]


def test_metadata_filters_are_supported_only_when_column_exists(monkeypatch):
    from app.services.longitudinal.instructor import instructor_dashboard

    frame = cohort_frame(metadata=True)
    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: frame,
    )

    result = get_aggregated_dashboard(
        academic_year="2026",
        faculty="Computing",
        programme="Data Science",
    )

    assert result["filters"]["selected"] == {
        "academic_year": "2026",
        "faculty": "Computing",
        "programme": "Data Science",
    }
    assert result["active_students"]["value"] == 10

    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: cohort_frame(),
    )
    with pytest.raises(InstructorDashboardFilterError, match="not present"):
        get_aggregated_dashboard(academic_year="2026")


def test_invalid_week_is_rejected(monkeypatch):
    from app.services.longitudinal.instructor import instructor_dashboard

    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: cohort_frame(),
    )

    with pytest.raises(InstructorDashboardFilterError, match="not available"):
        get_aggregated_dashboard(week=6)


def test_privacy_threshold_cannot_be_configured_below_five():
    with pytest.raises(ValueError, match="cannot be lower than 5"):
        get_aggregated_dashboard(minimum_group_size=4)


def test_instructor_api_uses_supported_filters_and_rejects_unavailable_metadata(
    client,
    monkeypatch,
):
    from app.services.longitudinal.instructor import instructor_dashboard

    monkeypatch.setattr(
        instructor_dashboard.analysis_service,
        "get_dataset",
        lambda: cohort_frame(),
    )

    response = client.get("/api/component3/instructor/summary?week=2")
    assert response.status_code == 200
    assert response.get_json()["filters"]["selected"]["study_week"] == 2

    unavailable = client.get(
        "/api/component3/instructor/summary?academic_year=2026"
    )
    assert unavailable.status_code == 400
    assert unavailable.get_json()["status"] == "invalid_filter"
    assert "participant_reference" not in unavailable.get_data(as_text=True)


def test_component_page_includes_privacy_protected_instructor_dashboard(client):
    response = client.get("/component3/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    for required in (
        "Instructor / Lecturer Cohort Dashboard",
        "Active students",
        "Weekly AI-use trends",
        "Perceived productivity distribution",
        "Workload distribution",
        "Prompt-purpose distribution",
        "Longitudinal behaviour patterns",
        "Cohort-level key insights",
        "Statistics are suppressed for groups smaller than five participants",
    ):
        assert required in html
    assert 'id="instructorWeekFilter"' in html
    assert 'id="instructorYearFilter"' in html
    assert 'id="instructorFacultyFilter"' in html
    assert 'id="instructorProgrammeFilter"' in html
