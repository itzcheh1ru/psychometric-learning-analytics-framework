import pytest

from app.services.longitudinal.ml import dataset_builder
from app.services.longitudinal.ml.dataset_builder import (
    InsufficientResearchWeeksError,
)


def test_training_readiness_requires_five_consecutive_real_weeks(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        dataset_builder,
        "available_real_weeks",
        lambda _raw_dir: [1, 2, 4, 5],
    )

    readiness = dataset_builder.get_training_readiness(tmp_path)

    assert readiness["available_weeks"] == [1, 2, 4, 5]
    assert readiness["completed_weeks"] == [1, 2]
    assert readiness["minimum_completed_weeks"] == 5
    assert readiness["training_ready"] is False
    assert readiness["message"] == (
        "Model training is pending until sufficient REAL longitudinal "
        "observations are available."
    )


def test_training_dataset_refuses_to_run_before_week_gate(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        dataset_builder,
        "available_real_weeks",
        lambda _raw_dir: [1, 2],
    )

    with pytest.raises(
        InsufficientResearchWeeksError,
        match="sufficient REAL longitudinal observations",
    ):
        dataset_builder.build_training_dataset(tmp_path)


def test_model_status_api_exposes_pending_model_without_training(
    client,
    monkeypatch,
):
    from app.routes import component3

    monkeypatch.setattr(
        component3,
        "get_model_status",
        lambda: {
            "available_weeks": [1, 2],
            "minimum_completed_weeks": 4,
            "model_available": False,
            "model_status": "pending",
        },
    )
    response = client.get("/api/component3/model-status")

    assert response.status_code == 200
    body = response.get_json()
    assert "available_weeks" in body
    assert "minimum_completed_weeks" in body
    assert body["model_available"] is False
    assert body["model_status"] in {"pending", "not_trained"}


def test_component3_ui_includes_explicit_training_pending_message(
    client,
    monkeypatch,
):
    from app.routes import component3

    monkeypatch.setattr(
        component3,
        "get_model_status",
        lambda: {
            "message": (
                "Model training is pending until sufficient REAL longitudinal "
                "observations are available."
            )
        },
    )
    response = client.get("/component3/")

    assert response.status_code == 200
    assert (
        b"Model training is pending until sufficient REAL longitudinal "
        b"observations are available."
        in response.data
    )


def test_student_prediction_reports_unavailable_without_registered_model(
    client,
    monkeypatch,
):
    from app.routes import component3

    def unavailable(_features):
        raise component3.ModelNotAvailableError("No model is registered.")

    monkeypatch.setattr(component3, "predict_student_outcome", unavailable)
    response = client.post(
        "/api/component3/student/predict",
        json={"features": {"ai_study_share": 50}},
    )

    assert response.status_code == 503
    body = response.get_json()
    assert body["status"] == "unavailable"
    assert body["persistence"] is False
    assert body["research_training_data"] is False


def test_student_analysis_is_isolated_and_returns_only_personal_summaries(client):
    record = {
        "participant_reference": "P9001",
        "study_week": "Week 1",
        "ai_study_hours": 2.0,
        "independent_study_hours": 4.0,
        "learning_activity": "Concept learning",
        "prompt_count": 3,
        "prompt_purpose": "Concept explanation",
    }

    response = client.post(
        "/api/component3/student/analyze",
        json={"records": [record]},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["persistence"] is False
    assert body["research_training_data"] is False
    assert body["profile"]["weekly"][0]["ai_study_share"] == pytest.approx(
        100 / 3
    )
    assert "participant_reference" not in body["profile"]


def test_instructor_summary_is_aggregate_only(client, monkeypatch):
    from app.services.longitudinal import instructor

    monkeypatch.setattr(
        instructor.instructor_dashboard.analysis_service,
        "get_status",
        lambda: {"participants": 12, "weeks": 2},
    )
    for method in (
        "get_weekly_study_share",
        "get_weekly_prompt_frequency",
        "get_prompt_purposes",
        "get_weekly_productivity",
        "get_weekly_study_methods",
        "get_weekly_workload_comparison",
        "get_weekly_data_coverage",
        "get_weekly_shift",
    ):
        monkeypatch.setattr(
            instructor.instructor_dashboard.analysis_service,
            method,
            lambda: [],
        )

    response = client.get("/api/component3/instructor/summary")

    assert response.status_code == 200
    body = response.get_json()
    assert body["status"] == {"participants": 12, "weeks": 2}
    assert "participant_reference" not in body
    assert "study_share" in body
