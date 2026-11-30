import math

import pytest

from app.services.longitudinal.ml import inference
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)
from app.services.longitudinal.ml.model_registry import (
    ModelNotAvailableError,
)
from app.services.longitudinal.recommendations import generate_recommendations
from app.services.longitudinal.user.user_analysis import (
    analyze_user_records,
)
from app.services.longitudinal.validation import validate_weekly_record


def weekly_checkin(week, ai_hours, independent_hours, prompt_count):
    return {
        "participant_reference": "learner-01",
        "study_week": f"Week {week}",
        "ai_study_hours": ai_hours,
        "independent_study_hours": independent_hours,
        "ai_sessions": 3,
        "learning_activity": "Concept learning",
        "workload_pressure": "Moderate",
        "study_methods": ["Reading textbooks/notes"],
        "perceived_productivity": "Somewhat productive",
        "prompt_count": prompt_count,
        "prompt_purpose": "Concept explanation",
        "other_prompt_purposes": ["Summarisation"],
        "prompt_detail": 4,
        "follow_up_prompt_behaviour": "Sometimes",
    }


def test_checkin_validation_accepts_raw_optional_fields_and_sanitizes():
    record = weekly_checkin(1, 2.5, 5, 7)

    result = validate_weekly_record(record)

    assert result.is_valid
    assert result.sanitized["ai_sessions"] == 3
    assert result.sanitized["other_prompt_purposes"] == "Summarisation"
    assert result.sanitized["follow_up_prompt_behaviour"] == "Sometimes"
    assert "ai_study_share" not in result.sanitized


def test_component_page_exposes_separate_student_checkin_inputs(client):
    response = client.get("/component3/")

    assert response.status_code == 200
    assert b"Future Student Study Check-in" in response.data
    assert b"RESEARCH DATA" in response.data
    assert b"USER DATA ONLY" in response.data
    assert b'name="ai_sessions"' in response.data
    assert b'name="other_prompt_purposes"' in response.data
    assert b"name=\"follow_up_prompt_behaviour\"" in response.data
    assert b"AI Study Share" in response.data
    for section in (
        b"My Current Study Pattern",
        b"My Weekly Trend",
        b"My Key Insight",
        b"Model Prediction",
        b"What May Be Affecting This Pattern",
        b"Personal Recommendation",
        b"Next-Week Check-in",
    ):
        assert section in response.data
    assert b"Enter next week's information" in response.data
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ai_sessions", -1),
        ("ai_sessions", 2001),
        ("ai_sessions", 1.5),
        ("ai_study_hours", math.nan),
        ("independent_study_hours", math.inf),
        ("other_prompt_purposes", ["Unapproved purpose"]),
        ("follow_up_prompt_behaviour", "Always"),
    ],
)
def test_checkin_validation_rejects_invalid_values(field, value):
    record = weekly_checkin(1, 2, 4, 3)
    record[field] = value

    result = validate_weekly_record(record)

    assert not result.is_valid


def test_personal_analysis_calculates_only_from_this_users_available_history():
    result = analyze_user_records(
        [
            weekly_checkin(1, 2, 8, 4),
            weekly_checkin(3, 6, 4, 9),
        ]
    )

    assert result["data_scope"] == "user_data"
    assert result["research_training_data"] is False
    assert result["weekly"][0]["total_study_hours"] == 10
    assert result["weekly"][0]["ai_study_share"] == pytest.approx(20)
    assert result["weekly"][1]["ai_study_share"] == pytest.approx(60)
    assert result["weekly"][1]["previous_available_week"] == "Week 1"
    assert result["weekly"][1]["change_in_ai_study_share"] == pytest.approx(40)
    assert result["weekly"][1]["study_pattern_change"] == pytest.approx(40)
    assert "participant_reference" not in result
    assert "increased" in result["key_insight"]
    assert result["insight_evidence"]["previous_available_week"] == "Week 1"


def test_personal_analysis_does_not_invent_insight_for_single_week():
    result = analyze_user_records([weekly_checkin(1, 2, 8, 4)])

    assert result["key_insight"] is None
    assert result["insight_evidence"] is None


def test_personal_recommendations_are_limited_and_tied_to_reported_evidence():
    profile = analyze_user_records(
        [
            weekly_checkin(1, 2, 8, 4),
            {
                **weekly_checkin(2, 4, 6, 9),
                "workload_pressure": "High",
                "prompt_detail": 2,
            },
        ]
    )

    recommendations = generate_recommendations(profile)

    assert 1 <= len(recommendations) <= 3
    assert all(item["evidence"] and item["guidance"] for item in recommendations)
    assert any("changed by" in item["evidence"] for item in recommendations)
    assert any("High workload" in item["evidence"] for item in recommendations)


def test_user_analysis_endpoint_returns_insights_and_model_prediction(
    client,
    monkeypatch,
):
    from app.routes import component3

    monkeypatch.setattr(
        component3,
        "predict_next_week_for_user",
        lambda _records: {
            "status": "predicted",
            "target": "next_week_ai_study_share",
            "prediction": 42.5,
            "based_on_week": "Week 2",
        },
    )
    response = client.post(
        "/api/component3/student/analyze",
        json={
            "records": [
                weekly_checkin(1, 2, 8, 4),
                weekly_checkin(2, 3, 7, 5),
            ]
        },
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["data_scope"] == "user_data"
    assert body["research_training_data"] is False
    assert body["persistence"] is False
    assert body["prediction"]["prediction"] == 42.5
    assert body["profile"]["latest"]["ai_study_share"] == pytest.approx(30)


def test_user_analysis_remains_available_when_no_validated_model_exists(
    client,
    monkeypatch,
):
    from app.routes import component3

    def unavailable(_records):
        raise ModelNotAvailableError("No validated model is registered.")

    monkeypatch.setattr(component3, "predict_next_week_for_user", unavailable)
    response = client.post(
        "/api/component3/student/analyze",
        json={"records": [weekly_checkin(1, 2, 8, 4)]},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["profile"]["latest"]["ai_study_share"] == pytest.approx(20)
    assert body["prediction"]["status"] == "unavailable"
    assert body["prediction"]["message"] == "No validated model is registered."


def test_inference_uses_latest_user_week_and_shared_feature_contract(monkeypatch):
    class CaptureModel:
        def predict(self, features):
            self.features = features.copy()
            return [55.0]

    model = CaptureModel()
    feature_names = Component3FeaturePipeline().feature_names
    monkeypatch.setattr(
        inference,
        "load_registered_model",
        lambda: (
            model,
            {"feature_names": feature_names, "model_version": "test-version"},
        ),
    )

    result = inference.predict_next_week_for_user(
        [
            weekly_checkin(2, 3, 7, 5),
            weekly_checkin(1, 2, 8, 4),
        ]
    )

    assert result["prediction"] == 55.0
    assert result["based_on_week"] == "Week 2"
    assert result["model_version"] == "test-version"
    assert model.features.iloc[0]["ai_study_share"] == pytest.approx(30)
    assert model.features.iloc[0]["ai_share_change"] == pytest.approx(10)


def test_inference_returns_model_sensitivity_with_validation_context(monkeypatch):
    class SensitiveModel:
        def predict(self, features):
            return features["ai_study_share"].to_numpy()

    feature_names = Component3FeaturePipeline().feature_names
    references = {name: 0.0 for name in feature_names}
    monkeypatch.setattr(
        inference,
        "load_registered_model",
        lambda: (
            SensitiveModel(),
            {
                "feature_names": feature_names,
                "feature_reference_values": references,
                "model_version": "validated-v2",
                "model_type": "Linear Regression",
                "validation_status": "passed",
                "validation_method": "Expanding-window rolling-origin",
                "evaluation_metrics": {"mae": 5.2, "rmse": 6.4, "r2": 0.7},
            },
        ),
    )

    result = inference.predict_next_week_for_user(
        [weekly_checkin(1, 2, 8, 4)]
    )

    assert result["validation_status"] == "passed"
    assert result["evaluation_metrics"]["mae"] == 5.2
    assert result["model_factors"][0]["feature"] == "ai_study_share"
    assert result["model_factors"][0]["prediction_change_from_reference"] == 20
    assert "not causal" in result["explanation"]
