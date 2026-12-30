import pytest

from app import create_app


class OrdinalTestPredictor:
    prediction_kind = "ordinal_classification"
    model = object()
    feature_names = ["ai_usage_freq"]
    metadata = {"champion_model": "Fixture cumulative logistic", "pipeline_version": "fixture"}

    def predict(self, inputs, top_factors_count=5):
        if not inputs:
            return {"status": "validation_error"}
        return {
            "status": "success",
            "prediction_kind": self.prediction_kind,
            "predicted_category": "High",
            "continuous_risk_score": None,
            "probabilities": {"low": 0.2, "medium": 0.3, "high": 0.5},
            "explanation_units": "high_risk_probability_points",
            "top_contributing_factors": [{"feature_name": "ai_usage_freq", "contribution": 3.0}][:top_factors_count],
        }


@pytest.mark.parametrize("configuration", [None, "production", "development"])
def test_fixture_adapter_requires_explicit_testing(configuration, monkeypatch):
    monkeypatch.setenv("FLASK_ENV", "testing")
    with pytest.raises(ValueError, match="explicit testing"):
        create_app(configuration, component1_test_adapter=OrdinalTestPredictor())


def test_ordinal_route_and_display_use_an_isolated_adapter():
    isolated = create_app("testing", component1_test_adapter=OrdinalTestPredictor())
    payload = {"ai_usage_freq": 4}

    with isolated.test_client() as client:
        assert client.get("/api/component1/status").json["fixture_only"] is True
        result = client.post("/api/component1/predict", json=payload)
        assert result.status_code == 200
        assert result.json["continuous_risk_score"] is None
        assert result.json["predicted_category"] == "High"
        assert result.json["explanation_units"] == "high_risk_probability_points"
        assert client.post("/api/component1/predict", json={}).status_code == 400

        html = client.get("/component1/").get_data(as_text=True)
        assert 'id="c1OrdinalRiskBands"' in html
        assert 'id="continuousScoreVal"' not in html
        assert 'id="scoreSpectrumMarker"' not in html
        assert "SHAP (percentage points)" in html
        assert "Software-fixture prediction" in html

    default = create_app("testing").test_client()
    original = default.post("/api/component1/predict", json=payload)
    assert original.status_code == 200
    assert "prediction_kind" not in original.json
    assert isinstance(original.json["continuous_risk_score"], float)
    assert "linear_shap_contribution" in original.json["top_contributing_factors"][0]

    isolated.testing = False
    restored = isolated.test_client().post("/api/component1/predict", json=payload)
    assert restored.json == original.json


def test_injected_fixture_ridge_response_identifies_fixture_calibration():
    class FixtureRegressor:
        model = object()
        metadata = {"data_scope": "software_test_fixtures_only"}

        def predict(self, inputs, top_factors_count=5):
            return {"status": "success", "continuous_risk_score": 3.1,
                    "probability_interpretation": "Calibrated on undergraduate peer data.",
                    "warnings": ["Imputed using peer cohort median."]}

    client = create_app("testing", component1_test_adapter=FixtureRegressor()).test_client()
    response = client.post("/api/component1/predict", json={"ai_usage_freq": 4})
    assert response.status_code == 200
    assert response.json["data_scope"] == "software_test_fixtures_only"
    assert response.json["continuous_risk_score"] == 3.1
    assert "software fixtures" in response.json["probability_interpretation"]
    assert response.json["warnings"] == ["Imputed using software fixture median."]
