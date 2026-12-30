"""Regression coverage for the active-model display and defensive input handling."""

import json

import joblib
import pytest

from app.services.cognitive_offloading.integration_service import (
    Component1IntegrationServiceV4,
    CONTINUOUS_REG_FILE,
    METADATA_FILE,
    get_predictor_v4,
)
from app.services.cognitive_offloading.model_service import (
    CognitiveOffloadingModelService,
    model_service,
)


def test_deferred_flask_service_loads_on_first_use(monkeypatch):
    calls = []

    def record_load(service):
        calls.append(service)
        service._predictor = get_predictor_v4()

    monkeypatch.setattr(CognitiveOffloadingModelService, "_load_predictor", record_load)
    service = CognitiveOffloadingModelService(defer_load=True)
    assert calls == []
    assert service.get_display_details()["version_label"] == "Version 4"
    assert service.is_model_available()
    assert calls == [service]


def test_v4_model_details_keep_existing_labels(client):
    page = client.get("/component1/").get_data(as_text=True)

    assert "Calibrated Model Integrated (Version 4 Active)" in page
    assert "Low &le; 2.667 &middot; Medium 2.668&ndash;3.500 &middot; High &gt; 3.500" in page
    assert 'data-score-min="1.0" data-score-max="5.0"' in page


def test_candidate_display_and_probability_labels_follow_artifact(
    client, monkeypatch, tmp_path
):
    v4 = get_predictor_v4()
    candidate_file = tmp_path / "display-fixture.joblib"
    metadata_file = tmp_path / "display-fixture.json"
    joblib.dump(
        {
            "estimator": v4.model,
            "residual_std": v4.residual_std,
            "cut1": 2.125,
            "cut2": 3.25,
        },
        candidate_file,
    )
    metadata = {**v4.metadata, "pipeline_version": "fixture_candidate_5"}
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    candidate = Component1IntegrationServiceV4.from_paths(
        candidate_file, metadata_file, CONTINUOUS_REG_FILE, data_file=None
    )
    monkeypatch.setattr(model_service, "_load_pending", False)
    monkeypatch.setattr(model_service, "_predictor", candidate)

    page = client.get("/component1/").get_data(as_text=True)
    assert "Calibrated Model Integrated (fixture_candidate_5 Active)" in page
    assert "Calibrated Model Integrated (Version 4 Active)" not in page
    assert "--c1-risk-cut-low: 28.125%; --c1-risk-cut-high: 56.25%" in page
    assert "Medium Risk (2.125 &lt; score &le; 3.250)" in page

    response = client.post("/api/component1/predict", json={"Q1_direct_use_freq": 3})
    assert response.status_code == 200
    assert "Low <= 2.125, Medium 2.125 < score <= 3.250, High > 3.250" in (
        response.get_json()["probability_interpretation"]
    )


@pytest.mark.parametrize("cut1,cut2", [(float("nan"), 3.5), (0.8, 3.5), (4.0, 3.5)])
def test_invalid_cutoffs_cannot_produce_a_display(cut1, cut2, tmp_path):
    v4 = get_predictor_v4()
    artifact = tmp_path / "invalid-cutoff-fixture.joblib"
    joblib.dump({"estimator": v4.model, "cut1": cut1, "cut2": cut2}, artifact)

    with pytest.raises(ValueError, match="Invalid decision cutoffs"):
        Component1IntegrationServiceV4.from_paths(
            artifact, METADATA_FILE, CONTINUOUS_REG_FILE, data_file=None
        )


def test_unavailable_model_omits_model_claims_and_scale(client, monkeypatch):
    monkeypatch.setattr(model_service, "_load_pending", False)
    monkeypatch.setattr(model_service, "_predictor", None)

    page = client.get("/component1/").get_data(as_text=True)
    assert "Currently unavailable" in page
    assert "Version 4 Active" not in page
    assert 'id="scoreSpectrumMarker"' not in page
    assert client.post("/api/component1/predict", json={"Q1_direct_use_freq": 3}).status_code == 503


def test_malformed_prediction_inputs_are_handled_without_echoing_them(client):
    response = client.post(
        "/api/component1/predict",
        json={
            "Q1_direct_use_freq": 3,
            "Q2_verify_info": [1, 2],
            "Q3_compare_sources": "PRIVATE_FIXTURE_TEXT",
            "degree_field": ["Computing_IT", "Engineering"],
            "tools_used": 123,
            "tasks_delegated": {"writing": True},
            "name_PRIVATE_FIXTURE_PERSON": "PRIVATE_FIXTURE_VALUE",
            "PRIVATE_FIXTURE_KEY": True,
        },
    )

    assert response.status_code == 200
    assert "PRIVATE_FIXTURE" not in response.get_data(as_text=True)
    assert any("Unparseable non-scalar" in warning for warning in response.get_json()["warnings"])
