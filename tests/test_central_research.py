"""Local release checks for the central Flask app. Only software examples are used."""
import json
import os
from pathlib import Path

import pytest

from app import create_app


MODELS = Path(__file__).resolve().parents[1] / "models"


def _read(client, path):
    response = client.get(path)
    assert response.status_code == 200, path
    assert response.is_json and response.cache_control.no_store, path
    return response.get_json()


@pytest.fixture(params=["v4", None], ids=["rollback", "research"])
def protected_client(request, monkeypatch):
    version = request.param
    monkeypatch.setenv("FLASK_ENV", "development")
    if version is None:
        package = os.getenv("COMPONENT1_V5_TEST_PACKAGE")
        if not package:
            pytest.skip("Supply the private V5 test package for the central research check")
        monkeypatch.setenv("COMPONENT1_V5_PACKAGE", package)

    client = create_app("development", research=True, component1_model=version).test_client()
    assert _read(client, "/api/component1/status")["features_count"] == (68 if version == "v4" else 44)
    return client


def test_four_components_in_protected_profile(protected_client):
    standard = create_app("development").test_client()
    client = protected_client
    for path in ("/", "/dashboard", "/framework/", "/component1/", "/component2/",
                 "/component3/", "/component4/"):
        response = client.get(path)
        assert response.status_code == 200 and response.mimetype == "text/html", path

    status = _read(client, "/api/component1/status")
    framework = _read(client, "/api/framework/status")
    assert status["prediction_available"] and status["explainability_available"]
    assert not framework["single_combined_model"] and not framework["overall_score_available"]
    components = framework["components"]
    assert [entry["id"] for entry in components] == ["c1", "c2", "c3", "c4"]
    assert components[0]["stage"] == status["stage"] and components[0]["analysis_ready"]
    assert components[1:] == _read(standard, "/api/framework/status")["components"][1:]
    for number in (2, 3, 4):
        for resource in ("status", "specification"):
            path = f"/api/component{number}/{resource}"
            assert _read(client, path) == _read(standard, path), path


def test_retention_preview_and_optional_models(protected_client):
    """A successful page or risk response alone does not prove model availability."""
    client = protected_client
    risk = client.post("/api/component4/predict-risk", json={})
    assert risk.status_code == 200
    has_bundle = (MODELS / "component4_trained_pipeline.pkl").is_file()
    expected = "Random Forest" if has_bundle else "Heuristic Rule Fallback"
    assert risk.get_json()["model_used"].startswith(expected)

    for timepoint in ("immediate", "delayed"):
        schema = MODELS / f"{timepoint}_recall_feature_sets.json"
        feature_sets = json.loads(schema.read_text(encoding="utf-8"))
        for condition, prefix in (("brain_only", "brain"), ("genai_assisted", "genai")):
            if timepoint == "immediate":
                names = feature_sets["features"][condition]
                filename = f"{condition}_immediate_recall_model.pkl"
            else:
                names = feature_sets[f"{prefix}_features"]
                filename = f"{prefix}_delayed_recall_model.pkl"
            payload = {"condition": condition, "features": dict.fromkeys(names, 1)}
            response = client.post(f"/api/component4/predict-{timepoint}-recall", json=payload)
            if (MODELS / filename).is_file():
                assert response.status_code == 200, filename
                result = response.get_json()
                assert result["condition"] == condition
                assert 0 <= result[f"predicted_{timepoint}_recall"] <= (10 if timepoint == "immediate" else 1)
            else:
                assert response.status_code == 503 and response.get_json()["error"], filename
