"""Software-only package checks. No owner approvals, private models or diary rows in Git."""
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from app import create_app, research_resources as rr
from app.services.longitudinal import analysis_service
from app.services.retention import model_engine


@pytest.fixture
def resources(tmp_path, monkeypatch):
    monkeypatch.setenv("FLASK_ENV", "development")
    files = {}
    for name in rr.MODELS:
        payload = name.encode()  # inert bytes, never unpickled
        (tmp_path / name).write_bytes(payload)
        files[name] = sha256(payload).hexdigest()
    for name in rr.METADATA:
        files[name] = sha256((rr.ROOT / "models" / name).read_bytes()).hexdigest()
    manifest = {"scope": "J26-DS-310/local-research-v1", "component4": files, "component3": None}

    def seal():
        payload = json.dumps(manifest).encode()
        (tmp_path / "team-resources.json").write_bytes(payload)
        digest = sha256(payload).hexdigest()
        monkeypatch.setenv("J26_RESEARCH_MANIFEST_SHA256", digest)
        return digest

    def reject(_):
        pytest.fail("Deserialization before validating the complete package")

    monkeypatch.setattr(rr, "pickle", SimpleNamespace(loads=reject))
    seal()
    return manifest, seal


def test_only_explicit_local_profile_accepts_private_assets(resources, tmp_path):
    with pytest.raises(ValueError, match="require --research"):
        create_app("development", research_resources=tmp_path)
    with pytest.raises(RuntimeError, match="local development"):
        create_app("production", research=True, research_resources=tmp_path)
    assert "research_resources" not in create_app("development").extensions
    with pytest.raises(ValueError, match="outside"):
        rr.load_resources(rr.ROOT, "0" * 64)


@pytest.mark.parametrize("change", ["no-pin", "manifest", "metadata", "model", "missing", "extra"])
def test_integrity_errors_stop_before_loading(resources, tmp_path, change):
    doc, seal = resources
    digest = seal()
    if change == "no-pin":
        digest = ""
    elif change == "manifest":
        (tmp_path / "team-resources.json").write_bytes(b"{}")
    elif change == "metadata":
        doc["component4"][rr.METADATA[-1]] = "0" * 64
        digest = seal()
    elif change == "model":
        (tmp_path / rr.MODELS[-1]).write_bytes(b"changed")
    elif change == "missing":
        (tmp_path / rr.MODELS[-1]).unlink()
    else:
        doc["component4"]["../other.pkl"] = "0" * 64
        digest = seal()
    with pytest.raises(ValueError):
        rr.load_resources(tmp_path, digest)


def test_no_implicit_diary_or_cross_app_model_cache(tmp_path, resources, monkeypatch):
    def software_only(data):
        if data == rr.MODELS[0].encode():
            return dict.fromkeys(("scaler", "rf_classifier", "rf_regressor"))
        return SimpleNamespace(predict=lambda _: [1])

    monkeypatch.setattr(rr.pickle, "loads", software_only)
    previous = object()
    monkeypatch.setattr(model_engine, "_MODEL_BUNDLE", previous)
    # A stray local file must never supply data to the configured app.
    stray = tmp_path / "ignored.csv"
    stray.write_bytes(b"unrelated\nignored\n")
    monkeypatch.setattr(analysis_service, "data_file", stray)
    app = create_app("development", research=True, component1_model="v4", research_resources=tmp_path)
    with app.app_context():
        assert rr.active_resources().models[rr.MODELS[0]] is model_engine.get_model_bundle()
        assert analysis_service.get_dataset().empty
    assert model_engine.get_model_bundle() is previous
    assert rr.active_resources() is None
    assert not app.test_client().get("/api/component3/status").json["dataset_ready"]


def test_unapproved_or_invalid_diary_input_is_rejected(tmp_path, resources):
    doc, seal = resources
    raw = b"email,study_week\nprivate-marker,1\n"
    (tmp_path / rr.WEEKLY).write_bytes(raw)
    entry = {"sha256": sha256(raw).hexdigest(), "scope": "consented_deidentified_weekly_aggregates",
             "approval_reference": ""}
    doc["component3"] = entry
    with pytest.raises(ValueError, match="consent"):
        rr.load_resources(tmp_path, seal())
    entry["approval_reference"] = "INVALID-INPUT-TEST-ONLY"
    with pytest.raises(ValueError, match="^Invalid de-identified weekly aggregate input"):
        rr.load_resources(tmp_path, seal())


def test_weekly_contract_and_aggregate_endpoints(monkeypatch):
    # Isolated parser and route test, deliberately independent of any authorization record.
    row = dict.fromkeys(rr.WEEKLY_COLUMNS)
    row.update(participant_reference="SOFTWARE-TEST", study_week=1, ai_study_hours=1,
               independent_study_hours=3, prompt_count=2, workload_pressure="Low")
    data = pd.DataFrame([row, dict(row, study_week=2, study_pattern_shift=0)])
    weekly = rr._parse_weekly(data.to_csv(index=False).encode())
    monkeypatch.setenv("FLASK_ENV", "development")
    app = create_app("development", research=True, component1_model="v4")
    app.extensions["research_resources"] = rr.ResearchResources({}, weekly)
    client = app.test_client()
    assert client.get("/api/component3/status").json["trend_analysis_available"]
    assert client.get("/api/component3/study-share").json[0]["ai_study_share"] == 25
    for endpoint in ("summary", "study-hours", "prompt-frequency", "prompt-detail",
                     "productivity", "study-methods", "workload-comparison", "prompt-purposes",
                     "study-shift", "data-coverage"):
        response = client.get("/api/component3/" + endpoint)
        assert response.status_code == 200 and b"SOFTWARE-TEST" not in response.data
    for invalid in (data.assign(email="test"), data.assign(study_week=1),
                    data.assign(prompt_purpose="uncoded free text"), data.assign(prompt_count="bad")):
        with pytest.raises(ValueError, match="Invalid de-identified"):
            rr._parse_weekly(invalid.to_csv(index=False).encode())


def test_private_release_package(monkeypatch):
    """Require actual model execution in the opt-in team release check."""
    directory = os.getenv("J26_TEST_RESOURCES")
    if not directory:
        pytest.skip("Set J26_TEST_RESOURCES for the private release check")
    monkeypatch.setenv("FLASK_ENV", "development")
    app = create_app("development", research=True, component1_model="v4",
                     research_resources=Path(directory))
    client = app.test_client()
    assert client.get("/api/component3/status").status_code == 200
    assert client.post("/api/component4/predict-risk", json={}).json["model_used"].startswith("Random Forest")
    for step in ("immediate", "delayed"):
        schema = rr.ROOT / "models" / f"{step}_recall_feature_sets.json"
        fields = json.loads(schema.read_text(encoding="utf-8"))
        for group, key in (("genai_assisted", "genai"), ("brain_only", "brain")):
            names = fields["features"][group] if step == "immediate" else fields[f"{key}_features"]
            response = client.post(f"/api/component4/predict-{step}-recall", json={
                "condition": group, "features": dict.fromkeys(names, 1),
            })
            assert response.status_code == 200
            assert 0 <= response.json[f"predicted_{step}_recall"] <= (10 if step == "immediate" else 1)
