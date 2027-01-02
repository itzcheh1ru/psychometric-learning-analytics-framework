"""V5 research mode contracts. No fitting, participant records or private binaries in Git."""
import math
import os
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
from flask import Flask
from scipy.stats import norm

from app import create_app
from app.services.cognitive_offloading import v5_adapter
from app.services.cognitive_offloading.v5_adapter import FEATURES, LABELS, V5ResearchAdapter
from component1_streamlit_v4.scripts.anonymous_v5.features import INPUT_KEYS


API = "/api/component1/predict"


@pytest.fixture(scope="module")
def package():
    value = os.getenv("COMPONENT1_V5_TEST_PACKAGE")
    if not value:
        pytest.skip("Supply the private, frozen V5 package to exercise the full local demo")
    return Path(value)


@pytest.fixture(scope="module")
def demo(package):
    return create_app("development", component1_model="v5", component1_package=package)


@pytest.fixture
def answers():
    # The existing Medium demonstration profile.
    return {
        **dict.fromkeys(INPUT_KEYS, 3),
        "degree_field": "Computing_IT", "academic_year": 2, "age_group": 2,
        "ai_usage_freq": 2, "tools_used": ["ChatGPT", "Google Gemini"],
        "tasks_delegated": ["Explaining concepts", "Summarising materials"],
    }


def test_production_refuses_demo_before_loading(monkeypatch, tmp_path):
    monkeypatch.setenv("FLASK_ENV", "production")
    with pytest.raises(RuntimeError, match="local development"):
        create_app("development", component1_model="v5", component1_package=tmp_path)
    assert "component1_v5_service" not in create_app("production").extensions


@pytest.mark.parametrize("config", [None, "testing", "production", "staging"])
def test_v5_requires_explicit_development(config, tmp_path):
    with pytest.raises(RuntimeError, match="local development"):
        create_app(config, component1_model="v5", component1_package=tmp_path)


def test_invalid_model_combinations_do_not_fall_back_or_activate(tmp_path, monkeypatch):
    monkeypatch.delenv("FLASK_ENV", raising=False)
    for options in ({"component1_model": "v7"}, {"component1_package": tmp_path},
                    {"component1_model": "v5"}, {"component1_model": "v5",
                     "component1_package": tmp_path, "component1_test_adapter": object()}):
        with pytest.raises(ValueError):
            create_app("development", **options)
    monkeypatch.setenv("COMPONENT1_MODEL", "v5")
    monkeypatch.setenv("COMPONENT1_PACKAGE", str(tmp_path))
    assert "component1_v5_service" not in create_app().extensions


def test_central_startup_and_rollback(package, monkeypatch):
    monkeypatch.delenv("FLASK_ENV", raising=False)
    launched = []
    monkeypatch.setattr(Flask, "run", lambda self, **kw: launched.append((self, kw)))
    script = str(Path(__file__).resolve().parents[1] / "app.py")
    for flags in (["--component1-model", "v5", "--component1-package", str(package)], []):
        monkeypatch.setattr(sys, "argv", [script, "--port", "5047", *flags])
        runpy.run_path(script, run_name="__main__")
    (research, kwargs), (default, _) = launched
    assert kwargs["host"] == "127.0.0.1" and kwargs["port"] == 5047
    assert not kwargs["debug"] and not kwargs["use_debugger"] and not kwargs["use_reloader"]
    assert sorted(str(rule) for rule in research.url_map.iter_rules()) == sorted(
        str(rule) for rule in default.url_map.iter_rules()
    )
    for app, width, stage in [(research, 44, "research_demonstration"), (default, 68, "model_integrated")]:
        client = app.test_client()
        for page in ("/", "/dashboard", "/framework/", "/component1/", "/component2/",
                     "/component3/", "/component4/"):
            assert client.get(page).status_code == 200
        status = client.get("/api/component1/status").json
        integrated = client.get("/api/framework/status").json
        assert not integrated["single_combined_model"] and not integrated["overall_score_available"]
        assert len(integrated["components"]) == 4
        assert status["features_count"] == width
        assert integrated["components"][0]["stage"] == status["stage"] == stage


def test_research_cli_defaults_to_verified_v5_and_keeps_rollback_local(package, monkeypatch, tmp_path):
    monkeypatch.delenv("FLASK_ENV", raising=False)
    monkeypatch.setenv("COMPONENT1_V5_PACKAGE", str(package))
    launched = []
    monkeypatch.setattr(Flask, "run", lambda self, **kw: launched.append((self, kw)))
    script = str(Path(__file__).resolve().parents[1] / "app.py")
    for flags, width in (([], 44), (["--component1-model", "v4"], 68),
                         (["--component1-package", str(package)], 44)):
        if flags:
            # Rollback ignores unusable package settings. An explicit package takes priority.
            monkeypatch.setenv("COMPONENT1_V5_PACKAGE", str(tmp_path / "missing"))
        monkeypatch.setattr(sys, "argv", [script, "--research", *flags])
        runpy.run_path(script, run_name="__main__")
        app, options = launched[-1]
        assert app.config["RESEARCH_PROFILE"] and options["host"] == "127.0.0.1"
        assert not any(options[k] for k in ("debug", "use_reloader", "use_debugger"))
        client = app.test_client()
        assert client.get("/api/component1/status").json["features_count"] == width
        assert client.get("/dashboard", headers={"Forwarded": "proxy"}).status_code == 403
        assert client.get("/dashboard", environ_overrides={"REMOTE_ADDR": "192.0.2.1"}).status_code == 403
        assert client.get("/dashboard", base_url="http://example.org").status_code == 400


def test_research_never_activates_implicitly_or_silently_falls_back(monkeypatch, tmp_path):
    monkeypatch.setenv("COMPONENT1_V5_PACKAGE", str(tmp_path / "missing"))
    monkeypatch.setenv("FLASK_ENV", "development")
    for config in (None, "development", "production"):
        app = create_app(config)
        assert not app.config.get("RESEARCH_PROFILE")
        assert app.test_client().get("/api/component1/status").json["features_count"] == 68
    with pytest.raises(ValueError, match="directory"):
        create_app("development", research=True)
    monkeypatch.delenv("COMPONENT1_V5_PACKAGE")
    with pytest.raises(ValueError, match="COMPONENT1_V5_PACKAGE"):
        create_app("development", research=True)
    with pytest.raises(ValueError, match="boolean"):
        create_app("development", research="false")
    with pytest.raises(ValueError, match="test adapter"):
        create_app("development", research=True, component1_model="v4", component1_test_adapter=object())
    rollback = create_app("development", research=True, component1_model="v4")
    assert not rollback.debug and rollback.test_client().get("/api/component1/status").json["features_count"] == 68


@pytest.mark.parametrize("choice", [None, "v4", "v5"])
def test_research_profile_rejects_nonlocal_configuration_for_every_version(monkeypatch, choice):
    for config in (None, "production", "testing", "staging"):
        with pytest.raises(RuntimeError, match="local development"):
            create_app(config, research=True, component1_model=choice)
    monkeypatch.setenv("FLASK_ENV", "production")
    with pytest.raises(RuntimeError, match="local development"):
        create_app("development", research=True, component1_model=choice)


def test_untrusted_checksums_do_not_enable_deserialization(tmp_path, monkeypatch):
    monkeypatch.setattr(v5_adapter.joblib, "load", lambda *_: pytest.fail("Unverified pickle"))
    (tmp_path / "candidate_manifest.json").write_text("{}")
    (tmp_path / "candidate.joblib").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        V5ResearchAdapter.from_package(tmp_path)
    with pytest.raises(ValueError, match="directory"):
        V5ResearchAdapter.from_package(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="regular"):
        V5ResearchAdapter.from_package(empty)


def test_mismatched_model_rejected_before_joblib(package, tmp_path, monkeypatch):
    (tmp_path / "candidate_manifest.json").write_bytes((package / "candidate_manifest.json").read_bytes())
    (tmp_path / "candidate.joblib").write_bytes(b"not the selected model")
    monkeypatch.setattr(v5_adapter.joblib, "load", lambda *_: pytest.fail("Unverified pickle"))
    with pytest.raises(ValueError, match="checksum mismatch for candidate.joblib"):
        V5ResearchAdapter.from_package(tmp_path)
    link = tmp_path / "alias"
    link.symlink_to(package, target_is_directory=True)
    with pytest.raises(ValueError, match="directory"):
        V5ResearchAdapter.from_package(link)


@pytest.mark.parametrize("score, expected", [
    (2.667, "Low"), (math.nextafter(2.667, 4), "Medium"),
    (3.5, "Medium"), (math.nextafter(3.5, 4), "High"),
])
def test_unrounded_thresholds_and_residual_probabilities(score, expected):
    adapter = V5ResearchAdapter(None, .62)
    label, p = adapter._decision(score)
    assert label == expected
    lo, hi = norm.cdf([2.667, 3.5], loc=score, scale=.62)
    assert p == pytest.approx(dict(low=lo, medium=hi-lo, high=1-hi))
    assert sum(p.values()) == pytest.approx(1)
    assert all(0 <= v <= 1 for v in p.values())


def test_no_default_or_production_switch(demo, answers):
    service = demo.extensions["component1_v5_service"]
    assert service.reload_model() and not demo.debug and not demo.testing
    assert service.get_status()["production_activation"] is False
    for config in ("production", "development", "testing"):
        client = create_app(config).test_client()
        assert client.get("/api/component1/status").json["features_count"] == 68
        assert "research_demo" not in client.post(API, json=answers).json
    assert demo.test_client().get("/api/component1/status").json["features_count"] == 44


@pytest.fixture(params=["v4", "v5"], ids=["rollback", "research-default"])
def research_client(request, monkeypatch):
    monkeypatch.setenv("FLASK_ENV", "development")
    if request.param == "v4":
        return create_app("development", research=True, component1_model="v4").test_client()
    package = request.getfixturevalue("package")
    return create_app("development", research=True, component1_package=package).test_client()


def test_legacy_validator_reports_active_research_stage(research_client):
    status = research_client.get("/api/component1/status").get_json()
    response = research_client.post("/api/component1/validate-input", json={
        "participant_reference": "TEST-RELEASE",
        "genai_usage_frequency": "Very Frequently",
        "weekly_genai_usage": "Less than 1 hour",
        "academic_purpose": "Other academic use",
        "verification_frequency": "Always",
        "independent_learning": "Very Low",
    })
    assert response.status_code == 200
    assert response.json["research_stage"] == status["stage"]
    assert response.json["model_ready"] == status["prediction_available"]


def test_demo_is_local_only(research_client, answers):
    client = research_client
    assert client.get("/component1/", base_url="http://example.org").status_code == 400
    assert client.get("/component1/", environ_overrides={"REMOTE_ADDR": "192.0.2.21"}).status_code == 403
    assert client.post(API, json=answers, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/component1/status", headers={"X-Forwarded-For": "127.0.0.1"}).status_code == 403
    for header in ("Forwarded", "X-Forwarded-Host", "X-Real-IP"):
        assert client.get("/dashboard", headers={header: "localhost"}).status_code == 403
    assert client.post(API, json=answers, headers={"Origin": "http://localhost:9012"}).status_code == 403
    assert client.post(API, json=answers, headers={"Origin": "http://localhost"}).status_code == 200


def test_same_questionnaire_and_exploratory_disclosure(demo):
    v4 = create_app("testing").test_client().get("/component1/").get_data(as_text=True)
    v5 = demo.test_client().get("/component1/").get_data(as_text=True)
    assert v4.split("<form", 1)[1].split("</form>")[0] == v5.split("<form", 1)[1].split("</form>")[0]
    assert all(t in v5 for t in ("V5 research demo", "57.18%", "53.99%", "44 features",
                                 "No independent validation", "SHAP (score points)"))
    assert "V5 research demo" not in v4 and "68 predictors" not in v5


@pytest.mark.parametrize("change", [
    {"age_group": 0}, {"academic_year": 7}, {"ai_usage_freq": 5}, {"Q2_verify_info": True},
    {"Q3_compare_sources": 1.5}, {"Q4_check_accuracy": None}, {"tools_used": []},
    {"tools_used": ["ChatGPT", "ChatGPT"]}, {"tasks_delegated": "Writing assignments"},
    {"degree_field": "PRIVATE_VALUE"}, {"Q10_rely_memory": 5}, {"co_score": 2},
])
def test_invalid_or_leaking_inputs_are_rejected(demo, answers, change):
    r = demo.test_client().post(API, json={"user_inputs": {**answers, **change}})
    assert r.status_code == 400 and r.json["predicted_category"] is None
    assert b"PRIVATE_VALUE" not in r.data


def test_missing_inputs_and_request_metadata(demo, answers):
    client = demo.test_client()
    missing = answers.copy()
    missing.pop("tools_used")
    for payload in [[], {}, missing, {"user_inputs": answers, "co_score": 3},
                    *[dict(user_inputs=answers, top_factors_count=x) for x in (True, 0, 45, "5")]]:
        assert client.post(API, json=payload).status_code == 400
    assert client.post(API, data="{", content_type="application/json").status_code == 400


def test_model_and_all_factor_contributions(package, demo, answers):
    adapter = V5ResearchAdapter.from_package(package)
    frame = adapter.transform_inputs(answers)
    assert tuple(frame.columns) == FEATURES and len(FEATURES) == 44
    assert all(name in LABELS and LABELS[name] != name for name in FEATURES)
    np.testing.assert_allclose(frame.iloc[0, -3:], [.5, .5, .5])
    score = float(adapter.model.predict(frame)[0])
    assert score == pytest.approx(2.765984511802637)
    full = demo.test_client().post(API, json=dict(answers, top_factors_count=44)).json
    assert full["raw_regression_score"] == pytest.approx(score)
    assert full["predicted_category"] == "Medium" and full["continuous_risk_score"] == score
    assert full["confidence"] == full["probabilities"]["medium"]
    assert full["explanation_units"] == "continuous_score_points"
    assert full["explanation_other_contribution"] == 0
    actual = {t["feature_name"]: t["linear_shap_contribution"] for t in full["top_contributing_factors"]}
    scaler = adapter.model["scale"]
    expected = (frame.to_numpy()[0] - scaler.mean_) * adapter.model["model"].coef_ / scaler.scale_
    np.testing.assert_allclose([actual[k] for k in FEATURES], expected, atol=1e-13, rtol=0)
    assert min(actual.values()) < 0 < max(actual.values())
    res = demo.test_client().post(API, json={"user_inputs": answers})
    assert res.status_code == 200 and "no-store" in res.headers["Cache-Control"]
    explanation = res.json
    assert explanation["top_contributing_factors"] == full["top_contributing_factors"][:5]
    shown = sum(f["linear_shap_contribution"] for f in explanation["top_contributing_factors"])
    total = explanation["explanation_base_value"] + shown + explanation["explanation_other_contribution"]
    assert total == pytest.approx(score, abs=1e-12)


def test_score_clipping_preserves_explanation_and_warns(demo, answers):
    high = dict(answers, academic_year=6, ai_usage_freq=4, ai_time_per_week=5,
                Q20_task_delegation_freq=5, Q1_direct_use_freq=5, Q22_effort_on_ai_answers=1,
                Q30_trust_accuracy=5, Q33_trust_appropriate_support=5)
    for key in INPUT_KEYS[10:18]:
        high[key] = 1
    d = demo.test_client().post(API, json=high).json
    assert d["predicted_category"] == "High" and d["continuous_risk_score"] <= 5
    assert d["explanation_output_value"] == d["raw_regression_score"]
    assert any("Postgraduate" in msg for msg in d["warnings"])
    assert d["raw_regression_score"] > 5
    assert d["continuous_risk_score"] == 5 and d["warnings_count"] == 2
