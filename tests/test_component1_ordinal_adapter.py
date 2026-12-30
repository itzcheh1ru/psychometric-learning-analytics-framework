from hashlib import sha256
import json

import numpy as np
import pytest

from app.services.cognitive_offloading import integration_service as v4
from app.services.cognitive_offloading.ordinal_adapter import (
    CLASS_NAMES,
    FIXTURE_SCOPE,
    UI_INPUT_FIELDS,
    OrdinalFixtureAdapter,
)


def _write_json(path, payload):
    data = json.dumps(payload).encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


@pytest.fixture
def ordinal_package(tmp_path):
    metadata = json.loads(v4.METADATA_FILE.read_bytes())
    features = metadata["feature_names"]
    profile = [name for name in features if name in UI_INPUT_FIELDS
               or name.startswith(("faculty_", "tool_", "delegate_"))
               or name in {"count_tools_used", "count_tasks_delegated", "composite_verification",
                           "composite_autonomy", "idx_delegation_intensity", "idx_passive_adoption"}]
    profile += ["trust_visible_items", "automation_bias_visible_items"]
    coefficients = np.zeros((2, len(profile)))
    coefficients[:, profile.index("Q3_compare_sources")] = [-.2, -.5]
    coefficients[:, profile.index("Q8_complete_without_ai")] = [.2, .6]
    model = {
        "reference_medians": metadata["reference_medians"],
        "profile_feature_names": profile,
        "coefficients": coefficients.tolist(),
        "intercepts": [-1, 1],
        "imputer_statistics": [0] * len(profile),
        "scale_means": [3] * len(profile),
        "scale_scales": [1] * len(profile),
        "calibration_coefficients": [1, 1, 1],
        "calibration_intercepts": [0, -4, 2],
        "shap_background": [[3] * len(features)] * 8,
    }
    manifest = {
        "kind": FIXTURE_SCOPE,
        "format_version": 1,
        "architecture": "cumulative_logistic",
        "class_order": list(CLASS_NAMES),
        "feature_names": features,
        "ui_input_fields": list(UI_INPUT_FIELDS),
        "decision_policy": "native_argmax",
        "calibration": "sigmoid_ovr",
        "risk_cutoffs": [v4.DEFAULT_CUT1, v4.DEFAULT_CUT2],
        "hyperparameters": {"C": .296, "class_weight": "balanced"},
        "source_artifact_sha256": "a" * 64,
        "artifact_sha256": _write_json(tmp_path / "ordinal_model.json", model),
    }
    return tmp_path, manifest


@pytest.fixture
def predictor(ordinal_package):
    path, manifest = ordinal_package
    manifest_sha = _write_json(path / "ordinal_manifest.json", manifest)
    return OrdinalFixtureAdapter.from_package(path, manifest_sha256=manifest_sha)


@pytest.fixture
def browser_answers():
    return {
        **dict.fromkeys(UI_INPUT_FIELDS, "3"),
        "degree_field": "Engineering",
        "tools_used": ["ChatGPT"],
        "tasks_delegated": ["Explaining concepts"],
        "Q3_compare_sources": "4",
        "Q8_complete_without_ai": "4",
    }


def test_ordered_calibrated_prediction_retains_native_decision(predictor, browser_answers):
    frame, _ = predictor.transform_inputs(browser_answers)
    label, probabilities = predictor.predict_features(frame)
    report = predictor.predict(browser_answers)
    assert report["status"] == "success"
    assert report["prediction_kind"] == "ordinal_classification"
    assert report["predicted_category"] == CLASS_NAMES[label[0]] == "Medium"
    assert probabilities[0].argmax() == 2
    assert probabilities[0].sum() == pytest.approx(1)
    assert (probabilities >= 0).all()
    assert report["continuous_risk_score"] is None and report["raw_regression_score"] is None

    crossing_row = frame.copy()
    crossing_row["Q3_compare_sources"] = 20
    native = predictor._native_probabilities(crossing_row.to_numpy())
    assert native[0, 1] == 0
    assert (native >= 0).all() and native.sum() == pytest.approx(1)


def test_probability_shap_returns_signed_additive_consistent_explanations(predictor, browser_answers):
    report = predictor.predict(browser_answers, top_factors_count=2)
    assert predictor.predict(browser_answers, top_factors_count=2) == report
    assert report["explanation_units"] == "high_risk_probability_points"
    factors = report["top_contributing_factors"]
    assert len(factors) == 2
    assert any(factor["contribution"] > 0 for factor in factors)
    assert any(factor["contribution"] < 0 for factor in factors)
    assert all(factor["human_label"] and factor["plain_explanation"] for factor in factors)
    reconstructed = report["explanation_base_value"] + report["explanation_other_contribution"]
    reconstructed += sum(factor["contribution"] for factor in factors)
    assert reconstructed == pytest.approx(report["probabilities"]["high"] * 100)


@pytest.mark.parametrize(("key", "invalid"), [
    ("Q2_verify_info", None), ("Q2_verify_info", True), ("Q2_verify_info", "9"),
    ("tools_used", []), ("tools_used", ["ChatGPT", "ChatGPT"]), ("tasks_delegated", [{"invalid": True}]),
])
def test_ordinal_invalid_questionnaire_returns_safe_error(predictor, browser_answers, key, invalid):
    report = predictor.predict({**browser_answers, key: invalid})
    assert report["status"] == "validation_error"
    assert report["continuous_risk_score"] is None
    assert report["probabilities"] is None


def test_incompatible_manifest_digest_and_tampered_artifact_rejected(ordinal_package):
    path, manifest = ordinal_package
    invalid_order = {**manifest, "class_order": list(reversed(CLASS_NAMES))}
    digest = _write_json(path / "ordinal_manifest.json", invalid_order)
    with pytest.raises(ValueError, match="Unsupported ordinal fixture"):
        OrdinalFixtureAdapter.from_package(path, manifest_sha256=digest)
    digest = _write_json(path / "ordinal_manifest.json", manifest)
    with pytest.raises(ValueError, match="checksum mismatch"):
        OrdinalFixtureAdapter.from_package(path, manifest_sha256="a" * 64)
    (path / "ordinal_model.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        OrdinalFixtureAdapter.from_package(path, manifest_sha256=digest)


def test_correctly_hashed_ordinal_artifact_with_invalid_scale_rejected(ordinal_package):
    path, manifest = ordinal_package
    model_path = path / "ordinal_model.json"
    model = json.loads(model_path.read_bytes())
    model["scale_scales"][0] = 0
    manifest["artifact_sha256"] = _write_json(model_path, model)
    digest = _write_json(path / "ordinal_manifest.json", manifest)
    with pytest.raises(ValueError, match="scale values must be positive"):
        OrdinalFixtureAdapter.from_package(path, manifest_sha256=digest)


def test_v4_env_loader_rejects_labelled_fixture_before_deserialization(tmp_path, monkeypatch):
    metadata = json.loads(v4.METADATA_FILE.read_bytes())
    metadata.update(data_scope=FIXTURE_SCOPE)
    path = tmp_path / "fixture_metadata.json"
    _write_json(path, metadata)
    isolated = v4.Component1IntegrationServiceV4.from_paths(v4.CHAMPION_MODEL_FILE, path, data_file=None)
    assert isolated.metadata["data_scope"] == FIXTURE_SCOPE

    def unexpected_deserialization(_):
        pytest.fail("Scope validation must precede deserialization.")

    monkeypatch.setenv("COMPONENT1_METADATA_PATH", str(path))
    monkeypatch.setattr(v4.Component1IntegrationServiceV4, "_instance", None)
    monkeypatch.setattr(v4.joblib, "load", unexpected_deserialization)
    with pytest.raises(ValueError, match="explicitly isolated paths"):
        v4.get_predictor_v4()
