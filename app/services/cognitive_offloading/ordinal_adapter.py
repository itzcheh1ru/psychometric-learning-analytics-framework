"""Inference for a checksummed ordinal package used by isolated Component 1 tests."""
from hashlib import sha256
import json
from numbers import Real
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from app.services.cognitive_offloading.integration_service import (
    CANONICAL_FACULTY_VALUES,
    DEFAULT_CUT1,
    DEFAULT_CUT2,
    FEATURE_HUMAN_LABELS,
    METADATA_FILE,
    Component1IntegrationServiceV4,
)

FIXTURE_SCOPE = "software_test_fixtures_only"
CLASS_NAMES = ("Low", "Medium", "High")
UI_INPUT_FIELDS = (
    "degree_field", "academic_year", "age_group", "ai_usage_freq", "ai_time_per_week", "tools_used",
    "Q20_task_delegation_freq", "tasks_delegated", "Q1_direct_use_freq", "Q22_effort_on_ai_answers",
    "Q2_verify_info", "Q3_compare_sources", "Q4_check_accuracy", "Q5_understand_reasoning",
    "Q6_modify_content", "Q7_attempt_independently", "Q8_complete_without_ai", "Q9_learning_assistant",
    "Q30_trust_accuracy", "Q33_trust_appropriate_support",
)
_BROWSER_DERIVED = {
    "count_tools_used", "count_tasks_delegated", "composite_verification", "composite_autonomy",
    "idx_delegation_intensity", "idx_passive_adoption",
}
_ORDINAL_DERIVED = ("trust_visible_items", "automation_bias_visible_items")
_CHECKBOX_OPTIONS = {
    "tools_used": {"ChatGPT", "Google Gemini", "Microsoft Copilot", "Claude", "Perplexity AI"},
    "tasks_delegated": {
        "Writing assignments", "Explaining concepts", "Summarising materials",
        "Creating presentations", "Programming problems", "Mathematical problems",
    },
}
_MAX_ORDINAL = {"academic_year": 6, "age_group": 4, "ai_usage_freq": 4}
_DISCLAIMER = "Software-fixture demonstration for isolated testing only. Results are unsuitable for student assessment."
_INTERPRETATION = (
    "Probabilities are sigmoid-calibrated estimates for the ordered categories. "
    "The selected category has the highest probability before calibration."
)
_EPSILON = 1e-8


class OrdinalInputError(ValueError):
    """A submission does not match the browser questionnaire contract."""


class _BrowserFeatureTransform:
    _clean_and_clamp = Component1IntegrationServiceV4._clean_and_clamp
    transform_inputs = Component1IntegrationServiceV4.transform_inputs

    def __init__(self, names, medians):
        self.feature_names = list(names)
        self.default_features = dict(zip(names, medians, strict=True))


def _read_bound_json(directory: Path, filename: str, expected_sha256: str) -> dict:
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise ValueError("A trusted SHA-256 digest is required for the ordinal package.")
    path = directory / filename
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a direct ordinal package file: {filename}.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Ordinal package checksum mismatch: {filename}.")
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError(f"Expected an ordinal package JSON object: {filename}.")
    return payload


def _finite_array(values, shape, name):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid numeric ordinal parameter: {name}.") from exc
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid ordinal parameter shape or value: {name}.")
    array.setflags(write=False)
    return array


def _browser_profile_names(feature_names):
    return tuple(name for name in feature_names if name in UI_INPUT_FIELDS or name in _BROWSER_DERIVED
                 or name.startswith(("faculty_", "tool_", "delegate_"))) + _ORDINAL_DERIVED


def _validate_browser_input(raw_input):
    if not isinstance(raw_input, dict):
        raise OrdinalInputError("The questionnaire responses must be a JSON object.")
    values = {}
    invalid = []
    for name in UI_INPUT_FIELDS:
        value = raw_input.get(name)
        if name == "degree_field":
            valid = isinstance(value, str) and value in CANONICAL_FACULTY_VALUES.values()
        elif name in _CHECKBOX_OPTIONS:
            valid = (
                isinstance(value, (list, tuple)) and 0 < len(value) <= len(_CHECKBOX_OPTIONS[name])
                and all(isinstance(item, str) and item in _CHECKBOX_OPTIONS[name] for item in value)
                and len(value) == len(set(value))
            )
        else:
            levels = range(1, _MAX_ORDINAL.get(name, 5) + 1)
            valid = (isinstance(value, Real) and not isinstance(value, bool) and value in levels
                     or isinstance(value, str) and value in map(str, levels))
        if valid:
            values[name] = value
        else:
            invalid.append(name)
    if invalid:
        raise OrdinalInputError("Complete all 20 questionnaire inputs. Check: " + ", ".join(invalid) + ".")
    return values


class OrdinalFixtureAdapter:
    """Serve the scoped portable cumulative logistic model and its local explanations."""

    prediction_kind = "ordinal_classification"

    @classmethod
    def from_package(cls, directory: Path, *, manifest_sha256: str):
        """Load portable numeric parameters with a trusted manifest digest."""
        directory = Path(directory)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("The ordinal package must be a direct directory.")
        manifest = _read_bound_json(directory, "ordinal_manifest.json", manifest_sha256)
        if (manifest.get("kind") != FIXTURE_SCOPE or type(manifest.get("format_version")) is not int
                or manifest["format_version"] != 1 or manifest.get("architecture") != "cumulative_logistic"
                or manifest.get("decision_policy") != "native_argmax"
                or manifest.get("calibration") != "sigmoid_ovr" or manifest.get("class_order") != list(CLASS_NAMES)
                or manifest.get("risk_cutoffs") != [DEFAULT_CUT1, DEFAULT_CUT2]
                or manifest.get("ui_input_fields") != list(UI_INPUT_FIELDS)):
            raise ValueError("Unsupported ordinal fixture model manifest.")
        hyperparameters = manifest.get("hyperparameters")
        source_sha = manifest.get("source_artifact_sha256")
        if (
            not isinstance(hyperparameters, dict) or set(hyperparameters) != {"C", "class_weight"}
            or type(hyperparameters["C"]) not in (float, int)
            or not np.isfinite(hyperparameters["C"]) or hyperparameters["C"] <= 0
            or hyperparameters["class_weight"] not in ("balanced", None)
            or not isinstance(source_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha)
        ):
            raise ValueError("Invalid ordinal fixture training metadata.")
        with METADATA_FILE.open(encoding="utf-8") as file:
            v4_feature_names = json.load(file)["feature_names"]
        if manifest.get("feature_names") != v4_feature_names:
            raise ValueError("Ordinal model must use the established Component 1 feature schema.")
        model = _read_bound_json(directory, "ordinal_model.json", manifest.get("artifact_sha256"))
        return cls(manifest, model)

    def __init__(self, manifest, parameters):
        self.feature_names = tuple(manifest["feature_names"])
        self.metadata = {
            "data_scope": FIXTURE_SCOPE,
            "data_collection_status": FIXTURE_SCOPE,
            "is_preliminary": True,
            "pipeline_version": "Phase 5 software fixture",
            "champion_model": "Sigmoid-calibrated cumulative logistic regression",
        }
        # The service interface uses model existence to report availability.
        self.model = self
        self._feature_index = {name: index for index, name in enumerate(self.feature_names)}
        profile_names = _browser_profile_names(self.feature_names)
        if parameters.get("profile_feature_names") != list(profile_names):
            raise ValueError("Unexpected browser-native model feature order.")
        medians = parameters.get("reference_medians")
        if not isinstance(medians, dict) or set(medians) != set(self.feature_names):
            raise ValueError("Reference medians must match the Component 1 feature schema.")
        reference = _finite_array([medians[name] for name in self.feature_names], (len(self.feature_names),),
                                  "reference_medians")
        self._transform = _BrowserFeatureTransform(self.feature_names, reference)
        self._profile = [self._feature_index[name] for name in profile_names[:-2]]
        self._trust = [self._feature_index[name] for name in ("Q30_trust_accuracy", "Q33_trust_appropriate_support")]
        self._verification = self._feature_index["composite_verification"]
        size = len(profile_names)
        self._coefficients = _finite_array(parameters.get("coefficients"), (2, size), "coefficients")
        self._intercepts = _finite_array(parameters.get("intercepts"), (2,), "intercepts")
        self._imputer = _finite_array(parameters.get("imputer_statistics"), (size,), "imputer_statistics")
        self._mean = _finite_array(parameters.get("scale_means"), (size,), "scale_means")
        self._scale = _finite_array(parameters.get("scale_scales"), (size,), "scale_scales")
        if (self._scale <= 0).any():
            raise ValueError("Ordinal scale values must be positive.")
        self._sigmoid_coefficients = _finite_array(parameters.get("calibration_coefficients"), (3,),
                                                    "calibration_coefficients")
        self._sigmoid_intercepts = _finite_array(parameters.get("calibration_intercepts"), (3,),
                                                  "calibration_intercepts")
        self._background = _finite_array(parameters.get("shap_background"), (8, len(self.feature_names)),
                                          "shap_background")
        self._shap_base = float(self._evaluate(self._background)[1][:, 2].mean())

    def transform_inputs(self, raw_input):
        values = _validate_browser_input(raw_input)
        frame, provided = self._transform.transform_inputs(values, [])
        if provided != len(UI_INPUT_FIELDS):
            raise OrdinalInputError("The questionnaire responses could not be encoded.")
        return frame, []

    def _matrix(self, frame):
        if not isinstance(frame, pd.DataFrame) or tuple(frame.columns) != self.feature_names:
            raise ValueError("Expected the ordered Component 1 model features.")
        matrix = frame.to_numpy(dtype=float)
        if not np.isfinite(matrix).all():
            raise ValueError("Ordinal model features must be finite.")
        return matrix

    def _native_probabilities(self, matrix):
        trust = matrix[:, self._trust].mean(axis=1)
        selected = np.column_stack((matrix[:, self._profile], trust, trust - matrix[:, self._verification]))
        selected = np.where(np.isnan(selected), self._imputer, selected)
        normalized = (selected - self._mean) / self._scale
        cdf = expit(normalized @ self._coefficients.T + self._intercepts)
        crossing = cdf[:, 0] > cdf[:, 1]
        cdf[crossing] = cdf[crossing].mean(axis=1, keepdims=True)
        return np.column_stack((cdf[:, 0], cdf[:, 1] - cdf[:, 0], 1.0 - cdf[:, 1]))

    def _evaluate(self, matrix):
        native = self._native_probabilities(matrix)
        label = native.argmax(axis=1)
        native = np.maximum(native, _EPSILON)
        native /= native.sum(axis=1, keepdims=True)
        odds = logit(np.clip(native, _EPSILON, 1 - _EPSILON))
        calibrated = expit(odds * self._sigmoid_coefficients + self._sigmoid_intercepts)
        totals = calibrated.sum(axis=1, keepdims=True)
        if not np.isfinite(calibrated).all() or (totals <= 0).any():
            raise ValueError("Ordinal model returned invalid calibrated probabilities.")
        return label, calibrated / totals

    def predict_features(self, frame):
        """Return native hard labels and calibrated Low, Medium and High probabilities."""
        return self._evaluate(self._matrix(frame))

    def explain_features(self, frame):
        """Approximate interventional SHAP for calibrated High-Risk probability."""
        matrix = self._matrix(frame)
        if len(matrix) != 1:
            raise ValueError("Explain one ordinal prediction at a time.")
        target = matrix[0]
        active = np.array(sorted(set(self._profile) | set(self._trust) | {self._verification}))
        active = active[(self._background[:, active] != target[active]).any(axis=0)]
        contributions = np.zeros(len(self.feature_names), dtype=float)
        output = float(self._evaluate(matrix)[1][0, 2])
        if active.size:
            rng = np.random.default_rng(2406)
            permutations = [rng.permutation(active) for _ in range(3)]
            orders = [sequence for perm in permutations for sequence in (perm, perm[::-1])]
            rows = len(active) + 1
            lower_triangle = np.tri(len(active), dtype=bool)
            masks = np.zeros((len(orders), rows, len(target)), dtype=bool)
            for mask, order in zip(masks, orders, strict=True):
                mask[1:, order] = lower_triangle
            paths = np.where(masks[:, :, None, :], target, self._background)
            values = self._evaluate(paths.reshape(-1, len(target)))[1][:, 2]
            averages = values.reshape(len(orders), rows, len(self._background)).mean(axis=2)
            for order, increments in zip(orders, np.diff(averages, axis=1), strict=True):
                contributions[order] += increments / len(orders)
        if not np.isclose(self._shap_base + contributions.sum(), output, rtol=0.0, atol=1e-10):
            raise ValueError("Ordinal explanation failed its additivity check.")
        return self._shap_base, output, contributions

    def predict(self, raw_input, top_factors_count=5):
        result = {
            "prediction_kind": self.prediction_kind, "data_scope": FIXTURE_SCOPE, "continuous_risk_score": None,
            "raw_regression_score": None, "score_scale": None, "disclaimer": _DISCLAIMER,
            "probability_interpretation": _INTERPRETATION,
        }
        try:
            frame, warnings = self.transform_inputs(raw_input)
        except OrdinalInputError as exc:
            return {
                **result, "status": "validation_error", "error_type": "InvalidQuestionnaireInput",
                "message": str(exc), "predicted_category": None, "probabilities": None, "confidence": None,
                "top_contributing_factors": [], "warnings": [str(exc)], "warnings_count": 1,
            }
        labels, probabilities = self.predict_features(frame)
        base, output, contributions = self.explain_features(frame)
        label = int(labels[0])
        points = contributions * 100.0
        indices = np.argsort(-np.abs(points), kind="stable")[:top_factors_count]
        factors = []
        for index in indices:
            contribution = float(points[index])
            if abs(contribution) <= 1e-12:
                continue
            name = self.feature_names[index]
            human_label = FEATURE_HUMAN_LABELS[name]
            direction = "higher" if contribution > 0 else "lower"
            factors.append({
                "feature_name": name, "human_label": human_label, "student_value": float(frame.iloc[0, index]),
                "contribution": contribution, "effect": f"{direction} High-Risk probability",
                "plain_explanation": f"For these responses, {human_label.lower()} was associated with "
                                     f"a {direction} High-Risk probability in the fitted model.",
            })
        return {
            **result, "status": "success", "model_architecture": self.metadata["champion_model"],
            "predicted_category": CLASS_NAMES[label],
            "confidence": float(probabilities[0, label]),
            "probabilities": dict(zip((name.lower() for name in CLASS_NAMES), probabilities[0].tolist(), strict=True)),
            "top_contributing_factors": factors, "warnings": warnings, "warnings_count": len(warnings),
            "explanation_method": "permutation_shap",
            "explanation_units": "high_risk_probability_points",
            "explanation_base_value": base * 100.0,
            "explanation_output_value": output * 100.0,
            "explanation_other_contribution": float(points.sum() - sum(factor["contribution"] for factor in factors)),
        }
