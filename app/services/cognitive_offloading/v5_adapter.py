"""Inference for the single frozen Component 1 V5 research demonstration."""
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import Ridge

from app.services.cognitive_offloading.integration_service import (
    DEFAULT_CUT1, DEFAULT_CUT2, FEATURE_HUMAN_LABELS, SCORE_MAX, SCORE_MIN,
)
from app.services.cognitive_offloading.ordinal_adapter import (
    CLASS_NAMES, OrdinalInputError, _validate_browser_input,
)
from component1_streamlit_v4.scripts.anonymous_v5 import features


# Trust the reviewed manifest, never a checksum supplied alongside a joblib file.
MANIFEST_SHA256 = "9f7b2a15d812c45b641da170e79aafc38f9865d6af541bb0cd3a786480022f7c"
FEATURES = features.FEATURE_NAMES[:44]
LABELS = {
    **FEATURE_HUMAN_LABELS,
    "age_group": "Age group",
    "faculty_Humanities_Health_Other": "Academic field in humanities, health or other subjects",
    "composite_verification": "Checking and revising AI answers",
    "composite_autonomy": "Independent study habits",
    "idx_delegation_intensity": "AI use combined with task delegation",
    "idx_passive_adoption": "Direct use of answers with little editing",
    "trust_visible_items": "Trust in AI accuracy and support",
    "automation_bias_visible_items": "Trust in AI compared with checking its answers",
    "survey_factual_verification": "Checking facts and comparing sources",
    "survey_active_review": "Reviewing and improving AI answers",
    "survey_unaided_work": "Attempting and completing work without AI",
}
DISCLAIMER = (
    "V5 is an exploratory research demonstration. Evaluation used anonymous submissions "
    "and internal cross-validation only. The score is not a diagnosis or an academic judgment. "
    "Contributions describe this prediction and do not establish cause and effect."
)


def _verified_bytes(path: Path, digest: str) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Expected a regular V5 package file named {path.name}.")
    with path.open("rb") as stream:
        data = stream.read(64 * 1024 + 1)
    if len(data) > 64 * 1024 or sha256(data).hexdigest() != digest:
        raise ValueError(f"V5 checksum mismatch for {path.name}.")
    return data


class V5ResearchAdapter:
    """Use the original browser transform and fitted pipeline, with no training runtime."""

    cut1, cut2 = DEFAULT_CUT1, DEFAULT_CUT2
    feature_names = FEATURES
    prediction_kind = "thresholded_regression"
    metadata = {
        "pipeline_version": "V5 research demo",
        "champion_model": "Thresholded Ridge Regression (α = 64)",
        "is_preliminary": True,
        "data_collection_status": "anonymous_submission_internal_cv",
    }

    @classmethod
    def from_package(cls, directory: Path):
        directory = Path(directory)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("Expected the original V5 package directory.")
        manifest = json.loads(_verified_bytes(directory / "candidate_manifest.json", MANIFEST_SHA256))
        if (manifest["selected"] != "44/ridge" or manifest["runtime_activation_authorized"] is not False
                or manifest["independent_validation"] is not False
                or manifest["scope"] != "anonymous_submission_internal_cv"
                or manifest["target"] != "mean_q10_q15" or manifest["cutoffs"] != [cls.cut1, cls.cut2]
                or manifest["class_order"] != list(CLASS_NAMES)
                or manifest["features"] != list(FEATURES)
                or manifest["input_keys"] != list(features.INPUT_KEYS)):
            raise ValueError("Incompatible research scope or questionnaire schema.")
        if sha256(Path(features.__file__).read_bytes()).hexdigest() != manifest["source_sha256"]["anonymous_v5/features.py"]:
            raise ValueError("The V5 browser feature implementation has changed.")
        # Deserialize the exact bytes checked above, without reopening a mutable path.
        data = _verified_bytes(directory / "candidate.joblib", manifest["files"]["candidate.joblib"])
        entry = joblib.load(BytesIO(data))
        pipe = entry["estimator"]
        if (entry["metadata"] != manifest["candidate"] or entry["feature_names"] != list(FEATURES)
                or list(pipe.feature_names_in_) != list(FEATURES)
                or list(pipe.named_steps) != ["impute", "scale", "model"]
                or not isinstance(pipe["model"], Ridge) or pipe["model"].alpha != 64):
            raise ValueError("V5 pipeline and manifest disagree.")
        return cls(pipe, entry["metadata"]["residual_std"])

    def __init__(self, pipeline, residual_std):
        self.model = pipeline
        self.residual_std = float(residual_std)
        if not math.isfinite(self.residual_std) or self.residual_std <= 0:
            raise ValueError("Invalid V5 calibration spread.")

    def transform_inputs(self, raw):
        if not isinstance(raw, dict) or set(raw) != set(features.INPUT_KEYS):
            raise OrdinalInputError("Provide exactly the 20 questionnaire answers.")
        # Validate before CSV normalization so the API requires real checkbox arrays.
        inputs = _validate_browser_input(raw)
        return features.build_features(pd.DataFrame([inputs]), len(FEATURES))

    def _decision(self, score):
        if not math.isfinite(score):
            raise ValueError("Non-finite V5 prediction.")
        category = "Low" if score <= self.cut1 else "Medium" if score <= self.cut2 else "High"
        a, b = ndtr((np.array([self.cut1, self.cut2]) - score) / self.residual_std)
        # Match the archived evaluation's numerical floor and normalization.
        p = np.maximum([a, b - a, 1 - b], 1e-8)
        return category, dict(zip(("low", "medium", "high"), (p / p.sum()).tolist()))

    @staticmethod
    def _explanation(key, observed, mean, contribution):
        if key.startswith(("faculty_", "tool_", "delegate_")):
            context = "You selected this option." if observed else "You did not select this option."
        else:
            context = f"This value is {observed:.2f} compared with a study average of {mean:.2f}."
        if contribution == 0:
            return context + " It leaves the predicted score unchanged."
        movement = "adds to" if contribution > 0 else "subtracts from"
        return f"{context} Its contribution {movement} the baseline score."

    def predict(self, raw, top_factors_count=5):
        try:
            frame = self.transform_inputs(raw)
        except OrdinalInputError as exc:
            return {
                "status": "validation_error", "error_type": "InvalidQuestionnaire",
                "message": str(exc), "predicted_category": None, "continuous_risk_score": None,
                "confidence": None, "probabilities": None, "top_contributing_factors": [],
                "warnings": [str(exc)], "warnings_count": 1, "research_demo": True,
            }
        score = float(self.model.predict(frame)[0])
        category, probabilities = self._decision(score)
        displayed = min(SCORE_MAX, max(SCORE_MIN, score))
        warnings = []
        if displayed != score:
            warnings.append("The displayed score is bounded to 1–5. Contributions explain the raw score.")
        if int(raw["academic_year"]) == 6:
            warnings.append("The research sample covered undergraduates. Postgraduate use is outside that scope.")

        # StandardScaler centers each imputed feature on its training mean.
        # In these coordinates the Ridge intercept is the exact linear SHAP baseline.
        ridge = self.model["model"]
        base = float(ridge.intercept_)
        contributions = self.model[:-1].transform(frame)[0] * ridge.coef_
        if not math.isclose(base + math.fsum(contributions), score, abs_tol=1e-10, rel_tol=0):
            raise ValueError("V5 explanation did not reconstruct the raw score.")
        order = np.argsort(-np.abs(contributions), kind="stable")
        count = min(len(order), max(1, top_factors_count))
        factors = []
        for j in order[:count]:
            key, value = FEATURES[j], float(contributions[j])
            label = LABELS[key]
            observed = float(frame.iat[0, j])
            factors.append({
                "feature_name": key, "human_label": label, "student_value": observed,
                "linear_shap_contribution": value,
                "effect": ("increases predicted risk" if value > 0 else
                           "mitigates predicted risk" if value < 0 else "no contribution"),
                "plain_explanation": self._explanation(key, observed, self.model["scale"].mean_[j], value),
            })
        return {
            "status": "success", "research_demo": True, "prediction_kind": self.prediction_kind,
            "model_architecture": self.metadata["champion_model"], "predicted_category": category,
            "continuous_risk_score": displayed, "raw_regression_score": score,
            "score_scale": "1.0 - 5.0 (Likert unweighted construct mean)",
            "confidence": probabilities[category.lower()], "probabilities": probabilities,
            "probability_interpretation": (
                "Estimates use the spread of training-fold prediction errors. The unrounded "
                "score determines the category, which can differ from the most probable category."
            ),
            "explanation_method": "Exact linear SHAP", "explanation_units": "continuous_score_points",
            "explanation_base_value": base, "explanation_output_value": score,
            "explanation_other_contribution": math.fsum(contributions[order[count:]]),
            "top_contributing_factors": factors, "disclaimer": DISCLAIMER,
            "warnings": warnings, "warnings_count": len(warnings),
        }
