"""
app/services/cognitive_offloading/model_service.py

Service layer for Component 1:
Explainable Cognitive Offloading Risk Prediction (Version 4).

Connects the Flask application to the Calibrated Thresholded Ridge
Regressor pipeline and LinearSHAP explainability engine.

Status: Model Integrated — Version 4 Performance Experiments.
"""

from __future__ import annotations

import logging
from threading import Lock

logger = logging.getLogger("CognitiveOffloadingModelService")


class ModelNotAvailableError(RuntimeError):
    """
    Raised when prediction is requested but the model artifact could not be loaded.
    """


class CognitiveOffloadingModelService:
    """
    Interface for the trained Cognitive Offloading Risk Prediction model (Version 4).
    Uses the Calibrated Thresholded Ridge Regressor with exact LinearSHAP explanations.
    """

    COMPONENT_NAME = "Explainable Cognitive Offloading Risk Prediction"
    STAGE = "model_integrated"
    DATA_COLLECTION_STATUS = "ongoing_preliminary_v4"

    def __init__(self, *, defer_load: bool = False) -> None:
        self._predictor = None
        self._load_lock = Lock()
        self._load_pending = defer_load
        if not defer_load:
            self._load_predictor()

    def _ensure_loaded(self) -> None:
        if self._load_pending:
            with self._load_lock:
                if self._load_pending:
                    self._load_predictor()
                    self._load_pending = False

    def _load_predictor(self) -> None:
        try:
            from app.services.cognitive_offloading.integration_service import (
                get_predictor_v4,
            )
            self._predictor = get_predictor_v4()
            logger.info("Component 1 predictor successfully loaded.")
        except Exception as e:
            logger.warning("Component 1 model could not be loaded: %s", e)
            self._predictor = None

    def reload_model(self) -> bool:
        """Reload the singleton predictor from current configured artifact paths."""
        from app.services.cognitive_offloading.integration_service import (
            Component1IntegrationServiceV4,
        )
        with self._load_lock:
            Component1IntegrationServiceV4._instance = None
            self._load_predictor()
            self._load_pending = False
        return self.is_model_available()

    def is_model_available(self) -> bool:
        """Return True if the trained model artifact is loaded."""
        self._ensure_loaded()
        return self._predictor is not None and getattr(self._predictor, "model", None) is not None

    def get_status(self) -> dict:
        """Return the current readiness status of the model service."""
        available = self.is_model_available()
        meta = getattr(self._predictor, "metadata", {}) if self._predictor else {}
        return {
            "component": self.COMPONENT_NAME,
            "stage": self.STAGE if available else "prototype_development",
            "data_collection": meta.get("data_collection_status", self.DATA_COLLECTION_STATUS) if available else "in_progress",
            "preliminary_model": bool(meta.get("is_preliminary", True)) if available else True,
            "model_trained": available,
            "prediction_available": available,
            "explainability_available": available,
            "champion_model": meta.get("champion_model", "Calibrated Thresholded Ridge Regressor (Ordinal)"),
            "features_count": len(getattr(self._predictor, "feature_names", [])) if available else 0,
            "version": meta.get("pipeline_version", "v4_performance_experiments"),
        }

    def get_display_details(self) -> dict | None:
        """Use the active artifact's validated decision cutoffs for the assessment display."""
        self._ensure_loaded()
        predictor = self._predictor
        if predictor is None or predictor.model is None:
            return None

        from app.services.cognitive_offloading.integration_service import (
            DEFAULT_CUT1,
            DEFAULT_CUT2,
            SCORE_MAX,
            SCORE_MIN,
            format_risk_cutoff,
        )

        version = predictor.metadata.get("pipeline_version")
        version_label = version.strip() if isinstance(version, str) else ""
        if version_label == "v4_performance_experiments":
            version_label = "Version 4"

        span = SCORE_MAX - SCORE_MIN
        cut1_pct = (predictor.cut1 - SCORE_MIN) / span * 100
        cut2_pct = (predictor.cut2 - SCORE_MIN) / span * 100
        cut1_label = format_risk_cutoff(predictor.cut1)
        cut2_label = format_risk_cutoff(predictor.cut2)
        uses_v4_cutoffs = (predictor.cut1, predictor.cut2) == (DEFAULT_CUT1, DEFAULT_CUT2)
        return {
            "version_label": version_label,
            "score_min": SCORE_MIN,
            "score_max": SCORE_MAX,
            "cut1_label": cut1_label,
            "cut2_label": cut2_label,
            "cut1_tick": f"{predictor.cut1:.2f}" if uses_v4_cutoffs else cut1_label,
            "cut2_tick": f"{predictor.cut2:.2f}" if uses_v4_cutoffs else cut2_label,
            "cut1_pct": cut1_pct,
            "cut2_pct": cut2_pct,
            "medium_v4_lower": f"{DEFAULT_CUT1 + 0.001:.3f}" if uses_v4_cutoffs else None,
        }

    def predict(self, features: dict, top_factors_count: int = 5) -> dict:
        """
        Execute risk prediction using the Version 4 Ridge pipeline.
        """
        if not self.is_model_available():
            raise ModelNotAvailableError(
                "The Cognitive Offloading Risk Prediction model is not currently available."
            )
        return self._predictor.predict(features, top_factors_count=top_factors_count)

    def explain(self, features: dict, top_factors_count: int = 5) -> dict:
        """
        Return the exact LinearSHAP explanation from the Version 4 pipeline.
        """
        res = self.predict(features, top_factors_count=top_factors_count)
        return {
            "status": res.get("status"),
            "top_contributing_factors": res.get("top_contributing_factors", []),
            "disclaimer": res.get("disclaimer"),
        }


# Module-level singleton
model_service = CognitiveOffloadingModelService(defer_load=True)
