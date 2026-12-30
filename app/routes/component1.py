"""
app/routes/component1.py – Routes for Component 1:
Explainable Cognitive Offloading Risk Prediction.

Endpoints:
  GET  /component1/                  – Interactive assessment UI page
  GET  /api/component1/status        – Model readiness status (JSON)
  POST /api/component1/validate-input – Prototype input validation (JSON)
  POST /api/component1/predict       – Deployed ML prediction & LinearSHAP explanation (JSON)

"""

from flask import Blueprint, current_app, jsonify, render_template, request

from app.services.cognitive_offloading import (
    model_service,
    validate_prototype_input,
)
from app.services.cognitive_offloading.model_service import ModelNotAvailableError
component1_bp = Blueprint("component1", __name__, url_prefix="/component1")
api_component1_bp = Blueprint("api_component1", __name__, url_prefix="/api/component1")


def _active_model_service():
    # Only the separate loopback demo launcher registers this application-local service.
    if "component1_v5_demo" in current_app.extensions:
        return current_app.extensions["component1_v5_demo"]
    if current_app.testing:
        return current_app.extensions.get("component1_test_service", model_service)
    return model_service


# =========================================================================== #
# UI Routes                                                                   #
# =========================================================================== #

@component1_bp.route("", strict_slashes=False)
@component1_bp.route("/", strict_slashes=False)
def index():
    """Render the assessment with the active model's display details."""
    return render_template(
        "components/component1.html",
        model_display=_active_model_service().get_display_details(),
    )


# =========================================================================== #
# API Routes                                                                  #
# =========================================================================== #

@api_component1_bp.route("/status", methods=["GET"])
def status():
    """
    Return the current model readiness status for Component 1.

    Response:
        200 JSON – component, stage, model_trained, prediction_available,
                   explainability_available, champion_model, features_count
    """
    return jsonify(_active_model_service().get_status()), 200


@api_component1_bp.route("/validate-input", methods=["POST"])
def validate_input():
    """
    Validate a prototype behavioural input submission.
    Preserved for schema verification and backwards compatibility.

    Returns:
        200 JSON – validation success
        400 JSON – validation errors
    """
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "status": "error",
            "message": "Request body must be a valid JSON object.",
            "errors": ["Request body must be a JSON object."],
        }), 400

    result = validate_prototype_input(data)

    if not result.is_valid:
        return jsonify({
            "status": "invalid",
            "message": "Prototype input validation failed.",
            "errors": result.errors,
        }), 400

    return jsonify({
        "status":         "valid",
        "message":        "Prototype input validated successfully.",
        "model_ready":    _active_model_service().is_model_available(),
        "research_stage": "model_integrated",
        "validated_input": result.sanitized,
    }), 200


@api_component1_bp.route("/predict", methods=["POST"])
def predict():
    """
    Execute cognitive offloading risk prediction and a model-specific explanation.

    Accepts:
        JSON body with student habit responses (Likert scales 1-5, tools, academic field).
        Accepts raw survey variables, composite indices, or partial inputs with safe median imputation.

    Returns:
        200 JSON – prediction, continuous_risk_score, probabilities, top_contributing_factors
        400 JSON – validation error (e.g. empty or unparseable input)
        500 JSON – inference execution error
    """
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "status": "validation_error",
            "error_type": "MissingRequiredInput",
            "message": "Validation Error: Request body must be a valid JSON object.",
            "predicted_category": None,
            "continuous_risk_score": None,
            "confidence": None,
            "probabilities": None,
            "top_contributing_factors": [],
            "warnings": ["Request body must be a valid JSON object."],
            "warnings_count": 1,
        }), 400

    try:
        service = _active_model_service()
        demo = service.research_demo
        limit = 44 if demo else 68
        raw_top_factors = data.get("top_factors_count", 5)
        if (isinstance(raw_top_factors, bool) or not isinstance(raw_top_factors, int)
                or (demo and not 1 <= raw_top_factors <= limit)):
            return jsonify({
                "status": "validation_error",
                "error_type": "InvalidParameter",
                "message": f"Validation Error: top_factors_count must be an integer between 1 and {limit}.",
                "predicted_category": None,
                "continuous_risk_score": None,
                "confidence": None,
                "probabilities": None,
                "top_contributing_factors": [],
                "warnings": ["Invalid top_factors_count parameter."],
                "warnings_count": 1,
            }), 400
        top_factors = max(1, min(limit, raw_top_factors))

        # Support both direct flat payload or {"user_inputs": {...}} wrapper
        if demo and "user_inputs" in data and data.keys() - {"user_inputs", "top_factors_count"}:
            return jsonify({
                "status": "validation_error",
                "error_type": "InvalidParameter",
                "message": "Use only user_inputs and the optional top_factors_count.",
                "predicted_category": None, "continuous_risk_score": None,
                "confidence": None, "probabilities": None, "top_contributing_factors": [],
                "warnings": [], "warnings_count": 0,
            }), 400
        inputs = data.get("user_inputs", data)
        if not isinstance(inputs, dict):
            return jsonify({
                "status": "validation_error",
                "error_type": "MissingRequiredInput",
                "message": "Validation Error: user_inputs must be a JSON object.",
                "predicted_category": None,
                "continuous_risk_score": None,
                "confidence": None,
                "probabilities": None,
                "top_contributing_factors": [],
                "warnings": ["user_inputs must be a JSON object."],
                "warnings_count": 1,
            }), 400
        if len(data) > 250 or len(inputs) > 250:
            return jsonify({
                "status": "validation_error",
                "error_type": "PayloadTooLarge",
                "message": "Validation Error: Request contains too many input keys.",
                "predicted_category": None,
                "continuous_risk_score": None,
                "confidence": None,
                "probabilities": None,
                "top_contributing_factors": [],
                "warnings": ["Request exceeded maximum key limit."],
                "warnings_count": 1,
            }), 400

        if demo and inputs is data:
            inputs = {k: v for k, v in inputs.items() if k != "top_factors_count"}
        result = service.predict(inputs, top_factors_count=top_factors)

        status_code = 400 if result.get("status") == "validation_error" else 200
        return jsonify(result), status_code
    except ModelNotAvailableError:
        return jsonify({
            "status": "error",
            "error_type": "ModelNotAvailable",
            "message": "Component 1 prediction model artifacts are currently unavailable.",
        }), 503
    except Exception:
        current_app.logger.exception("Component 1 inference execution failed")
        return jsonify({
            "status": "error",
            "message": "An internal inference error occurred.",
        }), 500
