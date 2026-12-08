"""
app/routes/component3.py – Routes for Component 3:
Longitudinal AI-Assisted Study Pattern Analytics.

Endpoints:
  GET  /component3/                           – Interactive prototype UI
  GET  /api/component3/status                 – Pipeline readiness status (JSON)
  GET  /api/component3/specification          – Longitudinal specification metadata (JSON)
  POST /api/component3/validate-weekly-record – Weekly record prototype validation (JSON)

Status: Prototype – data collection in progress.
        The validation API does not persist user-entered records; the page
        stores validated prototype entries only in browser-local storage.
"""

from flask import Blueprint, jsonify, render_template, request

from app.services.longitudinal import (
    ALLOWED_WEEKS,
    BEHAVIOURAL_INDICATORS,
    LEARNING_ACTIVITIES,
    LONGITUDINAL_SPECIFICATION,
    PROMPT_PURPOSES,
    PRODUCTIVITY_RATINGS,
    STUDY_METHODS,
    WORKLOAD_PRESSURES,
    analysis_service,
    validate_weekly_record,
)
from app.services.longitudinal.instructor import (
    InstructorDashboardFilterError,
    get_aggregated_dashboard,
)
from app.services.longitudinal.ml.dataset_builder import get_training_readiness
from app.services.longitudinal.ml.inference import (
    predict_next_week_for_user,
    predict_student_outcome,
)
from app.services.longitudinal.ml.model_registry import (
    ModelNotAvailableError,
    get_model_status,
)
from app.services.longitudinal.ml.preliminary_experiment import (
    get_preliminary_model_status,
)
from app.services.longitudinal.ml.preliminary_inference import (
    PreliminaryPredictionUnavailableError,
    predict_preliminary_for_user,
)
from app.services.longitudinal.user import (
    UserRecordValidationError,
    analyze_student_longitudinal_records,
    analyze_user_records,
)

component3_bp = Blueprint("component3", __name__, url_prefix="/component3")
api_component3_bp = Blueprint("api_component3", __name__, url_prefix="/api/component3")


# =========================================================================== #
# UI Routes                                                                   #
# =========================================================================== #

@component3_bp.route("", strict_slashes=False)
@component3_bp.route("/", strict_slashes=False)
def index():
    """
    Component 3 interactive prototype page.
    Supplies schema dropdown values and indicator definitions to template.
    """
    return render_template(
        "components/component3.html",
        allowed_weeks=sorted(list(ALLOWED_WEEKS)),
        learning_activities=sorted(list(LEARNING_ACTIVITIES)),
        prompt_purposes=sorted(list(PROMPT_PURPOSES)),
        study_methods=sorted(list(STUDY_METHODS)),
        productivity_ratings=PRODUCTIVITY_RATINGS,
        workload_pressures=sorted(WORKLOAD_PRESSURES),
        indicators=BEHAVIOURAL_INDICATORS,
        specification=LONGITUDINAL_SPECIFICATION,
        model_status=get_model_status(),
    )


# =========================================================================== #
# API Routes                                                                  #
# =========================================================================== #

@api_component3_bp.route("/summary", methods=["GET"])
def summary():

    return jsonify(
        analysis_service.get_status()
    )


@api_component3_bp.route("/study-share", methods=["GET"])
def study_share():

    return jsonify(
        analysis_service.get_weekly_study_share()
    )


@api_component3_bp.route("/study-hours", methods=["GET"])
def study_hours():

    return jsonify(
        analysis_service.get_weekly_study_hours()
    )


@api_component3_bp.route("/prompt-frequency", methods=["GET"])
def prompt_frequency():

    return jsonify(
        analysis_service.get_weekly_prompt_frequency()
    )

@api_component3_bp.route("/prompt-detail", methods=["GET"])
def prompt_detail():

    return jsonify(
        analysis_service.get_weekly_prompt_detail()
    )


@api_component3_bp.route("/productivity", methods=["GET"])
def productivity():

    return jsonify(
        analysis_service.get_weekly_productivity()
    )


@api_component3_bp.route("/study-methods", methods=["GET"])
def study_methods():

    return jsonify(
        analysis_service.get_weekly_study_methods()
    )


@api_component3_bp.route("/workload-comparison", methods=["GET"])
def workload_comparison():

    return jsonify(
        analysis_service.get_weekly_workload_comparison()
    )


@api_component3_bp.route("/prompt-purposes", methods=["GET"])
def prompt_purposes():

    return jsonify(
        analysis_service.get_prompt_purposes()
    )


@api_component3_bp.route("/study-shift", methods=["GET"])
def study_shift():

    return jsonify(
        analysis_service.get_weekly_shift()
    )

@api_component3_bp.route("/data-coverage", methods=["GET"])
def data_coverage():

    return jsonify(
        analysis_service.get_weekly_data_coverage()
    )


@api_component3_bp.route("/model-status", methods=["GET"])
@api_component3_bp.route("/model/status", methods=["GET"])
def model_status():
    """Report data-analysis, model, and future-user readiness distinctly."""
    return jsonify(get_model_status()), 200


@api_component3_bp.route("/preliminary/status", methods=["GET"])
def preliminary_model_status():
    """Report separate preliminary experiment availability and limitations."""
    return jsonify(get_preliminary_model_status()), 200


@api_component3_bp.route("/preliminary/predict", methods=["POST"])
def predict_preliminary_student():
    """Return a prototype-only prediction without changing final model status."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        return jsonify({
            "status": "invalid",
            "message": "Request body must contain a records array.",
            "preliminary_model_available": False,
            "final_model": False,
        }), 400
    try:
        prediction = predict_preliminary_for_user(data["records"])
    except PreliminaryPredictionUnavailableError as error:
        return jsonify({
            "status": "unavailable",
            "message": str(error),
            "preliminary_model_available": False,
            "final_model": False,
            "persistence": False,
            "research_training_data": False,
        }), 503
    except ValueError as error:
        return jsonify({
            "status": "invalid",
            "message": str(error),
            "final_model": False,
        }), 400
    return jsonify({
        **prediction,
        "preliminary_model_available": True,
    }), 200


@api_component3_bp.route("/student/analyze", methods=["POST"])
def analyze_student_records():
    """Analyze only one student's explicitly submitted records."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("records"), list):
        return jsonify({
            "status": "invalid",
            "message": "Request body must contain a records array.",
        }), 400
    unexpected_fields = set(data) - {"records"}
    if unexpected_fields:
        return jsonify({
            "status": "invalid",
            "message": (
                "Only the records array is accepted; participant-profile "
                "lookups are not supported."
            ),
        }), 400
    try:
        profile = analyze_user_records(data["records"])
        student_analysis = analyze_student_longitudinal_records(
            data["records"]
        )
    except UserRecordValidationError as error:
        return jsonify({
            "status": "invalid",
            "message": str(error),
        }), 400
    model_status = get_model_status()
    if not model_status.get("model_available", False):
        prediction = {
            "status": "unavailable",
            "message": model_status.get(
                "readiness_message",
                "Prediction is unavailable until a validated model is ready.",
            ),
        }
    else:
        try:
            prediction = predict_next_week_for_user(data["records"])
        except ModelNotAvailableError as error:
            prediction = {
                "status": "unavailable",
                "message": str(error),
            }
        except ValueError as error:
            prediction = {
                "status": "unavailable",
                "message": str(error),
            }
    return jsonify({
        "status": "valid",
        "persistence": False,
        "research_training_data": False,
        "data_scope": "user_data",
        "profile": profile,
        "prediction": prediction,
        "student_analysis": student_analysis,
        "recommendations": student_analysis["recommendations"],
    }), 200


@api_component3_bp.route("/student/predict", methods=["POST"])
def predict_student():
    """Predict only through a registered model; never save submitted inputs."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("features"), dict):
        return jsonify({
            "status": "invalid",
            "message": "Request body must contain a features object.",
        }), 400
    readiness = get_model_status()
    if not readiness.get("model_available", False):
        return jsonify({
            "status": "unavailable",
            "message": readiness.get(
                "readiness_message",
                "Prediction is unavailable until a validated model is ready.",
            ),
            "model_available": False,
            "persistence": False,
            "research_training_data": False,
        }), 503
    try:
        prediction = predict_student_outcome(data["features"])
    except ModelNotAvailableError as error:
        return jsonify({
            "status": "unavailable",
            "message": str(error),
            "persistence": False,
            "research_training_data": False,
        }), 503
    except ValueError as error:
        return jsonify({
            "status": "invalid",
            "message": str(error),
        }), 400
    return jsonify({
        "status": "predicted",
        "persistence": False,
        "research_training_data": False,
        **prediction,
    }), 200


@api_component3_bp.route("/instructor/summary", methods=["GET"])
def instructor_summary():
    """Return descriptive, aggregate-only research dashboard values."""
    try:
        dashboard = get_aggregated_dashboard(
            week=request.args.get("week"),
            academic_year=request.args.get("academic_year"),
            faculty=request.args.get("faculty"),
            programme=request.args.get("programme"),
        )
    except InstructorDashboardFilterError as error:
        return jsonify({
            "status": "invalid_filter",
            "message": str(error),
        }), 400
    return jsonify(dashboard), 200


@api_component3_bp.route("/status", methods=["GET"])
def status():
    """
    Return the readiness status of the longitudinal analysis pipeline.

    Response:
        200 JSON – pipeline status metadata.
    """
    return jsonify({
        **analysis_service.get_status(),
        "research_model": get_model_status(),
        "available_real_weeks": get_training_readiness()["available_weeks"],
    }), 200


@api_component3_bp.route("/specification", methods=["GET"])
def specification():
    """
    Return the longitudinal research specification metadata.

    Response:
        200 JSON – collection structure, indicators, and analysis methods.
    """
    return jsonify(LONGITUDINAL_SPECIFICATION), 200


@api_component3_bp.route("/validate-weekly-record", methods=["POST"])
def validate_record():
    """
    Validate a prototype weekly study record.

    Validates record structure, ranges, and categories.
    Does NOT calculate trends or study-pattern classifications.
    Does NOT store the record in any database or log.

    Returns:
        200 JSON – validation success with analysis_ready = False
        400 JSON – validation errors
    """
    data = request.get_json(silent=True)

    if data is None:
        return jsonify({
            "status": "invalid",
            "message": "Request body must be valid JSON.",
            "errors": ["No JSON body received."],
        }), 400

    result = validate_weekly_record(data)

    if not result.is_valid:
        return jsonify({
            "status": "invalid",
            "message": "Weekly prototype record validation failed.",
            "errors": result.errors,
        }), 400

    return jsonify({
        "status": "valid",
        "message": "Weekly prototype record validated successfully.",
        "analysis_ready": False,
        "research_stage": "longitudinal_data_collection",
        "persistence": False,
        "validated_record": result.sanitized,
    }), 200
