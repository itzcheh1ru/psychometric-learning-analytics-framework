import json

import pandas as pd
import pytest

from app.services.longitudinal.ml import model_registry


def validated_metadata():
    evaluation = {
        "mae": 2.0,
        "rmse": 3.0,
        "r2": 0.6,
        "fold_count": 3,
        "all_folds_meet_participant_minimum": True,
        "folds": [
            {"validation_participants": 25},
            {"validation_participants": 24},
            {"validation_participants": 23},
        ],
    }
    return {
        "model_version": "component3-test-v1",
        "model_type": "Linear Regression",
        "validation_status": "passed",
        "training_weeks": [1, 2, 3, 4, 5],
        "number_of_participants": 30,
        "number_of_student_week_pairs": 120,
        "validation_method": "Expanding-window rolling-origin",
        "training_timestamp": "2026-12-01T00:00:00+00:00",
        "evaluation_metrics": {
            "mae": 2.0,
            "rmse": 3.0,
            "r2": 0.6,
        },
        "validation": {
            "reliability": {
                "sufficient": True,
                "minimum_temporal_folds": 3,
            },
            "baseline_metrics": {
                "mae": 3.0,
                "rmse": 4.0,
                "r2": 0.4,
            },
            "candidates": {"Linear Regression": evaluation},
        },
    }


def readiness(ready=True):
    return {
        "training_ready": ready,
        "available_weeks": [1, 2, 3, 4, 5] if ready else [1, 2],
        "completed_weeks": [1, 2, 3, 4, 5] if ready else [1, 2],
        "completed_week_count": 5 if ready else 2,
        "minimum_completed_weeks": 5,
        "status": "ready" if ready else "pending",
        "message": "Training data readiness message.",
    }


def mock_registry_files(monkeypatch, tmp_path, metadata):
    model_file = tmp_path / "best_model.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    model_file.write_bytes(b"registered-model")
    metadata_file.write_text(json.dumps(metadata), encoding="utf-8")
    monkeypatch.setattr(model_registry, "MODEL_FILE", model_file)
    monkeypatch.setattr(model_registry, "MODEL_METADATA_FILE", metadata_file)
    return model_file, metadata_file


def test_model_status_distinguishes_descriptive_data_from_pending_ml(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        model_registry,
        "get_training_readiness",
        lambda _raw_dir: readiness(False),
    )
    monkeypatch.setattr(
        model_registry,
        "_valid_observed_weeks",
        lambda: [1, 2],
    )
    monkeypatch.setattr(
        model_registry,
        "MODEL_FILE",
        tmp_path / "missing.joblib",
    )
    monkeypatch.setattr(
        model_registry,
        "MODEL_METADATA_FILE",
        tmp_path / "missing.json",
    )

    status = model_registry.get_model_status(tmp_path)

    assert status["data_analysis_available"] is True
    assert status["valid_observed_weeks"] == [1, 2]
    assert status["longitudinal_prediction_eligible"] is False
    assert status["model_available"] is False
    assert status["ml_model_ready"] is False
    assert status["future_user_mode"] == "descriptive_only"
    assert status["training_weeks"] == []
    assert status["MAE"] is None
    assert "DATA ANALYSIS AVAILABLE" in status["readiness_message"]
    assert "ML MODEL NOT READY" in status["readiness_message"]


def test_model_status_reports_validated_model_metadata(
    monkeypatch,
    tmp_path,
):
    metadata = validated_metadata()
    mock_registry_files(monkeypatch, tmp_path, metadata)
    monkeypatch.setattr(
        model_registry,
        "get_training_readiness",
        lambda _raw_dir: readiness(True),
    )
    monkeypatch.setattr(
        model_registry,
        "_valid_observed_weeks",
        lambda: [1, 2, 3, 4, 5],
    )

    status = model_registry.get_model_status(tmp_path)

    assert status["model_available"] is True
    assert status["ml_model_ready"] is True
    assert status["future_user_mode"] == "production_inference"
    assert status["model_version"] == "component3-test-v1"
    assert status["training_weeks"] == [1, 2, 3, 4, 5]
    assert status["training_participants"] == 30
    assert status["training_pairs"] == 120
    assert status["validation_method"] == "Expanding-window rolling-origin"
    assert status["MAE"] == 2.0
    assert status["RMSE"] == 3.0
    assert status["R2"] == 0.6
    assert status["trained_at"] == "2026-12-01T00:00:00+00:00"
    assert "ML MODEL READY" in status["readiness_message"]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda metadata: metadata.update(validation_status="pending"),
        lambda metadata: metadata.update(training_weeks=[1, 2, 3, 4]),
        lambda metadata: metadata["validation"]["reliability"].update(
            sufficient=False
        ),
        lambda metadata: metadata["validation"]["candidates"][
            "Linear Regression"
        ].update(fold_count=2),
        lambda metadata: metadata["validation"]["candidates"][
            "Linear Regression"
        ]["folds"][0].update(validation_participants=19),
        lambda metadata: metadata["validation"]["candidates"][
            "Linear Regression"
        ].update(mae=4.0),
    ],
)
def test_registered_metadata_without_all_gates_is_not_model_ready(
    monkeypatch,
    tmp_path,
    mutate,
):
    metadata = validated_metadata()
    mutate(metadata)
    mock_registry_files(monkeypatch, tmp_path, metadata)
    monkeypatch.setattr(
        model_registry,
        "get_training_readiness",
        lambda _raw_dir: readiness(True),
    )
    monkeypatch.setattr(
        model_registry,
        "_valid_observed_weeks",
        lambda: [1, 2, 3, 4, 5],
    )

    status = model_registry.get_model_status(tmp_path)

    assert status["model_available"] is False
    assert status["model_status"] == "invalid_registration"
    assert status["training_pairs"] is None


def test_a_validated_registry_is_not_servable_with_fewer_than_three_current_weeks(
    monkeypatch,
    tmp_path,
):
    mock_registry_files(monkeypatch, tmp_path, validated_metadata())
    monkeypatch.setattr(
        model_registry,
        "get_training_readiness",
        lambda _raw_dir: readiness(True),
    )
    monkeypatch.setattr(
        model_registry,
        "_valid_observed_weeks",
        lambda: [1, 2],
    )

    status = model_registry.get_model_status(tmp_path)

    assert status["model_available"] is False
    assert status["future_user_mode"] == "descriptive_only"
    assert "at least 3 valid observed weeks" in status["readiness_message"]


def test_week_count_uses_only_valid_observed_study_rows(monkeypatch):
    from app.services.longitudinal.analysis_service import analysis_service

    monkeypatch.setattr(
        analysis_service,
        "get_dataset",
        lambda: pd.DataFrame(
            [
                {
                    "study_week": 1,
                    "ai_study_hours": 1,
                    "independent_study_hours": 2,
                },
                {
                    "study_week": 2,
                    "ai_study_hours": 0,
                    "independent_study_hours": 0,
                },
                {
                    "study_week": 3,
                    "ai_study_hours": None,
                    "independent_study_hours": 2,
                },
                {
                    "study_week": 4,
                    "ai_study_hours": 2,
                    "independent_study_hours": 2,
                },
            ]
        ),
    )

    assert model_registry._valid_observed_weeks() == [1, 4]
