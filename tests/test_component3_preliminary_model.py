import json

import pandas as pd
import pytest

from app.routes import component3 as component3_routes
from app.services.longitudinal.ml import preliminary_experiment
from app.services.longitudinal.ml.config import (
    ML_TARGET_COLUMN,
)
from app.services.longitudinal.ml.dataset_builder import get_training_readiness
from app.services.longitudinal.ml.preliminary_experiment import (
    PRELIMINARY_LABEL,
    get_preliminary_model_status,
    run_preliminary_experiment,
)
from app.services.longitudinal.ml.preliminary_inference import (
    PreliminaryPredictionUnavailableError,
)


@pytest.fixture
def preliminary_week_01_to_03_records():
    rows = []
    participants = range(101)
    for week in (1, 2, 3):
        for participant in participants:
            if week == 2 and participant == 0:
                continue
            study_hours = 2.0 + (participant % 7) * 0.5 + week * 0.25
            rows.append(
                {
                    "participant_reference": f"TEST{participant:03d}",
                    "study_week": week,
                    "ai_study_hours": study_hours,
                    "independent_study_hours": study_hours,
                    "ai_sessions": (participant + week) % 8,
                    "prompt_count": (participant * 3 + week) % 17,
                    "learning_activity": (
                        "Concept learning"
                        if participant % 2 == 0
                        else "Coding / debugging"
                    ),
                    "workload_pressure": (
                        "Moderate" if participant % 3 else "High"
                    ),
                    "perceived_productivity": (
                        "Neutral"
                        if participant % 2 == 0
                        else "Somewhat productive"
                    ),
                    "study_methods": "Reading textbooks/notes",
                    "prompt_purpose": "Concept explanation",
                }
            )
    return pd.DataFrame(rows)


def test_week_01_to_03_experiment_is_temporal_and_does_not_save_unselected_model(
    preliminary_week_01_to_03_records,
    tmp_path,
):
    records = preliminary_week_01_to_03_records
    model_file = tmp_path / "preliminary_model.joblib"
    report_json = tmp_path / "preliminary_report.json"
    report_markdown = tmp_path / "preliminary_report.md"

    assert sorted(records["study_week"].unique()) == [1, 2, 3]
    assert len(records) == 302
    report = run_preliminary_experiment(
        records,
        model_file=model_file,
        report_json=report_json,
        report_markdown=report_markdown,
    )

    assert report["title"] == PRELIMINARY_LABEL
    assert report["available_weeks"] == [1, 2, 3]
    assert report["dataset_size"] == 302
    assert report["week_01_to_02_transition_count"] == 100
    assert report["week_02_to_03_transition_count"] == 100
    assert report["number_of_student_week_pairs"] == 200
    assert report["training_period"].startswith("Week 01 → Week 02")
    assert report["evaluation_period"].startswith("Week 02 → Week 03")
    assert report["participant_overlap"] == {
        "training_participants": 100,
        "evaluation_participants": 100,
        "overlapping_participants": 100,
        "independent_subject_validation": False,
        "latest_training_target_week": 2,
    }
    assert report["target_name"] == ML_TARGET_COLUMN
    assert report["selected_model"] is None
    assert report["model_saved"] is False
    assert report["final_model_available"] is False
    assert report["baseline_performance"]["mae"] == pytest.approx(0.0)
    assert all(
        model["status"] in {"baseline", "not_selected"}
        for model in report["models"]
    )
    assert not model_file.exists()
    assert report_json.is_file()
    assert PRELIMINARY_LABEL in report_markdown.read_text(encoding="utf-8")


def test_preliminary_experiment_rejects_final_artifact_paths(
    preliminary_week_01_to_03_records,
    monkeypatch,
    tmp_path,
):
    final_model = tmp_path / "best_model.joblib"
    final_metadata = tmp_path / "model_metadata.json"
    final_model.write_bytes(b"existing final model")
    final_metadata.write_text('{"existing": true}', encoding="utf-8")
    monkeypatch.setattr(preliminary_experiment, "MODEL_FILE", final_model)
    monkeypatch.setattr(
        preliminary_experiment,
        "MODEL_METADATA_FILE",
        final_metadata,
    )

    with pytest.raises(ValueError, match="must not overwrite final"):
        run_preliminary_experiment(
            preliminary_week_01_to_03_records,
            model_file=final_model,
            report_json=tmp_path / "report.json",
            report_markdown=tmp_path / "report.md",
        )

    assert final_model.read_bytes() == b"existing final model"
    assert final_metadata.read_text(encoding="utf-8") == '{"existing": true}'


def test_preliminary_status_does_not_claim_model_when_report_has_no_selection(
    tmp_path,
):
    report = {
        "status": "no_candidate_passed_baseline",
        "model_saved": False,
        "selected_model": None,
        "dataset_version": "verified-data",
    }
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(report), encoding="utf-8")

    status = get_preliminary_model_status(
        model_file=tmp_path / "missing.joblib",
        report_json=report_file,
    )

    assert status["preliminary_model_available"] is False
    assert status["status"] == "no_candidate_passed_baseline"


def test_preliminary_experiment_keeps_the_final_five_week_gate(tmp_path):
    for week in range(1, 4):
        (tmp_path / f"Week_{week:02d}_REAL.xlsx").touch()

    readiness = get_training_readiness(raw_dir=tmp_path)

    assert readiness["minimum_completed_weeks"] == 5
    assert readiness["completed_weeks"] == [1, 2, 3]
    assert readiness["training_ready"] is False


def test_preliminary_api_is_separate_and_reports_unavailable_prediction(
    client,
    monkeypatch,
):
    status_response = client.get("/api/component3/preliminary/status")
    assert status_response.status_code == 200
    assert "preliminary_model_available" in status_response.get_json()
    assert "model_available" not in status_response.get_json()

    def unavailable(_records):
        raise PreliminaryPredictionUnavailableError(
            "No preliminary model is currently available."
        )

    monkeypatch.setattr(
        component3_routes,
        "predict_preliminary_for_user",
        unavailable,
    )
    response = client.post(
        "/api/component3/preliminary/predict",
        json={"records": [{"participant_reference": "learner-01"}]},
    )

    assert response.status_code == 503
    assert response.get_json()["preliminary_model_available"] is False
    assert response.get_json()["final_model"] is False
    assert response.get_json()["research_training_data"] is False


def test_student_page_labels_preliminary_prototype_and_warning(client):
    response = client.get("/component3/")

    assert response.status_code == 200
    assert b"ML exploration" in response.data
    assert b"Exploratory ML Pattern Discovery is a research-only analysis." in response.data
    assert b"not used to generate recommendations" in response.data
