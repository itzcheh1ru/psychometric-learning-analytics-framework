import json

import pandas as pd
import pytest

from app.services.longitudinal.ml.config import ML_TARGET_COLUMN
from app.services.longitudinal.ml.evaluate import (
    evaluate_temporal_candidates,
    rolling_origin_folds,
)
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)
from app.services.longitudinal.ml import train
from app.services.longitudinal.ml.train import (
    run_reproducible_training_command,
    run_training_pipeline,
)


def temporal_pairs(participants=3, transitions=(1, 2, 3)):
    feature_names = Component3FeaturePipeline().feature_names
    rows = []
    for current_week in transitions:
        for participant_index in range(participants):
            current_share = 25 + participant_index + (current_week * 2)
            row = {
                "participant_reference": f"P{participant_index:03d}",
                "current_study_week": current_week,
                "target_study_week": current_week + 1,
                ML_TARGET_COLUMN: current_share + 5,
            }
            row.update({name: 0.0 for name in feature_names})
            row["ai_study_share"] = current_share
            row["independent_study_share"] = 100 - current_share
            rows.append(row)
    return pd.DataFrame(rows)


def test_rolling_origin_never_trains_on_a_later_target_week():
    dataset = temporal_pairs()

    folds = rolling_origin_folds(dataset)

    assert [fold["validation_current_week"] for fold in folds] == [2, 3]
    assert [
        fold["training_pairs"]
        for fold in folds
    ] == [3, 6]
    for fold in folds:
        training = dataset.loc[fold["training_indices"]]
        assert training["current_study_week"].max() < fold["validation_current_week"]
        assert training["target_study_week"].max() <= fold["validation_current_week"]
        assert fold["overlapping_participants"] == 3


def test_rolling_origin_rejects_a_training_target_from_the_validation_future():
    dataset = temporal_pairs()
    dataset.loc[dataset["current_study_week"] == 1, "target_study_week"] = 4

    with pytest.raises(ValueError, match="Temporal validation leakage"):
        rolling_origin_folds(dataset)


def test_temporal_evaluator_rejects_target_as_a_predictor():
    dataset = temporal_pairs()

    with pytest.raises(ValueError, match="Target and pair metadata"):
        evaluate_temporal_candidates(
            dataset,
            [ML_TARGET_COLUMN],
            {"Persistence Baseline (current AI Study Share)": None},
        )


def test_training_pipeline_reports_insufficient_real_time_folds_without_overwrite(
    tmp_path,
):
    model_file = tmp_path / "best_model.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    report_file = tmp_path / "model_comparison_report.json"
    model_file.write_bytes(b"existing-model")
    metadata_file.write_text('{"existing": true}', encoding="utf-8")
    dataset = temporal_pairs(participants=25, transitions=(1,))

    report = run_training_pipeline(
        dataset,
        model_file=model_file,
        metadata_file=metadata_file,
        report_file=report_file,
    )
    written_report = json.loads(report_file.read_text(encoding="utf-8"))

    assert report["status"] == "insufficient_data"
    assert report["model_saved"] is False
    assert report["selected_model"] is None
    assert report["validation"]["reliability"]["temporal_folds_available"] == 0
    assert model_file.read_bytes() == b"existing-model"
    assert metadata_file.read_text(encoding="utf-8") == '{"existing": true}'
    assert len(written_report["models"]) == 4
    assert all(model["mae"] is None for model in written_report["models"])


def test_training_pipeline_rejects_nonconsecutive_target_weeks():
    dataset = temporal_pairs(participants=25, transitions=(1, 2, 3, 4))
    dataset.loc[0, "target_study_week"] = 3

    with pytest.raises(ValueError, match="immediately-next-week"):
        run_training_pipeline(dataset)


def test_validated_candidate_is_saved_with_required_metadata(
    monkeypatch,
    tmp_path,
):
    from app.services.longitudinal.ml import model_registry

    model_file = tmp_path / "best_model.joblib"
    metadata_file = tmp_path / "model_metadata.json"
    report_file = tmp_path / "model_comparison_report.json"
    dataset = temporal_pairs(participants=25, transitions=(1, 2, 3, 4))

    report = run_training_pipeline(
        dataset,
        model_file=model_file,
        metadata_file=metadata_file,
        report_file=report_file,
    )
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))

    assert report["status"] == "validated"
    assert report["model_saved"] is True
    assert model_file.is_file()
    assert metadata["target_name"] == ML_TARGET_COLUMN
    assert len(metadata["feature_names"]) == 48
    assert metadata["training_weeks"] == [1, 2, 3, 4, 5]
    assert metadata["validation_method"].startswith(
        "Expanding-window rolling-origin"
    )
    assert metadata["evaluation_metrics"]["mae"] < (
        report["validation"]["baseline_metrics"]["mae"]
    )
    assert metadata["training_timestamp"]
    assert metadata["feature_explanations"]["status"] == "available"
    assert metadata["feature_explanations"]["features"]

    monkeypatch.setattr(model_registry, "MODEL_FILE", model_file)
    monkeypatch.setattr(model_registry, "MODEL_METADATA_FILE", metadata_file)
    monkeypatch.setattr(
        model_registry,
        "_valid_observed_weeks",
        lambda: [1, 2, 3, 4, 5],
    )
    loaded_model, loaded_metadata = model_registry.load_registered_model()

    prediction = loaded_model.predict(
        dataset[Component3FeaturePipeline().feature_names].iloc[[0]]
    )
    assert len(prediction) == 1
    assert loaded_metadata["model_version"] == metadata["model_version"]


def test_reproducible_command_writes_pending_artifacts_without_model_claim(
    monkeypatch,
    tmp_path,
):
    report_dir = tmp_path / "reports"
    raw_dir = tmp_path / "raw"
    monkeypatch.setattr(train, "RAW_DATA_DIR", raw_dir)
    monkeypatch.setattr(train, "REPORT_DIR", report_dir)
    monkeypatch.setattr(
        train,
        "PREPROCESSING_METADATA_FILE",
        report_dir / "preprocessing_metadata.json",
    )
    monkeypatch.setattr(
        train,
        "FEATURE_EXPLANATION_FILE",
        report_dir / "feature_explanations.json",
    )
    monkeypatch.setattr(
        train,
        "TRAINING_REPORT_FILE",
        report_dir / "component3_training_report.md",
    )
    monkeypatch.setattr(
        train,
        "MODEL_COMPARISON_REPORT_FILE",
        report_dir / "model_comparison_report.json",
    )
    monkeypatch.setattr(
        train,
        "get_training_readiness",
        lambda _raw_dir: {
            "available_weeks": [1, 2],
            "completed_weeks": [1, 2],
            "minimum_completed_weeks": 5,
            "training_ready": False,
        },
    )
    monkeypatch.setattr(
        train,
        "build_longitudinal_dataset",
        lambda: temporal_pairs(participants=25, transitions=(1,)),
    )

    report = run_reproducible_training_command()
    preprocessing = json.loads(
        (report_dir / "preprocessing_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    explanations = json.loads(
        (report_dir / "feature_explanations.json").read_text(
            encoding="utf-8"
        )
    )
    human_report = (report_dir / "component3_training_report.md").read_text(
        encoding="utf-8"
    )

    assert report["status"] == "insufficient_data"
    assert report["model_saved"] is False
    assert preprocessing["feature_names"] == Component3FeaturePipeline().feature_names
    assert explanations["status"] == "unavailable"
    assert "Model saved:** no" in human_report
    assert "Week 1, Week 2" in human_report
