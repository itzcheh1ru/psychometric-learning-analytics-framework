import json

import pandas as pd
import pytest

from app.services.longitudinal.ml import dataset_builder
from app.services.longitudinal.ml.dataset_builder import (
    TARGET_COLUMN,
    _build_observed_week_pairs,
    build_longitudinal_dataset,
)
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
)


def weekly_observations():
    return pd.DataFrame(
        [
            {
                "participant_reference": "P1",
                "study_week": 1,
                "ai_study_hours": 2,
                "independent_study_hours": 8,
                "prompt_count": 2,
                "prompt_detail": 2,
                "learning_activity": "Concept learning",
                "study_methods": "Reading textbooks/notes",
                "prompt_purpose": "Concept explanation",
            },
            {
                "participant_reference": "P1",
                "study_week": 2,
                "ai_study_hours": 4,
                "independent_study_hours": 6,
                "prompt_count": 4,
                "prompt_detail": 3,
                "learning_activity": "Assignment work",
                "study_methods": "Flashcards/active recall",
                "prompt_purpose": "Summarisation",
            },
            {
                "participant_reference": "P1",
                "study_week": 3,
                "ai_study_hours": 6,
                "independent_study_hours": 2,
                "prompt_count": 7,
                "prompt_detail": 4,
                "learning_activity": "Writing",
                "study_methods": "Practice problems/past papers",
                "prompt_purpose": "Assignment support",
            },
            {
                "participant_reference": "P2",
                "study_week": 1,
                "ai_study_hours": 1,
                "independent_study_hours": 3,
                "prompt_count": 1,
                "prompt_detail": 2,
            },
            {
                "participant_reference": "P2",
                "study_week": 3,
                "ai_study_hours": 2,
                "independent_study_hours": 2,
                "prompt_count": 2,
                "prompt_detail": 3,
            },
            {
                "participant_reference": "P3",
                "study_week": 1,
                "ai_study_hours": 2,
                "independent_study_hours": 2,
                "prompt_count": 1,
                "prompt_detail": 2,
            },
            {
                "participant_reference": "P3",
                "study_week": 2,
                "ai_study_hours": 0,
                "independent_study_hours": 0,
                "prompt_count": 2,
                "prompt_detail": 3,
            },
        ]
    )


def test_pairs_use_only_observed_consecutive_weeks_and_current_week_features():
    dataset, report = _build_observed_week_pairs(weekly_observations())

    assert len(dataset) == 2
    assert dataset[["participant_reference", "current_study_week"]].values.tolist() == [
        ["P1", 1],
        ["P1", 2],
    ]
    assert dataset["target_study_week"].tolist() == [2, 3]
    assert dataset["ai_study_share"].tolist() == pytest.approx([20, 40])
    assert dataset[TARGET_COLUMN].tolist() == pytest.approx([40, 75])
    assert pd.isna(dataset.loc[0, "ai_share_change"])
    assert dataset.loc[1, "ai_share_change"] == pytest.approx(20)
    assert dataset.loc[1, "prompt_count_change"] == pytest.approx(2)
    assert "study_week" not in report["feature_names"]
    assert "target_study_week" not in report["feature_names"]
    assert TARGET_COLUMN not in report["feature_names"]
    assert report["total_student_week_pairs"] == 2
    assert report["unique_participants"] == 1
    assert report["weeks_represented"] == [1, 2, 3]
    assert report["participants_contributing_multiple_training_pairs"] == 1
    assert report["feature_count"] == 48
    assert report["target_distribution"]["count"] == 2
    assert report["missing_values"]["by_column"]["ai_sessions"] == 2


def test_duplicate_participant_week_is_rejected_as_ambiguous():
    records = pd.concat(
        [weekly_observations(), weekly_observations().iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="duplicate participant-week"):
        _build_observed_week_pairs(records)


def test_future_week_values_do_not_change_current_week_features():
    original = weekly_observations()
    changed_future = original.copy()
    changed_future.loc[
        (changed_future["participant_reference"] == "P1")
        & (changed_future["study_week"] == 2),
        ["ai_study_hours", "independent_study_hours", "prompt_count"],
    ] = [9, 1, 100]

    original_pairs, _ = _build_observed_week_pairs(original)
    changed_pairs, _ = _build_observed_week_pairs(changed_future)
    original_current = original_pairs.loc[
        original_pairs["current_study_week"] == 1
    ].iloc[0]
    changed_current = changed_pairs.loc[
        changed_pairs["current_study_week"] == 1
    ].iloc[0]
    feature_names = Component3FeaturePipeline().feature_names

    assert original_current[feature_names].equals(
        changed_current[feature_names]
    )
    assert original_current[TARGET_COLUMN] != changed_current[TARGET_COLUMN]


def test_dataset_builder_writes_pair_report_and_pending_status(
    monkeypatch,
    tmp_path,
):
    dataset_path = tmp_path / "component3_ml_dataset.csv"
    report_path = tmp_path / "ml_dataset_report.json"
    monkeypatch.setattr(
        dataset_builder,
        "build_research_dataset",
        weekly_observations,
    )
    monkeypatch.setattr(
        dataset_builder,
        "get_training_readiness",
        lambda: {
            "available_weeks": [1, 2],
            "completed_weeks": [1, 2],
            "minimum_completed_weeks": 4,
            "training_ready": False,
            "status": "pending",
        },
    )
    monkeypatch.setattr(dataset_builder, "ML_DATASET_FILE", dataset_path)
    monkeypatch.setattr(dataset_builder, "ML_DATASET_REPORT_FILE", report_path)

    dataset = build_longitudinal_dataset()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    written = pd.read_csv(dataset_path)

    assert len(dataset) == len(written) == 2
    assert report["total_student_week_pairs"] == 2
    assert report["training_status"] == "pending"
    assert report["training_message"] == (
        "Model training is pending until sufficient REAL longitudinal "
        "observations are available."
    )
    assert report["final_model_trained"] is False
