import json

import pandas as pd
import pytest

from app.services.longitudinal.feature_engineering import (
    build_feature_dataset,
    calculate_shift_index,
    calculate_weekly_changes,
    generate_indicators,
)
from app.services.longitudinal.ml import feature_pipeline
from app.services.longitudinal.ml.feature_pipeline import (
    Component3FeaturePipeline,
    write_feature_metadata,
)
from app.services.longitudinal import participant_features


def weekly_rows():
    return pd.DataFrame(
        [
            {
                "participant_reference": "P1",
                "study_week": 4,
                "ai_study_hours": 4,
                "independent_study_hours": 6,
                "ai_sessions": 3,
                "prompt_count": 12,
                "prompt_detail": 4,
                "workload_pressure": "High",
                "perceived_productivity": "Somewhat productive",
                "learning_activity": "Assignment work",
                "study_methods": "Reading textbooks/notes;Flashcards/active recall",
                "prompt_purpose": "Concept explanation",
                "other_prompt_purposes": "Summarisation",
            },
            {
                "participant_reference": "P1",
                "study_week": 2,
                "ai_study_hours": None,
                "independent_study_hours": 4,
                "ai_sessions": 1,
                "prompt_count": None,
                "prompt_detail": None,
                "workload_pressure": None,
                "perceived_productivity": None,
                "learning_activity": None,
                "study_methods": None,
                "prompt_purpose": None,
                "other_prompt_purposes": None,
            },
            {
                "participant_reference": "P1",
                "study_week": 1,
                "ai_study_hours": 2,
                "independent_study_hours": 8,
                "ai_sessions": 1,
                "prompt_count": 2,
                "prompt_detail": 2,
                "workload_pressure": "Low",
                "perceived_productivity": "Neutral",
                "learning_activity": "Concept learning",
                "study_methods": "Reading textbooks/notes",
                "prompt_purpose": "Coding / debugging",
                "other_prompt_purposes": None,
            },
            {
                "participant_reference": "P1",
                "study_week": 3,
                "ai_study_hours": 6,
                "independent_study_hours": 4,
                "ai_sessions": 2,
                "prompt_count": 8,
                "prompt_detail": 3,
                "workload_pressure": "Moderate",
                "perceived_productivity": "Very productive",
                "learning_activity": "Writing",
                "study_methods": "Practice problems/past papers",
                "prompt_purpose": "Assignment support",
                "other_prompt_purposes": None,
            },
        ]
    )


def test_required_behavioral_features_and_categorical_encodings_exist():
    source = weekly_rows()
    pipeline = Component3FeaturePipeline()
    transformed = pipeline.fit_transform(source)

    required = {
        "total_recorded_study_hours",
        "ai_study_share",
        "independent_study_share",
        "prompt_frequency",
        "ai_sessions",
        "prompt_detail",
        "workload_pressure_numeric",
        "perceived_productivity_numeric",
        "ai_share_change",
        "independent_share_change",
        "prompt_count_change",
        "ai_hours_change",
        "study_pattern_shift",
        "learning_activity__concept_learning",
        "study_method__reading_textbooks_notes",
        "prompt_purpose__summarisation",
    }

    assert required.issubset(transformed.columns)
    row_four = transformed[
        transformed.index
        == transformed["prompt_frequency"].astype("float64").idxmax()
    ].iloc[0]
    assert row_four["workload_pressure_numeric"] == 3
    assert row_four["perceived_productivity_numeric"] == 4
    assert row_four["prompt_frequency"] == 12
    assert row_four["study_method__reading_textbooks_notes"] == 1
    assert row_four["prompt_purpose__summarisation"] == 1


def test_longitudinal_features_use_previous_valid_observation_only():
    source = weekly_rows()
    result = calculate_shift_index(
        calculate_weekly_changes(generate_indicators(source))
    )

    week_two = result[result["study_week"] == 2].iloc[0]
    week_three = result[result["study_week"] == 3].iloc[0]
    week_four = result[result["study_week"] == 4].iloc[0]

    assert pd.isna(week_two["ai_share_change"])
    assert week_three["ai_share_change"] == pytest.approx(40)
    assert week_three["prompt_count_change"] == pytest.approx(6)
    assert week_four["prompt_count_change"] == pytest.approx(4)
    assert week_three["study_pattern_shift"] == pytest.approx(40)


def test_missing_numeric_values_are_preserved_and_categorical_missing_marked():
    pipeline = Component3FeaturePipeline()
    transformed = pipeline.transform(
        pd.DataFrame(
            [
                {
                    "participant_reference": "P1",
                    "study_week": 1,
                    "ai_study_hours": None,
                    "independent_study_hours": 0,
                    "prompt_count": None,
                    "learning_activity": None,
                    "study_methods": None,
                    "prompt_purpose": None,
                    "other_prompt_purposes": None,
                }
            ]
        )
    )

    assert pd.isna(transformed.loc[0, "prompt_frequency"])
    assert pd.isna(transformed.loc[0, "ai_study_share"])
    assert transformed.loc[0, "learning_activity__missing"] == 1
    assert transformed.loc[0, "study_method__missing"] == 1
    assert transformed.loc[0, "prompt_purpose__missing"] == 1


def test_future_unknown_categories_keep_the_same_feature_schema():
    pipeline = Component3FeaturePipeline()
    training = pipeline.transform(weekly_rows())
    future = pipeline.transform(
        pd.DataFrame(
            [
                {
                    "participant_reference": "U1",
                    "study_week": "Week 1",
                    "ai_study_hours": 1,
                    "independent_study_hours": 2,
                    "prompt_count": 1,
                    "learning_activity": "Future activity",
                    "study_methods": "Future study method",
                    "prompt_purpose": "Future purpose",
                    "other_prompt_purposes": None,
                }
            ]
        )
    )

    assert future.columns.tolist() == training.columns.tolist()
    assert future.loc[0, "learning_activity__unknown"] == 1
    assert future.loc[0, "study_method__unknown"] == 1
    assert future.loc[0, "prompt_purpose__unknown"] == 1


def test_feature_metadata_describes_schema_missingness_and_target(
    monkeypatch,
    tmp_path,
):
    pipeline = Component3FeaturePipeline()
    engineered = weekly_rows()
    transformed = pipeline.fit_transform(engineered)
    monkeypatch.setattr(
        feature_pipeline,
        "FEATURE_SCHEMA_FILE",
        tmp_path / "feature_schema.json",
    )
    monkeypatch.setattr(
        feature_pipeline,
        "FEATURE_SUMMARY_FILE",
        tmp_path / "feature_summary.json",
    )

    schema_path, summary_path = write_feature_metadata(
        pipeline,
        transformed,
        engineered,
    )
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert schema["feature_names"] == transformed.columns.tolist()
    assert "immediately following study week" in schema["target_definition"]
    assert "preserve NaN" in schema["missing_value_handling"]["numeric"]
    assert summary["feature_count"] == transformed.shape[1]
    assert summary["available_weeks"] == [1, 2, 3, 4]
    assert summary["target_definition"] == schema["target_definition"]


def test_exported_feature_dataset_is_chronologically_ordered(
    monkeypatch,
    tmp_path,
):
    source = weekly_rows()
    input_file = tmp_path / "weekly_clean.csv"
    output_file = tmp_path / "weekly_features.csv"
    source.to_csv(input_file, index=False)
    monkeypatch.setattr(
        "app.services.longitudinal.feature_engineering.INPUT_FILE",
        input_file,
    )
    monkeypatch.setattr(
        "app.services.longitudinal.feature_engineering.OUTPUT_FILE",
        output_file,
    )
    monkeypatch.setattr(
        feature_pipeline,
        "FEATURE_SCHEMA_FILE",
        tmp_path / "feature_schema.json",
    )
    monkeypatch.setattr(
        feature_pipeline,
        "FEATURE_SUMMARY_FILE",
        tmp_path / "feature_summary.json",
    )

    result = build_feature_dataset()

    assert result[["study_week", "participant_reference"]].values.tolist() == [
        [1, "P1"],
        [2, "P1"],
        [3, "P1"],
        [4, "P1"],
    ]


def test_participant_longitudinal_datasets_preserve_repeated_measure_structure():
    source = pd.concat(
        [
            pd.DataFrame(
                {
                    "participant_reference": ["P1"] * 6,
                    "study_week": [1, 2, 3, 4, 5, 6],
                    "ai_study_hours": [2, 3, 4, 5, 6, 7],
                    "independent_study_hours": [8, 7, 6, 5, 4, 3],
                    "ai_sessions": [1, 2, 2, 3, 4, 5],
                    "prompt_count": [2, 4, 6, 8, 10, 12],
                    "prompt_detail": [1, 2, 3, 4, 5, 5],
                    "workload_pressure": [
                        "Low", "Moderate", "Moderate", "High", "High", "Moderate"
                    ],
                    "perceived_productivity": [
                        "Neutral", "Somewhat productive", "Very productive",
                        "Very productive", "Somewhat productive", "Neutral"
                    ],
                    "learning_activity": [
                        "Concept learning", "Coding / debugging",
                        "Assignment work", "Writing", "Revision / exam preparation",
                        "Reading / research"
                    ],
                    "study_methods": ["Reading textbooks/notes"] * 6,
                    "prompt_purpose": ["Concept explanation"] * 6,
                    "other_prompt_purposes": [None] * 6,
                    "follow_up_prompt_measure": ["frequency"] + ["agreement"] * 5,
                    "follow_up_prompt_behaviour": [
                        "Sometimes", "Neutral", "Agree", "Agree",
                        "Strongly agree", "Agree"
                    ],
                    "prompt_change": [None] * 6,
                    "prompt_change_reason": [None] * 6,
                    "prompt_detail_change": [None] * 6,
                }
            ),
            pd.DataFrame(
                {
                    "participant_reference": ["P2"] * 6,
                    "study_week": [1, 2, 3, 4, 5, 6],
                    "ai_study_hours": [1, 1, 1, 1, 1, 1],
                    "independent_study_hours": [9, 9, 9, 9, 9, 9],
                    "ai_sessions": [1, 1, 1, 1, 1, 1],
                    "prompt_count": [1, 1, 1, 1, 1, 1],
                    "prompt_detail": [2, 2, 2, 2, 2, 2],
                    "workload_pressure": ["Low"] * 6,
                    "perceived_productivity": ["Neutral"] * 6,
                    "learning_activity": ["Concept learning"] * 6,
                    "study_methods": ["Reading textbooks/notes"] * 6,
                    "prompt_purpose": ["Concept explanation"] * 6,
                    "other_prompt_purposes": [None] * 6,
                    "follow_up_prompt_measure": ["frequency"] + ["agreement"] * 5,
                    "follow_up_prompt_behaviour": ["Never"] * 6,
                    "prompt_change": [None] * 6,
                    "prompt_change_reason": [None] * 6,
                    "prompt_detail_change": [None] * 6,
                }
            ),
        ],
        ignore_index=True,
    )

    summaries, transitions, profiles, methodology = (
        participant_features.build_longitudinal_datasets(source)
    )

    assert summaries.shape[0] == 2
    assert summaries["participant_reference"].nunique() == 2
    assert transitions.shape[0] == 10
    assert set(transitions["transition_id"]) == {
        "01_to_02", "02_to_03", "03_to_04",
        "04_to_05", "05_to_06",
    }
    assert transitions.groupby("transition_id").size().to_dict() == {
        "01_to_02": 2, "02_to_03": 2, "03_to_04": 2,
        "04_to_05": 2, "05_to_06": 2,
    }
    assert profiles.shape[0] == 2
    assert profiles["complete_six_week_trajectory"].all()
    assert methodology["participant_unit"] == (
        "One row per participant_reference."
    )

    p1 = summaries.set_index("participant_reference").loc["P1"]
    assert p1["ai_study_hours_week_01"] == pytest.approx(2)
    assert p1["ai_study_hours_week_06"] == pytest.approx(7)
    assert p1["ai_study_hours_first_to_last_change"] == pytest.approx(5)
    assert p1["ai_study_share_valid_observation_count"] == 6
    assert p1["ai_study_share_linear_slope_per_week"] is not None
    assert p1["prompt_detail_valid_observation_count"] == 6
    assert p1["follow_up_prompt_behaviour_repeat_week_observation_count"] == 5


def test_missing_weeks_and_zero_totals_do_not_create_observations_or_zero_shares():
    source = pd.DataFrame(
        [
            {
                "participant_reference": "P1",
                "study_week": 1,
                "ai_study_hours": 0,
                "independent_study_hours": 0,
                "ai_sessions": 0,
                "prompt_count": 0,
                "prompt_detail": 1,
            },
            {
                "participant_reference": "P1",
                "study_week": 3,
                "ai_study_hours": None,
                "independent_study_hours": 4,
                "ai_sessions": None,
                "prompt_count": None,
                "prompt_detail": None,
            },
            {
                "participant_reference": "P1",
                "study_week": 5,
                "ai_study_hours": 2,
                "independent_study_hours": 3,
                "ai_sessions": 1,
                "prompt_count": 2,
                "prompt_detail": 3,
            },
            {
                "participant_reference": "P1",
                "study_week": 6,
                "ai_study_hours": 4,
                "independent_study_hours": 3,
                "ai_sessions": 2,
                "prompt_count": 4,
                "prompt_detail": 4,
            },
        ]
    )

    summaries, transitions, profiles, _ = (
        participant_features.build_longitudinal_datasets(source)
    )

    assert len(summaries) == 1
    assert summaries.loc[0, "observed_weeks"] == "1;3;5;6"
    assert summaries.loc[0, "missing_study_weeks"] == "2;4"
    assert not summaries.loc[0, "complete_six_week_trajectory"]
    assert len(transitions) == 1
    assert set(transitions["transition_id"]) == {"05_to_06"}
    assert pd.isna(profiles.loc[0, "week_02_ai_study_hours"])
    assert pd.isna(profiles.loc[0, "week_04_ai_study_hours"])

    p1_profile = profiles.loc[0]
    assert pd.isna(p1_profile["week_01_ai_study_share"])
    assert p1_profile["week_05_ai_study_share"] == pytest.approx(40)


def test_insufficient_slope_evidence_is_reported_as_missing():
    source = pd.DataFrame(
        [
            {
                "participant_reference": "P1",
                "study_week": week,
                "ai_study_hours": week,
                "independent_study_hours": 6 - week,
                "ai_sessions": week,
                "prompt_count": week,
                "prompt_detail": 3,
                "workload_pressure": "Moderate",
                "perceived_productivity": "Neutral",
            }
            for week in (1, 2, 3)
        ]
    )

    summaries, _, _, _ = participant_features.build_longitudinal_datasets(source)
    p1 = summaries.loc[0]

    assert pd.isna(p1["ai_study_hours_linear_slope_per_week"])
    assert pd.isna(p1["prompt_frequency_linear_slope_per_week"])
    assert pd.isna(p1["workload_pressure_trend_spearman_rho"])


def test_duplicate_participant_weeks_are_rejected_before_participant_aggregation():
    source = pd.DataFrame(
        [
            {
                "participant_reference": "P1",
                "study_week": 1,
                "ai_study_hours": 2,
                "independent_study_hours": 4,
            },
            {
                "participant_reference": "P1",
                "study_week": 1,
                "ai_study_hours": 3,
                "independent_study_hours": 4,
            },
        ]
    )

    with pytest.raises(ValueError, match="duplicate participant-week"):
        participant_features.build_longitudinal_datasets(source)


def test_write_longitudinal_datasets_patches_all_outputs(monkeypatch, tmp_path):
    source = pd.DataFrame(
        [
            {
                "participant_reference": "P1",
                "study_week": week,
                "ai_study_hours": week,
                "independent_study_hours": 6 - week,
                "ai_sessions": week,
                "prompt_count": week,
            }
            for week in range(1, 7)
        ]
    )
    monkeypatch.setattr(
        participant_features,
        "PROCESSED_DIR",
        tmp_path,
    )
    monkeypatch.setattr(
        participant_features,
        "PARTICIPANT_FEATURES_FILE",
        tmp_path / "participant_features.csv",
    )
    monkeypatch.setattr(
        participant_features,
        "TRANSITIONS_FILE",
        tmp_path / "transitions.csv",
    )
    monkeypatch.setattr(
        participant_features,
        "PARTICIPANT_PROFILES_FILE",
        tmp_path / "profiles.csv",
    )
    monkeypatch.setattr(
        participant_features,
        "METHOD_REPORT_FILE",
        tmp_path / "methodology.json",
    )

    outputs = participant_features.write_longitudinal_datasets(source)

    assert set(outputs) == {
        "participant_features",
        "transitions",
        "profiles",
    }
    assert (tmp_path / "participant_features.csv").exists()
    assert (tmp_path / "transitions.csv").exists()
    assert (tmp_path / "profiles.csv").exists()
    assert (tmp_path / "methodology.json").exists()
