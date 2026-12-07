import json

import numpy as np
import pandas as pd

from app.services.longitudinal.ml import clustering_experiment
from app.services.longitudinal.ml import clustering_robustness
from app.services.longitudinal.pattern_discovery import (
    discover_deterministic_patterns,
)


def complete_participant_fixture(count=100):
    rows = []
    for index in range(count):
        ai = 20 + (index % 10)
        independent = 80 - (index % 10)
        rows.append(
            {
                "participant_reference": f"P{index + 1:03d}",
                "complete_six_week_trajectory": True,
                "observed_weeks": "1;2;3;4;5;6",
                "ai_study_share_week_01": float(ai - 5),
                "ai_study_share_week_06": float(ai + 5),
                "ai_study_share_first_to_last_change": 10.0,
                "ai_study_share_mean": float(ai),
                "ai_study_share_standard_deviation": 3.0,
                "ai_study_share_linear_slope_per_week": 1.0,
                "independent_study_share_week_01": float(independent + 5),
                "independent_study_share_week_06": float(independent - 5),
                "independent_study_share_first_to_last_change": -10.0,
                "independent_study_share_mean": float(independent),
                "independent_study_share_standard_deviation": 3.0,
                "independent_study_share_linear_slope_per_week": -1.0,
                "prompt_frequency_week_01": 2.0,
                "prompt_frequency_week_06": 6.0,
                "prompt_frequency_first_to_last_change": 4.0,
                "prompt_frequency_mean": 4.0,
                "prompt_frequency_standard_deviation": 1.0,
                "prompt_frequency_linear_slope_per_week": 0.8,
                "total_study_hours_mean": 10.0,
                "total_study_hours_standard_deviation": 1.0,
                "ai_study_hours_mean": 2.0,
                "independent_study_hours_mean": 8.0,
                "ai_study_hours_linear_slope_per_week": 0.2,
                "ai_study_share_valid_observation_count": 6,
                "ai_study_share_direction_reversal_count": 0,
                "independent_study_share_direction_reversal_count": 0,
                "ai_study_share_direction_consistency_ratio": 1.0,
                "independent_study_share_direction_consistency_ratio": 1.0,
                "prompt_frequency_direction_reversal_count": 0,
                "prompt_frequency_direction_consistency_ratio": 1.0,
                "substantial_change_interval_count": 0,
                "workload_pressure_week_01": "Low",
                "workload_pressure_week_06": "Moderate",
                "workload_pressure_trend_spearman_rho": 0.5,
                "workload_pressure_category_transition_count": 1,
                "workload_pressure_category_stability_rate": 0.8,
                "perceived_productivity_week_01": "Neutral",
                "perceived_productivity_week_06": "Somewhat productive",
                "perceived_productivity_trend_spearman_rho": 0.5,
                "perceived_productivity_category_transition_count": 1,
                "perceived_productivity_category_stability_rate": 0.8,
                "prompt_detail_week_01": 2,
                "prompt_detail_week_06": 4,
            }
        )
    return pd.DataFrame(rows)


def weekly_fixture(participants):
    rows = []
    for participant in participants:
        for week in range(1, 7):
            rows.append(
                {
                    "participant_reference": participant,
                    "study_week": week,
                    "ai_study_hours": 2.0,
                    "independent_study_hours": 8.0,
                    "ai_sessions": 1,
                    "prompt_count": 4,
                    "learning_activity": "Concept learning",
                    "prompt_purpose": "Concept explanation",
                    "perceived_productivity": "Neutral",
                    "workload_pressure": "Moderate",
                }
            )
    return pd.DataFrame(rows)


def test_feature_inventory_separates_identity_and_clusters_one_participant_vector():
    features = complete_participant_fixture()
    inventory = clustering_experiment.build_feature_inventory(features)
    participants, matrix, metadata = (
        clustering_experiment.prepare_clustering_data(features)
    )

    assert len(participants) == 100
    assert matrix.shape == (100, len(clustering_experiment.CLUSTER_FEATURES))
    assert metadata["included_participants"] == 100
    assert "participant_reference" not in clustering_experiment.CLUSTER_FEATURES

    by_feature = {
        row["Feature"]: row
        for row in inventory.to_dict(orient="records")
    }
    assert by_feature["participant_reference"]["Used in clustering?"] == "No"
    assert by_feature["ai_study_share_mean"]["Used in clustering?"] == "Yes"
    assert by_feature["ai_study_share_mean"]["Source weeks"] == "Weeks 1-6"


def test_complete_case_filter_reports_incomplete_and_feature_quality_exclusions():
    features = complete_participant_fixture(101)
    features.loc[100, "complete_six_week_trajectory"] = False
    features.loc[99, "prompt_frequency_mean"] = np.nan

    participants, matrix, metadata = (
        clustering_experiment.prepare_clustering_data(features)
    )

    assert len(participants) == 99
    assert metadata["excluded_incomplete_trajectories"] == 1
    assert metadata["excluded_feature_quality_participants"] == 1
    assert metadata["included_participants"] == 99
    assert not np.isnan(matrix).any()


def test_no_duplicate_participant_is_used_as_independent_clustering_row():
    features = complete_participant_fixture()
    features = pd.concat(
        [features, features.iloc[[0]].copy()],
        ignore_index=True,
    )

    with_exclusion = features.drop_duplicates(
        subset=["participant_reference"],
        keep="first",
    )
    participants, matrix, metadata = (
        clustering_experiment.prepare_clustering_data(with_exclusion)
    )

    assert len(participants) == 100
    assert matrix.shape[0] == len(participants)


def test_cluster_experiment_runs_all_methods_and_reproducible_report(tmp_path):
    features = complete_participant_fixture()
    weekly = weekly_fixture(features["participant_reference"].tolist())

    report = clustering_experiment.run_clustering_experiment(features, weekly)

    assert report["participant_count_after_filtering"] == 100
    assert report["week_count"] == 6
    assert report["random_seed"] == 42
    assert set(report["algorithms"]) == {
        "K-Means",
        "Hierarchical Clustering",
        "Gaussian Mixture",
    }
    assert report["cluster_counts_evaluated"] == [2, 3, 4, 5]
    assert len(report["evaluation_candidates"]) == 12
    assert all(
        "silhouette_score" in candidate
        and "davies_bouldin_index" in candidate
        and "cluster_sizes" in candidate
        and "cluster_stability" in candidate
        for candidate in report["evaluation_candidates"]
    )
    assert report["student_ui_exposure"] is False
    assert report["recommendations_generated"] is False

    report_again = clustering_experiment.run_clustering_experiment(
        features,
        weekly,
    )
    assert report == report_again


def test_deterministic_patterns_include_evidence_direction_and_limitations():
    features = complete_participant_fixture(10)
    results = discover_deterministic_patterns(features)

    assert len(results) == 10
    first = results[0]
    assert "participant_reference" in first
    assert first["limitations"]
    assert any(
        pattern["pattern"] == "AI-assisted study increasing"
        for pattern in first["patterns"]
    )
    increasing = next(
        pattern
        for pattern in first["patterns"]
        if pattern["pattern"] == "AI-assisted study increasing"
    )
    assert increasing["direction_of_change"] == "increasing AI-assisted behaviour"
    assert increasing["weeks_considered"] == [1, 6]
    assert any(
        evidence["indicator"] == "Independent Study Share"
        for evidence in increasing["evidence"]
    )
    assert increasing["confidence_evidence_level"] in {
        "Low",
        "Moderate",
        "High",
    }
    assert increasing["causal_claim"] is False


def test_write_clustering_report_patches_outputs(monkeypatch, tmp_path):
    features = complete_participant_fixture()
    weekly = weekly_fixture(features["participant_reference"].tolist())
    report_file = tmp_path / "clustering_experiment.json"
    assignment_file = tmp_path / "clustering_assignments.csv"

    monkeypatch.setattr(
        clustering_experiment,
        "CLUSTER_REPORT_FILE",
        report_file,
    )
    monkeypatch.setattr(
        clustering_experiment,
        "CLUSTER_ASSIGNMENT_FILE",
        assignment_file,
    )

    report = clustering_experiment.write_clustering_experiment(
        features,
        weekly,
    )
    saved = json.loads(report_file.read_text(encoding="utf-8"))

    assert saved["dataset_version"]["participant_feature_dataset_sha256"]
    assert saved["dataset_version"]["canonical_weekly_dataset_sha256"]
    assert saved["verdict"]
    assert report["verdict"] == saved["verdict"]


def test_robustness_analysis_reports_feature_contribution_and_sensitivity():
    features = complete_participant_fixture()
    report = clustering_robustness.run_robustness_analysis(features)

    assert report["original_result"]["included_complete_case_count"] == 100
    assert report["original_result"]["feature_count"] == 20
    assert report["original_result"]["K"] == 2
    assert len(report["feature_contributions"]) == 20
    assert all(
        "participant_reference" not in row["Feature"]
        for row in report["feature_contributions"]
    )
    assert report["ai_share_dominance_check"]["excluded_feature_count"] == 12
    assert report["ai_share_dominance_check"]["participant_count"] == 100
    assert set(report["feature_group_sensitivity"]) == {
        "A_AI_independent_study",
        "B_prompt_behaviour",
        "C_study_consistency",
        "D_workload_productivity",
        "E_combined",
    }
    assert set(report["cluster_count_sensitivity"]) == {
        "K-Means",
        "Hierarchical Clustering",
        "Gaussian Mixture",
    }
    assert report["student_ui_exposure"] is False
    assert report["recommendations_generated"] is False
    assert "clustering" in report["research_conclusion"].lower()


def test_robustness_cluster_count_range_and_stability_are_reported():
    features = complete_participant_fixture()
    report = clustering_robustness.run_robustness_analysis(features)

    kmeans_results = report["cluster_count_sensitivity"]["K-Means"]
    assert [row["K"] for row in kmeans_results] == [2, 3, 4, 5]
    assert all(
        "Silhouette" in row
        and "Davies-Bouldin" in row
        and "cluster_sizes" in row
        for row in kmeans_results
    )
    assert report["original_result"]["stability"]["seed_range"] == [42, 61]
    assert (
        "minimum_pairwise_adjusted_rand"
        in report["original_result"]["stability"]
    )


def test_write_robustness_report_patches_outputs(monkeypatch, tmp_path):
    features = complete_participant_fixture()
    report_file = tmp_path / "clustering_robustness.json"
    markdown_file = tmp_path / "clustering_robustness.md"

    monkeypatch.setattr(
        clustering_robustness,
        "ROBUSTNESS_REPORT_FILE",
        report_file,
    )
    monkeypatch.setattr(
        clustering_robustness,
        "ROBUSTNESS_MARKDOWN_FILE",
        markdown_file,
    )

    report = clustering_robustness.write_robustness_analysis(features)

    assert report_file.exists()
    assert markdown_file.exists()
    assert json.loads(report_file.read_text(encoding="utf-8"))[
        "research_conclusion"
    ] == report["research_conclusion"]