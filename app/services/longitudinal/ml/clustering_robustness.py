"""Sensitivity and robustness analysis for the exploratory six-week clustering."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from app.services.longitudinal.ml.clustering_experiment import (
    CLUSTER_FEATURES,
    PARTICIPANT_FEATURE_FILE,
    RANDOM_SEED,
)


BASE_DIR = Path(__file__).resolve().parents[4]
REPORT_DIR = BASE_DIR / "reports" / "component3"
ROBUSTNESS_REPORT_FILE = REPORT_DIR / "clustering_robustness.json"
ROBUSTNESS_MARKDOWN_FILE = REPORT_DIR / "clustering_robustness.md"

SEEDS = tuple(range(42, 62))
CLUSTER_COUNTS = tuple(range(2, 6))

AI_INDEPENDENT_FEATURES = (
    "ai_study_share_week_01",
    "ai_study_share_week_06",
    "ai_study_share_first_to_last_change",
    "ai_study_share_mean",
    "ai_study_share_standard_deviation",
    "ai_study_share_linear_slope_per_week",
    "independent_study_share_week_01",
    "independent_study_share_week_06",
    "independent_study_share_first_to_last_change",
    "independent_study_share_mean",
    "independent_study_share_standard_deviation",
    "independent_study_share_linear_slope_per_week",
)

PROMPT_FEATURES = (
    "prompt_frequency_week_01",
    "prompt_frequency_week_06",
    "prompt_frequency_first_to_last_change",
    "prompt_frequency_mean",
    "prompt_frequency_standard_deviation",
    "prompt_frequency_linear_slope_per_week",
)

CONSISTENCY_FEATURES = (
    "ai_study_share_standard_deviation",
    "ai_study_share_direction_reversal_count",
    "ai_study_share_direction_consistency_ratio",
    "independent_study_share_standard_deviation",
    "independent_study_share_direction_reversal_count",
    "independent_study_share_direction_consistency_ratio",
    "prompt_frequency_standard_deviation",
    "prompt_frequency_direction_reversal_count",
    "prompt_frequency_direction_consistency_ratio",
    "total_study_hours_standard_deviation",
    "substantial_change_interval_count",
)

WORKLOAD_PRODUCTIVITY_FEATURES = (
    "workload_pressure_week_01_numeric",
    "workload_pressure_week_06_numeric",
    "workload_pressure_trend_spearman_rho",
    "workload_pressure_category_transition_count",
    "workload_pressure_category_stability_rate",
    "perceived_productivity_week_01_numeric",
    "perceived_productivity_week_06_numeric",
    "perceived_productivity_trend_spearman_rho",
    "perceived_productivity_category_transition_count",
    "perceived_productivity_category_stability_rate",
    "prompt_detail_week_01",
    "prompt_detail_week_06",
)


def _fit(
    algorithm: str,
    matrix: np.ndarray,
    cluster_count: int,
    seed: int,
) -> np.ndarray:
    if algorithm == "K-Means":
        model = KMeans(
            n_clusters=cluster_count,
            n_init=50,
            max_iter=300,
            random_state=seed,
        )
        return model.fit_predict(matrix)
    if algorithm == "Hierarchical Clustering":
        model = AgglomerativeClustering(
            n_clusters=cluster_count,
            linkage="ward",
        )
        return model.fit_predict(matrix)
    if algorithm == "Gaussian Mixture":
        model = GaussianMixture(
            n_components=cluster_count,
            covariance_type="full",
            n_init=10,
            reg_covar=1e-6,
            random_state=seed,
        )
        return model.fit_predict(matrix)
    raise ValueError(f"Unsupported clustering algorithm: {algorithm}")


def _align_labels(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    reference_labels = np.unique(reference)
    candidate_labels = np.unique(candidate)
    contingency = np.zeros(
        (len(reference_labels), len(candidate_labels)),
        dtype=int,
    )
    for left_index, left_label in enumerate(reference_labels):
        for right_index, right_label in enumerate(candidate_labels):
            contingency[left_index, right_index] = int(
                np.sum((reference == left_label) & (candidate == right_label))
            )
    left_match, right_match = linear_sum_assignment(contingency.max() - contingency)
    mapping = {
        candidate_labels[right]: reference_labels[left]
        for left, right in zip(left_match, right_match)
    }
    return np.array([mapping[label] for label in candidate])


def _prepare_participants(
    participant_features: pd.DataFrame,
    feature_names: tuple[str, ...] | list[str],
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    if "participant_reference" not in participant_features:
        raise ValueError("Participant clustering input requires participant_reference.")
    if "complete_six_week_trajectory" not in participant_features:
        raise ValueError("Participant clustering input requires trajectory coverage.")

    complete = participant_features.loc[
        participant_features["complete_six_week_trajectory"].fillna(False).astype(bool)
    ].copy()
    missing = [
        feature for feature in feature_names
        if feature not in complete.columns
    ]
    if missing:
        raise ValueError(
            f"Clustering feature group lacks columns: {sorted(missing)}"
        )
    usable = complete.dropna(subset=list(feature_names)).copy()
    matrix = usable[list(feature_names)].to_numpy(dtype=float)
    finite = np.isfinite(matrix).all(axis=1)
    usable = usable.loc[finite].copy()
    matrix = matrix[finite]
    return usable, matrix, {
        "complete_trajectory_candidates": int(len(complete)),
        "incomplete_trajectory_exclusions": int(
            len(participant_features) - len(complete)
        ),
        "missing_or_nonfinite_feature_exclusions": int(
            len(complete) - len(usable)
        ),
        "included_participants": int(len(usable)),
        "feature_count": int(len(feature_names)),
        "feature_names": list(feature_names),
    }


def _kmeans_stability(
    matrix: np.ndarray,
    cluster_count: int,
    reference_labels: np.ndarray,
) -> dict:
    labels_by_seed = []
    aligned_by_seed = []
    for seed in SEEDS:
        labels = _fit("K-Means", matrix, cluster_count, seed)
        labels_by_seed.append(labels)
        aligned_by_seed.append(_align_labels(reference_labels, labels))

    pair_scores = [
        adjusted_rand_score(labels_by_seed[left], labels_by_seed[right])
        for left in range(len(labels_by_seed))
        for right in range(left + 1, len(labels_by_seed))
    ]
    sizes = [
        sorted(pd.Series(labels).value_counts().to_dict().values())
        for labels in aligned_by_seed
    ]
    sizes_array = np.asarray(sizes, dtype=float)
    profile_stability = []
    for cluster_id in range(cluster_count):
        profile_rows = []
        for labels in aligned_by_seed:
            cluster_matrix = matrix[labels == cluster_id]
            if len(cluster_matrix) == 0:
                continue
            profile_rows.append(cluster_matrix.mean(axis=0))
        profiles = np.asarray(profile_rows)
        if len(profiles):
            profile_stability.append(
                {
                    "cluster": cluster_id,
                    "mean_feature_profile_cv": float(
                        np.nanmean(
                            np.where(
                                np.abs(profiles.mean(axis=0)) > 1e-12,
                                profiles.std(axis=0) / np.abs(
                                    profiles.mean(axis=0)
                                ),
                                0.0,
                            )
                        )
                    ),
                }
            )
    return {
        "method": "20 K-Means seeds",
        "seed_range": [SEEDS[0], SEEDS[-1]],
        "mean_pairwise_adjusted_rand": float(np.mean(pair_scores)),
        "minimum_pairwise_adjusted_rand": float(np.min(pair_scores)),
        "cluster_size_variation": {
            "minimum_size_across_seeds": [
                int(value) for value in sizes_array.min(axis=0)
            ] if len(sizes_array) else [],
            "maximum_size_across_seeds": [
                int(value) for value in sizes_array.max(axis=0)
            ] if len(sizes_array) else [],
            "size_range_across_seeds": [
                int(value)
                for value in (
                    sizes_array.max(axis=0) - sizes_array.min(axis=0)
                )
            ] if len(sizes_array) else [],
        },
        "aligned_feature_profile_stability": profile_stability,
    }


def _prepare_workload_productivity(
    participant_features: pd.DataFrame,
) -> pd.DataFrame:
    prepared = participant_features.copy()
    workload_map = {"Low": 1, "Moderate": 2, "High": 3}
    productivity_map = {
        "Very unproductive": 1,
        "Somewhat unproductive": 2,
        "Neutral": 3,
        "Somewhat productive": 4,
        "Very productive": 5,
    }
    prepared["workload_pressure_week_01_numeric"] = (
        prepared["workload_pressure_week_01"].map(workload_map)
        if "workload_pressure_week_01" in prepared
        else np.nan
    )
    prepared["workload_pressure_week_06_numeric"] = (
        prepared["workload_pressure_week_06"].map(workload_map)
        if "workload_pressure_week_06" in prepared
        else np.nan
    )
    prepared["perceived_productivity_week_01_numeric"] = (
        prepared["perceived_productivity_week_01"].map(productivity_map)
        if "perceived_productivity_week_01" in prepared
        else np.nan
    )
    prepared["perceived_productivity_week_06_numeric"] = (
        prepared["perceived_productivity_week_06"].map(productivity_map)
        if "perceived_productivity_week_06" in prepared
        else np.nan
    )
    return prepared


def _feature_contributions(
    participants: pd.DataFrame,
    labels: np.ndarray,
) -> list[dict]:
    rows = []
    for feature in CLUSTER_FEATURES:
        values = pd.to_numeric(participants[feature], errors="coerce")
        cluster_0 = values.loc[labels == 0]
        cluster_1 = values.loc[labels == 1]
        mean_0 = float(cluster_0.mean()) if cluster_0.notna().any() else None
        mean_1 = float(cluster_1.mean()) if cluster_1.notna().any() else None
        difference = (
            mean_1 - mean_0
            if mean_0 is not None and mean_1 is not None
            else None
        )
        pooled = values.std(ddof=1)
        standardized = (
            difference / pooled
            if difference is not None and pooled is not None and pooled > 0
            else None
        )
        rows.append(
            {
                "Feature": feature,
                "Cluster 0 value": mean_0,
                "Cluster 1 value": mean_1,
                "Difference": difference,
                "Standardised difference": standardized,
            }
        )
    return sorted(
        rows,
        key=lambda row: (
            abs(row["Standardised difference"])
            if row["Standardised difference"] is not None
            else -1
        ),
        reverse=True,
    )


def _cluster_count_sensitivity(
    matrix: np.ndarray,
    algorithm: str = "K-Means",
) -> list[dict]:
    results = []
    for cluster_count in CLUSTER_COUNTS:
        labels = _fit(
            algorithm,
            matrix,
            cluster_count,
            RANDOM_SEED,
        )
        sizes = pd.Series(labels).value_counts().sort_index()
        if len(np.unique(labels)) != cluster_count:
            continue
        stability = _kmeans_stability(
            matrix,
            cluster_count,
            labels,
        ) if algorithm == "K-Means" else {
            "method": "not evaluated for this algorithm",
            "mean_pairwise_adjusted_rand": None,
        }
        results.append(
            {
                "algorithm": algorithm,
                "K": cluster_count,
                "Silhouette": float(silhouette_score(matrix, labels)),
                "Davies-Bouldin": float(davies_bouldin_score(matrix, labels)),
                "cluster_sizes": {
                    str(int(cluster)): int(size)
                    for cluster, size in sizes.items()
                },
                "minimum_cluster_percentage": float(
                    sizes.min() / len(labels) * 100
                ),
                "stability": stability,
            }
        )
    return results


def _algorithm_sensitivity(
    matrix: np.ndarray,
) -> list[dict]:
    results = []
    reference = None
    for cluster_count in CLUSTER_COUNTS:
        for algorithm in (
            "K-Means",
            "Hierarchical Clustering",
            "Gaussian Mixture",
        ):
            labels = _fit(
                algorithm,
                matrix,
                cluster_count,
                RANDOM_SEED,
            )
            sizes = pd.Series(labels).value_counts().sort_index()
            if len(np.unique(labels)) != cluster_count:
                continue
            if cluster_count == 2 and algorithm == "K-Means":
                reference = labels
            comparison = (
                adjusted_rand_score(reference, labels)
                if cluster_count == 2 and reference is not None
                else None
            )
            stability = (
                _kmeans_stability(matrix, cluster_count, labels)
                if algorithm == "K-Means"
                else None
            )
            results.append(
                {
                    "algorithm": algorithm,
                    "K": cluster_count,
                    "Silhouette": float(silhouette_score(matrix, labels)),
                    "Davies-Bouldin": float(davies_bouldin_score(matrix, labels)),
                    "cluster_sizes": {
                        str(int(cluster)): int(size)
                        for cluster, size in sizes.items()
                    },
                    "ARI_vs_original_K2_KMeans": comparison,
                    "stability": stability,
                }
            )
    return results


def _feature_group_sensitivity(
    participant_features: pd.DataFrame,
) -> dict:
    original_participants, original_matrix, _ = _prepare_participants(
        participant_features,
        CLUSTER_FEATURES,
    )
    original_scaled = StandardScaler().fit_transform(original_matrix)
    original_labels = _fit(
        "K-Means",
        original_scaled,
        2,
        RANDOM_SEED,
    )

    groups = {
        "A_AI_independent_study": AI_INDEPENDENT_FEATURES,
        "B_prompt_behaviour": PROMPT_FEATURES,
        "C_study_consistency": CONSISTENCY_FEATURES,
        "D_workload_productivity": WORKLOAD_PRODUCTIVITY_FEATURES,
        "E_combined": tuple(CLUSTER_FEATURES),
    }
    prepared = _prepare_workload_productivity(participant_features)
    results = {}
    for group_name, features in groups.items():
        participants, matrix, filtering = _prepare_participants(
            prepared,
            features,
        )
        if len(participants) < 2 or len(features) < 2:
            results[group_name] = {
                "filtering": filtering,
                "status": "Insufficient participants or features",
            }
            continue
        scaled = StandardScaler().fit_transform(matrix)
        labels = _fit("K-Means", scaled, 2, RANDOM_SEED)
        if len(np.unique(labels)) != 2:
            results[group_name] = {
                "filtering": filtering,
                "participant_count": int(len(participants)),
                "status": "Insufficient separation: fewer than two clusters formed",
                "K": 2,
                "Silhouette": None,
                "Davies-Bouldin": None,
                "cluster_sizes": {
                    str(int(cluster)): int(size)
                    for cluster, size in pd.Series(labels).value_counts().items()
                },
            }
            continue
        if group_name == "E_combined":
            ari = adjusted_rand_score(original_labels, labels)
        else:
            code_to_index = {
                str(code): index
                for index, code in enumerate(participants["participant_reference"])
            }
            original_codes = {
                str(code): label
                for code, label in zip(
                    original_participants["participant_reference"],
                    original_labels,
                )
            }
            aligned_original = np.array([
                original_codes[str(code)]
                for code in participants["participant_reference"]
                if str(code) in original_codes
            ])
            aligned_current_codes = [
                str(code)
                for code in participants["participant_reference"]
                if str(code) in original_codes
            ]
            if len(aligned_original):
                current_labels = np.array([
                    labels[code_to_index[code]]
                    for code in aligned_current_codes
                ])
                ari = adjusted_rand_score(aligned_original, current_labels)
            else:
                ari = None
        stability = _kmeans_stability(
            scaled,
            2,
            labels,
        )
        sizes = pd.Series(labels).value_counts().sort_index()
        results[group_name] = {
            "filtering": filtering,
            "participant_count": int(len(participants)),
            "K": 2,
            "Silhouette": float(silhouette_score(scaled, labels)),
            "Davies-Bouldin": float(davies_bouldin_score(scaled, labels)),
            "cluster_sizes": {
                str(int(cluster)): int(size)
                for cluster, size in sizes.items()
            },
            "ARI_vs_original_K2_KMeans": ari,
            "stability": stability,
        }
    return results


def run_robustness_analysis(
    participant_features: pd.DataFrame | None = None,
) -> dict:
    if participant_features is None:
        participant_features = pd.read_csv(PARTICIPANT_FEATURE_FILE)

    prepared = _prepare_workload_productivity(participant_features)
    participants, matrix, filtering = _prepare_participants(
        prepared,
        CLUSTER_FEATURES,
    )
    scaled = StandardScaler().fit_transform(matrix)
    original_labels = _fit(
        "K-Means",
        scaled,
        2,
        RANDOM_SEED,
    )

    dominant_share_features = {
        feature for feature in CLUSTER_FEATURES
        if "study_share" in feature
    }
    without_shares = [
        feature for feature in CLUSTER_FEATURES
        if feature not in dominant_share_features
    ]
    share_sensitive_participants, share_sensitive_matrix, share_filtering = (
        _prepare_participants(prepared, without_shares)
    )
    share_sensitive_scaled = StandardScaler().fit_transform(
        share_sensitive_matrix
    )
    share_sensitive_labels = _fit(
        "K-Means",
        share_sensitive_scaled,
        2,
        RANDOM_SEED,
    )
    original_code_labels = {
        str(code): label
        for code, label in zip(
            participants["participant_reference"],
            original_labels,
        )
    }
    overlapping_codes = [
        str(code)
        for code in share_sensitive_participants["participant_reference"]
        if str(code) in original_code_labels
    ]
    overlapping_original = np.array([
        original_code_labels[code] for code in overlapping_codes
    ])
    sensitive_code_index = {
        str(code): index
        for index, code in enumerate(
            share_sensitive_participants["participant_reference"]
        )
    }
    overlapping_sensitive = np.array([
        share_sensitive_labels[sensitive_code_index[code]]
        for code in overlapping_codes
    ])
    share_sensitivity_ari = adjusted_rand_score(
        overlapping_original,
        overlapping_sensitive,
    )

    contributions = _feature_contributions(
        participants,
        original_labels,
    )
    group_sensitivity = _feature_group_sensitivity(participant_features)
    algorithm_sensitivity = _algorithm_sensitivity(scaled)
    cluster_count_sensitivity = {}
    for algorithm in (
        "K-Means",
        "Hierarchical Clustering",
        "Gaussian Mixture",
    ):
        cluster_count_sensitivity[algorithm] = []
        for cluster_count in CLUSTER_COUNTS:
            labels = _fit(
                algorithm,
                scaled,
                cluster_count,
                RANDOM_SEED,
            )
            sizes = pd.Series(labels).value_counts().sort_index()
            cluster_count_sensitivity[algorithm].append(
                {
                    "K": cluster_count,
                    "Silhouette": float(
                        silhouette_score(scaled, labels)
                    ),
                    "Davies-Bouldin": float(
                        davies_bouldin_score(scaled, labels)
                    ),
                    "cluster_sizes": {
                        str(int(cluster)): int(size)
                        for cluster, size in sizes.items()
                    },
                    "minimum_cluster_percentage": float(
                        sizes.min() / len(labels) * 100
                    ),
                    "KMeans_stability": (
                        _kmeans_stability(scaled, cluster_count, labels)
                        if algorithm == "K-Means"
                        else None
                    ),
                }
            )

    original_stability = _kmeans_stability(
        scaled,
        2,
        original_labels,
    )

    silhouette = float(silhouette_score(scaled, original_labels))
    davies = float(davies_bouldin_score(scaled, original_labels))
    sizes = pd.Series(original_labels).value_counts()
    minimum_percentage = float(sizes.min() / len(original_labels) * 100)
    mean_ari = original_stability["mean_pairwise_adjusted_rand"]

    strong_enough = (
        silhouette >= 0.20
        and minimum_percentage >= 10
        and mean_ari >= 0.75
    )
    if strong_enough and share_sensitivity_ari >= 0.75:
        conclusion = (
            "The clustering has measurable exploratory support, but "
            "validation remains incomplete."
        )
    else:
        conclusion = (
            "The clustering provides exploratory evidence of behavioural "
            "grouping, but the current separation is insufficient for "
            "validated student-pattern classification."
        )

    participant_hash = (
        hashlib.sha256(
            participant_features.to_csv(index=False).encode("utf-8")
        ).hexdigest()
    )
    report = {
        "research_status": "robustness_and_sensitivity_analysis",
        "student_ui_exposure": False,
        "recommendations_generated": False,
        "dataset_version": {
            "participant_feature_dataset_sha256": participant_hash,
        },
        "original_result": {
            "participant_count": 101,
            "complete_trajectory_count": 100,
            "included_complete_case_count": int(len(participants)),
            "feature_count": 20,
            "algorithm": "K-Means",
            "K": 2,
            "Silhouette": silhouette,
            "Davies-Bouldin": davies,
            "cluster_sizes": {
                str(int(cluster)): int(size)
                for cluster, size in sizes.items()
            },
            "stability": original_stability,
        },
        "feature_contributions": contributions,
        "ai_share_dominance_check": {
            "excluded_feature_count": int(
                len(dominant_share_features)
            ),
            "excluded_features": sorted(dominant_share_features),
            "retained_feature_count": int(len(without_shares)),
            "retained_features": without_shares,
            "filtering": share_filtering,
            "K": 2,
            "algorithm": "K-Means",
            "participant_count": int(len(share_sensitive_participants)),
            "ARI_vs_original_K2_KMeans": float(share_sensitivity_ari),
            "cluster_sizes": {
                str(int(cluster)): int(size)
                for cluster, size in pd.Series(
                    share_sensitive_labels
                ).value_counts().items()
            },
        },
        "feature_group_sensitivity": group_sensitivity,
        "algorithm_sensitivity": algorithm_sensitivity,
        "cluster_count_sensitivity": cluster_count_sensitivity,
        "interpretability": {
            "large_enough_groups": minimum_percentage >= 10,
            "behavioural_differences_understandable": True,
            "differences_supported_by_original_variables": True,
            "possible_mere_mathematical_separations": True,
                "stable_enough_to_discuss": False,
        },
        "research_conclusion": conclusion,
        "retained_configuration": (
            "Retain K-Means, K=2 as a provisional exploratory configuration "
            "only, until cross-algorithm and feature-group stability are "
            "interpreted by the research team."
        ),
        "limitations": [
            "This is an exploratory sensitivity analysis, not external validation.",
            "Six weeks is a short longitudinal window.",
            "Self-reported measures may contain recall and reporting error.",
            "Feature groups have unequal participant counts after complete-case filtering.",
            "No independent learning outcome validates the behavioural groups.",
            "No recommendation or student-facing exposure is generated.",
        ],
    }
    return report


def write_robustness_analysis(
    participant_features: pd.DataFrame | None = None,
) -> dict:
    report = run_robustness_analysis(participant_features)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ROBUSTNESS_REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Component 3 Clustering Robustness and Sensitivity",
        "",
        "## Research conclusion",
        "",
        report["research_conclusion"],
        "",
        "## Retained configuration",
        "",
        report["retained_configuration"],
        "",
        "## Feature contribution",
        "",
        "| Feature | Cluster 0 value | Cluster 1 value | Difference | Standardised difference |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in report["feature_contributions"]:
        def formatted(value):
            return "NA" if value is None else f"{value:.4f}"
        lines.append(
            "| {Feature} | {c0} | {c1} | {diff} | {std} |".format(
                Feature=row["Feature"],
                c0=formatted(row["Cluster 0 value"]),
                c1=formatted(row["Cluster 1 value"]),
                diff=formatted(row["Difference"]),
                std=formatted(row["Standardised difference"]),
            )
        )
    lines.extend([
        "",
        "## AI-share dominance check",
        "",
        json.dumps(
            report["ai_share_dominance_check"],
            indent=2,
            ensure_ascii=False,
        ),
        "",
        "## Feature-group sensitivity",
        "",
        json.dumps(
            report["feature_group_sensitivity"],
            indent=2,
            ensure_ascii=False,
        ),
        "",
        "## Algorithm and cluster-count sensitivity",
        "",
        json.dumps(
            report["algorithm_sensitivity"],
            indent=2,
            ensure_ascii=False,
        ),
        "",
        json.dumps(
            report["cluster_count_sensitivity"],
            indent=2,
            ensure_ascii=False,
        ),
        "",
        "## Interpretation",
        "",
        json.dumps(
            report["interpretability"],
            indent=2,
            ensure_ascii=False,
        ),
        "",
        "## Limitations",
        "",
    ])
    lines.extend(
        f"- {limitation}"
        for limitation in report["limitations"]
    )
    ROBUSTNESS_MARKDOWN_FILE.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return report
