"""Research-only clustering experiment for participant-level six-week profiles."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parents[4]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "component3"

PARTICIPANT_FEATURE_FILE = (
    PROCESSED_DIR / "component3_participant_longitudinal_features.csv"
)
WEEKLY_CLEAN_FILE = PROCESSED_DIR / "component3_weekly_clean.csv"
CLUSTER_REPORT_FILE = REPORT_DIR / "clustering_experiment.json"
CLUSTER_ASSIGNMENT_FILE = REPORT_DIR / "clustering_assignments.csv"

RANDOM_SEED = 42
CLUSTER_COUNTS = tuple(range(2, 6))

CLUSTER_FEATURES = (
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
    "prompt_frequency_week_01",
    "prompt_frequency_week_06",
    "prompt_frequency_first_to_last_change",
    "prompt_frequency_mean",
    "prompt_frequency_standard_deviation",
    "prompt_frequency_linear_slope_per_week",
    "total_study_hours_mean",
    "total_study_hours_standard_deviation",
)

FEATURE_DESCRIPTIONS = {
    "ai_study_share_week_01": "AI-assisted share of recorded study hours in Week 1",
    "ai_study_share_week_06": "AI-assisted share of recorded study hours in Week 6",
    "ai_study_share_first_to_last_change": "Week 6 minus Week 1 AI study share",
    "ai_study_share_mean": "Participant mean AI study share",
    "ai_study_share_standard_deviation": "Participant variability of AI study share",
    "ai_study_share_linear_slope_per_week": "Descriptive AI study-share slope per week",
    "independent_study_share_week_01": "Independent share of recorded study hours in Week 1",
    "independent_study_share_week_06": "Independent share of recorded study hours in Week 6",
    "independent_study_share_first_to_last_change": "Week 6 minus Week 1 independent share",
    "independent_study_share_mean": "Participant mean independent study share",
    "independent_study_share_standard_deviation": "Participant variability of independent share",
    "independent_study_share_linear_slope_per_week": "Descriptive independent share slope per week",
    "prompt_frequency_week_01": "Reported academic prompt count in Week 1",
    "prompt_frequency_week_06": "Reported academic prompt count in Week 6",
    "prompt_frequency_first_to_last_change": "Week 6 minus Week 1 prompt count",
    "prompt_frequency_mean": "Participant mean prompt count",
    "prompt_frequency_standard_deviation": "Participant variability of prompt count",
    "prompt_frequency_linear_slope_per_week": "Descriptive prompt-count slope per week",
    "total_study_hours_mean": "Participant mean total recorded study hours",
    "total_study_hours_standard_deviation": "Participant variability of total recorded study hours",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_feature_inventory(
    participant_features: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for feature in participant_features.columns:
        if feature == "participant_reference":
            rows.append(
                {
                    "Feature": "participant_reference",
                    "Meaning": "Research code only",
                    "Source weeks": "Weeks 1-6",
                    "Data type": "identifier",
                    "Used in clustering?": "No",
                    "Reason": "Identifier excluded to prevent participant identity being modeled.",
                }
            )
        elif feature in CLUSTER_FEATURES:
            rows.append(
                {
                    "Feature": feature,
                    "Meaning": FEATURE_DESCRIPTIONS[feature],
                    "Source weeks": "Weeks 1-6",
                    "Data type": "numeric",
                    "Used in clustering?": "Yes",
                    "Reason": "Observed or derived participant longitudinal behaviour.",
                }
            )
        elif pd.api.types.is_numeric_dtype(participant_features[feature]):
            rows.append(
                {
                    "Feature": feature,
                    "Meaning": "Participant longitudinal summary",
                    "Source weeks": "Weeks 1-6",
                    "Data type": "numeric",
                    "Used in clustering?": "No",
                    "Reason": "Not in the pre-specified primary clustering feature vector.",
                }
            )
        else:
            rows.append(
                {
                    "Feature": feature,
                    "Meaning": "Participant-level category or coverage field",
                    "Source weeks": "Weeks 1-6",
                    "Data type": "categorical/text",
                    "Used in clustering?": "No",
                    "Reason": "Identifier, coverage, or categorical profile information is not numeric ML input.",
                }
            )
    return pd.DataFrame(rows)


def prepare_clustering_data(
    participant_features: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    required = {"participant_reference", "complete_six_week_trajectory"}
    missing = required - set(participant_features.columns)
    if missing:
        raise ValueError(
            f"Participant-level clustering data lacks columns: {sorted(missing)}"
        )
    complete = participant_features.loc[
        participant_features["complete_six_week_trajectory"].fillna(False).astype(bool)
    ].copy()
    missing_features = [
        feature for feature in CLUSTER_FEATURES if feature not in complete
    ]
    if missing_features:
        raise ValueError(
            f"Participant-level clustering data lacks features: {missing_features}"
        )

    usable = complete.dropna(subset=list(CLUSTER_FEATURES)).copy()
    matrix = usable[list(CLUSTER_FEATURES)].to_numpy(dtype=float)
    metadata = {
        "complete_trajectory_candidates": int(len(complete)),
        "excluded_incomplete_trajectories": int(
            len(participant_features) - len(complete)
        ),
        "excluded_feature_quality_participants": int(
            len(complete) - len(usable)
        ),
        "included_participants": int(len(usable)),
        "feature_count": int(len(CLUSTER_FEATURES)),
        "feature_names": list(CLUSTER_FEATURES),
        "missing_feature_filter": (
            "Complete-case filtering: participants without a value for any "
            "pre-specified numeric clustering feature were excluded."
        ),
    }
    return usable, matrix, metadata


def _fit_algorithm(
    algorithm: str,
    matrix: np.ndarray,
    cluster_count: int,
    seed: int,
) -> tuple[np.ndarray, object]:
    if algorithm == "K-Means":
        model = KMeans(
            n_clusters=cluster_count,
            n_init=50,
            max_iter=300,
            random_state=seed,
        )
        labels = model.fit_predict(matrix)
        return labels, model
    if algorithm == "Hierarchical Clustering":
        model = AgglomerativeClustering(
            n_clusters=cluster_count,
            linkage="ward",
        )
        labels = model.fit_predict(matrix)
        return labels, model
    if algorithm == "Gaussian Mixture":
        model = GaussianMixture(
            n_components=cluster_count,
            covariance_type="full",
            n_init=10,
            reg_covar=1e-6,
            random_state=seed,
        )
        labels = model.fit_predict(matrix)
        return labels, model
    raise ValueError(f"Unsupported clustering algorithm: {algorithm}")


def _cluster_stability(
    algorithm: str,
    matrix: np.ndarray,
    cluster_count: int,
) -> dict:
    if algorithm == "Hierarchical Clustering":
        rng = np.random.default_rng(RANDOM_SEED)
        reference, _ = _fit_algorithm(
            algorithm,
            matrix,
            cluster_count,
            RANDOM_SEED,
        )
        scores = []
        for _ in range(20):
            indices = rng.choice(
                len(matrix),
                size=len(matrix),
                replace=True,
            )
            unique_indices = np.unique(indices)
            if len(unique_indices) < cluster_count:
                continue
            subset = matrix[unique_indices]
            fitted, _ = _fit_algorithm(
                algorithm,
                subset,
                cluster_count,
                RANDOM_SEED,
            )
            scores.append(
                adjusted_rand_score(
                    reference[unique_indices],
                    fitted,
                )
            )
        return {
            "method": "20 bootstrap resamples, adjusted Rand index",
            "mean_adjusted_rand": (
                float(np.mean(scores)) if scores else None
            ),
            "minimum_adjusted_rand": (
                float(np.min(scores)) if scores else None
            ),
        }

    labels_by_seed = []
    for seed in range(RANDOM_SEED, RANDOM_SEED + 20):
        labels, _ = _fit_algorithm(
            algorithm,
            matrix,
            cluster_count,
            seed,
        )
        labels_by_seed.append(labels)
    pair_scores = [
        adjusted_rand_score(labels_by_seed[left], labels_by_seed[right])
        for left in range(len(labels_by_seed))
        for right in range(left + 1, len(labels_by_seed))
    ]
    return {
        "method": "20 fit seeds, pairwise adjusted Rand index",
        "mean_adjusted_rand": (
            float(np.mean(pair_scores)) if pair_scores else None
        ),
        "minimum_adjusted_rand": (
            float(np.min(pair_scores)) if pair_scores else None
        ),
    }


def _cluster_profile(
    cluster_id: int,
    labels: np.ndarray,
    participants: pd.DataFrame,
    weekly: pd.DataFrame,
) -> dict:
    indices = np.flatnonzero(labels == cluster_id)
    selected = participants.iloc[indices]
    participant_codes = set(selected["participant_reference"].astype(str))
    weekly_selected = weekly.loc[
        weekly["participant_reference"].astype(str).isin(participant_codes)
    ].copy()

    def mean(field: str) -> float | None:
        values = pd.to_numeric(selected[field], errors="coerce")
        return float(values.mean()) if values.notna().any() else None

    def top_categories(field: str, limit: int = 4) -> list:
        if field not in weekly_selected:
            return []
        exploded = weekly_selected[field].dropna().astype(str)
        exploded = exploded.str.split(";").explode().str.strip()
        counts = exploded.value_counts()
        if counts.empty:
            return []
        return [
            {"category": str(category), "frequency": int(count)}
            for category, count in counts.head(limit).items()
        ]

    workload_values = pd.to_numeric(
        weekly_selected["workload_pressure"].map(
            {"Low": 1, "Moderate": 2, "High": 3}
        ),
        errors="coerce",
    )
    productivity_values = pd.to_numeric(
        weekly_selected["perceived_productivity"].map(
            {
                "Very unproductive": 1,
                "Somewhat unproductive": 2,
                "Neutral": 3,
                "Somewhat productive": 4,
                "Very productive": 5,
            }
        ),
        errors="coerce",
    )
    return {
        "cluster": int(cluster_id),
        "cluster_size": int(len(indices)),
        "percentage_of_included_participants": (
            round(len(indices) / len(participants) * 100, 2)
            if len(participants)
            else None
        ),
        "mean_AI_study_share": mean("ai_study_share_mean"),
        "mean_independent_study_share": mean(
            "independent_study_share_mean"
        ),
        "mean_prompt_frequency": mean("prompt_frequency_mean"),
        "study_time_behavior": {
            "mean_total_study_hours": mean("total_study_hours_mean"),
            "mean_AI_study_hours": mean("ai_study_hours_mean"),
            "mean_independent_study_hours": mean(
                "independent_study_hours_mean"
            ),
        },
        "productivity": {
            "mean_ordinal_1_to_5": (
                float(productivity_values.mean())
                if productivity_values.notna().any()
                else None
            ),
            "category_distribution": (
                weekly_selected["perceived_productivity"]
                .value_counts(dropna=True)
                .to_dict()
                if "perceived_productivity" in weekly_selected
                else {}
            ),
        },
        "workload": {
            "mean_ordinal_1_to_3": (
                float(workload_values.mean())
                if workload_values.notna().any()
                else None
            ),
            "category_distribution": (
                weekly_selected["workload_pressure"]
                .value_counts(dropna=True)
                .to_dict()
                if "workload_pressure" in weekly_selected
                else {}
            ),
        },
        "major_learning_activities": top_categories(
            "learning_activity",
        ),
        "major_prompt_purposes": top_categories(
            "prompt_purpose",
        ),
    }


def _feature_sensitivity(
    matrix: np.ndarray,
    reference_labels: np.ndarray,
    cluster_count: int,
) -> dict:
    groups = {
        "AI and independent share": [
            index for index, feature in enumerate(CLUSTER_FEATURES)
            if "study_share" in feature
        ],
        "Prompt frequency": [
            index for index, feature in enumerate(CLUSTER_FEATURES)
            if "prompt_frequency" in feature
        ],
        "Total study time": [
            index for index, feature in enumerate(CLUSTER_FEATURES)
            if "total_study_hours" in feature
        ],
    }
    sensitivity = {}
    for group_name, indices in groups.items():
        retained = [
            index
            for index in range(len(CLUSTER_FEATURES))
            if index not in set(indices)
        ]
        if not retained:
            continue
        retained_matrix = StandardScaler().fit_transform(matrix[:, retained])
        labels, _ = _fit_algorithm(
            "K-Means",
            retained_matrix,
            cluster_count,
            RANDOM_SEED,
        )
        sensitivity[group_name] = {
            "drop_feature_group": True,
            "adjusted_rand_vs_reference": float(
                adjusted_rand_score(reference_labels, labels)
            ),
        }
    return sensitivity


def run_clustering_experiment(
    participant_features: pd.DataFrame | None = None,
    weekly_clean: pd.DataFrame | None = None,
) -> dict:
    if participant_features is None:
        participant_features = pd.read_csv(PARTICIPANT_FEATURE_FILE)
    if weekly_clean is None:
        weekly_clean = pd.read_csv(WEEKLY_CLEAN_FILE)

    participants, matrix, metadata = prepare_clustering_data(
        participant_features
    )
    scaled = StandardScaler().fit_transform(matrix)
    inventory = build_feature_inventory(participant_features)
    candidate_results = []

    for algorithm in (
        "K-Means",
        "Hierarchical Clustering",
        "Gaussian Mixture",
    ):
        for cluster_count in CLUSTER_COUNTS:
            labels, _ = _fit_algorithm(
                algorithm,
                scaled,
                cluster_count,
                RANDOM_SEED,
            )
            unique_labels = np.unique(labels)
            if len(unique_labels) < 2 or len(unique_labels) != cluster_count:
                continue
            sizes = pd.Series(labels).value_counts()
            stability = _cluster_stability(
                algorithm,
                scaled,
                cluster_count,
            )
            candidate_results.append(
                {
                    "algorithm": algorithm,
                    "cluster_count": cluster_count,
                    "hyperparameters": (
                        {
                            "n_clusters": cluster_count,
                            "n_init": 50,
                            "max_iter": 300,
                            "random_state": RANDOM_SEED,
                        }
                        if algorithm == "K-Means"
                        else (
                            {
                                "n_clusters": cluster_count,
                                "linkage": "ward",
                            }
                            if algorithm == "Hierarchical Clustering"
                            else {
                                "n_components": cluster_count,
                                "covariance_type": "full",
                                "n_init": 10,
                                "reg_covar": 1e-6,
                                "random_state": RANDOM_SEED,
                            }
                        )
                    ),
                    "silhouette_score": float(
                        silhouette_score(scaled, labels)
                    ),
                    "davies_bouldin_index": float(
                        davies_bouldin_score(scaled, labels)
                    ),
                    "cluster_sizes": {
                        str(int(cluster)): int(size)
                        for cluster, size in sizes.items()
                    },
                    "minimum_cluster_percentage": float(
                        sizes.min() / len(labels) * 100
                    ),
                    "cluster_stability": stability,
                }
            )

    stable_candidates = [
        candidate
        for candidate in candidate_results
        if candidate["silhouette_score"] >= 0.20
        and candidate["minimum_cluster_percentage"] >= 10
        and candidate["cluster_stability"]["mean_adjusted_rand"] is not None
        and candidate["cluster_stability"]["mean_adjusted_rand"] >= 0.75
        and candidate["davies_bouldin_index"]
        == candidate["davies_bouldin_index"]
    ]
    selected = (
        sorted(
            stable_candidates,
            key=lambda candidate: (
                -candidate["silhouette_score"],
                candidate["davies_bouldin_index"],
                -candidate["cluster_stability"]["mean_adjusted_rand"],
            ),
        )[0]
        if stable_candidates
        else None
    )

    if selected is None:
        assignments = None
        cluster_profiles = []
        selected_profile = None
        verdict = "No sufficiently stable behavioural grouping was identified."
    else:
        labels, model = _fit_algorithm(
            selected["algorithm"],
            scaled,
            selected["cluster_count"],
            RANDOM_SEED,
        )
        cluster_profiles = [
            _cluster_profile(
                cluster_id,
                labels,
                participants,
                weekly_clean,
            )
            for cluster_id in sorted(np.unique(labels))
        ]
        sensitivity_matrix = scaled
        sensitivity = _feature_sensitivity(
            sensitivity_matrix,
            labels,
            selected["cluster_count"],
        )
        for profile in cluster_profiles:
            profile["feature_sensitivity"] = sensitivity
        selected_profile = {
            "algorithm": selected["algorithm"],
            "cluster_count": selected["cluster_count"],
            "silhouette_score": selected["silhouette_score"],
            "davies_bouldin_index": selected["davies_bouldin_index"],
            "cluster_stability": selected["cluster_stability"],
        }
        assignments = pd.DataFrame(
            {
                "participant_reference": participants[
                    "participant_reference"
                ].astype(str),
                "cluster": labels,
                "research_status": "exploratory - research team approval required",
            }
        )
        verdict = (
            "A candidate grouping met the pre-specified stability and "
            "sufficiency thresholds. Cluster meanings require research-team "
            "interpretation before any student-facing use."
        )

    dataset_hash = (
        sha256_file(WEEKLY_CLEAN_FILE)
        if WEEKLY_CLEAN_FILE.exists()
        else hashlib.sha256(
            weekly_clean.to_csv(index=False).encode("utf-8")
        ).hexdigest()
    )
    participant_hash = (
        sha256_file(PARTICIPANT_FEATURE_FILE)
        if PARTICIPANT_FEATURE_FILE.exists()
        else hashlib.sha256(
            participant_features.to_csv(index=False).encode("utf-8")
        ).hexdigest()
    )

    report = {
        "experiment_status": "research_only",
        "student_ui_exposure": False,
        "recommendations_generated": False,
        "dataset_version": {
            "canonical_weekly_dataset_sha256": dataset_hash,
            "participant_feature_dataset_sha256": participant_hash,
        },
        "primary_dataset": "participant-level six-week feature dataset",
        "excluded_dataset_units": [
            "605 raw/weekly student-week rows",
            "503 adjacent-week transition rows",
        ],
        "participant_count": int(len(participant_features)),
        "participant_count_after_filtering": int(len(participants)),
        "week_count": 6,
        "feature_set": list(CLUSTER_FEATURES),
        "feature_inventory": inventory.to_dict(orient="records"),
        "participant_filtering": metadata,
        "preprocessing": {
            "scale": "StandardScaler (z-score)",
            "missingness": (
                "complete-case filtering on the 20 pre-specified numeric "
                "features; no values were imputed"
            ),
            "identifier_columns": "excluded",
            "future_information": (
                "none; complete six-week profiles are used only for this "
                "retrospective experiment"
            ),
        },
        "random_seed": RANDOM_SEED,
        "algorithms": [
            "K-Means",
            "Hierarchical Clustering",
            "Gaussian Mixture",
        ],
        "cluster_counts_evaluated": list(CLUSTER_COUNTS),
        "evaluation_candidates": candidate_results,
        "selected_solution": selected_profile,
        "cluster_profiles": cluster_profiles,
        "verdict": verdict,
        "interpretation": (
            "Any cluster descriptions are observed longitudinal feature "
            "characteristics, not diagnoses or judgements."
        ),
        "limitations": [
            "The complete six-week window is short.",
            "Self-reported weekly measures may contain recall and reporting error.",
            "Selected features contain correlated AI and independent shares.",
            "Silhouette, stability, and cluster size do not prove construct validity.",
            "No causal interpretation is supported.",
            "No exploratory cluster labels are exposed to students.",
        ],
    }
    return report


def write_clustering_experiment(
    participant_features: pd.DataFrame | None = None,
    weekly_clean: pd.DataFrame | None = None,
) -> dict:
    report = run_clustering_experiment(
        participant_features,
        weekly_clean,
    )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CLUSTER_REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    if "selected_solution" in report and report["selected_solution"] is not None:
        selected = report["selected_solution"]
        if participant_features is None:
            participant_features = pd.read_csv(PARTICIPANT_FEATURE_FILE)
        participants, matrix, _ = prepare_clustering_data(
            participant_features
        )
        scaled = StandardScaler().fit_transform(matrix)
        labels, _ = _fit_algorithm(
            selected["algorithm"],
            scaled,
            selected["cluster_count"],
            RANDOM_SEED,
        )
        pd.DataFrame(
            {
                "participant_reference": participants[
                    "participant_reference"
                ].astype(str),
                "cluster": labels,
                "research_status": "exploratory - research team approval required",
            }
        ).to_csv(CLUSTER_ASSIGNMENT_FILE, index=False)
    else:
        if CLUSTER_ASSIGNMENT_FILE.exists():
            CLUSTER_ASSIGNMENT_FILE.unlink()
    return report