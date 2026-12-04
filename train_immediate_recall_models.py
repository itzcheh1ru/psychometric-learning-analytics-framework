from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from app.services.retention.model_engine import DecisionTreeNode, RandomForestRegressorModel


PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_PATH = PROJECT_ROOT / "data" / "demo" / "immediate_recall_training_simulation_only.csv"

FEATURES = {
    "brain_only": [
        "bo_learning_time_sec",
        "bo_confidence",
        "bo_mental_effort",
        "bo_word_count",
        "bo_lexical_diversity_ttr",
    ],
    "genai_assisted": [
        "ga_learning_time_sec",
        "ga_prompt_count",
        "ga_confidence",
        "ga_ai_usefulness",
        "ga_mental_effort",
        "ga_explanation_ease",
        "ga_word_count",
        "ga_lexical_diversity_ttr",
        "cognitive_ownership_score",
        "explanation_autonomy_score",
        "perceived_ai_dependency_score",
    ],
}

TARGETS = {
    "brain_only": "brain_immediate_score",
    "genai_assisted": "genai_immediate_score",
}


def build_tree(
    x: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    depth: int,
    max_depth: int,
    min_samples_leaf: int,
) -> DecisionTreeNode:
    if depth >= max_depth or len(y) < min_samples_leaf * 2:
        return DecisionTreeNode(value=float(np.mean(y)))

    candidate_count = max(1, int(np.sqrt(x.shape[1])))
    candidate_features = rng.choice(x.shape[1], size=candidate_count, replace=False)
    best_feature = None
    best_threshold = None
    best_loss = float("inf")

    for feature in candidate_features:
        thresholds = np.unique(x[:, feature])
        if len(thresholds) > 20:
            thresholds = np.quantile(thresholds, np.linspace(0.1, 0.9, 20))
        for threshold in thresholds:
            left_mask = x[:, feature] <= threshold
            right_mask = ~left_mask
            if np.sum(left_mask) < min_samples_leaf or np.sum(right_mask) < min_samples_leaf:
                continue
            left_y = y[left_mask]
            right_y = y[right_mask]
            loss = (
                np.sum((left_y - np.mean(left_y)) ** 2)
                + np.sum((right_y - np.mean(right_y)) ** 2)
            )
            if loss < best_loss:
                best_loss = loss
                best_feature = int(feature)
                best_threshold = float(threshold)

    if best_feature is None:
        return DecisionTreeNode(value=float(np.mean(y)))

    left_mask = x[:, best_feature] <= best_threshold
    right_mask = ~left_mask
    return DecisionTreeNode(
        feature=best_feature,
        threshold=best_threshold,
        left=build_tree(
            x[left_mask], y[left_mask], rng, depth + 1, max_depth, min_samples_leaf
        ),
        right=build_tree(
            x[right_mask], y[right_mask], rng, depth + 1, max_depth, min_samples_leaf
        ),
    )


def train_model(frame: pd.DataFrame, condition: str) -> tuple[RandomForestRegressorModel, dict]:
    features = FEATURES[condition]
    target = TARGETS[condition]
    data = frame[features + [target]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(data) < 5:
        raise ValueError(f"Not enough valid rows to train {condition} immediate recall model.")

    rng = np.random.default_rng(42)
    shuffled = rng.permutation(len(data))
    test_size = max(1, int(round(len(data) * 0.2)))
    test_indices = shuffled[:test_size]
    train_indices = shuffled[test_size:]

    x_all = data[features].to_numpy(dtype=float)
    y_all = data[target].to_numpy(dtype=float)
    x_train = x_all[train_indices]
    y_train = y_all[train_indices]
    x_test = x_all[test_indices]
    y_test = y_all[test_indices]

    model = RandomForestRegressorModel(n_estimators=300, max_depth=8)
    model.trees = []
    for _ in range(model.n_estimators):
        bootstrap = rng.integers(0, len(x_train), size=len(x_train))
        model.trees.append(
            build_tree(
                x_train[bootstrap],
                y_train[bootstrap],
                rng,
                depth=0,
                max_depth=model.max_depth,
                min_samples_leaf=2,
            )
        )

    predictions = np.asarray(model.predict(x_test.tolist()), dtype=float)
    errors = y_test - predictions
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    ss_res = float(np.sum(errors ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_test)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    metrics = {
        "model": f"{condition}_immediate_recall_regressor",
        "target": target,
        "data_source": "simulation_only_formula_generated_targets_not_participant_data",
        "sample_size": int(len(data)),
        "test_sample_size": int(len(y_test)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }
    return model, metrics


def main() -> None:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    MODELS_DIR.mkdir(exist_ok=True)
    frame = pd.read_csv(DATASET_PATH)
    metrics = {}
    for condition in ("brain_only", "genai_assisted"):
        missing = [
            column
            for column in FEATURES[condition] + [TARGETS[condition]]
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(f"Missing columns for {condition}: {missing}")

        model, condition_metrics = train_model(frame, condition)
        model_path = MODELS_DIR / f"{condition}_immediate_recall_model.pkl"
        with model_path.open("wb") as model_file:
            pickle.dump(model, model_file)
        metrics[condition] = condition_metrics
        print(f"{condition.replace('_', ' ').title()}: {condition_metrics}")
        print(f"Saved model: {model_path}")

    with (MODELS_DIR / "immediate_recall_model_metrics.json").open(
        "w", encoding="utf-8"
    ) as metrics_file:
        json.dump(metrics, metrics_file, indent=2)
    with (MODELS_DIR / "immediate_recall_feature_sets.json").open(
        "w", encoding="utf-8"
    ) as features_file:
        json.dump({"features": FEATURES, "targets": TARGETS}, features_file, indent=2)

    print(f"Metrics saved: {MODELS_DIR / 'immediate_recall_model_metrics.json'}")


if __name__ == "__main__":
    main()
