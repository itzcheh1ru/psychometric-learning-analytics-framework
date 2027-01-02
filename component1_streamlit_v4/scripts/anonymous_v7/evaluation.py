"""Paired, conditional uncertainty on the fixed submission groups, without refitting."""
import numpy as np
from sklearn.metrics import (confusion_matrix, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)

from ..anonymous_v5.runtime import SEED

METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1",
           "low_recall", "medium_recall", "high_recall")


def _statistics(counts):
    counts = np.asarray(counts).reshape(-1, 3, 3)
    correct = counts.diagonal(axis1=-2, axis2=-1)
    actual, predicted = counts.sum(-1), counts.sum(-2)
    accuracy = correct.sum(-1) / actual.sum(-1)
    precision = correct / np.maximum(1, predicted)
    recall = correct / np.maximum(1, actual)
    f1 = 2 * correct / np.maximum(1, actual + predicted)
    return np.column_stack([accuracy, precision.mean(-1), recall.mean(-1), f1.mean(-1), recall])


def _weights(groups, folds, draws):
    generator = np.random.default_rng(SEED + 700)
    weights = np.zeros((draws, len(groups)), dtype=int)
    for k in np.unique(folds):
        mask = folds == k
        ids, inv = np.unique(groups[mask], return_inverse=True)
        if np.intersect1d(ids, groups[~mask]).size:
            raise ValueError("A group crosses outer folds.")
        weights[:, mask] = generator.multinomial(len(ids), np.ones(len(ids)) / len(ids),
                                                  size=draws)[:, inv]
    return weights


def _intervals(array):
    return dict(zip(METRICS, np.percentile(array, [2.5, 97.5], axis=0).T.tolist()))


def compare(y, groups, folds, predictions, draws=5000,
            references=("v5_ridge", "v5_selection", "v6_selection")):
    weights = _weights(groups, folds, draws)
    results, boot = {}, {}
    for family, data in predictions.items():
        if (data.shape[0] != len(y) or data.shape[1] < 4 or not np.isfinite(data[:, :4]).all()
                or not np.isin(data[:, 0], [0, 1, 2]).all()):
            raise ValueError("Incomplete evaluation coverage.")
        hard, prob = data[:, 0].astype(int), data[:, 1:4]
        if (prob < 0).any() or not np.allclose(prob.sum(1), 1., atol=1e-8, rtol=0):
            raise ValueError("Invalid probability distribution.")
        counts = confusion_matrix(y, hard, labels=[0, 1, 2])
        rows = np.eye(9)[3 * y + hard]
        boot[family] = _statistics((weights.astype(float) @ rows).reshape(-1, 3, 3))
        precision, recall, f1, support = precision_recall_fscore_support(
            y, hard, labels=[0, 1, 2], zero_division=0)
        per_fold = [_statistics(confusion_matrix(y[folds == k], hard[folds == k],
                                                 labels=[0, 1, 2]))[0, 3] for k in np.unique(folds)]
        # Probability calibration uses the most probable class, separately from
        # classification by score thresholds or expected ordinal cost.
        bins = np.minimum((prob.max(1) * 10).astype(int), 9)
        hit = (y == prob.argmax(1)).astype(float)
        ece = sum(abs((hit - prob.max(1))[bins == b].sum()) for b in range(10)) / len(y)
        results[family] = dict(
            zip(METRICS, _statistics(counts)[0].tolist()),
            n=len(y), coverage=len(hard) / len(y), confusion_matrix=counts.tolist(),
            per_class=dict(precision=precision.tolist(), recall=recall.tolist(),
                           f1=f1.tolist(), support=support.tolist()),
            auc_ovr=float(roc_auc_score(y, prob, multi_class="ovr", average="macro")),
            mcc=float(matthews_corrcoef(y, hard)), log_loss=float(log_loss(y, prob)),
            brier=float(np.mean(np.sum((prob - np.eye(3)[y]) ** 2, axis=1))),
            top_class_ece=float(ece), outer_f1=np.asarray(per_fold).tolist(),
            interval95=_intervals(boot[family]))
    for family, row in results.items():
        row["paired95"] = {k: _intervals(boot[family] - boot[k]) for k in references}
    return results


def replacement_checks(results, challenger, reference):
    """Apply the same V6 replacement rule to paired comparisons."""
    candidate, ref = results[challenger], results[reference]
    return {
        "gain_2pp": candidate["macro_f1"] - ref["macro_f1"] >= .02,
        "paired_lower_positive": candidate["paired95"][reference]["macro_f1"][0] > 0,
        "accuracy_no_lower": candidate["accuracy"] >= ref["accuracy"],
        "class_guard": all(candidate[k] >= ref[k] - .05 for k in METRICS[-3:]),
    }


def retention(results):
    """An internal win never approves deployment."""
    checks = replacement_checks(results, "v7_selection", "v5_ridge")
    return dict(checks=checks, retain_v7=all(checks.values()), deployment_approved=False)
