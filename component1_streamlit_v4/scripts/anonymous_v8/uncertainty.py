"""Aggregate diagnostics of the frozen V5 held-out score, with no additional model fit."""

import numpy as np
from scipy.stats import rankdata

from ..anonymous_v5.runtime import CUTS
from ..anonymous_v7.evaluation import _weights


def _bands(prediction, fold):
    """Relative score bands within each test fold. Equal scores always stay together."""
    band = np.empty(len(prediction), dtype=int)
    for k in np.unique(fold):
        mask = fold == k
        mid = rankdata(prediction[mask], method="average") - .5
        band[mask] = np.floor(5 * mid / mask.sum()).astype(int)
    return band


def _entropy(labels):
    p = np.bincount(labels) / len(labels)
    p = p[p > 0]
    return float(-p @ np.log2(p))


def _within_share(score, band, weights):
    """Weighted within-band sum of squares / total sum of squares."""
    indicators = np.eye(5)[band]
    count = weights @ indicators
    sums = weights @ (indicators * score[:, None])
    squared = weights @ (score ** 2)
    within = squared - np.divide(sums**2, count, out=np.zeros_like(sums), where=count > 0).sum(1)
    total = squared - (weights @ score) ** 2 / weights.sum(1)
    if np.any(total <= 0):
        raise ValueError("Reference variance undefined for a resample.")
    return within / total


def summarize(data):
    """The caller must authenticate and align the archived V6 input arrays first."""
    items, score, y, raw, hard, groups, fold = (
        np.asarray(data[key]) for key in ("items", "scores", "y", "raw", "baseline", "groups", "fold")
    )
    n = len(score)
    if (n < 100 or items.shape != (n, 6) or not np.isin(items, range(1, 6)).all()
            or any(v.shape != (n,) for v in (score, y, raw, hard, groups, fold))
            or not np.isfinite(raw).all() or set(fold) != {1, 2, 3, 4, 5}
            or not np.array_equal(items.mean(1), score) or set(y) != {0, 1, 2}
            or not np.array_equal(np.searchsorted(CUTS, score), y)
            or not np.array_equal(np.searchsorted(CUTS, raw), hard)):
        raise ValueError("Require aligned six-item outcomes and frozen five-fold V5 predictions.")
    y = y.astype(int)
    weights = _weights(groups, fold, 5000).astype(float)
    band = _bands(raw, fold)
    share = float(_within_share(score, band, np.ones((1, n)))[0])
    interval = np.percentile(_within_share(score, band, weights), [2.5, 97.5]).tolist()

    # The diagonal and off-diagonal terms of the within-band item covariance
    # sum to 36 times the residual variance of the observed six-item mean.
    residual = np.empty((n, 6))
    bands, entropy = {}, 0.
    for j in np.unique(band):
        mask = band == j
        residual[mask] = items[mask] - items[mask].mean(0)
        entropy += mask.mean() * _entropy(y[mask])
        if mask.sum() >= 20:
            bands[str(j + 1)] = dict(n=int(mask.sum()), mean_score=float(score[mask].mean()),
                                     sd_score=float(score[mask].std()), class_bits=_entropy(y[mask]))
    matrix = residual.T @ residual / (36 * n * score.var())
    if not np.isclose(matrix.sum(), share):
        raise ValueError("Inconsistent variance decomposition.")

    # One rating point on the six-item total equals 1/6 of a mean score unit.
    # Distance is measured on V5 predictions, never used to route or drop cases.
    near = np.min(abs(raw[:, None] - CUTS), axis=1) <= 1 / 6
    errors = {}
    for name, mask in (("all", np.ones(n, bool)), ("near", near), ("far", ~near)):
        if mask.sum() >= 20:
            errors[name] = dict(n=int(mask.sum()), wrong=int((hard[mask] != y[mask]).sum()),
                                mae=float(np.mean(abs(raw[mask] - score[mask]))))
    return dict(
        n=n, bands=bands, within_score_variance_share=share, within_share_95=interval,
        between_score_variance_share=1 - share, within_diagonal_share=float(matrix.trace()),
        within_cross_item_share=float(matrix.sum() - matrix.trace()),
        class_entropy_bits=_entropy(y), conditional_class_entropy_bits=float(entropy),
        predicted_cutoff_errors=errors,
        net_correct_needed_for_90=max(0, (9 * n + 9) // 10 - int((hard == y).sum())),
        interpretation=[
            "Rank quintiles of frozen V5 Ridge predictions within each outer fold. All rows included.",
            "Descriptive plug-in entropy and variance given coarse ranks, not all 20 answers or an accuracy ceiling.",
            "Item covariance includes shared residual variation. No repeat measurement or causal noise estimate.",
            "95% percentile interval from 5000 within-fold group resamples, conditional on fixed scores and bands.",
            "Near means predicted distance to either original cutoff at most 1/6. Groups under 20 not displayed.",
        ],
    )
