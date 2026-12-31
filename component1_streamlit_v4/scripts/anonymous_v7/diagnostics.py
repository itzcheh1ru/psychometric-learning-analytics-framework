"""Aggregate exploratory probes on already verified V6 arrays. No intake or artifact I/O."""

from itertools import combinations

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from component1_streamlit_v4.scripts.anonymous_v5.features import FEATURE_NAMES
from component1_streamlit_v4.scripts.anonymous_v5.runtime import CLASSES, CUTS
from component1_streamlit_v4.scripts.final_training_intake import SECTION_E_ITEMS


def _design(x):
    # 17 ordinal answers, four faculty contrasts and all 11 checkbox indicators.
    # Drop the reference faculty, duplicate counts, averages and product terms.
    main = x[:, [*range(17), *range(23, 27), *range(28, 39)]]
    factual, review, unaided = x[:, 41:44].T - .5
    direct, delegate, trust = (x[:, [4, 5, 39]].T - 3) / 4
    extra = np.column_stack([
        trust * factual, delegate * unaided, direct * review, direct * factual,
        delegate * (x[:, 2] - 2.5) / 3, trust**2, factual**2, unaided**2, review**2,
    ])
    return main, extra


def _scale(x, train, test):
    scaler = StandardScaler().fit(x[train])
    return scaler.transform(x[train]), scaler.transform(x[test])


def _probe(x, items, train, test):
    """Fixed shrinkage, no tuning. Each item is a separate response, never a predictor."""
    main, extra = _design(x)
    a, b = _scale(main, train, test)
    # Remove predictable main effects from products using only this training partition.
    design = np.column_stack([np.ones(len(a)), a])
    coef = np.linalg.lstsq(design, extra[train], rcond=None)[0]
    residual = extra - coef[0]
    residual[train] -= a @ coef[1:]
    residual[test] -= b @ coef[1:]
    c, d = _scale(residual, train, test)
    fit = Ridge(alpha=.2 * len(a)).fit(a, items[train])
    increment = Ridge(alpha=.2 * len(a)).fit(c, items[train] - fit.predict(a))
    linear = fit.predict(b)
    return linear, linear + increment.predict(d)


def _neighbours(x, y, train, test, k=15):
    """Class agreement among k nearest training neighbours, averaging ties at k."""
    a, b = _scale(x, train, test)
    distance = cdist(b, a)
    if len(a) < k:
        raise ValueError("Too few training submissions for neighbourhood diagnostic.")
    edge = np.partition(distance, k - 1, axis=1)[:, k - 1, None]
    before, ties = distance < edge, distance == edge
    fraction = (k - before.sum(axis=1)) / ties.sum(axis=1)
    weight = before + fraction[:, None] * ties
    return weight @ np.eye(3)[y[train]] / k


def _split_half(items):
    # Fix the first item on the left to count each complementary split just once.
    correlations, gaps = [], []
    for pair in combinations(range(1, 6), 2):
        left = items[:, [0, *pair]].mean(axis=1)
        right = 2 * items.mean(axis=1) - left
        gaps.append(float(np.mean(abs(left - right))))
        if np.ptp(left) and np.ptp(right):
            correlations.append(float(np.corrcoef(left, right)[0, 1]))
    return {"defined_correlations": len(correlations),
            "pearson_min_median_max": np.percentile(correlations, [0, 50, 100]).tolist()
            if correlations else None, "mean_absolute_half_gap": float(np.mean(gaps))}


def _errors(mask, y, hard, error):
    if mask.sum() < 20:
        return {"suppressed": True}
    return {"n": int(mask.sum()), "accuracy": float(np.mean(hard[mask] == y[mask])),
            "mean_signed_error": float(error[mask].mean()),
            "mae": float(np.mean(abs(error[mask]))),
            "error_p10_p50_p90": np.percentile(error[mask], [10, 50, 90]).tolist()}


def diagnose(data):
    """Require the caller's approved, aligned V6 input. Return aggregate statistics only."""
    x, items, y, groups, fold, cohort, raw = (
        np.asarray(data[key]) for key in ("X", "items", "y", "groups", "fold", "cohort", "raw")
    )
    n = len(y)
    if (tuple(data["names"]) != FEATURE_NAMES or x.shape != (n, len(FEATURE_NAMES))
            or items.shape != (n, 6) or not np.isfinite(x).all()
            or not np.isin(items, range(1, 6)).all() or not np.isfinite(raw).all()
            or any(v.shape != (n,) for v in (y, groups, fold, cohort, raw))
            or not np.issubdtype(y.dtype, np.integer) or set(y) != {0, 1, 2}
            or set(fold) != {1, 2, 3, 4, 5} or set(cohort) != {0, 1, 2}):
        raise ValueError("Expected the verified 49-feature browser schema and five aligned folds.")
    score = items.mean(axis=1)
    hard = np.searchsorted(CUTS, raw)
    if (not np.array_equal(y, np.searchsorted(CUTS, score))
            or not np.array_equal(score, data["scores"]) or not np.array_equal(hard, data["baseline"])):
        raise ValueError("Misaligned reference outcomes or archived predictions.")
    main, _ = _design(x)
    null, linear, joint = (np.empty((n, 6)) for _ in range(3))
    mixing = {key: np.empty((n, 3)) for key in ("prior", "reduced_32", "full_49")}
    for k in range(1, 6):
        train, test = fold != k, fold == k
        if np.intersect1d(groups[train], groups[test]).size:
            raise ValueError("A submission group spans folds.")
        null[test] = items[train].mean(axis=0)
        linear[test], joint[test] = _probe(x, items, train, test)
        mixing["prior"][test] = np.bincount(y[train], minlength=3) / train.sum()
        for key, view in (("reduced_32", main), ("full_49", x)):
            mixing[key][test] = _neighbours(view, y, train, test)

    probes = {}
    for j, key in enumerate(SECTION_E_ITEMS):
        reference = np.square(items[:, j] - null[:, j]).sum()
        probes[key] = {name: float(1 - np.square(items[:, j] - estimate[:, j]).sum() / reference)
                       if reference else None for name, estimate in (("linear", linear), ("joint", joint))}
    transfer = {}
    for name, test in (("pattern", cohort == 1), ("outside_pattern", cohort != 1)):
        if min(test.sum(), (~test).sum()) < 20 or np.intersect1d(groups[test], groups[~test]).size:
            raise ValueError("Transfer probes require separate collection groups.")
        held, _ = _probe(x, items, ~test, test)
        transfer[name] = {"n_test": int(test.sum()),
                          "transfer_mae": float(np.mean(abs(held.mean(axis=1) - score[test]))),
                          "pooled_cv_mae": float(np.mean(abs(linear[test].mean(axis=1) - score[test])))}
    strata = {"academic_year_1_2": x[:, 1] <= 2, "academic_year_3_plus": x[:, 1] > 2,
              "usage_1_2": x[:, 2] <= 2, "usage_3_4": x[:, 2] > 2,
              **{name: y == i for i, name in enumerate(CLASSES)}}
    return {
        "n": n, "item_skill_vs_training_mean": probes,
        "score_mae": {name: float(np.mean(abs(pred.mean(axis=1) - score)))
                      for name, pred in (("linear", linear), ("joint", joint))},
        "mean_neighbour_distribution_by_true_class": {
            key: [prob[y == i].mean(axis=0).tolist() for i in range(3)]
            for key, prob in mixing.items()},
        "split_half": _split_half(items), "collection_transfer": transfer,
        "v5_held_errors": {key: _errors(mask, y, hard, raw - score) for key, mask in strata.items()},
        "interpretation": [
            "Five held folds. Skill = 1 - squared error / squared error of training means.",
            "Joint adds residualized interactions and quadratic effects to 32 main effects.",
            "Neighbour rows and columns are Low, Medium, High. k=15. No fitted ceiling.",
            "Split halves measure same-session consistency only. No change to target labels.",
            "Transfer uses the opposite collection subset. Training size and case mix differ.",
            "V5 errors are prediction minus reference under pooled training, not external validation.",
        ],
    }
