"""Fit only on browser-derived columns. Never construct a V4 projection."""
from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline

from .features import FEATURE_NAMES, build_features
from .optional import make_optional
from .runtime import BLEND, CLASSES, CORE, CUTS, HEADS, MEMBERS, SEED

MODEL = {"ridge": "Ridge", "elastic_net": "ElasticNet", "cumulative": "CumulativeLogistic",
         "pca_logistic": "Logistic"}
REGRESSION = ("ridge", "elastic_net")


class ProbabilityPipeline(Pipeline):
    """Preserve the strict Phase 7 probability contract for float32 classifiers."""

    def predict_proba(self, X, **params):
        probabilities = np.asarray(super().predict_proba(X, **params), dtype=np.float64)
        if (not np.array_equal(self.classes_, [0, 1, 2])
                or probabilities.shape != (len(X), 3)
                or not np.isfinite(probabilities).all()
                or (probabilities < 0).any() or (probabilities > 1).any()
                or not np.allclose(probabilities.sum(axis=1), 1, atol=5e-7, rtol=0)):
            raise ValueError("Invalid three-class probabilities or class order.")
        return probabilities / probabilities.sum(axis=1, keepdims=True)


def schedule(rt, labels, groups, seed, maximum=5):
    """Use the largest supported count up to the prespecified limit. No seed search."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    if (labels.ndim != 1 or groups.shape != labels.shape or set(labels) != {0, 1, 2}
            or len(np.unique(groups)) < 2):
        raise ValueError("Need all three classes and separate validation groups.")
    limit = min(maximum, *(len(set(groups[labels == k])) for k in range(3)))
    if limit < 2:
        raise ValueError("Each risk class must occur in at least two distinct groups.")
    if rt.archive_replay:
        # The saved V6–V9 arrays require the original positions, including their imbalance.
        count = len(rt.search.models.base.group_splits(labels, groups, limit, seed))
        return rt.search._schedule(labels, groups, count, seed)

    # sklearn 1.7.1 shuffles class histograms independently of the group index
    # in StratifiedGroupKFold. Randomize group codes instead, before counting.
    unique, inverse = np.unique(groups, return_inverse=True)
    codes = np.random.default_rng(seed).permutation(len(unique))[inverse]
    for count in range(limit, 1, -1):
        if len(unique) == len(groups):
            splitter = StratifiedKFold(count, shuffle=True, random_state=seed)
            pairs = list(splitter.split(labels, labels))
        else:
            splitter = StratifiedGroupKFold(count, shuffle=False)
            pairs = list(splitter.split(labels, labels, codes))
        if not all(set(labels[a]) == set(labels[b]) == {0, 1, 2} for a, b in pairs):
            continue
        if (not np.array_equal(np.sort(np.concatenate([b for _, b in pairs])), np.arange(len(labels)))
                or any(np.intersect1d(groups[a], groups[b]).size for a, b in pairs)):
            raise ValueError("Invalid grouped validation coverage.")
        return pairs
    raise ValueError("Insufficient class support for grouped cross-validation.")


@dataclass
class Blend:
    members: list
    weights: np.ndarray

    def predict_proba(self, x):
        tensor = np.stack([m.predict_proba(x) for m in self.members], axis=1)
        return np.einsum("nmc,m->nc", tensor, self.weights)


def _base(rt, family, params, x, scores, y):
    if tuple(x.columns) != FEATURE_NAMES[:x.shape[1]] or x.shape[1] not in (41, 44, 49):
        raise ValueError("Unexpected predictor schema.")
    if family in HEADS:
        return rt.hierarchy.Hierarchy(family, **params).fit(x, y)
    if family in CORE:
        models = rt.search.models
        spec = models.model_spec(MODEL[family], "browser_20", params, "anonymous_native",
                                 "pca" if family == "pca_logistic" else "none")
        pipe = models.pipeline("browser_20", spec)
        if pipe.steps[0][0] != "profile":
            raise ValueError("The upstream feature transformer changed.")
        # The first step expects the legacy 68 columns. We already have the exact
        # native matrix. Retain the imputer, scaler, optional PCA and estimator.
        pipe = pipe[1:]
        if family == "pca_logistic":
            k = min(8, len(x) - 1, int((x.nunique() > 1).sum()))
            if not k:
                raise ValueError("No variable predictor for PCA in a training fold.")
            pipe.set_params(reduce__n_components=k)
        return pipe.fit(x, scores if family in REGRESSION else y)
    estimator = make_optional(family, params, SEED, rt.weights, rt.weights_sha256, rt.search.models)
    pipe = ProbabilityPipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", estimator),
    ])
    return pipe.fit(x, y)


def _blend(rt, x, scores, y, groups):
    """Cross-fit fixed classifiers inside this partition, including during inner CV."""
    oof = np.full((len(x), len(MEMBERS), 3), np.nan)
    splits = schedule(rt, y, groups, SEED + 9000, maximum=3)
    fitted = []
    for col, name in enumerate(MEMBERS):
        params = rt.pools[name][0]
        for tr, va in splits:
            classifier = _base(rt, name, params, x.iloc[tr], scores[tr], y[tr])
            oof[va, col] = classifier.predict_proba(x.iloc[va])
        fitted.append(_base(rt, name, params, x, scores, y))
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete blend training probabilities.")
    weights = rt.search.calibration.fit_blend(oof, y, penalty=.1)
    return Blend(fitted, weights)


def fit(rt, family, params, x, scores, y, groups, trial=None):
    """No held data enters this function. A selected trial carries inner OOF values only."""
    model = (_blend(rt, x, scores, y, groups) if family == BLEND
             else _base(rt, family, params, x, scores, y))
    kind = MODEL.get(family, family)
    meta = {"model": kind, "family": family, "parameters": params,
            "scope": "anonymous_submission_internal_cv", "runtime_activation_authorized": False}
    entry = {"estimator": model, "feature_names": list(x.columns), "metadata": meta,
             "spec": {"model": kind, "feature_config": f"anonymous_{x.shape[1]}",
                      "selector": "pca" if family == "pca_logistic" else "none"}}
    if trial is not None:
        order = np.concatenate([r["indices"] for r in trial.evaluated])
        if not np.array_equal(np.sort(order), np.arange(len(x))):
            raise ValueError("Incomplete calibration schedule.")
        def pooled(key):
            return np.concatenate([row[key] for row in trial.evaluated])
    if family in REGRESSION:
        # The inner screening surrogate uses this split's training residuals.
        # All evaluated/refitted candidates instead use grouped held residuals.
        errors = scores - model.predict(x) if trial is None else scores[order] - pooled("score")
        meta["residual_std"] = max(.05, float(np.std(errors, ddof=1)))
        meta["calibration"] = "Gaussian residual"
    elif trial is not None:
        if family in HEADS:
            model.calibrate(pooled("heads"), y[order])
            meta["calibration"] = "conditional head sigmoids"
        else:
            cal = rt.search.calibration.fit_calibrator("Sigmoid", pooled("prob"), y[order])
            entry["packaged_calibration"] = {"method": "Sigmoid", "fitted": cal}
            meta["calibration"] = "class sigmoids, native decision"
    if family == BLEND:
        meta.update(weights=dict(zip(MEMBERS, model.weights.tolist())), penalty=.1)
    if family == "pca_logistic":
        meta["pca_components"] = model.named_steps["reduce"].n_components_
    return entry


def predict_browser(rt, entry, browser):
    """Offline inference only. Preserve the native decision and class order."""
    x = build_features(browser, len(entry["feature_names"]))
    hard, probability, score = rt.package.score_entry(entry, x)
    return np.asarray(CLASSES)[hard], probability, score

