"""Bounded selection using only the outer-training partition and its grouped OOF rows."""
from itertools import product

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import softmax

from ..anonymous_v5.runtime import CUTS
from .models import FAMILIES, Predictor

POLICIES = ("score", "modal", "ordinal")
SEARCH = {
    "graded": ([16, 5, 48, 128], "coupling", [.20, .0, .50]),
    "latent": ([32, 4, 96, 192], "dimensions", [3, 1, 6]),
    "experts": ([96, 32, 192, 384], "gate", [0, 1]),
}


def temperature(p, t):
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all() or t <= 0
            or np.min(p) < -1e-10 or not np.allclose(p.sum(1), 1., rtol=0, atol=1e-8)):
        raise ValueError("Invalid class probabilities.")
    return softmax(np.log(np.clip(p, 1e-10, 1.)) / t, axis=1)


def decision(mu, prob, policy):
    if not np.isfinite(mu).all():
        raise ValueError("Missing score.")
    if policy == "score":
        return np.searchsorted(CUTS, mu)
    if policy == "modal":
        return np.argmax(prob, axis=1)
    if policy == "ordinal":
        # Wrong by two risk levels costs 1.5 times an adjacent error.
        return np.argmin(prob @ np.array([[0, 1, 1.5], [1, 0, 1], [1.5, 1, 0]]), axis=1)
    raise ValueError("Unknown decision rule.")


def _loss(prob, y):
    return float(-np.log(np.maximum(prob[np.arange(len(y)), y], 1e-10)).mean())


def _rank(y, hard, p, splits):
    f1 = []
    for _, val in splits:
        cm = np.bincount(3 * y[val] + hard[val], minlength=9).reshape(3, 3)
        f1.append(np.mean(2 * cm.diagonal() / np.maximum(cm.sum(0) + cm.sum(1), 1)))
    return (float(np.mean(f1)), float((hard == y).mean()), -_loss(p, y))


def _configure(mu, raw, y, splits):
    # Only inner OOF predictions. T=1 is preferred unless likelihood supports a shift.
    fit = minimize_scalar(lambda t: _loss(temperature(raw, t), y) + .02 * np.log(t) ** 2,
                          bounds=(.6, 2.), method="bounded")
    if not fit.success:
        raise RuntimeError("Temperature search failed.")
    p = temperature(raw, fit.x)
    ranks = {rule: _rank(y, decision(mu, p, rule), p, splits) for rule in POLICIES}
    best = max(ranks, key=ranks.get)
    return dict(temperature=float(fit.x), policy=best, rank=ranks[best]), p


def _tune(rt, family, x, items, y, splits):
    penalties, name, options = SEARCH[family]
    pool = [dict(penalty=l2, screen=screen, **{name: option})
            for l2, screen, option in product(penalties, (False, True), options)]
    vectors = np.array([[np.log2(p["penalty"]), float(p["screen"]), p[name]] for p in pool])
    vectors = (vectors - vectors.min(0)) / np.ptp(vectors, axis=0)
    used, values, trials = [], [], []
    best, stale = None, 0
    for step in range(7):
        if step < 2:
            j = (0, len(pool) - 1)[step]
        else:
            j = rt.search.optimization.expected_improvement(vectors, used, values)
        if j in used:
            raise ValueError("Repeated proposal.")
        mu, raw = np.full(len(x), np.nan), np.full((len(x), 3), np.nan)
        for a, b in splits:
            model = Predictor(family, pool[j]).fit(x[a], items[a])
            mu[b], raw[b] = model.predict(x[b])
        config, prob = _configure(mu, raw, y, splits)
        config["params"] = pool[j]
        trials.append(config)
        value = config["rank"][0]
        stale = 0 if not values or value >= max(values) + .002 else stale + 1
        used.append(j)
        values.append(value)
        if best is None or config["rank"] > best[0]["rank"]:
            best = (config, mu, prob)
        if len(used) >= 4 and stale >= 3:
            break
    return best, trials


def _mix_weights(prob, y):
    start = np.full(len(prob), 1 / len(prob))

    def cost(w):
        return _loss(np.einsum("k,kij->ij", w, prob), y) + .04 * np.sum((w - start) ** 2)

    result = minimize(cost, start, method="SLSQP", bounds=[(0., 1.)] * len(start),
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1})
    if not result.success:
        raise RuntimeError("Convex blend did not converge.")
    return result.x / result.x.sum()


def select(rt, x, items, groups, splits):
    """There is no outer-validation argument. Inner scores tune, never estimate performance."""
    y = np.searchsorted(CUTS, items.mean(1))
    positions = np.arange(len(y))
    if not np.array_equal(np.sort(np.concatenate([b for _, b in splits])), positions):
        raise ValueError("Each training observation needs one inner OOF prediction.")
    for a, b in splits:
        if (not np.array_equal(np.sort(np.r_[a, b]), positions)
                or np.intersect1d(groups[a], groups[b]).size):
            raise ValueError("Invalid grouped partition.")
    configs, logs, scores, probs = {}, {}, [], []
    for family in FAMILIES:
        (configs[family], mu, p), logs[family] = _tune(rt, family, x, items, y, splits)
        scores.append(mu)
        probs.append(p)
    weights = _mix_weights(np.array(probs), y)
    blend, _ = _configure(weights @ np.array(scores), np.einsum("k,kij->ij", weights, probs),
                          y, splits)
    blend["weights"] = weights.tolist()
    configs["blend"] = blend
    return {"families": configs, "selected": max(configs, key=lambda k: configs[k]["rank"]),
            "search": logs}


class Fitted:
    def __init__(self, selection, x, items):
        self.configs = selection["families"]
        self.selected = selection["selected"]
        self.models = {k: Predictor(k, self.configs[k]["params"]).fit(x, items) for k in FAMILIES}

    def predict(self, x, key=None):
        key = key or self.selected
        config = self.configs[key]
        if key == "blend":
            results = [self.predict(x, k) for k in FAMILIES]
            w = np.array(config["weights"])
            mu = w @ np.array([r[:, 4] for r in results])
            raw = np.einsum("k,kij->ij", w, [r[:, 1:4] for r in results])
        else:
            mu, raw = self.models[key].predict(x)
        p = temperature(raw, config["temperature"])
        return np.column_stack([decision(mu, p, config["policy"]), p, mu])
