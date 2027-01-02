"""One paired, nested sensitivity test. This module cannot publish a model."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import Ridge
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from ..anonymous_v5.runtime import CUTS, SEED
from ..anonymous_v5.validation import confidence_metrics
from ..anonymous_v7.evaluation import compare, replacement_checks

ARMS = ("ridge", "ordinal_margin")
ALPHAS = (64, 12, 150)
LANDMARKS = 32
MARGIN = (CUTS[1] - CUTS[0]) / 2


def _loss(params, x, score, sign, alpha):
    """One latent score, two fixed boundaries, unpenalized intercept."""
    w = params[:-1]
    z = x @ w + params[-1]
    error = z - score
    hinge = np.maximum(0., MARGIN - sign * (z[:, None] - CUTS))
    dz = error - (hinge * sign).sum(axis=1)
    loss = (error @ error + np.square(hinge).sum() + alpha * (w @ w)) / 2
    return loss, np.r_[x.T @ dz + alpha * w, dz.sum()]


def _predict(family, alpha, train, scores, held):
    scale = StandardScaler().fit(train)
    x, query = scale.transform(train), scale.transform(held)
    if family == "ridge":
        return Ridge(alpha=alpha).fit(x, scores).predict(query)
    if family != "ordinal_margin":
        raise ValueError("Unknown comparison arm.")
    # A fixed, low-rank RBF expansion alongside the original linear terms.
    width = x.shape[1]
    basis = Nystroem(kernel="rbf", gamma=1 / (2 * width),
                     n_components=min(LANDMARKS, len(x)), random_state=SEED).fit(x)

    def expand(a):
        return np.column_stack((a, np.sqrt(width / 2) * basis.transform(a)))

    x = expand(x)
    signs = np.where(scores[:, None] > CUTS, 1., -1.)
    initial = np.r_[np.zeros(x.shape[1]), scores.mean()]
    opt = minimize(_loss, initial, args=(x, scores, signs, alpha), jac=True,
                   method="L-BFGS-B", options={"ftol": 1e-12, "maxiter": 500})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ArithmeticError("Ordinal fit did not converge.")
    return expand(query) @ opt.x[:-1] + opt.x[-1]


def probabilities(raw, spread):
    cdf = ndtr((np.array(CUTS) - raw[:, None]) / spread)
    a, b = cdf.T
    p = np.maximum(np.column_stack((a, b - a, 1 - b)), 1e-8)
    return p / p.sum(axis=1, keepdims=True)


def _trial(family, alpha, x, scores, inner):
    oof = np.full(len(x), np.nan)
    f1, high = [], []
    for train, held in inner:
        if np.isfinite(oof[held]).any() or np.intersect1d(train, held).size:
            raise ValueError("Overlapping inner assessments.")
        oof[held] = _predict(family, alpha, x[train], scores[train], x[held])
        y, pred = (np.searchsorted(CUTS, s[held]) for s in (scores, oof))
        f1.append(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0))
        high.append(np.mean(pred[y == 2] == 2))
    if not np.isfinite(oof).all() or not np.isfinite(high).all():
        raise ValueError("Incomplete inner validation.")
    errors = scores - oof
    rank = (np.mean(f1), np.mean(high), -np.sqrt(np.mean(errors ** 2)))
    return dict(alpha=alpha, rank=rank, spread=max(.05, float(np.std(errors, ddof=1))))


def fit_fold(x, scores, inner, query):
    # Only outer training outcomes are available here. Same budget and tie order.
    rows = {}
    for family in ARMS:
        trials = [_trial(family, a, x, scores, inner) for a in ALPHAS]
        best = max(trials, key=lambda v: v["rank"])
        raw = _predict(family, best["alpha"], x, scores, query)
        hard = np.searchsorted(CUTS, raw)
        prob = probabilities(raw, best["spread"])
        rows[family] = dict(selected=best, predictions=np.column_stack((hard, prob, raw)))
    return rows


def paired(data, plans, cached):
    y, scores, groups = (data[k] for k in ("y", "scores", "groups"))
    x = data["X"][:, :44]
    if x.shape != (len(y), 44) or not np.isfinite(x).all():
        raise ValueError("Expected the complete 44-column projection.")
    pred = {arm: np.full((len(x), 5), np.nan) for arm in ARMS}
    folds = np.zeros(len(y), dtype=int)
    choices = []
    for i, (train, held, inner) in enumerate(plans, 1):
        if (folds[held].any() or np.intersect1d(groups[train], groups[held]).size
                or any(np.intersect1d(groups[train[a]], groups[train[b]]).size for a, b in inner)):
            raise ValueError("Overlapping test rows or groups.")
        folds[held] = i
        rows = cached(i, lambda: fit_fold(x[train], scores[train], inner, x[held]))
        choices.append({arm: rows[arm]["selected"] for arm in ARMS})
        for arm in ARMS:
            pred[arm][held] = rows[arm]["predictions"]
    if not folds.all() or not all(np.isfinite(p).all() for p in pred.values()):
        raise ValueError("Incomplete outer validation.")
    results = compare(y, groups, folds, pred, references=("ridge",))
    for name, p in pred.items():
        if not np.array_equal(p[:, 0], np.searchsorted(CUTS, p[:, 4])):
            raise ValueError("Changed class boundary.")
        results[name].update(confidence_metrics(y, p[:, 0].astype(int), p[:, 1:4]))
        results[name]["rmse"] = np.sqrt(np.mean((p[:, 4] - scores) ** 2))
    ref, alt = (pred[arm][:, 0] == y for arm in ARMS)
    return dict(results=results, choices=choices, corrected=(alt & ~ref).sum(),
                lost=(ref & ~alt).sum(), deployment_approved=False,
                checks=replacement_checks(results, "ordinal_margin", "ridge"))
