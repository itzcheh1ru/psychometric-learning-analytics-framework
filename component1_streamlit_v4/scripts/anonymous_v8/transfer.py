"""Fixed-complexity matched comparison and training-only transfer decision."""
import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..anonymous_v5.models import schedule
from ..anonymous_v5.runtime import CUTS, SEED

ALPHA = 64.
SOFT_WEIGHT = .35
DIRECT = ("browser", "attitudes", "context", "teacher")


def _fit(x, target):
    if not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError("An approved predictor or outcome is missing.")
    return make_pipeline(StandardScaler(), Ridge(alpha=ALPHA)).fit(x, target)


def _validate(groups, splits):
    indices = np.arange(len(groups))
    for train, held in splits:
        if (not np.array_equal(np.sort(np.r_[train, held]), indices)
                or np.intersect1d(groups[train], groups[held]).size):
            raise ValueError("Invalid group partition.")
    if not np.array_equal(np.sort(np.concatenate([held for _, held in splits])), indices):
        raise ValueError("Incomplete cross-fitting coverage.")


def crossfit_teacher(x, score, groups, splits):
    """Each soft training target comes from a teacher that did not see its group."""
    _validate(groups, splits)
    soft = np.full(len(score), np.nan)
    for train, held in splits:
        soft[held] = _fit(x[train], score[train]).predict(x[held])
    return np.clip(soft, 1., 5.)


def _soft_target(score, soft):
    return (1 - SOFT_WEIGHT) * score + SOFT_WEIGHT * soft


def _rmse(actual, estimate):
    return float(np.sqrt(np.mean(np.square(estimate - actual))))


def fit_partition(rt, views, score, groups, splits):
    """Use local row indices exclusively. This function accepts no outer holdout."""
    _validate(groups, splits)
    inner = {k: np.full(len(score), np.nan) for k in (*DIRECT, "distilled")}
    for n, (a, b) in enumerate(splits):
        for key in DIRECT:
            x = views[key]
            inner[key][b] = _fit(x[a], score[a]).predict(x[b])
        # Re-cross-fit within a. Reusing teacher predictions from the entire
        # outer training fold here would leak the inner validation labels.
        local = schedule(rt, np.searchsorted(CUTS, score[a]), groups[a], SEED + 800 + n, maximum=3)
        soft = crossfit_teacher(views["teacher"][a], score[a], groups[a], local)
        student = _fit(views["browser"][a], _soft_target(score[a], soft))
        inner["distilled"][b] = student.predict(views["browser"][b])

    rmse = {k: _rmse(score, mu) for k, mu in inner.items()}
    if not np.isfinite(list(rmse.values())).all():
        raise ValueError("Incomplete inner estimates.")
    # Distillation is a fixed diagnostic. Use it in the conditional policy only
    # when both teacher and student improve training-side cross-fitted errors.
    use = (rmse["teacher"] <= .99 * rmse["browser"]
           and rmse["distilled"] <= .99 * rmse["browser"])
    selected = "distilled" if use else "browser"
    models = {k: _fit(views[k], score) for k in DIRECT}
    soft = np.clip(inner["teacher"], 1., 5.)
    models["distilled"] = _fit(views["browser"], _soft_target(score, soft))
    return models, rmse, selected


def predict(model, x, spread):
    """Only the specified inputs are available to this frozen fold model."""
    mu = model.predict(x)
    cdf = ndtr((CUTS - mu[:, None]) / max(spread, 1e-6))
    prob = np.diff(cdf, axis=1, prepend=0., append=1.)
    return np.column_stack([np.searchsorted(CUTS, mu), prob, mu])


def evaluate_fold(rt, views, data, plan):
    tr, va, splits = plan
    groups = data["groups"]
    if (np.intersect1d(groups[tr], groups[va]).size or
            not np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(groups)))):
        raise ValueError("Invalid held groups.")
    train = {k: x[tr] for k, x in views.items()}
    models, rmse, choice = fit_partition(rt, train, data["scores"][tr], groups[tr], splits)
    held = {}
    for k, model in models.items():
        inputs = views["browser" if k == "distilled" else k][va]
        held[k] = predict(model, inputs, rmse[k])
    return {"held": held, "inner_rmse": rmse, "selected": choice}
