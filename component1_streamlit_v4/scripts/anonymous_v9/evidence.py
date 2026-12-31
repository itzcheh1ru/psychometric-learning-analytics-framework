"""Aggregate evidence on the existing reference scale and frozen V5 predictions."""
import numpy as np

from ..anonymous_v5.runtime import SEED
from . import ordinal, sensitivity

SCOPE_NAMES = {"all": "all", "earlier": "earlier", "pattern": "disputed_pattern",
               "outside": "sensitivity_outside_pattern"}


def reference_scope(items, archived, seed):
    """Use the raw observed-item alpha for SEM, never the latent correlation estimate."""
    a = ordinal.ratings(items)
    raw = archived["cronbach_alpha"]
    total = a.sum(1)
    if (archived["item_order"] != [f"Q{i}" for i in range(10, 16)]
            or not total.var() or not np.isclose(raw, 1.2 * (1 - a.var(0).sum() / total.var()),
                                                 rtol=0, atol=1e-10)
            or not np.allclose(np.corrcoef(a.T), archived["inter_item_pearson"], rtol=0, atol=1e-10)):
        raise ValueError("The archived raw reliability is for a different scope or item order.")
    factor = ordinal.factor_summary(a, permutations=999, seed=seed)
    # Each submission is a separate analysis group in this authenticated archive.
    rng = np.random.default_rng(seed + 10000)
    w = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=3000).astype(float)
    def variance(matrix):
        return (w @ (matrix ** 2) - (w @ matrix) ** 2 / len(a)) / (len(a) - 1)
    total_var = variance(total)
    alpha = 1.2 * (1 - variance(a).sum(1) / total_var)
    if not np.isfinite(alpha).all() or (alpha > 1).any():
        raise ValueError("Invalid bootstrap reliability.")
    sem = np.sqrt(total_var * (1 - alpha)) / 6
    return dict(archived_raw=archived, ordinal=factor, permutation_seed=seed,
                sem_interval95=np.percentile(sem, [2.5, 97.5]), sem_draws=len(w), sem_seed=seed + 10000,
                sensitivity=sensitivity.investigate(a, factor, raw))


def _centered_corr(x, y, cohort, weights):
    """Weighted correlations after subtracting group means separately in every draw."""
    vx = np.zeros((len(weights), x.shape[1]))
    vy = np.zeros((len(weights), y.shape[1]))
    cross = np.zeros((len(weights), x.shape[1], y.shape[1]))
    for level in np.unique(cohort):
        ix = cohort == level
        u, v, w = x[ix], y[ix], weights[:, ix]
        n = w.sum(1, keepdims=True)
        if (n == 0).any():
            raise ValueError("Missing collection stratum.")
        sx, sy = w @ u, w @ v
        vx += w @ (u**2) - sx**2 / n
        vy += w @ (v**2) - sy**2 / n
        cross += np.einsum("bn,ni,nj->bij", w, u, v, optimize=True) - (
            sx[:, :, None] * sy[:, None, :] / n[:, :, None])
    if (vx <= 0).any() or (vy <= 0).any():
        raise ValueError("Constant quantity in response-style diagnostic.")
    return cross / np.sqrt(vx[:, :, None] * vy[:, None, :])


def style_evidence(data, draws=3000):
    """Descriptive residual check. No calibration, routing, variable selection or fitting."""
    fields = [f"Q{i}_" for i in (*range(2, 10), 30, 33)]
    names = tuple(data["names"])
    cols = [next(j for j, name in enumerate(names) if name.startswith(prefix)) for prefix in fields]
    x = data["X"][:, cols]
    style = np.column_stack([(x == 3).mean(1), ((x == 1) | (x == 5)).mean(1),
                             (np.diff(x[:, :8], axis=1) == 0).mean(1)])
    residual = data["scores"] - data["raw"]
    targets = np.column_stack([residual, np.abs(residual), data["baseline"] != data["y"]])
    groups = data["cohort"]
    if len(np.unique(data["groups"])) != len(x):
        raise ValueError("Submission-level bootstrap requires the original singleton groups.")
    rng = np.random.default_rng(SEED + 902)
    weights = np.zeros((draws + 1, len(x)))
    weights[0] = 1
    for level in np.unique(groups):
        mask = groups == level
        n = mask.sum()
        weights[1:, mask] = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    r = _centered_corr(style, targets, groups, weights)
    radius = float(np.percentile(np.max(np.abs(r[1:] - r[0]), axis=(1, 2)), 95))
    return dict(styles=["midpoint", "endpoint", "adjacent_equal"],
                errors=["reference_minus_prediction", "absolute_error", "classification_error"],
                correlations=r[0], simultaneous_radius_95=radius, draws=draws, seed=SEED + 902,
                bands_excluding_zero=int((np.abs(r[0]) > radius).sum()),
                method="Within-collection Pearson correlations with frozen V5 held errors. "
                       "Max-deviation bootstrap over nine associations, resampling within collection. "
                       "Conditional on held predictions. Descriptive only.")


def baseline(data, archive):
    """Verify aggregate counts against the archived out-of-fold predictions."""
    y, hard = data["y"], data["baseline"]
    table = np.bincount(3 * y + hard, minlength=9).reshape(3, 3)
    report = archive["cohort"]["all"]
    boundary = archive["boundary"]["one_point_can_change_class"]
    if (not np.array_equal(table, report["confusion_matrix"])
            or boundary["errors_near"] + boundary["errors_far"] != int((hard != y).sum())):
        raise ValueError("Changed frozen V5 comparison.")
    diag = table.diagonal()
    obs, pred = table.sum(1), table.sum(0)
    return dict(n=len(y), coverage=1., accuracy=float(diag.sum() / len(y)),
                macro_precision=float(np.mean(diag / pred)), macro_recall=float(np.mean(diag / obs)),
                macro_f1=float(np.mean(2 * diag / (obs + pred))), per_class_recall=diag / obs,
                confusion=table, errors_at_changeable_totals=boundary["errors_near"],
                errors_elsewhere=boundary["errors_far"],
                net_additional_correct_for_90=int(np.ceil(.90 * len(y)) - diag.sum()),
                scope="Selected V5 Ridge family, archived held predictions. Exploratory internal evaluation.")
