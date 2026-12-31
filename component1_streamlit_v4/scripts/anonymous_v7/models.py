"""V7 hypotheses. All learned transforms belong to a single training partition."""
from itertools import combinations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr, stdtr
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.preprocessing import StandardScaler

from ..anonymous_v5.features import FEATURE_NAMES
from ..anonymous_v5.runtime import CUTS

# Packed choices are used ONLY for row replacement in grouped SHAP. They are always
# unpacked before training, so numeric mask magnitude cannot influence a prediction.
QUESTIONS = (*FEATURE_NAMES[:17], "degree_field", "tools_used", "tasks_delegated")
BLOCKS = ((23, 28), (28, 33), (33, 39))
FAMILIES = ("graded", "latent", "experts")


def questions(frame):
    if tuple(frame.columns) != FEATURE_NAMES:
        raise ValueError("Require the ordered V5 browser projection.")
    x = frame.to_numpy(float)
    blocks = [x[:, a:b] for a, b in BLOCKS]
    if (not np.isfinite(x).all() or not all(np.isin(b, [0, 1]).all() for b in blocks)
            or not (blocks[0].sum(axis=1) == 1).all()):
        raise ValueError("Malformed browser projection.")
    return np.column_stack([x[:, :17], *(b @ (2 ** np.arange(b.shape[1])) for b in blocks)])


def design(x):
    if x.ndim != 2 or x.shape[1] != 20 or not np.isfinite(x).all():
        raise ValueError("Exactly 20 validated answers required.")
    fields, tools, tasks = [
        ((x[:, i, None].astype(int) >> np.arange(b - a)) & 1).astype(float)
        for i, (a, b) in enumerate(BLOCKS, 17)
    ]
    # Drop a redundant faculty dummy. No engineered copy of an identical item.
    base = np.column_stack([x[:, :17], fields[:, :-1], tools, tasks])
    z = (x[:, :17] - 1) / 4
    verify = z[:, 7:10].mean(1)
    review = z[:, [6, 10, 11]].mean(1)
    unaided = z[:, 12:14].mean(1)
    trust = z[:, 15:17].mean(1)
    autonomy = np.sqrt(unaided * review)
    dependence = (z[:, 4] + z[:, 5] + 1 - unaided) / 3
    delegation = z[:, 5] * tasks.mean(1)
    gap = trust - verify
    indices = np.column_stack([autonomy, dependence, delegation, gap, review,
                               verify, z[:, 14], z[:, 4], (x[:, 2] - 1) / 3])
    products = np.column_stack([indices[:, i] * indices[:, j]
                                for i, j in combinations(range(indices.shape[1]), 2)])
    nonlinear = np.column_stack([autonomy, delegation, np.maximum(gap, 0), products])
    # Continuous gates: greater dependence relative to self-review or greater trust
    # relative to verification. No cutoffs applied to observations.
    gates = np.column_stack([dependence - autonomy, gap])
    return base, nonlinear, gates


class View:
    """Optional sparse interaction screen learned only on the current fit rows."""

    def fit(self, x, score, interactions):
        base, terms, gates = design(x)
        self.main = StandardScaler().fit(base)
        self.gates = StandardScaler().fit(gates)
        self.products = StandardScaler().fit(terms)
        self.selected = np.array([], dtype=int)
        if interactions:
            residual = score - Ridge(alpha=64).fit(self.main.transform(base), score).predict(
                self.main.transform(base))
            weights = ElasticNet(alpha=.026, l1_ratio=.7, max_iter=5000).fit(
                self.products.transform(terms), residual).coef_
            order = np.argsort(-np.abs(weights), kind="stable")[:6]
            self.selected = order[np.abs(weights[order]) > 1e-8]
        return self

    def transform(self, x):
        main, terms, gates = design(x)
        extras = self.products.transform(terms)[:, self.selected]
        return np.column_stack([self.main.transform(main), extras]), self.gates.transform(gates)


def events(items):
    """24 auxiliary training targets, never appended to predictors."""
    return (items[:, :, None] > np.arange(1, 5)).astype(float)


def total_distribution(exceedance, coupling):
    """Mixture of independent and shared-uniform ordinal draws. Sum range 6..30."""
    n = len(exceedance)
    if (exceedance.shape != (n, 6, 4) or not 0 <= coupling <= 1
            or not np.isfinite(exceedance).all() or (np.diff(exceedance, axis=2) > 1e-10).any()
            or exceedance.min() < 0 or exceedance.max() > 1):
        raise ValueError("Invalid cumulative probabilities.")
    mass = -np.diff(exceedance, axis=2, prepend=1., append=0.)
    independent = np.ones((n, 1))
    for item in range(6):
        nxt = np.zeros((n, independent.shape[1] + 4))
        for level in range(5):
            nxt[:, level:level + independent.shape[1]] += independent * mass[:, item, level, None]
        independent = nxt
    # Under one common uniform, the number of surpassed thresholds has spacings
    # of the descending 24 exceedance probabilities as its probability masses.
    shared = -np.diff(np.sort(exceedance.reshape(n, 24))[:, ::-1], axis=1, prepend=1., append=0.)
    return (1 - coupling) * independent + coupling * shared


def _graded_fit(x, items, penalty):
    """Penalized composite ordinal logit, partially pooled slopes across items."""
    e = events(items)
    offsets = logit((e.sum(0) + .5) / (len(x) + 1))
    design_matrix = np.column_stack([np.ones(len(x)), x])

    def objective(vector):
        b = vector.reshape(-1, 6)
        eta = (design_matrix @ b)[:, :, None] + offsets
        cost = (np.logaddexp(0, eta) - e * eta).sum() / 4
        grad = design_matrix.T @ (expit(eta) - e).mean(2)
        slopes = b[1:]
        deviations = slopes - slopes.mean(1, keepdims=True)
        cost += .5 * penalty * ((slopes ** 2).sum() + 4 * (deviations ** 2).sum())
        grad[1:] += penalty * (slopes + 4 * deviations)
        return cost, grad.ravel()

    result = minimize(objective, np.zeros(design_matrix.shape[1] * 6),
                      method="L-BFGS-B", jac=True, options={"maxiter": 200, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError("Ordinal item optimizer did not converge.")
    return offsets, result.x.reshape(-1, 6)


def _prob(cdf):
    return np.diff(cdf, axis=1, prepend=0., append=1.)


class Predictor:
    """Predict the unaltered mean score and three class probabilities."""

    def __init__(self, family, params):
        if family not in FAMILIES:
            raise ValueError("Unsupported family.")
        self.family, self.params = family, params

    def fit(self, inputs, items):
        if items.shape != (len(inputs), 6) or not np.isin(items, np.arange(1, 6)).all():
            raise ValueError("Six observed integer ratings are required.")
        y = items.mean(1)
        p = self.params
        self.view = View().fit(inputs, y, p["screen"])
        x, gates = self.view.transform(inputs)
        if self.family == "graded":
            self.offsets, self.beta = _graded_fit(x, items, p["penalty"])
        elif self.family == "latent":
            # Supervised latent scores from cumulative events. Conjugate predictive
            # Student-t is conditional on this fitted projection, not a full posterior.
            self.projection = PLSRegression(n_components=p["dimensions"], scale=False, max_iter=5000)
            self.projection.fit(x, events(items).reshape(len(x), 24))
            if max(self.projection.n_iter_) >= self.projection.max_iter:
                raise RuntimeError("Latent projection failed to converge.")
            z = self._latent(x)
            precision = np.diag([0.] + [p["penalty"]] * p["dimensions"])
            self.cov = np.linalg.inv(z.T @ z + precision)
            self.beta = self.cov @ z.T @ y
            self.df = len(y) - 1
            self.scale2 = max(float(y @ (y - z @ self.beta)) / self.df, 1e-8)
        else:
            # A shared slope plus two oppositely signed local deviations in a
            # continuous mixture. Penalize deviations more strongly than shared terms.
            a = self._experts(x, gates)
            self.reg = Ridge(alpha=p["penalty"]).fit(a, y)
            error = y - self.reg.predict(a)
            self.sd = max(float(np.sqrt(np.mean(error ** 2))), .05)
        return self

    def _latent(self, x):
        return np.column_stack([np.ones(len(x)), self.projection.transform(x)])

    def _experts(self, x, gates):
        side = np.tanh(gates[:, self.params["gate"]] * .85)
        return np.column_stack([x, side, x * side[:, None] * .5])

    def predict(self, inputs):
        x, gates = self.view.transform(inputs)
        if self.family == "graded":
            eta = np.column_stack([np.ones(len(x)), x]) @ self.beta
            dist = total_distribution(expit(eta[:, :, None] + self.offsets), self.params["coupling"])
            support = np.arange(6, 31) / 6
            mu = dist @ support
            prob = dist @ np.eye(3)[np.searchsorted(CUTS, support)]
        elif self.family == "latent":
            z = self._latent(x)
            mu = z @ self.beta
            sd = np.sqrt(self.scale2 * (1 + np.sum(z * (z @ self.cov), axis=1)))
            prob = _prob(stdtr(self.df, (CUTS - mu[:, None]) / sd[:, None]))
        else:
            mu = self.reg.predict(self._experts(x, gates))
            prob = _prob(ndtr((CUTS - mu[:, None]) / self.sd))
        return np.clip(mu, 1., 5.), prob
