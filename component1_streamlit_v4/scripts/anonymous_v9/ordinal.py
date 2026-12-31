"""Two-stage polychoric estimates and a descriptive one-factor model for six ratings."""
from itertools import combinations

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr, ndtri
from scipy.stats import spearmanr

PAIRS = tuple(combinations(range(6), 2))
GRID = np.linspace(-.98, .98, 981)
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def ratings(items):
    a = np.asarray(items)
    if (a.ndim != 2 or a.shape[1] != 6 or len(a) < 30
            or not np.isin(a, np.arange(1, 6)).all()):
        raise ValueError("Six complete five-level ratings required.")
    return a.astype(int)


def thresholds(items):
    """Empirical normal thresholds. Do not impute empty response categories."""
    a = ratings(items)
    counts = np.array([np.bincount(x, minlength=6)[1:] for x in a.T])
    if np.any(counts == 0):
        raise ValueError("Empty ordinal category. Do not silently merge levels.")
    return ndtri(np.cumsum(counts[:, :-1], axis=1) / len(a))


def joint_mass(left, right, rho):
    """Integrate the bivariate normal density in rho from the independent CDF.

    The derivative of the bivariate CDF with respect to rho is its density.
    The same deterministic grid and quadrature serve observed and permuted tables.
    """
    rho = np.atleast_1d(rho)
    if not np.isfinite(rho).all() or np.any(np.abs(rho) >= 1):
        raise ValueError("Invalid correlation.")
    x, y = left[:, None], right[None, :]
    r = rho[:, None, None, None] * ((1 + NODES) / 2)[None, :, None, None]
    v = 1 - r * r
    density = np.exp(-.5 * (x*x - 2*r*x*y + y*y) / v) / (2 * np.pi * np.sqrt(v))
    interior = ndtr(x) * ndtr(y) + rho[:, None, None] * .5 * np.einsum(
        "q,nqij->nij", WEIGHTS, density)
    cdf = np.zeros((len(rho), 6, 6))
    cdf[:, 1:5, 1:5] = interior
    cdf[:, 1:5, 5] = ndtr(left)
    cdf[:, 5, 1:5] = ndtr(right)
    cdf[:, 5, 5] = 1.
    mass = np.diff(np.diff(cdf, axis=1), axis=2)
    if not np.isfinite(mass).all() or mass.min() < -1e-10:
        raise ValueError("Invalid integrated ordinal probabilities.")
    return np.maximum(mass, 0.)


def polychoric(items, permutations=0, seed=0):
    a = ratings(items)
    cuts = thresholds(a)
    rng = np.random.default_rng(seed)
    # Permute each item's assignment across submissions, retaining all marginals.
    samples = np.broadcast_to(a - 1, (permutations + 1, *a.shape)).copy()
    if permutations:
        samples[1:] = rng.permuted(samples[1:], axis=1)
    matrices = np.broadcast_to(np.eye(6), (len(samples), 6, 6)).copy()
    offsets = 25 * np.arange(len(samples))[:, None]
    for i, j in PAIRS:
        cells = samples[:, :, i] * 5 + samples[:, :, j] + offsets
        counts = np.bincount(cells.ravel(), minlength=25 * len(samples)).reshape(-1, 25)
        logp = np.log(np.maximum(joint_mass(cuts[i], cuts[j], GRID), 1e-15)).reshape(len(GRID), 25)
        estimate = GRID[np.argmax(counts @ logp.T, axis=1)]
        if abs(estimate[0]) >= .98:
            raise ValueError("An observed polychoric estimate reached the search boundary.")
        matrices[:, i, j] = matrices[:, j, i] = estimate
    if np.linalg.eigvalsh(matrices[0]).min() <= 0:
        raise ValueError("Observed polychoric matrix is not positive definite.")
    return matrices, cuts


def one_factor(matrix):
    """Unweighted minimum residual fit to off-diagonal correlations, unit factor variance."""
    a, b = np.triu_indices(6, 1)
    estimate = least_squares(lambda l: l[a] * l[b] - matrix[a, b], np.full(6, .65),
                             bounds=(.001, .999), ftol=1e-12, gtol=1e-12)
    if not estimate.success or np.any(estimate.active_mask):
        raise ValueError("Inadmissible one-factor fit.")
    residuals = -estimate.fun
    worst = np.argmax(np.abs(residuals))
    return dict(loadings=estimate.x, residual_rms=float(np.sqrt(np.mean(residuals ** 2))),
                max_absolute_residual=float(np.abs(residuals[worst])),
                largest_pair=[int(a[worst] + 10), int(b[worst] + 10)])


def factor_summary(items, permutations=999, seed=214319):
    if permutations < 19:
        raise ValueError("Need at least 19 permutation draws.")
    a = ratings(items)
    matrices, cuts = polychoric(a, permutations, seed)
    eigen = np.linalg.eigvalsh(matrices)[:, ::-1]
    reference = np.percentile(eigen[1:], 95, axis=0)
    # Retain consecutive leading roots only. This is a component-based screen,
    # not a test of strict unidimensionality or cohort invariance.
    retained = int(np.cumprod(eigen[0] > reference).sum())
    mat = matrices[0]
    rbar = mat[np.triu_indices(6, 1)].mean()
    rest = a.sum(axis=1, keepdims=True) - a
    rho = [float(spearmanr(a[:, j], rest[:, j]).statistic) for j in range(6)]
    return dict(n=len(a), polychoric=mat, thresholds=cuts, eigenvalues=eigen[0],
                ordinal_standardized_alpha=float(6 * rbar / (1 + 5 * rbar)),
                item_rest_spearman=rho, parallel_draws=permutations, null_p95=reference,
                leading_roots=retained, one_factor=one_factor(mat),
                min_category_count=min(int(np.bincount(x)[1:].min()) for x in a.T),
                marginal_proportions=np.array([np.bincount(x)[1:] / len(a) for x in a.T]))
