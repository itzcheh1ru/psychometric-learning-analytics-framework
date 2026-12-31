"""Model-based sensitivity only. No synthetic submissions, changed labels or model inputs."""
import numpy as np
from scipy.special import ndtr, roots_legendre

from ..anonymous_v5.runtime import CUTS
from .ordinal import ratings

SUPPORT = np.arange(6, 31) / 6
CLASSES = np.searchsorted(CUTS, SUPPORT)


def conditional_mass(theta, cuts, loadings):
    """Normal-ogive item probabilities given an assumed standardized common trait."""
    if (cuts.shape != (6, 4) or loadings.shape != (6,) or not np.isfinite(cuts).all()
            or not np.all(np.diff(cuts, axis=1) > 0) or not np.all(np.abs(loadings) < 1)):
        raise ValueError("Invalid ordered thresholds or loadings.")
    eta = theta[:, None] * loadings
    z = (cuts - eta[:, :, None]) / np.sqrt(1 - loadings**2)[None, :, None]
    return np.diff(ndtr(z), axis=2, prepend=0., append=1.)


def sum_mass(p):
    """Exact convolution over item levels 1..5, conditional on the common trait."""
    if (p.ndim != 3 or p.shape[1:] != (6, 5) or not np.isfinite(p).all()
            or np.any(p < 0) or not np.allclose(p.sum(2), 1., atol=1e-10, rtol=0)):
        raise ValueError("Expected six valid ordinal distributions.")
    mass = np.ones((len(p), 1))
    for item in range(6):
        nxt = np.zeros((len(p), mass.shape[1] + 4))
        for c in range(5):
            nxt[:, c:c + mass.shape[1]] += mass * p[:, item, c, None]
        mass = nxt
    return mass


def scenario(items, cuts, loadings, nodes=1024):
    """Integrate two conditionally independent parallel forms with unchanged thresholds.

    This is neither an empirical retest nor a bound for a predictor with information
    about item-specific responses. A known factor is a hypothetical scenario.
    """
    a = ratings(items)
    t, w = roots_legendre(nodes)
    theta = 9 * t
    prior = w * np.exp(-theta**2 / 2)
    prior /= prior.sum()
    p = conditional_mass(theta, np.asarray(cuts), np.asarray(loadings))
    score = sum_mass(p)
    category = score @ np.eye(3)[CLASSES]
    expected = prior @ category
    joint = category.T @ (category * prior[:, None])
    mean = score @ SUPPORT
    residual = score @ (SUPPORT**2) - mean**2
    observed = np.bincount(a.sum(1) - 6, minlength=25) / len(a)
    empirical = observed @ np.eye(3)[CLASSES]
    model_mass = prior @ score
    agreement = float(joint.trace())
    return dict(
        observed_category_share=empirical, implied_category_share=expected,
        max_category_gap=float(abs(empirical - expected).max()),
        score_total_variation=float(.5 * np.abs(observed - model_mass).sum()),
        observed_all_equal=float(np.mean(np.ptp(a, axis=1) == 0)),
        implied_all_equal=float(prior @ np.prod(p, axis=1).sum(axis=1)),
        conditional_score_sd_rms=float(np.sqrt(prior @ residual)),
        parallel_form_agreement=agreement, parallel_transition=joint / expected[:, None],
        parallel_agreement_by_category=np.diag(joint) / expected,
        known_trait_modal_agreement=float(prior @ category.max(axis=1)))


def score_summary(items, alpha):
    """Classical error scale and deterministic distance to a category boundary."""
    a = ratings(items)
    if not 0 < alpha < 1:
        raise ValueError("Alpha cannot supply a real-valued classical SEM.")
    totals = a.sum(1)
    y = CLASSES[totals - 6]
    distance = np.min(np.where(CLASSES[None, :] != y[:, None],
                               np.abs(totals[:, None] - np.arange(6, 31)), 99), axis=1)
    scores = totals / 6
    sem = float(np.std(scores, ddof=1) * np.sqrt(1 - alpha))
    return dict(n=len(a), mean=float(scores.mean()), sd=float(scores.std(ddof=1)),
                raw_alpha_for_sem=float(alpha), alpha_based_sem=sem,
                one_total_point_from_change=int(np.sum(distance == 1)),
                within_one_sem_of_cut=int(np.sum(np.min(abs(scores[:, None] - CUTS), axis=1) <= sem)),
                class_share=np.bincount(y, minlength=3) / len(a))


def investigate(items, factor, alpha):
    """Require a one-root screen and perform a numerical integration cross-check."""
    result = score_summary(items, alpha)
    if factor["leading_roots"] != 1:
        result["scenario_skipped"] = "Parallel analysis did not support one leading root."
        return result
    args = items, factor["thresholds"], factor["one_factor"]["loadings"]
    fine = scenario(*args)
    coarse = scenario(*args, nodes=512)
    error = max(float(np.abs(np.asarray(v) - coarse[k]).max()) for k, v in fine.items())
    if not np.isfinite(error) or error > .001:
        raise ValueError("Numerical integration did not stabilize to 0.1 percentage point.")
    result.update(scenario=fine, maximum_quadrature_difference=error)
    return result
