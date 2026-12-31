"""Numerical contracts for ordinal measurement, without any research records."""
import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from component1_streamlit_v4.scripts.anonymous_v9 import ordinal, sensitivity


def test_bivariate_probabilities_preserve_marginals_and_known_quadrant():
    a = np.array([-1.2, 0., .3, 1.5])
    b = np.array([-.9, -.3, 0., .8])
    rho = np.array([-.98, -.5, 0., .6, .98])
    cells = ordinal.joint_mass(a, b, rho)
    p, q = [np.diff(ndtr(t), prepend=0., append=1.) for t in (a, b)]
    np.testing.assert_allclose(cells[2], np.outer(p, q), atol=1e-12)
    np.testing.assert_allclose(cells.sum(2), np.tile(p, (5, 1)), atol=1e-10)
    np.testing.assert_allclose(cells.sum(1), np.tile(q, (5, 1)), atol=1e-10)
    # P(X <= 0, Y <= 0) for a standard bivariate normal.
    np.testing.assert_allclose(cells[:, :2, :3].sum((1, 2)), .25 + np.arcsin(rho) / (2*np.pi),
                               atol=1e-10)


def test_parallel_screen_and_seed_are_deterministic():
    # Balanced five-level algebraic example with a single common component.
    i = np.arange(120)
    x = np.repeat((i % 5 + 1)[:, None], 6, axis=1)
    rng = np.random.default_rng(24)
    for j in range(6):
        loc = rng.choice(len(x), 35, replace=False)
        x[loc, j] = x[loc[::-1], j]
    first = ordinal.factor_summary(x, 29, 123)
    other = ordinal.factor_summary(x, 29, 123)
    np.testing.assert_array_equal(first["null_p95"], other["null_p95"])
    assert first["leading_roots"] == 1
    assert first["eigenvalues"].sum() == pytest.approx(6)
    assert np.all(first["one_factor"]["loadings"] > 0)
    assert first["null_p95"][0] < first["eigenvalues"][0]


def test_minimum_residual_fit_recovers_known_loadings():
    expected = np.array([.52, .68, .61, .76, .8, .72])
    matrix = np.outer(expected, expected)
    np.fill_diagonal(matrix, 1.)
    report = ordinal.one_factor(matrix)
    np.testing.assert_allclose(report["loadings"], expected, atol=1e-7)
    assert report["max_absolute_residual"] < 1e-7


def test_ordinal_sum_and_original_class_boundaries():
    assert list(sensitivity.CLASSES) == [0] * 11 + [1] * 5 + [2] * 9
    weights = np.full((1, 6, 5), .2)
    distribution = sensitivity.sum_mass(weights)[0]
    exact = np.polynomial.polynomial.polypow([.2] * 5, 6)
    np.testing.assert_allclose(distribution, exact)
    assert distribution @ sensitivity.SUPPORT == pytest.approx(3.)
    # All four adjacent sums (16, 17, 21, 22) count, the remaining two do not.
    x = np.tile(np.array([[3, 3, 3, 3, 3, 1], [3, 3, 3, 3, 3, 2],
                          [4, 4, 4, 4, 4, 1], [4, 4, 4, 4, 4, 2],
                          [3, 3, 3, 3, 3, 3], [2, 2, 2, 2, 2, 2]]), (6, 1))
    result = sensitivity.score_summary(x, .75)
    assert result["one_total_point_from_change"] == 24
    assert result["alpha_based_sem"] == pytest.approx(.5 * x.mean(1).std(ddof=1))


def test_no_common_trait_reduces_parallel_agreement_to_chance():
    cuts = np.tile(ndtri(np.arange(1, 5) / 5), (6, 1))
    x = np.tile(np.arange(1, 6)[:, None], (6, 6))
    details = sensitivity.scenario(x, cuts, np.zeros(6), nodes=128)
    p = details["implied_category_share"]
    assert details["parallel_form_agreement"] == pytest.approx(p @ p)
    assert details["known_trait_modal_agreement"] == pytest.approx(max(p))
    assert details["implied_all_equal"] == pytest.approx(5 * .2**6)
    np.testing.assert_allclose(details["parallel_transition"], np.tile(p, (3, 1)))
    skipped = sensitivity.investigate(x, {"leading_roots": 2}, .75)
    assert "scenario" not in skipped and "scenario_skipped" in skipped


@pytest.mark.parametrize("bad", [0, 3.1, 6, np.nan])
def test_invalid_item_responses_are_never_silently_excluded(bad):
    x = np.ones((30, 6))
    x[0, 1] = bad
    with pytest.raises(ValueError, match="ratings"):
        ordinal.ratings(x)


def test_unsupported_ordinal_structure_fails_closed():
    with pytest.raises(ValueError, match="Empty ordinal"):
        ordinal.thresholds(np.ones((36, 6)))
    with pytest.raises(ValueError):
        sensitivity.conditional_mass(np.array([0]), np.ones((6, 4)), np.ones(6))
    with pytest.raises(ValueError):
        sensitivity.sum_mass(np.ones((3, 6, 5)))
    with pytest.raises(ValueError):
        ordinal.joint_mass(np.arange(4), np.arange(4), [1.])
