"""Numerical checks only. No research inputs, model search or participant simulation."""
import numpy as np
import pytest
from scipy.optimize import check_grad

from component1_streamlit_v4.scripts.anonymous_v5.runtime import CUTS
from component1_streamlit_v4.scripts.predictive_audit import margin
from component1_streamlit_v4.scripts.predictive_audit.__main__ import _protocol


def test_two_boundary_gradient_and_intercept():
    x = np.array([[-1., .1], [0., 1.], [.7, .3], [1., .1]])
    scores = np.array([2., *CUTS, 4.])
    signs = np.where(scores[:, None] > CUTS, 1., -1.)
    w = np.array([.22, -.15, 3.])
    assert signs.tolist() == [[-1, -1], [-1, -1], [1, -1], [1, 1]]
    for alpha in margin.ALPHAS:
        def objective(p):
            return margin._loss(p, x, scores, signs, alpha)
        assert check_grad(lambda p: objective(p)[0], lambda p: objective(p)[1], w) < 5e-6
        assert objective(w)[1][-1] == margin._loss(w, x, scores, signs, 0)[1][-1]


@pytest.mark.parametrize("arm", margin.ARMS)
def test_held_values_cannot_change_scaling_or_basis(arm):
    grid = np.linspace(-1, 1, 45)
    a = np.column_stack([grid, grid ** 2, np.sin(grid)])
    train, held = a[:-2], a[-2:].copy()
    first = margin._predict(arm, 64, train, 3 + grid[:-2], held)
    held[-1] = 1e6
    second = margin._predict(arm, 64, train, 3 + grid[:-2], held)
    assert first[0] == pytest.approx(second[0], abs=1e-12)
    assert first[1] != second[1]


def test_probability_coverage_and_preserved_limits():
    raw = np.array([-10., *CUTS, 10.])
    p = margin.probabilities(raw, .05)
    assert np.all(p > 0) and np.allclose(p.sum(1), 1)
    assert np.searchsorted(CUTS, raw).tolist() == [0, 0, 1, 2]


def test_paired_arms_reject_crossing_group_before_fit():
    data = dict(y=np.arange(3), groups=np.array([1, 2, 1]), scores=np.ones(3), X=np.ones((3, 44)))
    with pytest.raises(ValueError, match="Overlapping"):
        margin.paired(data, [(np.array([0, 1]), np.array([2]), [])], None)


def test_frozen_protocol(tmp_path):
    first = _protocol(tmp_path, dict(seed=1))
    assert _protocol(tmp_path, dict(seed=1)) == first
    with pytest.raises(ValueError, match="Protocol changed"):
        _protocol(tmp_path, dict(seed=2))
