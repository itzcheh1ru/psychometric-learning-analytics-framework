"""Matrix checks for the descriptive alignment diagnostic, no research data."""

import json

import numpy as np
import pytest

from component1_streamlit_v4.scripts.anonymous_v9 import alignment


@pytest.fixture
def arrays():
    i = np.arange(125)
    s = i % 5 + 1
    x = np.tile(s[:, None], (1, len(alignment.FEATURE_NAMES)))
    for j, name in enumerate(alignment.FEATURE_NAMES):
        if name.startswith(("Q5_", "Q7_", "Q9_", "Q22_")):
            x[:, j] = 6 - s
    return dict(X=x, names=alignment.FEATURE_NAMES, items=np.tile(s[:, None], (1, 6)),
                scores=s, groups=i, cohort=i // 60)


def test_alignment_orientation_specificity_and_no_individual_output(arrays):
    result = alignment.summarize(arrays)
    assert [r["n"] for r in result["scopes"].values()] == [125, 60, 60]
    assert result["outcome_order"] == list(range(10, 16))
    assert set(result["predictor_order"]).isdisjoint(result["outcome_order"])
    assert all(p[1] != 10 for p in result["pairs"])
    for report in result["scopes"].values():
        # Every reference item is identical. All matched correlations are +1
        # after orienting the hypotheses, but none can be domain-specific.
        np.testing.assert_allclose(report["pairs"], [[1., 1., 0.]] * 5, atol=1e-12)
        assert report["mean"]["outcome_adjacent_equal"] == 1
        assert report["mean"]["coendorsement"] == pytest.approx(.1)
        assert report["coendorsement_independent_marginals"] == pytest.approx(.16)
    assert "groups" not in json.dumps(result, allow_nan=False)


def test_single_matched_pair_compares_with_five_other_items():
    rho = np.zeros((13, 6))
    rho[alignment.PREDICTORS.index(5)] = [-.1, -.2, -.7, -.5, -.3, -.4]
    np.testing.assert_allclose(alignment._matches(rho)[1], [.7, .3, .4])


@pytest.mark.parametrize("case", ["small", "misaligned", "group", "encoding", "schema"])
def test_fail_closed_on_invalid_arrays(arrays, case):
    if case == "small":
        arrays["cohort"][:30] = 2
    elif case == "misaligned":
        arrays["scores"] = arrays["scores"][::-1]
    elif case == "group":
        arrays["groups"][1] = arrays["groups"][0]
    elif case == "encoding":
        arrays["X"][0, 4] = 0
    else:
        arrays["names"] = arrays["names"][::-1]
    with pytest.raises(ValueError):
        alignment.summarize(arrays)
