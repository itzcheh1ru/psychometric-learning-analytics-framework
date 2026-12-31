"""Small numerical checks for aggregate probes, independent of research datasets."""

import json

import numpy as np
import pytest

from component1_streamlit_v4.scripts.anonymous_v7 import diagnostics as diag


@pytest.fixture
def arrays():
    # Artificial matrices for alignment and isolation tests only.
    i = np.arange(90)
    x = np.random.default_rng(310).normal(size=(len(i), 49))
    x[:, 1] = i % 5 + 1
    x[:, 2] = i % 4 + 1
    items = np.tile((2 + i % 3)[:, None], (1, 6))
    return dict(X=x, items=items, names=diag.FEATURE_NAMES, groups=i, y=i % 3, fold=i % 5 + 1,
                cohort=i // 30, scores=items.mean(axis=1), raw=items.mean(axis=1), baseline=i % 3)


def test_aggregate_only_and_equal_neighbour_treatment(arrays):
    arrays["X"][:] = 1
    result = diag.diagnose(arrays)
    assert result["split_half"]["defined_correlations"] == 10
    assert result["split_half"]["mean_absolute_half_gap"] == 0
    assert result["v5_held_errors"]["usage_3_4"] == {"suppressed": True}
    assert len(result["item_skill_vs_training_mean"]) == 6
    assert "groups" not in json.dumps(result, allow_nan=False)
    for matrix in result["mean_neighbour_distribution_by_true_class"].values():
        np.testing.assert_allclose(matrix, 1 / 3)


def test_held_items_and_other_held_rows_cannot_affect_predictions(arrays):
    test = arrays["fold"] == 1
    x, items = arrays["X"], arrays["items"]
    before = diag._probe(x, items, ~test, test)
    items[test] = 1
    x[np.where(test)[0][1:]] = 99
    after = diag._probe(x, items, ~test, test)
    for left, right in zip(before, after):
        np.testing.assert_allclose(left[0], right[0])


@pytest.mark.parametrize("key, value, message", [
    ("names", ("Q10_rely_memory",) + diag.FEATURE_NAMES[1:], "schema"),
    ("groups", np.zeros(90), "spans folds"),
    ("groups", np.arange(90) % 30, "separate collection"),
    ("raw", np.ones(90), "Misaligned"),
    ("items", np.full((90, 6), 6), "schema"),
])
def test_rejects_unaligned_inputs(arrays, key, value, message):
    with pytest.raises(ValueError, match=message):
        diag.diagnose({**arrays, key: value})
