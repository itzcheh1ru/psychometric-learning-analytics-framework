"""Numerical tests only, with no private research inputs or estimator fitting."""

import json

import numpy as np
import pytest

from component1_streamlit_v4.scripts.anonymous_v8.uncertainty import CUTS, _bands, summarize


@pytest.fixture
def arrays():
    i = np.arange(150)
    score = (1 + i % 5).astype(float)
    y = np.searchsorted(CUTS, score)
    return dict(items=np.repeat(score[:, None], 6, axis=1), scores=score, raw=score.copy(),
                y=y, baseline=y.copy(), fold=1 + i // 30, groups=i)


def test_exact_ordering_and_complete_coverage(arrays):
    result = summarize(arrays)
    assert sum(row["n"] for row in result["bands"].values()) == 150
    assert result["between_score_variance_share"] == pytest.approx(1)
    assert result["within_share_95"] == pytest.approx([0, 0])
    assert result["conditional_class_entropy_bits"] == pytest.approx(0)
    assert result["predicted_cutoff_errors"]["all"]["wrong"] == 0
    assert result["net_correct_needed_for_90"] == 0
    assert "groups" not in json.dumps(result, allow_nan=False)


def test_ties_preserved_and_covariance_accounted_for(arrays):
    arrays["raw"][:] = 3.5
    arrays["baseline"][:] = 1
    result = summarize(arrays)
    assert len(result["bands"]) == 1
    assert result["within_score_variance_share"] == pytest.approx(1)
    assert result["within_diagonal_share"] == pytest.approx(1 / 6)
    assert result["within_cross_item_share"] == pytest.approx(5 / 6)
    assert result["conditional_class_entropy_bits"] == pytest.approx(result["class_entropy_bits"])
    assert result["net_correct_needed_for_90"] == 105


def test_bands_are_fold_relative_and_do_not_drop_errors(arrays):
    folds = arrays["fold"]
    assert np.array_equal(_bands(arrays["raw"], folds), _bands(arrays["raw"] + 10 * folds, folds))
    arrays["raw"][::2] = 2.667
    arrays["baseline"][::2] = 0
    result = summarize(arrays)["predicted_cutoff_errors"]
    for key in ("n", "wrong"):
        assert result["near"][key] + result["far"][key] == result["all"][key]


@pytest.mark.parametrize("field", ["scores", "baseline", "groups", "fold", "raw", "items"])
def test_invalid_alignment_or_split_rejected(arrays, field):
    arrays[field] = np.zeros_like(arrays[field])
    with pytest.raises(ValueError):
        summarize(arrays)
