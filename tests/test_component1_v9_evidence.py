"""Check estimation, prior archive matching and privacy boundaries without loading research data."""
import numpy as np
import pytest

from component1_streamlit_v4.scripts.anonymous_v9 import __main__ as runner
from component1_streamlit_v4.scripts.anonymous_v9 import evidence


def test_centered_association_matches_explicit_stratum_centering():
    rng = np.random.default_rng(41)
    c = np.repeat([1, 2, 3], [15, 23, 6])
    x = rng.normal(size=(len(c), 3)) + c[:, None] * 5.
    y = rng.normal(size=(len(c), 3)) + c[:, None] * 4.
    w = np.vstack([np.ones(len(c)), 1 + np.arange(len(c)) % 3]).astype(int)
    out = evidence._centered_corr(x, y, c, w)
    for i, weights in enumerate(w):
        z = np.repeat(np.column_stack([x, y]), weights, axis=0)
        groups = np.repeat(c, weights)
        for key in np.unique(groups):
            z[groups == key] -= z[groups == key].mean(0)
        np.testing.assert_allclose(out[i], np.corrcoef(z.T)[:3, 3:], atol=1e-11)
    with pytest.raises(ValueError, match="Missing collection"):
        evidence._centered_corr(x, y, c, np.zeros_like(w))


def test_reliability_must_match_its_original_reference_and_item_order():
    x = np.tile(np.arange(1, 6)[:, None], (10, 6))
    archive = dict(cronbach_alpha=.6, item_order=[f"Q{i}" for i in range(10, 16)],
                   inter_item_pearson=np.eye(6))
    with pytest.raises(ValueError, match="reliability"):
        evidence.reference_scope(x, archive, 1)
    archive.update(cronbach_alpha=1., item_order=archive["item_order"][::-1])
    with pytest.raises(ValueError, match="reliability"):
        evidence.reference_scope(x, archive, 1)


def test_measurement_sem_uses_unrounded_raw_alpha(monkeypatch):
    x = np.tile(np.arange(1, 6)[:, None], (20, 6))
    x[::3, :2] = 6 - x[::3, :2]
    alpha = 1.2 * (1 - x.var(0).sum() / x.sum(1).var())
    archive = dict(cronbach_alpha=alpha, item_order=[f"Q{i}" for i in range(10, 16)],
                   inter_item_pearson=np.corrcoef(x.T))
    monkeypatch.setattr(evidence.ordinal, "factor_summary",
                        lambda *a, **kw: dict(leading_roots=2, ordinal_standardized_alpha=.3))
    row = evidence.reference_scope(x, archive, 1)
    assert row["sensitivity"]["raw_alpha_for_sem"] == alpha
    assert row["sensitivity"]["alpha_based_sem"] == pytest.approx(x.mean(1).std(ddof=1)*np.sqrt(1-alpha))
    assert "scenario" not in row["sensitivity"]
    np.testing.assert_allclose(row["sem_interval95"], evidence.reference_scope(x, archive, 1)["sem_interval95"])


def test_archived_baseline_requires_consistent_predictions_and_error_counts():
    y = np.arange(9) % 3
    data = dict(y=y, baseline=y.copy())
    archive = dict(cohort={"all": {"confusion_matrix": np.eye(3) * 3}},
                   boundary={"one_point_can_change_class": {"errors_near": 0, "errors_far": 0}})
    row = evidence.baseline(data, archive)
    assert row["coverage"] == 1. and row["macro_f1"] == 1.
    data["baseline"][0] = 1
    with pytest.raises(ValueError, match="Changed"):
        evidence.baseline(data, archive)


def test_private_folder_and_replay_guard(tmp_path):
    with pytest.raises(ValueError, match="outside Git"):
        runner._private_folder(runner.intake.REPO_ROOT / "tmp")
    folder = runner._private_folder(tmp_path / "private")
    dest = folder / "example.json"
    first = runner._checkpoint(dest, "protocol/A", lambda: {"n": 42})
    assert runner._checkpoint(dest, "protocol/A", lambda: pytest.fail("recomputed")) == first
    with pytest.raises(ValueError, match="incompatible"):
        runner._checkpoint(dest, "protocol/B", lambda: {})
    dest.write_text(dest.read_text().replace("42", "43"))
    with pytest.raises(ValueError, match="incompatible"):
        runner._checkpoint(dest, "protocol/A", lambda: {})
