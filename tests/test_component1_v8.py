"""Validate V8 using small algebraic examples only. Never use the research workspace."""
import numpy as np
import pandas as pd
import pytest

from component1_streamlit_v4.scripts.anonymous_v8 import views, transfer
from component1_streamlit_v4.scripts.anonymous_v8.__main__ import _checkpoint, paired_scores


def test_explicit_columns_exclude_outcomes_and_suspected_proxies():
    selected = (*views.NATIVE, *views.EXTRA, *views.CONTEXT)
    assert len(set(selected)) == len(selected) == 55
    assert len(views.NATIVE) == 29
    prohibited = (*views.SECTION_E_ITEMS, *views.META, "co_score", "composite_autonomy",
                  "composite_verification", "idx_automation_bias")
    assert not set(selected).intersection(prohibited)
    assert not any(k.startswith(("Q5_", "Q8_", "Q9_", "Q19_")) for k in selected)


def projection():
    df = pd.DataFrame({"submission_id": ["a", "b"], "submission_provenance": ["A", "B"],
                       "fold_group": ["g", "h"], "co_score": [2, 3]})
    df[list(views.SECTION_E_ITEMS)] = np.repeat([[2], [3]], 6, axis=1)
    data = dict(items=df[list(views.SECTION_E_ITEMS)].to_numpy(),
                scores=df.co_score.to_numpy(), X=np.zeros((2, 49)))
    full = df.copy()
    full[list(views.NATIVE)] = 0
    full[list(views.EXTRA)] = np.repeat([[2], [4]], len(views.EXTRA), axis=1)
    full[list(views.PURPOSES)] = 0
    full[list(views.COUNTS)] = 1
    return df, full.iloc[::-1].copy(), data


def test_id_match_order_and_isolated_browser_view():
    b, f, data = projection()
    a = views.aligned_views(b, f, data)
    np.testing.assert_array_equal(a["teacher"][:, 29], [2, 4])
    np.testing.assert_array_equal(a["context"][:, -3:], np.ones((2, 3)))
    f[views.EXTRA[0]] = 5
    f["Q19_negative_affect_warning"] = 4
    z = views.aligned_views(b, f, data)
    assert np.array_equal(a["browser"], z["browser"])
    assert not np.array_equal(a["teacher"], z["teacher"])


@pytest.mark.parametrize("column,value", [("fold_group", "z"), ("co_score", 0),
                                           ("submission_id", "x"), (views.NATIVE[0], 4),
                                           (views.EXTRA[0], 7), ("count_purposes", -1)])
def test_misaligned_or_invalid_full_data_is_rejected(column, value):
    b, f, data = projection()
    f[column] = value
    with pytest.raises(ValueError):
        views.aligned_views(b, f, data)


def _split(n):
    i = np.arange(n)
    return [(i[i % 3 != j], i[i % 3 == j]) for j in range(3)]


def test_soft_labels_exclude_the_entire_held_group():
    n = 24
    x = np.arange(n, dtype=float)[:, None]
    s = np.full(n, 2.)
    groups = np.arange(n) % 12
    splits = _split(n)
    out = transfer.crossfit_teacher(x, s, groups, splits)
    s[splits[0][1]] = 5
    changed = transfer.crossfit_teacher(x, s, groups, splits)
    np.testing.assert_allclose(changed[splits[0][1]], out[splits[0][1]])
    assert not np.allclose(out, changed)
    with pytest.raises(ValueError, match="partition"):
        transfer.crossfit_teacher(x, s, np.zeros(n), splits)
    with pytest.raises(ValueError, match="coverage"):
        transfer.crossfit_teacher(x, s, groups, splits[:-1])


def test_outer_labels_and_privileged_test_columns_cannot_affect_student(monkeypatch):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(60, 6))
    arrays = {k: x[:, :i].copy() for i, k in enumerate(transfer.DIRECT, 3)}
    data = dict(scores=rng.uniform(1, 5, 60), groups=np.arange(60))
    plan = np.arange(48), np.arange(48, 60), _split(48)
    monkeypatch.setattr(transfer, "schedule", lambda rt, y, g, seed, maximum: _split(len(y)))
    before = transfer.evaluate_fold(None, arrays, data, plan)
    data["scores"][48:] = 5
    arrays["teacher"][48:, 3:] += 1000
    after = transfer.evaluate_fold(None, arrays, data, plan)
    for k in ("browser", "distilled"):
        np.testing.assert_allclose(before["held"][k], after["held"][k])
        np.testing.assert_allclose(after["held"][k][:, 1:4].sum(1), 1.)
    assert before["inner_rmse"] == after["inner_rmse"]
    assert before["selected"] == after["selected"]
    assert not np.allclose(before["held"]["teacher"], after["held"]["teacher"])


def test_paired_statistics_and_checkpoint_integrity(tmp_path):
    y = np.arange(30) % 3
    data = dict(y=y, groups=np.arange(30), fold=np.arange(30) % 5, scores=y + 2)
    p = np.column_stack([y, np.eye(3)[y], y + 2])
    stats = paired_scores(data, {"browser": p, "teacher": p}, draws=50)
    assert stats["teacher"]["paired_rmse_delta95"] == [0., 0.]
    assert stats["teacher"]["paired_class_delta95"]["accuracy"] == [0., 0.]
    path = tmp_path / "test.json"
    _checkpoint(path, "v8/1", lambda: {"verified": True})
    assert _checkpoint(path, "v8/1", lambda: pytest.fail("retried"))["verified"]
    with pytest.raises(ValueError):
        _checkpoint(path, "v8/2", lambda: None)
    path.write_text(path.read_text().replace("true", "false"))
    with pytest.raises(ValueError):
        _checkpoint(path, "v8/1", lambda: None)
