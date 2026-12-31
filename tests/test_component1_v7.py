"""Numerical and integrity contracts. These tests do not use research observations."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from component1_streamlit_v4.scripts.anonymous_v5 import features
from component1_streamlit_v4.scripts.anonymous_v7 import __main__ as runner
from component1_streamlit_v4.scripts.anonymous_v7 import evaluation, models, selection


def test_browser_blocks_are_reversible_and_outcome_free():
    frame = pd.DataFrame(np.zeros((2, 49)), columns=features.FEATURE_NAMES)
    frame.iloc[:, :17] = 3
    frame.iloc[0, [23, 28, 32, 34, 37]] = 1
    frame.iloc[1, [27, 30, 33, 38]] = 1
    x = models.questions(frame)
    assert x.shape == (2, 20)
    assert set(models.QUESTIONS) == set(features.INPUT_KEYS)
    main, _, _ = models.design(x)
    np.testing.assert_array_equal(main, frame.iloc[:, [*range(17), *range(23, 27), *range(28, 39)]])
    with pytest.raises(ValueError):
        models.questions(frame.assign(Q10=2))
    with pytest.raises(ValueError):
        models.design(np.column_stack([x, np.ones(len(x))]))


def test_exact_sum_distribution_and_common_uniform_coupling():
    p = np.full((2, 6, 4), .5)
    p[1] = 0
    dependent = models.total_distribution(p, 1.)
    assert dependent[0, 0] == dependent[0, -1] == .5
    assert dependent[1, 0] == 1.
    independent = models.total_distribution(p, 0.)
    assert independent[0, 12] == 20 / 64
    np.testing.assert_allclose(independent.sum(1), 1.)
    np.testing.assert_allclose(independent @ np.arange(6, 31), [18, 6])
    p[0, 0, 2] = .8
    with pytest.raises(ValueError):
        models.total_distribution(p, .5)


def test_thresholds_and_all_ordinal_policies_cover_ties():
    mu = np.array([2.667, 2.667001, 3.5, 3.500001])
    p = np.full((4, 3), 1 / 3)
    np.testing.assert_array_equal(selection.decision(mu, p, "score"), [0, 1, 1, 2])
    for rule in selection.POLICIES:
        assert np.isin(selection.decision(mu, p, rule), [0, 1, 2]).all()
    with pytest.raises(ValueError):
        selection.temperature(p * 2, 1.)


@pytest.mark.parametrize("family", models.FAMILIES)
def test_inductive_prediction_and_training_only_transforms(family):
    rng = np.random.default_rng(7)
    matrix = rng.integers(1, 5, size=(72, 20)).astype(float)
    matrix[:, 17] = 2 ** rng.integers(0, 5, size=len(matrix))
    target = rng.integers(1, 6, size=(64, 6))
    params = dict(penalty=32, dimensions=2, gate=0, coupling=.25, screen=True)
    model = models.Predictor(family, params).fit(matrix[:64], target)
    np.testing.assert_allclose(model.view.main.mean_, models.design(matrix[:64])[0].mean(0))
    scores, p = model.predict(matrix[64:])
    assert p.shape == (8, 3) and np.all(p >= -1e-12)
    np.testing.assert_allclose(p.sum(1), 1.)
    assert np.all((scores >= 1) & (scores <= 5))
    one, single_p = model.predict(matrix[64:65])
    np.testing.assert_allclose(scores[:1], one)
    np.testing.assert_allclose(p[:1], single_p)
    with pytest.raises(ValueError):
        model.fit(matrix[:64], target[:, :5])


def test_paired_bootstrap_cannot_move_groups_between_folds():
    groups = np.repeat(np.arange(12), 2)
    weights = evaluation._weights(groups, groups % 3, 50)
    np.testing.assert_array_equal(weights[:, ::2], weights[:, 1::2])
    np.testing.assert_array_equal(weights.sum(1), 24)
    with pytest.raises(ValueError, match="crosses"):
        evaluation._weights(groups, np.arange(24) % 3, 50)


def test_both_single_matrix_and_stacked_metrics_match_sklearn():
    y = np.arange(27) % 3
    p = y.copy()
    p[:5] = 1
    p[-2:] = 0
    cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    expected = [np.mean(y == p), precision_score(y, p, average="macro"),
                recall_score(y, p, average="macro"), f1_score(y, p, average="macro"),
                *recall_score(y, p, average=None)]
    np.testing.assert_allclose(evaluation._statistics(cm), [expected])
    np.testing.assert_allclose(evaluation._statistics(np.stack([cm, cm])), [expected, expected])


def test_paired_intervals_and_replacement_require_real_improvement():
    y = np.arange(30) % 3
    preds = np.column_stack([y, np.eye(3)[y]])
    records = {k: preds for k in ("v7_selection", "v5_selection", "v6_selection", "v5_ridge")}
    results = evaluation.compare(y, np.arange(30), np.arange(30) % 5, records, draws=80)
    assert results["v7_selection"]["paired95"]["v5_ridge"]["macro_f1"] == [0., 0.]
    assert not evaluation.retention(results)["retain_v7"]
    records["v7_selection"] = preds[:-1]
    with pytest.raises(ValueError, match="Incomplete"):
        evaluation.compare(y, np.arange(30), np.arange(30) % 5, records, draws=5)


def test_inner_splits_checked_before_training():
    args = (None, np.zeros((4, 20)), np.ones((4, 6)), np.array([1, 2, 1, 2]))
    a, b = np.arange(2), np.arange(2, 4)
    with pytest.raises(ValueError, match="grouped"):
        selection.select(*args, [(a, b), (b, a)])
    with pytest.raises(ValueError, match="inner OOF"):
        selection.select(*args, [(a, b)])


def test_reject_repo_output_and_modified_or_unrelated_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="outside Git"):
        runner._run(tmp_path, runner.intake.REPO_ROOT, None, None)
    path = tmp_path / "fold-1.json"
    path.write_text('{"signature":"first","fold":1}')
    path.with_suffix(".sha256").write_text(runner.runtime.sha(path))
    args = (tmp_path, None, None, None, (None, None, None), 1)
    assert runner._fold(*args, "first")["fold"] == 1
    with pytest.raises(ValueError, match="Foreign"):
        runner._fold(*args, "other")
    path.write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        runner._fold(*args, "first")
