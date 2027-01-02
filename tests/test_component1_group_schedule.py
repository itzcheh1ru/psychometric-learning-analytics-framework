"""Group scheduling and calibration contracts. No survey data required."""
from types import SimpleNamespace

import numpy as np
import pytest

from component1_streamlit_v4.scripts.anonymous_v5 import models, validation


FRESH = SimpleNamespace(archive_replay=False)


def test_class_balance_and_complete_coverage_inside_and_outside():
    labels = np.repeat(np.arange(3), [135, 131, 110])
    groups = np.arange(len(labels))
    plans, blend = validation._plans(FRESH, labels, groups)
    assert blend and len(plans) == 6
    outer = [(t, v) for t, v, _ in plans[:-1]]
    for y, folds in [(labels, outer), *((labels[t], inner) for t, _, inner in plans)]:
        assert len(folds) == 5
        assert np.array_equal(np.sort(np.concatenate([v for _, v in folds])), np.arange(len(y)))
        assert np.max(np.ptp([np.bincount(y[v]) for _, v in folds], axis=0)) <= 1
        assert all(not np.intersect1d(t, v).size for t, v in folds)


def test_repeated_groups_stay_intact_and_deterministic():
    groups = np.repeat(np.arange(25), 3)
    labels = np.tile(np.arange(3), 25)
    first = models.schedule(FRESH, labels, groups, 123)
    repeat = models.schedule(FRESH, labels, groups, 123)
    other = models.schedule(FRESH, labels, groups, 124)
    assert any(not np.array_equal(a, b) for (_, a), (_, b) in zip(first, other))
    for (train, held), (_, same) in zip(first, repeat):
        assert np.array_equal(held, same)
        assert not set(groups[train]) & set(groups[held])
        assert np.bincount(labels[held]).tolist() == [5, 5, 5]


def test_repeated_class_specific_groups_keep_their_histograms():
    labels = np.repeat([0, 1, 2], 30)
    groups = np.repeat(np.arange(45), 2)
    folds = models.schedule(FRESH, labels, groups, 123)
    assert len(folds) == 5
    for train, held in folds:
        assert np.bincount(labels[held]).tolist() == [6, 6, 6]
        assert not np.intersect1d(groups[train], groups[held]).size


def test_blend_checks_entire_outer_partition(monkeypatch):
    def controlled(rt, y, groups, seed, maximum=5):
        if maximum == 3 and len(y) == 60:
            raise ValueError("Cannot blend across the full outer partition.")
        return models.schedule(rt, y, groups, seed, maximum)

    monkeypatch.setattr(validation, "schedule", controlled)
    _, blend = validation._plans(FRESH, np.tile(np.arange(3), 25), np.arange(75))
    assert not blend


def test_replay_is_explicit_and_cannot_launch_v5_training():
    past = SimpleNamespace(archive_replay=True)
    with pytest.raises(ValueError, match="archive replay"):
        validation.nested_validation(past, None, None, None)


def test_threshold_decision_and_modal_confidence_are_distinct():
    prob = np.array([[.50, .42, .08], [.10, .20, .70]])
    result = validation.confidence_metrics(np.array([1, 2]), np.array([1, 2]), prob)
    assert result["decisions_different_from_mode"] == 1
    assert result["assigned_ece_8"] == pytest.approx(.44)
    assert result["top_ece_8"] == pytest.approx(.40)
