"""Small contract tests for the new anonymous runner. No participant data or benchmark inputs."""
from dataclasses import replace
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from component1_streamlit_v4.scripts.anonymous_v5 import __main__ as cli
from component1_streamlit_v4.scripts.anonymous_v5 import models, runtime, validation
from component1_streamlit_v4.scripts.anonymous_v5.features import FEATURE_NAMES, INPUT_KEYS, build_features


@pytest.fixture(scope="module")
def rt():
    root = Path.home() / "Desktop/SLIIT Research"
    if not (root / "8 - PP1" / runtime.EXPERIMENT / runtime.PHASE7 / "phase7_profile.json").exists():
        pytest.skip("Local research modules are required for the offline integration checks")
    real = runtime.load_runtime(root)
    # Bound the new plumbing test regardless of optional libraries installed.
    core = {k: v for k, v in real.pools.items() if k in (*runtime.CORE, *runtime.HEADS)}
    return replace(real, pools=core, policy={**real.policy, "leader_followups": 1, "challenger_followups": 0})


@pytest.fixture
def software_rows():
    rng = np.random.default_rng(123)
    rows = []
    for i in range(12):
        data = {k: int(rng.integers(1, 5)) for k in INPUT_KEYS}
        data.update(degree_field="Engineering", tools_used=["ChatGPT"],
                    tasks_delegated=["Programming problems"])
        rows.append(data)
    return pd.DataFrame(rows), np.tile([16/6, 21/6, 22/6], 4), np.repeat(np.arange(4), 3)


def test_nested_groups_and_boundaries(rt, software_rows):
    _, scores, groups = software_rows
    labels = rt.search.models._classes(scores, runtime.CUTS)
    assert labels.tolist() == [0, 1, 2] * 4
    plans, blend = validation._plans(rt, labels, groups)
    assert blend and len(plans) == 5
    held = []
    for train, test, inner in plans:
        if test is not None:
            assert not set(groups[train]) & set(groups[test])
            held.extend(test)
        for tr, va in inner:
            assert not set(groups[train[tr]]) & set(groups[train[va]])
    assert sorted(held) == list(range(12))
    with pytest.raises(ValueError):
        models.schedule(rt, labels, labels, 7)


def test_no_incomplete_or_duplicate_oof_metrics(rt):
    for idx in ([0, 1], [0, 1, 1]):
        with pytest.raises(ValueError, match="Incomplete or duplicate"):
            validation._metrics(rt, [(np.asarray(idx), None, None, None)], np.arange(3), np.arange(3))


def test_cli_fails_before_training_without_approval(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Model search must not start")
    monkeypatch.setattr(cli, "load_runtime", unexpected)
    with pytest.raises(SystemExit) as error:
        cli.main(["train", "--manifest", str(tmp_path / "absent.json"),
                  "--outcome-approval", str(tmp_path / "absent.json"),
                  "--authorization", str(tmp_path / "absent.json"),
                  "--authorization-sha256", "0" * 64, "--output-dir", str(tmp_path / "new")])
    assert error.value.code == 2 and not (tmp_path / "new").exists()
    with pytest.raises(ValueError, match="outside Git"):
        cli.private_output(cli.REPO_ROOT / "forbidden-private-model")
    with pytest.raises(ValueError):
        cli.private_output(tmp_path)


def test_one_bounded_grouped_run_and_private_roundtrip(rt, software_rows, tmp_path):
    browser, scores, groups = software_rows
    candidate, report, explanations = validation.nested_validation(rt, browser, scores, groups)
    assert set(report["metrics"]) == {"nested_selection"} | {
        f"{w}/{family}" for w in runtime.WIDTHS for family in (*rt.pools, runtime.BLEND)}
    assert report["outer_folds"] == len(explanations) == 4
    assert all(m["coverage"] == 1 and m["n"] == 12 and np.sum(m["confusion_matrix"]) == 12
               and len(m["per_class_recall"]) == 3 for m in report["metrics"].values())
    assert all(s["maximum_additivity_error"] <= 1e-8 for s in explanations)
    for explanation in explanations:
        expected = {"exact_interventional_linear": 9, "approximate_interventional_permutation": 8}
        assert explanation["training_reference_cases"] == expected[explanation["method"]]
    for fold in report["folds"]:
        for histories in fold["trials"].values():
            assert any(len(trials) == 2 for trials in histories.values())
    assert not candidate["metadata"]["runtime_activation_authorized"]
    folder = tmp_path / "software-only"
    digest = cli.publish(rt, folder, browser, {"scope": "software-test-only"}, candidate, report, explanations)
    assert runtime.sha(folder / "candidate_manifest.json") == digest
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        fingerprint, name = line.split("  ")
        assert runtime.sha(folder / name) == fingerprint
        assert (folder / name).stat().st_mode & 0o077 == 0
    bundle = json.loads((folder / "candidate_manifest.json").read_text())
    assert not bundle["runtime_activation_authorized"] and not bundle["independent_validation"]
    assert tuple(bundle["features"]) == FEATURE_NAMES[:len(bundle["features"])]
    labels, prob, _ = models.predict_browser(rt, joblib.load(folder / "candidate.joblib"), browser)
    assert len(labels) == 12 and set(labels) <= set(runtime.CLASSES)
    np.testing.assert_allclose(prob.sum(axis=1), 1)
    assert (prob >= 0).all() and (prob <= 1).all()
    with pytest.raises(ValueError):
        cli.publish(rt, folder, browser, {}, candidate, report, explanations)


@pytest.mark.parametrize("kind,units", [("ridge", "continuous_score_points"),
                                        ("cumulative", "high_risk_probability_percentage_points")])
def test_explanation_units_and_training_only_scaling(rt, software_rows, kind, units):
    raw, score, group = software_rows
    x = build_features(raw, 41)
    train, test = x.iloc[:9], x.iloc[9:]
    target = rt.search.models._classes(score, runtime.CUTS)
    entry = models.fit(rt, kind, rt.pools[kind][0], train, score[:9], target[:9], group[:9])
    np.testing.assert_allclose(entry["estimator"]["scale"].mean_, train.mean())
    explanation = validation._explain(rt, entry, train, test, 123)
    assert explanation["output_units"] == units and explanation["maximum_additivity_error"] <= 1e-8
    with pytest.raises(ValueError, match="overlap"):
        validation._explain(rt, entry, train, train, 123)
