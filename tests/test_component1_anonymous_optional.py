"""No data, package downloads, model fits or real TabPFN checkpoints required."""

from types import SimpleNamespace
import sys

import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from component1_streamlit_v4.scripts.anonymous_v5 import optional
from component1_streamlit_v4.scripts.anonymous_v5.models import ProbabilityPipeline


def test_only_roundoff_is_normalized(monkeypatch):
    estimator = DummyClassifier().fit([[1], [2], [3]], [0, 1, 2])
    pipe = ProbabilityPipeline([("model", estimator)])
    values = np.array([[.1, .2, .7]], dtype=np.float32)
    monkeypatch.setattr(estimator, "predict_proba", lambda X: values)
    proba = pipe.predict_proba([[1]])
    assert proba.dtype == np.float64
    np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=0, atol=1e-12)
    for invalid in ([.1, .2, .6], [0, -.1, 1.1], [np.nan, 0, 1]):
        values[0] = invalid
        with pytest.raises(ValueError, match="Invalid three-class"):
            pipe.predict_proba([[1]])
    values[0] = [.1, .2, .7]
    estimator.classes_ = np.array([1, 0, 2])
    with pytest.raises(ValueError, match="class order"):
        pipe.predict_proba([[1]])


def test_missing_extras_are_recorded_without_importing_tabpfn(monkeypatch):
    def unavailable(module):
        assert module != "tabpfn"
        raise ImportError("do not print private paths")

    monkeypatch.setattr(optional, "import_module", unavailable)
    status = optional.availability(None, None)
    assert set(status) == set(optional.OPTIONS) == {"catboost", "xgboost", "ebm", "tabpfn"}
    assert all(status.values())
    assert "private paths" not in str(status)


def test_checkpoint_mismatch_rejected_before_tabpfn_import(tmp_path):
    path = tmp_path / "checkpoint.ckpt"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum mismatch"):
        optional.make_optional("tabpfn", {}, 13, path, optional.V2_SHA256, None)


@pytest.mark.parametrize("name, constructor, key", [
    ("xgboost", "XGBoost", "random_state"),
    ("catboost", "CatBoost", "random_seed"),
])
def test_phase4_constructor_and_seed(name, constructor, key):
    def build(model, params):
        assert model == constructor and params == optional.OPTIONS[name][0]
        return SimpleNamespace(set_params=lambda **kwargs: kwargs)

    result = optional.make_optional(name, optional.OPTIONS[name][0], 91, None, None,
                                    SimpleNamespace(build_estimator=build))
    assert result == {key: 91}


def test_native_context_round_trip_rechecks_weights(monkeypatch, tmp_path):
    def save(path):
        assert path.suffix == ".tabpfn_fit"
        path.write_bytes(b"unit test context")

    def load(path, device):
        assert device == "cpu"
        return path.read_bytes()

    weights = tmp_path / "local.ckpt"
    weights.write_bytes(b"unit test file")
    digest = optional.file_digest
    with weights.open("rb") as stream:
        expected = digest(stream, "sha256").hexdigest()
    monkeypatch.setattr(optional, "V2_SHA256", expected)
    monkeypatch.setattr(optional.metadata, "version", lambda _: "6.0.6")
    for key, value in optional._OFFLINE.items():
        monkeypatch.setenv(key, value)
    stub = SimpleNamespace(TabPFNClassifier=SimpleNamespace(load_from_fit_state=load))
    monkeypatch.setitem(sys.modules, "tabpfn", stub)
    classifier = optional.make_optional("tabpfn", {}, 3, weights, expected, None)
    classifier.model_ = SimpleNamespace(save_fit_state=save)
    out = tmp_path / "bundle.joblib"
    joblib.dump(classifier, out)
    assert joblib.load(out).model_ == b"unit test context"
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        joblib.load(out)
