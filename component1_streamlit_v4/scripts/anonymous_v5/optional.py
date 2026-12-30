"""Optional classifiers for private, offline V5 runs. No package or model downloads."""

from hashlib import file_digest
from importlib import import_module, metadata
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from sklearn.base import BaseEstimator, ClassifierMixin


# The archived local comparison used this public, pretrained v2 classifier.
# Do not accept a fitted experiment artifact or deserialize arbitrary checkpoints.
V2_SHA256 = "cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49"
_OFFLINE = dict(TABPFN_DISABLE_TELEMETRY="1", TABPFN_NO_BROWSER="1",
                HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
OPTIONS = {
    "catboost": [
        dict(iterations=55, depth=depth, learning_rate=.07, l2_leaf_reg=5., rsm=.8, subsample=.8)
        for depth in (3, 2)
    ],
    "xgboost": [
        dict(n_estimators=55, max_depth=depth, learning_rate=.07, reg_lambda=3.,
             min_child_weight=4, subsample=.8, colsample_bytree=.75)
        for depth in (2, 3)
    ],
    "ebm": [dict(max_rounds=120, max_leaves=leaves, learning_rate=.025) for leaves in (3, 2)],
    "tabpfn": [dict(n_estimators=2)],
}


class _OfflineError(ValueError):
    """An input error safe for the aggregate availability report."""


def _check_weights(weights, weights_sha256):
    if weights is None or weights_sha256 is None:
        raise _OfflineError("TabPFN requires explicit local weights and their trusted SHA-256.")
    path = Path(weights)
    if path.is_symlink() or not path.is_file() or weights_sha256 != V2_SHA256:
        raise _OfflineError("Expected the trusted local TabPFN v2 classifier.")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != V2_SHA256:
            raise _OfflineError("Local TabPFN v2 weight checksum mismatch.")
    if metadata.version("tabpfn") != "6.0.6":
        raise _OfflineError("The offline TabPFN adapter requires tabpfn 6.0.6.")
    if any(k in sys.modules for k in ("tabpfn", "tabpfn_common_utils", "huggingface_hub")):
        if any(os.environ.get(k) != v for k, v in _OFFLINE.items()):
            raise _OfflineError("Start a fresh process with offline settings before importing TabPFN.")
    os.environ.update(_OFFLINE)
    return path.resolve()


def availability(weights: Path | None, weights_sha256: str | None) -> dict[str, str]:
    """Give a reason for every unavailable candidate, without loading model weights."""
    checks = {"catboost": ("catboost", "CatBoostClassifier"),
              "xgboost": ("xgboost", "XGBClassifier"),
              "ebm": ("interpret.glassbox", "ExplainableBoostingClassifier"),
              "tabpfn": ("tabpfn", "TabPFNClassifier")}
    result = {}
    for name, (module, classifier) in checks.items():
        try:
            if name == "tabpfn":
                _check_weights(weights, weights_sha256)
            getattr(import_module(module), classifier)
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as exc:
            # Never copy local filesystem paths from dependency errors into a report.
            result[name] = (str(exc) if isinstance(exc, _OfflineError)
                            else f"{module} unavailable ({type(exc).__name__})")
        else:
            result[name] = ""
    return result


def make_optional(name, params, seed, weights, weights_sha256, phase4_models):
    """Return an unfitted classifier. Preprocessing and calibration belong to the caller."""
    if name in ("xgboost", "catboost"):
        family, key = (("CatBoost", "random_seed") if name == "catboost"
                       else ("XGBoost", "random_state"))
        return phase4_models.build_estimator(family, params).set_params(**{key: seed})
    if name == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier

        return ExplainableBoostingClassifier(
            interactions=0, n_jobs=1, random_state=seed, validation_size=0,
            outer_bags=1, early_stopping_rounds=0, **params,
        )
    if name != "tabpfn":
        raise ValueError("Unknown optional V5 classifier.")
    path = _check_weights(weights, weights_sha256)
    return LocalTabPFN(path, weights_sha256, seed, **params)


def _offline_classifier(path, seed, n_estimators):
    from tabpfn import TabPFNClassifier
    from tabpfn.base import ClassifierModelSpecs
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import load_model_criterion_config

    # Passing a filename straight to fit() enables its automatic-download fallback.
    models, _, configs, inference = load_model_criterion_config(
        model_path=path, which="classifier", version="v2", download_if_not_exists=False,
        check_bar_distribution_criterion=False, cache_trainset_representation=False,
    )
    spec = ClassifierModelSpecs(models[0], configs[0], inference)
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, model_path=spec, device="cpu", fit_mode="fit_preprocessors",
        random_state=seed, n_estimators=n_estimators,
    )


class LocalTabPFN(ClassifierMixin, BaseEstimator):
    """Keep the sensitive native training context inside the private fitted pipeline."""

    def __init__(self, weights, weights_sha256, seed, n_estimators=2):
        self.weights = weights
        self.weights_sha256 = weights_sha256
        self.seed = seed
        self.n_estimators = n_estimators

    def fit(self, X, y):
        path = _check_weights(self.weights, self.weights_sha256)
        model = _offline_classifier(path, self.seed, self.n_estimators)
        model.fit(X, y)
        # The native serializer stores constructor arguments in JSON. Retain
        # the verified local filename instead of its in-memory torch model.
        model.model_path = str(path)
        self.model_ = model
        self.classes_ = model.classes_
        self.n_features_in_ = model.n_features_in_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    def __getstate__(self):
        state = vars(self).copy()
        model = state.pop("model_", None)
        if model is not None:
            with TemporaryDirectory() as folder:
                path = Path(folder) / "context.tabpfn_fit"
                model.save_fit_state(path)
                state["_context"] = path.read_bytes()
        return state

    def __setstate__(self, state):
        context = state.pop("_context", None)
        vars(self).update(state)
        if context is not None:
            _check_weights(self.weights, self.weights_sha256)
            from tabpfn import TabPFNClassifier

            with TemporaryDirectory() as folder:
                path = Path(folder) / "context.tabpfn_fit"
                path.write_bytes(context)
                self.model_ = TabPFNClassifier.load_from_fit_state(path, device="cpu")
