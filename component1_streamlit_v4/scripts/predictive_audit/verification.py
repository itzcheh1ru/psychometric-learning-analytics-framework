"""Compare the approved projections and the frozen central application, in memory."""
import json

import numpy as np
from scipy.stats import kurtosis, median_abs_deviation

from app import create_app
from app.services.cognitive_offloading.v5_adapter import V5ResearchAdapter
from ..anonymous_v5 import features, intake, runtime, validation
from ..anonymous_v8.views import META, aligned_views
from ..final_training_intake import SECTION_E_ITEMS
from .margin import probabilities


def projection(package, audit, data):
    dev = package / "development"
    manifest = json.loads(intake._bound(dev / "development_manifest.json", audit["manifest_sha256"]),
                          object_pairs_hook=intake._unique)

    def read(name, keys):
        return intake._derivative(dev, manifest, name, [*META, *keys, *SECTION_E_ITEMS, "co_score"])

    browser = read("browser_20_development.csv", features.INPUT_KEYS)
    full = read("full_68_development.csv", manifest["full_predictors"])
    aligned_views(browser, full, data)
    paired = full.set_index("submission_id").loc[browser.submission_id]
    x = data["X"][:, :44]
    if (len(full) != audit["retained"] or len(browser) != audit["browser_rows"]
            or not np.isfinite(x).all() or not np.all(x[:, 23:28].sum(1) == 1)):
        raise ValueError("Cohort size, completeness or faculty mismatch.")
    # Separately reconstruct each visible count, the two trust terms and f69–71.
    expected = paired[list(features.FEATURE_NAMES[:39])].to_numpy(float)
    visible = np.column_stack((expected[:, 28:33].sum(1), expected[:, 33:39].sum(1)))
    extra = expected[:, 21:23] - visible
    if (extra < 0).any():
        raise ValueError("Unexpected negative count of omitted options.")
    expected[:, 21:23] = visible
    trust = expected[:, 15:17].mean(1)
    scaled = (expected - 1) / 4
    rebuilt = np.column_stack((expected, trust, trust - expected[:, 17], scaled[:, 7:10].mean(1),
                               scaled[:, [10, 11, 6]].mean(1), scaled[:, 12:14].mean(1)))
    if not np.allclose(rebuilt, x, atol=1e-10, rtol=0):
        raise ValueError("Independent survey projection disagrees with browser features.")
    ranks = {str(k): np.linalg.matrix_rank((data["X"] - data["X"].mean(0))[:, :k])
             for k in runtime.WIDTHS}
    return browser[list(features.INPUT_KEYS)], dict(
        centered_ranks=ranks, extra_tool_rows=(extra[:, 0] > 0).sum(),
        extra_task_rows=(extra[:, 1] > 0).sum(), extra_either=(extra > 0).any(1).sum())


def website(package, browser, x):
    """Check all 44 named effects against raw-coordinate coefficients, never log payloads."""
    adapter = V5ResearchAdapter.from_package(package)
    scaler, ridge = adapter.model["scale"], adapter.model["model"]
    effects = (x - scaler.mean_) * (ridge.coef_ / scaler.scale_)
    raw = ridge.intercept_ + effects.sum(1)
    prob = probabilities(raw, adapter.residual_std)
    labels = np.searchsorted(runtime.CUTS, raw)
    client = create_app("development", research=True, component1_package=package).test_client()
    errors = []
    names = features.FEATURE_NAMES[:44]
    for i, answers in enumerate(browser.to_dict("records")):
        response = client.post("/api/component1/predict", json={
            "user_inputs": features._browser_row(answers), "top_factors_count": 44})
        row = response.get_json()
        if (response.status_code != 200 or not row.get("research_demo")
                or row["predicted_category"] != runtime.CLASSES[labels[i]]
                or row["explanation_units"] != "continuous_score_points"):
            raise ValueError("Central research decision mismatch.")
        factors = row["top_contributing_factors"]
        by_name = {f["feature_name"]: f for f in factors}
        if len(factors) != len(names) or set(by_name) != set(names):
            raise ValueError("Missing, extra or duplicated explanation.")
        actual = np.array([by_name[k]["linear_shap_contribution"] for k in names])
        values = np.array([by_name[k]["student_value"] for k in names])
        p = np.array([row["probabilities"][k.lower()] for k in runtime.CLASSES])
        base = row["explanation_base_value"]
        errors.append(dict(score=abs(row["raw_regression_score"] - raw[i]),
                           display=abs(row["continuous_risk_score"] - np.clip(raw[i], 1., 5.)),
                           probability=np.max(abs(p - prob[i])),
                           confidence=abs(row["confidence"] - prob[i, labels[i]]),
                           values=np.max(abs(values - x[i])), effects=np.max(abs(actual - effects[i])),
                           base=abs(base - ridge.intercept_),
                           additivity=abs(base + actual.sum() - row["raw_regression_score"])))
    maximum = {k: np.max([e[k] for e in errors]) for k in errors[0]}
    if not all(np.isfinite(v) and v < 1e-10 for v in maximum.values()):
        raise ValueError("Frozen V5 numerical parity failed.")
    return dict(assessments=len(errors), effects_checked=effects.size, maximum_error=maximum)


def historical(data):
    """Use archived out-of-fold predictions only for the error diagnosis."""
    y, raw, hard, scores = (data[k] for k in ("y", "raw", "baseline", "scores"))
    if not np.array_equal(hard, np.searchsorted(runtime.CUTS, raw)):
        raise ValueError("Archived decisions disagree with the original boundaries.")
    residual = scores - raw
    scale = median_abs_deviation(residual, scale="normal")
    tail = abs(residual - np.median(residual)) > 2.5 * scale
    return dict(validation.confidence_metrics(y, hard, data["prob"]),
                predicted=np.bincount(hard), observed=np.bincount(y),
                adjacent_errors=(abs(y - hard) == 1).sum(), total_errors=(y != hard).sum(),
                score_sd=scores.std(ddof=1), prediction_sd=raw.std(ddof=1),
                residual_sd=residual.std(ddof=1), robust_scale=scale,
                excess_kurtosis=kurtosis(residual, bias=False), tail_count=tail.sum(),
                tail_sse_share=np.square(residual[tail]).sum() / np.square(residual).sum())
