"""Bounded V8 paired study. Retain the V5 authorization and frozen V6/V7 schedule."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ..anonymous_v5 import intake, runtime
from ..anonymous_v7.__main__ import _approved, _json, _save
from ..anonymous_v7.evaluation import _intervals, _statistics, _weights, compare
from .transfer import ALPHA, DIRECT, SOFT_WEIGHT, evaluate_fold
from .uncertainty import summarize
from .views import CONTEXT, EXTRA, NATIVE, verified_views


def paired_scores(data, predictions, draws=5000):
    """Intervals refer to observed held predictions, conditional on the fixed splits."""
    w = _weights(data["groups"], data["fold"], draws).astype(float)
    y, s = data["y"], data["scores"]

    def sample(mat):
        counts = np.eye(9)[3 * y + mat[:, 0].astype(int)]
        sq = (s - mat[:, 4]) ** 2
        return _statistics(w @ counts), np.sqrt((w @ sq) / w.sum(1))

    base, ref = sample(predictions["browser"])
    result = {}
    for k, mat in predictions.items():
        if mat.shape[1] < 5:
            continue
        error = mat[:, 4] - s
        if not np.isfinite(error).all():
            raise ValueError("Missing held score.")
        stats, rmse = sample(mat)
        correct = mat[:, 0] == y
        original = predictions["browser"][:, 0] == y
        result[k] = dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.mean(error ** 2))),
                         paired_rmse_delta95=np.percentile(rmse - ref, [2.5, 97.5]).tolist(),
                         paired_class_delta95=_intervals(stats - base),
                         gained=int((correct & ~original).sum()), lost=int((original & ~correct).sum()))
    return result


def _checkpoint(path, signature, execute):
    if path.exists():
        saved = json.loads(intake._private(path).read_bytes())
        payload = saved["payload"]
        if (payload["protocol"] != signature
                or hashlib.sha256(_json(payload)).hexdigest() != saved["digest"]):
            raise ValueError("Changed or incompatible fold checkpoint.")
        return payload["result"]
    payload = dict(protocol=signature, result=execute())
    _save(path, _json(dict(payload=payload, digest=hashlib.sha256(_json(payload)).hexdigest())))
    return payload["result"]


def run(root, folder, auth_sha, inventory_sha):
    folder = folder.resolve()
    if (folder.is_relative_to(intake.REPO_ROOT.resolve())
            or any((d / ".git").exists() for d in (folder, *folder.parents))):
        raise ValueError("Use a private output directory outside Git.")
    rt, audit, _, data, previous, plans = _approved(root, auth_sha, inventory_sha)
    views = verified_views(root, audit, data)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_mode & 0o077:
        raise ValueError("A private output folder is required.")
    pkg = Path(__file__).parent
    protocol = dict(
        scope="Exploratory anonymous internal validation. No student deployment.",
        audit=audit, inventory=inventory_sha, seed=runtime.SEED, runtime=rt.sources,
        sources={str(p.relative_to(pkg.parent)): runtime.sha(p)
                 for q in (pkg, pkg.parent / "anonymous_v7") for p in q.glob("*.py")},
        fold_digest=hashlib.sha256(data["fold"].astype("<i8").tobytes()).hexdigest(),
        cutoffs=runtime.CUTS, alpha=ALPHA, soft_weight=SOFT_WEIGHT, bootstrap=5000,
        inputs=dict(common=NATIVE, extra_attitudes=EXTRA, extra_context=CONTEXT),
        choice="Distill only when teacher and student each reduce inner OOF RMSE by at least 1%.",
        contrasts="Teacher and cross-fitted student vs paired proxy-screened browser. V5 is contextual.")
    header = folder / "protocol.json"
    signature = hashlib.sha256(_json(protocol)).hexdigest()
    if header.exists():
        if runtime.sha(header) != signature:
            raise ValueError("Research inputs, configuration or source changed.")
    elif any(folder.iterdir()):
        raise ValueError("Expected an empty output directory.")
    else:
        _save(header, _json(protocol))

    y = data["y"]
    out = {k: np.full((len(y), 5), np.nan) for k in (*DIRECT, "distilled", "conditional")}
    selections = []
    for n, plan in enumerate(plans[:-1], 1):
        row = _checkpoint(folder / f"fold-{n}.json", f"{signature}/{n}",
                          lambda: evaluate_fold(rt, views, data, plan))
        held = plan[1]
        for key in (*DIRECT, "distilled"):
            out[key][held] = row["held"][key]
        out["conditional"][held] = out[row["selected"]][held]
        selections.append({"fold": n, "policy": row["selected"], "inner_rmse": row["inner_rmse"]})
        print(f"Verified V8 outer fold {n} of 5", flush=True)
    out.update(v5_ridge=np.c_[data["baseline"], data["prob"], data["raw"]],
               v5_selection=np.c_[data["v5_selection"], data["selprob"]],
               v6_selection=previous["v6_selection"][:, :4])
    metrics = compare(y, data["groups"], data["fold"], out)
    results = dict(protocol=signature, metrics=metrics, score_comparison=paired_scores(data, out),
                   conditional_choices=selections, uncertainty=summarize(data),
                   deployable=False, independent_validation=False)
    _save(folder / "results.json", _json(results))
    for k, row in metrics.items():
        print(k, *(f"{row[j]:.4f}" for j in ("accuracy", "macro_precision", "macro_recall", "macro_f1")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v6-inventory-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(1):
        run(args.research_root.expanduser().resolve(), args.output.expanduser(),
            os.environ.get("V5_AUTH_SHA256"), args.v6_inventory_sha256)


if __name__ == "__main__":
    main()
