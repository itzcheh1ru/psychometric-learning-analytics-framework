"""Run the bounded V7 comparison in the existing approved local workspace."""
import argparse
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from ..anonymous_v5 import features, intake, runtime, validation
from .evaluation import compare, retention
from .models import FAMILIES, QUESTIONS, questions
from .selection import Fitted, SEARCH, select


def _json(obj):
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False,
                      default=lambda n: n.tolist()).encode()


def _save(path, data):
    # All contents, including checkpoints, remain private. Never load pickled checkpoints.
    tmp = path.with_suffix(path.suffix + ".new")
    with tmp.open("xb") as stream:
        stream.write(data)
    tmp.replace(path)


def _archive(folder, digest):
    inventory = intake._bound(folder / "SHA256SUMS", digest).decode()
    rows = {rel: sha for sha, rel in (line.split("  ", 1) for line in inventory.splitlines())}
    data = []
    for rel in ("private/inputs.npz", "private/oof.npz"):
        payload = intake._bound(folder / rel, rows[rel])
        with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
            data.append(dict(archive))
    return data


def _approved(root, auth_sha, inventory_sha):
    pp1 = root / "8 - PP1"
    v = pp1 / "V5 Approved"
    b, s, g, audit = intake.load_approved(
        v / "development/development_manifest.json", v / "outcome_approval.json",
        v / "training_authorization.json", auth_sha, pp1 / "Phase 2 - Private Preparation")
    data, previous = _archive(pp1 / "V6 Targeted Evaluation", inventory_sha)
    frame = features.build_features(b, 49)
    # Validate the exact held positions in the archived studies. Future training
    # uses the corrected splitter and never inherits this local replay setting.
    rt = replace(runtime.load_runtime(root), archive_replay=True)
    if (len(b) != 376 or len(s) != len(b) or tuple(data["names"]) != features.FEATURE_NAMES
            or not np.array_equal(frame.to_numpy(), data["X"])
            or not np.array_equal(s, data["scores"]) or not np.array_equal(g, data["groups"])
            or not np.array_equal(data["items"].mean(1), s)
            or not np.array_equal(np.searchsorted(runtime.CUTS, s), data["y"])):
        raise ValueError("Approved analytical inputs and archived reference are not aligned.")
    plans, _ = validation._plans(rt, data["y"], g)
    if len(plans) != 6:
        raise ValueError("Original schedule unavailable.")
    for k, (tr, va, splits) in enumerate(plans, 1):
        if len(splits) != 5:
            raise ValueError("Expected five inner splits.")
        if k == 6 and va is None and np.array_equal(tr, np.arange(len(b))):
            continue
        if (not np.array_equal(va, np.flatnonzero(data["fold"] == k))
                or not np.array_equal(np.sort(np.r_[tr, va]), np.arange(len(b)))
                or np.intersect1d(g[tr], g[va]).size):
            raise ValueError("Changed outer fold or overlapping groups.")
    return rt, audit, questions(frame), data, previous, plans


def _explain(rt, model, train, held, seed):
    # Fix which rows are explained without conditioning on outcome or correctness.
    x = held[np.random.default_rng(seed).choice(len(held), size=min(8, len(held)), replace=False)]

    def predict(rows):
        return model.predict(rows)[:, 3] * 100

    def sample(state):
        return rt.package.permutation_attributions(predict, train, x, seed=state,
                                                   n_baselines=16, pairs=6)

    phi, base, output = sample(seed + 11)
    other, second, _ = sample(seed + 23)
    error = max(abs(base + phi.sum(1) - output).max(), abs(second + other.sum(1) - output).max())
    if not np.isfinite(error) or error > 1e-8:
        raise ValueError("SHAP additivity error.")
    return dict(family=model.selected, questions=QUESTIONS, base=base, signed=phi,
                high_probability_percent=output, max_error=error,
                stability=rt.package.attribution_stability(phi, other, base, second))


def _fold(folder, rt, x, data, plan, n, signature):
    path = folder / f"fold-{n}.json"
    tr, va, splits = plan
    if path.exists():
        row = json.loads(intake._bound(path, path.with_suffix(".sha256").read_text().strip()))
        if row["signature"] != signature or row["fold"] != n:
            raise ValueError("Foreign checkpoint.")
        return row
    training, items = x[tr], data["items"][tr]
    selection = select(rt, training, items, data["groups"][tr], splits)
    model = Fitted(selection, training, items)
    held = {key: model.predict(x[va], key) for key in (*FAMILIES, "blend")}
    result = dict(signature=signature, fold=n, fitting=selection, held=held,
                  screens={key: m.view.selected for key, m in model.models.items()},
                  shap=_explain(rt, model, training, x[va], runtime.SEED + n))
    _save(path, _json(result))
    _save(path.with_suffix(".sha256"), runtime.sha(path).encode())
    return result


def _run(root, folder, auth_sha, inventory_sha):
    folder = folder.expanduser().resolve()
    if (folder.is_relative_to(intake.REPO_ROOT.resolve())
            or any((d / ".git").exists() for d in (folder, *folder.parents))):
        raise ValueError("Use a new private directory outside Git.")
    rt, audit, x, data, previous, plans = _approved(root, auth_sha, inventory_sha)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if folder.stat().st_mode & 0o077:
        raise ValueError("The output folder must be private to the current user.")
    protocol = dict(
        version=1, scope="exploratory submission-level internal CV only", audit=audit,
        inventory=inventory_sha, runtime_sources=rt.sources, cuts=runtime.CUTS,
        sources={p.name: runtime.sha(p) for p in Path(__file__).parent.glob("*.py")},
        fold_digest=hashlib.sha256(data["fold"].astype("<i8").tobytes()).hexdigest(),
        search=SEARCH, seed=runtime.SEED, selection="mean inner macro F1, then accuracy, then log score",
        retention="V6 criterion: +2pp F1, lower paired bound >0, no accuracy loss, recalls within -5pp",
        max_trials=7, bootstrap_draws=5000, feature_groups=QUESTIONS)
    key = hashlib.sha256(_json(protocol)).hexdigest()
    header = folder / "protocol.json"
    if header.exists():
        if runtime.sha(header) != key:
            raise ValueError("Changed input or source. Do not mix experiment runs.")
    elif any(folder.iterdir()):
        raise ValueError("Output folder is not empty.")
    else:
        _save(header, _json(protocol))
    out = {k: np.full((len(x), 5), np.nan) for k in (*FAMILIES, "blend", "v7_selection")}
    shap, selected = [], []
    for n, plan in enumerate(plans[:-1], 1):
        rec = _fold(folder, rt, x, data, plan, n, key)
        va = plan[1]
        for k, values in rec["held"].items():
            out[k][va] = values
        selected.append(rec["fitting"]["selected"])
        out["v7_selection"][va] = out[selected[-1]][va]
        shap.append(rec["shap"])
        print(f"Outer fold {n} complete. Inner selection: {selected[-1]}", flush=True)
    out.update(v5_ridge=np.c_[data["baseline"], data["prob"]],
               v5_selection=np.c_[data["v5_selection"], data["selprob"]],
               v6_selection=previous["v6_selection"], v6_augmented=previous["augmented"])
    results = compare(data["y"], data["groups"], data["fold"], out)
    verdict = retention(results)
    phi = np.vstack([a["signed"] for a in shap])
    summary = dict(protocol=key, metrics=results, selection=selected, retention=verdict,
                   shap=dict(units="High probability percentage points", n=len(phi),
                             mean_abs=dict(zip(QUESTIONS, np.abs(phi).mean(0).tolist())),
                             max_error=max(a["max_error"] for a in shap),
                             stability=[a["stability"] for a in shap]))
    if verdict["retain_v7"] and not (folder / "inactive.joblib").exists():
        # One refit using the development-only inner schedule, never outer estimates.
        selection = select(rt, x, data["items"], data["groups"], plans[-1][2])
        dest = folder / "inactive.joblib"
        _save(folder / "refit.json", _json(selection))
        stream = io.BytesIO()
        joblib.dump(Fitted(selection, x, data["items"]), stream)
        _save(dest, stream.getvalue())
    _save(folder / "results.json", _json(summary))
    print(json.dumps(verdict))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--v6-inventory-sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    with threadpool_limits(1):
        _run(args.research_root.expanduser().resolve(), args.output,
             os.environ.get("V5_AUTH_SHA256"), args.v6_inventory_sha256)


if __name__ == "__main__":
    main()
