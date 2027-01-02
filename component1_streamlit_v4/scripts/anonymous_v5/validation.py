"""Grouped nested validation. No outer labels enter search, calibration or blending."""
from collections import defaultdict
from hashlib import sha256

import numpy as np
from sklearn.metrics import log_loss

from .features import FEATURE_NAMES, build_features
from .models import fit, schedule
from .runtime import BLEND, CUTS, HEADS, SEED, WIDTHS


def _trial(rt, family, params, x, scores, y, groups, splits):
    evaluated = []
    for tr, va in splits:
        entry = fit(rt, family, params, x.iloc[tr], scores[tr], y[tr], groups[tr])
        hard, prob, value = rt.package.score_entry(entry, x.iloc[va])
        true = y[va]
        row = dict(indices=va, prob=prob, score=value,
                   macro_f1=rt.search.models.macro_f1(true, hard),
                   high_recall=float((hard[true == 2] == 2).mean()),
                   log_loss=float(log_loss(true, prob, labels=[0, 1, 2])))
        if family in HEADS:
            row["heads"] = entry["estimator"].predict_head_probabilities(x.iloc[va])
        evaluated.append(row)
    return rt.search.models.Trial({"parameters": params, "family": family}, evaluated)


def _tune(rt, x, scores, y, groups, splits, blend):
    """Screen all families, then propose a bounded number of points per view."""
    policy = rt.policy
    def evaluate(name, parameters):
        return _trial(rt, name, parameters, x, scores, y, groups, splits)

    trials = {name: [evaluate(name, pool[0])] for name, pool in rt.pools.items()}
    ranking = sorted(trials, key=lambda n: trials[n][0].rank(), reverse=True)
    top = trials[ranking[0]][0].mean_f1
    for position, family in enumerate(ranking[:2]):
        history, pool = trials[family], rt.pools[family]
        if len(pool) == 1 or top - history[0].mean_f1 > policy["challenger_screening_margin"]:
            continue
        budget = policy["challenger_followups" if position else "leader_followups"]
        vectors = rt.search._proposal_vectors([{"parameters": p} for p in pool])
        used, stalls = [0], 0
        for _ in range(min(budget, len(pool) - 1)):
            values = [trial.mean_f1 for trial in history]
            j = rt.search.optimization.expected_improvement(vectors, used, values)
            used.append(j)
            proposed = evaluate(family, pool[j])
            history.append(proposed)
            stalls = 0 if proposed.mean_f1 - max(values) >= policy["minimum_macro_f1_gain"] else stalls + 1
            if stalls >= policy["consecutive_stall_limit"]:
                break
    if blend:
        trials[BLEND] = [evaluate(BLEND, {})]
    return {name: max(rows, key=lambda r: r.rank()) for name, rows in trials.items()}, {
        name: [rt.search._rank_report(t) for t in rows] for name, rows in trials.items()
    }


def _explain(rt, entry, train, held, seed):
    if not train.index.intersection(held.index).empty:
        raise ValueError("Training and explanation rows overlap.")
    if entry["metadata"]["family"] not in ("ridge", "elastic_net"):
        # Phase 7 uses the complete calibrated probability function, in percentage points.
        return rt.package.fold_explanation(entry, train, held, seed)
    rng = np.random.default_rng(seed)
    sample = held.iloc[rng.choice(len(held), min(len(held), 4), replace=False)]
    phi, base, repeat, other, output = rt.package._linear_shap(entry, train, sample, rng)
    err = max(float(np.max(abs(ref + v.sum(axis=1) - output)))
              for ref, v in ((base, phi), (other, repeat)))
    if not np.isfinite(err) or err > 1e-8:
        raise ValueError("Linear SHAP additivity failure.")
    return {"method": "exact_interventional_linear", "output_units": "continuous_score_points",
            "explained_cases": len(sample), "training_reference_cases": len(train),
            "maximum_additivity_error": err,
            "mean_absolute_contribution": dict(zip(train.columns, np.abs(phi).mean(axis=0).tolist())),
            "mean_signed_contribution": dict(zip(train.columns, phi.mean(axis=0).tolist())),
            "within_model_reference_stability": rt.package.attribution_stability(phi, repeat, base, other)}


def confidence_metrics(y, hard, probabilities):
    """Use the same eight bins for the displayed decision and the probability mode."""
    mode = probabilities.argmax(axis=1)
    result = {"decisions_different_from_mode": int((hard != mode).sum())}
    for name, decision in (("assigned", hard), ("top", mode)):
        confidence = probabilities[np.arange(len(y)), decision]
        gap = confidence - (decision == y)
        bins = np.minimum((8 * confidence).astype(int), 7)
        result[name + "_ece_8"] = float(np.abs(np.bincount(bins, weights=gap)).sum() / len(y))
    return result


def _metrics(rt, records, y, scores):
    positions = np.concatenate([r[0] for r in records])
    if not np.array_equal(np.sort(positions), np.arange(len(y))):
        raise ValueError("Incomplete or duplicate outer predictions.")
    order = positions.argsort()
    hard = np.concatenate([r[1] for r in records])[order]
    probs = np.concatenate([r[2] for r in records])[order]
    values = (np.concatenate([r[3] for r in records])[order]
              if all(r[3] is not None for r in records) else None)
    metrics = rt.search.models.base.metrics(y, hard, probs, probs, values, scores)
    # The Phase 3 reporting helper expects a second probability stream. V5
    # retains only evaluated probabilities and makes no uncalibrated claim.
    metrics.pop("uncalibrated_log_loss")
    metrics.update(confidence_metrics(y, hard, probs))
    per_fold = [rt.search.models.macro_f1(y[idx], cls) for idx, cls, _, _ in records]
    metrics.update(coverage=1., n=len(y), medium_risk_recall=metrics["per_class_recall"][1],
                   outer_macro_f1=per_fold, outer_macro_f1_sd=float(np.std(per_fold, ddof=1)))
    metrics["exceeds_95_percent_internal_targets"] = all(
        metrics[k] > .95 for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1"))
    return metrics


def _plans(rt, y, groups):
    outer = schedule(rt, y, groups, SEED)
    plans = []
    # Local inner indices always refer to the current outer training rows.
    for i, (tr, va) in enumerate([*outer, (np.arange(len(y)), None)]):
        inner = schedule(rt, y[tr], groups[tr], SEED + (1000 if va is None else i + 1))
        plans.append((tr, va, inner))
    # If even one nested meta-training set cannot support grouped OOF predictions,
    # omit the blend from every comparison, never omit individual observations.
    for tr, _, inner in plans:
        # Blending runs on inner training rows and the whole outer/refit partition.
        for rows in [tr, *(tr[a] for a, _ in inner)]:
            try:
                schedule(rt, y[rows], groups[rows], SEED + 9000, maximum=3)
            except ValueError:
                return plans, False
    return plans, True


def nested_validation(rt, browser, scores, groups):
    """Return aggregate internal results and an inactive refit chosen by inner folds."""
    if rt.archive_replay:
        raise ValueError("Historical schedules are restricted to archive replay.")
    x = build_features(browser, 49).reset_index(drop=True)
    scores, groups = np.asarray(scores, float), np.asarray(groups)
    if (scores.shape != (len(x),) or groups.shape != scores.shape
            or not np.isfinite(scores).all() or (scores < 1).any() or (scores > 5).any()
            or not np.allclose(scores * 6, np.rint(scores * 6), atol=1e-8, rtol=0)):
        raise ValueError("Require aligned groups and valid six-item means.")
    y = rt.search.models._classes(scores, CUTS)
    plans, blend = _plans(rt, y, groups)
    results, folds, explanations = defaultdict(list), [], []
    skipped = dict(rt.skipped)
    if not blend:
        skipped[BLEND] = "Insufficient group/class support for nested meta-training."
    for i, (tr, va, inner) in enumerate(plans):
        chosen, searches = {}, {}
        for width in WIDTHS:
            tuned, details = _tune(rt, x.iloc[tr, :width], scores[tr], y[tr], groups[tr], inner, blend)
            searches[str(width)] = details
            for family, trial in tuned.items():
                chosen[f"{width}/{family}"] = (width, trial)
        winner = max(chosen, key=lambda key: chosen[key][1].rank())
        log = {"inner_folds": len(inner), "selected": winner, "trials": searches}
        for key, (width, trial) in chosen.items():
            if va is None and key != winner:
                continue
            train = x.iloc[tr, :width]
            entry = fit(rt, trial.spec["family"], trial.spec["parameters"], train,
                        scores[tr], y[tr], groups[tr], trial)
            if va is None:
                final, refit = entry, log
                break
            held = x.iloc[va, :width]
            prediction = (va, *rt.package.score_entry(entry, held))
            results[key].append(prediction)
            if key == winner:
                results["nested_selection"].append(prediction)
                explanations.append({"fold": i + 1, "candidate": key,
                                     **_explain(rt, entry, train, held, SEED + i)})
        if va is not None:
            folds.append({**log, "held_count": len(va),
                          "held_positions_sha256": sha256(va.astype("<i8").tobytes()).hexdigest()})
    if any(len(rows) != len(folds) for rows in results.values()):
        raise ValueError("Every candidate must use the same outer folds.")
    report = {"method": "submission_level_internal_cv", "independent_validation": False,
              "split_policy": "stratified_singletons_or_seeded_group_codes_v2",
              "participant_identity_verified": False, "seed": SEED, "outer_folds": len(folds),
              "max_inner_folds": 5, "groups": int(len(np.unique(groups))), "folds": folds,
              "skipped": skipped, "refit_selection": refit,
              "primary_estimate": "nested_selection", "class_order": ["Low", "Medium", "High"],
              "selection": "Inner mean native macro F1, High recall, then lower log loss before calibration",
              "metrics": {name: _metrics(rt, rows, y, scores) for name, rows in results.items()}}
    return final, report, explanations

