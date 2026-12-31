"""Descriptive alignment of original questionnaire responses with the six outcomes.

No re-scoring, model fitting, individual flags or changes to eligibility. Question
numbers always refer to the original survey, not the order of the web interface.
"""

import numpy as np
from scipy.stats import rankdata

from ..anonymous_v5.features import FEATURE_NAMES
from ..anonymous_v5.runtime import SEED


PREDICTORS = (*range(1, 10), 20, 22, 30, 33)
OUTCOMES = tuple(range(10, 16))
# Fixed content hypotheses, not pairs selected by strength. Memory (Q10) has
# no direct counterpart. Effort reviewing AI answers is distinct from avoidance.
PAIRS = ((22, 11, -1), (5, 12, -1), (7, 13, -1), (20, 14, 1), (9, 15, -1))
TENSIONS = ((2, 30), (5, 12), (7, 13), (9, 14))


def _unit_ranks(a):
    r = rankdata(a, method="average", axis=-2)
    r -= r.mean(axis=-2, keepdims=True)
    norm = np.linalg.norm(r, axis=-2, keepdims=True)
    if (norm == 0).any():
        raise ValueError("Undefined rank correlation for a constant item.")
    return r / norm


def _matches(rho):
    """Positive orientation means stronger alignment in the hypothesized direction."""
    result = []
    for q, item, sign in PAIRS:
        row = sign * rho[..., PREDICTORS.index(q), :]
        aligned = row[..., OUTCOMES.index(item)]
        others = (row.sum(axis=-1) - aligned) / (len(OUTCOMES) - 1)
        result.append(np.stack([aligned, others, aligned - others], axis=-1))
    return np.stack(result, axis=-2)


def _style(q):
    # Compare only agreement scales. Do not equate frequency codes with agreement.
    metrics = {}
    for name, keys in (("website", (*range(2, 10), 30, 33)), ("outcome", OUTCOMES)):
        a = np.column_stack([q[i] for i in keys])
        metrics[name + "_midpoint"] = (a == 3).mean(axis=1)
        metrics[name + "_endpoint"] = ((a == 1) | (a == 5)).mean(axis=1)
        # Q30 and Q33 are not adjacent to Q9 in the source survey.
        block = a[:, :8] if name == "website" else a
        metrics[name + "_adjacent_equal"] = (np.diff(block, axis=1) == 0).mean(axis=1)
    high_a, high_b = (np.column_stack([q[p[j]] >= 4 for p in TENSIONS]) for j in (0, 1))
    metrics["coendorsement"] = (high_a & high_b).mean(axis=1)
    chance = float((high_a.mean(0) * high_b.mean(0)).mean())
    return metrics, chance


def _scope(q, rng, draws):
    x = np.column_stack([q[i] for i in PREDICTORS])
    items = np.column_stack([q[i] for i in OUTCOMES])
    rho = _unit_ranks(x).T @ _unit_ranks(items)
    matches = _matches(rho)
    style, chance = _style(q)
    rows = np.column_stack(list(style.values()))
    samples = []
    # Intake guarantees a unique submission group per row for this archive.
    # Re-rank tied ordinal responses in each replicate. Keep memory bounded.
    for start in range(0, draws, 50):
        idx = rng.integers(len(x), size=(min(50, draws - start), len(x)))
        corr = _unit_ranks(x[idx]).transpose(0, 2, 1) @ _unit_ranks(items[idx])
        samples.append(np.column_stack([_matches(corr).mean(1), rows[idx].mean(1)]))
    estimates = dict(zip(("matched", "other", "specificity", *style), [
        *matches.mean(0).tolist(), *rows.mean(0).tolist()]))
    return dict(n=len(x), spearman=rho.tolist(), pairs=matches.tolist(),
                mean=estimates, coendorsement_independent_marginals=chance), np.vstack(samples)


def summarize(data):
    """Use only caller-authenticated, aligned V6 arrays. Return aggregate data."""
    x, items, groups, cohort = (np.asarray(data[k]) for k in ("X", "items", "groups", "cohort"))
    n = len(x)
    if (tuple(data["names"]) != FEATURE_NAMES or x.shape != (n, len(FEATURE_NAMES))
            or items.shape != (n, 6) or groups.shape != (n,) or len(np.unique(groups)) != n
            or cohort.shape != (n,) or not np.isin(cohort, [0, 1, 2]).all()
            or min((cohort == c).sum() for c in (0, 1)) < 50
            or not np.array_equal(items.mean(axis=1), data["scores"])):
        raise ValueError("Require aligned, unique submission groups and two substantial collections.")
    q = {int(field[1:field.index("_")]): x[:, i]
         for i, field in enumerate(FEATURE_NAMES) if field.startswith("Q")}
    q.update(zip(OUTCOMES, items.T))
    if not all(np.isin(q[k], range(1, 6)).all() for k in (*PREDICTORS, *OUTCOMES)):
        raise ValueError("Unexpected ordinal response outside the approved coding.")
    rng = np.random.default_rng(SEED + 901)
    reports, reps = {}, {}
    for key, mask in (("all", np.ones(n, bool)), ("earlier", cohort == 0), ("pattern", cohort == 1)):
        row, draws = _scope({k: v[mask] for k, v in q.items()}, rng, 2000)
        names = row["mean"]
        row["interval95"] = dict(zip(names, np.percentile(draws, [2.5, 97.5], axis=0).T.tolist()))
        reports[key], reps[key] = row, draws
    differences = reps["pattern"] - reps["earlier"]
    return dict(
        seed=SEED + 901, bootstrap_draws=2000,
        predictor_order=list(PREDICTORS), outcome_order=list(OUTCOMES),
        pairs=[list(p) for p in PAIRS], pair_columns=["matched", "other", "specificity"],
        coendorsement_pairs=[list(p) for p in TENSIONS], scopes=reports,
        pattern_minus_earlier={
            "mean": {k: reports["pattern"]["mean"][k] - reports["earlier"]["mean"][k] for k in names},
            "interval95": dict(zip(names, np.percentile(differences, [2.5, 97.5], axis=0).T.tolist()))},
        interpretation=[
            "Matched signs orient Spearman correlations. No website question directly asks about Q10 memory reliance.",
            "Specificity is matched rho minus mean rho for the same predictor against the other five items.",
            "Q5 and Q9 have semantic overlap with the outcome. Association is not independent predictive evidence.",
            "Coendorsement is mean joint agreement (both >=4) across four tensions. Compare products of marginals.",
            "Related behaviors can coexist. Rating styles do not prove invalidity, intent or participant identity.",
            "2000 submission bootstrap replicates. Descriptive intervals, no multiplicity adjustment.",
            "Case mix may differ. The small later cohort enters only the pooled analysis. All submissions retained.",
        ],
    )
