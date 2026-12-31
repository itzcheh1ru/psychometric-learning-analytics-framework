"""Match approved rows by ID, then discard administrative and reference columns."""
import json

import numpy as np
import pandas as pd

from ..anonymous_v5 import features, intake
from ..final_training_intake import SECTION_E_ITEMS

# Q5, Q8, Q9 can resemble reverse-framed outcome items. Remove these from BOTH
# diagnostics, with all dependent composites. Q19 mentions dependence directly.
# Retain observed adoption / delegation frequency, distinct from rating Q10–15.
NATIVE = tuple(features.FEATURE_NAMES[i] for i in (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, *range(23, 27), *range(28, 39)))
EXTRA = (
    "Q16_ai_improves_learning", "Q17_ai_confidence", "Q18_ai_efficiency",
    "Q23_pu_improves_understanding", "Q24_pu_complete_effectively", "Q25_pu_productivity",
    "Q26_pu_useful_for_goals", "Q27_pu_learn_difficult_topics", "Q28_trust_reliable_info",
    "Q29_trust_consistent", "Q31_trust_explanations", "Q32_trust_clear_explanations",
    "Q39_feel_capable", "Q40_feel_confident", "Q41_more_capable_after",
    "Q42_more_confident_after", "Q43_approach_challenging",
)
PURPOSES = ("purpose_understanding_concepts", "purpose_assignment_preparation",
            "purpose_exam_preparation", "purpose_writing_improvement",
            "purpose_summarising_content", "purpose_generating_ideas")
COUNTS = ("count_tools_used", "count_tasks_delegated", "count_purposes")
CONTEXT = (*PURPOSES, "other_tools_count", "other_tasks_count", "other_purposes_count")
META = ("submission_id", "submission_provenance", "fold_group")


def aligned_views(browser, full, data):
    ids = browser.submission_id
    if (not full.submission_id.is_unique or not ids.is_unique or not ids.isin(full.submission_id).all()
            or not browser.columns.is_unique or not full.columns.is_unique):
        raise ValueError("Invalid or incomplete matched projection.")
    paired = full.set_index("submission_id").loc[ids].reset_index(drop=True)
    if not paired[list(META[1:])].equals(browser[list(META[1:])].reset_index(drop=True)):
        raise ValueError("Metadata mismatch.")
    for frame in (browser, paired):
        if (not np.array_equal(frame[list(SECTION_E_ITEMS)].to_numpy(float), data["items"])
                or not np.allclose(frame.co_score.to_numpy(float), data["scores"], rtol=0, atol=1e-10)):
            raise ValueError("Outcome mismatch.")
    native = pd.DataFrame(data["X"], columns=features.FEATURE_NAMES)
    if not np.array_equal(native[list(NATIVE)].to_numpy(), paired[list(NATIVE)].to_numpy(float)):
        raise ValueError("Shared responses do not match.")
    survey = paired[list(EXTRA)].to_numpy(float)
    purpose = paired[list(PURPOSES)].to_numpy(float)
    # Retain information about non-browser options without duplicating native counts.
    counts = paired[list(COUNTS)].to_numpy(float)
    visible = np.column_stack([native.count_tools_used, native.count_tasks_delegated, purpose.sum(1)])
    other = counts - visible
    if (not np.isin(survey, range(1, 6)).all() or not np.isin(purpose, (0, 1)).all()
            or not np.isfinite(other).all() or (other < 0).any() or (other != np.rint(other)).any()):
        raise ValueError("Unexpected extra response encoding.")
    main = native[list(NATIVE)].to_numpy(float)
    context = np.column_stack([purpose, other])
    return {"browser": main, "attitudes": np.column_stack([main, survey]),
            "context": np.column_stack([main, context]),
            "teacher": np.column_stack([main, survey, context])}


def verified_views(root, audit, data):
    """Call only after the original V5/V7 approved intake has validated the roster."""
    d = root / "8 - PP1" / "V5 Approved" / "development"
    manifest = json.loads(intake._bound(d / "development_manifest.json", audit["manifest_sha256"]),
                          object_pairs_hook=intake._unique)
    fields = manifest["full_predictors"]
    if (len(set(fields)) != 68 or len(fields) != 68 or manifest["target_items"] != list(SECTION_E_ITEMS)
            or manifest["target_column"] != "co_score" or manifest["holdout_defined"]):
        raise ValueError("Unexpected full derivative scope.")

    def read(name, schema):
        return intake._derivative(d, manifest, name, [*META, *schema, *SECTION_E_ITEMS, "co_score"])

    full = read("full_68_development.csv", fields)
    b = read("browser_20_development.csv", features.INPUT_KEYS)
    if len(full) != audit["retained"] or len(b) != audit["browser_rows"]:
        raise ValueError("The approved paired cohort changed.")
    return aligned_views(b, full, data)
