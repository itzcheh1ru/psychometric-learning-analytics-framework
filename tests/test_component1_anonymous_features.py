"""Contract checks use software inputs only. No estimators are loaded or fitted."""

import json

import numpy as np
import pandas as pd
import pytest

from app.services.cognitive_offloading.integration_service import METADATA_FILE
from app.services.cognitive_offloading.ordinal_adapter import (
    _BrowserFeatureTransform,
    _browser_profile_names,
)
from component1_streamlit_v4.scripts.anonymous_v5.features import (
    FEATURE_NAMES,
    INPUT_KEYS,
    build_features,
)
from component1_streamlit_v4.scripts.evaluate_independent_cohort import (
    SECTION_E_REFERENCE_KEYS,
    VALID_DEGREE_FIELDS,
    VALID_TASKS,
    VALID_TOOLS,
)


@pytest.fixture
def browser():
    return {
        **dict.fromkeys(INPUT_KEYS, 3),
        "degree_field": "Engineering", "tools_used": ["ChatGPT", "Perplexity AI"],
        "tasks_delegated": ["Programming problems", "Writing assignments"],
        "Q1_direct_use_freq": 4, "Q2_verify_info": 1, "Q3_compare_sources": 2,
        "Q4_check_accuracy": 4, "Q5_understand_reasoning": 5, "Q6_modify_content": 1,
        "Q7_attempt_independently": 2, "Q8_complete_without_ai": 5,
        "Q9_learning_assistant": 4, "Q20_task_delegation_freq": 2,
        "Q22_effort_on_ai_answers": 4, "Q30_trust_accuracy": 2, "Q33_trust_appropriate_support": 5,
    }


def test_native_matches_existing_browser_order_without_reference_values(browser):
    names = json.loads(METADATA_FILE.read_bytes())["feature_names"]
    assert FEATURE_NAMES[:41] == _browser_profile_names(names)
    # NaN defaults make any accidental use of unasked V4 inputs observable.
    projection = _BrowserFeatureTransform(names, [np.nan] * len(names))
    for field in VALID_DEGREE_FIELDS:
        row = dict(browser, degree_field=field, tools_used=sorted(VALID_TOOLS),
                   tasks_delegated=sorted(VALID_TASKS))
        native = build_features(pd.DataFrame([row]), 41)
        projected, count = projection.transform_inputs(row, [])
        assert count == 20
        np.testing.assert_allclose(native.iloc[:, :39], projected.loc[:, list(FEATURE_NAMES[:39])])
        np.testing.assert_allclose(native.iloc[0, 39:], [3.5, 3.5 - 13 / 5])
        assert np.isfinite(native.to_numpy()).all()


def test_browser_csv_equivalence_and_expanded_equations(browser):
    csv_row = {key: ";".join(value) if isinstance(value, list) else
               f"{value}.0" if isinstance(value, int) else value for key, value in browser.items()}
    frame = pd.DataFrame([browser, csv_row], index=[7, 2]).iloc[:, ::-1]
    full = build_features(frame, 49)
    assert tuple(full.columns) == FEATURE_NAMES
    assert len(set(FEATURE_NAMES)) == 49
    assert list(full.index) == [7, 2]
    np.testing.assert_array_equal(full.iloc[0], full.iloc[1])
    for width in (41, 44):
        pd.testing.assert_frame_equal(build_features(frame, width), full.iloc[:, :width])
    assert full["count_tools_used"].eq(2).all() and full["count_tasks_delegated"].eq(2).all()
    assert full["tool_perplexity"].eq(1).all() and full["delegate_mathematical_problems"].eq(0).all()
    np.testing.assert_allclose(full.iloc[0, 41:], [
        1 / 3, 7 / 12, 5 / 8, 1 / 2, 3 / 32, 15 / 32, 1 / 9, 1 / 16,
    ])


@pytest.mark.parametrize("key,value", [
    ("degree_field", "Unknown"), ("tools_used", "Other"), ("tools_used", "ChatGPT;ChatGPT"),
    ("tasks_delegated", []), ("tasks_delegated", "Other;Writing assignments"),
    ("age_group", 5), ("Q30_trust_accuracy", None), ("Q9_learning_assistant", np.inf),
    ("Q3_compare_sources", True), ("Q4_check_accuracy", "1.0000000000000001"),
])
def test_invalid_row_rejects_entire_view_without_silent_drop(browser, key, value):
    with pytest.raises(ValueError):
        build_features(pd.DataFrame([browser, {**browser, key: value}]), 49)


def test_no_outcomes_metadata_or_unasked_columns(browser):
    frame = pd.DataFrame([browser])
    for extra in [*SECTION_E_REFERENCE_KEYS, "co_score", "fold_group", "submission_id",
                  "Q28_trust_reliable_info", "survey_perceived_accuracy"]:
        with pytest.raises(ValueError):
            build_features(frame.assign(**{extra: 2}), 41)
    for invalid in (frame.drop(columns=["tools_used"]), pd.concat([frame, frame], axis=1),
                    pd.concat([frame, frame]), frame.iloc[:0]):
        with pytest.raises(ValueError):
            build_features(invalid, 41)
    with pytest.raises(ValueError):
        build_features(frame, 68)
