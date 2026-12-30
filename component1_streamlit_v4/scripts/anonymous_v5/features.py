"""Stateless V5 feature views. Only the 20 browser responses enter this module."""

import re

import pandas as pd

from app.services.cognitive_offloading.ordinal_adapter import _validate_browser_input
from component1_streamlit_v4.scripts.evaluate_independent_cohort import (
    NUMERIC_UI_BOUNDS,
    UI_PREDICTOR_KEYS,
)
from component1_streamlit_v4.scripts.final_training_intake import FACULTIES, MULTISELECT


INPUT_KEYS = tuple(UI_PREDICTOR_KEYS)
_SCALARS = (
    "age_group", "academic_year", "ai_usage_freq", "ai_time_per_week",
    "Q1_direct_use_freq", "Q20_task_delegation_freq", "Q22_effort_on_ai_answers",
    "Q2_verify_info", "Q3_compare_sources", "Q4_check_accuracy",
    "Q5_understand_reasoning", "Q6_modify_content", "Q7_attempt_independently",
    "Q8_complete_without_ai", "Q9_learning_assistant", "Q30_trust_accuracy",
    "Q33_trust_appropriate_support",
)
_TOOLS = MULTISELECT["ai_tools_used"][1]
_TASKS = MULTISELECT["tasks_delegated_types"][1]
FEATURE_NAMES = (
    *_SCALARS,
    "composite_verification", "composite_autonomy", "idx_delegation_intensity",
    "idx_passive_adoption", "count_tools_used", "count_tasks_delegated",
    *(f"faculty_{field}" for field in FACULTIES),
    *("tool_" + option.lower().replace(" ", "_") for option in _TOOLS),
    *("delegate_" + option.lower().replace(" ", "_") for option in _TASKS),
    "trust_visible_items", "automation_bias_visible_items",
    # Phase 9 f69-f71, then f73, f74, f76-f78. f72 and f75 require unasked Q28.
    "survey_factual_verification", "survey_active_review", "survey_unaided_work",
    "survey_direct_adoption_with_low_verification",
    "survey_delegation_with_low_unaided_work",
    "survey_support_with_unaided_work",
    "survey_factual_verification_squared", "survey_delegation_squared",
)


def _browser_row(row: dict) -> dict:
    # The anonymous cleaner writes integral numeric answers as CSV floats.
    for key in NUMERIC_UI_BOUNDS:
        value = row[key]
        if isinstance(value, str) and re.fullmatch(r"[1-6]\.0+", value):
            row[key] = int(value[0])
    for key in ("tools_used", "tasks_delegated"):
        if isinstance(row[key], str):
            row[key] = [item.strip() for item in row[key].split(";") if item.strip()]
    return _validate_browser_input(row)


def build_features(browser: pd.DataFrame, width: int) -> pd.DataFrame:
    """Return one ordered, unscaled predictor row per valid assessment or fail closed."""
    if type(width) is not int or width not in (41, 44, 49):
        raise ValueError("Choose exactly 41, 44 or 49 browser features.")
    if (not isinstance(browser, pd.DataFrame) or browser.empty or not browser.index.is_unique
            or not browser.columns.is_unique or set(browser.columns) != set(INPUT_KEYS)):
        raise ValueError("Expected unique rows and exactly the 20 browser input columns.")
    data = pd.DataFrame([_browser_row(row) for row in browser.to_dict("records")], index=browser.index)
    result = data.loc[:, list(_SCALARS)].astype(float)
    # Q numbers refer to source items, not website positions.
    q = {int(key[1:key.index("_")]): result[key] for key in _SCALARS if key.startswith("Q")}
    verification = (q[2] + q[3] + q[4] + q[5] + q[6]) / 5
    autonomy = (q[7] + q[8] + q[9]) / 3
    trust = (q[30] + q[33]) / 2
    result["composite_verification"] = verification
    result["composite_autonomy"] = autonomy
    result["idx_delegation_intensity"] = result["ai_usage_freq"] * q[20]
    result["idx_passive_adoption"] = q[1] * (6 - q[22])
    result["count_tools_used"] = data["tools_used"].map(len)
    result["count_tasks_delegated"] = data["tasks_delegated"].map(len)
    for field in FACULTIES:
        result[f"faculty_{field}"] = data["degree_field"].eq(field)
    for key, options, prefix in (("tools_used", _TOOLS, "tool"), ("tasks_delegated", _TASKS, "delegate")):
        for option in options:
            choice = "Perplexity AI" if option == "Perplexity" else option
            column = prefix + "_" + option.lower().replace(" ", "_")
            result[column] = data[key].map(lambda picks, label=choice: label in picks)
    result["trust_visible_items"] = trust
    result["automation_bias_visible_items"] = trust - verification

    if width >= 44:
        z = {item: (value - 1) / 4 for item, value in q.items()}
        factual = (z[2] + z[3] + z[4]) / 3
        unaided = (z[7] + z[8]) / 2
        result["survey_factual_verification"] = factual
        result["survey_active_review"] = (z[5] + z[6] + z[22]) / 3
        result["survey_unaided_work"] = unaided
        if width == 49:
            result["survey_direct_adoption_with_low_verification"] = z[1] * (1 - factual)
            result["survey_delegation_with_low_unaided_work"] = z[20] * (1 - unaided)
            result["survey_support_with_unaided_work"] = z[9] * unaided
            result["survey_factual_verification_squared"] = factual ** 2
            result["survey_delegation_squared"] = z[20] ** 2
    return result.loc[:, list(FEATURE_NAMES[:width])].astype(float)
