"""Chronological, explainable six-week study-behaviour pattern evolution."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from app.services.longitudinal.feature_engineering import generate_indicators
from app.services.longitudinal.participant_features import (
    MIN_SLOPE_OBSERVATIONS,
    MIN_SUBSTANTIAL_CHANGE_REFERENCE_PAIRS,
)

BASE_DIR = Path(__file__).resolve().parents[3]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORT_DIR = BASE_DIR / "reports" / "component3"
WEEKLY_INPUT_FILE = PROCESSED_DIR / "component3_weekly_clean.csv"
ML_ASSIGNMENTS_FILE = REPORT_DIR / "clustering_assignments.csv"
PARTICIPANT_WEEKLY_PROFILE_FILE = (
    PROCESSED_DIR / "component3_weekly_behavior_profiles.csv"
)
PATTERN_EVOLUTION_FILE = (
    PROCESSED_DIR / "component3_participant_pattern_evolution.json"
)
PATTERN_TRANSITIONS_FILE = (
    PROCESSED_DIR / "component3_participant_pattern_transitions.csv"
)
OVERALL_PROFILES_FILE = (
    PROCESSED_DIR / "component3_participant_overall_profiles.csv"
)
COHORT_PATTERN_REPORT_FILE = REPORT_DIR / "cohort_pattern_evolution.json"
ML_RULE_COMPARISON_FILE = REPORT_DIR / "ml_rule_pattern_comparison.json"

WEEKS = tuple(range(1, 7))
MIN_COHORT_SIZE = 5

NUMERIC_METRICS = (
    "ai_study_hours",
    "independent_study_hours",
    "total_study_hours",
    "ai_study_share",
    "independent_study_share",
    "ai_sessions",
    "prompt_frequency",
)

CATEGORICAL_FIELDS = (
    "workload_pressure",
    "perceived_productivity",
    "prompt_detail",
    "learning_activity",
    "prompt_purpose",
    "other_prompt_purposes",
    "study_methods",
    "follow_up_prompt_behaviour",
    "prompt_change",
    "prompt_change_reason",
    "prompt_detail_change",
)


def _week_number(value) -> int | None:
    if pd.isna(value):
        return None
    match = re.search(r"\d+", str(value))
    if match is None:
        return None
    week = int(match.group())
    return int(week) if 1 <= int(week) <= 6 else None


def _is_missing(value) -> bool:
    if value is None:
        return True
    missing = pd.isna(value)
    return bool(missing) if isinstance(missing, (bool, np.bool_)) else False


def _category_values(value) -> set[str]:
    if _is_missing(value):
        return set()
    values = value if isinstance(value, (list, tuple, set)) else str(value).split(";")
    return {
        str(item).strip()
        for item in values
        if str(item).strip() and str(item).strip() != "-"
    }


def _number(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _display_number(value) -> str:
    number = _number(value)
    if number is None:
        return "Not reported"
    if np.isclose(number, round(number)):
        return str(int(round(number)))
    return f"{number:.1f}"


def _direction(change: float | None) -> str | None:
    if change is None:
        return None
    if np.isclose(change, 0):
        return "unchanged"
    return "increased" if change > 0 else "decreased"


def _prepare_weekly(records: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Weekly research data must be a pandas DataFrame.")
    required = {"participant_reference", "study_week"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing weekly identity fields: {sorted(missing)}")
    weekly = records.copy()
    if weekly.empty:
        raise ValueError("Weekly research data contains no observations.")
    weekly["study_week"] = weekly["study_week"].map(_week_number)
    if weekly["study_week"].isna().any():
        raise ValueError("Every observed row must have a study week from 1 to 6.")
    weekly["study_week"] = weekly["study_week"].astype(int)
    if weekly["participant_reference"].isna().any():
        raise ValueError("Participant research codes must be present.")
    weekly["participant_reference"] = (
        weekly["participant_reference"].astype("string").str.strip()
    )
    if weekly["participant_reference"].eq("").any():
        raise ValueError("Participant research codes must not be blank.")
    if weekly.duplicated(["participant_reference", "study_week"]).any():
        raise ValueError("Duplicate participant-week observations are not allowed.")

    weekly = generate_indicators(weekly)
    weekly["total_study_hours"] = weekly["total_recorded_study_hours"]
    weekly["prompt_frequency"] = pd.to_numeric(
        weekly["prompt_count"],
        errors="coerce",
    )
    return weekly.sort_values(
        ["participant_reference", "study_week"],
        kind="stable",
    ).reset_index(drop=True)


def _absolute_changes(
    weekly: pd.DataFrame,
    metric: str,
    through_week: int,
) -> pd.Series:
    previous = weekly.loc[
        weekly["study_week"].between(1, through_week - 1),
        ["participant_reference", "study_week", metric],
    ].rename(
        columns={
            "study_week": "from_week",
            metric: "previous",
        }
    )
    current = weekly.loc[
        weekly["study_week"].between(2, through_week),
        ["participant_reference", "study_week", metric],
    ].rename(
        columns={
            "study_week": "to_week",
            metric: "current",
        }
    )
    previous["to_week"] = previous["from_week"] + 1
    pairs = previous.merge(
        current,
        on=["participant_reference", "to_week"],
        how="inner",
        validate="one_to_one",
    )
    changes = (
        pd.to_numeric(pairs["current"], errors="coerce")
        - pd.to_numeric(pairs["previous"], errors="coerce")
    ).abs()
    return changes.dropna()


def _prefix_thresholds(weekly: pd.DataFrame, through_week: int) -> dict:
    thresholds = {}
    for metric in NUMERIC_METRICS:
        changes = _absolute_changes(weekly, metric, through_week)
        threshold = None
        if len(changes) >= MIN_SUBSTANTIAL_CHANGE_REFERENCE_PAIRS:
            first, third = np.quantile(changes, [0.25, 0.75])
            threshold = float(third + 1.5 * (third - first))
        thresholds[metric] = {
            "threshold": threshold,
            "reference_pair_count": int(len(changes)),
            "unit": (
                "percentage_points"
                if metric.endswith("_share")
                else "hours"
                if "hours" in metric
                else "sessions"
                if metric == "ai_sessions"
                else "prompts"
            ),
        }
    return thresholds


def _weekly_change_rows(weekly: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    result_rows = []
    thresholds_by_week = {
        week: _prefix_thresholds(weekly, week)
        for week in range(2, 7)
    }
    indexed = weekly.set_index(
        ["participant_reference", "study_week"],
        drop=False,
    )

    for participant, group in weekly.groupby(
        "participant_reference",
        sort=True,
    ):
        for week in range(2, 7):
            previous_key = (participant, week - 1)
            current_key = (participant, week)
            if previous_key not in indexed.index or current_key not in indexed.index:
                continue
            previous = indexed.loc[previous_key]
            current = indexed.loc[current_key]
            thresholds = thresholds_by_week[week]
            for metric in NUMERIC_METRICS:
                old = _number(previous.get(metric))
                new = _number(current.get(metric))
                if old is None or new is None:
                    continue
                change = new - old
                threshold = thresholds[metric]["threshold"]
                substantial = (
                    abs(change) > threshold
                    if threshold is not None
                    else None
                )
                percentage_change = (
                    change / abs(old) * 100
                    if old != 0
                    else None
                )
                result_rows.append(
                    {
                        "participant_reference": participant,
                        "transition_week": week,
                        "from_week": week - 1,
                        "to_week": week,
                        "indicator": metric,
                        "previous_value": old,
                        "current_value": new,
                        "absolute_change": abs(change),
                        "signed_change": change,
                        "percentage_change": percentage_change,
                        "direction": _direction(change),
                        "unit": thresholds[metric]["unit"],
                        "substantial_change": substantial,
                        "interpretation": (
                            f"{metric.replace('_', ' ').capitalize()} "
                            f"{_direction(change)} between Week {week - 1:02d} "
                            f"and Week {week:02d}."
                        ),
                        "causal_claim": False,
                    }
                )
            for field in CATEGORICAL_FIELDS:
                old = previous.get(field)
                new = current.get(field)
                if _is_missing(old) or _is_missing(new):
                    continue
                if field in {"study_methods", "other_prompt_purposes"}:
                    old_categories = _category_values(old)
                    new_categories = _category_values(new)
                    if old_categories == new_categories:
                        continue
                elif str(old) == str(new):
                    continue
                if field == "follow_up_prompt_behaviour":
                    old_measure = previous.get("follow_up_prompt_measure")
                    new_measure = current.get("follow_up_prompt_measure")
                    if (
                        _is_missing(old_measure)
                        or _is_missing(new_measure)
                        or str(old_measure) != str(new_measure)
                    ):
                        continue
                added_categories = []
                removed_categories = []
                if field in {"study_methods", "other_prompt_purposes"}:
                    added_categories = sorted(new_categories - old_categories)
                    removed_categories = sorted(old_categories - new_categories)
                result_rows.append(
                    {
                        "participant_reference": participant,
                        "transition_week": week,
                        "from_week": week - 1,
                        "to_week": week,
                        "indicator": field,
                        "previous_value": str(old),
                        "current_value": str(new),
                        "absolute_change": None,
                        "signed_change": None,
                        "percentage_change": None,
                        "direction": "changed",
                        "unit": "category",
                        "added_categories": added_categories,
                        "removed_categories": removed_categories,
                        "substantial_change": None,
                        "interpretation": (
                            f"{field.replace('_', ' ').capitalize()} changed "
                            f"between Week {week - 1:02d} and Week {week:02d}."
                        ),
                        "causal_claim": False,
                    }
                )
    return pd.DataFrame(result_rows), thresholds_by_week


def _numeric_summary(values: pd.Series, weeks: pd.Series) -> dict:
    numeric = pd.to_numeric(values, errors="coerce")
    valid = numeric.notna() & weeks.notna()
    numeric = numeric.loc[valid].astype(float)
    observed_weeks = weeks.loc[valid].astype(int)
    count = int(len(numeric))
    week_01_values = numeric.loc[observed_weeks.eq(1)]
    week_06_values = numeric.loc[observed_weeks.eq(6)]
    result = {
        "week_01_value": (
            float(week_01_values.iloc[0])
            if not week_01_values.empty
            else None
        ),
        "week_06_value": (
            float(week_06_values.iloc[0])
            if not week_06_values.empty
            else None
        ),
        "first_observed_value": float(numeric.iloc[0]) if count else None,
        "first_observed_week": int(observed_weeks.iloc[0]) if count else None,
        "latest_observed_value": float(numeric.iloc[-1]) if count else None,
        "latest_observed_week": int(observed_weeks.iloc[-1]) if count else None,
        "first_to_last_change": (
            float(numeric.iloc[-1] - numeric.iloc[0]) if count >= 2 else None
        ),
        "mean": float(numeric.mean()) if count else None,
        "median": float(numeric.median()) if count else None,
        "minimum": float(numeric.min()) if count else None,
        "maximum": float(numeric.max()) if count else None,
        "minimum_week": (
            int(observed_weeks.iloc[int(numeric.argmin())]) if count else None
        ),
        "maximum_week": (
            int(observed_weeks.iloc[int(numeric.argmax())]) if count else None
        ),
        "variability_standard_deviation": (
            float(numeric.std(ddof=1)) if count >= 3 else None
        ),
        "valid_observation_count": count,
        "observed_weeks": observed_weeks.tolist(),
        "trend_slope_per_week": None,
        "trend_direction": None,
        "trend_evidence_rule": (
            f"At least {MIN_SLOPE_OBSERVATIONS} valid observations across "
            "four distinct weeks."
        ),
    }
    if count >= MIN_SLOPE_OBSERVATIONS and observed_weeks.nunique() >= 4:
        slope = float(np.polyfit(observed_weeks, numeric, 1)[0])
        result["trend_slope_per_week"] = slope
        result["trend_direction"] = _direction(slope)
    return result


def _ordinal_summary(values: pd.Series, weeks: pd.Series) -> dict:
    categories = values.astype("string")
    valid = categories.notna() & weeks.notna()
    observed = categories.loc[valid]
    observed_weeks = weeks.loc[valid].astype(int)
    week_01_values = observed.loc[observed_weeks.eq(1)]
    week_06_values = observed.loc[observed_weeks.eq(6)]
    first_value = str(observed.iloc[0]) if len(observed) else None
    latest_value = str(observed.iloc[-1]) if len(observed) else None
    result = {
        "week_01_value": (
            str(week_01_values.iloc[0]) if len(week_01_values) else None
        ),
        "week_06_value": (
            str(week_06_values.iloc[0]) if len(week_06_values) else None
        ),
        "first_observed_value": first_value,
        "first_observed_week": (
            int(observed_weeks.iloc[0]) if len(observed) else None
        ),
        "latest_observed_value": latest_value,
        "latest_observed_week": (
            int(observed_weeks.iloc[-1]) if len(observed) else None
        ),
        "valid_observation_count": int(len(observed)),
        "category_counts": {
            str(category): int(count)
            for category, count in observed.value_counts().items()
        },
        "trend_direction": None,
        "trend_not_calculated_reason": (
            "Ordinal categories are summarized without assuming equal spacing."
        ),
        "first_to_last_change": (
            {
                "changed": first_value != latest_value,
                "from": first_value,
                "to": latest_value,
            }
            if first_value is not None and latest_value is not None
            else None
        ),
    }
    return result


def _categorical_summary(
    values: pd.Series,
    weeks: pd.Series,
    *,
    multi_select: bool = False,
) -> dict:
    valid = values.notna() & weeks.notna()
    observed = values.loc[valid].astype(str)
    observed_weeks = weeks.loc[valid].astype(int)
    week_01_values = observed.loc[observed_weeks.eq(1)]
    week_06_values = observed.loc[observed_weeks.eq(6)]
    transitions = 0
    category_counts = {}
    if multi_select:
        for value in observed:
            for category in str(value).split(";"):
                category = category.strip()
                if category and category != "-":
                    category_counts[category] = category_counts.get(category, 0) + 1
    else:
        category_counts = {
            str(category): int(count)
            for category, count in observed.value_counts().items()
        }
    for index in range(1, len(observed)):
        if (
            observed.iloc[index] != observed.iloc[index - 1]
            and observed_weeks.iloc[index]
            == observed_weeks.iloc[index - 1] + 1
        ):
            transitions += 1
    return {
        "week_01_value": week_01_values.iloc[0] if len(week_01_values) else None,
        "week_06_value": week_06_values.iloc[0] if len(week_06_values) else None,
        "first_observed_value": observed.iloc[0] if len(observed) else None,
        "first_observed_week": (
            int(observed_weeks.iloc[0]) if len(observed) else None
        ),
        "latest_observed_value": observed.iloc[-1] if len(observed) else None,
        "latest_observed_week": (
            int(observed_weeks.iloc[-1]) if len(observed) else None
        ),
        "valid_observation_count": int(len(observed)),
        "category_counts": category_counts,
        "first_to_last_change": (
            {
                "changed": observed.iloc[0] != observed.iloc[-1],
                "from": observed.iloc[0],
                "to": observed.iloc[-1],
            }
            if len(observed)
            else None
        ),
        "adjacent_category_transition_count": transitions,
        "observed_weeks": observed_weeks.tolist(),
    }


def _follow_up_summary(group: pd.DataFrame) -> dict:
    if "follow_up_prompt_behaviour" not in group:
        return {
            "category_counts_by_measure": {},
            "adjacent_category_transition_count": 0,
            "valid_observation_count": 0,
            "trend_direction": None,
        }
    data = group[
        ["study_week", "follow_up_prompt_behaviour", "follow_up_prompt_measure"]
    ].dropna(subset=["follow_up_prompt_behaviour", "follow_up_prompt_measure"])
    by_measure = {}
    for measure, subset in data.groupby("follow_up_prompt_measure", sort=True):
        subset = subset.sort_values("study_week", kind="stable")
        observed_values = subset["follow_up_prompt_behaviour"].astype(str)
        first_value = observed_values.iloc[0]
        latest_value = observed_values.iloc[-1]
        by_measure[str(measure)] = {
            "category_counts": {
                str(category): int(count)
                for category, count in observed_values.value_counts().items()
            },
            "observed_weeks": subset["study_week"].astype(int).tolist(),
            "first_observed_value": first_value,
            "latest_observed_value": latest_value,
            "first_to_last_change": {
                "changed": first_value != latest_value,
                "from": first_value,
                "to": latest_value,
            },
        }
    transitions = 0
    for previous, current in zip(data.itertuples(index=False), data.iloc[1:].itertuples(index=False)):
        if (
            previous.follow_up_prompt_measure == current.follow_up_prompt_measure
            and previous.follow_up_prompt_behaviour
            != current.follow_up_prompt_behaviour
            and current.study_week == previous.study_week + 1
        ):
            transitions += 1
    return {
        "category_counts_by_measure": by_measure,
        "adjacent_category_transition_count": transitions,
        "valid_observation_count": int(len(data)),
        "trend_direction": None,
        "trend_not_calculated_reason": (
            "Week 1 frequency and Week 2-6 agreement responses are distinct "
            "measures and are not combined into a trend."
        ),
    }


def _transition_direction_history(
    group: pd.DataFrame,
    metric: str,
) -> tuple[list[int], int]:
    ordered = group.sort_values("study_week", kind="stable")
    changes = []
    reversals = 0
    prior = None
    prior_week = None
    for row in ordered.itertuples(index=False):
        week = int(getattr(row, "study_week"))
        value = _number(getattr(row, metric))
        if value is None:
            prior = None
            prior_week = None
            continue
        if prior is not None and prior_week == week - 1:
            sign = int(np.sign(value - prior))
            if sign:
                if changes and changes[-1][1] == week - 1:
                    if changes[-1][0] != sign:
                        reversals += 1
                changes.append((sign, week))
        prior = value
        prior_week = week
    return [sign for sign, _ in changes], reversals


def _prefix_trends(group: pd.DataFrame, current_week: int) -> dict:
    prefix = group.loc[group["study_week"] <= current_week].sort_values(
        "study_week",
        kind="stable",
    )
    trends = {}
    for metric in NUMERIC_METRICS:
        summary = _numeric_summary(
            prefix[metric],
            prefix["study_week"],
        )
        signs, reversals = _transition_direction_history(prefix, metric)
        trend = summary["trend_direction"]
        trend_sign = (
            1 if trend == "increased"
            else -1 if trend == "decreased"
            else 0
        )
        same_direction = (
            sum(sign == trend_sign for sign in signs) / len(signs)
            if signs and trend_sign
            else None
        )
        trends[metric] = {
            **summary,
            "direction_reversal_count": reversals,
            "direction_consistency_ratio": same_direction,
        }
    return prefix, trends


def _change_events_for_transition(
    changes: pd.DataFrame,
    participant: str,
    week: int,
) -> pd.DataFrame:
    if changes.empty:
        return changes
    return changes.loc[
        changes["participant_reference"].eq(participant)
        & changes["transition_week"].eq(week)
    ]


def _evidence_level(
    pattern: str,
    weeks_used: list[int],
    trends: dict,
    supporting: list[str],
    prefix_changes: list[dict],
) -> str:
    if pattern == "Insufficient Evidence" or not weeks_used:
        return "Insufficient Evidence"

    indicator_metrics = {
        "AI Study Share": "ai_study_share",
        "Independent Study Share": "independent_study_share",
        "AI Study Hours": "ai_study_hours",
        "Independent Study Hours": "independent_study_hours",
        "Total Study Hours": "total_study_hours",
        "Prompt Frequency": "prompt_frequency",
        "ai_study_share": "ai_study_share",
        "independent_study_share": "independent_study_share",
        "ai_study_hours": "ai_study_hours",
        "independent_study_hours": "independent_study_hours",
        "total_study_hours": "total_study_hours",
        "prompt_frequency": "prompt_frequency",
        "Workload/Academic Pressure": "workload_pressure",
    }
    relevant_metrics = list(dict.fromkeys(
        indicator_metrics[indicator]
        for indicator in supporting
        if indicator in indicator_metrics
        and indicator_metrics[indicator] in trends
    ))
    if not relevant_metrics:
        relevant_metrics = [
            metric
            for metric in (
                "ai_study_share",
                "independent_study_share",
                "ai_study_hours",
                "independent_study_hours",
                "prompt_frequency",
            )
            if metric in trends
        ]
    valid_counts = [
        trends[metric]["valid_observation_count"]
        for metric in relevant_metrics
    ]
    valid_count = min(valid_counts) if valid_counts else len(weeks_used)
    if valid_count < MIN_SLOPE_OBSERVATIONS:
        return "Limited Evidence"
    if valid_count < len(WEEKS):
        return "Moderate Evidence"

    candidate_metrics = [
        metric
        for metric in relevant_metrics
        if trends[metric]["trend_direction"] in {"increased", "decreased"}
    ]
    consistency_ratios = [
        trends[metric]["direction_consistency_ratio"]
        for metric in candidate_metrics
    ]
    all_changes_consistent = bool(candidate_metrics) and all(
        ratio is not None and np.isclose(ratio, 1)
        for ratio in consistency_ratios
    )
    substantial_support = any(
        change.get("substantial_change") is True
        for change in prefix_changes
    )
    independent_support = any(
        indicator in supporting
        for indicator in (
            "Prompt Frequency",
            "AI Study Hours",
            "Independent Study Hours",
            "Workload/Academic Pressure",
            "Perceived Productivity",
        )
    )
    if all_changes_consistent and substantial_support and independent_support:
        return "Stronger Evidence"
    return "Moderate Evidence"


def _classify_prefix(
    participant: str,
    group: pd.DataFrame,
    current_week: int,
    changes: pd.DataFrame,
) -> dict:
    prefix, trends = _prefix_trends(group, current_week)
    valid_week_numbers = sorted(prefix["study_week"].unique().tolist())
    latest_events = _change_events_for_transition(
        changes,
        participant,
        current_week,
    )
    latest_numeric = latest_events.loc[
        latest_events["unit"].ne("category")
    ] if not latest_events.empty else latest_events
    latest_substantial = (
        latest_numeric.loc[latest_numeric["substantial_change"].eq(True)]
        if not latest_numeric.empty
        else latest_numeric
    )
    workload_changed = (
        not latest_events.empty
        and latest_events["indicator"].eq("workload_pressure").any()
    )
    substantial_study_change = (
        not latest_substantial.empty
        and latest_substantial["indicator"].isin(
            {
                "ai_study_hours",
                "independent_study_hours",
                "total_study_hours",
                "ai_study_share",
                "independent_study_share",
                "prompt_frequency",
            }
        ).any()
    )

    state = "Insufficient Evidence"
    responsible = []
    if current_week >= 2 and workload_changed and substantial_study_change:
        state = "Workload-Associated Change"
        responsible = [
            "Workload/Academic Pressure",
            *[
                str(indicator)
                for indicator in latest_substantial["indicator"].tolist()
            ],
        ]
    elif current_week >= 4 and (
        trends["ai_study_share"]["direction_reversal_count"] >= 2
        or trends["total_study_hours"]["direction_reversal_count"] >= 2
    ):
        state = "Inconsistent Study Behaviour"
        responsible = [
            "AI Study Share" if trends["ai_study_share"]["direction_reversal_count"] >= 2
            else "Total Study Hours"
        ]
    elif current_week >= MIN_SLOPE_OBSERVATIONS:
        ai_trend = trends["ai_study_share"]
        independent_hours_trend = trends["independent_study_hours"]
        independent_share_trend = trends["independent_study_share"]
        ai_net = ai_trend["first_to_last_change"]
        if (
            ai_trend["trend_direction"] == "increased"
            and ai_net is not None
            and ai_net > 0
        ):
            state = "AI-Assisted Study Increasing"
            responsible = ["AI Study Share"]
            if trends["ai_study_hours"]["trend_direction"] == "increased":
                responsible.append("AI Study Hours")
            if trends["prompt_frequency"]["trend_direction"] == "increased":
                responsible.append("Prompt Frequency")
        elif (
            independent_hours_trend["trend_direction"] == "increased"
            and independent_share_trend["trend_direction"] == "increased"
        ):
            state = "Independent Study Increasing"
            responsible = [
                "Independent Study Hours",
                "Independent Study Share",
            ]
        elif not latest_substantial.empty:
            state = "Study Behaviour Changing"
            responsible = latest_substantial["indicator"].astype(str).tolist()
        else:
            share_values = [
                _number(value)
                for value in prefix["ai_study_share"].tolist()
            ]
            both_modes_observed = (
                len(share_values) >= MIN_SLOPE_OBSERVATIONS
                and all(value is not None for value in share_values)
                and all(0 < value < 100 for value in share_values)
            )
            ai_share_events = (
                changes.loc[
                    changes["participant_reference"].astype(str).eq(participant)
                    & changes["indicator"].eq("ai_study_share")
                    & changes["transition_week"].le(current_week)
                ]
                if not changes.empty
                else pd.DataFrame()
            )
            expected_share_transitions = sum(
                int(week - 1 in valid_week_numbers and week in valid_week_numbers)
                for week in range(2, current_week + 1)
            )
            share_changes_classified = (
                len(ai_share_events) == expected_share_transitions
                and ai_share_events["substantial_change"].notna().all()
                if expected_share_transitions
                else False
            )
            substantial_share_seen = False
            for week in range(2, current_week + 1):
                week_events = _change_events_for_transition(
                    changes,
                    participant,
                    week,
                )
                if not week_events.empty and week_events[
                    "indicator"
                ].isin(
                    {"ai_study_share", "independent_study_share"}
                ).any():
                    substantial_share_seen = substantial_share_seen or bool(
                        week_events.loc[
                            week_events["indicator"].isin(
                                {"ai_study_share", "independent_study_share"}
                            ),
                            "substantial_change",
                        ].eq(True).any()
                    )
            if (
                both_modes_observed
                and share_changes_classified
                and not substantial_share_seen
            ):
                state = "Balanced and Consistent"
                responsible = [
                    "AI Study Share",
                    "Independent Study Share",
                ]

    if current_week in (2, 3) and not latest_substantial.empty:
        if state == "Insufficient Evidence":
            state = "Study Behaviour Changing"
            responsible = latest_substantial["indicator"].astype(str).tolist()

    week_changes = []
    for row in latest_events.to_dict(orient="records"):
        week_changes.append(
            {
                "indicator": row["indicator"],
                "previous_value": row["previous_value"],
                "current_value": row["current_value"],
                "absolute_change": row["absolute_change"],
                "signed_change": row["signed_change"],
                "percentage_change": row["percentage_change"],
                "direction": row["direction"],
                "from_week": row["from_week"],
                "to_week": row["to_week"],
                "unit": row["unit"],
                "added_categories": row.get("added_categories", []),
                "removed_categories": row.get("removed_categories", []),
                "substantial_change": (
                    bool(row["substantial_change"])
                    if pd.notna(row["substantial_change"])
                    else None
                ),
                "interpretation": row["interpretation"],
            }
        )

    supporting = list(dict.fromkeys(responsible))
    indicator_to_metric = {
        "AI Study Share": "ai_study_share",
        "Independent Study Share": "independent_study_share",
        "AI Study Hours": "ai_study_hours",
        "Independent Study Hours": "independent_study_hours",
        "Prompt Frequency": "prompt_frequency",
        "ai_study_share": "ai_study_share",
        "independent_study_share": "independent_study_share",
        "ai_study_hours": "ai_study_hours",
        "independent_study_hours": "independent_study_hours",
        "total_study_hours": "total_study_hours",
        "Total Study Hours": "total_study_hours",
        "Workload/Academic Pressure": "workload_pressure",
        "prompt_frequency": "prompt_frequency",
    }
    weeks_used = sorted(
        {
            int(week)
            for indicator in supporting
            if indicator in indicator_to_metric
            for week, value in zip(
                prefix["study_week"],
                prefix[indicator_to_metric[indicator]],
            )
            if _number(value) is not None
        }
    )
    if not supporting:
        weeks_used = valid_week_numbers
    prefix_event_rows = (
        changes.loc[
            changes["participant_reference"].astype(str).eq(participant)
            & changes["transition_week"].le(current_week)
        ]
        if not changes.empty
        else pd.DataFrame()
    )
    prefix_change_evidence = (
        prefix_event_rows.to_dict(orient="records")
        if not prefix_event_rows.empty
        else []
    )
    transition_weeks = {
        int(week)
        for indicator in supporting
        for _, row in prefix_event_rows.iterrows()
        if str(row["indicator"])
        == indicator_to_metric.get(indicator, indicator)
        for week in (row["from_week"], row["to_week"])
    } if not prefix_event_rows.empty else set()
    weeks_used = sorted(set(weeks_used) | transition_weeks)
    evidence_level = _evidence_level(
        state,
        weeks_used,
        trends,
        supporting,
        prefix_change_evidence,
    )
    observed_series = _supporting_series(
        prefix,
        supporting,
    )
    explanation_text = _explanation_text(
        state,
        supporting,
        week_changes,
        current_week,
        observed_series,
        trends,
    )
    indicator_evidence = {}
    indicator_mapping = {
        "AI Study Share": "ai_study_share",
        "Independent Study Share": "independent_study_share",
        "AI Study Hours": "ai_study_hours",
        "Independent Study Hours": "independent_study_hours",
        "Total Study Hours": "total_study_hours",
        "Prompt Frequency": "prompt_frequency",
    }
    for indicator in supporting:
        metric = indicator_mapping.get(indicator, indicator)
        if metric in trends:
            summary = trends[metric]
            indicator_evidence[indicator] = {
                "valid_observation_count": summary["valid_observation_count"],
                "observed_weeks": summary["observed_weeks"],
                "first_to_last_change": summary["first_to_last_change"],
                "trend_direction": summary["trend_direction"],
                "trend_slope_per_week": summary["trend_slope_per_week"],
                "direction_reversal_count": summary[
                    "direction_reversal_count"
                ],
                "direction_consistency_ratio": summary[
                    "direction_consistency_ratio"
                ],
            }
    explanation = {
        "pattern": state,
        "evidence_level": evidence_level,
        "weeks_used": weeks_used,
        "supporting_indicators": supporting,
        "observed_series": observed_series,
        "supporting_indicator_evidence": indicator_evidence,
        "changes": week_changes,
        "limitations": [
            "Descriptive self-reported observations only.",
            "Pattern state uses only observations through this week.",
            "No causal or diagnostic interpretation.",
            "AI and independent study shares are complementary measures.",
        ],
        "explanation": explanation_text,
    }
    return {
        "study_week": current_week,
        "pattern_state": state,
        "evidence_level": evidence_level,
        "weeks_used": weeks_used,
        "supporting_indicators": supporting,
        "explanation": explanation,
        "prefix_trends": trends,
        "week_changes": week_changes,
    }


def _explanation_text(
    state: str,
    supporting: list[str],
    changes: list[dict],
    week: int,
    observed_series: list[dict],
    trends: dict,
) -> str:
    if state == "Insufficient Evidence":
        return (
            f"Insufficient evidence is available through Week {week:02d} "
            "to assign a longitudinal pattern state."
        )
    if state in {
        "AI-Assisted Study Increasing",
        "Independent Study Increasing",
    } and observed_series:
        series_text = []
        for item in observed_series:
            values = ", ".join(
                f"Week {point['study_week']:02d} = {_display_number(point['value'])}"
                for point in item["values"]
            )
            series_text.append(f"{item['indicator']}: {values}.")
        return " ".join(series_text)
    if state == "Inconsistent Study Behaviour":
        metric_names = {
            "AI Study Share": "ai_study_share",
            "Total Study Hours": "total_study_hours",
        }
        details = []
        for indicator in supporting:
            metric = metric_names.get(indicator)
            if metric and metric in trends:
                details.append(
                    f"{indicator} had {trends[metric]['direction_reversal_count']} "
                    "direction reversals across observed consecutive-week changes."
                )
        series_text = []
        for item in observed_series:
            values = ", ".join(
                f"Week {point['study_week']:02d} = {_display_number(point['value'])}"
                for point in item["values"]
            )
            series_text.append(f"{item['indicator']}: {values}.")
        return " ".join([*details, *series_text])
    indicator_labels = {
        "workload_pressure": "Workload/Academic Pressure",
        "perceived_productivity": "Perceived Productivity",
        "ai_study_hours": "AI Study Hours",
        "independent_study_hours": "Independent Study Hours",
        "total_study_hours": "Total Study Hours",
        "ai_study_share": "AI Study Share",
        "independent_study_share": "Independent Study Share",
        "prompt_frequency": "Prompt Frequency",
        "ai_sessions": "AI-supported study sessions",
        "prompt_detail": "Prompt Detail",
    }
    if state == "Workload-Associated Change":
        pressure = next(
            (item for item in changes if item["indicator"] == "workload_pressure"),
            None,
        )
        paired = next(
            (
                item
                for item in changes
                if item["indicator"] in supporting
                and item["indicator"] != "workload_pressure"
            ),
            None,
        )
        if pressure and paired:
            metric_label = indicator_labels.get(
                paired["indicator"],
                paired["indicator"].replace("_", " "),
            )
            return (
                f"Workload/Academic Pressure changed from "
                f"{_display_number(pressure['previous_value'])} to "
                f"{_display_number(pressure['current_value'])} "
                f"between Week {pressure['from_week']:02d} and Week "
                f"{pressure['to_week']:02d}; this was observed alongside "
                f"{metric_label} changing from "
                f"{_display_number(paired['previous_value'])} "
                f"to {_display_number(paired['current_value'])}. These observations do not "
                "establish causality."
            )
    if changes:
        descriptions = [
            (
                (
                    f"{indicator_labels.get(change['indicator'], change['indicator'])} "
                    f"remained at {_display_number(change['current_value'])} between Week "
                    f"{change['from_week']:02d} and Week {change['to_week']:02d}."
                )
                if change["direction"] == "unchanged"
                else (
                    f"{indicator_labels.get(change['indicator'], change['indicator'])} "
                    f"changed from {_display_number(change['previous_value'])} to "
                    f"{_display_number(change['current_value'])} between Week "
                    f"{change['from_week']:02d} and Week {change['to_week']:02d}."
                )
            )
            for change in changes
            if (
                change["indicator"] in supporting
                or indicator_labels.get(change["indicator"]) in supporting
            )
        ]
        if descriptions:
            return " ".join(descriptions)
    if observed_series:
        series_text = []
        for item in observed_series:
            values = ", ".join(
                f"Week {point['study_week']:02d} = {_display_number(point['value'])}"
                for point in item["values"]
            )
            series_text.append(f"{item['indicator']}: {values}.")
        return " ".join(series_text)
    if supporting:
        return (
            f"{state} was observed through Week {week:02d}, based on "
            + ", ".join(supporting)
            + "."
        )
    return f"{state} was observed through Week {week:02d}."


def _supporting_series(
    prefix: pd.DataFrame,
    supporting: list[str],
) -> list[dict]:
    mapping = {
        "AI Study Share": ("ai_study_share", "percentage"),
        "Independent Study Share": ("independent_study_share", "percentage"),
        "AI Study Hours": ("ai_study_hours", "hours"),
        "Independent Study Hours": ("independent_study_hours", "hours"),
        "Prompt Frequency": ("prompt_frequency", "prompts"),
        "ai_study_share": ("ai_study_share", "percentage"),
        "independent_study_share": ("independent_study_share", "percentage"),
        "ai_study_hours": ("ai_study_hours", "hours"),
        "independent_study_hours": ("independent_study_hours", "hours"),
        "total_study_hours": ("total_study_hours", "hours"),
        "Total Study Hours": ("total_study_hours", "hours"),
        "prompt_frequency": ("prompt_frequency", "prompts"),
    }
    result = []
    for label in supporting:
        mapped = mapping.get(label)
        if mapped is None:
            continue
        field, unit = mapped
        values = []
        for week, value in zip(prefix["study_week"], prefix[field]):
            numeric = _number(value)
            if numeric is not None:
                values.append(
                    {
                        "study_week": int(week),
                        "value": numeric,
                        "unit": unit,
                    }
                )
        if values:
            result.append(
                {
                    "indicator": label,
                    "values": values,
                }
            )
    return result


def _make_weekly_profile(weekly: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "participant_reference",
        "study_week",
        "week_label",
        *NUMERIC_METRICS,
        "workload_pressure",
        "perceived_productivity",
        "prompt_detail",
        "learning_activity",
        "prompt_purpose",
        "other_prompt_purposes",
        "study_methods",
        "follow_up_prompt_behaviour",
        "follow_up_prompt_measure",
    ]
    profiles = weekly.reindex(columns=columns).copy()
    profiles["week_label"] = profiles["study_week"].map(
        lambda week: f"Week {int(week):02d}"
    )
    return profiles


def _make_evolution_outputs(
    weekly: pd.DataFrame,
    changes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    transitions = []
    overall_profiles = []
    cohort_weekly_states = {week: [] for week in WEEKS}

    participant_groups = {
        str(participant): group.sort_values("study_week", kind="stable")
        for participant, group in weekly.groupby(
            "participant_reference",
            sort=True,
        )
    }
    for participant, group in participant_groups.items():
        observed_weeks = group["study_week"].astype(int).tolist()
        missing_weeks = [
            week for week in WEEKS
            if week not in observed_weeks
        ]
        weekly_states = []
        week_lookup = {
            int(row["study_week"]): row
            for row in group.to_dict(orient="records")
        }
        for week in observed_weeks:
            state = _classify_prefix(
                participant,
                group,
                week,
                changes,
            )
            state["observed"] = True
            cohort_weekly_states[week].append(state["pattern_state"])
            weekly_states.append(state)
            prior_state = next(
                (
                    item
                    for item in reversed(weekly_states[:-1])
                    if item["study_week"] == week - 1
                ),
                None,
            )
            if (
                prior_state
                and prior_state["pattern_state"] != "Insufficient Evidence"
                and state["pattern_state"] != "Insufficient Evidence"
                and prior_state["pattern_state"] != state["pattern_state"]
            ):
                responsible = state["supporting_indicators"]
                transitions.append(
                    {
                        "participant_reference": participant,
                        "transition_week": week,
                        "from_week": week - 1,
                        "to_week": week,
                        "previous_pattern": prior_state["pattern_state"],
                        "current_pattern": state["pattern_state"],
                        "indicators_responsible": "; ".join(responsible),
                        "magnitude_of_change": (
                            state["week_changes"]
                            if state["week_changes"]
                            else []
                        ),
                        "evidence": state["explanation"],
                        "transition_interpretation": (
                            f"Pattern state changed between Week {week - 1:02d} "
                            f"and Week {week:02d}; this describes an update to "
                            "the observed evidence and is not causal."
                        ),
                    }
                )

        per_metric = {}
        for metric in NUMERIC_METRICS:
            per_metric[metric] = _numeric_summary(
                group[metric],
                group["study_week"],
            )
        for field in (
            "workload_pressure",
            "perceived_productivity",
            "prompt_detail",
            "learning_activity",
            "prompt_purpose",
            "other_prompt_purposes",
            "study_methods",
        ):
            field_values = (
                group[field]
                if field in group
                else pd.Series(pd.NA, index=group.index)
            )
            if field in {
                "workload_pressure",
                "perceived_productivity",
                "prompt_detail",
            }:
                per_metric[field] = _ordinal_summary(
                    field_values,
                    group["study_week"],
                )
            else:
                per_metric[field] = _categorical_summary(
                    field_values,
                    group["study_week"],
                    multi_select=field in {
                        "study_methods",
                        "other_prompt_purposes",
                    },
                )

        per_metric["follow_up_prompt_behaviour"] = _follow_up_summary(group)

        state_counts = pd.Series(
            [state["pattern_state"] for state in weekly_states]
        ).value_counts() if weekly_states else pd.Series(dtype=int)
        dominant = (
            str(state_counts.index[0])
            if len(state_counts)
            else "Insufficient Evidence"
        )
        if weekly_states and state_counts.max() > 1:
            last_state = weekly_states[-1]["pattern_state"]
            if int(state_counts.get(last_state, 0)) == int(state_counts.max()):
                dominant = last_state
        final_state = (
            weekly_states[-1]["pattern_state"]
            if weekly_states
            else "Insufficient Evidence"
        )
        first_state = (
            weekly_states[0]["pattern_state"]
            if weekly_states
            else "Insufficient Evidence"
        )
        all_changes = changes.loc[
            changes["participant_reference"].astype(str).eq(participant)
        ] if not changes.empty else pd.DataFrame()
        substantial_changes = (
            all_changes.loc[all_changes["substantial_change"].eq(True)]
            if not all_changes.empty
            else pd.DataFrame()
        )
        strongest_changes = (
            substantial_changes.assign(
                _absolute=pd.to_numeric(
                    substantial_changes["absolute_change"],
                    errors="coerce",
                )
            )
            .sort_values("_absolute", ascending=False)
            .drop(columns="_absolute")
            .head(5)
            .to_dict(orient="records")
            if not substantial_changes.empty
            else []
        )
        stable_indicators = []
        variable_indicators = []
        for metric, summary in per_metric.items():
            if summary.get("valid_observation_count", 0) < 2:
                continue
            metric_changes = all_changes.loc[
                all_changes["indicator"].eq(metric)
            ] if not all_changes.empty else pd.DataFrame()
            if (
                not metric_changes.empty
                and metric_changes["substantial_change"].notna().all()
                and not metric_changes["substantial_change"].eq(True).any()
            ):
                stable_indicators.append(metric)
            variability = summary.get("variability_standard_deviation")
            if variability is not None:
                variable_indicators.append(
                    {
                        "indicator": metric,
                        "standard_deviation": variability,
                    }
                )
        variable_indicators.sort(
            key=lambda item: item["standard_deviation"],
            reverse=True,
        )
        summaries = {}
        for field, summary in per_metric.items():
            summaries[field] = summary
        overall_direction = {}
        for metric in (
            "ai_study_share",
            "independent_study_share",
            "prompt_frequency",
            "total_study_hours",
        ):
            overall_direction[metric] = per_metric[metric]["trend_direction"]

        overall_profiles.append(
            {
                "participant_reference": participant,
                "trajectory_status": (
                    "complete"
                    if len(observed_weeks) == len(WEEKS)
                    else "incomplete"
                ),
                "complete_six_week_trajectory": len(observed_weeks) == len(WEEKS),
                "observed_weeks": observed_weeks,
                "missing_weeks": missing_weeks,
                "dominant_observed_pattern": dominant,
                "first_pattern": first_state,
                "latest_pattern": final_state,
                "overall_direction": overall_direction,
                "pattern_transition_count": sum(
                    item["participant_reference"] == participant
                    for item in transitions
                ),
                "pattern_transitions": [
                    {
                        key: value
                        for key, value in item.items()
                        if key != "participant_reference"
                    }
                    for item in transitions
                    if item["participant_reference"] == participant
                ],
                "strongest_behavioural_changes": strongest_changes,
                "most_stable_indicators": stable_indicators,
                "most_variable_indicators": variable_indicators[:3],
                "evidence_coverage": {
                    "observed_week_count": len(observed_weeks),
                    "expected_week_count": len(WEEKS),
                    "per_indicator_valid_observations": {
                        field: summary.get("valid_observation_count")
                        for field, summary in summaries.items()
                    },
                },
                "weekly_pattern_states": [
                    state
                    for state in weekly_states
                ],
                "chronological_weeks": [
                    (
                        {
                            "study_week": week,
                            "week_label": f"Week {week:02d}",
                            "observed": True,
                            "values": {
                                field: (
                                    None
                                    if _is_missing(week_lookup[week].get(field))
                                    else week_lookup[week].get(field)
                                )
                                for field in (
                                    *NUMERIC_METRICS,
                                    "workload_pressure",
                                    "perceived_productivity",
                                    "prompt_detail",
                                    "learning_activity",
                                    "prompt_purpose",
                                    "other_prompt_purposes",
                                    "study_methods",
                                    "follow_up_prompt_behaviour",
                                    "follow_up_prompt_measure",
                                )
                            },
                            "pattern_state": next(
                                (
                                    state["pattern_state"]
                                    for state in weekly_states
                                    if state["study_week"] == week
                                ),
                                None,
                            ),
                        }
                        if week in week_lookup
                        else {
                            "study_week": week,
                            "week_label": f"Week {week:02d}",
                            "observed": False,
                            "values": None,
                            "pattern_state": None,
                        }
                    )
                    for week in WEEKS
                ],
                "indicator_summaries": summaries,
                "limitations": [
                    "Self-reported diary observations; not verified study logs.",
                    "A short six-week series cannot establish durable behaviour.",
                    "Missing weeks and item responses are not imputed.",
                    "Pattern labels are descriptive and provisional.",
                    "No causal, clinical, or learning-outcome claim.",
                ],
            }
        )

    distributions = {}
    for week in WEEKS:
        states = cohort_weekly_states[week]
        counts = pd.Series(states).value_counts().to_dict()
        sparse = {
            state: int(count)
            for state, count in counts.items()
            if 0 < count < MIN_COHORT_SIZE
        }
        if sparse:
            distributions[f"Week {week:02d}"] = {
                "status": "suppressed",
                "minimum_group_size": MIN_COHORT_SIZE,
                "message": (
                    "Entire distribution withheld because at least one "
                    "pattern group contains fewer than five participants."
                ),
                "groups": [],
            }
        else:
            denominator = len(states)
            distributions[f"Week {week:02d}"] = {
                "status": "available",
                "minimum_group_size": MIN_COHORT_SIZE,
                "participants_with_observed_week": denominator,
                "groups": [
                    {
                        "pattern": str(state),
                        "participants": int(count),
                        "percentage": (
                            round(count / denominator * 100, 2)
                            if denominator
                            else None
                        ),
                    }
                    for state, count in sorted(counts.items())
                ],
            }

    return (
        pd.DataFrame(transitions),
        pd.DataFrame(overall_profiles),
        distributions,
    )


def _pattern_evolution(
    weekly: pd.DataFrame,
    changes: pd.DataFrame,
) -> tuple[list[dict], pd.DataFrame, pd.DataFrame, dict]:
    transition_frame, overall, distributions = _make_evolution_outputs(
        weekly,
        changes,
    )
    participants = []
    for _, row in overall.iterrows():
        participants.append(row.to_dict())
    return participants, transition_frame, overall, distributions


def _privacy_protected_distribution(values: pd.Series) -> dict:
    counts = values.value_counts(dropna=True)
    if not counts.empty and any(0 < int(count) < MIN_COHORT_SIZE for count in counts):
        return {
            "status": "suppressed",
            "minimum_group_size": MIN_COHORT_SIZE,
            "message": (
                "Entire distribution withheld because at least one pattern "
                "group contains fewer than five participants."
            ),
            "groups": [],
        }
    denominator = int(counts.sum())
    return {
        "status": "available",
        "minimum_group_size": MIN_COHORT_SIZE,
        "participants": denominator,
        "groups": [
            {
                "pattern": str(pattern),
                "participants": int(count),
                "percentage": round(int(count) / denominator * 100, 2),
            }
            for pattern, count in sorted(counts.items())
        ],
    }


def _evidence_level_distribution(participants: list[dict]) -> dict:
    participant_sets: dict[str, set[str]] = {}
    assessment_counts: dict[str, int] = {}
    for participant in participants:
        participant_code = str(participant["participant_reference"])
        for state in participant["weekly_pattern_states"]:
            level = str(state["evidence_level"])
            participant_sets.setdefault(level, set()).add(participant_code)
            assessment_counts[level] = assessment_counts.get(level, 0) + 1
    sparse = {
        level: len(codes)
        for level, codes in participant_sets.items()
        if 0 < len(codes) < MIN_COHORT_SIZE
    }
    if sparse:
        return {
            "status": "suppressed",
            "minimum_group_size": MIN_COHORT_SIZE,
            "message": (
                "Entire distribution withheld because at least one evidence "
                "level contains fewer than five participants."
            ),
            "groups": [],
        }
    return {
        "status": "available",
        "minimum_group_size": MIN_COHORT_SIZE,
        "groups": [
            {
                "evidence_level": level,
                "participants": len(participant_sets[level]),
                "participant_week_assessments": assessment_counts[level],
            }
            for level in sorted(participant_sets)
        ],
    }


def compare_rules_with_ml(
    overall_profiles: pd.DataFrame,
    assignments: pd.DataFrame | None,
) -> dict:
    if assignments is None or assignments.empty:
        return {
            "status": "unavailable",
            "reason": "No exploratory ML assignments were provided.",
            "student_ui_exposure": False,
        }
    required_ml = {"participant_reference", "cluster"}
    required_rule = {"participant_reference", "latest_pattern"}
    profiles = overall_profiles.rename(
        columns={"latest_pattern": "latest_pattern"}
    )
    if not required_ml.issubset(assignments.columns):
        return {
            "status": "unavailable",
            "reason": f"ML assignments need {sorted(required_ml)}.",
            "student_ui_exposure": False,
        }
    if not required_rule.issubset(profiles.columns):
        return {
            "status": "unavailable",
            "reason": f"Rule profiles need {sorted(required_rule)}.",
            "student_ui_exposure": False,
        }
    joined = profiles[
        ["participant_reference", "latest_pattern"]
    ].merge(
        assignments[["participant_reference", "cluster"]],
        on="participant_reference",
        how="inner",
        validate="one_to_one",
    )
    if joined.empty:
        return {
            "status": "unavailable",
            "reason": "No participants overlap between rule profiles and ML assignments.",
            "student_ui_exposure": False,
        }
    ari = float(
        adjusted_rand_score(
            joined["latest_pattern"],
            joined["cluster"],
        )
    )
    nmi = float(
        normalized_mutual_info_score(
            joined["latest_pattern"],
            joined["cluster"],
        )
    )
    crosstab = pd.crosstab(
        joined["latest_pattern"],
        joined["cluster"],
    )
    cells = []
    privacy_suppressed = bool((crosstab.to_numpy() > 0).any() and (
        (crosstab.to_numpy() > 0) & (crosstab.to_numpy() < MIN_COHORT_SIZE)
    ).any())
    if not privacy_suppressed:
        for pattern in crosstab.index:
            for cluster in crosstab.columns:
                cells.append(
                    {
                        "rule_pattern": str(pattern),
                        "exploratory_cluster": int(cluster),
                        "participants": int(crosstab.loc[pattern, cluster]),
                    }
                )
    return {
        "status": "measured",
        "comparison_unit": "one participant; latest rule-based pattern vs exploratory ML cluster",
        "participants_compared": int(len(joined)),
        "adjusted_rand_index": ari,
        "normalized_mutual_information": nmi,
        "contingency_table": (
            cells
            if not privacy_suppressed
            else None
        ),
        "contingency_table_status": (
            "suppressed_small_cell"
            if privacy_suppressed
            else "available"
        ),
        "correspondence_interpretation": (
            "Association metrics are reported as measured; cluster IDs and "
            "rule states are not assumed to be equivalent."
        ),
        "exploratory_ml_status": "Exploratory ML Pattern Discovery",
        "student_ui_exposure": False,
    }


def analyze_pattern_evolution(
    records: pd.DataFrame,
    ml_assignments: pd.DataFrame | None = None,
) -> dict:
    weekly = _prepare_weekly(records)
    weekly_changes, thresholds_by_week = _weekly_change_rows(weekly)
    participants, pattern_transitions, overall_profiles, distributions = (
        _pattern_evolution(
            weekly,
            weekly_changes,
        )
    )
    participant_weekly = _make_weekly_profile(weekly)
    state_rows = []
    for profile in participants:
        for state in profile["weekly_pattern_states"]:
            state_rows.append(
                {
                    "participant_reference": profile["participant_reference"],
                    "study_week": state["study_week"],
                    "pattern_state": state["pattern_state"],
                    "evidence_level": state["evidence_level"],
                    "supporting_indicators": "; ".join(
                        state["supporting_indicators"]
                    ),
                    "explanation": state["explanation"]["explanation"],
                    "week_changes": state["week_changes"],
                }
            )
    weekly_profile = participant_weekly.merge(
        pd.DataFrame(state_rows),
        on=["participant_reference", "study_week"],
        how="left",
        validate="one_to_one",
    )
    cohort_totals = {
        "participants_analyzed": int(len(overall_profiles)),
        "complete_six_week_trajectories": int(
            overall_profiles["complete_six_week_trajectory"].sum()
        ),
        "incomplete_trajectories": int(
            (~overall_profiles["complete_six_week_trajectory"]).sum()
        ),
        "observed_student_week_rows": int(len(weekly)),
    }
    state_counts = {}
    for week, distribution in distributions.items():
        if distribution["status"] == "available":
            state_counts[week] = {
                item["pattern"]: item["participants"]
                for item in distribution["groups"]
            }
        else:
            state_counts[week] = {"status": "suppressed"}

    overall_pattern_distribution = _privacy_protected_distribution(
        overall_profiles["dominant_observed_pattern"]
    )

    evolution_state_transitions = len(pattern_transitions)
    ml_comparison = compare_rules_with_ml(
        overall_profiles,
        ml_assignments,
    )
    evidence_distribution = _evidence_level_distribution(participants)
    return {
        "research_status": "explainable longitudinal pattern evolution",
        "student_ui_exposure": False,
        "recommendations_generated": False,
        "participant_weekly_profiles": weekly_profile,
        "participant_pattern_evolution": participants,
        "participant_pattern_transitions": pattern_transitions,
        "participant_overall_profiles": overall_profiles,
        "cohort_pattern_distribution": distributions,
        "overall_pattern_distribution": overall_pattern_distribution,
        "cohort_summary": {
            **cohort_totals,
            "pattern_transitions": evolution_state_transitions,
            "pattern_state_counts_by_week": state_counts,
            "overall_dominant_pattern_distribution": (
                overall_pattern_distribution
            ),
            "evidence_level_distribution": evidence_distribution,
            "privacy_minimum_group_size": MIN_COHORT_SIZE,
        },
        "ml_vs_rule_comparison": ml_comparison,
        "thresholds_by_week": thresholds_by_week,
        "methodology": {
            "longitudinal_unit": "One participant with up to six observed weekly records.",
            "no_missing_week_rows_created": True,
            "no_missing_values_imputed": True,
            "trend_minimum_observations": MIN_SLOPE_OBSERVATIONS,
            "substantial_change_reference_minimum_pairs": (
                MIN_SUBSTANTIAL_CHANGE_REFERENCE_PAIRS
            ),
            "substantial_change_definition": (
                "Q3 + 1.5*IQR of absolute observed adjacent-week changes "
                "available through the current week; threshold is prefix-specific."
            ),
            "ordinal_measurement": (
                "Follow-up prompting frequency in Week 1 is not equated with "
                "the Week 2-6 agreement measure."
            ),
            "evidence_level": {
                "Insufficient Evidence": "Fewer than two usable observations or no supported pattern.",
                "Limited Evidence": "Two or three valid observations; below the approved four-observation trend minimum.",
                "Moderate Evidence": "At least four valid observations across four weeks.",
                "Stronger Evidence": (
                    "Six-week coverage, fully direction-consistent observed changes, "
                    "a substantial change under the existing empirical rule, and "
                    "support from another relevant indicator."
                ),
                "probability_claim": False,
            },
            "pattern_rules": [
                "AI-Assisted Study Increasing requires an eligible positive AI-share slope and positive first-to-latest change.",
                "Independent Study Increasing requires eligible positive slopes for independent-study hours and share.",
                "Inconsistent Study Behaviour requires at least two observed direction reversals in AI share or total study hours.",
                "Study Behaviour Changing requires an observed change beyond the prefix-specific empirical substantial-change fence.",
                "Workload-Associated Change requires a workload category change in the same exact adjacent-week pair as a substantial study/prompt change; this is co-occurrence only.",
                "Balanced and Consistent requires at least four valid weeks, both study modes observed, and no substantial share changes under the empirical fence; it does not mean an equal share.",
                "Otherwise use Insufficient Evidence rather than forcing a label.",
            ],
            "future_leakage": (
                "Each Week N state uses participant observations and cohort "
                "substantial-change references through Week N only."
            ),
        },
        "limitations": [
            "Self-reported measures do not establish learning gain or outcome.",
            "Six weeks is a short observation period.",
            "The Week 1 and repeat-week follow-up-prompt questions use different measures.",
            "Substantial-change fences are empirical cohort references, not validated educational thresholds.",
            "Rule-based states are descriptive and not validated student classifications.",
            "The ML cluster comparison is exploratory and is not the rule-based pattern engine.",
        ],
    }


def write_pattern_evolution(
    records: pd.DataFrame | None = None,
    ml_assignments: pd.DataFrame | None = None,
) -> dict:
    if records is None:
        records = pd.read_csv(WEEKLY_INPUT_FILE)
    if ml_assignments is None and ML_ASSIGNMENTS_FILE.exists():
        ml_assignments = pd.read_csv(ML_ASSIGNMENTS_FILE)
    report = analyze_pattern_evolution(records, ml_assignments)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    weekly_csv = report["participant_weekly_profiles"].copy()
    weekly_csv["week_changes"] = weekly_csv["week_changes"].map(_json_dumps)
    weekly_csv.to_csv(
        PARTICIPANT_WEEKLY_PROFILE_FILE,
        index=False,
    )
    report["participant_pattern_transitions"].to_csv(
        PATTERN_TRANSITIONS_FILE,
        index=False,
    )
    overall_csv = report["participant_overall_profiles"].copy()
    overall_csv["pattern_transitions"] = overall_csv[
        "pattern_transitions"
    ].map(_json_dumps)
    overall_csv["overall_direction"] = overall_csv["overall_direction"].map(
        _json_dumps
    )
    overall_csv["strongest_behavioural_changes"] = overall_csv[
        "strongest_behavioural_changes"
    ].map(_json_dumps)
    overall_csv["most_variable_indicators"] = overall_csv[
        "most_variable_indicators"
    ].map(_json_dumps)
    overall_csv["evidence_coverage"] = overall_csv["evidence_coverage"].map(_json_dumps)
    overall_csv["indicator_summaries"] = overall_csv["indicator_summaries"].map(
        _json_dumps
    )
    overall_csv["limitations"] = overall_csv["limitations"].map(_json_dumps)
    overall_csv.to_csv(OVERALL_PROFILES_FILE, index=False)

    json_report = {
        key: value
        for key, value in report.items()
        if key
        not in {
            "participant_weekly_profiles",
            "participant_pattern_transitions",
            "participant_overall_profiles",
        }
    }
    json_report["participant_pattern_evolution"] = report[
        "participant_pattern_evolution"
    ]
    PATTERN_EVOLUTION_FILE.write_text(
        json.dumps(
            _json_safe(json_report),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    COHORT_PATTERN_REPORT_FILE.write_text(
        json.dumps(
            {
                "cohort_summary": report["cohort_summary"],
                "weekly_pattern_distribution": report[
                    "cohort_pattern_distribution"
                ],
                "overall_pattern_distribution": report[
                    "overall_pattern_distribution"
                ],
                "privacy_minimum_group_size": MIN_COHORT_SIZE,
                "participant_codes_included": False,
                "individual_records_included": False,
            },
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    ML_RULE_COMPARISON_FILE.write_text(
        json.dumps(
            report["ml_vs_rule_comparison"],
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return report


def _json_default(value):
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.floating):
        result = float(value)
        return result if np.isfinite(result) else None
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if pd.isna(value):
        return None
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _json_dumps(value):
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        allow_nan=False,
    )

