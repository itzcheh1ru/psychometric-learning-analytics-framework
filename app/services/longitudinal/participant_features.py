"""Build participant-level summaries, observed transitions, and profiles."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from app.services.longitudinal.ml.config import REPORT_DIR

BASE_DIR = Path(__file__).resolve().parents[3]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PARTICIPANT_FEATURES_FILE = (
    PROCESSED_DIR / "component3_participant_longitudinal_features.csv"
)
TRANSITIONS_FILE = PROCESSED_DIR / "component3_weekly_transitions.csv"
PARTICIPANT_PROFILES_FILE = (
    PROCESSED_DIR / "component3_six_week_participant_profiles.csv"
)
METHOD_REPORT_FILE = REPORT_DIR / "longitudinal_feature_methodology.json"

WEEKS = tuple(range(1, 7))
MIN_SLOPE_OBSERVATIONS = 4
MIN_SUBSTANTIAL_CHANGE_REFERENCE_PAIRS = 20

NUMERIC_METRICS = (
    "ai_study_hours",
    "independent_study_hours",
    "total_study_hours",
    "ai_study_share",
    "independent_study_share",
    "ai_sessions",
    "prompt_frequency",
)

PROFILE_FIELDS = (
    "ai_study_hours",
    "independent_study_hours",
    "total_study_hours",
    "ai_study_share",
    "independent_study_share",
    "ai_sessions",
    "prompt_frequency",
    "prompt_purpose",
    "other_prompt_purposes",
    "prompt_detail",
    "follow_up_prompt_behaviour",
    "follow_up_prompt_measure",
    "learning_activity",
    "study_methods",
    "workload_pressure",
    "perceived_productivity",
    "prompt_change",
    "prompt_change_reason",
    "prompt_detail_change",
)

ORDINAL_RANKS = {
    "workload_pressure": {
        "Low": 1,
        "Moderate": 2,
        "High": 3,
    },
    "perceived_productivity": {
        "Very unproductive": 1,
        "Somewhat unproductive": 2,
        "Neutral": 3,
        "Somewhat productive": 4,
        "Very productive": 5,
    },
    "prompt_detail": {str(value): value for value in range(1, 6)},
    "follow_up_prompt_behaviour": {
        "Never": 1,
        "Rarely": 2,
        "Sometimes": 3,
        "Often": 4,
        "Very often": 5,
        "Strongly Disagree": 1,
        "Disagree": 2,
        "Neutral": 3,
        "Agree": 4,
        "Strongly agree": 5,
    },
}

CATEGORICAL_FIELDS = (
    "learning_activity",
    "prompt_purpose",
    "workload_pressure",
    "perceived_productivity",
    "prompt_detail",
    "prompt_change",
    "prompt_change_reason",
    "prompt_detail_change",
)


def _week_number(value):
    if pd.isna(value):
        return None
    match = re.search(r"\d+", str(value))
    if match is None:
        return None
    week = int(match.group())
    return week if week in WEEKS else None


def _prepare_weekly_records(records: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(records, pd.DataFrame):
        raise TypeError("Longitudinal input must be a pandas DataFrame.")
    required = {"participant_reference", "study_week"}
    missing = required - set(records.columns)
    if missing:
        raise ValueError(f"Missing longitudinal identity columns: {sorted(missing)}")

    weekly = records.copy()
    weekly["study_week"] = weekly["study_week"].map(_week_number)
    if weekly["study_week"].isna().any():
        raise ValueError("Study weeks must identify an integer from 1 through 6.")
    weekly["study_week"] = weekly["study_week"].astype(int)
    if weekly["participant_reference"].isna().any():
        raise ValueError("Participant references cannot be missing.")
    duplicate_mask = weekly.duplicated(
        ["participant_reference", "study_week"],
        keep=False,
    )
    if duplicate_mask.any():
        raise ValueError(
            "Longitudinal input contains duplicate participant-week records."
        )

    from app.services.longitudinal.feature_engineering import generate_indicators

    weekly = generate_indicators(weekly)
    if "total_study_hours" not in weekly:
        weekly["total_study_hours"] = weekly["total_recorded_study_hours"]
    if "prompt_frequency" not in weekly:
        weekly["prompt_frequency"] = pd.to_numeric(
            weekly.get("prompt_count", pd.Series(pd.NA, index=weekly.index)),
            errors="coerce",
        )
    return weekly.sort_values(
        ["participant_reference", "study_week"],
        kind="stable",
    ).reset_index(drop=True)


def _optional_float(value):
    return None if pd.isna(value) else float(value)


def _direction(change):
    if change is None or pd.isna(change):
        return None
    if np.isclose(float(change), 0.0):
        return "no_change"
    return "increasing" if float(change) > 0 else "decreasing"


def _category_values(value) -> list[str] | None:
    if pd.isna(value):
        return None
    return [
        item.strip()
        for item in str(value).split(";")
        if item.strip()
    ]


def _category_transition(source, target, *, multi_select=False):
    if pd.isna(source) or pd.isna(target):
        return None, None
    if multi_select:
        source_values = set(_category_values(source) or [])
        target_values = set(_category_values(target) or [])
        union = source_values | target_values
        similarity = (
            len(source_values & target_values) / len(union)
            if union
            else 1.0
        )
        return source_values != target_values, similarity
    return str(source) != str(target), None


def _build_transition_dataset(weekly: pd.DataFrame) -> pd.DataFrame:
    transition_frames = []
    for from_week in range(1, 6):
        to_week = from_week + 1
        source = weekly.loc[weekly["study_week"] == from_week].copy()
        target = weekly.loc[weekly["study_week"] == to_week].copy()
        source = source.rename(
            columns={
                column: f"from_{column}"
                for column in source.columns
                if column not in {"participant_reference", "study_week"}
            }
        ).rename(columns={"study_week": "from_study_week"})
        target = target.rename(
            columns={
                column: f"to_{column}"
                for column in target.columns
                if column not in {"participant_reference", "study_week"}
            }
        ).rename(columns={"study_week": "to_study_week"})
        pair = source.merge(
            target,
            on="participant_reference",
            how="inner",
            validate="one_to_one",
        )
        pair["transition_id"] = f"{from_week:02d}_to_{to_week:02d}"
        pair["transition_label"] = (
            f"Week {from_week:02d} → Week {to_week:02d}"
        )

        for metric in NUMERIC_METRICS:
            from_column = f"from_{metric}"
            to_column = f"to_{metric}"
            if from_column not in pair:
                pair[from_column] = np.nan
            if to_column not in pair:
                pair[to_column] = np.nan
            pair[f"{metric}_change"] = (
                pd.to_numeric(pair[to_column], errors="coerce")
                - pd.to_numeric(pair[from_column], errors="coerce")
            )
            pair[f"{metric}_direction"] = pair[
                f"{metric}_change"
            ].map(_direction)

        for field in CATEGORICAL_FIELDS:
            from_column = f"from_{field}"
            to_column = f"to_{field}"
            if from_column not in pair:
                pair[from_column] = pd.NA
            if to_column not in pair:
                pair[to_column] = pd.NA
            values = [
                _category_transition(left, right)
                for left, right in zip(pair[from_column], pair[to_column])
            ]
            pair[f"{field}_changed"] = pd.array(
                [changed for changed, _ in values],
                dtype="boolean",
            )
            pair[f"{field}_transition"] = [
                (
                    f"{left} → {right}"
                    if changed is not None
                    else None
                )
                for left, right, (changed, _) in zip(
                    pair[from_column],
                    pair[to_column],
                    values,
                )
            ]

        for field in ("study_methods", "other_prompt_purposes"):
            from_column = f"from_{field}"
            to_column = f"to_{field}"
            if from_column not in pair:
                pair[from_column] = pd.NA
            if to_column not in pair:
                pair[to_column] = pd.NA
            values = [
                _category_transition(left, right, multi_select=True)
                for left, right in zip(pair[from_column], pair[to_column])
            ]
            pair[f"{field}_changed"] = pd.array(
                [changed for changed, _ in values],
                dtype="boolean",
            )
            pair[f"{field}_jaccard_similarity"] = [
                similarity for _, similarity in values
            ]

        from_measure = pair.get(
            "from_follow_up_prompt_measure",
            pd.Series(pd.NA, index=pair.index),
        )
        to_measure = pair.get(
            "to_follow_up_prompt_measure",
            pd.Series(pd.NA, index=pair.index),
        )
        compatible_measure = (
            from_measure.notna()
            & to_measure.notna()
            & (
                from_measure.astype("string").fillna("")
                == to_measure.astype("string").fillna("")
            )
        )
        pair["follow_up_prompt_measure_comparable"] = compatible_measure
        from_follow_up = pair.get(
            "from_follow_up_prompt_behaviour",
            pd.Series(pd.NA, index=pair.index),
        )
        to_follow_up = pair.get(
            "to_follow_up_prompt_behaviour",
            pd.Series(pd.NA, index=pair.index),
        )
        follow_up_changed = [
            (
                _category_transition(left, right)[0]
                if comparable
                else None
            )
            for left, right, comparable in zip(
                from_follow_up,
                to_follow_up,
                compatible_measure,
            )
        ]
        pair["follow_up_prompt_behaviour_changed"] = pd.array(
            follow_up_changed,
            dtype="boolean",
        )

        transition_frames.append(pair)

    if not transition_frames:
        return pd.DataFrame()
    transitions = pd.concat(transition_frames, ignore_index=True, sort=False)
    return transitions.sort_values(
        ["participant_reference", "from_study_week"],
        kind="stable",
    ).reset_index(drop=True)


def _substantial_change_thresholds(transitions: pd.DataFrame) -> dict:
    thresholds = {}
    for metric in NUMERIC_METRICS:
        changes = pd.to_numeric(
            transitions.get(
                f"{metric}_change",
                pd.Series(dtype=float),
            ),
            errors="coerce",
        ).abs().dropna()
        threshold = None
        if len(changes) >= MIN_SUBSTANTIAL_CHANGE_REFERENCE_PAIRS:
            first_quartile, third_quartile = np.quantile(
                changes,
                [0.25, 0.75],
            )
            threshold = float(
                third_quartile
                + 1.5 * (third_quartile - first_quartile)
            )
        thresholds[metric] = {
            "threshold": threshold,
            "valid_adjacent_transition_changes": int(len(changes)),
            "unit": (
                "percentage_points"
                if metric.endswith("_share")
                else "hours"
                if "hours" in metric
                else "count"
            ),
        }
        flag_column = f"{metric}_substantial_change"
        flags = pd.Series(pd.NA, index=transitions.index, dtype="boolean")
        if threshold is not None:
            flags = changes.reindex(transitions.index).abs().gt(threshold).astype(
                "boolean"
            )
        transitions[flag_column] = flags
    if thresholds and any(value["threshold"] is not None for value in thresholds.values()):
        available_flags = [
            f"{metric}_substantial_change"
            for metric, value in thresholds.items()
            if value["threshold"] is not None
        ]
        transitions["substantial_change_any_metric"] = (
            transitions[available_flags].fillna(False).any(axis=1)
        ).astype("boolean")
    else:
        transitions["substantial_change_any_metric"] = pd.Series(
            pd.NA,
            index=transitions.index,
            dtype="boolean",
        )
    return thresholds


def _numeric_profile(
    participant: str,
    group: pd.DataFrame,
    transitions: pd.DataFrame,
    metric: str,
    threshold: dict,
) -> dict:
    values = pd.to_numeric(
        group.get(metric, pd.Series(pd.NA, index=group.index)),
        errors="coerce",
    )
    observed = group.loc[values.notna(), ["study_week"]].copy()
    observed["_value"] = values.loc[values.notna()].to_numpy()
    observed = observed.sort_values("study_week", kind="stable")
    count = int(len(observed))
    week_01 = group.loc[group["study_week"] == 1, metric]
    week_06 = group.loc[group["study_week"] == 6, metric]
    first = observed.iloc[0] if count else None
    latest = observed.iloc[-1] if count else None
    numeric_values = observed["_value"].astype(float)
    mean = float(numeric_values.mean()) if count else None
    standard_deviation = (
        float(numeric_values.std(ddof=1))
        if count >= 2
        else None
    )
    coefficient_of_variation = (
        standard_deviation / mean
        if standard_deviation is not None and mean is not None and mean > 0
        else None
    )
    slope = None
    if count >= MIN_SLOPE_OBSERVATIONS and observed["study_week"].nunique() >= 4:
        slope = float(
            np.polyfit(
                observed["study_week"].astype(float),
                numeric_values,
                1,
            )[0]
        )

    participant_transitions = transitions.loc[
        transitions["participant_reference"] == participant
    ].sort_values("from_study_week", kind="stable")
    deltas = participant_transitions.loc[
        participant_transitions[f"{metric}_change"].notna(),
        ["from_study_week", "to_study_week", f"{metric}_change"],
    ]
    nonzero_directions = []
    previous_to_week = None
    reversal_count = 0
    same_direction_pairs = 0
    direction_comparisons = 0
    for row in deltas.itertuples(index=False, name=None):
        from_week, to_week, change = row
        direction = int(np.sign(change))
        if direction == 0:
            previous_to_week = None
            continue
        if (
            nonzero_directions
            and previous_to_week == from_week
        ):
            direction_comparisons += 1
            if nonzero_directions[-1] != direction:
                reversal_count += 1
            else:
                same_direction_pairs += 1
        nonzero_directions.append(direction)
        previous_to_week = to_week

    valid_delta_count = int(deltas.shape[0])
    substantial_count = None
    if threshold["threshold"] is not None and valid_delta_count:
        flags = participant_transitions[f"{metric}_substantial_change"]
        substantial_count = int(flags.fillna(False).sum())
    profile = {
        f"{metric}_week_01": _optional_float(week_01.iloc[0]) if len(week_01) else None,
        f"{metric}_week_06": _optional_float(week_06.iloc[0]) if len(week_06) else None,
        f"{metric}_first_observed": _optional_float(first["_value"]) if first is not None else None,
        f"{metric}_first_observed_week": int(first["study_week"]) if first is not None else None,
        f"{metric}_latest_observed": _optional_float(latest["_value"]) if latest is not None else None,
        f"{metric}_latest_observed_week": int(latest["study_week"]) if latest is not None else None,
        f"{metric}_first_to_last_change": (
            float(latest["_value"] - first["_value"])
            if first is not None and latest is not None and count >= 2
            else None
        ),
        f"{metric}_first_to_last_direction": (
            _direction(latest["_value"] - first["_value"])
            if first is not None and latest is not None and count >= 2
            else None
        ),
        f"{metric}_valid_observation_count": count,
        f"{metric}_mean": mean,
        f"{metric}_median": float(numeric_values.median()) if count else None,
        f"{metric}_minimum": float(numeric_values.min()) if count else None,
        f"{metric}_maximum": float(numeric_values.max()) if count else None,
        f"{metric}_standard_deviation": standard_deviation,
        f"{metric}_coefficient_of_variation": coefficient_of_variation,
        f"{metric}_linear_slope_per_week": slope,
        f"{metric}_trend_direction": _direction(slope),
        f"{metric}_valid_adjacent_change_count": valid_delta_count,
        f"{metric}_direction_reversal_count": (
            reversal_count if direction_comparisons else None
        ),
        f"{metric}_direction_consistency_ratio": (
            same_direction_pairs / direction_comparisons
            if direction_comparisons
            else None
        ),
        f"{metric}_substantial_change_count": substantial_count,
    }
    return profile


def _ordinal_trend(values: pd.Series, weeks: pd.Series) -> tuple[float | None, str | None]:
    valid = values.notna() & weeks.notna()
    observed_values = values.loc[valid].astype(float)
    observed_weeks = weeks.loc[valid].astype(float)
    if len(observed_values) < MIN_SLOPE_OBSERVATIONS:
        return None, None
    if observed_weeks.nunique() < 4:
        return None, None
    if observed_values.nunique() == 1:
        return None, "no_variation"
    rho = float(spearmanr(observed_weeks, observed_values).statistic)
    return rho, _direction(rho)


def _ordinal_profile(
    group: pd.DataFrame,
    field: str,
    ranks: dict[str, int],
    transitions: pd.DataFrame,
    *,
    transition_comparison_field: str | None = None,
) -> dict:
    if field == "follow_up_prompt_behaviour":
        repeated = group["follow_up_prompt_measure"].eq("agreement") if "follow_up_prompt_measure" in group else pd.Series(False, index=group.index)
        values = group.get(field, pd.Series(pd.NA, index=group.index)).where(repeated)
    else:
        values = group.get(field, pd.Series(pd.NA, index=group.index))
    observed = group.loc[values.notna(), ["study_week"]].copy()
    observed["_value"] = values.loc[values.notna()].astype(str).to_numpy()
    if field == "prompt_detail":
        prompt_detail_rank = pd.to_numeric(
            observed["_value"],
            errors="coerce",
        )
        observed["_rank"] = prompt_detail_rank.map(
            lambda value: ranks.get(str(int(value)))
            if pd.notna(value)
            else np.nan
        )
    else:
        observed["_rank"] = observed["_value"].map(ranks)
    observed = observed.sort_values("study_week", kind="stable")
    count = int(len(observed))
    first = observed.iloc[0] if count else None
    latest = observed.iloc[-1] if count else None
    mapped_values = observed["_rank"]
    rho, trend_direction = _ordinal_trend(
        mapped_values,
        observed["study_week"],
    )
    category_field = transition_comparison_field or field
    changed_column = f"{category_field}_changed"
    participant_transitions = transitions.loc[
        transitions["participant_reference"]
        == group["participant_reference"].iloc[0]
    ].sort_values("from_study_week", kind="stable")
    if field == "follow_up_prompt_behaviour":
        participant_transitions = participant_transitions.loc[
            participant_transitions["follow_up_prompt_measure_comparable"]
        ]
        changed_column = "follow_up_prompt_behaviour_changed"
    changed = (
        participant_transitions[changed_column].dropna()
        if changed_column in participant_transitions
        else pd.Series(dtype="boolean")
    )
    comparable_count = int(len(changed))
    transition_count = int(changed.sum()) if comparable_count else None
    stability_rate = (
        float((~changed).sum() / comparable_count)
        if comparable_count
        else None
    )
    week_01 = group.loc[group["study_week"] == 1, field]
    week_06 = group.loc[group["study_week"] == 6, field]
    first_last_direction = None
    if first is not None and latest is not None and count >= 2:
        first_rank = first["_rank"]
        latest_rank = latest["_rank"]
        if pd.notna(first_rank) and pd.notna(latest_rank):
            first_last_direction = _direction(latest_rank - first_rank)
    return {
        f"{field}_week_01": week_01.iloc[0] if len(week_01) else None,
        f"{field}_week_06": week_06.iloc[0] if len(week_06) else None,
        f"{field}_first_observed": first["_value"] if first is not None else None,
        f"{field}_first_observed_week": int(first["study_week"]) if first is not None else None,
        f"{field}_latest_observed": latest["_value"] if latest is not None else None,
        f"{field}_latest_observed_week": int(latest["study_week"]) if latest is not None else None,
        f"{field}_first_to_last_direction": first_last_direction,
        f"{field}_valid_observation_count": count,
        f"{field}_ordered_minimum": (
            observed.sort_values("_rank", na_position="last").iloc[0]["_value"]
            if count and observed["_rank"].notna().any()
            else None
        ),
        f"{field}_ordered_maximum": (
            observed.sort_values("_rank", na_position="last").iloc[-1]["_value"]
            if count and observed["_rank"].notna().any()
            else None
        ),
        f"{field}_trend_spearman_rho": rho,
        f"{field}_trend_direction": trend_direction,
        f"{field}_category_transition_count": transition_count,
        f"{field}_comparable_adjacent_transition_count": comparable_count,
        f"{field}_category_stability_rate": stability_rate,
    }


def _categorical_profile(
    group: pd.DataFrame,
    field: str,
    transitions: pd.DataFrame,
    *,
    multi_select: bool = False,
) -> dict:
    values = group.get(field, pd.Series(pd.NA, index=group.index))
    observed = group.loc[values.notna(), ["study_week"]].copy()
    observed["_value"] = values.loc[values.notna()].astype(str).to_numpy()
    observed = observed.sort_values("study_week", kind="stable")
    count = int(len(observed))
    participant = group["participant_reference"].iloc[0]
    participant_transitions = transitions.loc[
        transitions["participant_reference"] == participant
    ].sort_values("from_study_week", kind="stable")
    changed_column = f"{field}_changed"
    if changed_column in participant_transitions:
        changed = participant_transitions[changed_column].dropna()
    else:
        changed = pd.Series(dtype="boolean")
    transition_count = int(changed.sum()) if len(changed) else None
    stability_rate = (
        float((~changed).sum() / len(changed))
        if len(changed)
        else None
    )
    result = {
        f"{field}_week_01": (
            group.loc[group["study_week"] == 1, field].iloc[0]
            if (group["study_week"] == 1).any()
            else None
        ),
        f"{field}_week_06": (
            group.loc[group["study_week"] == 6, field].iloc[0]
            if (group["study_week"] == 6).any()
            else None
        ),
        f"{field}_first_observed": observed.iloc[0]["_value"] if count else None,
        f"{field}_first_observed_week": int(observed.iloc[0]["study_week"]) if count else None,
        f"{field}_latest_observed": observed.iloc[-1]["_value"] if count else None,
        f"{field}_latest_observed_week": int(observed.iloc[-1]["study_week"]) if count else None,
        f"{field}_valid_observation_count": count,
        f"{field}_unique_value_count": int(observed["_value"].nunique()) if count else 0,
        f"{field}_category_transition_count": transition_count,
        f"{field}_comparable_adjacent_transition_count": int(len(changed)),
        f"{field}_category_stability_rate": stability_rate,
    }
    if multi_select:
        jaccard_column = f"{field}_jaccard_similarity"
        jaccard_values = (
            pd.to_numeric(participant_transitions[jaccard_column], errors="coerce")
            .dropna()
            if jaccard_column in participant_transitions
            else pd.Series(dtype=float)
        )
        result[f"{field}_mean_jaccard_similarity"] = (
            float(jaccard_values.mean()) if len(jaccard_values) else None
        )
    return result


def _participant_features(
    weekly: pd.DataFrame,
    transitions: pd.DataFrame,
    thresholds: dict,
) -> pd.DataFrame:
    rows = []
    for participant, group in weekly.groupby(
        "participant_reference",
        sort=True,
        dropna=False,
    ):
        group = group.sort_values("study_week", kind="stable")
        participant_transitions = transitions.loc[
            transitions["participant_reference"] == participant
        ]
        observed_weeks = group["study_week"].tolist()
        missing_weeks = [week for week in WEEKS if week not in observed_weeks]
        row = {
            "participant_reference": participant,
            "observed_week_count": len(observed_weeks),
            "observed_weeks": ";".join(str(week) for week in observed_weeks),
            "missing_study_weeks": ";".join(str(week) for week in missing_weeks),
            "complete_six_week_trajectory": len(observed_weeks) == len(WEEKS),
            "observed_adjacent_transition_count": int(
                len(participant_transitions)
            ),
        }
        for metric in NUMERIC_METRICS:
            row.update(
                _numeric_profile(
                    participant,
                    group,
                    transitions,
                    metric,
                    thresholds[metric],
                )
            )

        for field, ranks in ORDINAL_RANKS.items():
            if (
                field == "follow_up_prompt_behaviour"
                and field in group.columns
            ):
                baseline = group.loc[group["study_week"] == 1, field]
                if "follow_up_prompt_measure" in group:
                    repeat_group = group.loc[
                        group["study_week"].ge(2)
                        & group["follow_up_prompt_measure"].eq("agreement")
                    ]
                else:
                    repeat_group = group.iloc[0:0]
                row["follow_up_prompt_behaviour_baseline_week_01"] = (
                    baseline.iloc[0] if len(baseline) else None
                )
                row["follow_up_prompt_behaviour_repeat_measure"] = "agreement"
                row["follow_up_prompt_behaviour_repeat_week_observation_count"] = int(
                    repeat_group[field].notna().sum()
                )
                repeat_ranks = repeat_group[field].map(ranks)
                rho, trend = _ordinal_trend(
                    repeat_ranks,
                    repeat_group["study_week"],
                )
                row["follow_up_prompt_behaviour_repeat_week_spearman_rho"] = rho
                row["follow_up_prompt_behaviour_repeat_week_trend_direction"] = trend
                row.update(
                    _ordinal_profile(
                        group,
                        field,
                        ranks,
                        transitions,
                    )
                )
            elif field in group.columns:
                row.update(
                    _ordinal_profile(
                        group,
                        field,
                        ranks,
                        transitions,
                    )
                )

        for field in CATEGORICAL_FIELDS:
            if field in ORDINAL_RANKS or field not in group.columns:
                continue
            row.update(_categorical_profile(group, field, transitions))
        for field in ("study_methods", "other_prompt_purposes"):
            if field in group.columns:
                row.update(
                    _categorical_profile(
                        group,
                        field,
                        transitions,
                        multi_select=True,
                    )
                )

        row["substantial_change_interval_count"] = (
            int(
                participant_transitions[
                    "substantial_change_any_metric"
                ].fillna(False).sum()
            )
            if (
                not participant_transitions.empty
                and participant_transitions[
                    "substantial_change_any_metric"
                ].notna().any()
            )
            else None
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _profile_dataset(weekly: pd.DataFrame) -> pd.DataFrame:
    participants = sorted(weekly["participant_reference"].dropna().unique())
    profiles = pd.DataFrame({"participant_reference": participants})
    for week in WEEKS:
        week_rows = (
            weekly.loc[weekly["study_week"] == week]
            .set_index("participant_reference")
            .reindex(participants)
        )
        for field in PROFILE_FIELDS:
            values = (
                week_rows[field]
                if field in week_rows
                else pd.Series(pd.NA, index=week_rows.index)
            )
            profiles[f"week_{week:02d}_{field}"] = values.to_numpy()

    observed_weeks = {
        participant: set(group["study_week"].astype(int))
        for participant, group in weekly.groupby(
            "participant_reference",
            sort=False,
        )
    }
    profiles["observed_weeks"] = profiles["participant_reference"].map(
        lambda participant: ";".join(
            str(week) for week in WEEKS
            if week in observed_weeks[participant]
        )
    )
    profiles["observed_week_count"] = profiles["participant_reference"].map(
        lambda participant: len(observed_weeks[participant])
    )
    profiles["missing_study_weeks"] = profiles["participant_reference"].map(
        lambda participant: ";".join(
            str(week) for week in WEEKS
            if week not in observed_weeks[participant]
        )
    )
    profiles["complete_six_week_trajectory"] = (
        profiles["observed_week_count"] == len(WEEKS)
    )
    return profiles


def build_longitudinal_datasets(
    records: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Return one participant summary, observed adjacent transitions, and a wide profile."""
    weekly = _prepare_weekly_records(records)
    transitions = _build_transition_dataset(weekly)
    thresholds = _substantial_change_thresholds(transitions)
    participant_features = _participant_features(
        weekly,
        transitions,
        thresholds,
    )
    profiles = _profile_dataset(weekly)
    method_report = {
        "participant_unit": "One row per participant_reference.",
        "transition_unit": (
            "One row per participant and observed adjacent calendar-week pair; "
            "repeated transitions within a participant are not independent participants."
        ),
        "profile_unit": "One row per participant with six explicit week slots.",
        "missing_values": (
            "No missing response is replaced. Statistics use only non-missing "
            "values for the relevant field. A missing participant-week creates "
            "no transition row for either adjacent pair."
        ),
        "first_and_latest": (
            "Week 1 and Week 6 fields use only those exact study weeks. "
            "First/latest observed fields use the earliest/latest non-missing "
            "value for that feature and report its study week."
        ),
        "week_to_week_changes": (
            "Changes and transitions use exact adjacent calendar weeks only. "
            "No Week 1 to Week 3 comparison is labelled a weekly change."
        ),
        "numeric_summary_statistics": {
            "metrics": list(NUMERIC_METRICS),
            "mean_median_minimum_maximum": (
                "Computed from non-missing participant-week values for that "
                "metric."
            ),
            "standard_deviation": (
                "Sample standard deviation (ddof=1); null with fewer than "
                "two valid observations."
            ),
            "coefficient_of_variation": (
                "Sample standard deviation divided by the positive mean; null "
                "when the mean is zero or fewer than two observations exist."
            ),
            "linear_slope": (
                f"OLS slope against actual study_week, only with at least "
                f"{MIN_SLOPE_OBSERVATIONS} valid observations at four or more "
                "distinct study weeks."
            ),
            "direction_reversals": (
                "Count of sign reversals between non-zero changes on contiguous "
                "adjacent-week edges; gaps and zero changes break comparisons."
            ),
        },
        "ordinal_trends": {
            "fields": [
                "workload_pressure",
                "perceived_productivity",
                "prompt_detail",
                "follow_up_prompt_behaviour",
            ],
            "method": (
                "Spearman rank correlation with actual study_week for at least "
                f"{MIN_SLOPE_OBSERVATIONS} observed values from four distinct "
                "weeks. Ordinal category steps are not treated as equal intervals."
            ),
            "follow_up_prompt_behaviour": (
                "Week 1 baseline frequency is kept separate. Repeated trend and "
                "transition summaries use only observed Week 2–6 agreement items."
            ),
        },
        "substantial_change": {
            "definition": (
                "A numeric adjacent-week absolute change strictly greater than "
                "the metric's cohort reference fence: Q3 + 1.5 * IQR of observed "
                "absolute adjacent-week changes."
            ),
            "minimum_reference_pairs": MIN_SUBSTANTIAL_CHANGE_REFERENCE_PAIRS,
            "thresholds": thresholds,
            "interpretation": (
                "A descriptive, dataset-relative flag only; it is not a validated "
                "educational, clinical, or adverse-change threshold."
            ),
        },
        "transitions": {
            "calendar_pairs": [
                f"Week {week:02d} → Week {week + 1:02d}"
                for week in range(1, 6)
            ],
            "record_rule": (
                "Include a pair only when both participant-week records exist. "
                "Field-level differences remain null if either endpoint is missing."
            ),
        },
        "output_row_counts": {
            "participants": int(len(participant_features)),
            "adjacent_transition_records": int(len(transitions)),
            "participant_profiles": int(len(profiles)),
        },
    }
    return participant_features, transitions, profiles, method_report


def write_longitudinal_datasets(records: pd.DataFrame) -> dict[str, pd.DataFrame]:
    participant_features, transitions, profiles, method_report = (
        build_longitudinal_datasets(records)
    )
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    METHOD_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    participant_features.to_csv(PARTICIPANT_FEATURES_FILE, index=False)
    transitions.to_csv(TRANSITIONS_FILE, index=False)
    profiles.to_csv(PARTICIPANT_PROFILES_FILE, index=False)
    METHOD_REPORT_FILE.write_text(
        json.dumps(
            method_report,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "participant_features": participant_features,
        "transitions": transitions,
        "profiles": profiles,
    }
