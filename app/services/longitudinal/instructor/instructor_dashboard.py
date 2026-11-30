"""Privacy-protected, aggregate-only instructor analytics."""

import math
import re
from typing import Any

import pandas as pd

from app.services.longitudinal.analysis_service import analysis_service

MIN_COHORT_SIZE = 5
STABLE_CHANGE_THRESHOLD_PP = 5.0
FILTER_COLUMNS = {
    "academic_year": ("academic_year", "academic year"),
    "faculty": ("faculty",),
    "programme": ("programme", "program"),
}
CATEGORIES = {
    "productivity": (
        "Very unproductive",
        "Somewhat unproductive",
        "Neutral",
        "Somewhat productive",
        "Very productive",
    ),
    "workload": ("Low", "Moderate", "High"),
}


class InstructorDashboardFilterError(ValueError):
    """Raised when an instructor filter is unsupported or invalid."""


def _week_number(value: Any) -> int | None:
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else None


def _json_number(value: Any) -> float | None:
    if pd.isna(value):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def _normalise_metadata_column(df: pd.DataFrame, field: str) -> str | None:
    candidates = FILTER_COLUMNS[field]
    normalized = {
        re.sub(r"[\s_-]+", "", str(column)).casefold(): str(column)
        for column in df.columns
    }
    return next(
        (
            normalized[re.sub(r"[\s_-]+", "", candidate).casefold()]
            for candidate in candidates
            if re.sub(r"[\s_-]+", "", candidate).casefold() in normalized
        ),
        None,
    )


def _filter_metadata(
    df: pd.DataFrame, field: str, selected: str | None
) -> pd.DataFrame:
    column = _normalise_metadata_column(df, field)
    if selected is None:
        return df
    if column is None:
        raise InstructorDashboardFilterError(
            f"{field.replace('_', ' ').title()} filtering is unavailable "
            "because that metadata is not present in the research dataset."
        )
    values = df[column].fillna("").astype(str).str.strip()
    if selected not in set(values[values.ne("")]):
        raise InstructorDashboardFilterError(
            f"Selected {field.replace('_', ' ')} is not available."
        )
    return df.loc[values.eq(selected)].copy()


def _participant_measure_count(frame: pd.DataFrame) -> int:
    return int(frame["participant_reference"].nunique())


def _suppressed(reason: str = "Fewer than 5 participants.") -> dict:
    return {
        "status": "suppressed",
        "value": None,
        "participants": None,
        "message": reason,
    }


def _safe_mean(
    frame: pd.DataFrame,
    column: str,
    minimum: int,
) -> dict:
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = frame.loc[values.notna(), ["participant_reference"]].copy()
    valid["_value"] = values.loc[values.notna()]
    # One response per student-week is expected, but deduplicate defensively
    # before cohort aggregates so a malformed source cannot overweight a user.
    valid = valid.drop_duplicates("participant_reference", keep="last")
    count = _participant_measure_count(valid)
    if count < minimum:
        return _suppressed()
    return {
        "status": "available",
        "value": _json_number(valid["_value"].mean()),
        "participants": count,
        "message": None,
    }


def _weekly_aggregates(df: pd.DataFrame, minimum: int) -> list[dict]:
    if df.empty:
        return []
    rows = []
    for week, frame in sorted(
        df.groupby("study_week", dropna=True),
        key=lambda item: _week_number(item[0]) or 0,
    ):
        active = _participant_measure_count(frame)
        if active < minimum:
            rows.append(
                {
                    "study_week": int(week),
                    "status": "suppressed",
                    "active_students": _suppressed(),
                    "average_ai_study_share": _suppressed(),
                    "average_independent_study_share": _suppressed(),
                    "average_prompt_frequency": _suppressed(),
                    "message": "Weekly cohort has fewer than 5 participants.",
                }
            )
            continue
        numeric = frame.copy()
        ai = pd.to_numeric(numeric["ai_study_hours"], errors="coerce")
        independent = pd.to_numeric(
            numeric["independent_study_hours"],
            errors="coerce",
        )
        total = ai + independent
        numeric["__ai_share"] = (ai / total * 100).where(total.gt(0))
        numeric["__independent_share"] = (
            independent / total * 100
        ).where(total.gt(0))
        numeric["__prompt_frequency"] = pd.to_numeric(
            numeric["prompt_count"],
            errors="coerce",
        )
        row = {
            "study_week": int(week),
            "status": "available",
            "active_students": {
                "status": "available",
                "value": active,
                "participants": active,
                "message": None,
            },
            "average_ai_study_share": _safe_mean(
                numeric.rename(columns={"__ai_share": "measure"}),
                "measure",
                minimum,
            ),
            "average_independent_study_share": _safe_mean(
                numeric.rename(
                    columns={"__independent_share": "measure"}
                ),
                "measure",
                minimum,
            ),
            "average_prompt_frequency": _safe_mean(
                numeric.rename(
                    columns={"__prompt_frequency": "measure"}
                ),
                "measure",
                minimum,
            ),
            "message": None,
        }
        rows.append(row)
    return rows


def _distribution(
    frame: pd.DataFrame,
    column: str,
    categories: tuple[str, ...],
    minimum: int,
) -> dict:
    valid = frame[["participant_reference", column]].copy()
    valid[column] = valid[column].fillna("").astype(str).str.strip()
    valid = valid[valid[column].isin(categories)].drop_duplicates(
        "participant_reference",
        keep="last",
    )
    total = _participant_measure_count(valid)
    if total < minimum:
        return {"status": "suppressed", "categories": [], **_suppressed()}
    counts = {
        category: int(
            valid.loc[valid[column].eq(category), "participant_reference"].nunique()
        )
        for category in categories
    }
    if any(0 < count < minimum for count in counts.values()):
        return {
            "status": "suppressed",
            "categories": [],
            **_suppressed(
                "Distribution withheld because at least one category "
                "contains fewer than 5 participants."
            ),
        }
    return {
        "status": "available",
        "participants": total,
        "categories": [
            {
                "category": category,
                "participants": counts[category],
                "percentage": counts[category] / total * 100,
            }
            for category in categories
            if counts[category] >= minimum
        ],
        "message": None,
    }


def _prompt_purpose_distribution(
    frame: pd.DataFrame,
    minimum: int,
) -> dict:
    if frame.empty:
        return {"status": "suppressed", "categories": [], **_suppressed()}
    purposes = frame[
        ["participant_reference", "prompt_purpose", "other_prompt_purposes"]
    ].copy()
    purposes["prompt_purpose"] = (
        purposes["prompt_purpose"].fillna("").astype(str).str.split(";")
    )
    purposes["other_prompt_purposes"] = (
        purposes["other_prompt_purposes"].fillna("").astype(str).str.split(";")
    )
    purposes["purpose"] = purposes["prompt_purpose"]
    purposes = purposes.explode("purpose")
    other = frame[["participant_reference", "other_prompt_purposes"]].copy()
    other["purpose"] = other["other_prompt_purposes"].fillna("").astype(str).str.split(";")
    other = other.explode("purpose")[["participant_reference", "purpose"]]
    purposes = pd.concat(
        [purposes[["participant_reference", "purpose"]], other],
        ignore_index=True,
    )
    purposes["purpose"] = purposes["purpose"].fillna("").astype(str).str.strip()
    purposes = purposes[
        purposes["purpose"].ne("")
        & purposes["purpose"].ne("-")
        & purposes["purpose"].ne("No prompts this week")
    ].drop_duplicates(["participant_reference", "purpose"])
    participants = int(frame["participant_reference"].nunique())
    counts = purposes.groupby("purpose")["participant_reference"].nunique()
    if participants < minimum:
        return {"status": "suppressed", "categories": [], **_suppressed()}
    if any(0 < int(count) < minimum for count in counts):
        return {
            "status": "suppressed",
            "categories": [],
            **_suppressed(
                "Distribution withheld because at least one category "
                "contains fewer than 5 participants."
            ),
        }
    categories = [
        {
            "category": purpose,
            "participants": int(count),
            "percentage": int(count) / participants * 100,
        }
        for purpose, count in counts.sort_values(ascending=False).items()
        if int(count) >= minimum
    ]
    return {
        "status": "available",
        "participants": participants,
        "categories": categories,
        "message": None,
    }


def _behavior_summary(
    df: pd.DataFrame,
    minimum: int,
    study_week: int | None = None,
) -> dict:
    if df.empty:
        return {"status": "suppressed", "categories": [], **_suppressed()}
    rows = df.copy()
    for column in ("ai_study_hours", "independent_study_hours"):
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    total = rows["ai_study_hours"] + rows["independent_study_hours"]
    rows["__ai_share"] = (
        rows["ai_study_hours"] / total * 100
    ).where(total.gt(0))
    rows["__week_order"] = rows["study_week"].map(_week_number)
    rows = rows.dropna(subset=["__ai_share", "__week_order"]).sort_values(
        ["participant_reference", "__week_order"],
        kind="stable",
    )
    rows["__previous_share"] = rows.groupby("participant_reference")[
        "__ai_share"
    ].shift()
    rows["__previous_week"] = rows.groupby("participant_reference")[
        "__week_order"
    ].shift()
    pairs = rows[
        rows["__previous_share"].notna()
        & rows["__week_order"].gt(rows["__previous_week"])
    ]
    if study_week is not None:
        pairs = pairs[pairs["__week_order"].eq(study_week)]
    if pairs.empty:
        return {
            "status": "suppressed",
            "categories": [],
            **_suppressed("Insufficient repeated valid observations."),
        }
    pairs = pairs.drop_duplicates("participant_reference", keep="last")
    if len(pairs) < minimum:
        return {
            "status": "suppressed",
            "categories": [],
            **_suppressed("Fewer than 5 participants have repeated valid observations."),
        }
    change = pairs["__ai_share"] - pairs["__previous_share"]
    labels = pd.Series("stable", index=pairs.index)
    labels.loc[change.gt(STABLE_CHANGE_THRESHOLD_PP)] = "increasing_ai_assisted_study"
    labels.loc[change.lt(-STABLE_CHANGE_THRESHOLD_PP)] = "decreasing_ai_assisted_study"
    counts = labels.value_counts()
    if any(0 < int(counts.get(category, 0)) < minimum for category in (
        "increasing_ai_assisted_study",
        "decreasing_ai_assisted_study",
        "stable",
    )):
        return {
            "status": "suppressed",
            "categories": [],
            **_suppressed(
                "Behaviour distribution withheld because at least one "
                "category contains fewer than 5 participants."
            ),
        }
    total_pairs = len(pairs)
    return {
        "status": "available",
        "participants": total_pairs,
        "categories": [
            {
                "category": category,
                "participants": int(counts.get(category, 0)),
                "percentage": int(counts.get(category, 0)) / total_pairs * 100,
            }
            for category in (
                "increasing_ai_assisted_study",
                "decreasing_ai_assisted_study",
                "stable",
            )
        ],
        "message": (
            "Behaviour labels compare each participant's latest valid "
            "observation with their previous available valid observation; "
            "changes within ±5 percentage points are labelled stable. "
            "This is descriptive, not causal."
        ),
    }


def _key_insights(
    weekly: list[dict],
    selected_week: int | None = None,
) -> list[str]:
    available = [
        row for row in weekly
        if row["status"] == "available"
        and row["average_ai_study_share"]["status"] == "available"
    ]
    if len(available) < 2:
        return [
            "Cohort-level change insights require at least two weeks with "
            "five or more valid participants."
        ]
    latest = next(
        (
            row for row in available
            if row["study_week"] == selected_week
        ),
        available[-1],
    )
    previous_rows = [
        row for row in available
        if row["study_week"] < latest["study_week"]
    ]
    if not previous_rows:
        return [
            f"Week {latest['study_week']} has no earlier week with at least "
            "five valid participants for comparison."
        ]
    previous = previous_rows[-1]
    delta = (
        latest["average_ai_study_share"]["value"]
        - previous["average_ai_study_share"]["value"]
    )
    direction = (
        "increased" if delta > 0 else "decreased" if delta < 0 else "was unchanged"
    )
    return [
        f"The cohort mean AI Study Share {direction} by {abs(delta):.1f} "
        f"percentage points from Week {previous['study_week']} to "
        f"Week {latest['study_week']}. This is a descriptive cohort trend, "
        "not a causal finding."
    ]


def get_aggregated_dashboard(
    week: str | int | None = None,
    academic_year: str | None = None,
    faculty: str | None = None,
    programme: str | None = None,
    minimum_group_size: int = MIN_COHORT_SIZE,
) -> dict:
    """Return cohort aggregates only, with primary and complementary suppression."""
    if (
        isinstance(minimum_group_size, bool)
        or not isinstance(minimum_group_size, int)
        or minimum_group_size < MIN_COHORT_SIZE
    ):
        raise ValueError(
            f"minimum_group_size cannot be lower than {MIN_COHORT_SIZE}."
        )
    df = analysis_service.get_dataset()
    filter_options = {
        "study_week": [],
        "academic_year": [],
        "faculty": [],
        "programme": [],
    }
    if df.empty:
        return {
            "status": "unavailable",
            "privacy": {
                "minimum_group_size": minimum_group_size,
                "individual_records_included": False,
                "direct_identifiers_included": False,
            },
            "filters": {
                "selected": {},
                "options": filter_options,
                "unavailable": ["academic_year", "faculty", "programme"],
            },
            "weekly": [],
            "productivity_distribution": {},
            "workload_distribution": {},
            "prompt_purpose_distribution": {},
            "behaviour_distribution": {},
            "key_insights": [],
        }

    required = {
        "participant_reference",
        "study_week",
        "ai_study_hours",
        "independent_study_hours",
        "prompt_count",
        "perceived_productivity",
        "workload_pressure",
        "prompt_purpose",
    }
    for column in required:
        if column not in df:
            df[column] = pd.NA
    if "other_prompt_purposes" not in df:
        df["other_prompt_purposes"] = ""

    df = df.dropna(subset=["participant_reference", "study_week"]).copy()
    df["study_week"] = pd.to_numeric(df["study_week"], errors="coerce")
    df = df.dropna(subset=["study_week"])
    df["study_week"] = df["study_week"].astype(int)
    df = df.drop_duplicates(
        ["participant_reference", "study_week"],
        keep="last",
    )
    filter_options["study_week"] = sorted(
        df["study_week"].unique().tolist()
    )
    unavailable_filters = []
    for field in ("academic_year", "faculty", "programme"):
        column = _normalise_metadata_column(df, field)
        if column is None:
            unavailable_filters.append(field)
        else:
            filter_options[field] = sorted(
                df[column]
                .dropna()
                .astype(str)
                .str.strip()
                .loc[lambda values: values.ne("")]
                .unique()
                .tolist()
            )

    selected = {}
    demographic_filtered = df.copy()
    if week not in (None, ""):
        week_number = _week_number(week)
        if week_number not in filter_options["study_week"]:
            raise InstructorDashboardFilterError(
                "Selected study week is not available."
            )
        selected["study_week"] = week_number
        df = df[df["study_week"].eq(week_number)].copy()

    for field, value in (
        ("academic_year", academic_year),
        ("faculty", faculty),
        ("programme", programme),
    ):
        if value not in (None, ""):
            df = _filter_metadata(df, field, str(value))
            demographic_filtered = _filter_metadata(
                demographic_filtered,
                field,
                str(value),
            )
            selected[field] = str(value)

    weekly = _weekly_aggregates(df, minimum_group_size)
    insight_weekly = (
        _weekly_aggregates(demographic_filtered, minimum_group_size)
        if selected.get("study_week") is not None
        else weekly
    )
    selected_week = selected.get("study_week")
    selected_frame = (
        df[df["study_week"].eq(selected_week)]
        if selected_week is not None
        else df
    )
    active_students = int(selected_frame["participant_reference"].nunique())
    active_status = (
        {
            "status": "available",
            "value": active_students,
            "participants": active_students,
            "message": None,
        }
        if active_students >= minimum_group_size
        else _suppressed("Filtered cohort has fewer than 5 participants.")
    )
    return {
        "status": (
            "available" if active_students >= minimum_group_size else "suppressed"
        ),
        "privacy": {
            "minimum_group_size": minimum_group_size,
            "suppression": (
                "All reported statistics require at least five distinct "
                "participants. Categorical distributions are withheld when "
                "any non-empty category has fewer than five participants."
            ),
            "individual_records_included": False,
            "direct_identifiers_included": False,
        },
        "filters": {
            "selected": selected,
            "options": filter_options,
            "unavailable": unavailable_filters,
        },
        "active_students": active_status,
        "weekly": weekly,
        "productivity_distribution": _distribution(
            selected_frame,
            "perceived_productivity",
            CATEGORIES["productivity"],
            minimum_group_size,
        ),
        "workload_distribution": _distribution(
            selected_frame,
            "workload_pressure",
            CATEGORIES["workload"],
            minimum_group_size,
        ),
        "prompt_purpose_distribution": _prompt_purpose_distribution(
            selected_frame,
            minimum_group_size,
        ),
        "behaviour_distribution": _behavior_summary(
            demographic_filtered,
            minimum_group_size,
            selected.get("study_week"),
        ),
        "key_insights": _key_insights(
            insight_weekly,
            selected.get("study_week"),
        ),
    }
