"""Derive row-level behavioural and participant-specific longitudinal features."""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[3]
PROCESSED_DIR = BASE_DIR / "data" / "processed"
INPUT_FILE = PROCESSED_DIR / "component3_weekly_clean.csv"
OUTPUT_FILE = PROCESSED_DIR / "component3_weekly_features.csv"

NUMERIC_COLUMNS = (
    "ai_study_hours",
    "independent_study_hours",
    "ai_sessions",
    "prompt_count",
    "prompt_detail",
)


def generate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Derive study-hour shares and explicitly coded survey indicators."""
    df = df.copy()
    for column in NUMERIC_COLUMNS:
        if column not in df:
            df[column] = float("nan")
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["total_recorded_study_hours"] = (
        df["ai_study_hours"] + df["independent_study_hours"]
    )
    valid_total = df["total_recorded_study_hours"].gt(0)
    df["ai_study_share"] = float("nan")
    df["independent_study_share"] = float("nan")
    df.loc[valid_total, "ai_study_share"] = (
        df.loc[valid_total, "ai_study_hours"]
        / df.loc[valid_total, "total_recorded_study_hours"]
        * 100
    )
    df.loc[valid_total, "independent_study_share"] = (
        df.loc[valid_total, "independent_study_hours"]
        / df.loc[valid_total, "total_recorded_study_hours"]
        * 100
    )
    df["prompt_frequency"] = df["prompt_count"]
    df["workload_pressure_numeric"] = (
        df.get("workload_pressure", pd.Series(pd.NA, index=df.index))
        .map({"Low": 1, "Moderate": 2, "High": 3})
        .astype("Float64")
    )
    df["perceived_productivity_numeric"] = (
        df.get(
            "perceived_productivity",
            pd.Series(pd.NA, index=df.index),
        )
        .map(
            {
                "Very unproductive": 1,
                "Somewhat unproductive": 2,
                "Neutral": 3,
                "Somewhat productive": 4,
                "Very productive": 5,
            }
        )
        .astype("Float64")
    )
    return df


def _week_sort_key(value):
    if pd.isna(value):
        return float("inf")
    text = str(value).strip()
    match = pd.Series([text]).str.extract(r"(\d+)").iloc[0, 0]
    return int(match) if pd.notna(match) else float("inf")


def calculate_weekly_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Compare valid observations to each participant's previous valid value."""
    df = df.copy()
    if "participant_reference" not in df:
        for column in (
            "ai_share_change",
            "independent_share_change",
            "ai_hours_change",
            "prompt_count_change",
        ):
            df[column] = float("nan")
        return df

    df["_feature_week_order"] = df.get(
        "study_week",
        pd.Series(float("nan"), index=df.index),
    ).map(_week_sort_key)
    df = df.sort_values(
        ["participant_reference", "_feature_week_order"],
        kind="stable",
        na_position="last",
    ).drop(columns="_feature_week_order").reset_index(drop=True)
    differences = {
        "ai_study_share": "ai_share_change",
        "independent_study_share": "independent_share_change",
        "ai_study_hours": "ai_hours_change",
        "prompt_count": "prompt_count_change",
    }

    for source_column, change_column in differences.items():
        if source_column not in df:
            df[source_column] = float("nan")
        values = pd.to_numeric(df[source_column], errors="coerce")
        df[change_column] = float("nan")
        for _, indices in df.groupby(
            "participant_reference",
            sort=False,
            dropna=False,
        ).groups.items():
            previous_value = None
            for index in indices:
                current_value = values.loc[index]
                if pd.isna(current_value):
                    continue
                if previous_value is not None:
                    df.loc[index, change_column] = current_value - previous_value
                previous_value = current_value

    return df


def calculate_shift_index(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate average absolute share change when both observations exist."""
    df = df.copy()
    ai_change = pd.to_numeric(
        df.get("ai_share_change", pd.Series(float("nan"), index=df.index)),
        errors="coerce",
    )
    independent_change = pd.to_numeric(
        df.get(
            "independent_share_change",
            pd.Series(float("nan"), index=df.index),
        ),
        errors="coerce",
    )
    df["study_pattern_shift"] = (ai_change.abs() + independent_change.abs()) / 2
    return df


def engineer_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic row and longitudinal feature calculations."""
    return calculate_shift_index(
        calculate_weekly_changes(
            generate_indicators(df)
        )
    )


def build_feature_dataset(include_participant_features: bool = False):
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    print(f"Loading: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    print(f"Input rows: {len(df)}")
    engineered = engineer_behavioral_features(df)
    from app.services.longitudinal.ml.feature_pipeline import (
        Component3FeaturePipeline,
        write_feature_metadata,
    )

    pipeline = Component3FeaturePipeline()
    transformed = pipeline.fit_transform(df)
    encoded_columns = [
        column for column in transformed.columns if column not in engineered.columns
    ]
    feature_dataset = pd.concat(
        [
            engineered,
            transformed.reindex(engineered.index)[encoded_columns],
        ],
        axis=1,
    )
    if {"study_week", "participant_reference"}.issubset(feature_dataset.columns):
        feature_dataset = feature_dataset.sort_values(
            ["study_week", "participant_reference"],
            kind="stable",
        ).reset_index(drop=True)
    feature_dataset.to_csv(OUTPUT_FILE, index=False)
    schema_file, summary_file = write_feature_metadata(
        pipeline,
        transformed,
        engineered,
    )

    print("\nFeature engineering completed.")
    if "participant_reference" in feature_dataset:
        print(
            "Participants: "
            f"{feature_dataset['participant_reference'].nunique()}"
        )
    if "study_week" in feature_dataset:
        print(
            "Weeks: "
            f"{sorted(feature_dataset['study_week'].dropna().unique().tolist())}"
        )
    print(f"Rows: {len(feature_dataset)}")
    print(f"\nSaved to:\n{OUTPUT_FILE}")
    print(f"Feature schema: {schema_file}")
    print(f"Feature summary: {summary_file}")
    if include_participant_features:
        from app.services.longitudinal.participant_features import (
            write_longitudinal_datasets,
        )

        write_longitudinal_datasets(df)
        print("Participant longitudinal features: generated")
    return feature_dataset


if __name__ == "__main__":
    from app.services.longitudinal.prepare_dataset import build_dataset

    build_dataset()
    build_feature_dataset(include_participant_features=True)
