"""Deterministic shared feature schema for research and future-user inference."""

import json
import re
from pathlib import Path

import pandas as pd

from app.services.longitudinal.feature_engineering import (
    engineer_behavioral_features,
)
from app.services.longitudinal.ml.config import (
    ML_TARGET_DEFINITION,
    REPORT_DIR,
)
from app.services.longitudinal.schemas import (
    LEARNING_ACTIVITIES,
    PRODUCTIVITY_RATINGS,
    PROMPT_PURPOSES,
    STUDY_METHODS,
)

FEATURE_SCHEMA_FILE = REPORT_DIR / "feature_schema.json"
FEATURE_SUMMARY_FILE = REPORT_DIR / "feature_summary.json"

NUMERIC_FEATURES = (
    "total_recorded_study_hours",
    "ai_study_share",
    "independent_study_share",
    "prompt_frequency",
    "ai_sessions",
    "prompt_detail",
    "workload_pressure_numeric",
    "perceived_productivity_numeric",
    "ai_share_change",
    "independent_share_change",
    "prompt_count_change",
    "ai_hours_change",
    "study_pattern_shift",
)

SCALAR_CATEGORICALS = {
    "learning_activity": tuple(sorted(LEARNING_ACTIVITIES)),
}
MULTI_CATEGORICALS = {
    "study_method": tuple(sorted(STUDY_METHODS)),
    "prompt_purpose": tuple(sorted(PROMPT_PURPOSES)),
}
MULTI_CATEGORY_INPUTS = {
    "study_method": "study_methods",
    "prompt_purpose": "prompt_purpose",
}


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")


def _feature_schema() -> list[dict]:
    schema = [
        {
            "name": name,
            "type": "numeric",
            "source": name,
            "encoding": "identity; no scaling",
            "missing_value_handling": "preserve as NaN; no imputation",
        }
        for name in NUMERIC_FEATURES
    ]

    for source, categories in SCALAR_CATEGORICALS.items():
        for category in categories:
            schema.append(
                {
                    "name": f"{source}__{_slug(category)}",
                    "type": "binary",
                    "source": source,
                    "category": category,
                    "encoding": "fixed-vocabulary one-hot",
                    "missing_value_handling": (
                        "all category indicators zero plus a missing indicator"
                    ),
                }
            )
        schema.append(
            {
                "name": f"{source}__missing",
                "type": "binary",
                "source": source,
                "encoding": "missingness indicator",
                "missing_value_handling": "1 when source is absent or missing",
            }
        )
        schema.append(
            {
                "name": f"{source}__unknown",
                "type": "binary",
                "source": source,
                "encoding": "unknown-category indicator",
                "missing_value_handling": "1 when value is outside fixed vocabulary",
            }
        )

    for source, categories in MULTI_CATEGORICALS.items():
        for category in categories:
            schema.append(
                {
                    "name": f"{source}__{_slug(category)}",
                    "type": "binary",
                    "source": source,
                    "category": category,
                    "encoding": "fixed-vocabulary multi-hot",
                    "missing_value_handling": (
                        "all category indicators zero plus a missing indicator"
                    ),
                }
            )
        schema.append(
            {
                "name": f"{source}__missing",
                "type": "binary",
                "source": source,
                "encoding": "missingness indicator",
                "missing_value_handling": "1 when source is absent or missing",
            }
        )
        schema.append(
            {
                "name": f"{source}__unknown",
                "type": "binary",
                "source": source,
                "encoding": "unknown-category indicator",
                "missing_value_handling": "1 when any value is outside fixed vocabulary",
            }
        )
    return schema


def _week_number(value) -> int | None:
    if pd.isna(value):
        return None
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else None


class Component3FeaturePipeline:
    """Apply one frozen, deterministic transformation to research or user data."""

    def __init__(self) -> None:
        self.feature_schema = _feature_schema()
        self.feature_names = [item["name"] for item in self.feature_schema]

    def fit(self, _records: pd.DataFrame | None = None):
        """Validate setup; category vocabulary is fixed in schemas.py."""
        if len(self.feature_names) != len(set(self.feature_names)):
            raise ValueError("Component 3 feature names must be unique.")
        return self

    @staticmethod
    def _series(records: pd.DataFrame, name: str) -> pd.Series:
        if name in records:
            return records[name]
        return pd.Series(pd.NA, index=records.index, dtype="object")

    def transform(self, records: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(records, pd.DataFrame):
            raise TypeError("Feature input must be a pandas DataFrame.")
        engineered = engineer_behavioral_features(records)
        result = pd.DataFrame(index=engineered.index)

        for name in NUMERIC_FEATURES:
            values = pd.to_numeric(
                self._series(engineered, name),
                errors="coerce",
            )
            result[name] = values

        workload = (
            self._series(engineered, "workload_pressure")
            .astype("string")
            .str.strip()
        )
        if "workload_pressure_numeric" not in engineered:
            result["workload_pressure_numeric"] = workload.map(
                {"Low": 1, "Moderate": 2, "High": 3}
            )
        else:
            result["workload_pressure_numeric"] = pd.to_numeric(
                engineered["workload_pressure_numeric"],
                errors="coerce",
            )

        productivity = (
            self._series(engineered, "perceived_productivity")
            .astype("string")
            .str.strip()
        )
        if "perceived_productivity_numeric" not in engineered:
            result["perceived_productivity_numeric"] = productivity.map(
                {
                    "Very unproductive": 1,
                    "Somewhat unproductive": 2,
                    "Neutral": 3,
                    "Somewhat productive": 4,
                    "Very productive": 5,
                }
            )
        else:
            result["perceived_productivity_numeric"] = pd.to_numeric(
                engineered["perceived_productivity_numeric"],
                errors="coerce",
            )

        for source, categories in SCALAR_CATEGORICALS.items():
            values = self._series(engineered, source).astype("string").str.strip()
            missing = values.isna() | values.eq("")
            known = values.isin(categories)
            for category in categories:
                result[f"{source}__{_slug(category)}"] = (
                    values.eq(category).fillna(False).astype("int8")
                )
            result[f"{source}__missing"] = missing.astype("int8")
            result[f"{source}__unknown"] = (
                ~missing & ~known
            ).astype("int8")

        for source, categories in MULTI_CATEGORICALS.items():
            input_field = MULTI_CATEGORY_INPUTS[source]
            if source == "prompt_purpose":
                primary = (
                    self._series(engineered, "prompt_purpose")
                    .astype("string")
                    .str.strip()
                )
                additional = self._series(
                    engineered,
                    "other_prompt_purposes",
                )
                values = []
                for main, other_values in zip(primary, additional):
                    main_values = (
                        [] if pd.isna(main) or not main else [str(main)]
                    )
                    other_categories = (
                        []
                        if pd.isna(other_values) or not str(other_values).strip()
                        else [
                            item.strip()
                            for item in str(other_values).split(";")
                            if item.strip()
                        ]
                    )
                    values.append(main_values + other_categories)
                is_missing = [
                    (
                        pd.isna(main)
                        or not str(main).strip()
                    )
                    and (
                        pd.isna(other_values)
                        or not str(other_values).strip()
                    )
                    for main, other_values in zip(
                        primary,
                        additional,
                    )
                ]
            else:
                raw_values = self._series(engineered, input_field)
                values = [
                    []
                    if pd.isna(value) or not str(value).strip()
                    else [
                        item.strip()
                        for item in str(value).split(";")
                        if item.strip()
                    ]
                    for value in raw_values
                ]
                is_missing = [
                    pd.isna(value) or not str(value).strip()
                    for value in raw_values
                ]

            for category in categories:
                result[f"{source}__{_slug(category)}"] = pd.Series(
                    [
                        int(category in set(items))
                        for items in values
                    ],
                    index=engineered.index,
                    dtype="int8",
                )
            result[f"{source}__missing"] = pd.Series(
                is_missing,
                index=engineered.index,
                dtype="int8",
            )
            result[f"{source}__unknown"] = pd.Series(
                [
                    int(any(item not in categories for item in items))
                    for items in values
                ],
                index=engineered.index,
                dtype="int8",
            )

        return result.reindex(columns=self.feature_names)

    def fit_transform(self, records: pd.DataFrame) -> pd.DataFrame:
        return self.fit(records).transform(records)

    def metadata(
        self,
        target_definition: str | None = ML_TARGET_DEFINITION,
    ) -> dict:
        return {
            "schema_version": 1,
            "feature_names": self.feature_names,
            "features": self.feature_schema,
            "encoding": {
                "learning_activity": "fixed-vocabulary one-hot",
                "study_method": "fixed-vocabulary multi-hot",
                "prompt_purpose": (
                    "fixed-vocabulary multi-hot combining primary and "
                    "additional purposes"
                ),
                "workload_pressure_numeric": (
                    "ordinal mapping: Low=1, Moderate=2, High=3"
                ),
                "perceived_productivity_numeric": (
                    "ordinal mapping from Very unproductive=1 through "
                    "Very productive=5"
                ),
                "unknown_categories": "unknown-category indicator; no new columns",
            },
            "missing_value_handling": {
                "numeric": "preserve NaN; do not impute in feature engineering",
                "categorical": (
                    "category indicators zero; separate missing indicator; "
                    "unknown categories receive separate unknown indicator"
                ),
                "future_user_data": (
                    "same fixed vocabulary and transformation; no research "
                    "dataset fitting or mutation"
                ),
            },
            "target_definition": target_definition,
            "target_status": (
                "defined; model training is intentionally not performed"
            ),
        }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_feature_metadata(
    pipeline: Component3FeaturePipeline,
    transformed: pd.DataFrame,
    engineered: pd.DataFrame,
) -> tuple[Path, Path]:
    schema = pipeline.metadata()
    summary = {
        "row_count": int(len(transformed)),
        "participant_count": (
            int(engineered["participant_reference"].nunique())
            if "participant_reference" in engineered
            else None
        ),
        "available_weeks": sorted(
            {
                week
                for week in (
                    _week_number(value)
                    for value in engineered.get(
                        "study_week",
                        pd.Series(dtype=object),
                    )
                )
                if week is not None
            }
        ),
        "feature_count": int(len(transformed.columns)),
        "feature_names": list(transformed.columns),
        "features": {},
        "target_definition": ML_TARGET_DEFINITION,
        "target_status": (
            "defined; no model was trained"
        ),
    }
    for feature in transformed.columns:
        values = pd.to_numeric(transformed[feature], errors="coerce")
        summary["features"][feature] = {
            "type": next(
                item["type"]
                for item in pipeline.feature_schema
                if item["name"] == feature
            ),
            "non_missing": int(values.notna().sum()),
            "missing": int(values.isna().sum()),
            "mean": (
                float(values.mean())
                if values.notna().any()
                else None
            ),
            "minimum": (
                float(values.min())
                if values.notna().any()
                else None
            ),
            "maximum": (
                float(values.max())
                if values.notna().any()
                else None
            ),
        }

    _write_json(FEATURE_SCHEMA_FILE, schema)
    _write_json(FEATURE_SUMMARY_FILE, summary)
    return FEATURE_SCHEMA_FILE, FEATURE_SUMMARY_FILE
