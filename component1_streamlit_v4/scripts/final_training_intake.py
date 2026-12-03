"""Validate development inputs before constructing the Version 4 feature schema."""

import csv
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from component1_streamlit_v4.scripts.cohort_provenance import study_id_digests


SECTION_E_ITEMS = (
    "Q10_rely_memory", "Q11_avoid_mental_effort", "Q12_accept_without_understanding",
    "Q13_less_problem_solving", "Q14_depend_on_ai", "Q15_reduces_thinking",
)
AGREEMENT = {
    "strongly disagree": 1, "disagree": 2, "neutral": 3,
    "neither agree nor disagree": 3, "agree": 4, "strongly agree": 5,
}
FREQUENCY = {"never": 1, "rarely": 2, "sometimes": 3, "often": 4}
ORDINAL_ENCODINGS = {
    "age_group": {"18-20": 1, "21-23": 2, "24-26": 3, "above 26": 4, "27 or above": 4},
    "academic_year": {
        "1st year": 1, "2nd year": 2, "3rd year": 3, "4th year": 4,
        "5th year": 5, "postgraduate": 6,
    },
    "ai_usage_freq": {
        "rarely (less than once a week)": 1, "sometimes (1-3 times per week)": 2,
        "frequently (4-6 times per week)": 3, "daily": 4,
    },
    "ai_time_per_week": {
        "less than 1 hour": 1, "1-3 hour": 2, "1-3 hours": 2,
        "4-6 hours": 3, "7-10 hours": 4, "more than 10 hours": 5,
    },
    "Q1_direct_use_freq": {**FREQUENCY, "always": 5},
    "Q20_task_delegation_freq": {**FREQUENCY, "very often": 5},
    "Q22_effort_on_ai_answers": {
        "no effort": 1, "little effort": 2, "moderate effort": 3,
        "high effort": 4, "very high effort": 5,
    },
}
MULTISELECT = {
    "ai_tools_used": ("tool", (
        "ChatGPT", "Google Gemini", "Microsoft Copilot", "Claude", "Perplexity",
    )),
    "ai_purposes": ("purpose", (
        "Understanding concepts", "Assignment preparation", "Exam preparation",
        "Writing improvement", "Summarising content", "Generating ideas",
    )),
    "tasks_delegated_types": ("delegate", (
        "Writing assignments", "Explaining concepts", "Summarising materials",
        "Creating presentations", "Programming problems", "Mathematical problems",
    )),
}
FACULTIES = (
    "Business_Economics", "Computing_IT", "Engineering",
    "Humanities_Health_Other", "Natural_Applied_Sciences",
)
COMPOSITES = {
    "composite_verification": (2, 3, 4, 5, 6),
    "composite_autonomy": (7, 8, 9),
    "composite_trust": (28, 29, 30, 31, 32, 33),
    "composite_tam": (23, 24, 25, 26, 27),
    "composite_self_efficacy": (39, 40, 41, 42, 43),
}
ID_AND_CONSENT = ("study_id", "consent")
CONSENT_ACCEPTED = "i agree to participate"
CONSENT_DECLINED = "i do not agree to participate"
QUESTION_PREFIX = re.compile(r"^(?:q\s*|question\s+)(\d+)(?=[\s_.:)-]|$)")


def _normalize(value: str) -> str:
    return " ".join(value.casefold().replace("–", "-").replace("—", "-").split())


def _missing(value: object) -> bool:
    return value is None or isinstance(value, str) and not value.strip()


def _validated_headers(headers, expected) -> None:
    if any(not isinstance(header, str) or not header.strip() for header in headers):
        raise ValueError("Dataset headers must be non-empty text.")
    if len({_normalize(header) for header in headers}) != len(headers):
        raise ValueError("Duplicate dataset headers detected.")
    missing = set(expected) - set(headers)
    unexpected = set(headers) - set(expected)
    if missing or unexpected:
        raise ValueError(
            f"Dataset headers differ from the reviewed schema (missing={len(missing)}, "
            f"unexpected={len(unexpected)}). Check the exact header text before retrying."
        )


def _read_csv(path: Path, expected) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, strict=True)
        headers = next(reader, [])
        _validated_headers(headers, expected)
        records = []
        for row_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(headers):
                raise ValueError(f"CSV row {row_number} has the wrong number of fields.")
            records.append(row)
    return pd.DataFrame(records, columns=headers, dtype=object)


def _read_forms_schema(path: Path, expected: set[str]) -> dict:
    def unique_keys(pairs):
        value = dict(pairs)
        if len(value) != len(pairs):
            raise ValueError("Duplicate keys in the reviewed Forms schema.")
        return value

    schema = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(schema, dict) or set(schema) - {
        "sheet", "columns", "ignored_headers", "degree_aliases", "extra_multiselect_choices",
    }:
        raise ValueError("Expected a reviewed Forms schema with columns, optional sheet, and encoding options.")
    columns = schema.get("columns")
    if not isinstance(columns, dict):
        raise ValueError("Reviewed Forms schema requires a columns mapping.")
    if set(columns) != expected:
        raise ValueError(
            f"Reviewed Forms schema must map the exact canonical fields. Missing: {sorted(expected - set(columns))}; "
            f"unexpected count: {len(set(columns) - expected)}."
        )
    ignored_headers = schema.get("ignored_headers", [])
    if not isinstance(ignored_headers, list):
        raise ValueError("Reviewed Forms schema ignored_headers must be a list.")
    headers = list(columns.values()) + ignored_headers
    _validated_headers(headers, headers)
    for field, header in columns.items():
        field_id = QUESTION_PREFIX.match(field.lower())
        actual_id = QUESTION_PREFIX.match(_normalize(header))
        question = "21" if field == "tasks_delegated_types" else field_id[1] if field_id else None
        if actual_id and actual_id[1] != question:
            raise ValueError(f"Forms header question number disagrees with the mapped identifier {field}.")
    aliases = schema.get("degree_aliases", {})
    if not isinstance(aliases, dict) or any(slug not in FACULTIES for slug in aliases.values()):
        raise ValueError("Reviewed degree_aliases must map exact Forms options to canonical faculty slugs.")
    known_faculties = {_normalize(slug): slug for slug in FACULTIES}
    if len({_normalize(alias) for alias in aliases}) != len(aliases) or any(
        not alias.strip() or known_faculties.get(_normalize(alias), slug) != slug
        for alias, slug in aliases.items()
    ):
        raise ValueError("Reviewed degree_aliases must be unique and preserve canonical faculty options.")
    options = schema.get("extra_multiselect_choices", {})
    if not isinstance(options, dict) or set(options) - set(MULTISELECT) or any(
        not isinstance(values, list) or any(not isinstance(choice, str) or not choice.strip() for choice in values)
        for values in options.values()
    ):
        raise ValueError("Reviewed extra_multiselect_choices must list exact options by multiselect question.")
    return schema


def _read_forms(path: Path, schema: dict) -> pd.DataFrame:
    book = load_workbook(path, read_only=True, data_only=False)
    try:
        sheet = schema.get("sheet")
        if sheet is None and len(book.sheetnames) == 1:
            sheet = book.sheetnames[0]
        if sheet not in book.sheetnames:
            raise ValueError("Identify the reviewed Forms worksheet by name in the schema.")
        rows = book[sheet].iter_rows()
        headers = [cell.value for cell in next(rows, [])]
        columns = schema["columns"]
        _validated_headers(headers, list(columns.values()) + schema.get("ignored_headers", []))
        selected = [headers.index(header) for header in columns.values()]
        records = []
        for row_number, row in enumerate(rows, start=2):
            if all(_missing(cell.value) for cell in row):
                continue
            if any(getattr(row[index], "data_type", None) in {"f", "e"} for index in selected):
                raise ValueError(f"Forms row {row_number} contains a formula or spreadsheet error in a required column.")
            records.append([row[index].value for index in selected])
    finally:
        book.close()
    return pd.DataFrame(records, columns=list(columns), dtype=object)


def _screen_consent(frame: pd.DataFrame) -> pd.DataFrame:
    consent = frame["consent"].map(lambda value: _normalize(value) if isinstance(value, str) else "")
    if not consent.isin((CONSENT_ACCEPTED, CONSENT_DECLINED)).all():
        raise ValueError("Missing or unexpected consent response. Verify the consent options before retrying.")
    return frame.loc[consent == CONSENT_ACCEPTED].copy()


def _numeric(series: pd.Series, *, lower=-np.inf, upper=np.inf, encodings=None,
             integer=False, required=False) -> pd.Series:
    values = []
    for row_number, value in series.items():
        if _missing(value):
            if required:
                raise ValueError(f"Missing required value for {series.name} in row {row_number + 2}.")
            values.append(np.nan)
            continue
        if isinstance(value, str):
            text = _normalize(value)
            value = encodings.get(text, text) if encodings else text
        try:
            number = float(value) if not isinstance(value, bool) else np.nan
        except (TypeError, ValueError):
            number = np.nan
        if not np.isfinite(number) or not lower <= number <= upper or integer and not number.is_integer():
            raise ValueError(f"Invalid response encoding for {series.name} in row {row_number + 2}.")
        values.append(number)
    return pd.Series(values, index=series.index, dtype=float)


def _selection(value: object, accepted: dict, field: str, row_number: int) -> set | None:
    if _missing(value):
        return None
    if isinstance(value, str):
        choices = [_normalize(choice) for choice in value.split(";") if choice.strip()]
        if choices == ["none"]:
            return set()
        if choices and all(choice in accepted for choice in choices):
            normalized = {accepted[choice] for choice in choices}
            if len(normalized) == len(choices):
                return normalized
    raise ValueError(f"Invalid response encoding for {field} in row {row_number + 2}.")


def _forms_features(frame: pd.DataFrame, feature_order: list[str], schema: dict) -> pd.DataFrame:
    raw_numeric = [*ORDINAL_ENCODINGS, *[key for key in feature_order if key.startswith("Q")]]
    raw_numeric = list(dict.fromkeys(raw_numeric))
    features = pd.DataFrame(index=frame.index)
    for key in raw_numeric:
        encodings = ORDINAL_ENCODINGS.get(key, AGREEMENT)
        features[key] = _numeric(frame[key], lower=1, upper=max(encodings.values()),
                                 encodings=encodings, integer=True)

    question_keys = {int(key[1:key.index("_")]): key for key in raw_numeric if key.startswith("Q")}
    for name, items in COMPOSITES.items():
        # A partial construct score would use a different set of items. Leave it
        # missing so only the current training partition supplies its reference.
        features[name] = features[[question_keys[item] for item in items]].mean(axis=1, skipna=False)
    features["idx_automation_bias"] = features["composite_trust"] - features["composite_verification"]
    features["idx_delegation_intensity"] = features["ai_usage_freq"] * features["Q20_task_delegation_freq"]
    features["idx_passive_adoption"] = features["Q1_direct_use_freq"] * (6 - features["Q22_effort_on_ai_answers"])

    aliases = {_normalize(alias): slug for alias, slug in schema.get("degree_aliases", {}).items()}
    aliases.update({_normalize(slug): slug for slug in FACULTIES})
    faculties = frame["degree_field"].map(lambda value: aliases.get(_normalize(value)) if isinstance(value, str) else None)
    if (faculties.isna() & ~frame["degree_field"].map(_missing)).any():
        raise ValueError("Unrecognized Forms degree option. Supply reviewed degree_aliases in the schema.")
    for faculty in FACULTIES:
        features[f"faculty_{faculty}"] = (faculties == faculty).where(faculties.notna())

    count_names = {"ai_tools_used": "count_tools_used", "ai_purposes": "count_purposes",
                   "tasks_delegated_types": "count_tasks_delegated"}
    for field, (prefix, choices) in MULTISELECT.items():
        accepted = {_normalize(choice): _normalize(choice) for choice in choices}
        for other in schema.get("extra_multiselect_choices", {}).get(field, []):
            accepted.setdefault(_normalize(other), _normalize(other))
        if field == "ai_tools_used":
            accepted["perplexity ai"] = "perplexity"
        selections = pd.Series(
            [_selection(value, accepted, field, index) for index, value in frame[field].items()],
            index=frame.index, dtype=object,
        )
        features[count_names[field]] = selections.map(lambda selection: len(selection) if selection is not None else np.nan)
        for choice in choices:
            key = _normalize(choice).replace(" ", "_")
            features[f"{prefix}_{key}"] = selections.map(
                lambda selection: int(_normalize(choice) in selection) if selection is not None else np.nan
            )
    return features[feature_order].astype(float)


def _prepared_features(frame: pd.DataFrame, feature_order: list[str]) -> pd.DataFrame:
    features = {}
    for key in feature_order:
        if key.startswith(("faculty_", "tool_", "purpose_", "delegate_")):
            lower, upper, integer = 0, 1, True
        elif key.startswith("count_"):
            lower, upper, integer = 0, np.inf, True
        elif key == "idx_automation_bias":
            lower, upper, integer = -4, 4, False
        elif key.startswith("idx_"):
            lower, upper, integer = 1, 20 if key == "idx_delegation_intensity" else 25, True
        else:
            lower, upper = 1, max(ORDINAL_ENCODINGS.get(key, AGREEMENT).values())
            integer = not key.startswith("composite_")
        features[key] = _numeric(frame[key], lower=lower, upper=upper, integer=integer)
    return pd.DataFrame(features)


def load_development_data(path: Path, feature_order: list[str], cohort_key: bytes,
                          forms_schema: Path | None = None, *, forbidden_ids=frozenset(),
                          required_roster=None):
    """Read approved development records with raw features intact for fold-local imputation."""
    if path.suffix.lower() == ".csv" and forms_schema is None:
        records = _read_csv(path, (*ID_AND_CONSENT, *feature_order, "co_score"))
        schema = None
    elif path.suffix.lower() == ".xlsx" and forms_schema is not None:
        expected = {*ID_AND_CONSENT, "submission_id", *SECTION_E_ITEMS, *ORDINAL_ENCODINGS, *MULTISELECT,
                    "degree_field", *(key for key in feature_order if key.startswith("Q"))}
        schema = _read_forms_schema(forms_schema, expected)
        records = _read_forms(path, schema)
    else:
        raise ValueError("Use a prepared .csv or supply a reviewed Forms schema for a .xlsx workbook.")

    consenting = _screen_consent(records)
    if consenting.empty:
        raise ValueError("Development input contains no consenting records.")
    digests = set(study_id_digests(consenting["study_id"], cohort_key))
    if digests & forbidden_ids:
        raise ValueError("Development data includes participants from a restricted historical or reserved cohort.")
    if required_roster is not None and digests - required_roster:
        raise ValueError("Historical development IDs must all occur in the reviewed historical roster.")

    if schema is None:
        features = _prepared_features(consenting, feature_order)
        scores = _numeric(consenting["co_score"], lower=1, upper=5, required=True)
    else:
        submissions = consenting["submission_id"].map(
            lambda value: "" if _missing(value) else _normalize(str(value))
        )
        if (submissions == "").any() or submissions.duplicated().any():
            raise ValueError("Missing or duplicate Forms submission_id in consenting rows.")
        features = _forms_features(consenting, feature_order, schema)
        targets = pd.DataFrame({
            key: _numeric(consenting[key], lower=1, upper=5, encodings=AGREEMENT, integer=True, required=True)
            for key in SECTION_E_ITEMS
        })
        scores = targets.mean(axis=1)
    audit = {
        "n_raw_rows": len(records),
        "n_non_consenting_removed": len(records) - len(consenting),
        "n_valid_rows": len(consenting),
        "missing_feature_values": {key: int(count) for key, count in features.isna().sum().items() if count},
    }
    return features, scores, digests, audit
