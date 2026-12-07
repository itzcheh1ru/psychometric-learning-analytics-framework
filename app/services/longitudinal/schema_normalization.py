"""Normalize survey export versions into anonymized student-week rows."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.services.longitudinal.schemas import (
    LEARNING_ACTIVITIES,
    MAX_PROMPT_COUNT,
    MAX_STUDY_HOURS,
    MIN_PROMPT_COUNT,
    MIN_STUDY_HOURS,
    PARTICIPANT_REFERENCE_PATTERN,
    PRODUCTIVITY_RATINGS,
    PROMPT_PURPOSES,
    STUDY_METHODS,
    WORKLOAD_PRESSURES,
)

CONSENT_COLUMN = "Do you agree to participate in this research study?"
CONSENTED_VALUE = "Yes, I agree"
FIRST_STUDY_WEEK = 1
LAST_STUDY_WEEK = 6

FIELD_ALIASES = {
    "participant_reference": (
        "Please enter the participant code provided to you.",
        "Participant code",
        "Participant reference",
        "Anonymous participant code",
        "Research participant ID",
    ),
    "ai_study_hours": (
        "Approximately how many hours did you study with GenAI assistance this week?",
        "AI-assisted study hours",
        "GenAI-assisted study hours",
        "Hours studied with AI assistance this week",
    ),
    "independent_study_hours": (
        "Approximately how many hours did you study independently without GenAI assistance this week?",
        "Independent study hours",
        "Hours studied independently without GenAI assistance this week",
    ),
    "ai_sessions": (
        "Approximately how many AI-supported study sessions did you complete this week?",
        "AI-supported study sessions",
        "AI study sessions",
    ),
    "learning_activity": (
        "What was your main academic activity this week?",
        "Main academic activity this week",
        "Main learning activity",
    ),
    "workload_pressure": (
        "What was the academic workload/deadline pressure this week?",
        "Academic workload/deadline pressure this week",
        "Workload/deadline pressure",
        "Workload pressure",
    ),
    "study_methods": (
        "Which study methods did you mainly use this week?",
        "Main study methods this week",
        "Study methods",
    ),
    "perceived_productivity": (
        "How productive do you feel your studying was this week?",
        "Perceived productivity this week",
        "Perceived productivity",
    ),
    "prompt_count": (
        "Approximately how many academic GenAI prompts did you use this week?",
        "Academic GenAI prompt count this week",
        "Academic prompt count",
    ),
    "prompt_purpose": (
        "What was the main purpose of your academic GenAI prompts this week?",
        "Main purpose of academic GenAI prompts this week",
        "Primary prompt purpose",
    ),
    "other_prompt_purposes": (
        "Which other purposes did you also use GenAI for this week?",
        "Other academic GenAI prompt purposes this week",
        "Other prompt purposes",
    ),
    "prompt_detail": (
        "Rate the average detail/specificity of your academic prompts this week.",
        "Average prompt detail/specificity this week",
        "Prompt detail rating",
    ),
    "follow_up_prompt_behaviour": (
        "How often do you use follow-up prompts to refine or extend an AI response?",
        "I used follow-up prompts more frequently to refine or extend AI responses during this week.",
        "Follow-up prompt behaviour this week",
        "Follow-up prompt behavior this week",
    ),
    "prompt_change": (
        "Compared with the previous week, how did your academic GenAI prompt usage change?",
        "Change in academic GenAI prompt usage compared with previous week",
        "Prompt usage change",
    ),
    "prompt_change_reason": (
        "What was the main reason for this change?",
        "Main reason for change in academic GenAI prompt usage",
        "Prompt change reason",
    ),
    "prompt_detail_change": (
        "My academic prompts became more detailed or specific during this week.",
        "Prompt detail change this week",
    ),
}

CANONICAL_FIELDS = tuple(FIELD_ALIASES)
OPTIONAL_FIELDS = frozenset(CANONICAL_FIELDS) - {
    "participant_reference",
    "ai_study_hours",
    "independent_study_hours",
    "learning_activity",
    "prompt_count",
    "prompt_purpose",
}

LEARNING_ACTIVITY_MAP = {
    "coding/programming": "Coding / debugging",
    "assignment": "Assignment work",
    "research": "Reading / research",
    "report writing": "Writing",
    "exam preparation": "Revision / exam preparation",
    "copywriting for a catalogue": "Other academic activity",
}

PROMPT_PURPOSE_MAP = {
    "coding/programming": "Coding / debugging",
    "debugging": "Coding / debugging",
    "exam preparation": "Exam revision",
    "writing improvement": "Writing support",
    "caption writing": "Writing support",
    "nothing": "No prompts this week",
    "-": "No prompts this week",
    "other": "Other academic purpose",
}

PROMPT_CHANGE_VALUES = {
    "Increased slightly",
    "No major change",
    "Decreased slightly",
    "Increased significantly",
    "Decreased significantly",
}

PROMPT_CHANGE_REASON_VALUES = {
    "Increased workload",
    "Assignment deadline",
    "Reduced workload",
    "Examination/revision",
    "Less need for AI",
    "Coding/programming problem",
    "Writing/report work",
    "Difficult academic topic",
    "Change in study routine",
    "No change",
}

STUDY_METHOD_MAP = {
    "reading": "Reading textbooks/notes",
    "textbook reading": "Reading textbooks/notes",
    "video lectures": "Watching video lectures/tutorials",
    "active recall": "Flashcards/active recall",
    "practice problems": "Practice problems/past papers",
    "note making": "Note-making/summarising",
    "group study": "Group discussion/peer study",
}

FOLLOW_UP_BEHAVIOUR_VALUES = {
    "Never",
    "Rarely",
    "Sometimes",
    "Often",
    "Very often",
    "Strongly Disagree",
    "Disagree",
    "Neutral",
    "Agree",
    "Strongly agree",
}

PROMPT_DETAIL_CHANGE_VALUES = {
    "Strongly Disagree",
    "Disagree",
    "Neutral",
    "Agree",
    "Strongly agree",
}

FOLLOW_UP_MEASURE_ALIASES = {
    "How often do you use follow-up prompts to refine or extend an AI response?":
        "frequency",
    "I used follow-up prompts more frequently to refine or extend AI responses during this week.":
        "agreement",
    "Follow-up prompt behaviour this week": "unspecified",
    "Follow-up prompt behavior this week": "unspecified",
}


class SchemaNormalizationError(ValueError):
    """Raised when an export cannot be mapped without guessing."""


def _header_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def study_week_from_filename(file_path: str | Path) -> int:
    match = re.fullmatch(
        r"Week_(0[1-6])_REAL\.xlsx",
        Path(file_path).name,
        flags=re.IGNORECASE,
    )
    if not match:
        raise SchemaNormalizationError(
            "Weekly export filename must match Week_01_REAL.xlsx through "
            "Week_06_REAL.xlsx."
        )
    return int(match.group(1))


def _find_participant_column(columns: list[object]) -> object:
    candidates = []
    for column in columns:
        key = _header_key(column)
        has_identifier = any(
            token in key for token in ("code", "reference", "identifier", "id", "number")
        )
        participant_label = (
            "participant" in key
            or "respondent" in key
            or (
                "student" in key
                and any(token in key for token in ("code", "reference", "id"))
            )
        )
        anonymous_label = (
            ("anonymous" in key or "anonymised" in key or "anonymized" in key)
            and has_identifier
        )
        if (participant_label and has_identifier) or anonymous_label:
            candidates.append(column)
    if len(candidates) != 1:
        raise SchemaNormalizationError(
            "Expected exactly one participant code/reference column; found "
            f"{[str(column) for column in candidates]}."
        )
    return candidates[0]


def _resolve_columns(columns: list[object]) -> dict[str, object]:
    by_key = {_header_key(column): column for column in columns}
    resolved = {}
    for field, aliases in FIELD_ALIASES.items():
        matches = [
            by_key[_header_key(alias)]
            for alias in aliases
            if _header_key(alias) in by_key
        ]
        if field == "participant_reference":
            participant_column = _find_participant_column(columns)
            if matches and participant_column not in matches:
                raise SchemaNormalizationError(
                    "Participant-code aliases conflict with detected participant "
                    "column."
                )
            resolved[field] = participant_column
        elif len(set(matches)) > 1:
            raise SchemaNormalizationError(
                f"Multiple source columns map to canonical field '{field}': "
                f"{[str(column) for column in matches]}."
            )
        elif matches:
            resolved[field] = matches[0]
    return resolved


def _normalize_code(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (int, float)) and float(value).is_integer():
        value = str(int(value))
    normalized = re.sub(r"\s+", "", str(value)).upper()
    if not normalized:
        return pd.NA
    return normalized


def _normalize_text(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    normalized = re.sub(r"\s+", " ", str(value)).strip()
    return normalized if normalized else pd.NA


def _normalize_category(value: object, mapping: dict[str, str] | None = None):
    normalized = _normalize_text(value)
    if pd.isna(normalized):
        return pd.NA
    mapped = (mapping or {}).get(normalized.casefold(), normalized)
    allowed_categories = (
        LEARNING_ACTIVITIES
        | WORKLOAD_PRESSURES
        | set(PRODUCTIVITY_RATINGS)
        | PROMPT_PURPOSES
        | STUDY_METHODS
        | PROMPT_CHANGE_VALUES
        | PROMPT_CHANGE_REASON_VALUES
        | FOLLOW_UP_BEHAVIOUR_VALUES
        | PROMPT_DETAIL_CHANGE_VALUES
    )
    return next(
        (
            category
            for category in allowed_categories
            if category.casefold() == str(mapped).casefold()
        ),
        mapped,
    )


def _normalize_multi_select(value: object, mapping: dict[str, str] | None = None):
    normalized = _normalize_text(value)
    if pd.isna(normalized):
        return pd.NA
    values = []
    for item in str(normalized).split(";"):
        category = _normalize_category(item, mapping)
        if pd.notna(category) and category not in values:
            values.append(category)
    return ";".join(values) if values else pd.NA


def _normalize_prompt_detail(value: object):
    if pd.isna(value):
        return pd.NA
    text = str(value).strip()
    match = re.fullmatch(r"([1-5])(?:\s*(?:[-–—�].*)?)?", text)
    if not match:
        return pd.NA
    return int(match.group(1))


def _normalize_follow_up_measure(source_column: object) -> str:
    return FOLLOW_UP_MEASURE_ALIASES.get(str(source_column), "unspecified")


def _category_validation_errors(record: dict) -> list[str]:
    errors = []
    for field, allowed in (
        ("learning_activity", LEARNING_ACTIVITIES),
        ("workload_pressure", WORKLOAD_PRESSURES),
        ("perceived_productivity", PRODUCTIVITY_RATINGS),
        ("prompt_purpose", PROMPT_PURPOSES),
        ("prompt_change", PROMPT_CHANGE_VALUES),
        ("prompt_change_reason", PROMPT_CHANGE_REASON_VALUES),
        ("follow_up_prompt_behaviour", FOLLOW_UP_BEHAVIOUR_VALUES),
        ("prompt_detail_change", PROMPT_DETAIL_CHANGE_VALUES),
    ):
        value = record.get(field)
        if pd.notna(value) and str(value) not in allowed:
            errors.append(f"{field}: unsupported category '{value}'")

    methods = record.get("study_methods")
    if pd.notna(methods):
        invalid_methods = [
            method
            for method in str(methods).split(";")
            if method not in STUDY_METHODS
        ]
        if invalid_methods:
            errors.append(
                f"study_methods: unsupported categories {invalid_methods}"
            )
    other_purposes = record.get("other_prompt_purposes")
    if pd.notna(other_purposes):
        invalid_purposes = [
            purpose
            for purpose in str(other_purposes).split(";")
            if purpose not in PROMPT_PURPOSES
        ]
        if invalid_purposes:
            errors.append(
                "other_prompt_purposes: unsupported categories "
                f"{invalid_purposes}"
            )
    return errors


def normalize_week_export(
    file_path: str | Path,
    week_number: int | None = None,
    consented_participant_references: set[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Normalize one export, retain only research fields, and report exclusions.

    Within each workbook, the first source row for a normalized participant code
    is retained; later rows for the same participant-week are duplicates.
    """
    file_path = Path(file_path)
    filename_week = None
    if re.fullmatch(r"Week_0[1-6]_REAL\.xlsx", file_path.name, re.IGNORECASE):
        filename_week = study_week_from_filename(file_path)
    if week_number is None:
        if filename_week is None:
            raise SchemaNormalizationError(
                "Study week could not be assigned from the export filename."
            )
        week_number = filename_week
    elif filename_week is not None and filename_week != week_number:
        raise SchemaNormalizationError(
            f"Filename identifies Week {filename_week}, not Week {week_number}."
        )
    if isinstance(week_number, bool) or not FIRST_STUDY_WEEK <= week_number <= LAST_STUDY_WEEK:
        raise SchemaNormalizationError("Study week must be an integer from 1 to 6.")

    source = pd.read_excel(file_path)
    resolved = _resolve_columns(list(source.columns))
    absent_fields = [
        field for field in CANONICAL_FIELDS if field not in resolved
    ]
    warnings = [
        f"{file_path.name}: expected field '{field}' was absent."
        for field in absent_fields
    ]

    consent_column = next(
        (
            column
            for column in source.columns
            if _header_key(column) == _header_key(CONSENT_COLUMN)
        ),
        None,
    )
    eligible = pd.Series(True, index=source.index)
    excluded_consent_records = 0
    if consent_column is not None:
        eligible = (
            source[consent_column]
            .astype("string")
            .str.strip()
            .str.casefold()
            .eq(CONSENTED_VALUE.casefold())
            .fillna(False)
        )
        excluded_consent_records = int((~eligible).sum())
    elif consented_participant_references is None:
        raise SchemaNormalizationError(
            f"Required consent column/field '{CONSENT_COLUMN}' is absent from "
            f"{file_path.name}, and no previously consented participant codes "
            "are available."
        )
    elif "consent" not in absent_fields:
        absent_fields.append("consent")
        warnings.append(
            f"{file_path.name}: consent field absent; follow-up rows are "
            "restricted to previously consented participant codes."
        )
    else:
        absent_fields.append("consent")
        warnings.append(
            f"{file_path.name}: consent field absent; follow-up rows are "
            "restricted to previously consented participant codes."
        )

    canonical = pd.DataFrame(index=source.index)
    for field, source_column in resolved.items():
        canonical[field] = source[source_column]
    for field in CANONICAL_FIELDS:
        if field not in canonical:
            canonical[field] = pd.NA
    canonical["study_week"] = week_number

    canonical["participant_reference"] = canonical[
        "participant_reference"
    ].map(_normalize_code).astype("string")
    canonical["participant_reference"] = canonical[
        "participant_reference"
    ].replace("", pd.NA)

    if consent_column is None:
        previous = {
            _normalize_code(reference)
            for reference in consented_participant_references or set()
        }
        eligible &= canonical["participant_reference"].isin(previous)
        excluded_consent_records = int((~eligible).sum())

    eligible_participant_references = set(
        canonical.loc[eligible, "participant_reference"].dropna().astype(str)
    )
    missing_value_counts = {
        field: int(canonical.loc[eligible, field].isna().sum())
        for field in CANONICAL_FIELDS
        if field != "participant_reference"
    }

    categorical_maps = {
        "learning_activity": LEARNING_ACTIVITY_MAP,
        "study_methods": STUDY_METHOD_MAP,
        "prompt_purpose": PROMPT_PURPOSE_MAP,
        "other_prompt_purposes": PROMPT_PURPOSE_MAP,
    }
    for field in (
        "learning_activity",
        "workload_pressure",
        "study_methods",
        "perceived_productivity",
        "prompt_purpose",
        "other_prompt_purposes",
        "follow_up_prompt_behaviour",
        "prompt_change",
        "prompt_change_reason",
        "prompt_detail_change",
    ):
        if field not in canonical:
            continue
        mapping = categorical_maps.get(field)
        if field in {"study_methods", "other_prompt_purposes"}:
            canonical[field] = canonical[field].map(
                lambda value: _normalize_multi_select(value, mapping)
            )
        else:
            canonical[field] = canonical[field].map(
                lambda value: _normalize_category(value, mapping)
            )

    for field in (
        "ai_study_hours",
        "independent_study_hours",
        "ai_sessions",
        "prompt_count",
    ):
        if field in canonical:
            raw_values = canonical[field]
            canonical[field] = pd.to_numeric(raw_values, errors="coerce")
            malformed = raw_values.notna() & (
                canonical[field].isna()
                | raw_values.map(
                    lambda value: isinstance(value, (bool, np.bool_))
                )
            )
            canonical[f"_{field}_invalid"] = False
            canonical.loc[malformed, f"_{field}_invalid"] = True

    if "prompt_detail" in canonical:
        raw_detail = canonical["prompt_detail"]
        canonical["prompt_detail"] = raw_detail.map(_normalize_prompt_detail)
        malformed = raw_detail.notna() & canonical["prompt_detail"].isna()
        canonical["_prompt_detail_invalid"] = False
        canonical.loc[malformed, "_prompt_detail_invalid"] = True

    follow_up_measure = None
    if "follow_up_prompt_behaviour" in resolved:
        follow_up_measure = _normalize_follow_up_measure(
            resolved["follow_up_prompt_behaviour"]
        )
        canonical["follow_up_prompt_measure"] = follow_up_measure

    invalid_reasons = {}
    for index, row in canonical.iterrows():
        record = row.to_dict()
        reasons = _category_validation_errors(record)
        for field, minimum, maximum, integer_only in (
            ("ai_study_hours", MIN_STUDY_HOURS, MAX_STUDY_HOURS, False),
            ("independent_study_hours", MIN_STUDY_HOURS, MAX_STUDY_HOURS, False),
            ("ai_sessions", 0, MAX_PROMPT_COUNT, True),
            ("prompt_count", MIN_PROMPT_COUNT, MAX_PROMPT_COUNT, True),
            ("prompt_detail", 1, 5, True),
        ):
            value = record.get(field)
            if pd.notna(value):
                if (
                    value < minimum
                    or value > maximum
                    or (integer_only and not float(value).is_integer())
                ):
                    reasons.append(
                        f"{field}: value {value!r} outside valid range "
                        f"{minimum}..{maximum}"
                        + (" (integer required)" if integer_only else "")
                    )
        for field in ("ai_study_hours", "independent_study_hours"):
            if record.get(f"_{field}_invalid"):
                reasons.append(f"{field}: non-numeric value")
        for field in ("ai_sessions", "prompt_count"):
            if record.get(f"_{field}_invalid"):
                reasons.append(f"{field}: non-numeric value")
        if record.get("_prompt_detail_invalid"):
            reasons.append("prompt_detail: invalid rating; expected 1 through 5")

        reference = record.get("participant_reference")
        if pd.isna(reference):
            reasons.append("participant_reference: missing")
        elif not PARTICIPANT_REFERENCE_PATTERN.fullmatch(str(reference)):
            reasons.append(
                "participant_reference: invalid format after normalization"
            )
        if reasons:
            invalid_reasons[index] = reasons

    eligible_indices = set(source.index[eligible])
    canonical = canonical.loc[canonical.index.isin(eligible_indices)].copy()
    invalid_indices = set(invalid_reasons).intersection(canonical.index)
    invalid_records = len(invalid_indices)
    if invalid_indices:
        canonical = canonical.drop(index=list(invalid_indices))

    duplicate_mask = canonical.duplicated(
        subset=["participant_reference", "study_week"],
        keep="first",
    )
    duplicate_records = int(duplicate_mask.sum())
    duplicate_rows = canonical.loc[
        canonical.duplicated(
            subset=["participant_reference", "study_week"],
            keep=False,
        )
    ]
    duplicate_groups = duplicate_rows.drop_duplicates(
        subset=["participant_reference", "study_week"]
    )
    conflicting_duplicate_groups = 0
    duplicate_conflicting_fields = set()
    for _, group in duplicate_rows.groupby(
        ["participant_reference", "study_week"],
        sort=False,
        dropna=False,
    ):
        conflicting_fields = [
            field
            for field in CANONICAL_FIELDS
            if field not in {"participant_reference", "study_week"}
            and group[field].nunique(dropna=False) > 1
        ]
        if conflicting_fields:
            conflicting_duplicate_groups += 1
            duplicate_conflicting_fields.update(conflicting_fields)
    canonical = canonical.loc[~duplicate_mask].copy()

    helper_columns = [
        column for column in canonical.columns if column.startswith("_")
    ]
    canonical = canonical.drop(columns=helper_columns, errors="ignore")
    canonical = canonical[
        [
            "participant_reference",
            "study_week",
            *[
                field
                for field in CANONICAL_FIELDS
                if field != "participant_reference"
            ],
            *(["follow_up_prompt_measure"] if "follow_up_prompt_measure" in canonical else []),
        ]
    ]
    canonical = canonical.reset_index(drop=True)
    canonical.attrs["quality"] = {
        "source_file": file_path.name,
        "source_columns": [str(column) for column in source.columns],
        "mapped_fields": sorted(resolved),
        "consent_column_present": consent_column is not None,
        "follow_up_prompt_measure": follow_up_measure,
        "study_week": week_number,
        "raw_records": int(len(source)),
        "excluded_consent_records": excluded_consent_records,
        "invalid_records": invalid_records,
        "duplicate_records": duplicate_records,
        "duplicate_participant_week_groups": int(len(duplicate_groups)),
        "conflicting_duplicate_groups": conflicting_duplicate_groups,
        "duplicate_conflicting_fields": sorted(
            duplicate_conflicting_fields
        ),
        "valid_records": int(len(canonical)),
        "missing_fields": absent_fields,
        "missing_value_counts": missing_value_counts,
        "warnings": warnings,
        "invalid_record_reasons": [
            {
                "source_row": int(index) + 2,
                "reasons": reasons,
            }
            for index, reasons in invalid_reasons.items()
            if index in eligible_indices
        ],
    }
    canonical.attrs["consented_participant_references"] = (
        eligible_participant_references
    )
    return canonical, canonical.attrs["quality"]
