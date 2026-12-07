"""Transparent deterministic study-behaviour pattern discovery."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _valid_number(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _confidence(valid_n: int, indicator_count: int, competing: bool = False) -> str:
    if valid_n < 4 or indicator_count < 2:
        return "Low"
    if competing:
        return "Moderate"
    return "High"


def _result(
    pattern: str,
    evidence: list[dict],
    indicators: list[str],
    direction: str,
    weeks_considered: list[int],
    valid_n: int,
    limitations: str,
) -> dict:
    return {
        "pattern": pattern,
        "evidence": evidence,
        "indicators": indicators,
        "direction_of_change": direction,
        "weeks_considered": weeks_considered,
        "confidence_evidence_level": _confidence(
            valid_n,
            len(indicators),
            competing=False,
        ),
        "limitations": limitations,
        "causal_claim": False,
    }


def _cohort_medians(participants: pd.DataFrame) -> dict[str, float]:
    fields = (
        "ai_study_share_standard_deviation",
        "independent_study_share_standard_deviation",
        "ai_study_hours_direction_reversal_count",
        "ai_study_share_direction_reversal_count",
    )
    return {
        field: float(pd.to_numeric(participants[field], errors="coerce").median())
        if field in participants
        else 0.0
        for field in fields
    }


def discover_deterministic_patterns(
    participant_features: pd.DataFrame,
) -> list[dict]:
    """Create descriptive, reproducible pattern results per participant."""
    medians = _cohort_medians(participant_features)
    ai_spread_median = medians[
        "ai_study_share_standard_deviation"
    ]
    ai_reversal_median = medians[
        "ai_study_share_direction_reversal_count"
    ]
    results = []

    for _, row in participant_features.sort_values(
        "participant_reference",
        kind="stable",
    ).iterrows():
        participant = str(row["participant_reference"])
        patterns = []

        ai_w1 = _valid_number(row.get("ai_study_share_week_01"))
        ai_w6 = _valid_number(row.get("ai_study_share_week_06"))
        ind_w1 = _valid_number(row.get("independent_study_share_week_01"))
        ind_w6 = _valid_number(row.get("independent_study_share_week_06"))
        ai_change = _valid_number(row.get("ai_study_share_first_to_last_change"))
        ind_change = _valid_number(
            row.get("independent_study_share_first_to_last_change")
        )
        ai_slope = _valid_number(row.get("ai_study_share_linear_slope_per_week"))
        ai_valid_n = int(
            pd.to_numeric(
                pd.Series([row.get("ai_study_share_valid_observation_count")]),
                errors="coerce",
            ).iloc[0]
        ) if pd.notna(row.get("ai_study_share_valid_observation_count")) else 0
        prompt_w1 = _valid_number(row.get("prompt_frequency_week_01"))
        prompt_w6 = _valid_number(row.get("prompt_frequency_week_06"))
        prompt_change = _valid_number(
            row.get("prompt_frequency_first_to_last_change")
        )

        if ai_w1 is not None and ai_w6 is not None and ai_change is not None:
            if ai_change > 0 and ai_slope is not None and ai_slope > 0:
                evidence = [
                    {
                        "indicator": "AI Study Share",
                        "week_01": ai_w1,
                        "week_06": ai_w6,
                        "change": ai_change,
                        "unit": "percentage_points",
                    }
                ]
                indicators = ["AI Study Share"]
                if ind_w1 is not None and ind_w6 is not None and ind_change is not None:
                    evidence.append(
                        {
                            "indicator": "Independent Study Share",
                            "week_01": ind_w1,
                            "week_06": ind_w6,
                            "change": ind_change,
                            "unit": "percentage_points",
                        }
                    )
                    indicators.append("Independent Study Share")
                if prompt_w1 is not None and prompt_w6 is not None:
                    evidence.append(
                        {
                            "indicator": "Prompt Frequency",
                            "week_01": prompt_w1,
                            "week_06": prompt_w6,
                            "change": prompt_change,
                            "unit": "prompts per week",
                        }
                    )
                    indicators.append("Prompt Frequency")
                patterns.append(
                    _result(
                        "AI-assisted study increasing",
                        evidence,
                        indicators,
                        "increasing AI-assisted behaviour",
                        [1, 6],
                        ai_valid_n,
                        "Observed descriptive change only; no claim that AI use improved, harmed, or caused learning outcomes.",
                    )
                )

        if ind_w1 is not None and ind_w6 is not None and ind_change is not None:
            if ind_change < 0:
                patterns.append(
                    _result(
                        "Independent study decreasing",
                        [
                            {
                                "indicator": "Independent Study Share",
                                "week_01": ind_w1,
                                "week_06": ind_w6,
                                "change": ind_change,
                                "unit": "percentage_points",
                            }
                        ],
                        ["Independent Study Share"],
                        "decreasing independent study",
                        [1, 6],
                        ai_valid_n,
                        "Describes reported time allocation only; it does not establish over-reliance or learning quality.",
                    )
                )

        ai_std = _valid_number(row.get("ai_study_share_standard_deviation"))
        ai_reversals = _valid_number(
            row.get("ai_study_share_direction_reversal_count")
        )
        if (
            ai_std is not None
            and ai_std <= ai_spread_median
            and ai_reversals is not None
            and ai_reversals <= ai_reversal_median
        ):
            patterns.append(
                _result(
                    "Balanced and Consistent",
                    [
                        {
                            "indicator": "AI Study Share standard deviation",
                            "value": ai_std,
                            "cohort_median_for_comparison": ai_spread_median,
                        },
                        {
                            "indicator": "AI Study Share direction reversals",
                            "value": ai_reversals,
                            "cohort_median_for_comparison": ai_reversal_median,
                        },
                    ],
                    [
                        "AI Study Share variability",
                        "AI Study Share direction reversals",
                    ],
                    "stable study-share allocation",
                    list(range(1, 7)),
                    ai_valid_n,
                    "Cohort-relative descriptive comparison only; balanced does not mean ideal or correct.",
                )
            )

        if (
            ai_std is not None
            and ai_std > ai_spread_median
            and ai_reversals is not None
            and ai_reversals >= 1
        ):
            patterns.append(
                _result(
                    "Inconsistent Study Behaviour",
                    [
                        {
                            "indicator": "AI Study Share standard deviation",
                            "value": ai_std,
                            "cohort_median_for_comparison": ai_spread_median,
                        },
                        {
                            "indicator": "AI Study Share direction reversals",
                            "value": ai_reversals,
                        },
                    ],
                    [
                        "AI Study Share variability",
                        "AI Study Share direction reversals",
                    ],
                    "changing pattern",
                    list(range(1, 7)),
                    ai_valid_n,
                    "Describes repeated reported change only; missing values and self-report error remain possible.",
                )
            )

        results.append(
            {
                "participant_reference": participant,
                "patterns": patterns,
                "pattern_count": len(patterns),
                "observed_weeks": (
                    str(row.get("observed_weeks"))
                    if pd.notna(row.get("observed_weeks"))
                    else ""
                ),
                "limitations": [
                    "Descriptive participant-level summary.",
                    "No causal or clinical interpretation.",
                    "Cohort-relative consistency rules are exploratory.",
                    "Not a recommendation or diagnosis.",
                ],
            }
        )

    return results


def write_deterministic_pattern_report(
    participant_features: pd.DataFrame,
    output_file: Path | None = None,
) -> dict:
    if output_file is None:
        base_dir = Path(__file__).resolve().parents[3]
        output_file = (
            base_dir
            / "reports"
            / "component3"
            / "deterministic_study_patterns.json"
        )
    results = discover_deterministic_patterns(participant_features)
    report = {
        "research_status": "descriptive - exploratory",
        "recommendations_generated": False,
        "student_ui_exposure": False,
        "participant_count": int(len(participant_features)),
        "pattern_results": results,
        "limitations": [
            "Patterns describe observed longitudinal questionnaire responses.",
            "No diagnosis or causal claim is made.",
            "Cohort-relative consistency comparisons are exploratory.",
            "Missing observations remain visible and are not imputed.",
            "Deterministic labels are not validated student-facing categories.",
        ],
    }
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    return report

