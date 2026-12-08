import json

import numpy as np
import pandas as pd
import pytest

from app.services.longitudinal import pattern_evolution


def weekly_data(
    shares,
    *,
    participant="P1",
    weeks=None,
    prompts=None,
    workloads=None,
    productivity=None,
    learning=None,
    purposes=None,
    methods=None,
    prompt_details=None,
    followups=None,
):
    weeks = list(range(1, len(shares) + 1)) if weeks is None else list(weeks)
    prompts = [5] * len(shares) if prompts is None else list(prompts)
    workloads = ["Moderate"] * len(shares) if workloads is None else list(workloads)
    productivity = ["Neutral"] * len(shares) if productivity is None else list(productivity)
    learning = ["Concept learning"] * len(shares) if learning is None else list(learning)
    purposes = ["Concept explanation"] * len(shares) if purposes is None else list(purposes)
    methods = ["Reading textbooks/notes"] * len(shares) if methods is None else list(methods)
    prompt_details = [3] * len(shares) if prompt_details is None else list(prompt_details)
    followups = ["Often"] * len(shares) if followups is None else list(followups)
    rows = []
    for index, (week, share) in enumerate(zip(weeks, shares)):
        rows.append(
            {
                "participant_reference": participant,
                "study_week": week,
                "ai_study_hours": float(share),
                "independent_study_hours": float(100 - share),
                "ai_sessions": 2,
                "prompt_count": prompts[index],
                "workload_pressure": workloads[index],
                "perceived_productivity": productivity[index],
                "learning_activity": learning[index],
                "prompt_purpose": purposes[index],
                "other_prompt_purposes": None,
                "study_methods": methods[index],
                "prompt_detail": prompt_details[index],
                "follow_up_prompt_behaviour": followups[index],
                "follow_up_prompt_measure": (
                    "frequency" if week == 1 else "agreement"
                ),
                "prompt_change": None,
                "prompt_change_reason": None,
                "prompt_detail_change": None,
            }
        )
    return pd.DataFrame(rows)


def analyze(data, assignments=None):
    return pattern_evolution.analyze_pattern_evolution(data, assignments)


def get_profile(report, participant="P1"):
    return report["participant_overall_profiles"].set_index(
        "participant_reference"
    ).loc[participant]


def test_complete_six_week_profile_has_ordered_weeks_summaries_and_no_future_state():
    data = weekly_data([20, 25, 30, 35, 40, 45], prompts=[2, 3, 5, 6, 8, 10])

    report = analyze(data)
    profile = get_profile(report)

    assert profile["complete_six_week_trajectory"]
    assert profile["observed_weeks"] == [1, 2, 3, 4, 5, 6]
    assert [week["study_week"] for week in profile["chronological_weeks"]] == [
        1, 2, 3, 4, 5, 6
    ]
    assert profile["indicator_summaries"]["ai_study_share"]["week_01_value"] == pytest.approx(20)
    assert profile["indicator_summaries"]["ai_study_share"]["week_06_value"] == pytest.approx(45)
    assert profile["indicator_summaries"]["ai_study_share"]["first_to_last_change"] == pytest.approx(25)
    assert profile["indicator_summaries"]["ai_study_share"]["trend_direction"] == "increased"
    assert report["cohort_summary"]["complete_six_week_trajectories"] == 1


@pytest.mark.parametrize(
    ("weeks", "expected_complete", "missing"),
    [
        ([1, 2, 3, 4, 5], False, [6]),
        ([1, 3, 4, 5, 6], False, [2]),
        ([1, 2, 4, 5, 6], False, [3]),
    ],
)
def test_incomplete_trajectories_are_explicit_and_never_filled(weeks, expected_complete, missing):
    shares = [20 + week for week in weeks]
    report = analyze(weekly_data(shares, weeks=weeks))
    profile = get_profile(report)

    assert bool(profile["complete_six_week_trajectory"]) is expected_complete
    assert profile["missing_weeks"] == missing
    assert len(report["participant_weekly_profiles"]) == len(weeks)
    for week in missing:
        week_slot = profile["chronological_weeks"][week - 1]
        assert not week_slot["observed"]
        assert week_slot["values"] is None
        assert week_slot["pattern_state"] is None


@pytest.mark.parametrize("week_count", [1, 2])
def test_one_or_two_observations_do_not_claim_a_longitudinal_trend(week_count):
    report = analyze(weekly_data([20, 40][:week_count]))
    profile = get_profile(report)

    assert profile["indicator_summaries"]["ai_study_share"]["trend_slope_per_week"] is None
    assert profile["latest_pattern"] == "Insufficient Evidence"
    assert all(
        state["evidence_level"] in {
            "Insufficient Evidence",
            "Limited Evidence",
        }
        for state in profile["weekly_pattern_states"]
    )


def test_missing_numeric_responses_remain_missing_and_week_specific_summary_is_null():
    data = weekly_data([20, 25, 30, 35, 40, 45])
    data.loc[data["study_week"] == 1, "ai_study_hours"] = np.nan

    report = analyze(data)
    profile = get_profile(report)

    assert profile["indicator_summaries"]["ai_study_hours"]["week_01_value"] is None
    week_one = profile["chronological_weeks"][0]
    assert week_one["values"]["ai_study_hours"] is None
    assert week_one["values"]["ai_study_share"] is None
    assert report["participant_weekly_profiles"].loc[
        report["participant_weekly_profiles"]["study_week"] == 1,
        "ai_study_hours",
    ].isna().all()


def test_constant_values_are_described_as_balanced_consistent_after_slope_minimum():
    data = pd.concat(
        [
            weekly_data([40] * 6, participant=f"P{index:02d}")
            for index in range(25)
        ],
        ignore_index=True,
    )
    report = analyze(data)
    profile = get_profile(report, "P00")

    assert profile["latest_pattern"] == "Balanced and Consistent"
    assert profile["indicator_summaries"]["ai_study_share"]["trend_direction"] == "unchanged"
    assert profile["weekly_pattern_states"][-1]["explanation"]["supporting_indicators"] == [
        "AI Study Share",
        "Independent Study Share",
    ]


def test_increasing_ai_share_explanation_has_values_and_noncausal_boundary():
    report = analyze(
        weekly_data(
            [20, 25, 30, 35, 40, 45],
            prompts=[2, 3, 5, 6, 8, 10],
        )
    )
    profile = get_profile(report)
    state = profile["weekly_pattern_states"][-1]
    explanation = state["explanation"]

    assert state["pattern_state"] == "AI-Assisted Study Increasing"
    assert explanation["pattern"] == state["pattern_state"]
    assert "AI Study Share" in explanation["supporting_indicators"]
    assert [item["study_week"] for item in explanation["observed_series"][0]["values"]] == [
        1, 2, 3, 4, 5, 6
    ]
    assert "Week 01 = 20.0" in explanation["explanation"]
    assert explanation["evidence_level"] in {
        "Limited Evidence",
        "Moderate Evidence",
        "Stronger Evidence",
    }
    assert not any(
        forbidden in explanation["explanation"].casefold()
        for forbidden in ("caused", "resulted in", "dependent")
    )


def test_decreasing_ai_share_does_not_get_increasing_state():
    report = analyze(weekly_data([60, 55, 50, 45, 40, 35]))
    profile = get_profile(report)

    assert profile["indicator_summaries"]["ai_study_share"]["trend_direction"] == "decreased"
    assert profile["latest_pattern"] != "AI-Assisted Study Increasing"


def test_independent_study_increasing_requires_hours_and_share_direction():
    data = weekly_data([70, 65, 60, 55, 50, 45])
    report = analyze(data)
    profile = get_profile(report)

    assert profile["latest_pattern"] == "Independent Study Increasing"
    assert profile["weekly_pattern_states"][-1]["supporting_indicators"] == [
        "Independent Study Hours",
        "Independent Study Share",
    ]


def test_fluctuating_study_behaviour_is_flagged_after_repeated_reversals():
    report = analyze(weekly_data([20, 60, 25, 65, 30, 70]))
    profile = get_profile(report)

    assert profile["latest_pattern"] == "Inconsistent Study Behaviour"
    assert profile["weekly_pattern_states"][-1]["prefix_trends"]["ai_study_share"][
        "direction_reversal_count"
    ] >= 2
    assert "direction reversals" in profile["weekly_pattern_states"][-1][
        "explanation"
    ]["explanation"]


def _twenty_five_person_cohort(primary_rows):
    rows = [primary_rows]
    for index in range(24):
        shares = [20, 20]
        rows.append(
            weekly_data(
                shares,
                participant=f"Q{index:02d}",
                weeks=[1, 2],
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_workload_change_is_reported_as_cooccurrence_not_causality():
    primary = weekly_data(
        [10, 70],
        weeks=[1, 2],
        workloads=["Low", "High"],
    )
    report = analyze(_twenty_five_person_cohort(primary))
    profile = get_profile(report)
    week_two = profile["weekly_pattern_states"][1]

    assert week_two["pattern_state"] == "Workload-Associated Change"
    assert "Workload/Academic Pressure" in week_two["supporting_indicators"]
    assert week_two["weeks_used"] == [1, 2]
    assert "Low to High" in week_two["explanation"]["explanation"]
    assert "AI Study Hours" in week_two["explanation"]["explanation"]
    assert "coincided" in week_two["explanation"]["explanation"].casefold() or (
        "changed" in week_two["explanation"]["explanation"].casefold()
    )
    assert "causal" in week_two["explanation"]["limitations"][2].casefold()


def test_productivity_changes_are_included_as_observed_weekly_changes():
    report = analyze(
        weekly_data(
            [35, 35],
            weeks=[1, 2],
            productivity=["Somewhat unproductive", "Somewhat productive"],
        )
    )
    profile = get_profile(report)
    week_two_changes = profile["weekly_pattern_states"][1]["week_changes"]

    assert any(
        change["indicator"] == "perceived_productivity"
        and change["previous_value"] == "Somewhat unproductive"
        and change["current_value"] == "Somewhat productive"
        for change in week_two_changes
    )


def test_learning_and_prompt_indicators_keep_multi_select_and_measure_semantics():
    data = weekly_data(
        [35, 35],
        weeks=[1, 2],
        learning=["Concept learning", "Practice problems"],
        purposes=["Concept explanation", "Revision"],
        methods=["Reading textbooks/notes", "Active recall;Practice problems"],
        prompt_details=[2, 4],
        followups=["Often", "Often"],
    )
    report = analyze(data)
    profile = get_profile(report)
    summaries = profile["indicator_summaries"]
    changes = profile["weekly_pattern_states"][1]["week_changes"]

    assert summaries["learning_activity"]["category_counts"] == {
        "Concept learning": 1,
        "Practice problems": 1,
    }
    assert summaries["prompt_purpose"]["category_counts"] == {
        "Concept explanation": 1,
        "Revision": 1,
    }
    assert summaries["study_methods"]["category_counts"]["Active recall"] == 1
    assert summaries["prompt_detail"]["trend_not_calculated_reason"].startswith(
        "Ordinal categories"
    )
    assert not any(
        item["indicator"] == "follow_up_prompt_behaviour"
        for item in changes
    )
    methods_change = next(
        item for item in changes if item["indicator"] == "study_methods"
    )
    assert methods_change["added_categories"] == ["Active recall", "Practice problems"]


def test_transition_records_identify_pattern_state_updates_and_no_change_is_empty():
    increasing_data = pd.concat(
        [
            weekly_data([10, 20, 30, 40, 50, 60]),
            *[
                weekly_data([20] * 6, participant=f"Q{index:02d}")
                for index in range(24)
            ],
        ],
        ignore_index=True,
    )
    stable_data = pd.concat(
        [
            weekly_data([40] * 6, participant=f"P{index:02d}")
            for index in range(25)
        ],
        ignore_index=True,
    )
    increasing = analyze(increasing_data)
    stable = analyze(stable_data)

    assert not increasing["participant_pattern_transitions"].empty
    transitions = increasing["participant_pattern_transitions"]
    target_transitions = transitions.loc[
        transitions["participant_reference"].eq("P1")
    ]
    assert set(target_transitions["transition_week"]) == {4}
    assert target_transitions.iloc[0][
        "transition_interpretation"
    ].startswith("Pattern state changed between Week 03 and Week 04")
    assert target_transitions.iloc[0]["to_week"] == (
        target_transitions.iloc[0]["from_week"] + 1
    )
    assert stable["participant_pattern_transitions"].empty


def test_privacy_suppresses_weekly_pattern_distribution_with_small_cell():
    rows = []
    for index in range(10):
        if index == 0:
            rows.append(weekly_data([20, 40], weeks=[1, 2], participant=f"P{index}"))
        else:
            rows.append(weekly_data([20, 20], weeks=[1, 2], participant=f"P{index}"))
    rows.extend(
        weekly_data([20, 20], weeks=[1, 2], participant=f"R{index:02d}")
        for index in range(15)
    )
    report = analyze(pd.concat(rows, ignore_index=True))
    distribution = report["cohort_pattern_distribution"]["Week 02"]

    assert distribution["status"] == "suppressed"
    assert distribution["groups"] == []
    assert report["cohort_summary"]["privacy_minimum_group_size"] == 5


def test_participant_profiles_are_isolated_and_prefix_states_have_no_future_leakage():
    first = weekly_data([20, 25, 30, 35, 40, 45], prompts=[1, 2, 3, 4, 5, 6])
    second = pd.concat(
        [
            first,
            weekly_data([55, 50, 45, 40, 35, 30], participant="P2"),
        ],
        ignore_index=True,
    )
    changed_future = first.copy()
    changed_future.loc[changed_future["study_week"] == 6, "ai_study_hours"] = 95
    changed_future.loc[changed_future["study_week"] == 6, "independent_study_hours"] = 5

    report_one = analyze(first)
    report_two = analyze(second)
    report_future = analyze(changed_future)
    p1_one = get_profile(report_one)
    p1_two = get_profile(report_two)
    p1_future = get_profile(report_future)

    assert p1_one["indicator_summaries"]["ai_study_share"]["mean"] == pytest.approx(
        p1_two["indicator_summaries"]["ai_study_share"]["mean"]
    )
    state_week_04 = p1_one["weekly_pattern_states"][3]
    changed_state_week_04 = p1_future["weekly_pattern_states"][3]
    assert state_week_04["pattern_state"] == changed_state_week_04["pattern_state"]
    assert state_week_04["explanation"] == changed_state_week_04["explanation"]


def test_rule_ml_comparison_is_measured_but_kept_aggregate_and_exploratory():
    data = pd.concat(
        [
            weekly_data([20, 25, 30, 35, 40, 45], participant=f"P{index}")
            for index in range(10)
        ],
        ignore_index=True,
    )
    assignments = pd.DataFrame(
        {
            "participant_reference": [f"P{index}" for index in range(10)],
            "cluster": [0] * 9 + [1],
        }
    )

    report = analyze(data, assignments)
    comparison = report["ml_vs_rule_comparison"]

    assert comparison["status"] == "measured"
    assert comparison["participants_compared"] == 10
    assert -1 <= comparison["adjusted_rand_index"] <= 1
    assert comparison["exploratory_ml_status"] == "Exploratory ML Pattern Discovery"
    assert comparison["student_ui_exposure"] is False
    assert "participant_reference" not in json.dumps(comparison)
    assert comparison["contingency_table_status"] == "suppressed_small_cell"


def test_writer_creates_private_profiles_and_aggregate_reports_without_codes_in_cohort(
    monkeypatch,
    tmp_path,
):
    data = weekly_data([20, 30, 40, 50, 60, 70])
    outputs = {
        "weekly": tmp_path / "weekly.csv",
        "evolution": tmp_path / "evolution.json",
        "transitions": tmp_path / "transitions.csv",
        "overall": tmp_path / "overall.csv",
        "cohort": tmp_path / "cohort.json",
        "comparison": tmp_path / "comparison.json",
    }
    for name, value in (
        ("PARTICIPANT_WEEKLY_PROFILE_FILE", outputs["weekly"]),
        ("PATTERN_EVOLUTION_FILE", outputs["evolution"]),
        ("PATTERN_TRANSITIONS_FILE", outputs["transitions"]),
        ("OVERALL_PROFILES_FILE", outputs["overall"]),
        ("COHORT_PATTERN_REPORT_FILE", outputs["cohort"]),
        ("ML_RULE_COMPARISON_FILE", outputs["comparison"]),
    ):
        monkeypatch.setattr(pattern_evolution, name, value)
    monkeypatch.setattr(pattern_evolution, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(pattern_evolution, "REPORT_DIR", tmp_path)

    report = pattern_evolution.write_pattern_evolution(data)
    cohort_json = outputs["cohort"].read_text(encoding="utf-8")

    assert all(path.exists() for path in outputs.values())
    assert len(report["participant_weekly_profiles"]) == 6
    assert "P1" not in cohort_json
    assert report["recommendations_generated"] is False
    assert report["student_ui_exposure"] is False


def test_raw_prompt_text_is_never_copied_into_analytic_outputs():
    data = weekly_data([25, 30, 35, 40])
    data["raw_prompt_text"] = "student-entered prompt that must not be surfaced"

    report = analyze(data)
    serialized = json.dumps(report["participant_pattern_evolution"])

    assert "student-entered prompt" not in serialized
    assert "raw_prompt_text" not in serialized


def test_missing_week_records_are_rejected_and_not_bridged():
    duplicate = pd.concat(
        [
            weekly_data([20], weeks=[1]),
            weekly_data([30], weeks=[1]),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="Duplicate participant-week"):
        analyze(duplicate)

