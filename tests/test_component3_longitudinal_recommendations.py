import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from app.services.longitudinal import pattern_evolution
from app.services.longitudinal.recommendations import (
    RecommendationFeedbackStore,
    generate_longitudinal_recommendations,
    privacy_protect_feedback_group_counts,
    recommendation_rule_manifest,
)
from app.services.longitudinal.recommendations.longitudinal_recommendation_engine import (
    GOAL_LIBRARY,
)


NUMERIC_INDICATORS = (
    "ai_study_hours",
    "independent_study_hours",
    "total_study_hours",
    "ai_study_share",
    "independent_study_share",
    "prompt_frequency",
)


def _numeric_summary(values, weeks):
    observed = [
        (week, value)
        for week, value in zip(weeks, values)
        if value is not None
    ]
    valid_weeks = [week for week, _ in observed]
    valid_values = [float(value) for _, value in observed]
    count = len(valid_values)
    slope = None
    direction = None
    consistency = None
    reversals = 0
    if count >= 4 and len(set(valid_weeks)) >= 4:
        slope = float(np.polyfit(valid_weeks, valid_values, 1)[0])
        direction = (
            "increased" if slope > 1e-9
            else "decreased" if slope < -1e-9
            else "unchanged"
        )
        signs = [
            int(np.sign(right_value - left_value))
            for (left_week, left_value), (right_week, right_value)
            in zip(observed, observed[1:])
            if right_week == left_week + 1
            and not np.isclose(right_value, left_value)
        ]
        trend_sign = 1 if direction == "increased" else -1
        if signs:
            consistency = sum(sign == trend_sign for sign in signs) / len(signs)
            reversals = sum(
                left != right
                for left, right in zip(signs, signs[1:])
            )
    return {
        "first_observed_value": valid_values[0] if count else None,
        "first_observed_week": valid_weeks[0] if count else None,
        "latest_observed_value": valid_values[-1] if count else None,
        "latest_observed_week": valid_weeks[-1] if count else None,
        "first_to_last_change": (
            valid_values[-1] - valid_values[0] if count >= 2 else None
        ),
        "valid_observation_count": count,
        "observed_weeks": valid_weeks,
        "trend_direction": direction,
        "trend_slope_per_week": slope,
    }, {
        "direction_consistency_ratio": consistency,
        "direction_reversal_count": reversals,
    }


def make_profile(
    *,
    shares=None,
    total_hours=None,
    prompts=None,
    workloads=None,
    productivity=None,
    weeks=None,
    states=None,
    substantial_changes=(),
    evidence_level=None,
):
    """Build a compact profile fixture in the pattern-evolution output shape."""
    weeks = list(range(1, 7)) if weeks is None else list(weeks)
    shares = [40.0] * len(weeks) if shares is None else list(shares)
    total_hours = [10.0] * len(weeks) if total_hours is None else list(total_hours)
    prompts = [5.0] * len(weeks) if prompts is None else list(prompts)
    workloads = ["Moderate"] * len(weeks) if workloads is None else list(workloads)
    productivity = (
        ["Somewhat productive"] * len(weeks)
        if productivity is None
        else list(productivity)
    )
    substantial_changes = set(substantial_changes)

    ai_hours = [
        None if share is None or total is None else total * share / 100
        for share, total in zip(shares, total_hours)
    ]
    independent_hours = [
        None if share is None or total is None else total - total * share / 100
        for share, total in zip(shares, total_hours)
    ]
    independent_shares = [
        None if share is None else 100 - share for share in shares
    ]
    values_by_indicator = {
        "ai_study_hours": ai_hours,
        "independent_study_hours": independent_hours,
        "total_study_hours": total_hours,
        "ai_study_share": shares,
        "independent_study_share": independent_shares,
        "prompt_frequency": prompts,
    }
    summaries = {}
    full_trends = {}
    for indicator, values in values_by_indicator.items():
        summaries[indicator], full_trends[indicator] = _numeric_summary(
            values,
            weeks,
        )
    for indicator, values in (
        ("workload_pressure", workloads),
        ("perceived_productivity", productivity),
    ):
        valid = [
            (week, value)
            for week, value in zip(weeks, values)
            if value is not None
        ]
        summaries[indicator] = {
            "valid_observation_count": len(valid),
            "observed_weeks": [week for week, _ in valid],
            "first_observed_value": valid[0][1] if valid else None,
            "latest_observed_value": valid[-1][1] if valid else None,
        }

    state_names = (
        ["Balanced and Consistent"] * len(weeks)
        if states is None
        else list(states)
    )
    chronological = []
    weekly_states = []
    for index, week in enumerate(weeks):
        weekly_values = {
            indicator: value_list[index]
            for indicator, value_list in values_by_indicator.items()
        }
        weekly_values.update(
            {
                "workload_pressure": workloads[index],
                "perceived_productivity": productivity[index],
            }
        )
        chronological.append(
            {
                "study_week": week,
                "week_label": f"Week {week:02d}",
                "observed": True,
                "values": weekly_values,
                "pattern_state": state_names[index],
            }
        )
        prefix_trends = {}
        for indicator, values in values_by_indicator.items():
            _, prefix_trends[indicator] = _numeric_summary(
                values[:index + 1],
                weeks[:index + 1],
            )
        week_changes = []
        if index and weeks[index - 1] == week - 1:
            previous = index - 1
            for indicator, values in values_by_indicator.items():
                old, current = values[previous], values[index]
                if old is None or current is None:
                    continue
                change_key = (week, indicator)
                direction = (
                    "increased" if current > old
                    else "decreased" if current < old
                    else "unchanged"
                )
                week_changes.append(
                    {
                        "indicator": indicator,
                        "previous_value": old,
                        "current_value": current,
                        "absolute_change": abs(current - old),
                        "signed_change": current - old,
                        "percentage_change": (
                            (current - old) / abs(old) * 100
                            if old != 0
                            else None
                        ),
                        "direction": direction,
                        "from_week": week - 1,
                        "to_week": week,
                        "substantial_change": change_key in substantial_changes,
                    }
                )
            for indicator, values in (
                ("workload_pressure", workloads),
                ("perceived_productivity", productivity),
            ):
                old, current = values[previous], values[index]
                if old is not None and current is not None and old != current:
                    week_changes.append(
                        {
                            "indicator": indicator,
                            "previous_value": old,
                            "current_value": current,
                            "direction": "changed",
                            "from_week": week - 1,
                            "to_week": week,
                            "substantial_change": None,
                        }
                    )

        support = {
            "AI-Assisted Study Increasing": [
                "AI Study Share",
                "AI Study Hours",
            ],
            "Independent Study Increasing": [
                "Independent Study Hours",
                "Independent Study Share",
            ],
            "Inconsistent Study Behaviour": ["Total Study Hours"],
            "Workload-Associated Change": [
                "Workload/Academic Pressure",
                "Total Study Hours",
            ],
            "Study Behaviour Changing": [
                "Prompt Frequency",
                "Total Study Hours",
            ],
            "Balanced and Consistent": [
                "AI Study Share",
                "Independent Study Share",
            ],
        }.get(state_names[index], [])
        level = evidence_level or (
            "Moderate Evidence" if index + 1 >= 4 else "Limited Evidence"
        )
        weekly_states.append(
            {
                "study_week": week,
                "observed": True,
                "pattern_state": state_names[index],
                "evidence_level": level,
                "supporting_indicators": support,
                "prefix_trends": prefix_trends,
                "week_changes": week_changes,
            }
        )
    missing_weeks = sorted(set(range(1, 7)) - set(weeks))
    for week in missing_weeks:
        chronological.append(
            {
                "study_week": week,
                "week_label": f"Week {week:02d}",
                "observed": False,
                "values": None,
                "pattern_state": None,
            }
        )
    chronological.sort(key=lambda item: item["study_week"])
    return {
        "participant_reference": "TEST-PARTICIPANT",
        "trajectory_status": (
            "complete" if not missing_weeks else "incomplete"
        ),
        "complete_six_week_trajectory": not missing_weeks,
        "observed_weeks": weeks,
        "missing_weeks": missing_weeks,
        "weekly_pattern_states": weekly_states,
        "chronological_weeks": chronological,
        "indicator_summaries": summaries,
        "limitations": [],
    }


def categories(result):
    return [item["category"] for item in result["recommendations"]]


def test_engine_consumes_actual_pattern_evolution_profile_schema():
    rows = []
    for week, ai_hours in enumerate((2, 2.5, 3, 3.5, 4, 4.5), start=1):
        rows.append(
            {
                "participant_reference": "SYNTHETIC-01",
                "study_week": week,
                "ai_study_hours": ai_hours,
                "independent_study_hours": 10 - ai_hours,
                "ai_sessions": 2,
                "prompt_count": week + 1,
                "workload_pressure": "Moderate",
                "perceived_productivity": "Neutral",
                "learning_activity": "Concept learning",
                "prompt_purpose": "Concept explanation",
                "other_prompt_purposes": None,
                "study_methods": "Reading textbooks/notes",
                "prompt_detail": 3,
                "follow_up_prompt_behaviour": "Often",
                "follow_up_prompt_measure": (
                    "frequency" if week == 1 else "agreement"
                ),
                "prompt_change": None,
                "prompt_change_reason": None,
                "prompt_detail_change": None,
            }
        )

    profile = pattern_evolution.analyze_pattern_evolution(
        pd.DataFrame(rows)
    )["participant_pattern_evolution"][0]
    result = generate_longitudinal_recommendations(profile)

    assert profile["observed_weeks"] == [1, 2, 3, 4, 5, 6]
    assert result["status"] == "available"
    assert "increasing_ai_assisted_study" in categories(result)
    assert result["student_ui_exposure"] is False


def test_increasing_ai_share_uses_six_week_evidence_and_complement_limitation():
    result = generate_longitudinal_recommendations(
        make_profile(
            shares=[20, 25, 30, 35, 40, 45],
            states=["Insufficient Evidence"] * 3
            + ["AI-Assisted Study Increasing"] * 3,
        )
    )

    assert categories(result) == ["increasing_ai_assisted_study"]
    item = result["recommendations"][0]
    assert item["evidence_level"] == "Moderate Evidence"
    assert item["supporting_weeks"] == [f"Week {week:02d}" for week in range(1, 7)]
    assert "AI Study Share: Week 01 20.0%" in item["why_this_was_suggested"]
    assert any("complement" in text for text in item["limitations"])
    assert "caused" not in item["why_this_was_suggested"].casefold()


def test_decreasing_ai_share_does_not_trigger_ai_increase_but_can_support_independent_increase():
    result = generate_longitudinal_recommendations(
        make_profile(
            shares=[70, 65, 60, 55, 50, 45],
            states=["Insufficient Evidence"] * 3
            + ["Independent Study Increasing"] * 3,
        )
    )

    assert "increasing_ai_assisted_study" not in categories(result)
    assert "increasing_independent_study" in categories(result)


def test_prompt_frequency_requires_a_consistent_history_and_empirical_change_flag():
    result = generate_longitudinal_recommendations(
        make_profile(
            prompts=[2, 3, 5, 7, 9, 12],
            states=["Insufficient Evidence"] * 3
            + ["Study Behaviour Changing"] * 3,
            substantial_changes={(4, "prompt_frequency")},
        )
    )

    assert "increasing_prompt_frequency" in categories(result)
    prompt_item = next(
        item
        for item in result["recommendations"]
        if item["category"] == "increasing_prompt_frequency"
    )
    assert "Prompt Frequency" in prompt_item["supporting_indicators"]
    assert "Week 04" in prompt_item["supporting_weeks"]
    assert "quality" in " ".join(prompt_item["limitations"]).casefold()


def test_variable_total_study_time_uses_direction_reversals_not_a_fixed_cutoff():
    result = generate_longitudinal_recommendations(
        make_profile(
            total_hours=[4, 10, 3, 9, 2, 8],
            states=["Insufficient Evidence"] * 3
            + ["Inconsistent Study Behaviour"] * 3,
        )
    )

    assert "variable_study_time" in categories(result)
    item = next(
        item for item in result["recommendations"]
        if item["category"] == "variable_study_time"
    )
    assert "changed direction 4 times" in item["why_this_was_suggested"]


@pytest.mark.parametrize(
    ("workloads", "productivity", "substantial_changes"),
    [
        (
            ["Low", "Moderate", "Moderate", "High", "High", "High"],
            ["Somewhat productive"] * 6,
            {(4, "total_study_hours")},
        ),
        (
            ["Low", "Moderate", "Moderate", "High", "High", "High"],
            [
                "Somewhat productive",
                "Somewhat productive",
                "Somewhat productive",
                "Neutral",
                "Neutral",
                "Neutral",
            ],
            set(),
        ),
    ],
)
def test_workload_recommendation_requires_same_week_pair_and_avoids_causal_claims(
    workloads,
    productivity,
    substantial_changes,
):
    result = generate_longitudinal_recommendations(
        make_profile(
            total_hours=[8, 8, 8, 16, 16, 16],
            workloads=workloads,
            productivity=productivity,
            states=["Balanced and Consistent"] * 3
            + ["Workload-Associated Change"] * 3,
            substantial_changes=substantial_changes,
        )
    )

    assert "workload_associated_change" in categories(result)
    item = next(
        item for item in result["recommendations"]
        if item["category"] == "workload_associated_change"
    )
    assert "observed in the same interval" in item["why_this_was_suggested"]
    assert "does not show that workload caused" in item["why_this_was_suggested"]
    assert "Week 03" in item["supporting_weeks"]
    assert "Week 04" in item["supporting_weeks"]


def test_stable_balanced_pattern_is_not_a_50_percent_rule():
    result = generate_longitudinal_recommendations(
        make_profile(
            shares=[35, 35, 35, 35, 35, 35],
            states=["Insufficient Evidence"] * 3
            + ["Balanced and Consistent"] * 3,
        )
    )

    assert "stable_balanced_study_behaviour" in categories(result)
    item = next(
        item for item in result["recommendations"]
        if item["category"] == "stable_balanced_study_behaviour"
    )
    assert "not an ideal target" in " ".join(item["limitations"])
    assert "50%" not in item["why_this_was_suggested"]


def test_changing_behaviour_recommendation_uses_recorded_substantial_event():
    result = generate_longitudinal_recommendations(
        make_profile(
            prompts=[2, 2, 2, 8, 14, 14],
            states=["Insufficient Evidence"] * 3
            + ["Study Behaviour Changing"] * 3,
            substantial_changes={
                (4, "prompt_frequency"),
                (5, "prompt_frequency"),
            },
        )
    )

    assert "changing_study_behaviour" in categories(result)
    item = next(
        item for item in result["recommendations"]
        if item["category"] == "changing_study_behaviour"
    )
    assert "Week 03" in item["supporting_weeks"]
    assert "Week 04" in item["supporting_weeks"]
    assert item["evidence_level"] == "Moderate Evidence"


@pytest.mark.parametrize(
    ("weeks", "expected_status"),
    [
        ([1], "insufficient_evidence"),
        ([1, 2], "insufficient_evidence"),
        ([1, 2, 3], "insufficient_evidence"),
    ],
)
def test_one_two_or_three_observations_return_no_personalized_recommendation(
    weeks,
    expected_status,
):
    result = generate_longitudinal_recommendations(
        make_profile(
            weeks=weeks,
            shares=[20 + week for week in weeks],
            states=["Insufficient Evidence"] * len(weeks),
        )
    )

    assert result["status"] == expected_status
    assert result["recommendations"] == []
    assert result["message"] == (
        "Not enough evidence for a personalised recommendation yet."
    )
    assert result["student_ui_exposure"] is False


def test_four_observed_weeks_can_support_a_trend_without_fabricating_weeks():
    result = generate_longitudinal_recommendations(
        make_profile(
            weeks=[1, 2, 3, 4],
            shares=[20, 30, 35, 45],
            states=[
                "Insufficient Evidence",
                "Insufficient Evidence",
                "AI-Assisted Study Increasing",
                "AI-Assisted Study Increasing",
            ],
        )
    )

    assert result["status"] == "available"
    item = result["recommendations"][0]
    assert item["evidence_level"] == "Moderate Evidence"
    assert "Week 05" not in item["supporting_weeks"]
    assert "Week 06" not in item["supporting_weeks"]
    assert any(
        "trajectory incomplete" in text.casefold()
        for text in item["limitations"]
    )


def test_single_latest_week_spike_does_not_trigger_longitudinal_recommendation():
    ai_spike = generate_longitudinal_recommendations(
        make_profile(
            shares=[20, 20, 20, 20, 20, 45],
            states=["Insufficient Evidence"] * 5
            + ["AI-Assisted Study Increasing"],
        )
    )
    prompt_spike = generate_longitudinal_recommendations(
        make_profile(
            prompts=[2, 2, 2, 2, 2, 20],
            states=["Insufficient Evidence"] * 5
            + ["Study Behaviour Changing"],
            substantial_changes={(6, "prompt_frequency")},
        )
    )

    assert ai_spike["recommendations"] == []
    assert prompt_spike["recommendations"] == []


def test_incomplete_week_two_trajectory_remains_incomplete_and_uncopied():
    result = generate_longitudinal_recommendations(
        make_profile(
            weeks=[1, 3, 4, 5, 6],
            shares=[20, 30, 35, 40, 45],
            states=[
                "Insufficient Evidence",
                "AI-Assisted Study Increasing",
                "AI-Assisted Study Increasing",
                "AI-Assisted Study Increasing",
                "AI-Assisted Study Increasing",
            ],
        )
    )
    serialized = json.dumps(result)

    assert result["trajectory_status"] == "incomplete"
    assert result["missing_weeks"] == ["Week 02"]
    assert "Week 02" not in result["recommendations"][0]["supporting_weeks"]
    assert '"study_week": 2' not in serialized
    assert "Week 02 remains unobserved" in " ".join(
        result["recommendations"][0]["limitations"]
    )


def test_no_pattern_is_inferred_from_ml_cluster_alone_and_ids_are_not_returned():
    profile = make_profile(
        weeks=[1],
        shares=[80],
        states=["Insufficient Evidence"],
    )
    profile.update(
        {
            "cluster": 1,
            "participant_reference": "PRIVATE-CODE",
            "email": "private@example.test",
            "raw_prompt_text": "private prompt",
        }
    )

    result = generate_longitudinal_recommendations(profile)
    serialized = json.dumps(result)

    assert result["recommendations"] == []
    assert result["ml_clusters_used"] is False
    assert "PRIVATE-CODE" not in serialized
    assert "private@example.test" not in serialized
    assert "private prompt" not in serialized


def test_recommendations_are_ranked_capped_and_non_diagnostic():
    states = [
        "Balanced and Consistent",
        "Balanced and Consistent",
        "Workload-Associated Change",
        "Study Behaviour Changing",
        "Study Behaviour Changing",
        "Inconsistent Study Behaviour",
    ]
    result = generate_longitudinal_recommendations(
        make_profile(
            shares=[20, 65, 25, 70, 30, 75],
            total_hours=[4, 10, 3, 16, 2, 12],
            prompts=[1, 2, 3, 7, 9, 12],
            workloads=["Low", "Low", "Moderate", "High", "High", "High"],
            productivity=[
                "Neutral", "Neutral", "Neutral", "Somewhat productive",
                "Somewhat productive", "Somewhat productive",
            ],
            states=states,
            substantial_changes={
                (4, "prompt_frequency"),
                (4, "total_study_hours"),
                (5, "total_study_hours"),
            },
        )
    )

    assert len(result["recommendations"]) <= 3
    assert result["recommendation_limit"] == 3
    assert result["ranking_basis"]
    evidence_rank = {
        "Stronger Evidence": 3,
        "Moderate Evidence": 2,
        "Limited Evidence": 1,
        "Insufficient Evidence": 0,
    }
    ranks = [
        evidence_rank[item["evidence_level"]]
        for item in result["recommendations"]
    ]
    assert ranks == sorted(ranks, reverse=True)
    serialized = json.dumps(result).casefold()
    assert not any(
        term in serialized
        for term in (
            "good student",
            "bad student",
            "correct student",
            "incorrect student",
            "successful student",
            "unsuccessful student",
            "diagnose a student",
        )
    )
    assert "not a diagnosis" in serialized
    assert result["instructor_access"] is False


def test_manifest_documents_each_deterministic_rule_without_ml_or_outcome_rules():
    manifest = recommendation_rule_manifest()
    ids = {item["recommendation_id"] for item in manifest}

    assert len(manifest) == 7
    assert "increasing-ai-assisted-study" in ids
    assert "workload-associated-change" in ids
    assert all(item["trigger_condition"] for item in manifest)
    assert all(item["required_evidence"] for item in manifest)
    assert all("cluster" not in json.dumps(item).casefold() for item in manifest)
    assert all("grade" not in json.dumps(item).casefold() for item in manifest)


def test_feedback_is_persisted_separately_without_identifiers_or_free_text(tmp_path):
    database = tmp_path / "recommendation-feedback.sqlite"
    recommendation = {
        "recommendation_id": "increasing-ai-assisted-study",
        "next_week_goal_options": [
            {
                "goal_id": "independent_first",
                "text": GOAL_LIBRARY["independent_first"],
            }
        ],
    }
    store = RecommendationFeedbackStore(database)
    record = store.save(
        recommendation,
        "Somewhat helpful",
        "independent_first",
    )

    reopened = RecommendationFeedbackStore(database)
    assert reopened.get(record["feedback_id"]) == record
    with sqlite3.connect(database) as connection:
        columns = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(recommendation_feedback)"
            )
        }
        table_names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert columns == {
        "feedback_id",
        "recommendation_id",
        "helpfulness",
        "goal_id",
        "goal_text",
        "created_at",
    }
    assert table_names == {"recommendation_feedback"}
    assert "participant_reference" not in columns
    assert "feedback_text" not in columns


def test_feedback_goal_is_optional_but_must_be_one_offered_option(tmp_path):
    store = RecommendationFeedbackStore(tmp_path / "feedback.sqlite")
    recommendation = {
        "recommendation_id": "stable-study-balance",
        "next_week_goal_options": [
            {
                "goal_id": "weekly_reflection",
                "text": GOAL_LIBRARY["weekly_reflection"],
            }
        ],
    }

    saved = store.save(recommendation, "Helpful")
    assert saved["goal_id"] is None
    assert saved["goal_text"] is None
    with pytest.raises(ValueError, match="not offered"):
        store.save(recommendation, "Helpful", "unlisted_goal")
    with pytest.raises(ValueError, match="Helpfulness"):
        store.save(recommendation, "Excellent")
    with pytest.raises(TypeError, match="at most one goal"):
        store.save(recommendation, "Helpful", ["weekly_reflection"])


def test_feedback_rejects_unregistered_recommendations_and_modified_goal_text(
    tmp_path,
):
    store = RecommendationFeedbackStore(tmp_path / "feedback.sqlite")

    with pytest.raises(ValueError, match="valid identifier"):
        store.save(
            {
                "recommendation_id": "unregistered-free-text",
                "next_week_goal_options": [],
            },
            "Helpful",
        )
    with pytest.raises(ValueError, match="not offered"):
        store.save(
            {
                "recommendation_id": "stable-study-balance",
                "next_week_goal_options": [
                    {
                        "goal_id": "weekly_reflection",
                        "text": "Arbitrary text must not be stored.",
                    }
                ],
            },
            "Helpful",
            "weekly_reflection",
        )


def test_feedback_storage_does_not_accept_free_text_or_nonpersistent_database(tmp_path):
    with pytest.raises(ValueError, match="persistent"):
        RecommendationFeedbackStore(":memory:")
    store = RecommendationFeedbackStore(tmp_path / "feedback.sqlite")

    with pytest.raises(TypeError):
        store.save(
            {
                "recommendation_id": "weekly-reflection",
                "next_week_goal_options": [],
            },
            "Helpful",
            feedback_text="free text is not approved",
        )


def test_feedback_aggregate_privacy_suppresses_every_group_when_any_is_small():
    result = privacy_protect_feedback_group_counts(
        {"Helpful": 20, "Not helpful": 4}
    )

    assert result["status"] == "suppressed"
    assert result["groups"] == []
    assert result["minimum_group_size"] == 5


def test_feedback_aggregate_privacy_allows_only_groups_at_least_five():
    result = privacy_protect_feedback_group_counts(
        {"Helpful": 5, "Not helpful": 10}
    )

    assert result["status"] == "available"
    assert [item["unique_participants"] for item in result["groups"]] == [5, 10]
    assert all(item["unique_participants"] >= 5 for item in result["groups"])
