import json

import pytest

from app.services.longitudinal.recommendations import (
    RecommendationFeedbackStore,
    generate_student_recommendations,
    student_recommendation_knowledge_base,
)


def student_profile(
    weeks=(1,),
    *,
    ai_shares=None,
    workloads=None,
    productivity=None,
    prompt_counts=None,
    prompt_details=None,
    prompt_purposes=None,
    activities=None,
    study_methods=None,
    states=None,
):
    weeks = list(weeks)
    count = len(weeks)

    def values_or(default, values):
        return [default] * count if values is None else list(values)

    ai_shares = values_or(60.0, ai_shares)
    workloads = values_or("Moderate", workloads)
    productivity = values_or("Somewhat productive", productivity)
    prompt_counts = values_or(4, prompt_counts)
    prompt_details = values_or(4, prompt_details)
    prompt_purposes = values_or("Assignment support", prompt_purposes)
    activities = values_or("Assignment work", activities)
    study_methods = values_or(["Reading textbooks/notes"], study_methods)
    states = values_or("Insufficient Evidence", states)

    observed = {}
    for index, week in enumerate(weeks):
        total_hours = 8.0
        if ai_shares[index] is None:
            ai_hours = None
            independent_hours = None
            total_hours = None
            ai_share = None
            independent_share = None
        else:
            ai_hours = total_hours * float(ai_shares[index]) / 100
            independent_hours = total_hours - ai_hours
            ai_share = float(ai_shares[index])
            independent_share = 100.0 - ai_share
        observed[week] = {
            "study_week": week,
            "week_label": f"Week {week:02d}",
            "observed": True,
            "pattern_state": states[index],
            "values": {
                "ai_study_hours": ai_hours,
                "independent_study_hours": independent_hours,
                "total_study_hours": total_hours,
                "ai_study_share": ai_share,
                "independent_study_share": independent_share,
                "ai_sessions": 3,
                "prompt_frequency": prompt_counts[index],
                "prompt_purpose": prompt_purposes[index],
                "prompt_detail": prompt_details[index],
                "learning_activity": activities[index],
                "study_methods": study_methods[index],
                "workload_pressure": workloads[index],
                "perceived_productivity": productivity[index],
                "follow_up_prompt_behaviour": None,
            },
        }
    return {
        "chronological_weeks": [
            observed.get(
                week,
                {
                    "study_week": week,
                    "week_label": f"Week {week:02d}",
                    "observed": False,
                    "values": None,
                    "pattern_state": None,
                },
            )
            for week in range(1, 7)
        ],
        "observed_weeks": weeks,
        "missing_weeks": sorted(set(range(1, 7)) - set(weeks)),
        "trajectory_status": (
            "complete" if weeks == list(range(1, 7)) else "incomplete"
        ),
    }


def by_id(result, recommendation_id):
    return next(
        (
            item
            for item in result["recommendations"]
            if item["recommendation_id"] == recommendation_id
        ),
        None,
    )


def test_week_one_ai_share_alone_does_not_trigger_corrective_guidance():
    result = generate_student_recommendations(
        student_profile(ai_shares=[80])
    )

    recommendation = by_id(
        result,
        "use-ai-for-feedback-not-substitution",
    )
    assert recommendation is not None
    assert result["recommendation_profile"]["title"] == (
        "Your Week 01 Study Profile"
    )
    assert "more AI-assisted" in result["recommendation_profile"]["main_observation"]
    assert recommendation["evidence_level"] == "Baseline Evidence"
    assert recommendation["supporting_weeks"] == ["Week 01"]
    assert by_id(result, "independent-first-practice") is None
    assert all(
        item["week"] == "Week 01"
        for item in recommendation["supporting_evidence"]
    )


def test_independent_first_suggestion_requires_a_second_observed_indicator():
    result = generate_student_recommendations(
        student_profile(ai_shares=[80], prompt_details=[2])
    )
    recommendation = by_id(result, "independent-first-practice")

    assert recommendation is not None
    assert recommendation["supporting_indicators"] == [
        "AI Study Share",
        "Independent Study Share",
        "Self-reported prompt-detail rating",
    ]
    assert {item["indicator"] for item in recommendation["supporting_evidence"]} == {
        "AI Study Share",
        "Independent Study Share",
        "Self-reported prompt-detail rating",
    }
    assert "do not show that one caused the other" in (
        recommendation["why_this_was_suggested"]
    )


def test_week_one_balanced_and_independent_profiles_get_noncorrective_guidance():
    balanced = generate_student_recommendations(
        student_profile(ai_shares=[50])
    )
    independent = generate_student_recommendations(
        student_profile(ai_shares=[25])
    )

    assert by_id(balanced, "task-fit-balanced-study") is not None
    independent_item = by_id(independent, "maintain-independent-strength")
    assert independent_item is not None
    assert "does not mean you need to increase AI use" in (
        independent_item["why_this_was_suggested"]
    )
    assert all(
        item["recommendation_id"] != "independent-first-practice"
        for item in independent["recommendations"]
    )


@pytest.mark.parametrize(
    ("profile_fields", "recommendation_id"),
    [
        ({"workloads": ["High"]}, "plan-high-workload-week"),
        (
            {"productivity": ["Somewhat unproductive"]},
            "reflect-on-perceived-productivity",
        ),
    ],
)
def test_week_one_workload_and_perceived_productivity_are_usable_evidence(
    profile_fields,
    recommendation_id,
):
    result = generate_student_recommendations(
        student_profile(**profile_fields)
    )
    recommendation = by_id(result, recommendation_id)

    assert recommendation is not None
    assert recommendation["supporting_weeks"] == ["Week 01"]
    assert recommendation["supporting_evidence"]


def test_missing_optional_fields_are_reported_and_do_not_trigger_candidates():
    profile = student_profile(
        ai_shares=[None],
        workloads=[None],
        productivity=[None],
        prompt_counts=[None],
        prompt_details=[None],
        prompt_purposes=[None],
        activities=[None],
        study_methods=[None],
    )
    result = generate_student_recommendations(profile)

    assert result["status"] == "insufficient_evidence"
    assert result["recommendations"] == []
    assert "Verification behaviour (not measured by this questionnaire)" in (
        result["recommendation_profile"]["unavailable_indicators"]
    )
    assert result["recommendation_profile"]["evidence_level"] == (
        "Baseline Evidence"
    )


def test_week_two_profile_updates_from_adjacent_observation_and_retires_changed_advice():
    week_one = generate_student_recommendations(
        student_profile(weeks=[1], ai_shares=[75], prompt_details=[2])
    )
    week_two = generate_student_recommendations(
        student_profile(
            weeks=[1, 2],
            ai_shares=[75, 25],
            prompt_details=[2, 4],
        )
    )

    retired = week_two["recommendation_memory"]["independent-first-practice"]
    assert by_id(week_one, "independent-first-practice") is not None
    assert retired["first_supported_week"] == "Week 01"
    assert retired["status"] == "retired"
    assert retired["supporting_behaviour_changed"] is True
    assert week_two["recommendation_profile"]["title"] == (
        "Current Study Profile · Week 02"
    )
    assert "decreased" in week_two["recommendation_profile"]["main_observation"]


def test_repeated_ai_share_changes_rank_with_real_weekly_values():
    result = generate_student_recommendations(
        student_profile(weeks=[1, 2, 3], ai_shares=[20, 30, 40])
    )
    recommendation = by_id(result, "review-repeated-ai-share-change")

    assert recommendation is not None
    assert recommendation["supporting_weeks"] == [
        "Week 01",
        "Week 02",
        "Week 03",
    ]
    assert [
        item["value"]
        for item in recommendation["supporting_evidence"]
        if item["indicator"] == "AI Study Share"
    ] == ["20.0%", "30.0%", "40.0%"]
    assert all(
        "Week 04" not in item["supporting_weeks"]
        for item in result["recommendations"]
    )


def test_missing_intermediate_week_is_not_bridged_as_repeated_change():
    result = generate_student_recommendations(
        student_profile(weeks=[1, 3, 4], ai_shares=[20, 30, 40])
    )

    assert by_id(result, "review-repeated-ai-share-change") is None
    independent = by_id(result, "maintain-independent-strength")
    assert independent is not None
    assert independent["supporting_weeks"] == ["Week 04"]
    assert "Week 02" not in independent["supporting_weeks"]


def test_six_week_profile_caps_and_diversifies_evidence_without_future_weeks():
    result = generate_student_recommendations(
        student_profile(
            weeks=[1, 2, 3, 4, 5, 6],
            ai_shares=[20, 30, 40, 50, 60, 70],
            workloads=["Low", "Low", "Moderate", "Moderate", "High", "High"],
            productivity=[
                "Somewhat productive",
                "Somewhat productive",
                "Neutral",
                "Neutral",
                "Somewhat unproductive",
                "Somewhat unproductive",
            ],
        )
    )

    assert 1 <= len(result["recommendations"]) <= 3
    assert len(
        {item["focus_dimension"] for item in result["recommendations"]}
    ) == len(result["recommendations"])
    assert result["recommendation_profile"]["current_week"] == "Week 06"
    assert all(
        week.startswith("Week 0") and week != "Week 07"
        for item in result["recommendations"]
        for week in item["supporting_weeks"]
    )
    assert all(item["supporting_evidence"] for item in result["recommendations"])


def test_recommendation_selection_is_personalized_ranked_and_limited_to_three():
    high_ai = generate_student_recommendations(
        student_profile(ai_shares=[85], workloads=["High"])
    )
    independent = generate_student_recommendations(
        student_profile(ai_shares=[20], workloads=["Low"])
    )

    high_ids = [item["recommendation_id"] for item in high_ai["recommendations"]]
    independent_ids = [
        item["recommendation_id"] for item in independent["recommendations"]
    ]
    assert len(high_ids) <= 3
    assert len(independent_ids) <= 3
    assert "independent-first-practice" not in high_ids
    assert "use-ai-for-feedback-not-substitution" in high_ids
    assert "maintain-independent-strength" in independent_ids
    assert high_ids != independent_ids
    assert high_ai["ranking_methodology"]["formula"]


def test_verification_is_never_inferred_and_recommendations_are_noncausal():
    result = generate_student_recommendations(
        student_profile(ai_shares=[85], prompt_purposes=["Concept explanation"])
    )
    serialized = json.dumps(result).casefold()

    assert "verification behaviour (not measured" in serialized
    assert "weak verification" not in serialized
    assert "caused improvement" not in serialized
    assert result["ml_clusters_used"] is False


def test_research_identifiers_and_clusters_do_not_enter_recommendation_output():
    profile = student_profile(ai_shares=[80])
    profile.update(
        {
            "participant_reference": "PRIVATE-CODE",
            "cluster": 0,
            "email": "student@example.test",
        }
    )

    serialized = json.dumps(generate_student_recommendations(profile))
    assert "PRIVATE-CODE" not in serialized
    assert "student@example.test" not in serialized
    assert "cluster 0" not in serialized.casefold()


def test_knowledge_base_is_inspectable_and_feedback_accepts_student_rule(tmp_path):
    knowledge_base = student_recommendation_knowledge_base()
    recommendation = by_id(
        generate_student_recommendations(
            student_profile(ai_shares=[80], prompt_details=[2])
        ),
        "independent-first-practice",
    )

    assert len(knowledge_base) == 9
    assert all(
        item["raw_variables"]
        and item["supporting_indicators"]
        and item["evidence_requirements"]
        and item["contraindications"]
        and item["explanation_template"]
        for item in knowledge_base
    )
    store = RecommendationFeedbackStore(tmp_path / "feedback.sqlite")
    result = store.save(recommendation, "Somewhat helpful", "independent_first")
    assert result["recommendation_id"] == "independent-first-practice"
