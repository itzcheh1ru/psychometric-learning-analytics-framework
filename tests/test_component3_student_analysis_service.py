import json

import pytest

from app.services.longitudinal.user import (
    UserRecordValidationError,
    analyze_student_longitudinal_records,
)


def weekly_record(
    week,
    ai_hours=2,
    independent_hours=6,
    *,
    participant="learner-01",
    prompts=4,
):
    return {
        "participant_reference": participant,
        "study_week": f"Week {week}",
        "ai_study_hours": ai_hours,
        "independent_study_hours": independent_hours,
        "ai_sessions": 3,
        "learning_activity": "Concept learning",
        "workload_pressure": "Moderate",
        "study_methods": ["Reading textbooks/notes"],
        "perceived_productivity": "Somewhat productive",
        "prompt_count": prompts,
        "prompt_purpose": "Concept explanation",
        "other_prompt_purposes": ["Summarisation"],
        "prompt_detail": 4,
        "follow_up_prompt_behaviour": "Sometimes",
    }


def six_week_records():
    return [
        weekly_record(
            week,
            ai_hours=week + 1,
            independent_hours=8 - week / 2,
            prompts=week + 3,
        )
        for week in range(1, 7)
    ]


def test_complete_six_week_profile_has_ordered_coverage_and_longitudinal_summary():
    result = analyze_student_longitudinal_records(six_week_records())

    assert result["data_coverage"]["available_weeks"] == [
        f"Week {week:02d}" for week in range(1, 7)
    ]
    assert result["data_coverage"]["number_of_observations"] == 6
    assert result["data_coverage"]["trajectory_complete"] is True
    assert result["data_coverage"]["missing_weeks"] == []
    assert len(result["timeline"]) == 6
    assert [week["study_week"] for week in result["timeline"]] == list(
        range(1, 7)
    )
    ai_share = result["study_summary"]["ai_assisted_study"]
    assert ai_share["first_observed"]["week"] == "Week 01"
    assert ai_share["latest_observed"]["week"] == "Week 06"
    assert ai_share["trend"]["status"] == "calculated"


@pytest.mark.parametrize(
    ("weeks", "missing_week"),
    [
        ((1, 3, 4, 5, 6), "Week 02"),
        ((1, 2, 4, 5, 6), "Week 03"),
    ],
)
def test_missing_intermediate_week_is_preserved_and_not_bridged(
    weeks,
    missing_week,
):
    records = [weekly_record(week) for week in weeks]
    result = analyze_student_longitudinal_records(records)

    assert result["data_coverage"]["trajectory_complete"] is False
    assert result["data_coverage"]["missing_weeks"] == [missing_week]
    missing_index = int(missing_week[-2:]) - 1
    assert result["timeline"][missing_index]["observed"] is False
    assert result["timeline"][missing_index]["values"] is None
    assert all(
        int(transition["to_week"][-2:])
        - int(transition["from_week"][-2:])
        == 1
        for transition in result["observed_pattern"]["transitions"]
    )


def test_zero_study_week_keeps_shares_undefined():
    records = [weekly_record(1, ai_hours=0, independent_hours=0)]

    result = analyze_student_longitudinal_records(records)

    assert result["timeline"][0]["values"]["ai_study_share"] is None
    assert result["timeline"][0]["values"]["independent_study_share"] is None
    assert result["data_coverage"]["zero_study_weeks"] == ["Week 01"]


def test_single_week_returns_baseline_recommendations_without_claiming_a_trend():
    result = analyze_student_longitudinal_records([weekly_record(1)])

    assert result["observed_pattern"]["current_pattern"] == "Insufficient Evidence"
    assert result["why_this_pattern"]["evidence_level"] == "Insufficient Evidence"
    assert result["recommendations"]
    assert result["recommendation_status"] == "available"
    assert result["recommendation_profile"]["title"] == (
        "Your Week 01 Study Profile"
    )
    assert all(
        recommendation["evidence_level"] == "Baseline Evidence"
        and recommendation["supporting_weeks"] == ["Week 01"]
        for recommendation in result["recommendations"]
    )


@pytest.mark.parametrize("week_count", range(7))
def test_endpoint_handles_zero_through_six_observed_weeks_without_invention(
    client,
    week_count,
):
    records = [weekly_record(week) for week in range(1, week_count + 1)]

    response = client.post(
        "/api/component3/student/analyze",
        json={"records": records},
    )

    assert response.status_code == 200
    result = response.get_json()["student_analysis"]
    assert result["data_coverage"]["number_of_observations"] == week_count
    assert result["data_coverage"]["available_weeks"] == [
        f"Week {week:02d}" for week in range(1, week_count + 1)
    ]
    assert result["data_coverage"]["missing_weeks"] == [
        f"Week {week:02d}" for week in range(week_count + 1, 7)
    ]
    assert [week["observed"] for week in result["timeline"]] == [
        week <= week_count for week in range(1, 7)
    ]
    if week_count == 0:
        assert result["recommendations"] == []
    else:
        assert 0 < len(result["recommendations"]) <= 3
        assert result["recommendation_profile"]["current_week"] == (
            f"Week {week_count:02d}"
        )
        assert all(
            set(item["supporting_weeks"]).issubset(
                result["data_coverage"]["available_weeks"]
            )
            for item in result["recommendations"]
        )
    if week_count < 2:
        assert result["observed_pattern"]["current_pattern"] == (
            "Insufficient Evidence"
        )


def test_optional_missing_responses_are_not_replaced():
    record = weekly_record(1)
    for field in (
        "workload_pressure",
        "study_methods",
        "perceived_productivity",
        "prompt_detail",
        "follow_up_prompt_behaviour",
    ):
        record.pop(field)

    result = analyze_student_longitudinal_records([record])

    assert result["study_summary"]["workload"] is not None
    assert result["study_summary"]["workload"]["valid_observation_count"] == 0
    assert result["data_coverage"]["missing_values_by_indicator"][
        "workload_pressure"
    ]["missing_or_undefined_count"] == 1


def test_student_response_contains_no_identifiers_or_exploratory_clusters():
    result = analyze_student_longitudinal_records(six_week_records())
    serialized = json.dumps(result)

    assert "learner-01" not in serialized
    assert "participant_reference" not in serialized
    assert "email" not in serialized.lower()
    assert "raw_id" not in serialized.lower()
    assert "timestamp" not in serialized.lower()
    assert "cluster 0" not in serialized.lower()
    assert "cluster 1" not in serialized.lower()
    assert "cluster_assignment" not in serialized.lower()
    assert result["ml_clusters_used"] is False


def test_service_rejects_mixed_participants_and_unapproved_identifier_fields():
    with pytest.raises(UserRecordValidationError, match="one participant"):
        analyze_student_longitudinal_records(
            [
                weekly_record(1, participant="learner-01"),
                weekly_record(2, participant="learner-02"),
            ]
        )

    record = weekly_record(1)
    record["email"] = "student@example.test"
    with pytest.raises(UserRecordValidationError, match="Unknown fields"):
        analyze_student_longitudinal_records([record])


def test_week_state_does_not_change_when_future_weeks_are_added():
    records = six_week_records()

    prefix = analyze_student_longitudinal_records(records[:3])
    full = analyze_student_longitudinal_records(records)

    assert [
        week["pattern_state"] for week in prefix["timeline"][:3]
    ] == [
        week["pattern_state"] for week in full["timeline"][:3]
    ]


def test_service_maps_recommendation_evidence_and_caps_output(monkeypatch):
    from app.services.longitudinal.user import student_analysis

    def fake_recommender(profile):
        assert profile["chronological_weeks"]
        return {
            "status": "available",
            "message": None,
            "additional_information_that_would_help": None,
            "recommendations": [
                {
                    "recommendation_id": f"rule-{index}",
                    "category": "increasing_ai_assisted_study",
                    "title": f"Suggestion {index}",
                    "focus_dimension": "study_balance",
                    "action": "Try a short independent-first study session.",
                    "why_this_was_suggested": (
                        "AI Study Share increased in the observed weeks."
                    ),
                    "supporting_indicators": ["AI Study Share"],
                    "supporting_evidence": [
                        {
                            "indicator": "AI Study Share",
                            "week": "Week 02",
                            "value": "44.4%",
                        }
                    ],
                    "supporting_weeks": ["Week 02", "Week 04"],
                    "evidence_level": "Moderate Evidence",
                    "evidence_basis": ["reported weekly values"],
                    "limitations": ["The observations are self-reported."],
                    "next_week_goal_options": [],
                    "priority": "Medium",
                    "expected_purpose": "Support a study approach.",
                    "first_supported_week": "Week 02",
                    "last_supported_week": "Week 04",
                    "remains_relevant": True,
                    "status": "currently_relevant",
                    "supporting_behaviour_changed": False,
                }
                for index in range(1, 5)
            ],
        }

    monkeypatch.setattr(
        student_analysis,
        "generate_student_recommendations",
        fake_recommender,
    )

    result = analyze_student_longitudinal_records(six_week_records())

    assert len(result["recommendations"]) == 3
    first = result["recommendations"][0]
    assert first["recommendation"] == (
        "Try a short independent-first study session."
    )
    assert "increased" in first["why"]
    assert first["supporting_indicators"] == ["AI Study Share"]
    assert first["supporting_evidence"] == [
        {
            "indicator": "AI Study Share",
            "week": "Week 02",
            "value": "44.4%",
        }
    ]
    assert first["supporting_weeks"] == ["Week 02", "Week 04"]
    assert first["evidence_level"] == "Moderate Evidence"


def test_service_maps_pattern_transitions_without_unapproved_fields(monkeypatch):
    from app.services.longitudinal.user import student_analysis

    original_analyzer = student_analysis.analyze_pattern_evolution

    def analyzer_with_transition(weekly):
        report = original_analyzer(weekly)
        report["participant_pattern_evolution"][0]["pattern_transitions"] = [
            {
                "transition_week": 4,
                "from_week": 3,
                "to_week": 4,
                "previous_pattern": "Insufficient Evidence",
                "current_pattern": "AI-Assisted Study Increasing",
                "indicators_responsible": "AI Study Share; Prompt Frequency",
                "magnitude_of_change": [
                    {
                        "indicator": "AI Study Share",
                        "absolute_change": 12,
                        "participant_reference": "must-not-escape",
                    }
                ],
                "evidence": {
                    "pattern": "AI-Assisted Study Increasing",
                    "evidence_level": "Moderate Evidence",
                    "weeks_used": [3, 4],
                    "supporting_indicators": ["AI Study Share"],
                    "observed_series": [{"indicator": "AI Study Share"}],
                    "changes": [],
                    "explanation": "AI-assisted study increased.",
                    "limitations": ["Self-reported observations."],
                    "participant_reference": "must-not-escape",
                },
                "transition_interpretation": (
                    "Pattern state changed between Week 03 and Week 04."
                ),
                "participant_reference": "must-not-escape",
            }
        ]
        return report

    monkeypatch.setattr(
        student_analysis,
        "analyze_pattern_evolution",
        analyzer_with_transition,
    )

    result = analyze_student_longitudinal_records(six_week_records())
    transition = result["observed_pattern"]["transitions"][0]

    assert transition["from_week"] == "Week 03"
    assert transition["to_week"] == "Week 04"
    assert transition["indicators_responsible"] == [
        "AI Study Share",
        "Prompt Frequency",
    ]
    assert transition["changes"][0] == {
        "indicator": "AI Study Share",
        "absolute_change": 12,
    }
    assert "participant_reference" not in json.dumps(transition)


def test_endpoint_returns_student_analysis_and_rejects_profile_lookup_fields(
    client,
):
    response = client.post(
        "/api/component3/student/analyze",
        json={"records": [weekly_record(1)]},
    )

    assert response.status_code == 200
    body = response.get_json()
    assert body["student_analysis"]["data_coverage"]["number_of_observations"] == 1
    assert body["student_analysis"]["ml_clusters_used"] is False
    assert "participant_reference" not in json.dumps(body)

    lookup_response = client.post(
        "/api/component3/student/analyze",
        json={
            "records": [weekly_record(1)],
            "participant_code": "another-student",
        },
    )
    assert lookup_response.status_code == 400
    assert "lookups are not supported" in lookup_response.get_json()["message"]


def test_two_week_browser_payload_with_multi_select_study_methods_returns_200(
    client,
):
    records = [
        {
            "participant_reference": "synthetic-multi-meth",
            "study_week": f"Week {week}",
            "ai_study_hours": ai_hours,
            "independent_study_hours": independent_hours,
            "ai_sessions": 3,
            "learning_activity": "Assignment work",
            "workload_pressure": "Moderate",
            "study_methods": [
                "Practice problems/past papers",
                "Reading textbooks/notes",
            ],
            "prompt_count": prompt_count,
            "prompt_purpose": "Assignment support",
            "prompt_detail": 4,
            "follow_up_prompt_behaviour": follow_up,
        }
        for week, ai_hours, independent_hours, prompt_count, follow_up in (
            (1, 2.5, 5, 8, "Sometimes"),
            (2, 4, 4, 11, "Often"),
        )
    ]

    response = client.post(
        "/api/component3/student/analyze",
        json={"records": records},
    )

    assert response.status_code == 200
    result = response.get_json()["student_analysis"]
    assert result["data_coverage"]["available_weeks"] == [
        "Week 01",
        "Week 02",
    ]
    assert result["data_coverage"]["number_of_observations"] == 2
    assert result["data_coverage"]["trajectory_complete"] is False
    assert result["observed_pattern"]["current_pattern"] == (
        "Insufficient Evidence"
    )
    assert len(result["recommendations"]) <= 3
    assert all(
        set(item["supporting_weeks"]).issubset({"Week 01", "Week 02"})
        for item in result["recommendations"]
    )
    assert [week["observed"] for week in result["timeline"]] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert result["timeline"][0]["values"]["study_methods"] == [
        "Practice problems/past papers",
        "Reading textbooks/notes",
    ]
