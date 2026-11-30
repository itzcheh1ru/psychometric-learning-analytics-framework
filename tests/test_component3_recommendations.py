import pytest

from app.services.longitudinal.recommendations import generate_recommendations
from app.services.longitudinal.recommendations.recommendation_rules import (
    RECOMMENDATION_RULES,
)
from app.services.longitudinal.user.user_analysis import analyze_user_records


def weekly_checkin(
    week,
    ai_hours=4,
    independent_hours=6,
    prompt_count=5,
    workload="Moderate",
    prompt_detail=4,
):
    return {
        "participant_reference": "learner-01",
        "study_week": f"Week {week}",
        "ai_study_hours": ai_hours,
        "independent_study_hours": independent_hours,
        "ai_sessions": 2,
        "learning_activity": "Concept learning",
        "workload_pressure": workload,
        "study_methods": ["Reading textbooks/notes"],
        "perceived_productivity": "Somewhat productive",
        "prompt_count": prompt_count,
        "prompt_purpose": "Concept explanation",
        "prompt_detail": prompt_detail,
    }


def profile(*records):
    return analyze_user_records(records)


def rule(rule_id):
    return next(candidate for candidate in RECOMMENDATION_RULES if candidate.rule_id == rule_id)


@pytest.mark.parametrize(
    ("rule_id", "positive", "negative"),
    [
        (
            "high-workload-ai-increase",
            profile(
                weekly_checkin(1, 2, 8),
                weekly_checkin(2, 4, 6, workload="High"),
            ),
            profile(
                weekly_checkin(1, 2, 8),
                weekly_checkin(2, 4, 6, workload="Moderate"),
            ),
        ),
        (
            "increasing-ai-share",
            profile(
                weekly_checkin(1, 2, 8),
                weekly_checkin(2, 4, 6),
            ),
            profile(
                weekly_checkin(1, 2, 8),
                weekly_checkin(2, 2.4, 7.6),
            ),
        ),
        (
            "increasing-independent-study",
            profile(
                weekly_checkin(1, 6, 4),
                weekly_checkin(2, 4, 6),
            ),
            profile(
                weekly_checkin(1, 6, 4),
                weekly_checkin(2, 5.5, 4.5),
            ),
        ),
        (
            "high-prompt-frequency",
            profile(
                weekly_checkin(1, prompt_count=4),
                weekly_checkin(2, prompt_count=5),
                weekly_checkin(3, prompt_count=8),
                weekly_checkin(4, prompt_count=12),
            ),
            profile(
                weekly_checkin(1, prompt_count=4),
                weekly_checkin(2, prompt_count=5),
                weekly_checkin(3, prompt_count=8),
                weekly_checkin(4, prompt_count=6),
            ),
        ),
        (
            "very-low-prompt-detail",
            profile(weekly_checkin(1, prompt_detail=2)),
            profile(weekly_checkin(1, prompt_detail=3)),
        ),
        (
            "stable-balanced-study",
            profile(
                weekly_checkin(1, 4, 6),
                weekly_checkin(2, 4.1, 5.9),
            ),
            profile(
                weekly_checkin(1, 4, 6),
                weekly_checkin(2, 7, 3),
            ),
        ),
        (
            "insufficient-evidence",
            profile(weekly_checkin(1)),
            profile(
                weekly_checkin(1, 2, 8),
                weekly_checkin(2, 3, 7),
            ),
        ),
    ],
)
def test_each_recommendation_rule_has_a_positive_and_negative_case(
    rule_id,
    positive,
    negative,
):
    candidate = rule(rule_id)

    assert candidate.evaluate(positive) is not None
    assert candidate.evaluate(negative) is None


def test_workload_ai_increase_uses_specific_rule_without_duplicate_generic_advice():
    result = generate_recommendations(
        profile(
            weekly_checkin(1, 2, 8),
            weekly_checkin(2, 4, 6, workload="High"),
        )
    )

    categories = [item["category"] for item in result]
    assert "high_workload_with_increased_ai_use" in categories
    assert "increasing_ai_assisted_study" not in categories


def test_recommendations_include_required_explanation_and_citation_contract():
    recommendations = generate_recommendations(
        profile(
            weekly_checkin(1, 2, 8),
            weekly_checkin(2, 4, 6, workload="High", prompt_detail=1),
        )
    )

    assert recommendations
    assert len(recommendations) <= 3
    for recommendation in recommendations:
        assert recommendation["recommendation_id"]
        assert recommendation["trigger_condition"]
        assert recommendation["recommendation_text"]
        assert recommendation["reason"]
        assert recommendation["supporting_evidence"]
        assert recommendation["source_id"]
        assert recommendation["source"]["citation"]
        assert recommendation["source"]["url"].startswith("https://doi.org/")
        assert recommendation["priority"] in {"high", "medium", "low"}
        assert recommendation["applicable_user_pattern"]
        assert recommendation["basis"].startswith("Evidence-informed")


def test_recommendation_priorities_are_sorted_and_not_personality_labels():
    recommendations = generate_recommendations(
        profile(
            weekly_checkin(1, 2, 8, prompt_detail=4),
            weekly_checkin(2, 4, 6, workload="High", prompt_detail=1),
        )
    )

    priority_order = {"high": 0, "medium": 1, "low": 2}
    priorities = [priority_order[item["priority"]] for item in recommendations]
    assert priorities == sorted(priorities)
    assert all(
        "personality" not in item["applicable_user_pattern"].lower()
        for item in recommendations
    )


def test_student_dashboard_separates_recommendation_follow_up_from_model_metrics(client):
    response = client.get("/component3/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert 'id="recommendationUsefulnessSummary"' in html
    assert 'id="recommendationBehaviorSummary"' in html
    assert "Student-reported recommendation usefulness" in html
    assert "Observed behavioural change" in html
    assert "Research model prediction performance" in html
    assert "do not show that the recommendation caused them" in html
    assert "do not establish whether a recommendation was followed or adopted" in html
