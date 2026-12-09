"""Separate, minimal persistence for optional recommendation feedback."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from typing import Any

from app.services.longitudinal.recommendations.longitudinal_recommendation_engine import (
    GOAL_LIBRARY,
    LONGITUDINAL_RECOMMENDATION_RULES,
)
from app.services.longitudinal.recommendations.student_recommendation_engine import (
    RECOMMENDATION_KNOWLEDGE_BASE,
)

MIN_GROUP_SIZE = 5
ALLOWED_HELPFULNESS = frozenset(
    {"Helpful", "Somewhat helpful", "Not helpful"}
)
ALLOWED_RECOMMENDATION_IDS = frozenset(
    {
        rule.recommendation_id
        for rule in LONGITUDINAL_RECOMMENDATION_RULES
    }
    | {
        recommendation.recommendation_id
        for recommendation in RECOMMENDATION_KNOWLEDGE_BASE
    }
)


class RecommendationFeedbackStore:
    """Persist feedback separately from research observations.

    The caller must provide a dedicated database path. No participant code,
    free-text comment, weekly observation, or model/cluster value is accepted.
    """

    def __init__(self, database_path: str | Path) -> None:
        path = Path(database_path)
        if not str(database_path).strip() or str(database_path) == ":memory:":
            raise ValueError("A persistent, dedicated feedback database path is required.")
        self.database_path = path
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.database_path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS recommendation_feedback (
                    feedback_id TEXT PRIMARY KEY,
                    recommendation_id TEXT NOT NULL,
                    helpfulness TEXT NOT NULL
                        CHECK (helpfulness IN (
                            'Helpful',
                            'Somewhat helpful',
                            'Not helpful'
                        )),
                    goal_id TEXT,
                    goal_text TEXT,
                    created_at TEXT NOT NULL,
                    CHECK (
                        (goal_id IS NULL AND goal_text IS NULL)
                        OR
                        (goal_id IS NOT NULL AND goal_text IS NOT NULL)
                    )
                )
                """
            )

    @staticmethod
    def _goal_option(
        recommendation: dict[str, Any],
        goal_id: str | None,
    ) -> tuple[str | None, str | None]:
        if goal_id is None:
            return None, None
        options = recommendation.get("next_week_goal_options", [])
        if not isinstance(options, list):
            raise ValueError("Recommendation goal options must be a list.")
        for option in options:
            if (
                isinstance(option, dict)
                and option.get("goal_id") == goal_id
                and goal_id in GOAL_LIBRARY
                and isinstance(option.get("text"), str)
                and option["text"] == GOAL_LIBRARY[goal_id]
                and option["text"].strip()
            ):
                return goal_id, option["text"]
        raise ValueError("The selected goal was not offered for this recommendation.")

    def save(
        self,
        recommendation: dict[str, Any],
        helpfulness: str,
        goal_id: str | None = None,
    ) -> dict[str, str | None]:
        if not isinstance(recommendation, dict):
            raise TypeError("One recommendation object is required.")
        recommendation_id = recommendation.get("recommendation_id")
        if (
            not isinstance(recommendation_id, str)
            or recommendation_id not in ALLOWED_RECOMMENDATION_IDS
        ):
            raise ValueError("The recommendation has no valid identifier.")
        if goal_id is not None and not isinstance(goal_id, str):
            raise TypeError("Select at most one goal using its string goal_id.")
        if (
            not isinstance(helpfulness, str)
            or helpfulness not in ALLOWED_HELPFULNESS
        ):
            raise ValueError("Helpfulness must be Helpful, Somewhat helpful, or Not helpful.")
        selected_goal_id, goal_text = self._goal_option(
            recommendation,
            goal_id,
        )
        record = {
            "feedback_id": str(uuid.uuid4()),
            "recommendation_id": recommendation_id,
            "helpfulness": helpfulness,
            "goal_id": selected_goal_id,
            "goal_text": goal_text,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO recommendation_feedback (
                    feedback_id,
                    recommendation_id,
                    helpfulness,
                    goal_id,
                    goal_text,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record["feedback_id"],
                    record["recommendation_id"],
                    record["helpfulness"],
                    record["goal_id"],
                    record["goal_text"],
                    record["created_at"],
                ),
            )
        return record

    def get(self, feedback_id: str) -> dict[str, str | None] | None:
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute(
                """
                SELECT feedback_id, recommendation_id, helpfulness,
                       goal_id, goal_text, created_at
                FROM recommendation_feedback
                WHERE feedback_id = ?
                """,
                (feedback_id,),
            ).fetchone()
        return dict(row) if row is not None else None


def privacy_protect_feedback_group_counts(
    unique_participant_counts: dict[str, int],
) -> dict[str, Any]:
    """Suppress all aggregate groups if any non-empty group is below five.

    Labels must be one of the defined helpfulness choices and counts must
    already represent distinct participants, not feedback events. This helper
    does not aggregate the feedback store or expose individual feedback
    records.
    """
    if not isinstance(unique_participant_counts, dict):
        raise TypeError("Group counts must be supplied as a dictionary.")
    counts = {}
    for group, count in unique_participant_counts.items():
        if (
            not isinstance(group, str)
            or group not in ALLOWED_HELPFULNESS
            or isinstance(count, bool)
            or not isinstance(count, Integral)
            or count < 0
        ):
            raise ValueError("Groups need labels and non-negative integer counts.")
        if count:
            counts[group] = int(count)
    if any(count < MIN_GROUP_SIZE for count in counts.values()):
        return {
            "status": "suppressed",
            "minimum_group_size": MIN_GROUP_SIZE,
            "groups": [],
        }
    return {
        "status": "available",
        "minimum_group_size": MIN_GROUP_SIZE,
        "groups": [
            {
                "group": group,
                "unique_participants": count,
            }
            for group, count in sorted(counts.items())
        ],
    }
