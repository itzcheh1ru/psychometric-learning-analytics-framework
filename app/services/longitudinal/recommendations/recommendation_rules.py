"""Rule contracts; no unsupported recommendation rules are enabled by default."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RecommendationRule:
    """A rule must return evidence-backed, explainable guidance or None."""

    rule_id: str
    evaluate: Callable[[dict[str, Any]], dict[str, Any] | None]


RECOMMENDATION_RULES: tuple[RecommendationRule, ...] = ()
