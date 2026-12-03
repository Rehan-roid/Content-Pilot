"""Recommendation rules (M2): turn scores into concrete, timestamped actions.

Every rule returns :class:`Recommendation` objects carrying the action, the
reason, the evidence and an estimate of impact, confidence and effort. The
ranking package orders them; the generation/explanation packages (M4) may
rephrase them but must not invent new ones.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CATEGORIES = ("content", "packaging", "retention", "topic")


@dataclass
class Recommendation:
    rule: str
    category: str
    action: str
    reason: str
    impact: float  # 0-1: expected effect if the creator acts on it
    confidence: float  # 0-1: how sure we are the problem is real
    effort: float  # 0-1: 0.1 = a quick text change, 0.8 = re-shoot
    at_s: float | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    priority: int | None = None

    @property
    def id(self) -> str:
        at = "na" if self.at_s is None else str(int(self.at_s))
        return f"{self.rule}@{at}"

    @property
    def value(self) -> float:
        """Expected value per unit of effort; the ranking key."""
        return self.impact * self.confidence / (0.6 + self.effort)

    def to_fix(self) -> dict[str, Any]:
        """Backend ``fixes`` shape: ``{at_s, text, priority}``."""
        return {
            "at_s": int(round(self.at_s or 0)),
            "text": self.action,
            "priority": self.priority or 3,
        }

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["id"] = self.id
        data["value"] = round(self.value, 4)
        return data


def clamp01(v: float) -> float:
    return min(1.0, max(0.0, v))


__all__ = ["CATEGORIES", "Recommendation", "clamp01"]
