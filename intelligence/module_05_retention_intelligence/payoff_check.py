"""Does the video deliver what its title promises, and when?

A "missing payoff" is one of the drop-off causes named in the research doc.
The check finds where the title's key terms are first substantively
addressed after the intro and flags a payoff that is late or absent, plus an
ending without a takeaway.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from ml_engine.features.training_feature_builder import content_words

_TAKEAWAY = re.compile(
    r"\b(so (that'?s|the answer)|in (summary|short)|bottom line|takeaway|remember|that'?s why|"
    r"the answer is|to sum up|key lesson|now you know)\b",
    re.IGNORECASE,
)
LATE_FRACTION = 0.75
INTRO_S = 15.0


@dataclass
class PayoffReport:
    status: str  # "on_time" | "late" | "missing" | "unknown"
    promise_words: list[str]
    promise_stated_at_s: float | None
    payoff_at_s: float | None
    payoff_fraction: float | None
    ending_has_takeaway: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def check_payoff(
    windows: Sequence[Mapping[str, Any]], *, title: str | None, duration_s: float
) -> PayoffReport:
    promise = content_words(title or "")
    spoken = [w for w in windows if str(w.get("text") or "").strip()]
    tail_start = duration_s * 0.85
    ending_text = " ".join(str(w["text"]) for w in spoken if float(w["end_s"]) > tail_start)
    takeaway = bool(_TAKEAWAY.search(ending_text))

    if not promise or not spoken:
        return PayoffReport("unknown", sorted(promise), None, None, None, takeaway)

    stated: float | None = None
    payoff: float | None = None
    # Short pieces (Shorts, short scripts) get a proportionally short intro.
    intro_s = min(INTRO_S, 0.15 * duration_s)
    first_full: float | None = None
    for w in spoken:
        words = content_words(str(w["text"]))
        coverage = len(words & promise) / len(promise)
        if coverage > 0 and stated is None:
            stated = float(w["start_s"])
        if coverage >= 0.5 and first_full is None:
            first_full = float(w["start_s"])
        if coverage >= 0.5 and float(w["start_s"]) >= intro_s:
            payoff = float(w["start_s"])
            break
    # Very short pieces fit in one or two windows: the intro rule cannot apply.
    if payoff is None and first_full is not None and duration_s < 30.0:
        payoff = first_full

    if payoff is None:
        status, frac = "missing", None
    else:
        frac = payoff / duration_s if duration_s else None
        status = "late" if frac is not None and frac > LATE_FRACTION else "on_time"
    return PayoffReport(status, sorted(promise), stated, payoff, frac, takeaway)
