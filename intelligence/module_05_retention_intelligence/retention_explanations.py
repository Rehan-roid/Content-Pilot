"""Creator-facing wording for every retention finding.

The research doc: "Tie every point to a moment in the video. Generic feedback
like 'improve engagement' is what makes creators stop trusting tools." Each
template therefore takes the segment's timestamps and returns a concrete
reason and a concrete fix.
"""

from __future__ import annotations

from dataclasses import dataclass


def fmt_ts(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return (
        f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"
    )


@dataclass(frozen=True)
class Explanation:
    reason: str
    fix: str | None


_TEMPLATES: dict[str, tuple[str, str | None]] = {
    # predicted-risk drivers (RetentionModel feature names)
    "is_intro": (
        "Viewers decide in the first seconds",
        "Lead with the main hook or visual reveal immediately",
    ),
    "is_outro": (
        "Wrap-up and sign-off invite exits",
        "Deliver the payoff crisply, then point to a next video",
    ),
    "static_visual": (
        "No visual change from {start} to {end}",
        "Insert b-roll, a zoom cut or an on-screen graphic",
    ),
    "low_audio_energy": (
        "Delivery energy dips from {start} to {end}",
        "Re-record or tighten this part with more vocal energy",
    ),
    "silence_share": ("Dead air around {start}", "Trim pauses and tighten the transitions"),
    "repetition": ("Repeats an earlier point at {start}", "Cut the repeated explanation"),
    "off_topic": (
        "Drifts from the title's promise at {start}",
        "Move this tangent later or cut it",
    ),
    # weak-segment kinds
    "slow_intro": (
        "Intro runs {length} seconds before the main point",
        "Cut the intro to about 15 seconds and state the promise first",
    ),
    "greeting_intro": (
        "Opens with a greeting instead of the hook",
        "Replace the greeting with the hook line",
    ),
    "dead_air": (
        "Silence from {start} to {end}",
        "Remove the gap or cover it with music and b-roll",
    ),
    "tangent": ("Tangent from {start} to {end}", "Cut or shorten this tangent"),
    "low_energy": (
        "Flat stretch from {start} to {end}",
        "Add a pattern interrupt: new angle, graphic or question",
    ),
    # payoff checks
    "payoff_late": (
        "The title's payoff only arrives at {start}",
        "Tease the answer earlier or move the payoff forward",
    ),
    "payoff_missing": (
        "The video never clearly delivers what the title promises",
        "Add an explicit payoff that answers the title",
    ),
    "no_takeaway": (
        "Ending has no clear takeaway",
        "Close with a one-line takeaway before the sign-off",
    ),
    # actual analytics
    "steep_drop": (
        "Real viewers dropped {drop} between {start} and {end}",
        "Review this moment: it is the biggest leak in the actual retention curve",
    ),
    "replay": (
        "Viewers re-watched {start} to {end}",
        "Strong moment: a good Shorts/Reels clip candidate",
    ),
    "steady": ("Steady pacing and movement", None),
}


def explain(
    kind: str, start_s: float = 0.0, end_s: float = 0.0, *, drop: float | None = None
) -> Explanation:
    reason_t, fix_t = _TEMPLATES.get(
        kind, ("Higher predicted drop-off around {start}", "Tighten this section")
    )
    fields = {
        "start": fmt_ts(start_s),
        "end": fmt_ts(end_s),
        "length": int(round(end_s - start_s)),
        "drop": f"{drop * 100:.0f}%" if drop is not None else "",
    }
    return Explanation(reason_t.format(**fields), fix_t.format(**fields) if fix_t else None)


def known_kinds() -> list[str]:
    return sorted(_TEMPLATES)
