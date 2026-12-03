"""Module 04 (M2 part) — heuristic scoring and ranking of title variants.

Title generation (10-20 variants, one angle each) is an LLM job owned by
others; this module *scores* each variant and ranks the set. Per the research
doc this is a quality check plus better options, **not** a CTR prediction:
every score comes with the checks that produced it.

Checks: mobile length, keyword front-loading, curiosity, specificity,
emotional pull, clarity, clickbait risk and topic relevance. Ranking keeps
angle diversity so the creator sees genuinely different options.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from ml_engine.features.training_feature_builder import content_words, jaccard, tokens

RUBRIC = "title_heuristics@0.1.0"

MOBILE_VISIBLE_CHARS = 60  # roughly what a phone shows before truncating
MAX_CHARS = 100  # YouTube hard limit

_CURIOSITY = re.compile(
    r"\b(why|how|what|secret|truth|nobody|hidden|actually|really|mistake|never|"
    r"behind|surprising|unexpected|happened)\b|\?",
    re.IGNORECASE,
)
_POWER = re.compile(
    r"\b(best|worst|ultimate|insane|crazy|shocking|proven|simple|easy|fast|free|"
    r"powerful|dangerous|perfect|brutal|genius|finally|stop)\b",
    re.IGNORECASE,
)
_CLICKBAIT = re.compile(
    r"(you won'?t believe|gone wrong|not clickbait|must watch|!!+|\?\?+|omg|100% real)",
    re.IGNORECASE,
)
_BENEFIT = re.compile(
    r"\b(how to|learn|get|make|save|grow|improve|without|in \d+ (days|minutes|steps))\b", re.I
)
_CONTRARIAN = re.compile(r"\b(stop|wrong|myth|overrated|don'?t|never|lie|lies|truth about)\b", re.I)
_STORY = re.compile(r"\b(i tried|i spent|we|my|story|journey|day \d+)\b", re.I)


@dataclass
class TitleCheck:
    key: str
    label: str
    status: str  # pass | warn | fail
    detail: str
    points: float  # 0-1


@dataclass
class TitleScore:
    title: str
    score: int
    angle: str
    checks: list[TitleCheck] = field(default_factory=list)
    rubric: str = RUBRIC

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_WEIGHTS = {
    "length": 0.16,
    "front_load": 0.14,
    "curiosity": 0.16,
    "specificity": 0.10,
    "emotion": 0.08,
    "clarity": 0.12,
    "clickbait": 0.12,
    "relevance": 0.12,
}


def detect_angle(title: str) -> str:
    t = title.strip()
    if t.endswith("?"):
        return "question"
    if _CONTRARIAN.search(t):
        return "contrarian"
    if re.match(r"^\s*\d+\b", t) or re.search(
        r"\b\d+\s+(ways|tips|reasons|things|mistakes|steps)\b", t, re.I
    ):
        return "numbers"
    if _BENEFIT.search(t):
        return "benefit"
    if _STORY.search(t):
        return "story"
    if _CURIOSITY.search(t):
        return "curiosity"
    return "statement"


def _status(points: float) -> str:
    return "pass" if points >= 0.75 else "warn" if points >= 0.45 else "fail"


def score_title(
    title: str, *, topic: str | None = None, keywords: Iterable[str] = ()
) -> TitleScore:
    clean = " ".join(title.split())
    n_chars = len(clean)
    words = tokens(clean)
    checks: list[TitleCheck] = []

    def add(key: str, label: str, pts: float, good: str, bad: str) -> None:
        pts = min(1.0, max(0.0, pts))
        checks.append(
            TitleCheck(key, label, _status(pts), good if pts >= 0.75 else bad, round(pts, 3))
        )

    # 1. Length on mobile
    if n_chars > MAX_CHARS:
        length_pts = 0.0
    elif 30 <= n_chars <= MOBILE_VISIBLE_CHARS:
        length_pts = 1.0
    elif n_chars < 30:
        length_pts = max(0.3, n_chars / 30)
    else:
        length_pts = max(0.2, 1.0 - (n_chars - MOBILE_VISIBLE_CHARS) / 40)
    add(
        "length",
        "Fits on a phone",
        length_pts,
        f"{n_chars} characters - fully visible on mobile.",
        f"{n_chars} characters - phones cut titles after about {MOBILE_VISIBLE_CHARS}.",
    )

    # 2. Keyword front-loading
    key_terms = content_words(" ".join([topic or "", *keywords]))
    front = clean[:40].lower()
    if key_terms:
        hit_front = any(k in front for k in key_terms)
        hit_any = any(k in clean.lower() for k in key_terms)
        fl = 1.0 if hit_front else 0.5 if hit_any else 0.15
    else:
        fl = 0.7
    add(
        "front_load",
        "Keyword up front",
        fl,
        "The main keyword appears early.",
        "Move the main keyword into the first few words.",
    )

    # 3. Curiosity gap
    cur = 1.0 if _CURIOSITY.search(clean) else 0.4
    add(
        "curiosity",
        "Creates curiosity",
        cur,
        "Opens a question the viewer wants answered.",
        "Add a curiosity gap: a why, a how, or a surprising claim.",
    )

    # 4. Specificity
    spec = 1.0 if re.search(r"\d", clean) else 0.75 if len(content_words(clean)) >= 4 else 0.45
    add(
        "specificity",
        "Specific",
        spec,
        "Concrete details make the promise believable.",
        "Add a number, a name or a concrete outcome.",
    )

    # 5. Emotional pull
    emo = 1.0 if _POWER.search(clean) else 0.55
    add(
        "emotion",
        "Emotional pull",
        emo,
        "Has an emotionally charged word.",
        "One strong word (e.g. 'brutal', 'simple', 'finally') can lift it.",
    )

    # 6. Clarity
    n_words = len(words)
    punct = len(re.findall(r"[!?:|\-]", clean))
    clar = 1.0 if 4 <= n_words <= 12 and punct <= 2 else 0.6 if n_words <= 16 else 0.3
    add(
        "clarity",
        "Easy to read",
        clar,
        "Short and easy to scan.",
        "Simplify: fewer words and less punctuation.",
    )

    # 7. Clickbait risk (inverse)
    caps_words = [w for w in clean.split() if len(w) > 2 and w.isupper()]
    caps_ratio = len(caps_words) / max(1, len(clean.split()))
    bait = 1.0
    if _CLICKBAIT.search(clean):
        bait -= 0.6
    if caps_ratio > 0.3:
        bait -= 0.4
    elif caps_ratio > 0:
        bait -= 0.1
    add(
        "clickbait",
        "Trustworthy",
        bait,
        "Promises without overhyping.",
        "Tone down caps and hype; misleading titles hurt retention.",
    )

    # 8. Relevance to the content/topic
    if topic:
        rel = min(1.0, jaccard(content_words(clean), content_words(topic)) * 2.5 + 0.2)
    else:
        rel = 0.7
    add(
        "relevance",
        "Matches the video",
        rel,
        "Clearly about the video's topic.",
        "Make sure the title describes what the video delivers.",
    )

    total = sum(_WEIGHTS[c.key] * c.points for c in checks)
    return TitleScore(clean, max(0, min(100, int(round(100 * total)))), detect_angle(clean), checks)


def rank_variants(
    titles: Sequence[str],
    *,
    topic: str | None = None,
    keywords: Iterable[str] = (),
    k: int | None = None,
    diversity: float = 0.08,
    duplicate_threshold: float = 0.7,
) -> list[TitleScore]:
    """Score, de-duplicate near-identical variants and rank with angle diversity.

    Greedy selection: each pick's effective score is reduced by ``diversity``
    (x100) for every already-picked variant that shares its angle.
    """
    keywords = list(keywords)
    scored = [score_title(t, topic=topic, keywords=keywords) for t in titles if t and t.strip()]
    unique: list[TitleScore] = []
    for s in sorted(scored, key=lambda s: s.score, reverse=True):
        words = content_words(s.title)
        if any(jaccard(words, content_words(u.title)) >= duplicate_threshold for u in unique):
            continue
        unique.append(s)

    ranked: list[TitleScore] = []
    pool = unique[:]
    while pool and (k is None or len(ranked) < k):

        def eff(s: TitleScore) -> float:
            same = sum(1 for r in ranked if r.angle == s.angle)
            return s.score - 100 * diversity * same

        best = max(pool, key=eff)
        ranked.append(best)
        pool.remove(best)
    return ranked
