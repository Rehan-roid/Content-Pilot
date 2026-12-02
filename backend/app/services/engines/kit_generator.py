from __future__ import annotations

import re
from typing import Any

from app.services.ports import ContentKitDraft


class LocalContentKitGenerator:
    """Structured content-kit builder used until Member 4's `app.llm` layer lands."""

    def generate_content_kit(
        self,
        *,
        idea_title: str,
        idea_why: str,
        niche: str,
        language: str,
        goal: str,
        best_time: str,
    ) -> ContentKitDraft:
        core_topic = self._extract_topic_phrase(idea_title)
        titles: list[dict[str, Any]] = [
            {
                "text": f"How {core_topic} actually works (3 details most miss)",
                "angle": "number",
                "score": 86,
            },
            {
                "text": f"The hidden truth behind {core_topic}",
                "angle": "curiosity",
                "score": 82,
            },
            {
                "text": f"Why is everyone talking about {core_topic}?",
                "angle": "question",
                "score": 79,
            },
            {
                "text": f"{core_topic}: what you need to know for {niche}",
                "angle": "benefit",
                "score": 75,
            },
            {
                "text": f"Everything you heard about {core_topic} is backwards",
                "angle": "contrarian",
                "score": 71,
            },
        ]

        if goal == "earn":
            titles[3]["score"] = 85
            titles.sort(key=lambda item: int(item["score"]), reverse=True)

        hook = (
            f"Most people look at {core_topic} and miss the single detail driving all the "
            "attention. In the next few minutes, we break down what actually happened and why "
            f"it matters in {niche}."
        )

        outline = [
            f"Hook (0:00-0:15): Open with the key tension around {core_topic}",
            "Context: Why this topic is surfacing right now",
            "Core breakdown: The 3 pieces of evidence viewers overlook",
            "Real example: Walk through one concrete case on screen",
            f"What it means for {niche} viewers today",
            "Payoff & next video bridge",
        ]

        description = (
            f"{idea_title}\n\n"
            f"{idea_why} We unpack the background, real evidence, and what makes this angle "
            f"stand out in {niche} ({language})."
        )

        slug_words = [w.lower() for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", core_topic)]
        niche_words = [w.lower() for w in re.findall(r"\b[a-zA-Z0-9]{3,}\b", niche)]
        hashtags = []
        for word in [*niche_words[:2], *slug_words[:2]]:
            tag = f"#{word.capitalize()}"
            if tag not in hashtags:
                hashtags.append(tag)
        if "#YouTube" not in hashtags:
            hashtags.append("#YouTube")

        tags = [
            core_topic.lower(),
            niche.lower(),
            f"{niche.lower()} {language.lower()}",
            f"{core_topic.lower()} explained",
            f"{niche.lower()} breakdown",
        ]

        thumbnail_concepts = [
            f"Bold 2-3 word hook next to one clear visual representing {core_topic}",
            "Close-up expressive reaction on one side, high-contrast evidence cutout on the other",
        ]

        return ContentKitDraft(
            titles=titles,
            hook=hook,
            outline=outline,
            description=description,
            hashtags=hashtags[:4],
            tags=tags,
            thumbnail_concepts=thumbnail_concepts,
            best_time=best_time,
        )

    @staticmethod
    def _extract_topic_phrase(title: str) -> str:
        cleaned = re.sub(
            r"^(why|how|what|the hidden story behind|what nobody tells you about)\s+",
            "",
            title.strip(),
            flags=re.IGNORECASE,
        )
        cleaned = cleaned.rstrip("?.!")
        return cleaned[:58].strip() or title.strip()
