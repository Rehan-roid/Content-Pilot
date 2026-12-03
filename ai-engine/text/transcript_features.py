"""Transcript structural and linguistic feature extraction via spaCy (Phase 2D).

Uses ``spacy`` with ``en_core_web_sm`` strictly for English (``en``)
transcripts while preserving Whisper segment timestamps. Non-English or
unspecified-language transcripts explicitly report language limitations instead
of forcing an English pipeline onto unsupported text.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from foundation import (
    AIEngineSettings,
    BaseFeatureExtractor,
    FeatureExtractionError,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
    get_logger,
    require_optional_dependency,
)

logger = get_logger(__name__)


class TranscriptFeatureExtractor(BaseFeatureExtractor):
    """Extracts structural and lexical signals from timestamped transcripts."""

    module_name = "text.transcript_features"

    def __init__(
        self,
        settings: AIEngineSettings | None = None,
        *,
        local_path: Path | None = None,
    ) -> None:
        super().__init__(settings)
        self._explicit_local_path = local_path
        self._nlp: Any = None
        self._spacy_version: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether the spaCy English pipeline is loaded."""
        return self._nlp is not None

    def unload(self) -> None:
        """Release the loaded spaCy pipeline."""
        self._nlp = None

    def load(self) -> None:
        """Lazy-load local spaCy ``en_core_web_sm`` model without downloading."""
        if self._nlp is not None:
            return

        spacy_mod = require_optional_dependency("spacy", purpose="English transcript NLP features")
        model_name = self.settings.spacy_model_name

        candidates: list[Path] = []
        if self._explicit_local_path is not None:
            candidates.append(self._explicit_local_path)
        else:
            candidates.append(self.settings.model_dir / "spacy" / model_name)

        load_target: str = model_name
        for candidate in candidates:
            if candidate.exists():
                load_target = str(candidate)
                break
        else:
            if self._explicit_local_path is not None:
                raise ModelLoadError(
                    "Configured local spaCy model path does not exist.",
                    context={"local_path": str(self._explicit_local_path)},
                )

        try:
            self._nlp = spacy_mod.load(load_target)
        except Exception as exc:
            raise ModelLoadError(
                f"Local spaCy model '{model_name}' could not be loaded. Install it explicitly "
                f"via `python -m spacy download {model_name}` or place it under MODEL_DIR.",
                context={"spacy_model": model_name, "load_target": load_target},
            ) from exc

        self._spacy_version = getattr(spacy_mod, "__version__", None)

    def extract(
        self,
        segments: Sequence[Mapping[str, Any] | FeatureRecord],
        *,
        language: str | None = None,
        top_repeated_limit: int = 10,
    ) -> list[FeatureRecord]:
        """Compute structural linguistic features over timestamped transcript segments."""
        if top_repeated_limit <= 0:
            raise MediaInputError(
                "top_repeated_limit must be a positive integer.",
                context={"top_repeated_limit": top_repeated_limit},
            )

        normalized = [_normalize_transcript_segment(seg, idx) for idx, seg in enumerate(segments)]
        non_empty = [seg for seg in normalized if seg["text"]]
        if not non_empty:
            return []

        resolved_lang = _resolve_transcript_language(non_empty, explicit_language=language)
        if resolved_lang is None or resolved_lang.split("-")[0].lower() != "en":
            reported_lang = resolved_lang or "unknown"
            provenance = self.build_provenance(
                "spacy_language_guard",
                model_id=self.settings.spacy_model_name,
            )
            return [
                FeatureRecord(
                    name="transcript_language_limitation",
                    value={
                        "supported": False,
                        "detected_or_supplied_language": reported_lang,
                        "configured_spacy_model": self.settings.spacy_model_name,
                        "segment_count": len(non_empty),
                        "reason": (
                            f"spaCy pipeline '{self.settings.spacy_model_name}' only supports "
                            f"English ('en'); linguistic parsing was not forced onto "
                            f"'{reported_lang}' text."
                        ),
                    },
                    unit=None,
                    provenance=provenance,
                )
            ]

        self.load()

        full_text = " ".join(seg["text"] for seg in non_empty)
        try:
            doc = self._nlp(full_text)
        except Exception as exc:
            raise FeatureExtractionError(
                "spaCy linguistic parsing failed on transcript.",
                context={"segment_count": len(non_empty)},
            ) from exc

        words = [tok for tok in doc if not tok.is_space and not tok.is_punct]
        word_count = len(words)
        sentences = list(doc.sents)
        sentence_count = len(sentences)
        avg_sentence_length = round(word_count / sentence_count, 6) if sentence_count > 0 else 0.0

        lemmas = [tok.lemma_.lower() for tok in words if tok.lemma_.strip()]
        unique_lemmas = len(set(lemmas))
        vocabulary_diversity = round(unique_lemmas / word_count, 6) if word_count > 0 else 0.0

        content_words = [
            tok.lemma_.lower()
            for tok in words
            if not tok.is_stop and tok.is_alpha and len(tok.lemma_) > 1
        ]
        counts = Counter(content_words)
        repeated_items = [
            {"lemma": lemma, "count": count}
            for lemma, count in counts.most_common(top_repeated_limit)
            if count > 1
        ]
        repeated_word_tokens = sum(count for count in counts.values() if count > 1)
        repetition_ratio = round(repeated_word_tokens / word_count, 6) if word_count > 0 else 0.0

        pos_counts: dict[str, int] = dict(Counter(tok.pos_ for tok in words if tok.pos_))
        question_count = sum(1 for sent in sentences if sent.text.strip().endswith("?"))

        total_speaking_seconds = 0.0
        segment_timeline: list[dict[str, Any]] = []
        for seg in non_empty:
            start_s = seg["start_seconds"]
            end_s = seg["end_seconds"]
            seg_words = len(seg["text"].split())
            entry: dict[str, Any] = {
                "segment_index": seg["segment_index"],
                "word_count": seg_words,
            }
            if start_s is not None and end_s is not None:
                dur = max(0.0, end_s - start_s)
                total_speaking_seconds += dur
                entry["start_seconds"] = start_s
                entry["end_seconds"] = end_s
                entry["duration_seconds"] = round(dur, 6)
            segment_timeline.append(entry)

        speaking_text_density = (
            round(word_count / total_speaking_seconds, 6) if total_speaking_seconds > 0.0 else 0.0
        )

        provenance = self.build_provenance(
            "spacy_en_core_web_sm",
            model_id=self.settings.spacy_model_name,
            model_version=self._spacy_version or "spacy",
        )

        return [
            FeatureRecord(
                name="transcript_linguistic_features",
                value={
                    "language": "en",
                    "segment_count": len(non_empty),
                    "word_count": word_count,
                    "sentence_count": sentence_count,
                    "average_sentence_length": avg_sentence_length,
                    "unique_lemma_count": unique_lemmas,
                    "vocabulary_diversity": vocabulary_diversity,
                    "speaking_seconds": round(total_speaking_seconds, 6),
                    "speaking_text_density_wps": speaking_text_density,
                    "question_sentence_count": question_count,
                    "repeated_word_statistics": {
                        "repeated_content_token_count": repeated_word_tokens,
                        "repetition_ratio": repetition_ratio,
                        "top_repeated_lemmas": repeated_items,
                    },
                    "pos_counts": pos_counts,
                    "segment_timeline": segment_timeline,
                },
                unit="linguistic_stats",
                provenance=provenance,
            )
        ]


def _normalize_transcript_segment(
    segment: Mapping[str, Any] | FeatureRecord,
    idx: int,
) -> dict[str, Any]:
    raw: Mapping[str, Any]
    if isinstance(segment, FeatureRecord):
        if not isinstance(segment.value, Mapping):
            raise MediaInputError(
                "FeatureRecord passed to TranscriptFeatureExtractor must carry a mapping value.",
                context={"segment_index": idx},
            )
        raw = segment.value
    else:
        raw = segment

    text = str(raw.get("text", "")).strip()
    raw_start = raw.get("start_seconds", raw.get("start"))
    raw_end = raw.get("end_seconds", raw.get("end"))

    start_seconds: float | None = None
    end_seconds: float | None = None
    if raw_start is not None and raw_end is not None:
        start_val = float(raw_start)
        end_val = float(raw_end)
        if not math.isfinite(start_val) or not math.isfinite(end_val) or start_val < 0.0:
            raise MediaInputError(
                "Transcript segment timestamps must be finite and non-negative.",
                context={"segment_index": idx},
            )
        start_seconds = round(start_val, 6)
        end_seconds = round(max(start_val, end_val), 6)

    raw_lang = raw.get("language")
    lang = str(raw_lang).strip() if raw_lang is not None and str(raw_lang).strip() else None

    return {
        "segment_index": int(raw.get("segment_index", idx)),
        "text": text,
        "start_seconds": start_seconds,
        "end_seconds": end_seconds,
        "language": lang,
    }


def _resolve_transcript_language(
    segments: Sequence[Mapping[str, Any]],
    *,
    explicit_language: str | None,
) -> str | None:
    if explicit_language is not None and explicit_language.strip():
        return explicit_language.strip()
    langs = {str(seg["language"]).strip().lower() for seg in segments if seg.get("language")}
    if len(langs) == 1:
        return next(iter(langs))
    if len(langs) > 1:
        return "multilingual"
    return None
