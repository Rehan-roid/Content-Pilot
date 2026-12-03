"""Phase 2D tests for NLP and Script Intelligence.

Tests validate fastText language detection, spaCy English transcript features
and language-limitation guarding, RoBERTa sentiment chunking/caveats,
SentenceTransformer embeddings, BERTopic sufficiency guards, and NLP fusion
with Whisper + OCR outputs without network downloads. Conditional real-model
integration tests are clearly separated and skipped unless local weights and
dependencies are available.
"""

from __future__ import annotations

import builtins
import contextlib
import importlib.util
import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from foundation import (
    AIEngineSettings,
    DependencyNotAvailableError,
    FeatureRecord,
    MediaInputError,
    ModelLoadError,
)
from fusion.feature_builder import FeatureBuilder
from text.language_features import LanguageFeatureExtractor
from text.sentiment import SentimentAnalyzer
from text.text_embeddings import TextEmbeddingExtractor
from text.topic_extraction import TopicExtractor
from text.transcript_features import TranscriptFeatureExtractor


def _make_fake_spacy() -> tuple[types.SimpleNamespace, dict[str, Any]]:
    state: dict[str, Any] = {"loaded_target": None}

    class _FakeToken:
        def __init__(self, word: str) -> None:
            clean = word.strip(".,!?")
            self.text = word
            self.is_space = not word.strip()
            self.is_punct = not clean
            self.is_stop = clean.lower() in {"the", "a", "is", "and", "to", "in"}
            self.is_alpha = clean.isalpha()
            self.lemma_ = clean.lower()
            self.pos_ = "VERB" if clean.lower() in {"create", "build"} else "NOUN"

    class _FakeSent:
        def __init__(self, text: str) -> None:
            self.text = text

    class _FakeDoc:
        def __init__(self, text: str) -> None:
            self._tokens = [_FakeToken(w) for w in text.split()]
            parts = [p.strip() for p in text.replace("?", "?.").split(".") if p.strip()]
            self.sents = [_FakeSent(p) for p in parts]

        def __iter__(self) -> Any:
            return iter(self._tokens)

    def _load(target: str) -> Any:
        state["loaded_target"] = target
        return lambda text: _FakeDoc(text)

    return types.SimpleNamespace(__version__="3.8.0-stub", load=_load), state


def _make_fake_sentiment_torch_and_transformers() -> tuple[
    types.SimpleNamespace, types.SimpleNamespace, dict[str, Any]
]:
    state: dict[str, Any] = {"max_length": None, "eval_called": False}

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def to(self, _device: str) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def tolist(self) -> list[list[float]]:
            return self._arr.tolist()

    class _FakeModel:
        config = types.SimpleNamespace(id2label={0: "negative", 1: "neutral", 2: "positive"})

        def to(self, _device: str) -> _FakeModel:
            return self

        def eval(self) -> None:
            state["eval_called"] = True

        def __call__(self, **encoded: Any) -> Any:
            n = int(encoded["batch_size"])
            logits = np.tile(np.array([[0.1, 0.2, 2.5]], dtype=np.float32), (n, 1))
            return types.SimpleNamespace(logits=_FakeTensor(logits))

    class _FakeTokenizer:
        def __call__(
            self,
            texts: list[str],
            *,
            max_length: int,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            state["max_length"] = max_length
            return {"batch_size": len(texts)}

    def _softmax(tensor: _FakeTensor, dim: int = -1) -> _FakeTensor:
        exp = np.exp(tensor._arr - np.max(tensor._arr, axis=dim, keepdims=True))
        return _FakeTensor(exp / np.sum(exp, axis=dim, keepdims=True))

    fake_torch = types.SimpleNamespace(
        Tensor=_FakeTensor,
        no_grad=lambda: contextlib.nullcontext(),
        softmax=_softmax,
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False)),
    )
    fake_transformers = types.SimpleNamespace(
        __version__="4.49.0-stub",
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *_a, **_kw: _FakeTokenizer()),
        AutoModelForSequenceClassification=types.SimpleNamespace(
            from_pretrained=lambda *_a, **_kw: _FakeModel()
        ),
    )
    return fake_torch, fake_transformers, state


def _make_fake_sentence_transformers(
    dim: int = 384,
) -> tuple[types.SimpleNamespace, dict[str, Any]]:
    state: dict[str, Any] = {"loaded_source": None, "encoded_texts": []}

    class _FakeSentenceTransformer:
        def __init__(self, source: str, **_kwargs: Any) -> None:
            state["loaded_source"] = source

        def encode(self, texts: list[str], **_kwargs: Any) -> np.ndarray:
            state["encoded_texts"].extend(texts)
            return np.tile(np.full(dim, 0.05, dtype=np.float32), (len(texts), 1))

    return (
        types.SimpleNamespace(
            __version__="3.3.0-stub",
            SentenceTransformer=_FakeSentenceTransformer,
        ),
        state,
    )


def test_language_detection_fasttext_short_and_multilingual(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    ft_dir = model_dir / "fasttext"
    ft_dir.mkdir(parents=True)
    settings = AIEngineSettings(model_dir=model_dir)

    # Missing lid.176.bin -> ModelLoadError
    with pytest.raises(ModelLoadError):
        LanguageFeatureExtractor(settings).extract("Hola mundo")

    (ft_dir / "lid.176.bin").write_bytes(b"dummy-fasttext-bin")

    # Missing fasttext package -> DependencyNotAvailableError
    real_import = builtins.__import__

    def _block_ft(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "fasttext":
            raise ImportError("No module named 'fasttext'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_ft)
    with pytest.raises(DependencyNotAvailableError):
        LanguageFeatureExtractor(settings).extract("Hola mundo")
    monkeypatch.setattr(builtins, "__import__", real_import)

    # Newlines normalized, Spanish detected without assuming English, short text flagged
    predict_calls: list[str] = []

    class _FakeFastTextModel:
        def predict(self, text: str, k: int = 1) -> tuple[tuple[str, ...], np.ndarray]:
            predict_calls.append(text)
            assert "\n" not in text
            return ("__label__es", "__label__pt")[:k], np.array([0.88, 0.07])[:k]

    monkeypatch.setitem(
        sys.modules,
        "fasttext",
        types.SimpleNamespace(__version__="0.9.2-stub", load_model=lambda _p: _FakeFastTextModel()),
    )

    ext = LanguageFeatureExtractor(settings)
    assert ext.is_loaded is False
    records = ext.extract("Hola\ncreadores", top_k=2)
    assert ext.is_loaded is True
    assert predict_calls == ["Hola creadores"]
    val = records[0].value
    assert isinstance(val, dict)
    assert val["language"] == "es"
    assert val["is_short_text"] is True
    assert len(val["top_predictions"]) == 2
    assert records[0].confidence == 0.88


def test_transcript_features_enforces_english_language_and_preserves_timestamps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_spacy, state = _make_fake_spacy()
    monkeypatch.setitem(sys.modules, "spacy", fake_spacy)

    ext = TranscriptFeatureExtractor(AIEngineSettings())
    assert ext.extract([]) == []

    # Non-English and unknown language must report limitation without loading en_core_web_sm
    es_records = ext.extract(
        [{"start_seconds": 0.0, "end_seconds": 2.0, "text": "Hola amigos"}], language="es"
    )
    assert len(es_records) == 1
    assert es_records[0].name == "transcript_language_limitation"
    assert isinstance(es_records[0].value, dict)
    assert es_records[0].value["supported"] is False
    assert state["loaded_target"] is None

    unknown_records = ext.extract([{"start_seconds": 0.0, "end_seconds": 2.0, "text": "Hello"}])
    assert unknown_records[0].name == "transcript_language_limitation"
    assert state["loaded_target"] is None

    # Verified English transcript extracts full linguistic stats + segment timestamps
    en_segments = [
        {
            "segment_index": 0,
            "start_seconds": 0.0,
            "end_seconds": 2.0,
            "text": "Build great videos.",
        },
        {
            "segment_index": 1,
            "start_seconds": 2.5,
            "end_seconds": 4.5,
            "text": "How do creators build retention?",
        },
    ]
    en_records = ext.extract(en_segments, language="en")
    assert state["loaded_target"] == "en_core_web_sm"
    val = en_records[0].value
    assert isinstance(val, dict)
    assert val["word_count"] == 8
    assert val["sentence_count"] == 2
    assert val["question_sentence_count"] == 1
    assert val["speaking_seconds"] == 4.0
    assert val["speaking_text_density_wps"] == 2.0
    assert val["repeated_word_statistics"]["top_repeated_lemmas"][0]["lemma"] == "build"
    assert val["segment_timeline"][1]["start_seconds"] == 2.5


def test_sentiment_analyzer_chunks_preserves_segments_and_notes_domain_caveat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    sent_dir = model_dir / "sentiment"
    sent_dir.mkdir(parents=True)
    settings = AIEngineSettings(model_dir=model_dir)

    fake_torch, fake_transformers, state = _make_fake_sentiment_torch_and_transformers()
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    # Missing weights in offline mode -> ModelLoadError
    with pytest.raises(ModelLoadError):
        SentimentAnalyzer(settings).analyze(["Great tutorial"])

    (sent_dir / "config.json").write_text("{}", encoding="utf-8")
    (sent_dir / "model.safetensors").write_bytes(b"roberta-weights")

    analyzer = SentimentAnalyzer(settings)
    assert analyzer.analyze(["   ", ""]) == []

    records = analyzer.analyze(
        ["Awesome editing tips!"],
        segment_metadata=[{"segment_index": 2, "start_seconds": 4.0, "end_seconds": 6.5}],
        max_chunk_tokens=128,
    )
    assert state["max_length"] == 128
    assert len(records) == 1
    val = records[0].value
    assert isinstance(val, dict)
    assert val["label"] == "positive"
    assert val["segment_index"] == 2
    assert val["start_seconds"] == 4.0
    assert val["end_seconds"] == 6.5
    assert "social-media" in val["domain_caveat"]

    with pytest.raises(MediaInputError):
        analyzer.analyze(["text"], max_chunk_tokens=600)


def test_text_embeddings_and_topic_extraction_guards(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    st_dir = model_dir / "sentence_transformers" / "all-MiniLM-L6-v2"
    st_dir.mkdir(parents=True)
    settings = AIEngineSettings(model_dir=model_dir)

    fake_st, st_state = _make_fake_sentence_transformers(dim=384)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    # Missing weights -> ModelLoadError
    with pytest.raises(ModelLoadError):
        TextEmbeddingExtractor(AIEngineSettings(model_dir=tmp_path)).extract(["hello"])

    (st_dir / "config.json").write_text("{}", encoding="utf-8")
    (st_dir / "model.safetensors").write_bytes(b"minilm-weights")

    emb_ext = TextEmbeddingExtractor(settings)
    assert emb_ext.extract([]) == []
    oversized = "word " * 1200  # > 4096 chars
    emb_records = emb_ext.extract([oversized], timestamps_seconds=[1.25], max_chars=200)
    assert st_state["loaded_source"] == str(st_dir)
    assert len(emb_records) == 1
    emb_val = emb_records[0].value
    assert isinstance(emb_val, dict)
    assert emb_val["embedding_dim"] == 384
    assert emb_val["was_truncated"] is True
    assert emb_val["timestamp_seconds"] == 1.25

    # Insufficient text for BERTopic must NOT fabricate topics
    topic_ext = TopicExtractor(settings, embedding_extractor=emb_ext)
    short_status = topic_ext.extract(["short clip"])
    assert len(short_status) == 1
    assert short_status[0].name == "topic_extraction_status"
    assert isinstance(short_status[0].value, dict)
    assert short_status[0].value["sufficient_input"] is False

    # Sufficient documents trigger BERTopic without fabricating results
    class _FakeBERTopic:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def fit_transform(
            self, docs: list[str], embeddings: Any = None
        ) -> tuple[list[int], np.ndarray]:
            assert embeddings.shape == (len(docs), 384)
            return [0, 0, 0, 1, 1], np.array(
                [[0.9, 0.1], [0.85, 0.15], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]]
            )

        def get_topic_info(self) -> list[dict[str, Any]]:
            return [
                {"Topic": -1, "Name": "outlier", "Count": 0},
                {"Topic": 0, "Name": "0_video_editing_pacing", "Count": 3},
            ]

        def get_topic(self, topic_id: int) -> list[tuple[str, float]]:
            return [("editing", 0.42), ("pacing", 0.35)] if topic_id == 0 else []

    monkeypatch.setitem(
        sys.modules,
        "bertopic",
        types.SimpleNamespace(__version__="0.16.4-stub", BERTopic=_FakeBERTopic),
    )
    docs = [
        "Video editing rhythm keeps viewers engaged early.",
        "Good pacing and visual cuts improve watch time.",
        "Audio clarity and framing support retention.",
        "Thumbnail contrast helps click through rate.",
        "Clear titles set accurate viewer expectations.",
    ]
    topic_records = topic_ext.extract(docs, max_topics=5)
    topic_items = [r for r in topic_records if r.name == "extracted_topic"]
    status = [r for r in topic_records if r.name == "topic_extraction_status"][0].value
    assert len(topic_items) == 1
    assert isinstance(topic_items[0].value, dict)
    assert topic_items[0].value["keywords"][0]["term"] == "editing"
    assert topic_items[0].confidence == pytest.approx(0.85, rel=1e-4)
    assert isinstance(status, dict)
    assert status["sufficient_input"] is True


def test_nlp_fusion_integrates_whisper_and_ocr_without_duplicate_transcription(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model_dir = tmp_path / "models"
    ft_dir = model_dir / "fasttext"
    sent_dir = model_dir / "sentiment"
    st_dir = model_dir / "sentence_transformers" / "all-MiniLM-L6-v2"
    whisper_dir = model_dir / "whisper" / "base"
    for d in (ft_dir, sent_dir, st_dir, whisper_dir):
        d.mkdir(parents=True)
    (ft_dir / "lid.176.bin").write_bytes(b"ft")
    (sent_dir / "config.json").write_text("{}", encoding="utf-8")
    (sent_dir / "model.safetensors").write_bytes(b"sent")
    (st_dir / "config.json").write_text("{}", encoding="utf-8")
    (st_dir / "model.safetensors").write_bytes(b"st")
    (whisper_dir / "model.bin").write_bytes(b"whisper")

    fake_spacy, _ = _make_fake_spacy()
    fake_torch, fake_transformers, _ = _make_fake_sentiment_torch_and_transformers()
    fake_st, _ = _make_fake_sentence_transformers(dim=384)
    fake_ft = types.SimpleNamespace(
        __version__="0.9.2-stub",
        load_model=lambda _p: types.SimpleNamespace(
            predict=lambda _t, k=1: (("__label__en",), np.array([0.99]))
        ),
    )

    whisper_calls = {"count": 0}

    class _FakeWhisper:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def transcribe(self, _p: str, language: str | None = None) -> tuple[list[Any], Any]:
            whisper_calls["count"] += 1
            seg = types.SimpleNamespace(
                start=0.0,
                end=2.0,
                text="Build awesome creator tutorials today!",
            )
            return [seg], types.SimpleNamespace(language=language or "en", duration=2.0)

    monkeypatch.setitem(sys.modules, "spacy", fake_spacy)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    monkeypatch.setitem(sys.modules, "fasttext", fake_ft)
    monkeypatch.setitem(
        sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=_FakeWhisper)
    )

    # Minimal video + audio stubs for process_video()
    video_file = tmp_path / "demo.mp4"
    video_file.write_bytes(b"synthetic-video")
    audio_file = tmp_path / "demo.wav"
    with wave.open(str(audio_file), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)

    frame_arr = np.zeros((16, 16, 3), dtype=np.uint8)

    class _FakeCap:
        def __init__(self, _p: str) -> None:
            self._idx = 0

        def isOpened(self) -> bool:  # noqa: N802
            return True

        def read(self) -> tuple[bool, np.ndarray | None]:
            if self._idx >= 2:
                return False, None
            self._idx += 1
            return True, frame_arr

        def get(self, prop_id: int) -> float:
            return {5: 2.0, 7: 2.0, 3: 16.0, 4: 16.0}.get(prop_id, 0.0)

        def release(self) -> None:
            return None

    fake_cv2 = types.SimpleNamespace(
        VideoCapture=_FakeCap,
        CAP_PROP_POS_MSEC=0,
        CAP_PROP_FRAME_WIDTH=3,
        CAP_PROP_FRAME_HEIGHT=4,
        CAP_PROP_FPS=5,
        CAP_PROP_FOURCC=6,
        CAP_PROP_FRAME_COUNT=7,
        COLOR_BGR2GRAY=6,
        INTER_AREA=3,
        cvtColor=lambda img, _c: img.mean(axis=2).astype(np.uint8),
        resize=lambda img, size, **_kw: img[: size[1], : size[0]],
    )
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    builder = FeatureBuilder(AIEngineSettings(model_dir=model_dir))
    bundle = builder.process_video(
        video_file,
        audio_path=audio_file,
        sample_fps=1.0,
        include_nlp_intelligence=True,
    )

    assert whisper_calls["count"] == 1
    assert bundle["language"]["language"] == "en"
    assert bundle["transcript_features"]["word_count"] == 5
    assert bundle["text_sentiment"][0]["label"] == "positive"
    assert bundle["text_sentiment"][0]["start_seconds"] == 0.0
    assert bundle["topics"]["status"]["sufficient_input"] is False
    assert len(bundle["text_embeddings"]) == 1

    # Direct process_nlp() also combines Whisper + OCR texts cleanly
    ocr_rec = FeatureRecord(
        name="ocr_text",
        value={"frame_index": 0, "text": "ON SCREEN TITLE", "timestamp_seconds": 0.5},
        provenance=builder.build_provenance("paddleocr_pp_ocrv5"),
    )
    nlp_only = builder.process_nlp(
        [{"segment_index": 0, "start_seconds": 0.0, "end_seconds": 2.0, "text": "Hello creators"}],
        ocr_records=[ocr_rec],
    )
    assert len(nlp_only["text_embeddings"]) == 2
    assert nlp_only["text_embeddings"][1]["timestamp_seconds"] == 0.5


@pytest.mark.skipif(
    importlib.util.find_spec("fasttext") is None
    or not (AIEngineSettings().model_dir / "fasttext" / "lid.176.bin").is_file(),
    reason="fasttext or local lid.176.bin weights are unavailable",
)
def test_real_fasttext_language_identification() -> None:
    """Conditional real fastText lid.176.bin language detection test."""
    records = LanguageFeatureExtractor(AIEngineSettings()).extract(
        "Bonjour tout le monde, bienvenue sur ma chaine."
    )
    assert isinstance(records[0].value, dict)
    assert records[0].value["language"] == "fr"


@pytest.mark.skipif(
    importlib.util.find_spec("spacy") is None,
    reason="spacy is not installed in this environment",
)
def test_real_spacy_transcript_features() -> None:
    """Conditional real spaCy en_core_web_sm test."""
    records = TranscriptFeatureExtractor(AIEngineSettings()).extract(
        [{"start_seconds": 0.0, "end_seconds": 2.0, "text": "Creators build engaging stories."}],
        language="en",
    )
    assert records[0].name == "transcript_linguistic_features"


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("transformers") is None
    or not (AIEngineSettings().model_dir / "sentiment" / "config.json").is_file(),
    reason="torch, transformers, or local RoBERTa sentiment weights are unavailable",
)
def test_real_roberta_sentiment_inference() -> None:
    """Conditional real pretrained RoBERTa sentiment inference test."""
    records = SentimentAnalyzer(AIEngineSettings()).analyze(["I really enjoyed this guide!"])
    assert len(records) == 1


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None
    or not (
        AIEngineSettings().model_dir / "sentence_transformers" / "all-MiniLM-L6-v2" / "config.json"
    ).is_file(),
    reason="sentence-transformers or local all-MiniLM-L6-v2 weights are unavailable",
)
def test_real_minilm_text_embeddings() -> None:
    """Conditional real pretrained all-MiniLM-L6-v2 embedding inference test."""
    records = TextEmbeddingExtractor(AIEngineSettings()).extract(["CreatorPilot AI Engine"])
    assert isinstance(records[0].value, dict)
    assert records[0].value["embedding_dim"] == 384
