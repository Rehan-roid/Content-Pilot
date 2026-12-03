# CreatorPilot — M1 AI Feature Extraction Engine (`ai-engine/`)

Local, CPU-first multimodal feature extraction engine for CreatorPilot (Phases 1 and 2A–2D). All inference runs locally with lazy model loading, `offline_mode=True`, and `allow_model_download=False` by default.

---

## 1. Supported Capabilities

| Phase | Modules | Capability | Status |
|---|---|---|---|
| **Foundation** | `foundation.py` | Typed settings (`AIEngineSettings`), redacting logging (`SecretRedactingFilter`), error hierarchy, `FeatureRecord` / `FeatureProvenance`, device resolution | Implemented |
| **2A — Video & ASR** | `video/metadata_extractor.py`, `video/frame_extractor.py`, `video/scene_detector.py`, `model_adapters/whisper_adapter.py`, `audio/transcription.py` | Technical metadata (`ffprobe`/OpenCV), streaming frame sampling with timestamps, frame-difference scene cuts, FFmpeg audio extraction, local `faster-whisper` transcription | Implemented |
| **2B — Audio** | `audio/vad.py`, `audio/audio_features.py`, `audio/noise_quality.py`, `audio/pacing.py` | Local Silero VAD speech intervals, Librosa acoustic/spectral features (RMS, MFCC, tempo, centroid, bandwidth, rolloff, ZCR), streaming PCM WAV SNR/clipping/loudness, Whisper+VAD speech pacing & pauses | Implemented |
| **2C — Vision** | `model_adapters/clip_adapter.py`, `vision/image_embeddings.py`, `vision/visual_features.py`, `vision/face_tracking.py`, `vision/ocr.py` | Local `openai/clip-vit-base-patch32` embeddings, OpenCV+NumPy visual statistics, OpenCV YuNet face detection + temporary IoU tracking, PaddleOCR PP-OCRv5 on-screen text extraction | Implemented |
| **2D — NLP** | `text/language_features.py`, `text/transcript_features.py`, `text/sentiment.py`, `text/topic_extraction.py`, `text/text_embeddings.py` | fastText `lid.176.bin` language ID, English spaCy `en_core_web_sm` transcript stats, RoBERTa social-domain sentiment, BERTopic + `all-MiniLM-L6-v2` topics & text embeddings | Implemented |
| **Fusion** | `fusion/feature_builder.py`, `fusion/timestamp_alignment.py` | `FeatureBuilder` (`build`, `process_video`, `process_audio`, `process_visual`, `process_nlp`) and fixed-window `TimestampAligner.align()` | Implemented |
| **Deferred** | `audio/speaker_diarization.py`, `audio/emotion_features.py`, `vision/thumbnail_metrics.py` | Speaker turns, vocal emotion/prosody, thumbnail metrics | Deferred (`NotImplementedError`) |

---

## 2. Dependencies & Installation

- **Python compatibility:** `>=3.11` declared in `pyproject.toml`. Note that on Windows with Python `3.14.x`, several compiled ML packages (`ctranslate2`/`faster-whisper`, `spacy`/`blis`, `fasttext-wheel`) may lack prebuilt `cp314-win_amd64` wheels; **Python `3.11` or `3.12`** is recommended for full local ML execution.
- **Core foundation dependencies** (installed by default): `pydantic`, `pydantic-settings`, `python-dotenv`.
- **Optional feature-group extras** (see `pyproject.toml` and `requirements.txt`):
  - `video` / `phase2a`: `numpy`, `opencv-python-headless`, `faster-whisper`
  - `audio` / `phase2b`: `numpy`, `scipy`, `librosa`, `soundfile`, `torch`, `silero-vad`
  - `vision` / `phase2c`: `numpy`, `pillow`, `opencv-python-headless`, `torch`, `transformers`, `paddlepaddle`, `paddleocr`
  - `nlp` / `phase2d`: `fasttext-wheel`, `spacy`, `torch`, `transformers`, `sentence-transformers`, `bertopic`
  - `dev`: `pytest`, `ruff`, `mypy`
- **System binaries:** `ffmpeg` and `ffprobe` on `PATH` are required for full container/codec metadata probing and extracting 16 kHz mono WAV tracks from video files when no separate `audio_path` is supplied.

Install inside `ai-engine/`:

```bash
pip install -e ".[dev]"
# Optional runtime groups as needed:
pip install -e ".[phase2a,phase2b,phase2c,phase2d]"
python -m spacy download en_core_web_sm
```

---

## 3. Local Model Layout & Weight Preparation

By default `MODEL_DIR=var/models` (`AI_ENGINE_MODEL_DIR` or `MODEL_DIR`), `offline_mode=True`, and `allow_model_download=False`. Model weights are never downloaded automatically:

- **Whisper (`faster-whisper`):** `var/models/whisper/<model_name>/model.bin` (default `base`)
- **Silero VAD:** packaged `silero_vad` weights or `var/models/vad/silero_vad.jit` (`.pt`)
- **CLIP (`openai/clip-vit-base-patch32`):** `var/models/clip/clip-vit-base-patch32/` (`config.json` + `model.safetensors` / `pytorch_model.bin`)
- **YuNet Face Detection:** `var/models/yunet/face_detection_yunet_2023mar.onnx` (from OpenCV Zoo)
- **PaddleOCR (`PP-OCRv5`):** `var/models/paddleocr/det/` and `var/models/paddleocr/rec/`
- **fastText Language ID:** `var/models/fasttext/lid.176.bin`
- **spaCy English:** installed `en_core_web_sm` or `var/models/spacy/en_core_web_sm/`
- **Sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`):** `var/models/sentiment/twitter-roberta-base-sentiment-latest/`
- **Sentence Embeddings (`sentence-transformers/all-MiniLM-L6-v2`):** `var/models/sentence_transformers/all-MiniLM-L6-v2/`

---

## 4. M3 Consumption Interface & Output Schema

M3 orchestration consumes `fusion.feature_builder.FeatureBuilder` (and optionally `fusion.timestamp_alignment.TimestampAligner`):

- `FeatureBuilder.process_video(video_path, ...)` — Phase 2A baseline (metadata, sampled frames, scenes, Whisper transcript) with opt-in flags `include_audio_intelligence`, `include_visual_intelligence`, `include_nlp_intelligence`, and `include_timestamp_alignment`.
- `FeatureBuilder.process_audio(audio_path, ...)` — Phase 2B audio intelligence + optional Whisper + optional Phase 2D NLP.
- `FeatureBuilder.process_visual(frame_paths, ...)` — Phase 2C visual intelligence over existing frames.
- `FeatureBuilder.process_nlp(transcript_segments, ocr_records=...)` — Phase 2D NLP intelligence over existing transcript/OCR records.
- `FeatureBuilder.build(records, media_id=...)` — Returns a JSON-serializable bundle (`schema_version="2a.1"`, `media_id`, `built_at`, `record_count`, `modalities`, `modules`, `by_modality`, modality summary keys, `aligned_windows`, and full provenance-carrying `records`).

**Missing dependency / missing weight behavior:** Missing optional Python packages raise `DependencyNotAvailableError`; missing local model weights raise `ModelLoadError`; invalid or empty media inputs raise `MediaInputError`. No placeholder or fabricated inference outputs are ever returned.

---

## 5. Running Validation & Tests

Run from `ai-engine/`:

```bash
python -m ruff check .
python -m ruff format --check .
python -m mypy .
python -m pytest -q
python -m compileall -q .
python -m pip check
```

Conditional real-model integration tests automatically skip when their corresponding optional library or local model weight files are absent.
