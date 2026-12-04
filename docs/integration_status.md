# Integration status — M1 → M2 → M3 → M4

The pipeline below is wired end to end and was exercised against a running
backend and frontend, not only in unit tests.

```
Frontend (M4)  →  Backend API (M3)  →  M1 extraction  →  M2 scoring  →  M3 persistence  →  Frontend (M4)
   React/TS        FastAPI + jobs        ai-engine/        intelligence/       SQLAlchemy         results view
                                                          recommendation-engine/
                                                          ml-engine/
```

## How the modules are connected

| Step | Where | Behaviour |
|------|-------|-----------|
| Upload | `POST /api/v1/analysis` (`backend/app/api/routers/media.py`) | Stores the file, creates a `ProcessingJob`, returns `202` with the job id |
| Extraction | `backend/app/features/m1_adapter.py` | Imports `ai-engine/` and returns both the feature summary and the full bundle (schema `2a.1`) |
| Scoring | `backend/app/recommendations/__init__.py` | Resolves M2's `ScoringIntelligence` from `recommendation-engine/ranking/recommendation_ranker.py` |
| Persistence | `run_analysis_job` (`backend/app/services/media_service.py`) | Writes the assessment and the M1 bundle to `processing_jobs.result_json` |
| Results | `GET /api/v1/analysis/{id}` | Returns `overall_score`, `breakdown`, `strengths`, `fixes`, `dropoff` |

The backend no longer falls back to `app/services/engines/scoring_engine.py`
for the normal path. If M2 cannot be imported, `resolve_scoring_intelligence()`
now logs a **warning** naming the reason before degrading, so a silent quality
regression is visible in the logs.

## M2 modules actually invoked by M3

- `intelligence.module_01_content_intelligence.quality_scoring` — five-part rubric
- `intelligence.module_04_packaging_intelligence.*` — title and thumbnail checks
- `intelligence.module_05_retention_intelligence.*` — windows, weak segments, payoff, explanations
- `intelligence.module_07_creator_radar.*` — demand/competition, RPM, topic ranking
- `recommendation-engine.rules.*` + `ranking.*` — recommendations and ordering
- `ml-engine.inference.predict` with `ml-engine.registry.model_registry` — model inference

## Import setup

The engines are imported from the repository, not from a published package:

- `ml-engine/src` is registered as the `ml_engine` package (the mapping declared
  in `ml-engine/pyproject.toml`),
- `intelligence/` and `recommendation-engine/` are added to `sys.path`,
- the same bootstrap serves the running backend and `pytest` (`conftest.py`).

`pip install -e ml-engine` still works; it previously failed because
`pyproject.toml` listed `ml_engine.datasets`, a package that does not exist.

## Models: priors versus trained

`ml-engine/artifacts/registry/` contains a `0.1.0-prior` artifact for
`clip_scoring_model`, `demand_model`, `performance_model`, `quality_model`,
`retention_model` and `suitability_model`, plus two Youniverse-derived
`suitability_model` versions (`0.2.0-youniverse`, `0.3.0-youniverse`).

These are transparent heuristic priors with an optional linear correction; they
are not deep networks and no external service is called. The provenance of the
Youniverse versions is described in `ml-engine/reports/` and
`ml-engine/data/data_cards/`, and those reported metrics were **not** re-run or
re-verified during this integration.

## Supported inputs and known limits

- Video: MP4/MOV/WebM/MKV/AVI/M4V. Script: plain text.
- Missing optional extractors degrade explicitly: without `ffmpeg`,
  `torch`/CLIP, PaddleOCR, YuNet or spaCy, the corresponding M1 stages are
  reported as unavailable and their features are omitted — they are never
  invented.
- Drop-off segments are predicted, not measured: real retention requires
  YouTube Analytics, which the product states in the UI.
- `ai-engine` optional-stage tests are skipped when those dependencies are
  absent (10 skips in this environment).
- A video upload driven from the UI was **not** exercised: the browser tooling
  cannot set a file picker. Video upload was verified through the API with a
  generated 30 s MP4; script review was verified through the UI.

## Job lifecycle

- `POST /api/v1/analysis` and `POST /api/v1/repurposing` store the upload, create a
  `processing_jobs` row at `queued` / `0.05` and answer `202` with the job id.
- The work then runs as a FastAPI background task **inside the API process**: the row moves to
  `processing` / `0.25`, extraction finishes at `0.7`, and the job ends `done` / `1.0` with
  `result_json`. A failure is terminal: `failed` / `1.0` with a message in `error`.
- The uploaded file is deleted in the worker's `finally` block and `input_path` is cleared in
  the same commit, so a row never points at a file that no longer exists.
- A background task does not survive a restart. On startup `reconcile_stale_jobs` marks rows
  left `queued` or `processing` for more than an hour as failed with a retry message,
  instead of letting the UI poll a job no worker will ever finish.
- The frontend polls the job and retries a network failure or a `5xx` up to three times
  before showing an error; retrying is safe because polling is a `GET`.

## Authentication

- `Authorization: Bearer <token>` on the product routes; health stays open. A token is revoked
  by its `jti` in `revoked_tokens`, and Google OAuth codes and states are single-use with an
  expiry.
- In development an anonymous request maps to the seeded demo user
  (`ALLOW_ANONYMOUS_DEMO_USER`). Production forces that off: a request without a token gets
  `401 missing_token` instead of demo data.
- `APP_ENV=production` refuses to start without a real `SECRET_KEY`; the development default
  is never accepted in production.
