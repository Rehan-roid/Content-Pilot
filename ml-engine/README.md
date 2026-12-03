# ml-engine — Member 2 (ML & Analytics)

Custom models, creator baselines, evaluation and experimentation for
CreatorPilot. Importable as `ml_engine` (mapped from `src/`).

```bash
pip install -e ml-engine[dev]
python -m pytest ml-engine/tests
```

## Design

Every model is a **transparent prior** (documented weights over normalised
features) plus an optional **learned correction** (ridge regression on the
residual) fitted from real outcomes. Consequences:

- It works on day one with no training data, and gets sharper as creators
  connect Analytics — exactly the path described in the research doc.
- Every `Prediction` carries exact per-feature contributions, a confidence
  value and an uncertainty band, so the product always shows *why*.
- A learned correction only ships when it passes leakage checks and beats the
  prior in a rolling-origin backtest (`training/train.py`).

| Model | Output | Used by |
|-------|--------|---------|
| `quality_model` | 0-1 audio/visual craft | Content virality breakdown |
| `suitability_model` | 0-1 creator/topic fit | Topic ranking, packaging fit |
| `retention_model` | per-window exit hazard → **predicted** retention curve | Retention module |
| `performance_model` | log2(views / creator median) | Expected-views range |
| `clip_scoring_model` | 0-1 short-clip potential | Repurposing ranking |
| `demand_model` | 0-1 directional demand from proxies | Creator Radar |

## Layout

```
src/datasets/          collect → validate → prepare → split_by_creator_time
src/features/          M1 bundle / backend summary → model rows and retention windows
src/models/            the six models + shared ScoringModel / Prediction contract
src/creator_baselines/ robust per-creator baselines with niche shrinkage
src/training/          ridge + logistic learners (pure Python) and the train CLI
src/inference/         Predictor: registry-aware serving entry point
src/evaluation/        metrics, backtesting, leakage checks, calibration, live accuracy
src/explainability/    Shapley values without the shap dependency
src/experimentation/   A/B statistics and always-valid sequential tests
src/registry/          JSON model registry + model cards
configs/               training configuration
data/                  git-ignored datasets (data cards are committed)
```

## Boundaries

ml-engine never calls an external API (M3 `integrations/` owns that), never
exposes HTTP routes and never calls an LLM. It consumes feature contracts
from M1 and returns predictions to `intelligence/` and `recommendation-engine/`.
