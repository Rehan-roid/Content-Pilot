"""Tests for the ML engine: models, training, data, evaluation, experiments."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime, timedelta

import pytest
from ml_engine.creator_baselines.baseline import compute_baseline
from ml_engine.datasets.prepare import parse_timestamp, prepare_records
from ml_engine.datasets.split_by_creator_time import split_by_creator_time
from ml_engine.datasets.validate import validate_records
from ml_engine.evaluation import metrics
from ml_engine.evaluation.backtesting import rolling_origin_backtest
from ml_engine.evaluation.calibration import (
    IsotonicCalibrator,
    PlattScaler,
    expected_calibration_error,
)
from ml_engine.evaluation.leakage_checks import check_forbidden_features, run_all
from ml_engine.evaluation.live_accuracy import Observation, summarise
from ml_engine.experimentation.ab_statistics import (
    normal_cdf,
    normal_ppf,
    required_sample_size,
    two_proportion_ztest,
    welch_ttest,
)
from ml_engine.experimentation.sequential_test import SequentialABTest
from ml_engine.explainability.shap_analysis import explain_model_prediction, shapley_values
from ml_engine.features.training_feature_builder import (
    has_hook_line,
    jaccard,
    retention_windows,
    script_windows,
    starts_with_greeting,
)
from ml_engine.inference.predict import Predictor
from ml_engine.models.clip_scoring_model import duration_fit
from ml_engine.models.performance_model import PerformanceModel
from ml_engine.models.quality_model import QualityModel
from ml_engine.models.retention_model import RetentionModel, predict_curve
from ml_engine.registry.model_registry import ModelCard, ModelRegistry
from ml_engine.training.train import load_config, train_model
from ml_engine.training.trainer import LogisticClassifier, RidgeRegressor, solve_linear_system

T0 = datetime(2025, 1, 1, tzinfo=UTC)


def synthetic_raw(n_creators: int = 8, per_creator: int = 40, seed: int = 0) -> list[dict]:
    """Videos whose view multiple depends on the first two performance features."""
    rng = random.Random(seed)
    rows = []
    for c in range(n_creators):
        base = 10 ** rng.uniform(3, 5)
        for i in range(per_creator):
            feats = {s.name: rng.uniform(s.lo, s.hi) for s in PerformanceModel.features}
            signal = 0.0
            for s in PerformanceModel.features[:2]:
                n = (feats[s.name] - s.lo) / (s.hi - s.lo)
                signal += 1.5 * (n - 0.5) * (1 if s.weight >= 0 else -1)
            rows.append(
                {
                    "creator_id": f"c{c}",
                    "video_id": f"c{c}v{i}",
                    "published_at": (T0 + timedelta(days=3 * i, hours=c)).isoformat(),
                    "features": feats,
                    "outcomes": {"views": base * 2 ** (signal + rng.gauss(0, 0.2))},
                    "niche": "tech",
                }
            )
    return rows


# ---- trainer -----------------------------------------------------------------


def test_solve_linear_system():
    assert solve_linear_system([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0]) == pytest.approx([0.8, 1.4])


def test_ridge_recovers_linear_relation():
    rows = [{"a": float(i), "b": float(i % 3)} for i in range(50)]
    y = [2 * r["a"] - r["b"] + 1 for r in rows]
    model = RidgeRegressor(alpha=1e-6).fit(rows, y, ["a", "b"])
    assert model.predict({"a": 10.0, "b": 1.0}) == pytest.approx(20.0, abs=0.05)
    clone = RidgeRegressor.from_dict(model.to_dict())
    assert clone.predict({"a": 3.0, "b": 0.0}) == pytest.approx(model.predict({"a": 3.0, "b": 0.0}))


def test_logistic_separates_classes():
    rows = [{"x": float(i)} for i in range(-20, 21) if i]
    labels = [1 if r["x"] > 0 else 0 for r in rows]
    clf = LogisticClassifier(alpha=0.1).fit(rows, labels, ["x"])
    assert clf.predict_proba({"x": 10.0}) > 0.9
    assert clf.predict_proba({"x": -10.0}) < 0.1


# ---- models ------------------------------------------------------------------


def test_prediction_has_reasons_and_bounds():
    pred = QualityModel().predict({"resolution_height": 1080, "has_audio": 1, "audio_noise": 0.05})
    assert 0 <= pred.value <= 1
    assert pred.lower <= pred.value <= pred.upper
    assert pred.reasons and pred.contributions
    assert "fps" in pred.missing_features
    assert 0 < pred.confidence < 1


def test_better_inputs_score_higher():
    good = QualityModel().predict(
        {"resolution_height": 2160, "has_audio": 1, "audio_noise": 0.0, "silence_ratio": 0.05}
    )
    bad = QualityModel().predict(
        {"resolution_height": 240, "has_audio": 0, "audio_noise": 0.9, "silence_ratio": 0.6}
    )
    assert good.value > bad.value


def test_model_round_trip():
    model = QualityModel()
    clone = QualityModel.from_dict(model.to_dict())
    row = {"resolution_height": 720, "has_audio": 1}
    assert clone.predict(row).value == pytest.approx(model.predict(row).value)


def test_retention_curve_is_monotone_and_flags_hurt():
    model = RetentionModel()
    plain = [{"start_s": i * 10.0, "end_s": i * 10.0 + 10} for i in range(12)]
    curve = predict_curve(model, plain)
    values = [v for _, v in curve.points]
    assert values[0] == pytest.approx(1.0)
    assert all(b <= a + 1e-9 for a, b in zip(values, values[1:], strict=False))
    assert curve.label == "predicted"
    flagged = [dict(w, static_visual=1, silence_share=0.8) for w in plain]
    assert predict_curve(model, flagged).avg_view_fraction < curve.avg_view_fraction


def test_duration_fit_sweet_spot():
    assert duration_fit(40) == pytest.approx(1.0)
    assert duration_fit(5) < duration_fit(25)
    assert duration_fit(300) < duration_fit(55)


def test_predictor_falls_back_to_priors(tmp_path):
    predictor = Predictor(ModelRegistry(tmp_path))
    assert predictor.predict("quality_model", {"has_audio": 1}).model_id == "quality_model"
    assert "retention_model" in predictor.versions()


# ---- datasets ----------------------------------------------------------------


def test_parse_timestamp_requires_offset():
    assert parse_timestamp("2025-01-01T00:00:00Z").tzinfo is not None
    with pytest.raises(ValueError):
        parse_timestamp("2025-01-01T00:00:00")


def test_prepare_targets_use_only_earlier_videos():
    raw = [
        {
            "creator_id": "a",
            "video_id": str(i),
            "published_at": (T0 + timedelta(days=i)).isoformat(),
            "outcomes": {"views": v},
        }
        for i, v in enumerate([100, 100, 100, 400, 50])
    ]
    recs = {r.video_id: r for r in prepare_records(raw, min_history=3)}
    assert "log2_view_ratio" not in recs["2"].targets
    assert recs["3"].targets["log2_view_ratio"] == pytest.approx(2.0)
    assert recs["3"].targets["beat_baseline"] == 1.0
    # median of the four earlier videos is 100; video 4 never sees itself
    assert recs["4"].targets["log2_view_ratio"] == pytest.approx(-1.0)


def test_validate_flags_bad_rows():
    report = validate_records([{"creator_id": "a", "video_id": "1", "published_at": "not-a-date"}])
    assert report.errors


def test_split_has_no_leakage():
    records = prepare_records(synthetic_raw())
    split = split_by_creator_time(records)
    assert split.train and split.test_future
    assert run_all(split.train, split.test_future, target="log2_view_ratio").ok
    train_creators = {r.creator_id for r in split.train}
    assert not train_creators & {r.creator_id for r in split.test_new_creators}
    assert max(r.published_at for r in split.train) <= min(
        r.published_at for r in split.test_future
    )


def test_forbidden_features_detected():
    assert check_forbidden_features(["views", "resolution_height"])
    assert not check_forbidden_features(["resolution_height"])


def test_baseline_shrinks_small_history_toward_niche():
    hist = [{"views": 1000, "published_at": f"2025-01-0{i}T00:00:00Z"} for i in range(1, 4)]
    b = compute_baseline("a", hist, niche_prior_views=10_000)
    assert 1000 < b.median_views < 10_000
    assert b.view_multiple(b.median_views * 2) == pytest.approx(2.0)
    assert b.percentile_band(b.median_views * 100) == "above typical"


# ---- training ----------------------------------------------------------------


def test_backtest_and_train(tmp_path):
    records = prepare_records(synthetic_raw())
    report = rolling_origin_backtest(
        records, PerformanceModel, target="log2_view_ratio", n_folds=3, min_train=30
    )
    assert report.folds
    registry = ModelRegistry(tmp_path)
    outcome = train_model(
        "performance_model", records, load_config(), registry=registry, version="t1"
    )
    assert outcome.leakage.ok
    assert outcome.reason
    if outcome.registered:
        assert registry.list_versions("performance_model") == ["t1"]
        assert registry.load_latest(PerformanceModel) is not None


def test_registry_round_trip(tmp_path):
    reg = ModelRegistry(tmp_path)
    reg.register(QualityModel(), ModelCard(model_id="quality_model", version="v1", n_samples=3))
    model, card = reg.load(QualityModel, "v1")
    assert card.n_samples == 3
    assert isinstance(model, QualityModel)


# ---- evaluation --------------------------------------------------------------


def test_metrics():
    assert metrics.mae([1, 2], [2, 2]) == pytest.approx(0.5)
    assert metrics.rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert metrics.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert metrics.auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([3, 2, 1], 3) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([1, 2, 3], 3) < 1.0
    assert metrics.directional_accuracy([1, -1], [0.5, 0.5]) == pytest.approx(0.5)


def test_isotonic_calibration_reduces_error():
    rng = random.Random(1)
    probs = [rng.random() for _ in range(400)]
    labels = [1 if rng.random() < p**2 else 0 for p in probs]  # overconfident scores
    iso = IsotonicCalibrator().fit(probs, labels)
    calibrated = [iso.transform(p) for p in probs]
    assert expected_calibration_error(calibrated, labels) < expected_calibration_error(
        probs, labels
    )
    platt = PlattScaler().fit(probs, labels)
    assert 0 < platt.transform(0.5) < 1


def test_live_accuracy_summary():
    obs = [
        Observation(str(i), "performance_model", 0.5, 0.4, T0 + timedelta(days=i))
        for i in range(10)
    ]
    assert summarise(obs)["performance_model"]["mae"] == pytest.approx(0.1)


# ---- explainability & experiments --------------------------------------------


def test_shapley_values_exact_for_additive_function():
    phi = shapley_values(
        lambda r: 2 * r["a"] + 3 * r["b"], {"a": 1.0, "b": 1.0}, {"a": 0.0, "b": 0.0}
    )
    assert phi == pytest.approx({"a": 2.0, "b": 3.0})


def test_model_shapley_sums_to_prediction_gap():
    model = QualityModel()
    raw = {"resolution_height": 2160, "has_audio": 1}
    phi = explain_model_prediction(model, raw)
    neutral = model.predict({s.name: None for s in model.features}).value
    assert sum(phi.values()) == pytest.approx(model.predict(raw).value - neutral, abs=0.05)


def test_ab_statistics():
    assert normal_cdf(0) == pytest.approx(0.5)
    assert normal_ppf(0.975) == pytest.approx(1.959964, abs=1e-4)
    res = two_proportion_ztest(500, 10_000, 600, 10_000)
    assert res.significant and res.winner == "B"
    assert not welch_ttest([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]).significant
    assert required_sample_size(0.05, 0.1) > 1000


def test_sequential_test_stops_on_clear_winner():
    test = SequentialABTest(alpha=0.05, tau=0.02)
    test.update(300, 5000, 450, 5000)
    assert test.decided and test.leader == "B"


# ---- features ----------------------------------------------------------------


def test_text_helpers():
    assert starts_with_greeting("Hey guys, welcome back")
    assert has_hook_line("Why do rockets explode?")
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_script_windows_cover_script():
    script = " ".join(["Rockets burn fuel fast."] * 75)  # 300 words
    wins, duration = script_windows(script, title="test", words_per_minute=150)
    assert duration == pytest.approx(120, abs=10)
    assert wins[0]["start_s"] == 0
    assert wins[-1]["end_s"] == pytest.approx(duration, abs=10)


def test_retention_windows_flag_intro_and_static():
    summary = {
        "duration_seconds": 60,
        "window_seconds": 10,
        "has_audio": True,
        "visual_motion_windows": [0.05] * 6,
        "audio_rms_windows": [0.05] * 6,
        "static_stretch_windows": [(30, 50)],
        "transcript_segments": [
            {"start_seconds": 0, "end_seconds": 10, "text": "Hey guys welcome back"}
        ],
    }
    wins = retention_windows(summary, title="Rockets")
    assert wins[0]["is_intro"] == 1
    assert wins[3]["static_visual"] > 0
