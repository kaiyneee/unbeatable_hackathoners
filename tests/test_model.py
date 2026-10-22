from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pipeline import model as module
from pipeline.model import EvalResult, HoldoutEvaluator, blend_evaluations, default_configs, is_better


def task_data(classification=False, n=90):
    rng = np.random.default_rng(10)
    x = rng.normal(size=n + 12)
    frame = pd.DataFrame({"id": np.arange(n + 12), "x": x,
                          "category": np.where(x > 0, "positive", "negative")})
    train = frame.iloc[:n].copy()
    train["target"] = np.where(x[:n] > 0, "yes", "no") if classification else x[:n] * 2 + rng.normal(0, 0.1, n)
    return SimpleNamespace(train=train, test=frame.iloc[n:].copy(), feature_cols=["x", "category"],
                           cat_cols=["category"], num_cols=["x"], id_col="id", target_col="target",
                           task_type="multiclass" if classification else "regression",
                           needs_proba=classification, eval_metric="macro_f1" if classification else "rmse")


def result(score, folds):
    return EvalResult(score, "rmse", -score, lambda _: np.zeros(1), fold_scores=folds)


@pytest.mark.parametrize("lgb_available,cat_available,expected", [
    (True, True, "lgbm"), (True, False, "lgbm"),
    (False, True, "catboost"), (False, False, "histgb"),
])
def test_default_backend_prefers_fast_lightgbm_core(monkeypatch, lgb_available, cat_available, expected):
    monkeypatch.setattr(module, "_HAS_LGBM", lgb_available)
    monkeypatch.setattr(module, "_HAS_CATBOOST", cat_available)
    _, config = default_configs("multiclass", "macro_f1")
    assert config["backend"] == expected
    assert config["n_estimators"] == 600
    assert config["num_leaves"] == 31


def test_backend_fallback_records_the_actual_model_and_encoding(monkeypatch):
    monkeypatch.setattr(module, "_HAS_LGBM", False)
    monkeypatch.setattr(module, "_HAS_CATBOOST", False)
    monkeypatch.setenv("FULL_REFIT", "0")
    monkeypatch.setenv("ML_THREADS", "2")
    task = task_data()
    features, config = default_configs(task.task_type, task.eval_metric)
    config.update(backend="catboost", n_estimators=10)
    ev = HoldoutEvaluator(task).evaluate(features, config)
    assert ev.model_config["backend"] == "histgb"
    assert ev.feature_config["cat_encoding"] == "ordinal"
    assert ev.diagnostics["backend"] == "histgb"
    # Reproducible result metadata must not mutate the caller's hypothesis.
    assert config["backend"] == "catboost"
    assert features["cat_encoding"] == "native"


def test_acceptance_never_replaces_better_aggregate_rmse():
    old_rmse = np.array([2, 2, 2, 2, 10])
    new_rmse = np.array([1, 1, 1, 1, 11])
    old = result(-np.sqrt(np.mean(old_rmse ** 2)), list(-old_rmse))
    new = result(-np.sqrt(np.mean(new_rmse ** 2)), list(-new_rmse))
    assert not is_better(new, old)


def test_acceptance_handles_mismatched_fold_counts_and_nan():
    assert is_better(result(-1, [-1, -1]), result(-2, [-2, -2, -2]))
    assert not is_better(result(float("nan"), []), result(-1, []))
    assert not is_better(result(-1, [-1, -3]), result(-2, [-2, -2]))


def test_future_period_uses_expanding_time_without_future_training_rows(monkeypatch):
    monkeypatch.setenv("VALIDATION_MODE", "auto")
    task = task_data(n=100)
    task.train["Year_Factor"] = np.repeat([1, 2, 3, 4, 5], 20)
    task.test["Year_Factor"] = 6
    task.feature_cols.append("Year_Factor")
    task.num_cols.append("Year_Factor")
    evaluator = HoldoutEvaluator(task)
    assert evaluator.validation["strategy"] == "expanding_time"
    assert evaluator.oof_mask.sum() == 60
    for train, valid in evaluator.folds:
        assert task.train.iloc[train].Year_Factor.max() < task.train.iloc[valid].Year_Factor.min()


def test_unknown_validation_mode_raises_clear_error(monkeypatch):
    monkeypatch.setenv("VALIDATION_MODE", "temporla")
    with pytest.raises(ValueError, match="Unknown VALIDATION_MODE='temporla'"):
        HoldoutEvaluator(task_data())


@pytest.mark.parametrize("mode", ["time", "temporal"])
def test_explicit_temporal_validation_mode_rejects_overlapping_periods(monkeypatch, mode):
    monkeypatch.setenv("VALIDATION_MODE", mode)
    task = task_data(n=100)
    task.train["Year_Factor"] = np.repeat([1, 2, 3, 4, 5], 20)
    task.test["Year_Factor"] = 5
    task.feature_cols.append("Year_Factor")
    task.num_cols.append("Year_Factor")
    with pytest.raises(ValueError, match="every test period strictly later"):
        HoldoutEvaluator(task)


def test_auto_validation_mode_still_allows_overlapping_periods(monkeypatch):
    monkeypatch.setenv("VALIDATION_MODE", "auto")
    task = task_data(n=100)
    task.train["Year_Factor"] = np.repeat([1, 2, 3, 4, 5], 20)
    task.test["Year_Factor"] = 5
    task.feature_cols.append("Year_Factor")
    task.num_cols.append("Year_Factor")
    evaluator = HoldoutEvaluator(task)
    assert evaluator.validation["strategy"] == "random"


def test_duplicate_rows_stay_in_one_fold(monkeypatch):
    monkeypatch.setenv("VALIDATION_MODE", "auto")
    task = task_data(classification=True)
    task.train.loc[1:20, ["x", "category"]] = task.train.loc[0, ["x", "category"]].to_numpy()
    evaluator = HoldoutEvaluator(task)
    assert evaluator.validation["strategy"] == "grouped_duplicates"
    hashes = pd.util.hash_pandas_object(task.train[task.feature_cols], index=False).to_numpy()
    for train, valid in evaluator.folds:
        assert not set(hashes[train]) & set(hashes[valid])


def test_daily_timestamp_uses_chronological_blocks(monkeypatch):
    monkeypatch.setenv("VALIDATION_MODE", "auto")
    task = task_data(n=300)
    dates = pd.date_range("2024-01-01", periods=312, freq="D").astype(str)
    task.train["event_date"] = dates[:300]
    task.test["event_date"] = dates[300:]
    task.feature_cols.append("event_date")
    task.cat_cols.append("event_date")
    evaluator = HoldoutEvaluator(task)
    assert evaluator.validation["strategy"] == "expanding_time"
    assert evaluator.oof_mask.sum() == 225
    for train, valid in evaluator.folds:
        assert len(valid) == 75
        assert task.train.iloc[train].event_date.max() < task.train.iloc[valid].event_date.min()


def test_small_classes_reduce_stratified_folds(monkeypatch):
    monkeypatch.setenv("VALIDATION_MODE", "random")
    task = task_data(classification=True)
    task.train["target"] = ["rare"] * 2 + ["major"] * (len(task.train) - 2)
    evaluator = HoldoutEvaluator(task, n_splits=5)
    assert evaluator.validation["strategy"] == "stratified"
    assert len(evaluator.folds) == 2


def test_deadline_rejects_experiment_before_training():
    task = task_data()
    evaluator = HoldoutEvaluator(task, seconds_left=lambda: 0)
    features, config = default_configs("regression", "rmse")
    with pytest.raises(TimeoutError):
        evaluator.evaluate(features, config)


@pytest.mark.parametrize("backend", ["histgb", "catboost"])
def test_deadline_interrupts_training_callbacks(backend, monkeypatch):
    if backend == "catboost" and not module._HAS_CATBOOST:
        pytest.skip("CatBoost runtime unavailable")
    monkeypatch.setenv("ML_THREADS", "2")
    checks = [0]
    def remaining():
        checks[0] += 1
        return 100 if checks[0] < 6 else 0
    task = task_data()
    features, config = default_configs("regression", "rmse")
    config.update(backend=backend, n_estimators=100)
    evaluator = HoldoutEvaluator(task, seconds_left=remaining)
    with pytest.raises(TimeoutError):
        evaluator.evaluate(features, config)


@pytest.mark.parametrize("backend", ["histgb", "lgbm", "catboost"])
@pytest.mark.parametrize("classification", [False, True])
def test_backend_oof_predictions_and_cached_test(monkeypatch, backend, classification):
    if backend == "lgbm" and not module._HAS_LGBM:
        pytest.skip("LightGBM runtime unavailable")
    if backend == "catboost" and not module._HAS_CATBOOST:
        pytest.skip("CatBoost runtime unavailable")
    monkeypatch.setenv("FULL_REFIT", "0")
    monkeypatch.setenv("ML_THREADS", "2")
    task = task_data(classification)
    features, config = default_configs(task.task_type, task.eval_metric)
    config.update(backend=backend, n_estimators=30, depth=4, num_leaves=15, min_child_samples=5)
    evaluator = HoldoutEvaluator(task, n_splits=3)
    evaluated = evaluator.evaluate(features, config)
    assert np.isfinite(evaluated.score)
    assert evaluated.oof_mask.all()
    assert np.isfinite(evaluated.oof_predictions).all()
    assert evaluated.test_predictions.shape[0] == len(task.test)
    assert np.isfinite(evaluated.test_predictions).all()
    if classification:
        assert np.allclose(evaluated.test_predictions.sum(axis=1), 1.0)
        assert "per_class" in evaluated.diagnostics
    expected = evaluated.predict_test(task.test)
    actual = evaluated.predict_test(task.test.iloc[::-1].copy())
    assert np.allclose(actual, expected[::-1])


def test_blend_uses_cached_predictions_without_models(monkeypatch):
    task = task_data()
    y = task.train.target.to_numpy()
    mask = np.ones(len(y), dtype=bool)
    folds = np.array_split(np.arange(len(y)), 3)
    def unavailable(_):
        raise AssertionError("Blend must not call a fitted model")
    common = dict(metric_name="rmse", predict_test=unavailable, oof_mask=mask, fold_indices=folds,
                  y_true=y, task=task, test_predictions=np.zeros(len(task.test)))
    first = EvalResult(score=-1, metric_value=1, oof_predictions=y + 1, **common)
    second = EvalResult(score=-1, metric_value=1, oof_predictions=y - 1, **common)
    blended = blend_evaluations(first, second)
    assert blended.metric_value < 1e-12
    assert blended.predict_test(task.test).shape == (len(task.test),)
    assert blended.model_config["backend"] == "blend"
    assert "features" in blended.model_config["components"][0]
    assert "model" in blended.model_config["components"][0]


def test_temporal_oof_metric_ignores_unvalidated_early_rows(monkeypatch):
    monkeypatch.setenv("FULL_REFIT", "0")
    task = task_data(n=100)
    task.train["period"] = np.repeat([1, 2, 3, 4, 5], 20)
    task.test["period"] = 6
    task.feature_cols.append("period")
    task.num_cols.append("period")
    evaluator = HoldoutEvaluator(task, n_splits=2)
    features, config = default_configs("regression", "rmse")
    config.update(backend="histgb", n_estimators=10)
    ev = evaluator.evaluate(features, config)
    assert np.isnan(ev.oof_predictions[~ev.oof_mask]).all()
    expected = np.sqrt(np.mean((ev.y_true[ev.oof_mask] - ev.oof_predictions[ev.oof_mask]) ** 2))
    assert ev.metric_value == pytest.approx(expected)
