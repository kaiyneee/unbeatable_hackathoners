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


def test_partial_class_weights_use_only_supplied_training_counts():
    weights = module._training_class_weights(pd.Series(["major"] * 8 + ["rare"] * 2), 0.5)
    assert weights["rare"] / weights["major"] == pytest.approx(2.0)
    assert weights["major"] == pytest.approx((10 / 16) ** .5)
    assert module._training_class_weights(["a", "b"], 0) is None
    for invalid in (True, -0.1, 1.1, float("nan"), "0.5"):
        with pytest.raises(ValueError):
            module._training_class_weights(["a", "b"], invalid)


@pytest.mark.parametrize("backend", ["lgbm", "histgb", "catboost"])
def test_weight_power_is_supported_without_changing_legacy_balancing(backend, monkeypatch):
    monkeypatch.setenv("ML_THREADS", "1")
    evaluator = HoldoutEvaluator(task_data(True))
    _, config = default_configs("multiclass", "macro_f1")
    config.update(backend=backend, class_weight="balanced")
    legacy = evaluator._weighted_model(backend, config, pd.Series(["a"] * 8 + ["b"] * 2))
    if backend == "catboost":
        assert legacy.get_params()["auto_class_weights"] == "Balanced"
    else:
        assert legacy.get_params()["class_weight"] == "balanced"
    weighted = evaluator._weighted_model(backend, {**config, "class_weight_power": .5},
                                         pd.Series(["a"] * 8 + ["b"] * 2))
    params = weighted.get_params()
    weights = params["class_weights" if backend == "catboost" else "class_weight"]
    rare, major = (1, 0) if backend == "histgb" else ("b", "a")
    assert weights[rare] / weights[major] == pytest.approx(2)
    if backend == "catboost":
        assert "auto_class_weights" not in params


def test_prior_adjustment_aligns_columns_and_preserves_probabilities():
    prediction = np.array([[.8, .2], [.6, .4]])
    adjusted = module._prior_predictions(prediction, [.9, .1], .2)
    assert np.isfinite(adjusted).all()
    assert np.allclose(adjusted.sum(axis=1), 1)
    assert np.all(adjusted[:, 1] > prediction[:, 1])
    assert np.allclose(module._prior_predictions(adjusted, [.9, .1], -.2), prediction)
    with pytest.raises(ValueError):
        module._prior_predictions(prediction, [.9], .2)


def test_prior_keeps_rare_class_ratios_when_unnormalized_weight_exceeds_one():
    prediction = np.array([[.35, .25, .40]])
    prior = np.array([.98, .01, .01])
    weighted = prediction / np.sqrt(prior)
    adjusted = module._prior_predictions(prediction, prior, .5)
    assert np.allclose(adjusted, weighted / weighted.sum(axis=1, keepdims=True))
    assert adjusted.argmax(axis=1).tolist() == [2]
    assert np.isclose(adjusted[0, 2] / adjusted[0, 1], .40 / .25)
    assert np.allclose(module._prior_predictions(adjusted, prior, -.5), prediction)


@pytest.mark.parametrize("backend", ["lgbm", "catboost", "histgb"])
def test_real_backend_fits_with_power_weights_and_prior(backend, monkeypatch):
    monkeypatch.setenv("FULL_REFIT", "0")
    monkeypatch.setenv("ML_THREADS", "1")
    task = task_data(True)
    features, config = default_configs("multiclass", "macro_f1")
    config.update(backend=backend, n_estimators=15, depth=4, min_child_samples=3,
                  class_weight="balanced", class_weight_power=.5, decision_prior_beta=.2)
    result = HoldoutEvaluator(task).evaluate(features, config)
    assert np.isfinite(result.metric_value)
    assert np.allclose(result.test_predictions.sum(axis=1), 1)
    assert result.diagnostics["class_weight_power"] == .5
    assert result.diagnostics["decision_prior_beta"] == .2


def test_cached_prior_matches_direct_fold_execution_without_retraining(monkeypatch):
    monkeypatch.setenv("FULL_REFIT", "0")
    monkeypatch.setenv("ML_THREADS", "1")
    task = task_data(True, n=120)
    evaluator = HoldoutEvaluator(task)
    features, config = default_configs("multiclass", "macro_f1")
    config.update(n_estimators=20, min_child_samples=3, class_weight_power=.5)
    base = evaluator.evaluate(features, config)
    direct = evaluator.evaluate(features, {**config, "decision_prior_beta": .2})
    monkeypatch.setattr(evaluator, "_fit", lambda *a, **k: pytest.fail("Cached prior must not fit any model"))
    adjusted = evaluator.apply_decision_prior(base, .2)
    assert np.allclose(adjusted.oof_predictions, direct.oof_predictions)
    assert np.allclose(adjusted.test_predictions, direct.test_predictions)
    assert adjusted.metric_value == pytest.approx(direct.metric_value)
    assert adjusted.model_config["decision_prior_beta"] == .2
    assert np.allclose(base.oof_predictions, evaluator.apply_decision_prior(adjusted, 0).oof_predictions)
    assert "decision_prior_beta" not in base.model_config
    for prior, (train, _) in zip(base.training_class_priors, evaluator.folds):
        expected = evaluator.y.iloc[train].value_counts(normalize=True)
        assert np.allclose(prior, [expected.get(c, 0) for c in evaluator.classes])


def test_cached_prior_preserves_full_refit_mix_and_cache_bound(monkeypatch):
    monkeypatch.setenv("FULL_REFIT", "1")
    monkeypatch.setenv("ML_THREADS", "1")
    task = task_data(True, n=120)
    evaluator = HoldoutEvaluator(task)
    features, config = default_configs("multiclass", "macro_f1")
    config.update(n_estimators=15, min_child_samples=3)
    base = evaluator.evaluate(features, config)
    assert base.refit_test_predictions is not None
    direct = evaluator.evaluate(features, {**config, "decision_prior_beta": -.2})
    adjusted = evaluator.apply_decision_prior(base, -.2)
    assert np.allclose(adjusted.test_predictions, direct.test_predictions)
    monkeypatch.setattr(module, "_MAX_PRIOR_CACHE_BYTES", 0)
    uncached = evaluator.evaluate(features, config)
    assert not uncached.fold_test_predictions
    with pytest.raises(ValueError, match="cached single classifier"):
        evaluator.apply_decision_prior(uncached, .2)


def test_class_coefficients_are_rejected_for_regression_and_invalid_values(monkeypatch):
    evaluator = HoldoutEvaluator(task_data())
    features, config = default_configs("regression", "rmse")
    for key in ("class_weight_power", "decision_prior_beta"):
        with pytest.raises(ValueError, match="only to classification"):
            evaluator.evaluate(features, {**config, key: 0})
    evaluator = HoldoutEvaluator(task_data(True))
    features, config = default_configs("multiclass", "macro_f1")
    for value in (True, float("nan"), .6, -.6, "0.2"):
        with pytest.raises(ValueError, match="decision_prior_beta"):
            evaluator.evaluate(features, {**config, "decision_prior_beta": value})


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


def positive_regression_task():
    task = task_data(n=120)
    task.train["target"] = np.maximum(0, task.train["x"] * 2 + 2)
    assert (task.train.target == 0).any() and (task.train.target > 0).any()
    return task


def test_real_tweedie_fits_zero_including_targets_and_full_refit_without_mutating_hypothesis(monkeypatch):
    if not module._HAS_LGBM:
        pytest.skip("LightGBM runtime unavailable")
    monkeypatch.setenv("ML_THREADS", "1")
    monkeypatch.setenv("FULL_REFIT", "1")
    task = positive_regression_task()
    features, config = default_configs("regression", "rmse")
    config.update(backend="lgbm", objective="tweedie", n_estimators=30,
                  num_leaves=7, min_child_samples=3)
    original_config = config.copy()
    evaluator = HoldoutEvaluator(task)
    fitted_parameters = []
    original_fit = evaluator._fit

    def recording_fit(model, *args, **kwargs):
        fitted_parameters.append(model.get_params())
        return original_fit(model, *args, **kwargs)

    monkeypatch.setattr(evaluator, "_fit", recording_fit)
    evaluated = evaluator.evaluate(features, config)
    assert len(fitted_parameters) == 4  # Three validation fits and the all-data refit.
    assert all(p["objective"] == "tweedie" and p["tweedie_variance_power"] == 1.7
               and p["metric"] == "rmse" for p in fitted_parameters)
    assert evaluated.diagnostics["full_refit"]
    assert evaluated.model_config["objective"] == "tweedie"
    assert evaluated.model_config["tweedie_variance_power"] == 1.7
    assert evaluated.metric_name == "rmse"
    assert config == original_config and "tweedie_variance_power" not in config
    assert np.isfinite(evaluated.oof_predictions).all()
    assert np.isfinite(evaluated.test_predictions).all()
    assert (evaluated.oof_predictions >= 0).all() and (evaluated.test_predictions >= 0).all()
    assert np.allclose(evaluated.predict_test(task.test.iloc[::-1]), evaluated.test_predictions[::-1])


@pytest.mark.parametrize("value", [True, "1.7", None, float("nan"), float("inf"), 1.0, 2.0])
def test_tweedie_rejects_invalid_likelihood_coefficients_before_fit(monkeypatch, value):
    evaluator = HoldoutEvaluator(positive_regression_task())
    features, config = default_configs("regression", "rmse")
    config.update(backend="lgbm", objective="tweedie", tweedie_variance_power=value)
    monkeypatch.setattr(evaluator, "_fit", lambda *a, **k: pytest.fail("Invalid coefficient must not train"))
    with pytest.raises(ValueError, match="tweedie_variance_power"):
        evaluator.evaluate(features, config)


@pytest.mark.parametrize("targets", [np.zeros(120), np.full(120, -1.0),
                                     np.r_[np.nan, np.ones(119)], np.r_[np.inf, np.ones(119)]])
def test_tweedie_rejects_invalid_target_support_before_fit(monkeypatch, targets):
    task = positive_regression_task()
    task.train["target"] = targets
    evaluator = HoldoutEvaluator(task)
    features, config = default_configs("regression", "rmse")
    config.update(backend="lgbm", objective="tweedie")
    monkeypatch.setattr(evaluator, "_fit", lambda *a, **k: pytest.fail("Invalid targets must not train"))
    with pytest.raises(ValueError, match="finite, nonnegative targets"):
        evaluator.evaluate(features, config)


@pytest.mark.parametrize("backend", ["catboost", "histgb"])
def test_tweedie_does_not_silently_change_objective_on_other_backends(monkeypatch, backend):
    evaluator = HoldoutEvaluator(positive_regression_task())
    features, config = default_configs("regression", "rmse")
    config.update(backend=backend, objective="tweedie")
    monkeypatch.setattr(evaluator, "_fit", lambda *a, **k: pytest.fail("Unsupported backend must not train"))
    with pytest.raises(ValueError, match="requires the available LightGBM"):
        evaluator.evaluate(features, config)


def test_tweedie_rejects_unavailable_lightgbm_and_unsupported_task_or_transform(monkeypatch):
    features, config = default_configs("regression", "rmse")
    config.update(backend="lgbm", objective="tweedie")
    evaluator = HoldoutEvaluator(positive_regression_task())
    monkeypatch.setattr(evaluator, "_fit", lambda *a, **k: pytest.fail("Invalid request must not train"))
    with pytest.raises(ValueError, match="target_transform='none'"):
        evaluator.evaluate(features, {**config, "target_transform": "log1p"})
    with pytest.raises(ValueError, match="only to regression"):
        HoldoutEvaluator(task_data(True)).evaluate(features, config)
    monkeypatch.setattr(module, "_HAS_LGBM", False)
    with pytest.raises(ValueError, match="fallback is not supported"):
        evaluator.evaluate(features, config)


def test_tweedie_preserves_training_deadline_callback(monkeypatch):
    if not module._HAS_LGBM:
        pytest.skip("LightGBM runtime unavailable")
    monkeypatch.setenv("ML_THREADS", "1")
    monkeypatch.setenv("FULL_REFIT", "0")
    checks = [0]

    def remaining():
        checks[0] += 1
        return 100 if checks[0] < 8 else 0

    features, config = default_configs("regression", "rmse")
    config.update(backend="lgbm", objective="tweedie", n_estimators=100, min_child_samples=3)
    with pytest.raises(TimeoutError, match="deadline"):
        HoldoutEvaluator(positive_regression_task(), seconds_left=remaining).evaluate(features, config)
    assert checks[0] >= 8


def test_tweedie_factory_has_explicit_objective_power_and_rmse_metric():
    if not module._HAS_LGBM:
        pytest.skip("LightGBM runtime unavailable")
    cfg = {"objective": "tweedie", "tweedie_variance_power": 1.99}
    params = module._build_lgbm("regression", 1, cfg).get_params()
    assert params["objective"] == "tweedie" and params["tweedie_variance_power"] == 1.99
    assert params["metric"] == "rmse" and cfg == {"objective": "tweedie", "tweedie_variance_power": 1.99}
    assert module._build_lgbm("regression", 1, {**cfg, "tweedie_variance_power": 1.01}).get_params()["tweedie_variance_power"] == 1.01
    ordinary = module._build_lgbm("regression", 1, {"objective": "regression"}).get_params()
    assert ordinary["objective"] == "regression" and "tweedie_variance_power" not in ordinary
