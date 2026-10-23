"""Metric names must preserve the task's definition and submitted values."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as skm

from pipeline.data import discover, write_submission
from pipeline.model import (EvalResult, HoldoutEvaluator, blend_evaluations,
                            default_configs, report_metric, score_higher_better)


def test_balanced_accuracy_and_micro_f1_do_not_become_accuracy_or_macro_f1():
    classes = np.array(["a", "b", "c"])
    actual = np.array(["a"] * 8 + ["b", "c"])
    predicted = np.array(["a"] * len(actual))
    probabilities = np.tile([.98, .01, .01], (len(actual), 1))

    name, value = report_metric(actual, probabilities, "balanced_accuracy", classes)
    assert name == "balanced_accuracy"
    assert value == pytest.approx(1 / 3)
    assert report_metric(actual, probabilities, "micro_f1", classes)[1] == pytest.approx(.8)
    assert report_metric(actual, probabilities, "balanced_accuracy", classes)[1] == pytest.approx(
        skm.balanced_accuracy_score(actual, predicted))
    assert report_metric(actual, probabilities, "micro_f1", classes)[1] != pytest.approx(
        report_metric(actual, probabilities, "macro_f1", classes)[1])


@pytest.mark.parametrize("positive_first", [False, True])
def test_binary_average_precision_and_trapezoidal_pr_auc_are_distinct(positive_first):
    # AP = 7/12, trapezoidal PR AUC = 5/12, and ROC AUC = 1/2.
    actual = np.array(["negative", "yes", "yes", "negative"])
    positive_scores = np.array([.1, .4, .35, .8])
    classes = np.array(["yes", "negative"] if positive_first else ["negative", "yes"])
    probabilities = np.column_stack([positive_scores if label == "yes" else 1 - positive_scores
                                     for label in classes])

    assert report_metric(actual, probabilities, "average_precision", classes)[1] == pytest.approx(7 / 12)
    assert report_metric(actual, probabilities, "pr_auc", classes)[1] == pytest.approx(5 / 12)
    assert report_metric(actual, probabilities, "roc_auc", classes)[1] == pytest.approx(.5)
    for metric in ("average_precision", "pr_auc"):
        name, value = report_metric(actual, probabilities, metric, classes)
        assert name == metric
        assert score_higher_better(actual, probabilities, metric, classes) == value


def test_multiclass_precision_recall_metrics_use_macro_one_vs_rest():
    classes = np.array(["a", "b", "c"])
    actual = np.array(["a", "a", "a", "b", "c", "c"])
    probabilities = np.array([[.8, .1, .1], [.5, .4, .1], [.1, .6, .3],
                              [.6, .3, .1], [.2, .5, .3], [.1, .2, .7]])
    indicators = np.column_stack([actual == label for label in classes])
    expected_ap = skm.average_precision_score(indicators, probabilities, average="macro")
    expected_pr_areas = []
    for index, label in enumerate(classes):
        precision, recall, _ = skm.precision_recall_curve(actual == label, probabilities[:, index])
        expected_pr_areas.append(skm.auc(recall, precision))

    assert report_metric(actual, probabilities, "average_precision", classes)[1] == pytest.approx(expected_ap)
    assert report_metric(actual, probabilities, "pr_auc", classes)[1] == pytest.approx(np.mean(expected_pr_areas))
    assert expected_ap != pytest.approx(np.mean(expected_pr_areas))


@pytest.mark.parametrize("metric", ["average_precision", "pr_auc"])
def test_precision_recall_scores_have_explicit_empty_positive_support_policy(metric):
    probabilities = np.tile([.7, .3], (3, 1))
    classes = np.array(["negative", "yes"])
    assert report_metric(["negative"] * 3, probabilities, metric, classes)[1] == 0
    assert report_metric(["yes"] * 3, probabilities, metric, classes)[1] == 1
    # A global class missing from a multiclass validation fold contributes zero.
    classes = np.array(["a", "b", "c"])
    probabilities = np.array([[.8, .1, .1], [.1, .8, .1]])
    assert report_metric(["a", "b"], probabilities, metric, classes)[1] == pytest.approx(2 / 3)


def rmsle_task(directory):
    pd.DataFrame({"id": range(12), "x": np.arange(12, dtype=float),
                  "target": np.arange(12, dtype=float)}).to_csv(directory / "train.csv", index=False)
    pd.DataFrame({"id": [30, 20, 40], "x": [1., 3., 4.]}).to_csv(directory / "test.csv", index=False)
    pd.DataFrame({"id": [40, 30, 20], "target": [0., 0., 0.]}).to_csv(
        directory / "sample_submission.csv", index=False)
    (directory / "task.md").write_text("Основная метрика: RMSLE", encoding="utf-8")
    return discover(directory / "task.md")


def test_rmsle_rejects_negative_actual_targets_instead_of_changing_them():
    with pytest.raises(ValueError, match="nonnegative actual targets"):
        report_metric([0., -1., 2.], [0., 0., 2.], "rmsle")
    task = SimpleNamespace(train=pd.DataFrame({"x": [0., 1.], "target": [-1., 2.]}),
                           feature_cols=["x"], target_col="target", task_type="regression",
                           eval_metric="rmsle", needs_proba=False)
    with pytest.raises(ValueError, match="nonnegative actual targets"):
        HoldoutEvaluator(task)


@pytest.mark.parametrize("full_refit", [False, True])
@pytest.mark.parametrize("log_target", [False, True])
def test_rmsle_model_oof_cache_and_csv_share_nonnegative_predictions(
        tmp_path, monkeypatch, full_refit, log_target):
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    monkeypatch.setenv("VALIDATION_MODE", "random")
    monkeypatch.setenv("FULL_REFIT", "1" if full_refit else "0")
    task = rmsle_task(tmp_path)
    evaluator = HoldoutEvaluator(task, n_splits=3)

    class FixedRawPredictor:
        best_iteration_ = 1

        def predict(self, frame):
            return np.resize([-3., 1., 4.], len(frame))

    # Exercise real preprocessing, _predict, OOF bookkeeping, refit and writer,
    # while replacing model training with fixed raw predictions.
    monkeypatch.setattr(evaluator, "_build", lambda *_: FixedRawPredictor())
    monkeypatch.setattr(evaluator, "_fit", lambda model, *_, **__: model)
    features, config = default_configs("regression", "rmsle")
    features.update(cat_encoding="ordinal", missing_indicators=False)
    config.update(backend="histgb", target_transform="log1p" if log_target else "none")
    # HistGB's iteration accessor is the only backend-specific fitted attribute.
    FixedRawPredictor.n_iter_ = 1
    evaluated = evaluator.evaluate(features, config)

    expected_test = np.array([0., np.expm1(1.), np.expm1(4.)]) if log_target else np.array([0., 1., 4.])
    np.testing.assert_allclose(evaluated.test_predictions, expected_test)
    assert np.all(evaluated.oof_predictions >= 0)
    expected_metric = np.sqrt(np.mean((np.log1p(evaluated.y_true)
                                      - np.log1p(evaluated.oof_predictions)) ** 2))
    assert evaluated.metric_value == pytest.approx(expected_metric)
    assert evaluated.diagnostics["full_refit"] == full_refit
    np.testing.assert_allclose(evaluated.predict_test(task.test), expected_test)
    np.testing.assert_allclose(evaluated.predict_test(task.test.iloc[::-1].copy()), expected_test[::-1])
    write_submission(evaluated.predict_test(task.test), task)
    saved = pd.read_csv(task.output_path)
    assert saved.id.tolist() == task.test.id.tolist()
    np.testing.assert_allclose(saved.target, expected_test)


def test_direct_rmsle_writer_uses_the_same_prediction_domain_as_metric(tmp_path, monkeypatch):
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    task = rmsle_task(tmp_path)
    raw_predictions = np.array([-5., 1., 4.])
    write_submission(raw_predictions, task)
    saved = pd.read_csv(task.output_path).target.to_numpy()
    np.testing.assert_array_equal(saved, [0., 1., 4.])
    actual = np.array([0., 2., 5.])
    assert report_metric(actual, raw_predictions, "rmsle")[1] == pytest.approx(
        np.sqrt(skm.mean_squared_log_error(actual, saved)))


def test_rmsle_blend_never_retains_negative_predictions_in_its_cache(tmp_path, monkeypatch):
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    task = rmsle_task(tmp_path)
    n = len(task.train)
    common = dict(metric_name="rmsle", metric_value=1., score=-1.,
                  predict_test=lambda _: None, task=task, y_true=task.train.target.to_numpy(),
                  oof_mask=np.ones(n, dtype=bool), fold_indices=np.array_split(np.arange(n), 3))
    first = EvalResult(oof_predictions=np.full(n, -3.), test_predictions=np.full(3, -3.), **common)
    second = EvalResult(oof_predictions=np.ones(n), test_predictions=np.ones(3), **common)
    blended = blend_evaluations(first, second)
    np.testing.assert_array_equal(blended.oof_predictions, np.zeros(n))
    np.testing.assert_array_equal(blended.test_predictions, np.zeros(3))
    write_submission(blended.predict_test(task.test), task)
    np.testing.assert_array_equal(pd.read_csv(task.output_path).target, np.zeros(3))


def test_rmse_predictions_keep_their_original_signed_scale():
    actual, predicted = np.array([-2., 1.]), np.array([-3., 2.])
    assert report_metric(actual, predicted, "rmse")[1] == 1
