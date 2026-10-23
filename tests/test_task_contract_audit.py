"""Counterexamples found while re-reading the official case contract."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline.data import _detect_metric, _resolve_output_path, discover, write_submission
from scripts.benchmark import check_submission


@pytest.mark.parametrize("text, expected", [
    ("Balanced Accuracy", "balanced_accuracy"), ("balanced_accuracy", "balanced_accuracy"),
    ("Micro F1", "micro_f1"), ("F1_micro", "micro_f1"),
    ("PR AUC", "pr_auc"), ("AUC-PR", "pr_auc"),
    ("Average Precision", "average_precision"), ("average_precision_score", "average_precision"),
    ("AP", "average_precision"), ("ROC AUC", "roc_auc"),
    ("Macro F1. Accuracy — справочно", "macro_f1"),
    ("Weighted F1. Micro F1 — справочно", "weighted_f1"),
])
def test_primary_metric_names_are_not_replaced_by_substring_aliases(text, expected):
    assert _detect_metric("Основная метрика: " + text) == expected


def test_platform_output_does_not_follow_old_filenames_in_description(tmp_path, monkeypatch):
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    description = "Не используйте old_submission.csv. Ответ сохраните в submission.csv."
    assert _resolve_output_path(tmp_path, description, "sample_submission.csv") == tmp_path / "submission.csv"


@pytest.mark.parametrize("metric, probability", [
    ("Balanced Accuracy", False), ("Micro F1", False),
    ("Average Precision", True), ("PR AUC", True),
])
def test_metric_detection_drives_the_csv_contract(tmp_path, monkeypatch, metric, probability):
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    pd.DataFrame({"id": range(8), "x": range(8), "target": [0, 1] * 4}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"id": [20, 10], "x": [1, 2]}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": [10, 20], "target": [0, 0]}).to_csv(tmp_path / "sample_submission.csv", index=False)
    (tmp_path / "task.md").write_text("Основная метрика: " + metric)
    task = discover(tmp_path)
    assert task.task_type == "multiclass" and task.needs_proba is probability
    predictions = np.array([[.8, .2], [.3, .7]]) if probability else np.array([0, 1])
    write_submission(predictions, task)
    output = pd.read_csv(task.output_path)
    assert output.id.tolist() == [20, 10]
    np.testing.assert_allclose(output.target, [.2, .7] if probability else [0, 1])
    contract = check_submission(tmp_path, task.output_path,
                                {"metadata": {"type": task.task_type, "metric": task.eval_metric}})
    assert contract["valid"], contract


def test_rmsle_rejects_negative_targets_before_safety_output(tmp_path):
    pd.DataFrame({"id": [0, 1], "x": [1, 2], "target": [-1., 2.]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"id": [2], "x": [3]}).to_csv(tmp_path / "test.csv", index=False)
    pd.DataFrame({"id": [2], "target": [0]}).to_csv(tmp_path / "sample_submission.csv", index=False)
    (tmp_path / "task.md").write_text("Основная метрика: RMSLE")
    with pytest.raises(ValueError, match="nonnegative target"):
        discover(tmp_path)


@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.parametrize("prediction", [-.5, .5])
def test_independent_checker_rejects_negative_rmsle_csv(tmp_path, with_metadata, prediction):
    (tmp_path / "train.csv").write_text("id,x,target\n0,1,1.\n1,2,2.\n")
    (tmp_path / "test.csv").write_text("id,x\n9,3\n")
    (tmp_path / "sample_submission.csv").write_text("id,target\n9,0\n")
    (tmp_path / "task.md").write_text("Основная метрика: RMSLE")
    output = tmp_path / "submission.csv"
    output.write_text(f"id,target\n9,{prediction}\n")
    report = {"metadata": {"type": "regression", "metric": "rmsle"}} if with_metadata else None
    contract = check_submission(tmp_path, output, report)
    assert contract["valid"] is (prediction >= 0), contract
    if prediction < 0:
        assert "RMSLE predictions must be nonnegative" in contract["errors"]
