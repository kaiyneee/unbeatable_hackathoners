"""Benchmark conclusions must distinguish valid CSVs from healthy model runs."""

import pytest

from scripts.benchmark import check_submission, classify_run


def test_reordered_template_does_not_reject_a_correct_test_order_submission(tmp_path):
    (tmp_path / "train.csv").write_text("id,x,target\n0,1,1\n1,2,3\n")
    (tmp_path / "test.csv").write_text("id,x\n9,4\n8,5\n")
    (tmp_path / "sample_submission.csv").write_text("id,target\n8,0\n9,0\n")
    (tmp_path / "task.md").write_text("Метрика: RMSE", encoding="utf-8")
    output = tmp_path / "submission.csv"
    output.write_text("id,target\n9,2.0\n8,2.0\n")
    assert check_submission(tmp_path, output)["valid"]
    output.write_text("id,target\n8,2.0\n9,2.0\n")
    checked = check_submission(tmp_path, output)
    assert not checked["valid"]
    assert any("order differ" in error for error in checked["errors"])


@pytest.mark.parametrize("status", ["worker_error", "research_error"])
def test_valid_csv_does_not_hide_worker_or_research_failure(status):
    run = {"exit_code": 0, "timed_out": False, "contract": {"valid": True},
           "report": {"status": status, "best": {"metric_value": 1.25}}}
    classify_run(run)
    assert run["contract_valid"]
    assert run["quality_ready"]
    assert not run["ok"]
    assert run["readiness"] == "failed"


def test_report_primary_metric_prevents_secondary_auc_mention_from_changing_output_type(tmp_path):
    (tmp_path / "train.csv").write_text("id,x,target\n0,1,normal\n1,2,attack\n")
    (tmp_path / "test.csv").write_text("id,x\n9,4\n8,5\n")
    (tmp_path / "sample_submission.csv").write_text("id,target\n9,normal\n8,normal\n")
    (tmp_path / "task.md").write_text("Основная метрика: Macro F1. ROC AUC справочно.", encoding="utf-8")
    output = tmp_path / "submission.csv"
    output.write_text("id,target\n9,normal\n8,attack\n")
    report = {"metadata": {"type": "multiclass", "metric": "macro_f1"}}
    assert check_submission(tmp_path, output, report)["valid"]


def test_safety_only_is_operational_but_explicitly_not_quality_ready():
    run = {"exit_code": 0, "contract": {"valid": True},
           "report": {"status": "safety_only", "best": None}}
    classify_run(run)
    assert run["ok"] and run["contract_valid"]
    assert not run["quality_ready"]
    assert run["readiness"] == "caution"
    assert run["cautions"]


def test_timeout_after_a_committed_model_remains_ready():
    run = {"exit_code": 0, "contract": {"valid": True},
           "report": {"status": "time_budget_reached", "best": {"metric_value": 1.25}}}
    classify_run(run)
    assert run["ok"] and run["quality_ready"]
    assert run["readiness"] == "ready"
