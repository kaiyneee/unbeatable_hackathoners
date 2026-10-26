"""Bound broken-code retries without starving queued, independently scored models."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from agent.llm import TokenBudget
from agent.research import AutoResearch
from pipeline.model import EvalResult, default_configs


def _run(monkeypatch, outcome, *, count=16, portfolio_size=12, mode="pipeline"):
    dataset = SimpleNamespace(
        train=pd.DataFrame({"id": range(24), "x": np.arange(24.), "target": np.arange(24.) + 1}),
        test=pd.DataFrame({"id": [100, 101], "x": [24., 25.]}), feature_cols=["x"], num_cols=["x"],
        cat_cols=[], target_col="target", id_col="id", task_type="regression", eval_metric="rmse",
        task_md="Predict target. Main metric RMSE.", data_dictionary=None, needs_proba=False)
    features, model = default_configs("regression", "rmse")
    validation = {"strategy": "random", "folds": 3}

    def result(feat, config, value=100.):
        return EvalResult(-value, "rmse", value, lambda frame: np.zeros(len(frame)),
                          fold_scores=[-value] * 3, seconds=.01, feature_config=copy.deepcopy(feat),
                          model_config=copy.deepcopy(config), diagnostics={"validation": validation})

    candidates = [{"rationale": f"portfolio-{index}", "source": "portfolio", "cost_tier": "fast",
                   "changes": {"model": {"backend": "lgbm", "num_leaves": index + 20}}}
                  for index in range(portfolio_size)]
    monkeypatch.setattr("agent.research._portfolio", lambda *args, **kwargs: copy.deepcopy(candidates))
    monkeypatch.setenv("LLM_FIRST", "0")

    class Evaluator:
        def __init__(self):
            self.validation = validation
            self.seconds_left = lambda: 10_000.
        def evaluate(self, feat, config):
            return result(feat, config)

    class Client:
        mode = "live"
        last_events = []
        def __init__(self):
            self.budget = TokenBudget(32_000)
            self.contexts = []
        def propose_pipeline(self, context, seconds_left):
            self.contexts.append(context)
            # Short bad programs can fit all 16 calls within the default
            # ledger. Avoid a fake token exhaustion that masks starvation.
            self.budget.add(800, 200)
            serial = 0 if outcome == "repeated" else len(self.contexts)
            source = ("import os\n" if outcome == "invalid" else "") + (
                "def fit_predict(X_train, y_train, X_valid, X_test, metadata):\n"
                f"    candidate = {serial}\n"
                "    return {'valid': [], 'test': []}\n")
            return {"source": "live", "rationale": "test candidate", "code": source}
        def propose(self, context, seconds_left):
            raise AssertionError("A short config-mode portfolio run must not call the LLM")

    def generated(evaluator, source, timeout_seconds):
        if outcome == "error":
            raise ValueError("broken shape fixture")
        if outcome == "experiment_timeout":
            raise TimeoutError("candidate deadline fixture")
        candidate = result({}, {"backend": "generated", "python_source": source})
        candidate.diagnostics["generated_pipeline"] = {"successful_folds": 3, "expected_folds": 3}
        return candidate

    monkeypatch.setattr("pipeline.generated.evaluate_generated", generated)
    client = Client()
    research = AutoResearch(dataset, client, lambda: 10_000., evaluator=Evaluator(),
                            base_eval=result(features, model, 10.), max_iters=count, research_mode=mode)
    return research.run(), client


def test_default_sixteen_iteration_run_preserves_portfolio_with_cheap_invalid_code(monkeypatch):
    state, client = _run(monkeypatch, "invalid")
    assert len(state.history) == 16
    assert client.budget.max_tokens == 32_000 and client.budget.left > 0
    assert [item["source"] for item in state.history[:3]] == ["live", "live", "portfolio"]
    attempted = [item["rationale"] for item in state.history if item["source"] == "portfolio"]
    assert attempted == [f"portfolio-{index}" for index in range(6)]
    assert all(item["status"] == "invalid" for item in state.history if item["source"] == "live")


@pytest.mark.parametrize("failure", ["invalid", "error", "experiment_timeout"])
def test_two_failed_programs_force_portfolio_even_on_third_iteration(monkeypatch, failure):
    state, client = _run(monkeypatch, failure, count=3)
    assert [item["status"] for item in state.history[:2]] == [failure, failure]
    assert state.history[2]["source"] == "portfolio"
    quota = [event for event in state.events if event["event"] == "portfolio_after_pipeline_failures"]
    assert len(quota) == 1 and quota[0]["iteration"] == 3
    assert quota[0]["consecutive_pipeline_failures"] == 2
    assert len(client.contexts) == 2


def test_repeated_source_also_receives_bounded_repair_budget(monkeypatch):
    state, _ = _run(monkeypatch, "repeated", count=5)
    assert [item["source"] for item in state.history] == ["live", "portfolio", "live", "live", "portfolio"]
    assert [state.history[index]["status"] for index in (2, 3)] == ["repeated", "repeated"]
    assert any(event["event"] == "portfolio_after_pipeline_failures" and event["iteration"] == 5
               for event in state.events)


def test_weak_but_valid_programs_preserve_the_existing_regular_cadence(monkeypatch):
    state, _ = _run(monkeypatch, "valid", count=6)
    assert [item["source"] for item in state.history] == ["live", "portfolio", "live", "portfolio", "portfolio", "live"]
    assert all(item["status"] == "rejected" for item in state.history)
    assert not any(event["event"] == "portfolio_after_pipeline_failures" for event in state.events)


def test_no_pending_portfolio_preserves_generated_repair_path(monkeypatch):
    state, client = _run(monkeypatch, "invalid", count=5, portfolio_size=0)
    assert len(client.contexts) == 5
    assert all(item["source"] == "live" and item["status"] == "invalid" for item in state.history)
    assert not any(event["event"] == "portfolio_after_pipeline_failures" for event in state.events)
    assert "Import" in client.contexts[-1] and "outside allowed" in client.contexts[-1]


def test_error_feedback_survives_the_forced_portfolio_turn(monkeypatch):
    state, client = _run(monkeypatch, "error", count=6)
    assert [item["source"] for item in state.history[2:5]] == ["portfolio"] * 3
    assert "broken shape fixture" in client.contexts[2]


def test_config_mode_keeps_existing_portfolio_schedule(monkeypatch):
    state, client = _run(monkeypatch, "invalid", count=4, mode="config")
    assert all(item["source"] == "portfolio" for item in state.history)
    assert not client.contexts
    assert not any(event["event"] == "portfolio_after_pipeline_failures" for event in state.events)
