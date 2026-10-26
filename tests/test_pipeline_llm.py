"""Code proposals share the live token ledger and never impersonate fallback code."""
from __future__ import annotations

import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest

from agent.llm import (
    LLMClient, SYSTEM_PIPELINE_PROMPT, SYSTEM_PROMPT, TokenBudget,
    _MAX_PIPELINE_COMPLETION_TOKENS, _pipeline_payload,
)


CODE = "def fit_predict(X_train, y_train, X_valid, X_test, metadata):\n    return {}"


def live_client(responses=None, tokens=32000):
    calls = []
    results = iter(responses or [{"rationale": "Проверить настоящий пайплайн", "code": CODE}])

    def create(**kwargs):
        calls.append(kwargs)
        value = next(results)
        if isinstance(value, BaseException):
            raise value
        if isinstance(value, SimpleNamespace):
            return value
        return response(value)

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    factory = Mock(return_value=sdk)
    environment = {"OPENAI_API_KEY": "pipeline-test-private-marker",
                   "OPENAI_BASE_URL": "https://pipeline.test.invalid/v1",
                   "OPENAI_MODEL": "pipeline-stub"}
    with patch.dict(os.environ, environment, clear=True), patch.dict(
            sys.modules, {"openai": SimpleNamespace(OpenAI=factory)}):
        client = LLMClient(TokenBudget(tokens), mode="live")
    assert factory.call_args.kwargs["base_url"] == environment["OPENAI_BASE_URL"]
    return client, calls


def response(payload, finish_reason="stop", usage=True):
    return SimpleNamespace(
        model="pipeline-stub",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=200, total_tokens=300) if usage else None,
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SimpleNamespace(
            content=json.dumps(payload, ensure_ascii=False)))],
    )


def test_live_pipeline_sends_code_contract_and_returns_actual_source_only():
    client, calls = live_client()
    proposal = client.propose_pipeline("schema and fixed validation", seconds_left=20)
    assert proposal == {"rationale": "Проверить настоящий пайплайн", "code": CODE, "source": "live"}
    assert calls[0]["messages"][0]["content"] == SYSTEM_PIPELINE_PROMPT
    assert calls[0]["messages"][1]["content"] == "schema and fixed validation"
    assert calls[0]["max_tokens"] == _MAX_PIPELINE_COMPLETION_TOKENS == 8192
    assert 0 < calls[0]["timeout"] <= 20
    assert calls[0]["extra_body"] == {"reasoning": {"effort": "none"}}
    assert client.budget.used == 300
    assert client.last_events[0]["proposal_kind"] == "pipeline"
    assert client.last_events[0]["valid_pipeline_payload"] is True
    assert CODE not in json.dumps(client.last_events)


def test_pipeline_prompt_carries_train_only_probability_and_resource_contract():
    for required in ("fit_predict", "X_train", "X_valid", "X_test", "y_train", "metadata",
                     "classes", "threads", "time_limit_seconds", "ТОЛЬКО на X_train",
                     "недоверенные", "сеть", "окружение", "eval/exec/compile"):
        assert required in SYSTEM_PIPELINE_PROMPT


@pytest.mark.parametrize("class_weight", [None, "balanced"])
def test_live_pipeline_weight_guidance_reaches_provider_without_rewriting_optional_weights(class_weight):
    # Weighting is an experiment for Qwen to choose, not a source transformation
    # or a policy that rejects an otherwise valid unweighted classifier.
    code = f'''from lightgbm import LGBMClassifier

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    model = LGBMClassifier(n_estimators=20, class_weight={class_weight!r},
                           n_jobs=metadata["threads"], random_state=metadata["seed"])
    model.fit(X_train, y_train)
    return {{"valid": model.predict_proba(X_valid), "test": model.predict_proba(X_test),
             "classes": model.classes_}}
'''.strip()
    client, calls = live_client([{"rationale": "Compare a train-only weighting choice", "code": code}])
    proposal = client.propose_pipeline("Classification, imbalanced labels, metric MacroF1")
    assert proposal["source"] == "live" and proposal["code"] == code
    system = calls[0]["messages"][0]["content"]
    for required in ("binary/multiclassova", "а не objective='multiclass'",
                     "LGBMClassifier(class_weight=...)", "Dataset(..., weight=sample_weights)",
                     "class_weight в params lgb.train не задаёт веса", "inner train",
                     "заново по полному train", "без validation/test labels", "** 0.5",
                     "без весов", "не применяй веса всегда"):
        assert required in system


def test_legacy_config_and_pipeline_use_one_ledger_without_changing_legacy_limit():
    client, calls = live_client([
        {"rationale": "config", "changes": {"model": {"depth": 7}}},
        {"rationale": "code", "code": CODE},
    ])
    assert client.propose("old context")["source"] == "live"
    assert client.propose_pipeline("new context")["source"] == "live"
    assert client.budget.used == 600
    assert calls[0]["messages"][0]["content"] == SYSTEM_PROMPT
    assert calls[0]["max_tokens"] == 4096
    assert calls[1]["max_tokens"] == 8192


def test_live_pipeline_retry_rejects_config_object_and_strips_forged_provenance():
    client, calls = live_client([
        {"rationale": "old API", "changes": {}},
        {"rationale": "fixed", "code": CODE, "source": "mock", "irrelevant": "discard"},
    ])
    proposal = client.propose_pipeline("error feedback")
    assert proposal == {"rationale": "fixed", "code": CODE, "source": "live"}
    assert len(calls) == 2 and client.budget.used == 600
    assert client.last_events[0]["valid_json_object"] is True
    assert client.last_events[0]["valid_pipeline_payload"] is False
    assert client.last_events[1]["valid_pipeline_payload"] is True


def test_truncated_code_is_not_live_evidence_even_when_json_parses():
    truncated = response({"rationale": "truncated", "code": CODE}, finish_reason="length")
    client, calls = live_client([truncated, truncated])
    assert client.propose_pipeline("ctx") is None
    assert len(calls) == 2
    assert all(not item["valid_pipeline_payload"] for item in client.last_events)
    assert all(item["finish_reason"] == "length" for item in client.last_events)


def test_unknown_usage_is_reserved_and_failed_live_never_returns_mock_pipeline():
    context = "ctx"
    reserve_input = len(SYSTEM_PIPELINE_PROMPT.encode()) + len(context.encode()) + 256
    client, calls = live_client([TimeoutError("private transport marker")],
                                tokens=reserve_input + 8192 + 100)
    assert client.propose_pipeline(context) is None
    assert len(calls) == 1
    assert client.budget.used == reserve_input + 8192
    assert client.budget.left == 100
    assert [item["kind"] for item in client.last_events] == ["llm_error", "llm_budget"]
    assert "private transport marker" not in json.dumps(client.last_events)
    assert "pipeline-test-private-marker" not in json.dumps(client.last_events)


def test_no_usage_success_keeps_conservative_reservation():
    value = response({"rationale": "x", "code": CODE}, usage=False)
    client, calls = live_client([value])
    assert client.propose_pipeline("ctx")["source"] == "live"
    expected = len(SYSTEM_PIPELINE_PROMPT.encode()) + len(b"ctx") + 256 + calls[0]["max_tokens"]
    assert client.budget.used == expected


def test_pipeline_completion_adapts_to_actual_remaining_shared_budget():
    reserve_input = len(SYSTEM_PIPELINE_PROMPT.encode()) + len(b"ctx") + 256
    client, calls = live_client(tokens=reserve_input + 2500)
    assert client.propose_pipeline("ctx")["source"] == "live"
    assert calls[0]["max_tokens"] == 2500
    assert client.budget.used == 300


def test_unaffordable_or_expired_request_does_not_reach_provider():
    client, calls = live_client(tokens=1)
    assert client.propose_pipeline("ctx") is None
    assert calls == [] and client.budget.used == 0
    assert client.last_events[0]["kind"] == "llm_budget"
    client, calls = live_client()
    assert client.propose_pipeline("ctx", seconds_left=lambda: 0) is None
    assert calls == []
    assert client.last_events[0]["kind"] == "llm_deadline"


def test_pipeline_failures_share_circuit_breaker_and_never_invent_local_code():
    client, calls = live_client([response({"rationale": "bad"})] * 6, tokens=100000)
    for _ in range(3):
        assert client.propose_pipeline("ctx") is None
    assert len(calls) == 6 and client.mode == "fallback"
    assert client.propose_pipeline("ctx") is None
    assert len(calls) == 6


def test_missing_live_configuration_reports_unavailable_without_mock_or_secret():
    with patch.dict(os.environ, {"OPENAI_API_KEY": "hidden-unit-marker"}, clear=True):
        client = LLMClient(TokenBudget(1000), mode="live")
    assert client.propose_pipeline("ctx") is None
    assert client.last_events == [{"kind": "llm_unavailable", "source": "fallback",
                                   "proposal_kind": "pipeline", "reason": "missing_configuration",
                                   "missing_fields": ["OPENAI_BASE_URL"]}]
    assert "hidden-unit-marker" not in json.dumps(client.last_events)


@pytest.mark.parametrize("payload", [
    {}, {"rationale": "x", "code": ""}, {"rationale": " ", "code": CODE},
    {"rationale": 1, "code": CODE}, {"rationale": "x", "code": [CODE]},
    {"rationale": "x" * 4001, "code": CODE},
    {"rationale": "x", "code": "я" * 16385},
])
def test_pipeline_payload_requires_bounded_nonempty_code_and_rationale(payload):
    assert _pipeline_payload(payload) is None


@pytest.mark.parametrize("task_type", ["regression", "classification"])
def test_explicit_mock_produces_one_fast_train_only_pipeline_with_aligned_classes(task_type):
    with patch.dict(os.environ, {}, clear=True):
        client = LLMClient(TokenBudget(0), mode="mock")
    proposal = client.propose_pipeline("ctx")
    assert proposal["source"] == "mock" and client.budget.used == 0
    assert client.propose_pipeline("ctx") is None
    scope = {}
    exec(proposal["code"], scope)
    train = pd.DataFrame({"n": [1., 2., np.nan, 4., 5., 6.], "c": ["a", "a", "b", "b", "a", "b"]})
    valid = pd.DataFrame({"n": [np.nan, 99.], "c": ["unseen", "a"]})
    metadata = {"task_type": task_type, "metric": "rmse" if task_type == "regression" else "macro_f1",
                "numeric_columns": ["n"], "categorical_columns": ["c"],
                "classes": ["b", "a", "absent"], "seed": 42, "threads": 1,
                "time_limit_seconds": 10}
    target = np.arange(6.) if task_type == "regression" else np.array(["a", "b"] * 3)
    result = scope["fit_predict"](train, target, valid, valid.iloc[:1], metadata)
    expected = ((2,), (1,)) if task_type == "regression" else ((2, 3), (1, 3))
    assert result["valid"].shape == expected[0] and result["test"].shape == expected[1]
    assert np.isfinite(result["valid"]).all() and np.isfinite(result["test"]).all()
    if task_type == "classification":
        assert result["classes"] == metadata["classes"]
        np.testing.assert_allclose(result["valid"].sum(axis=1), 1.)
        np.testing.assert_array_equal(result["valid"][:, 2], 0.)
