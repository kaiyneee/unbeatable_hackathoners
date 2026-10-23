"""Live harness contracts with synthetic credentials and a mocked process only."""
import json
from pathlib import Path

import pytest

from scripts import live_benchmark as live


def configuration():
    return {"OPENAI_API_KEY": "synthetic-test-key-1234567890", "OPENAI_MODEL": "explicit-test-model",
            "OPENAI_BASE_URL": "https://provider.invalid/v1"}


def test_missing_endpoint_never_selects_an_sdk_or_vendor_default():
    settings = configuration()
    del settings["OPENAI_BASE_URL"]
    with pytest.raises(ValueError, match="OPENAI_BASE_URL") as error:
        live.configured_provider(settings)
    assert settings["OPENAI_API_KEY"] not in str(error.value)


@pytest.mark.parametrize("url", ["", "file:///tmp/socket", "https://user:password@provider.invalid/v1",
                                 "https://provider.invalid/v1?api_key=not-for-output"])
def test_endpoint_validation_does_not_echo_supplied_values(url):
    settings = {**configuration(), "OPENAI_BASE_URL": url}
    with pytest.raises(ValueError) as error:
        live.configured_provider(settings)
    assert settings["OPENAI_API_KEY"] not in str(error.value)
    if url:
        assert url not in str(error.value)


def test_model_override_is_respected_and_only_official_model_default_is_allowed():
    assert live.configured_provider(configuration())["OPENAI_MODEL"] == "explicit-test-model"
    settings = configuration()
    del settings["OPENAI_MODEL"]
    assert live.configured_provider(settings)["OPENAI_MODEL"] == "qwen/qwen3.8-27b"


def test_dotenv_loading_is_cli_only_and_never_overrides_user_environment(monkeypatch, tmp_path):
    import dotenv
    seen = {}

    def load(path, override):
        seen.update(path=path, override=override)

    monkeypatch.setattr(dotenv, "load_dotenv", load)
    selected = tmp_path / "not-read-by-test.env"
    live.load_local_environment(selected)
    assert seen == {"path": selected, "override": False}


@pytest.mark.parametrize("event,verified", [
    ({"kind": "hypothesis", "source": "live", "status": "accepted", "metric_value": 0.65}, True),
    ({"event": "hypothesis", "source": "live", "status": "rejected", "metric_value": 0.61}, True),
    ({"kind": "hypothesis", "source": "fallback", "status": "accepted", "metric_value": 0.7}, False),
    ({"kind": "hypothesis", "source": "live", "status": "invalid", "metric_value": 0.7}, False),
    ({"kind": "hypothesis", "source": "live", "status": "repeated", "metric_value": None}, False),
    ({"kind": "experiment_started", "source": "live", "metric_value": 0.7}, False),
    ({"kind": "hypothesis", "source": "live", "status": "accepted", "metric_value": float("nan")}, False),
])
def test_only_completed_scored_live_hypotheses_verify_the_real_llm_path(event, verified):
    report = {"events": [event], "tokens_used": 1234}
    evidence = live.live_evidence(report)
    assert evidence["live_verified"] is verified
    assert evidence["tokens_used"] == 1234
    assert evidence["generated_pipeline_verified"] is False


def pipeline_proof_events(source="live"):
    digest = "a" * 64
    return [{"kind": "pipeline_execution", "iteration": 2, "source": source,
             "code_sha256": digest, "status": "completed", "successful_folds": 3, "expected_folds": 3},
            {"kind": "hypothesis", "iteration": 2, "source": source, "proposal_type": "python_pipeline",
             "code_sha256": digest, "status": "rejected", "metric_name": "rmse", "metric_value": 0.6}]


def test_pipeline_evidence_requires_real_source_execution_and_independent_parent_score():
    events = pipeline_proof_events()
    proof = live.live_evidence({"events": events})
    assert proof["generated_pipeline_verified"] is True
    assert proof["generated_pipeline_status"] == "verified"
    assert proof["generated_pipeline_experiments"] == [{
        "iteration": 2, "source": "live", "status": "rejected", "metric_name": "rmse", "metric_value": 0.6,
        "code_sha256": "a" * 64, "successful_folds": 3, "expected_folds": 3}]
    # Duplicate journal entries cannot count one program twice.
    assert len(live.live_evidence({"events": events + events})["generated_pipeline_experiments"]) == 1


@pytest.mark.parametrize("event_number,patch", [
    (0, {"source": "fallback"}),
    (1, {"source": "fallback"}),
    (0, {"status": "failed"}),
    (0, {"successful_folds": 2}),
    (0, {"successful_folds": 0, "expected_folds": 0}),
    (0, {"successful_folds": True, "expected_folds": True}),
    (0, {"code_sha256": "b" * 64}),
    (1, {"code_sha256": "not-a-source-digest"}),
    (0, {"iteration": 3}),
    (1, {"iteration": True}),
    (1, {"proposal_type": "configuration"}),
    (1, {"status": "error"}),
    (1, {"metric_value": float("nan")}),
    (1, {"metric_value": True}),
])
def test_pipeline_proof_rejects_config_only_failed_partial_and_mismatched_experiments(event_number, patch):
    events = pipeline_proof_events()
    events[event_number].update(patch)
    evidence = live.live_evidence({"events": events})
    assert evidence["generated_pipeline_verified"] is False
    assert evidence["generated_pipeline_experiments"] == []


@pytest.mark.parametrize("remaining_event", [0, 1])
def test_one_half_of_pipeline_evidence_cannot_verify_a_generated_run(remaining_event):
    proof = live.live_evidence({"events": [pipeline_proof_events()[remaining_event]]})
    assert proof["generated_pipeline_verified"] is False


def test_public_export_removes_credentials_and_local_paths(tmp_path):
    secret = configuration()["OPENAI_API_KEY"]
    output = tmp_path / "public.json"
    payload = {"api_key": secret, "message": "must remove " + secret,
               "workspace": str(live.ROOT / "tasks" / "live-benchmark" / "run"),
               "external_path": "/Users/somebody/private/run.json",
               "report": {"metric_value": 0.65, "environment": {"OPENAI_API_KEY": secret}}}
    live.export_public(payload, output, (secret,))
    text = output.read_text()
    assert secret not in text
    assert "/Users/" not in text
    exported = json.loads(text)
    assert exported["workspace"] == "tasks/live-benchmark/run"
    assert exported["report"]["metric_value"] == 0.65
    assert exported["report"]["environment"] == "<redacted>"


def test_nested_dictionary_keys_are_redacted_in_memory_and_in_public_export(tmp_path):
    secret = "synthetic-credential-marker-123456"
    payload = {"outer": [{"prefix-" + secret: {"value": secret},
                           "/Users/somebody/private/local.json": "outside path",
                           str(live.ROOT / "tasks" / "run.json"): "repository path"}]}
    internal = live._redact_credentials(payload, secret)
    assert secret not in json.dumps(internal)
    output = tmp_path / "public.json"
    live.export_public(internal, output, (secret,))
    text = output.read_text()
    assert secret not in text
    assert "/Users/" not in text
    nested = json.loads(text)["outer"][0]
    assert "prefix-<redacted>" in nested
    assert "<local-path>" in nested
    assert "tasks/run.json" in nested
    assert nested["prefix-<redacted>"]["value"] == "<redacted>"


def test_redacted_key_collisions_preserve_all_values():
    secret = "synthetic-credential-marker-123456"
    payload = {secret: "first", "<redacted>": "second"}
    public = live.sanitize_public(payload, (secret,))
    internal = live._redact_credentials(payload, secret)
    assert list(public.values()) == ["first", "second"]
    assert list(internal.values()) == ["first", "second"]
    assert secret not in json.dumps(public)
    assert secret not in json.dumps(internal)


@pytest.mark.parametrize("hypothesis_source,verified", [("live", True), ("fallback", False)])
@pytest.mark.parametrize("llm_first", [True, False])
@pytest.mark.parametrize("require_generated_pipeline", [True, False])
@pytest.mark.parametrize("generated", [True, False])
def test_isolated_flat_run_checks_csv_and_live_provenance_independently(tmp_path, monkeypatch,
                                                                     hypothesis_source, verified, llm_first,
                                                                     require_generated_pipeline, generated):
    source = tmp_path / "input"
    source.mkdir()
    (source / "task.md").write_text("Основная метрика: RMSE", encoding="utf-8")
    (source / "train.csv").write_text("id,x,target\n0,1,1\n1,2,3\n")
    (source / "test.csv").write_text("id,x\n9,4\n8,5\n")
    (source / "sample_submission.csv").write_text("id,target\n9,0\n8,0\n")
    archive = tmp_path / "flat.zip"
    archive.write_bytes(b"mock archive, never executed")
    captured = {}
    settings = configuration()

    def copy_runtime(path, destination):
        destination.mkdir()
        for name in ("solution.py", "automl_data.py", "requirements.txt"):
            (destination / name).write_text("# mock runtime\n")
        return ["solution.py", "automl_data.py", "requirements.txt"]

    def run_process(command, cwd, env, log_path, budget):
        captured.update(command=command, cwd=cwd, env=env, budget=budget)
        assert not (cwd / ".env").exists()
        artifacts = cwd / "run_artifacts"
        artifacts.mkdir()
        report = {"status": "completed", "stage": "core", "elapsed_seconds": 2,
                  "metadata": {"type": "regression", "metric": "rmse"},
                  "best": {"metric_name": "rmse", "metric_value": 0.5}, "tokens_used": 1234,
                  "events": [{"kind": "hypothesis", "source": hypothesis_source,
                              "status": "rejected", "metric_name": "rmse", "metric_value": 0.6}],
                  "unexpected_echo": settings["OPENAI_API_KEY"]}
        if generated:
            report["events"] = pipeline_proof_events(hypothesis_source)
        (artifacts / "report.json").write_text(json.dumps(report))
        (cwd / "submission.csv").write_text("id,target\n9,2.0\n8,2.0\n")
        log_path.write_text("synthetic echo " + settings["OPENAI_API_KEY"])
        return 0, False

    monkeypatch.setattr(live, "_copy_platform_files", copy_runtime)
    monkeypatch.setattr(live, "_run_solution", run_process)
    run_dir = tmp_path / "run"
    result = live.run_live_task(source / "task.md", archive, run_dir, Path("python"), settings,
                                time_budget=30, max_iters=8, token_budget=32000, threads=4,
                                llm_first=llm_first, require_generated_pipeline=require_generated_pipeline)
    assert result["ok"] and result["contract_valid"] and result["quality_ready"]
    assert result["live_verified"] is verified
    assert result["generated_pipeline_verified"] is (verified and generated)
    assert result["require_generated_pipeline"] is require_generated_pipeline
    assert result["live_run_passed"] is (verified and (generated or not require_generated_pipeline))
    assert result["input_sha256"]["train.csv"]
    assert result["archive_sha256"]
    assert captured["command"] == ["python", "-s", "solution.py", "task.md"]
    assert captured["cwd"] == run_dir / "platform-task"
    assert captured["env"]["LLM_MODE"] == "live"
    assert captured["env"]["LLM_FIRST"] == ("1" if llm_first else "0")
    assert result["llm_first"] is llm_first
    assert captured["env"]["PYTHONPATH"] == ""
    assert captured["env"]["OPENAI_MODEL"] == "explicit-test-model"
    assert settings["OPENAI_API_KEY"] not in json.dumps(result)
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert settings["OPENAI_API_KEY"] not in path.read_text()
