"""Platform launch evidence must not silently inherit developer configuration."""
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import reproduce_boosters as repro
from scripts.package_solution import ARCHIVE_NAMES


PROVIDER = {"OPENAI_API_KEY": "synthetic-test-credential-keep-private",
            "OPENAI_BASE_URL": "https://proxy.invalid/v1", "OPENAI_MODEL": "test-qwen"}


def test_host_tuning_credentials_and_proxy_cannot_change_deployed_defaults(tmp_path, monkeypatch):
    contaminated = {"LLM_RESEARCH_MODE": "config", "LLM_FIRST": "1", "MAX_ITERS": "0",
                    "TIME_BUFFER_SECONDS": "0", "FULL_REFIT": "0", "CV_FOLDS": "9",
                    "ML_THREADS": "123", "HTTP_PROXY": "https://some-proxy.invalid",
                    "PYTHONPATH": "/outside/repository", "PYTHONSTARTUP": "/outside/startup.py",
                    "SUBMISSION_PATH": "/outside/result.csv", "RUN_ARTIFACTS_DIR": "/outside/report",
                    "UNRELATED_API_SECRET": "other-secret"}
    for name, value in contaminated.items():
        monkeypatch.setenv(name, value)
    environment = repro.isolated_environment(tmp_path, PROVIDER, {})
    assert not (set(environment) & set(contaminated))
    assert environment["OPENAI_API_KEY"] == PROVIDER["OPENAI_API_KEY"]
    assert environment["HOME"] == str(tmp_path / ".runtime-home")
    assert "LLM_MODE" not in environment  # Exercise normal live autodetection.
    assert set(environment) == {"PATH", "HOME", "TMPDIR", "LANG", "PYTHONNOUSERSITE", *PROVIDER}


def test_optional_limits_are_explicit_and_no_dotenv_is_ever_loaded(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("LLM_RESEARCH_MODE=config\nAPI_SECRET=never-load\n")
    environment = repro.isolated_environment(tmp_path, PROVIDER,
        {"time_budget": 123, "max_iters": 0, "token_budget": None})
    assert environment["TIME_BUDGET_SECONDS"] == "123"
    assert environment["MAX_ITERS"] == "0"
    assert "LLM_TOKEN_BUDGET" not in environment and "API_SECRET" not in environment
    assert repro.isolated_environment(tmp_path, PROVIDER, {}, mock=True)["LLM_MODE"] == "mock"
    assert not (set(PROVIDER) & set(repro.isolated_environment(tmp_path, PROVIDER, {}, mock=True)))
    with pytest.raises(ValueError, match="override"):
        repro.isolated_environment(tmp_path, PROVIDER, {"unknown": 1})


def test_container_runs_existing_image_with_cpu_ram_caps_without_key_in_argv(tmp_path):
    environment = repro.isolated_environment(tmp_path, PROVIDER, {}, container=True)
    command = repro.docker_command("local-only-image", tmp_path, environment, name="unique-run")
    assert command[:2] == ["docker", "run"] and "--rm" not in command
    assert "--rm" in repro.docker_command("local-only-image", tmp_path, environment)
    assert "--pull=never" in command and "--cpus=8" in command and "--memory=32g" in command
    assert command[-3:] == ["--entrypoint", "python3", "local-only-image"]
    assert "OPENAI_API_KEY" in command and PROVIDER["OPENAI_API_KEY"] not in " ".join(command)
    assert "HOME=/work/.runtime-home" in command
    assert "TMPDIR=/work/.runtime-tmp" in command
    assert "--workdir=/work" in command
    if os.name == "posix":
        assert command[command.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
    smaller = repro.docker_command("local-only-image", tmp_path, environment,
                                   context="colima-boosters-repro", memory_gib=8)
    assert smaller[:4] == ["docker", "--context", "colima-boosters-repro", "run"]
    assert "--memory=8g" in smaller and "--memory-swap=8g" in smaller


def test_container_control_preserves_daemon_context_without_forwarding_it_into_ml(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "unix:///some/local-daemon.sock")
    monkeypatch.setenv("HOME", "/host/controller-home")
    monkeypatch.setenv("TMPDIR", "/host/controller-temp")
    environment = repro.isolated_environment(tmp_path, PROVIDER, {}, container=True)
    controller = repro.controller_environment(environment, "image")
    assert controller["HOME"] == "/host/controller-home"
    assert controller["DOCKER_HOST"] == "unix:///some/local-daemon.sock"
    assert controller["TMPDIR"] == "/host/controller-temp"
    assert "DOCKER_HOST" not in repro.docker_command("image", tmp_path, environment)
    assert environment["HOME"] == "/work/.runtime-home"
    assert repro.controller_environment(environment, None) is environment


def test_preflight_reports_every_pin_including_missing_and_indirect_packages(tmp_path):
    import sys
    (tmp_path / "requirements.txt").write_text(
        "# Python 3.12\npsutil==0.0.0\nnonexistent-hackathon-test[extra]==1.2.3\n")
    environment = repro.isolated_environment(tmp_path, {}, {}, mock=True)
    snapshot = repro.runtime_preflight(Path(sys.executable), tmp_path, environment)
    assert snapshot["python"] and snapshot["system"] and snapshot["physical_memory_bytes"] > 0
    assert snapshot["all_official_dependencies_match"] is False
    rows = {row["distribution"]: row for row in snapshot["dependencies"]}
    assert rows["psutil"]["installed"] and rows["psutil"]["matches"] is False
    assert rows["nonexistent-hackathon-test"]["installed"] is None
    assert rows["nonexistent-hackathon-test"]["required"] == "1.2.3"


def test_reproduction_gaps_never_claim_mac_recreates_linux_or_hidden_score():
    gaps = repro.reproduction_gaps({"system": "Darwin", "python_312": True,
        "physical_memory_bytes": 16 * 1024**3, "all_official_dependencies_match": False},
        {"time_budget": 30}, None)
    assert any("Linux" in gap for gap in gaps)
    assert any("32 GiB" in gap for gap in gaps)
    assert any("dependency" in gap for gap in gaps)
    assert any("overrides" in gap for gap in gaps)
    assert any("hidden scoring" in gap for gap in gaps)


@pytest.mark.parametrize("corrupt_source,corrupt_csv,redaction_failure", [
    (False, False, None), (True, False, None), (False, True, None),
    (False, False, "read"), (False, False, "write")])
def test_exact_task_cwd_launch_independently_checks_zip_modules_csv_and_secret_redaction(
        tmp_path, monkeypatch, corrupt_source, corrupt_csv, redaction_failure):
    source = tmp_path / "source"
    source.mkdir()
    (source / "task.md").write_text("RMSE regression: predict target")
    (source / "train.csv").write_text("id,x,target\n1,2,3\n2,3,4\n")
    (source / "test.csv").write_text("id,x\n9,5\n")
    (source / "sample_submission.csv").write_text("id,target\n9,0\n")
    archive = tmp_path / "solution.zip"
    with ZipFile(archive, "w") as zipped:
        for name in ARCHIVE_NAMES:
            zipped.writestr(name, "" if name == "requirements.txt" else "# valid flat source\n")
    module_hashes = {name: hashlib.sha256(b"# valid flat source\n").hexdigest()
                     for name in ARCHIVE_NAMES if name.endswith(".py")}
    captured = {}

    def preflight(python, cwd, environment, docker_image, docker_context, docker_memory_gib):
        assert not (cwd / ".env").exists()
        return {"system": "Linux", "python_312": True, "physical_memory_bytes": 32 * 1024**3,
                "all_official_dependencies_match": True, "dependencies": []}

    def execute(command, cwd, environment, log_path, wall_limit, docker_name, docker_context):
        captured.update(command=command, cwd=cwd, environment=environment, wall_limit=wall_limit)
        assert (cwd / "solution.py").exists() and not (cwd / "pipeline").exists()
        (cwd / "submission.csv").write_text("id,target\n9,3.5\n")
        digest = hashlib.sha256((cwd / "submission.csv").read_bytes()).hexdigest()
        if corrupt_source:
            module_hashes["solution.py"] = "0" * 64
        artifacts = cwd / "run_artifacts"
        artifacts.mkdir()
        report = {"status": "completed", "stage": "core", "best": {"metric_value": 1.0},
                  "metadata": {"type": "regression", "metric": "rmse", "source_sha256": module_hashes},
                  "submission_sha256": digest, "output_sha256": "wrong" if corrupt_csv else digest,
                  "accidental_echo": PROVIDER["OPENAI_API_KEY"]}
        (artifacts / "report.json").write_text(json.dumps(report))
        log_path.write_text("accidental echo " + PROVIDER["OPENAI_API_KEY"])
        captured["execution_ready"] = True
        return {"exit_code": 0, "timed_out": False, "wall_seconds": 1}

    monkeypatch.setattr(repro, "runtime_preflight", preflight)
    monkeypatch.setattr(repro, "_supervise", execute)
    output = tmp_path / "run"
    blocked = output / "platform-task" / "run_artifacts" / "report.json"
    original_read, original_write = Path.read_text, Path.write_text

    def deny_read(path, *args, **kwargs):
        if captured.get("execution_ready") and path == blocked and redaction_failure == "read":
            raise PermissionError("unsafe exception text " + PROVIDER["OPENAI_API_KEY"])
        return original_read(path, *args, **kwargs)

    def deny_write(path, *args, **kwargs):
        if captured.get("execution_ready") and path == blocked and redaction_failure == "write":
            raise PermissionError("unsafe exception text " + PROVIDER["OPENAI_API_KEY"])
        return original_write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_read)
    monkeypatch.setattr(Path, "write_text", deny_write)
    result = repro.reproduce(source / "task.md", archive, output, Path("/local/bin/python3"), PROVIDER)
    assert captured["command"] == ["/local/bin/python3", "solution.py", "task.md"]
    assert captured["cwd"] == output / "platform-task" and captured["wall_limit"] == 10800
    assert "SUBMISSION_PATH" not in captured["environment"]
    assert "RUN_ARTIFACTS_DIR" not in captured["environment"]
    if redaction_failure != "read":
        assert result["contract_valid"] and result["quality_ready"]
        assert result["runtime_sources_match_archive"] is (not corrupt_source)
        assert result["report_csv_hash_matches"] is (not corrupt_csv)
    assert result["reproduction_passed"] is (not corrupt_source and not corrupt_csv and not redaction_failure)
    summary = json.loads((output / "reproduction.public.json").read_text())
    assert summary["raw_output_redaction"]["complete"] is (redaction_failure is None)
    if redaction_failure:
        assert result["ok"] is False and result["readiness"] == "failed"
        assert summary["raw_output_redaction"]["errors"] == [{"artifact": "report.json",
            "operation": redaction_failure, "error_type": "PermissionError"}]
        assert "unsafe exception text" not in json.dumps(summary)
        assert summary["reproduction_passed"] is False
    assert PROVIDER["OPENAI_API_KEY"] not in json.dumps(result)
    for path in output.rglob("*"):
        if path.is_file():
            if redaction_failure and path == blocked:
                # The summary must be safe even when this raw file cannot be sanitized.
                assert PROVIDER["OPENAI_API_KEY"] in original_read(path)
            else:
                assert PROVIDER["OPENAI_API_KEY"] not in path.read_text()


def test_timeout_stops_entire_supervised_process_and_reports_it(tmp_path, monkeypatch):
    import sys
    result = repro._supervise([sys.executable, "-c", "import time; time.sleep(10)"], tmp_path,
        repro.isolated_environment(tmp_path, {}, {}, mock=True), tmp_path / "log.txt", 0.1)
    assert result["timed_out"] and result["exit_code"] != 0
    assert result["wall_seconds"] < 5


def test_container_timeout_stops_correct_context_and_kills_if_stop_hangs(tmp_path, monkeypatch):
    import subprocess
    calls = []

    class Process:
        returncode = None

        def poll(self):
            return self.returncode

    process = Process()
    monkeypatch.setattr(repro.subprocess, "Popen", lambda *args, **kwargs: process)

    def control(command, **kwargs):
        calls.append(command)
        if "stop" in command:
            raise subprocess.TimeoutExpired("own-container-stop", 15)
        return subprocess.CompletedProcess(command, 0, stdout="{}")

    def stop_client(target):
        assert target is process
        target.returncode = -15

    monkeypatch.setattr(repro.subprocess, "run", control)
    monkeypatch.setattr(repro, "_stop_process", stop_client)
    result = repro._supervise(["docker", "run"], tmp_path, {}, tmp_path / "log", 0,
                              "unique-own-container", "colima-boosters-repro")
    assert result["timed_out"] and result["exit_code"] == -15
    assert result["peak_process_tree_rss_bytes"] is None
    assert calls[:2] == [
        ["docker", "--context", "colima-boosters-repro", "stop", "--time=2", "unique-own-container"],
        ["docker", "--context", "colima-boosters-repro", "kill", "unique-own-container"]]
    assert "inspect" in calls[2] and "rm" in calls[3]


def test_oom_diagnostics_are_saved_before_removal_and_sensitive_extra_state_is_ignored(tmp_path, monkeypatch):
    import subprocess
    events = []
    evidence = tmp_path / "docker-state.public.json"

    def control(command, **kwargs):
        events.append(command)
        if "inspect" in command:
            return subprocess.CompletedProcess(command, 0, stdout=json.dumps({
                "Status": "exited", "OOMKilled": True, "ExitCode": 137,
                "Error": "", "FinishedAt": "2026-10-23T14:00:00Z",
                "Health": {"Log": ["unrelated private diagnostic"]}}))
        assert evidence.is_file()  # Evidence must survive even if removal then fails.
        assert json.loads(evidence.read_text())["state"]["OOMKilled"] is True
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(repro.subprocess, "run", control)
    result = repro._finish_container("unique-own-container", "selected-context", {}, evidence)
    assert result["state"]["OOMKilled"] and result["state"]["ExitCode"] == 137
    assert "Health" not in result["state"]
    assert ["inspect" in command for command in events] == [True, False]
    assert events[-1] == ["docker", "--context", "selected-context", "rm", "--force", "unique-own-container"]
