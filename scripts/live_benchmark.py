"""Run a flat platform ZIP against real Qwen on isolated copies of public tasks.

    python scripts/live_benchmark.py TASK/task.md --archive dist/solution.zip

Configuration comes only from OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL;
the CLI loads local .env with override=False. There is no provider fallback here.
An operational CSV and an evaluated live hypothesis are independent conclusions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from uuid import uuid4
from urllib.parse import urlsplit

try:
    from .benchmark import _copy_task, check_submission, classify_run
    from .smoke_package import _copy_platform_files, _run_solution
except ImportError:
    from benchmark import _copy_task, check_submission, classify_run
    from smoke_package import _copy_platform_files, _run_solution

ROOT = Path(__file__).resolve().parents[1]
CONFIG_FIELDS = ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL")
OFFICIAL_DEFAULT_MODEL = "qwen/qwen3.8-27b"
_KEY_PATTERN = re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b")
_LOCAL_PATH = re.compile(r"(?:/Users/|/home/|/private/|/var/folders/|[A-Za-z]:\\)[^\s\"'<>]*")


def configured_provider(environment: dict) -> dict[str, str]:
    """Validate explicit provider settings without printing any supplied values."""
    configuration = {name: str(environment.get(name, "")).strip() for name in CONFIG_FIELDS}
    configuration["OPENAI_MODEL"] = configuration["OPENAI_MODEL"] or OFFICIAL_DEFAULT_MODEL
    missing = [name for name, value in configuration.items() if not value]
    if missing:
        raise ValueError("Missing explicit live configuration: " + ", ".join(missing))
    try:
        endpoint = urlsplit(configuration["OPENAI_BASE_URL"])
        valid = (endpoint.scheme in {"https", "http"} and bool(endpoint.hostname)
                 and endpoint.username is None and endpoint.password is None
                 and not endpoint.query and not endpoint.fragment)
        endpoint.port  # Reject malformed port syntax without exposing the URL.
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("OPENAI_BASE_URL must be an explicit HTTP(S) endpoint without credentials/query/fragment")
    return configuration


def load_local_environment(path: Path | None = None) -> None:
    """CLI only. Existing environment values always take precedence."""
    from dotenv import load_dotenv
    load_dotenv(path or ROOT / ".env", override=False)


def _kind(event: dict) -> str:
    return event.get("kind", event.get("event", ""))


def _generated_pipeline_evidence(events: list[dict], evaluated: list[dict]) -> list[dict]:
    """Match trusted runner completion to its independently scored live proposal.

    A live configuration, a returned source string, or an execution that failed
    halfway through CV is not proof that Qwen's training program was evaluated.
    Both events must identify the same source bytes and research iteration.
    """
    completed = {}
    for event in events:
        digest, iteration = event.get("code_sha256"), event.get("iteration")
        if (_kind(event) != "pipeline_execution" or event.get("source") != "live"
                or event.get("status") != "completed"
                or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                or type(iteration) is not int or iteration < 1):
            continue
        successful, expected = event.get("successful_folds"), event.get("expected_folds")
        if type(successful) is int and type(expected) is int and successful == expected and expected >= 1:
            completed[(iteration, digest)] = event
    results = []
    seen = set()
    for hypothesis in evaluated:
        digest, iteration = hypothesis.get("code_sha256"), hypothesis.get("iteration")
        if (hypothesis.get("proposal_type") != "python_pipeline"
                or not isinstance(digest, str) or type(iteration) is not int):
            continue
        key = iteration, digest
        execution = completed.get(key)
        if execution is None or key in seen:
            continue
        seen.add(key)
        results.append({**{name: hypothesis[name] for name in
                         ("iteration", "source", "status", "accepted", "metric_name", "metric_value", "seconds")
                         if name in hypothesis},
                        "code_sha256": digest, "successful_folds": execution["successful_folds"],
                        "expected_folds": execution["expected_folds"]})
    return results


def live_evidence(report: dict | None) -> dict:
    report = report or {}
    events = [event for event in report.get("events", []) if isinstance(event, dict)]
    hypotheses = [event for event in events if _kind(event) == "hypothesis"]
    evaluated = [event for event in hypotheses
                 if event.get("source") == "live" and event.get("status") in {"accepted", "rejected"}
                 and type(event.get("metric_value")) in (int, float)
                 and math.isfinite(event["metric_value"])]
    keep = ("iteration", "source", "status", "accepted", "metric_name", "metric_value", "seconds")
    observations = [event.get("detail", {}).get("tokens_used") for event in events
                    if isinstance(event.get("detail"), dict)]
    observed = max([value for value in observations if type(value) is int and value >= 0], default=0)
    total = report.get("tokens_used")
    pipelines = _generated_pipeline_evidence(events, evaluated)
    return {"live_verified": bool(evaluated),
            "live_status": "verified" if evaluated else "no_evaluated_live_hypothesis",
            "generated_pipeline_verified": bool(pipelines),
            "generated_pipeline_status": "verified" if pipelines else "no_completed_scored_live_pipeline",
            "generated_pipeline_experiments": pipelines,
            "live_experiments": [{key: event[key] for key in keep if key in event} for event in evaluated],
            "hypothesis_source_counts": dict(Counter(event.get("source", "unknown") for event in hypotheses)),
            "event_source_counts": dict(Counter(event["source"] for event in events if event.get("source"))),
            "tokens_used": total if type(total) is int and total >= 0 else observed,
            "token_usage": {"reported_total": total, "max_observed": observed,
                            "note": "Runtime accounting can include reserved tokens after uncertain API outcomes"},
            "checkpoints": [{key: event[key] for key in ("stage", "metric_name", "metric_value", "elapsed_seconds")
                             if key in event} for event in events if _kind(event) == "checkpoint"]}


def sanitize_public(value, secrets: tuple[str, ...] = (), root: Path = ROOT):
    """Produce a portable export; never dump environment or credential values."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            safe_key = sanitize_public(str(key), secrets, root)
            safe_key = _unique_key(safe_key, result)
            result[safe_key] = ("<redacted>" if str(key).lower() in {
                "openai_api_key", "api_key", "authorization", "password", "secret", "environment", "env"
            } else sanitize_public(item, secrets, root))
        return result
    if isinstance(value, (list, tuple)):
        return [sanitize_public(item, secrets, root) for item in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "<redacted>")
        value = _KEY_PATTERN.sub("<redacted>", value)
        value = value.replace(str(root.resolve()) + os.sep, "")
        value = value.replace(str(root.resolve()), ".")
        return _LOCAL_PATH.sub("<local-path>", value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _unique_key(key: str, existing: dict) -> str:
    """Redaction can merge distinct keys; preserve each field without leaking it."""
    candidate, number = key, 2
    while candidate in existing:
        candidate = f"{key}__{number}"
        number += 1
    return candidate


def _redact_credentials(value, secret: str):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            safe_key = _unique_key(_redact_credentials(str(key), secret), result)
            result[safe_key] = ("<redacted>" if str(key).lower() in {"openai_api_key", "api_key", "authorization"}
                                else _redact_credentials(item, secret))
        return result
    if isinstance(value, list):
        return [_redact_credentials(item, secret) for item in value]
    if isinstance(value, str):
        return value.replace(secret, "<redacted>")
    return value


def export_public(value: dict, path: Path, secrets: tuple[str, ...] = ()) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sanitize_public(value, secrets), ensure_ascii=False,
                               indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_live_task(source: Path, archive: Path, run_dir: Path, python: Path,
                  configuration: dict, time_budget: int = 1200, max_iters: int = 8,
                  token_budget: int = 32000, threads: int = 4, llm_first: bool = True,
                  require_generated_pipeline: bool = False) -> dict:
    configuration = configured_provider(configuration)
    started = time.monotonic()
    run_dir = run_dir.resolve()
    archive = archive.resolve()
    task_dir = run_dir / "platform-task"
    result = {"source": str(source.resolve()), "archive": str(archive), "workspace": str(task_dir),
              "mode": "live", "time_budget_seconds": time_budget, "max_iters": max_iters,
              "token_budget": token_budget, "threads": threads, "llm_first": bool(llm_first),
              "require_generated_pipeline": bool(require_generated_pipeline),
              "provider_model": configuration["OPENAI_MODEL"],
              "endpoint_sha256": hashlib.sha256(configuration["OPENAI_BASE_URL"].encode()).hexdigest(),
              "explicit_endpoint": True, "live_verified": False, "ok": False}
    key = configuration["OPENAI_API_KEY"]
    log_path = run_dir / "solution.log"
    report = None
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
        copied = _copy_platform_files(archive, run_dir / "runtime")
        result["archive_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        result["input_sha256"] = _copy_task(source, task_dir)
        for name in copied:
            shutil.copy2(run_dir / "runtime" / name, task_dir / name)
        result["platform_copied_files"] = copied
        result["platform_copy_emulated"] = True
        artifacts = task_dir / "run_artifacts"
        submission = task_dir / "submission.csv"
        env = dict(os.environ)
        env.update(configuration)
        env.update({"PYTHONPATH": "", "LLM_MODE": "live", "PYTHONUNBUFFERED": "1",
                    "TIME_BUDGET_SECONDS": str(time_budget), "TIME_BUFFER_SECONDS": "15",
                    "MAX_ITERS": str(max_iters), "LLM_TOKEN_BUDGET": str(token_budget),
                    "LLM_FIRST": "1" if llm_first else "0",
                    "CV_FOLDS": "3", "ML_THREADS": str(threads), "OMP_NUM_THREADS": str(threads),
                    "OPENBLAS_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
                    "NUMEXPR_NUM_THREADS": str(threads), "RUN_ARTIFACTS_DIR": str(artifacts),
                    "SUBMISSION_PATH": str(submission)})
        for name in ("PYTHONHOME", "PYTHONSTARTUP"):
            env.pop(name, None)
        command = [str(python), "-s", "solution.py", "task.md"]
        result.update(command=command, log_path=str(log_path))
        result["exit_code"], result["timed_out"] = _run_solution(command, task_dir, env, log_path, time_budget)
        report_path = artifacts / "report.json"
        result["report_path"] = str(report_path)
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Report must be an object")
            report = payload
            result["report"] = report
            result["reported_seconds"] = report.get("elapsed_seconds")
            best = report.get("best") or {}
            result["best_metric"] = {"name": best.get("metric_name"), "value": best.get("metric_value")}
        except (OSError, ValueError) as error:
            result["report_error"] = {"error_type": type(error).__name__}
        result["contract"] = check_submission(task_dir, submission, report)
    except Exception as error:
        # Messages from SDK/subprocess exceptions can embed URLs or credentials.
        result["error"] = {"error_type": type(error).__name__}
    finally:
        # Runtime normally redacts SDK errors too. Guard all textual output files
        # independently without ever reading environment files or source inputs.
        textual_outputs = [log_path] + [task_dir / "run_artifacts" / name for name in
                                       ("report.json", "report.html", "experiments.jsonl", "best_config.json")]
        for path in textual_outputs:
            if path.is_file():
                text = path.read_text(encoding="utf-8", errors="replace")
                if key in text:
                    path.write_text(text.replace(key, "<redacted>"), encoding="utf-8")
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    classify_run(result)
    result.update(live_evidence(report))
    result = _redact_credentials(result, key)
    result["live_run_passed"] = bool(result["ok"] and result["quality_ready"] and result["live_verified"]
                                      and (not require_generated_pipeline or result["generated_pipeline_verified"]))
    if run_dir.is_dir():
        # Internal JSON preserves exact report/provenance; even it redacts known keys.
        (run_dir / "live-result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        export_public(result, run_dir / "live-result.public.json", (key,))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", type=Path)
    parser.add_argument("--archive", type=Path, default=ROOT / "dist" / "solution.zip")
    parser.add_argument("--time-budget", type=int, default=1200)
    parser.add_argument("--max-iters", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=32000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--llm-first", type=int, choices=(0, 1), default=1,
                        help="1: early API check; 0: use the deployed scheduler (pipeline-first in pipeline mode)")
    parser.add_argument("--require-generated-pipeline", action="store_true",
                        help="Fail unless live Qwen source completed every CV fold and was independently scored")
    parser.add_argument("--output-dir", type=Path, help="Destination for sanitized summary exports")
    local_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    parser.add_argument("--python", type=Path, default=local_python if local_python.is_file() else Path(sys.executable))
    args = parser.parse_args()
    if not (1 <= args.time_budget <= 10800 and 1 <= args.max_iters <= 100
            and 1 <= args.token_budget <= 2000000 and 1 <= args.threads <= 8):
        parser.error("Invalid time/iteration/token/thread limits")
    try:
        load_local_environment()
        configuration = configured_provider(os.environ)
    except Exception as error:
        # Configuration validation uses field names only; never echo actual values.
        parser.exit(1, f"Live configuration failed ({type(error).__name__}); check explicit OPENAI settings\n")
    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S-%fZ") + "-" + uuid4().hex[:12]
    base = ROOT / "tasks" / "live-benchmark" / run_id
    summary = {"schema_version": 1, "run_id": run_id, "mode": "live", "runs": []}
    python = args.python.expanduser().absolute()
    for number, source in enumerate(args.tasks, 1):
        print(f"Live task {number}/{len(args.tasks)}: starting isolated platform run", flush=True)
        result = run_live_task(source, args.archive, base / f"task-{number:02d}", python, configuration,
                               args.time_budget, args.max_iters, args.token_budget, args.threads,
                               bool(args.llm_first), args.require_generated_pipeline)
        summary["runs"].append(result)
        print(f"  operational_ok={result['ok']} contract_valid={result['contract_valid']} "
              f"live_verified={result['live_verified']} tokens_used={result['tokens_used']} "
              f"generated_pipeline_verified={result['generated_pipeline_verified']} "
              f"wall_seconds={result['wall_seconds']}", flush=True)
        export_public(summary, (args.output_dir or base) / "live-benchmark.public.json",
                      (configuration["OPENAI_API_KEY"],))
    summary["live_run_passed"] = all(run["live_run_passed"] for run in summary["runs"])
    output = (args.output_dir or base) / "live-benchmark.public.json"
    export_public(summary, output, (configuration["OPENAI_API_KEY"],))
    print(f"Sanitized summary: {output}")
    return 0 if summary["live_run_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
