"""Run honest, isolated local benchmarks without network calls.

    python scripts/benchmark.py data/participants/*/task.md --time-budget 120 --max-iters 2

Only a copy under tasks/benchmark is passed to solution.py. Results contain the
real run report, process exit status, wall time, logs, and independent submission
contract checks. Validation scores are not scores on the hidden test answers.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_INPUTS = ("train.csv", "test.csv", "sample_submission.csv")
OPTIONAL_INPUTS = ("data_dictionary.csv",)


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = list(reader.fieldnames or [])
        if not columns or len(columns) != len(set(columns)):
            raise ValueError(f"Empty or duplicate CSV columns: {path.name}")
        rows = list(reader)
        if any(None in row or any(value is None for value in row.values()) for row in rows):
            raise ValueError(f"Malformed CSV rows: {path.name}")
        return columns, rows


def _finite_number(value: str) -> bool:
    try:
        return bool(value.strip()) and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _canonical_label(value: str) -> str | float:
    # Numeric labels 1 and 1.0 represent the same class; string labels stay exact.
    return float(value) if _finite_number(value) else value


def check_submission(task_dir: Path, submission: Path, report: dict | None = None,
                     *, input_dir: Path | None = None) -> dict:
    """Check schema, test row order, IDs, and finite/allowed predictions."""
    result = {"valid": False, "errors": []}
    errors = result["errors"]
    try:
        dataset = input_dir if input_dir is not None else task_dir
        sample_columns, sample = _read_csv(dataset / "sample_submission.csv")
        test_columns, test = _read_csv(dataset / "test.csv")
        train_columns, train = _read_csv(dataset / "train.csv")
        output_columns, rows = _read_csv(submission)
        id_candidates = [column for column in sample_columns if column in test_columns]
        if len(id_candidates) != 1:
            raise ValueError("Could not identify exactly one submission ID column")
        id_column = id_candidates[0]
        predictions = [column for column in sample_columns if column != id_column]
        result.update({"expected_columns": sample_columns, "actual_columns": output_columns,
                       "expected_rows": len(test), "actual_rows": len(rows), "id_column": id_column})
        if output_columns != sample_columns:
            errors.append("Output columns differ from sample_submission.csv (including order)")
            return result
        test_ids = [row[id_column] for row in test]
        row_ids = [row[id_column] for row in rows]
        if len(set(test_ids)) != len(test_ids):
            errors.append("Input test IDs are not unique")
        if len(rows) != len(test):
            errors.append("Prediction row count differs from test.csv")
        if row_ids != test_ids:
            errors.append("Output IDs or their order differ from test.csv")
        if len(set(row_ids)) != len(row_ids):
            errors.append("Output contains duplicate IDs")
        sample_ids = [row[id_column] for row in sample]
        if len(set(sample_ids)) != len(sample_ids):
            errors.append("Input sample IDs are not unique")
        if len(sample_ids) != len(test_ids) or set(sample_ids) != set(test_ids):
            errors.append("Input sample IDs differ from test.csv")
        if any(not row[column].strip() for row in rows for column in output_columns):
            errors.append("Output contains empty cells")

        hidden = [column for column in train_columns if column not in test_columns]
        target = hidden[0] if len(hidden) == 1 else None
        values = [row[target] for row in train] if target else []
        task_info = (report or {}).get("task", {})
        task_type = task_info.get("task_type", "") if isinstance(task_info, dict) else ""
        task_type = task_type or (report or {}).get("task_type", "")
        metadata = (report or {}).get("metadata", {})
        metric = None
        if isinstance(metadata, dict):
            task_type = task_type or metadata.get("type", metadata.get("task_type", ""))
            metric = metadata.get("metric", metadata.get("eval_metric"))
        markdown = (task_dir / "task.md").read_text(encoding="utf-8").lower()
        sample_values = [row[predictions[0]] for row in sample] if len(predictions) == 1 else []
        fractional_sample = (bool(sample_values) and all(_finite_number(value) and 0 <= float(value) <= 1
                                                       for value in sample_values)
                             and any(not float(value).is_integer() for value in sample_values))
        probability_format = task_type != "regression" and (
            len(predictions) > 1 or fractional_sample or metric in {"roc_auc", "logloss", "average_precision", "pr_auc"}
            or (not metric and bool(re.search(r"roc[\s_-]*auc|log[\s_-]*loss|pr[\s_-]*auc|auc[\s_-]*pr|average[\s_-]*precision", markdown)))
        )
        regression = task_type == "regression" or (
            not task_type and all(_finite_number(value) for value in values)
            and (len(set(values)) > 20 or bool(re.search(r"\brmsle\b|\brmse\b|\bmae\b|\bmse\b|\bmape\b|\br2\b|r²|регрессия", markdown)))
        )
        if probability_format:
            bad_probability = any(not _finite_number(row[column]) or not 0 <= float(row[column]) <= 1
                                  for row in rows for column in predictions)
            if bad_probability:
                errors.append("Probabilities must be finite and within [0, 1]")
            elif len(predictions) > 1 and any(abs(sum(float(row[column]) for column in predictions) - 1) > 1e-5
                                            for row in rows):
                errors.append("Class probabilities must sum to 1 in every row")
        elif regression:
            if any(not _finite_number(row[column]) for row in rows for column in predictions):
                errors.append("Regression predictions must be finite numbers")
            elif (metric == "rmsle" or (not metric and re.search(r"\brmsle\b", markdown))) and any(
                    float(row[column]) < 0 for row in rows for column in predictions):
                errors.append("RMSLE predictions must be nonnegative")
        elif target and len(predictions) == 1:
            allowed = {_canonical_label(value) for value in values}
            if any(_canonical_label(row[predictions[0]]) not in allowed for row in rows):
                errors.append("Classification predictions contain labels absent from train.csv")
        else:
            errors.append("Could not verify the target/output format")
        result["valid"] = not errors
    except (OSError, ValueError, KeyError, csv.Error) as error:
        errors.append(str(error))
    return result


def _copy_task(source: Path, destination: Path) -> dict[str, str]:
    source = source.resolve()
    task_md = source / "task.md" if source.is_dir() else source
    if not task_md.is_file():
        raise ValueError(f"Task Markdown file not found: {task_md}")
    directory = task_md.parent
    files = {path.name.lower(): path for path in directory.iterdir() if path.is_file()}
    missing = [name for name in REQUIRED_INPUTS if name not in files]
    if missing:
        raise ValueError(f"Missing task inputs in {directory}: {', '.join(missing)}")
    destination.mkdir(parents=True, exist_ok=False)
    selected = [(task_md, "task.md")]
    selected.extend((files[name], name) for name in (*REQUIRED_INPUTS, *OPTIONAL_INPUTS) if name in files)
    hashes = {}
    for path, name in selected:
        if path.is_symlink():
            raise ValueError(f"Task input cannot be a symlink: {path}")
        shutil.copy2(path, destination / name)
        with (destination / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def _stop_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    else:
        process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait()


def run_task(source: Path, workspace: Path, python: Path, time_budget: int, max_iters: int) -> dict:
    started = time.monotonic()
    result = {"source": str(source.resolve()), "workspace": str(workspace), "mode": "mock",
              "time_budget_seconds": time_budget, "max_iters": max_iters, "ok": False}
    try:
        result["input_sha256"] = _copy_task(source, workspace)
        artifacts = workspace / "run_artifacts"
        submission = workspace / "submission.csv"
        env = dict(os.environ)
        env.update({"LLM_MODE": "mock", "OPENAI_API_KEY": "", "OPENAI_MODEL": "", "OPENAI_BASE_URL": "",
                    "TIME_BUDGET_SECONDS": str(time_budget),
                    "TIME_BUFFER_SECONDS": str(min(10, max(1, time_budget // 10))),
                    "MAX_ITERS": str(max_iters), "RUN_ARTIFACTS_DIR": str(artifacts),
                    "SUBMISSION_PATH": str(submission), "PYTHONHASHSEED": "42",
                    "PYTHONUNBUFFERED": "1"})
        log_path = workspace / "solution.log"
        result["log_path"] = str(log_path)
        command = [str(python), str(ROOT / "solution.py"), str(workspace / "task.md")]
        result["command"] = command
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=os.name == "posix")
            try:
                process.wait(timeout=time_budget + 15)
                result["timed_out"] = False
            except subprocess.TimeoutExpired:
                result["timed_out"] = True
                _stop_process(process)
            except BaseException:
                _stop_process(process)
                raise
            result["exit_code"] = process.returncode

        report_path = artifacts / "report.json"
        result["report_path"] = str(report_path)
        report = None
        try:
            payload = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Run report is not a JSON object")
            report = payload
            result["report"] = report
            result["metadata"] = report.get("metadata", {})
            result["reported_seconds"] = report.get("elapsed_seconds")
            best = report.get("best") or {}
            if isinstance(best, dict):
                result["best_metric"] = {"name": best.get("metric_name"), "value": best.get("metric_value")}
        except (OSError, ValueError) as error:
            result["report_error"] = str(error)
        result["contract"] = check_submission(workspace, submission, report)
    except (OSError, ValueError) as error:
        result["error"] = str(error)
    result["wall_seconds"] = round(time.monotonic() - started, 3)
    classify_run(result)
    return result


def classify_run(result: dict) -> None:
    """Keep a valid output, a healthy process, and model readiness distinct."""
    report = result.get("report")
    status = report.get("status") if isinstance(report, dict) else None
    best = report.get("best") if isinstance(report, dict) else None
    result["report_status"] = status
    result["contract_valid"] = bool(result.get("contract", {}).get("valid"))
    result["quality_ready"] = bool(isinstance(best, dict) and best)
    failed_status = status in {"worker_error", "research_error", "interrupted", "running"}
    result["ok"] = (result.get("exit_code") == 0 and not result.get("timed_out", False)
                    and isinstance(report, dict) and result["contract_valid"] and not failed_status)
    cautions = []
    if not result["quality_ready"]:
        cautions.append("No trained-model checkpoint with current validation metadata; output may be safety-only")
    if status == "checkpoint_metadata_incomplete":
        cautions.append("Current CSV has no committed model/metric metadata; its quality is unknown")
    if not status and isinstance(report, dict):
        cautions.append("Run report has no completion status")
    result["cautions"] = cautions
    result["readiness"] = "failed" if not result["ok"] else ("ready" if result["quality_ready"] else "caution")


def _safe_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _safe_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_json(item) for item in value]
    return value


def _cell(value) -> str:
    return str(value if value is not None else "—").replace("|", "\\|").replace("\n", " ")


def write_summary(output_dir: Path, summary: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark.json").write_text(
        json.dumps(_safe_json(summary), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = ["# Локальный benchmark", "", f"Запуск: `{summary['run_id']}`. LLM: **mock**, без сетевых запросов.",
             "", "Все входные данные скопированы в отдельный каталог. Исходные task/data не изменяются.",
             "Метрики в report.json рассчитаны на локальной валидации; ответы скрытого test недоступны.",
             "`contract_valid` проверяет CSV. `ok` также требует успешный процесс без ошибки worker/research. "
             "`quality_ready` означает наличие checkpoint обученной модели; это не гарантия качества скрытого test. "
             "Страховочный ответ допускает operational OK с отметкой caution.",
             "", "| Задача | Процесс | Контракт | Готовность | Время wall / report, с | Метрика validation | Этап / статус |",
             "|---|---:|---|---|---:|---|---|"]
    for run in summary["runs"]:
        report = run.get("report", {})
        best = run.get("best_metric", {})
        metric = (f"{best.get('name')} = {best['value']:.6g}"
                  if isinstance(best.get("value"), (int, float)) else "—")
        lines.append("| " + " | ".join(_cell(value) for value in [
            Path(run["source"]).parent.name if Path(run["source"]).suffix else Path(run["source"]).name,
            "timeout" if run.get("timed_out") else run.get("exit_code"),
            "OK" if run.get("contract", {}).get("valid") else "FAIL",
            run.get("readiness", "failed"),
            f"{run['wall_seconds']} / {run.get('reported_seconds', '—')}", metric,
            f"{report.get('stage', '—')} / {report.get('status', 'report отсутствует')}",
        ]) + " |")
    for run in summary["runs"]:
        lines.extend(["", f"## {_cell(run['source'])}", "", f"- Рабочая копия: `{run['workspace']}`"])
        if run.get("report_path"):
            lines.append(f"- Полный отчёт: `{run['report_path']}`")
        if run.get("log_path"):
            lines.append(f"- Лог: `{run['log_path']}`")
        for key in ("error", "report_error"):
            if key in run:
                lines.append(f"- Ошибка: {_cell(run[key])}")
        lines.extend(f"- Проверка контракта: {_cell(error)}" for error in run.get("contract", {}).get("errors", []))
        lines.extend(f"- Внимание: {_cell(caution)}" for caution in run.get("cautions", []))
        if run.get("report"):
            # Preserve real report fields verbatim in JSON; Markdown links point to it.
            lines.append("- Значения метрик, схема валидации и история экспериментов: см. полный отчёт.")
    (output_dir / "benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", type=Path, help="Task Markdown paths or task directories")
    parser.add_argument("--time-budget", type=int, default=120, help="Per-task wall time budget in seconds")
    parser.add_argument("--max-iters", type=int, default=2, help="Maximum research iterations after the core")
    parser.add_argument("--output-dir", type=Path, help="Summary destination (default: run directory/results)")
    local_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    parser.add_argument("--python", type=Path, default=local_python if local_python.is_file() else Path(sys.executable))
    args = parser.parse_args()
    if args.time_budget < 1 or args.max_iters < 0:
        parser.error("--time-budget must be positive and --max-iters must be nonnegative")
    # Resolving a virtualenv's python symlink would bypass its site-packages.
    python = args.python.expanduser().absolute()
    if not python.is_file():
        parser.error(f"Python executable not found: {python}")
    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S-%fZ")
    run_dir = ROOT / "tasks" / "benchmark" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    output_dir = args.output_dir.resolve() if args.output_dir else run_dir / "results"
    summary = {"schema_version": 1, "run_id": run_id, "mode": "mock",
               "started_at_utc": datetime.now(timezone.utc).isoformat(), "runs": []}
    for number, source in enumerate(args.tasks, 1):
        source_name = source.parent.name if source.suffix else source.name
        slug = re.sub(r"[^\w.-]+", "-", source_name, flags=re.UNICODE).strip(".-") or "task"
        workspace = run_dir / f"{number:02d}-{slug}"
        print(f"[{number}/{len(args.tasks)}] {source} → {workspace}", flush=True)
        result = run_task(source, workspace, python, args.time_budget, args.max_iters)
        summary["runs"].append(result)
        # Persist progress after every task, including a process failure or timeout.
        write_summary(output_dir, summary)
        print(f"  {result['readiness'].upper()} in {result['wall_seconds']:.1f}s "
              f"(contract_valid={result['contract_valid']}, quality_ready={result['quality_ready']})", flush=True)
    summary["ok"] = all(run["ok"] for run in summary["runs"])
    summary["quality_ready"] = all(run["quality_ready"] for run in summary["runs"])
    write_summary(output_dir, summary)
    print(f"JSON: {output_dir / 'benchmark.json'}\nMarkdown: {output_dir / 'benchmark.md'}")
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
