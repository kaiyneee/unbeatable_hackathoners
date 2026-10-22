"""Extract a release ZIP and exercise its entry point without importing repo code.

    python scripts/smoke_package.py dist/solution.zip --time-budget 10

All generated inputs, reports, and logs live under tasks/packaged-smoke. The
solution subprocess runs from the extracted folder with PYTHONPATH cleared.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile

try:
    from .benchmark import _stop_process, check_submission, classify_run
    from .package_solution import validate_archive
except ImportError:  # Direct invocation: python scripts/smoke_package.py
    from benchmark import _stop_process, check_submission, classify_run
    from package_solution import validate_archive


ROOT = Path(__file__).resolve().parents[1]


def _tiny_task(directory: Path) -> Path:
    directory.mkdir()
    rng = random.Random(42)
    train = []
    test = []
    for number in range(160):
        x, z = rng.uniform(-3, 3), rng.uniform(-1, 1)
        category = "north" if number % 2 else "south"
        row = {"id": number, "x": x, "z": z, "region": category}
        if number < 144:
            train.append({**row, "target": 30 + 4 * x - 2 * z + (3 if category == "north" else 0)})
        else:
            test.append(row)
    for name, rows in (("train.csv", train), ("test.csv", test),
                       ("sample_submission.csv", [{"id": row["id"], "target": 0} for row in test])):
        with (directory / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    task = directory / "task.md"
    task.write_text("# Packaged runtime smoke\nОсновная метрика: RMSE.\n"
                    "Предскажите target из test.csv. Ответ submission.csv: id,target; порядок test.\n",
                    encoding="utf-8")
    return task


def _run_solution(command: list[str], directory: Path, env: dict, log_path: Path,
                  budget: float) -> tuple[int, bool]:
    """Cancel the complete supervised process tree on timeout or interruption."""
    timed_out = False
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=os.name == "posix")
        try:
            process.wait(timeout=budget + 10)
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop_process(process)
        except BaseException:
            _stop_process(process)
            raise
    return process.returncode, timed_out


def smoke_archive(archive_path: Path, python: Path, budget: float = 10) -> dict:
    archive_path = archive_path.resolve()
    validate_archive(archive_path)
    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S-%fZ")
    run_dir = ROOT / "tasks" / "packaged-smoke" / run_id
    package_dir = run_dir / "extracted"
    package_dir.mkdir(parents=True)
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            target = package_dir / name
            if not target.resolve().is_relative_to(package_dir.resolve()):
                raise ValueError(f"Unsafe archive path: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)

    task = _tiny_task(package_dir / "smoke-task")
    env = dict(os.environ)
    env.update({"PYTHONPATH": "", "LLM_MODE": "mock", "OPENAI_API_KEY": "", "OPENAI_MODEL": "",
                "OPENAI_BASE_URL": "", "TIME_BUDGET_SECONDS": str(budget), "TIME_BUFFER_SECONDS": "0.1",
                "MAX_ITERS": "0", "CV_FOLDS": "2", "ML_THREADS": "1", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                "RUN_ARTIFACTS_DIR": str(task.parent / "run_artifacts"),
                "SUBMISSION_PATH": str(task.parent / "submission.csv")})
    for name in ("PYTHONHOME", "PYTHONSTARTUP"):
        env.pop(name, None)
    provenance = '''
import json
from pathlib import Path
import solution,pipeline,agent
root=Path.cwd().resolve()
paths={module.__name__:str(Path(module.__file__).resolve()) for module in [solution,pipeline,agent]}
assert all(Path(path).is_relative_to(root) for path in paths.values()), paths
print(json.dumps(paths))
'''
    imported = subprocess.run([str(python), "-s", "-c", provenance], cwd=package_dir, env=env,
                              capture_output=True, text=True, timeout=10, check=True)
    imports = json.loads(imported.stdout.strip())
    log_path = run_dir / "solution.log"
    command = [str(python), "-s", str(package_dir / "solution.py"), str(task)]
    started = time.monotonic()
    exit_code, timed_out = _run_solution(command, package_dir, env, log_path, budget)
    report_path = task.parent / "run_artifacts" / "report.json"
    result = {"archive": str(archive_path), "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
              "workspace": str(run_dir), "cwd": str(package_dir), "imports": imports,
              "command": command, "exit_code": exit_code, "timed_out": timed_out,
              "report_path": str(report_path), "log_path": str(log_path),
              "wall_seconds": round(time.monotonic() - started, 3)}
    report = None
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Run report is not a JSON object")
        report = payload
        result["report"] = report
    except (OSError, ValueError) as error:
        result["report_error"] = str(error)
    result["contract"] = check_submission(task.parent, task.parent / "submission.csv", report)
    classify_run(result)
    result["smoke_passed"] = result["ok"] and result["quality_ready"]
    summary = run_dir / "smoke-summary.json"
    summary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result["summary_path"] = str(summary)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--time-budget", type=float, default=10)
    default_python = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    parser.add_argument("--python", type=Path, default=default_python if default_python.is_file() else Path(sys.executable))
    args = parser.parse_args()
    if not 1 <= args.time_budget <= 10800:
        parser.error("--time-budget must be between 1 and 10800 seconds")
    try:
        result = smoke_archive(args.archive, args.python.expanduser().absolute(), args.time_budget)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Packaged smoke failed: {type(error).__name__}: {error}\n")
    print(f"Packaged smoke: {'PASS' if result['smoke_passed'] else 'FAIL'}\n"
          f"contract_valid={result['contract_valid']}, quality_ready={result['quality_ready']}\n"
          f"Summary: {result['summary_path']}\nReport: {result['report_path']}")
    return 0 if result["smoke_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
