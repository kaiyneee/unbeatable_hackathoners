"""Real-process tests for durable outputs when the training worker cannot finish."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil
import pytest


ROOT = Path(__file__).resolve().parents[1]


def _task(tmp_path):
    (tmp_path / "train.csv").write_text("id,x,target\n0,0,1\n1,1,3\n2,2,5\n3,3,7\n")
    (tmp_path / "test.csv").write_text("id,x\n9,4\n8,5\n")
    (tmp_path / "sample_submission.csv").write_text("id,target\n9,0\n8,0\n")
    task = tmp_path / "task.md"
    task.write_text("Основная метрика: RMSE. Ответ: submission.csv", encoding="utf-8")
    return task


def _run(tmp_path, budget, worker_script=None):
    task = _task(tmp_path)
    env = dict(os.environ)
    env.update({"LLM_MODE": "mock", "OPENAI_API_KEY": "", "OPENAI_MODEL": "", "OPENAI_BASE_URL": "",
                "TIME_BUDGET_SECONDS": str(budget), "TIME_BUFFER_SECONDS": "0.1", "MAX_ITERS": "0",
                "ML_THREADS": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "RUN_ARTIFACTS_DIR": str(tmp_path / "artifacts"),
                "SUBMISSION_PATH": str(tmp_path / "submission.csv")})
    if worker_script is None:
        command = [sys.executable, str(ROOT / "solution.py"), str(task)]
    else:
        # Keep the actual supervisor, process signals, CSV writer, and report writer.
        # Only the training-worker command is replaced with a controlled process.
        wrapper = (
            "import solution,sys\n"
            "original_popen = solution.subprocess.Popen\n"
            f"script = {worker_script!r}\n"
            "def worker(command, **kwargs):\n"
            "    return original_popen([sys.executable, '-u', '-c', script, sys.argv[1]], **kwargs)\n"
            "solution.subprocess.Popen = worker\n"
            "raise SystemExit(solution.main(sys.argv[1]))\n"
        )
        command = [sys.executable, "-c", wrapper, str(task)]
    started = time.monotonic()
    completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=6)
    assert completed.returncode == 0, completed.stderr
    with (tmp_path / "submission.csv").open(newline="") as stream:
        output = list(csv.DictReader(stream))
    report = json.loads((tmp_path / "artifacts" / "report.json").read_text())
    assert [row["id"] for row in output] == ["9", "8"]
    assert set(output[0]) == {"id", "target"}
    return output, report, time.monotonic() - started


def test_tiny_budget_still_writes_real_durable_submission(tmp_path):
    output, report, elapsed = _run(tmp_path, 0.1)
    assert [float(row["target"]) for row in output] == [4.0, 4.0]
    assert report["status"] == "time_budget_reached"
    assert report["stage"] == "safety"
    assert report["best"] is None
    assert elapsed < 4


def test_crashed_worker_preserves_safety_output_and_reports_failure(tmp_path):
    output, report, _ = _run(tmp_path, 3, "raise SystemExit(7)")
    assert [float(row["target"]) for row in output] == [4.0, 4.0]
    assert report["status"] == "worker_error"
    assert report["stage"] == "safety"
    assert any(event.get("worker_exit_code") == 7 for event in report["events"])


def test_hard_timeout_preserves_completed_checkpoint(tmp_path):
    worker_script = '''
from pathlib import Path
from types import SimpleNamespace
import os,sys,time
from pipeline.data import discover,write_submission
from pipeline.artifacts import RunRecorder,task_metadata
task=discover(Path(sys.argv[1]))
write_submission([12.5,13.5],task)
recorder=RunRecorder(Path(os.environ['RUN_ARTIFACTS_DIR']),task_metadata(task))
result=SimpleNamespace(metric_name='rmse',metric_value=1.25,score=-1.25,
                       fold_scores=[-1.25],seconds=0.1,diagnostics={})
recorder.checkpoint(result,{}, {'backend':'test'},'core')
time.sleep(30)
'''
    output, report, elapsed = _run(tmp_path, 3, worker_script)
    assert [float(row["target"]) for row in output] == [12.5, 13.5]
    assert report["status"] == "time_budget_reached"
    assert report["stage"] == "core"
    assert report["best"]["metric_value"] == 1.25
    assert report["metadata"]["train_rows"] == 4
    assert 2.8 <= report["elapsed_seconds"] <= elapsed + 0.2
    assert elapsed < 5


def test_kill_between_csv_and_metadata_does_not_attribute_old_score_to_new_output(tmp_path):
    worker_script = '''
from pathlib import Path
from types import SimpleNamespace
import os,sys,time
from pipeline.data import discover,write_submission
from pipeline.artifacts import RunRecorder,task_metadata
task=discover(Path(sys.argv[1]))
write_submission([12.5,13.5],task)
recorder=RunRecorder(Path(os.environ['RUN_ARTIFACTS_DIR']),task_metadata(task))
result=SimpleNamespace(metric_name='rmse',metric_value=1.25,score=-1.25,
                       fold_scores=[-1.25],seconds=0.1,diagnostics={})
recorder.checkpoint(result,{}, {'backend':'test'},'core')
# A second model replaces the CSV but is killed before committing its metadata.
write_submission([22.5,23.5],task)
time.sleep(30)
'''
    output, report, _ = _run(tmp_path, 2, worker_script)
    assert [float(row["target"]) for row in output] == [22.5, 23.5]
    assert report["status"] == "checkpoint_metadata_incomplete"
    assert report["best"] is None
    assert report["last_recorded_best"]["metric_value"] == 1.25
    assert report["submission_sha256"] != report["output_sha256"]


def _alive(process):
    try:
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


_RESISTANT_CHILD = """
import json,os,signal,sys,time
from pathlib import Path
import psutil
signal.signal(signal.SIGTERM,signal.SIG_IGN)
record={'pid':os.getpid(),'created':psutil.Process().create_time()}
stat=Path('/proc/self/stat')
if stat.exists(): record['start_ticks']=stat.read_text().rsplit(')',1)[1].split()[19]
Path(sys.argv[1]).write_text(json.dumps(record))
time.sleep(30)
"""


def _matches_process(process, record):
    if "start_ticks" in record:
        # Unlike create_time(), kernel start ticks do not include a separately
        # cached wall-clock boot time that can change during VM time sync.
        try:
            actual = Path(f"/proc/{process.pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
            return actual == record["start_ticks"]
        except FileNotFoundError:
            return False
    return process.create_time() == record["created"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX worker process group")
@pytest.mark.parametrize("exit_code", [0, 7])
def test_finished_worker_cleans_term_resistant_descendant_and_output_pipes(tmp_path, exit_code):
    # The orphan inherits the real captured stdout/stderr. Without group cleanup
    # the supervisor exits, but subprocess.run still waits for these open pipes.
    marker = tmp_path / "orphan.json"
    worker = f"""
import subprocess,sys,time
from pathlib import Path
marker=Path({str(marker)!r})
subprocess.Popen([sys.executable,'-c',{_RESISTANT_CHILD!r},str(marker)])
while not marker.exists(): time.sleep(.01)
raise SystemExit({exit_code})
"""
    child = None
    try:
        output, report, elapsed = _run(tmp_path, 3, worker)
        record = json.loads(marker.read_text())
        try:
            child = psutil.Process(record["pid"])
            assert _matches_process(child, record)
        except psutil.NoSuchProcess:
            child = None
        assert child is None or not _alive(child)
        assert [float(row["target"]) for row in output] == [4.0, 4.0]
        assert elapsed < 5
        if exit_code:
            assert report["status"] == "worker_error"
    finally:
        if child is None and marker.exists():
            record = json.loads(marker.read_text())
            try:
                observed = psutil.Process(record["pid"])
                if _matches_process(observed, record):
                    child = observed
            except psutil.NoSuchProcess:
                pass
        if child is not None and _alive(child):
            child.kill()


@pytest.mark.skipif(os.name != "posix", reason="POSIX worker process group")
def test_term_responsive_root_does_not_leave_term_resistant_descendant(tmp_path):
    import solution
    marker = tmp_path / "orphan.json"
    worker = f"""
import subprocess,sys,time
from pathlib import Path
subprocess.Popen([sys.executable,'-c',{_RESISTANT_CHILD!r},{str(marker)!r}])
while not Path({str(marker)!r}).exists(): time.sleep(.01)
time.sleep(30)
"""
    root = subprocess.Popen([sys.executable, "-c", worker], start_new_session=True)
    child = None
    try:
        deadline = time.monotonic() + 5
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(.01)
        assert marker.exists(), "Child did not initialize"
        record = json.loads(marker.read_text())
        child = psutil.Process(record["pid"])
        assert _matches_process(child, record)
        solution._stop_worker(root)
        psutil.wait_procs([child], timeout=1)
        assert root.returncode is not None
        assert not _alive(child)
    finally:
        solution._stop_worker(root)
        if child is not None and _alive(child):
            child.kill()
