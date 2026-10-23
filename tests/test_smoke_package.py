"""Cancellation of an isolated ZIP smoke must clean up its supervised worker."""

import os
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts import smoke_package
from scripts.package_solution import ARCHIVE_NAMES


@pytest.mark.parametrize("interrupted", [False, True])
def test_packaged_process_cleanup_on_timeout_or_cancellation(tmp_path, monkeypatch, interrupted):
    calls = {}

    class Process:
        returncode = None

        def wait(self, timeout):
            if interrupted:
                raise KeyboardInterrupt
            raise subprocess.TimeoutExpired("packaged-solution", timeout)

    process = Process()

    def popen(command, **kwargs):
        calls.update(kwargs)
        return process

    def stop(target):
        assert target is process
        calls["stopped"] = True
        target.returncode = -15

    monkeypatch.setattr(smoke_package.subprocess, "Popen", popen)
    monkeypatch.setattr(smoke_package, "_stop_process", stop)
    arguments = (["python", "solution.py"], tmp_path, {"LLM_MODE": "mock"}, tmp_path / "run.log", 1)
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            smoke_package._run_solution(*arguments)
    else:
        assert smoke_package._run_solution(*arguments) == (-15, True)
    assert calls["stopped"]
    assert calls["start_new_session"] == (os.name == "posix")
    assert calls["cwd"] == tmp_path


def test_platform_copy_puts_only_flat_python_next_to_task_inputs(tmp_path):
    archive_path = tmp_path / "flat.zip"
    with ZipFile(archive_path, "w") as archive:
        for name in ARCHIVE_NAMES:
            archive.writestr(name, "" if name == "requirements.txt" else "VALUE = 1\n")
    task_dir = tmp_path / "platform-task"
    assert smoke_package._copy_platform_files(archive_path, task_dir) == ARCHIVE_NAMES
    task = smoke_package._tiny_task(task_dir)
    assert task.parent == task_dir
    assert (task_dir / "solution.py").is_file()
    assert (task_dir / "automl_generated.py").is_file()
    assert (task_dir / "train.csv").is_file()
    assert (task_dir / "test.csv").is_file()
    assert not (task_dir / "pipeline").exists()
    assert not (task_dir / "agent").exists()
    assert not (task_dir / "smoke-task").exists()


def test_smoke_rejects_old_nested_distribution_before_copying(tmp_path):
    archive_path = tmp_path / "old-layout.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("solution.py", "from pipeline.model import main\n")
        archive.writestr("pipeline/model.py", "def main(): pass\n")
        archive.writestr("requirements.txt", "")
    with pytest.raises(ValueError, match="flat runtime"):
        smoke_package._copy_platform_files(archive_path, tmp_path / "task")
    assert not (tmp_path / "task").exists()


def test_nested_smoke_keeps_inputs_below_task_and_checks_output_independently(tmp_path):
    task = smoke_package._tiny_task(tmp_path, "nested")
    dataset = tmp_path / "dataset" / "participants"
    assert not (tmp_path / "train.csv").exists()
    assert "`dataset/participants/train.csv`" in task.read_text()
    sample = dataset / "sample_submission.csv"
    output = tmp_path / "submission.csv"
    output.write_bytes(sample.read_bytes())
    result = smoke_package.check_submission(tmp_path, output, input_dir=dataset)
    assert result["valid"], result
    # The contract check reads the nested test rather than silently checking no rows.
    output.write_text("id,target\n999,0\n", encoding="utf-8")
    invalid = smoke_package.check_submission(tmp_path, output, input_dir=dataset)
    assert not invalid["valid"]
    assert any("order" in message for message in invalid["errors"])


def test_symlink_task_keeps_output_in_runtime_directory(tmp_path, monkeypatch):
    from pipeline.data import discover, write_trivial_submission
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    runtime = tmp_path / "runtime"
    task_path = smoke_package._tiny_task(runtime, "symlink")
    assert task_path.is_symlink() and (runtime / "train.csv").is_symlink()
    provided = task_path.resolve().parent
    assert provided != runtime
    task = discover(task_path)
    assert task.task_dir == runtime and task.output_path == runtime / "submission.csv"
    write_trivial_submission(task)
    assert (runtime / "submission.csv").is_file()
    assert not (provided / "submission.csv").exists()
