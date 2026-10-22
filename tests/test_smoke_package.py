"""Cancellation of an isolated ZIP smoke must clean up its supervised worker."""

import os
import subprocess

import pytest

from scripts import smoke_package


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
