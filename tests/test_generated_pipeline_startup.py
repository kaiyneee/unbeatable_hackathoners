"""Real child failures remain diagnosable without exposing child stderr."""
from types import SimpleNamespace
import signal
import subprocess
import sys
import venv

import numpy as np
import pandas as pd
import pytest

from pipeline import generated
from pipeline.model import HoldoutEvaluator


SOURCE = '''import numpy as np

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    return {"valid": np.zeros(len(X_valid)), "test": np.zeros(len(X_test))}
'''


def _evaluator():
    train = pd.DataFrame({"id": range(24), "x": np.arange(24.), "target": np.arange(24.)})
    test = pd.DataFrame({"id": [24, 25], "x": [24., 25.]})
    task = SimpleNamespace(train=train, test=test, feature_cols=["x"], num_cols=["x"],
                           cat_cols=[], id_col="id", target_col="target", task_type="regression",
                           eval_metric="rmse", needs_proba=False)
    return HoldoutEvaluator(task, n_splits=2)


def test_dependency_import_failure_reports_return_code_without_raw_stderr(tmp_path, monkeypatch):
    # A parent may see pip --target/PYTHONPATH dependencies while its -I child
    # cannot. This checks the real pre-wrapper failure, not a mocked exception.
    interpreter = tmp_path / "empty-venv"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(interpreter)
    python = interpreter / "bin" / "python"
    missing = subprocess.run([str(python), "-I", "-c", "import numpy"],
                             capture_output=True, text=True, timeout=10)
    assert missing.returncode == 1
    assert "No module named 'numpy'" in missing.stderr
    evaluator = _evaluator()
    monkeypatch.setattr(generated.sys, "executable", str(python))
    with pytest.raises(generated.GeneratedPipelineError, match=r"exit code 1") as error:
        generated.evaluate_generated(evaluator, SOURCE, timeout_seconds=20)
    assert str(tmp_path) not in str(error.value)
    assert "Traceback" not in str(error.value)


@pytest.mark.parametrize("script,returncode", [
    ("raise SystemExit(7)", 7),
    ("import os,signal; os.kill(os.getpid(), signal.SIGKILL)", -signal.SIGKILL),
])
def test_early_worker_exit_reports_os_return_code(monkeypatch, script, returncode):
    evaluator = _evaluator()
    real_popen, python = subprocess.Popen, sys.executable

    def exit_before_wrapper(command, **kwargs):
        return real_popen([python, "-I", "-c", script], **kwargs)

    monkeypatch.setattr(generated.subprocess, "Popen", exit_before_wrapper)
    with pytest.raises(generated.GeneratedPipelineError, match=f"exit code {returncode}"):
        generated.evaluate_generated(evaluator, SOURCE, timeout_seconds=20)
