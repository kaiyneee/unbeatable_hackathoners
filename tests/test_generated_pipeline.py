"""Contract tests for genuine model-written preprocessing and estimator code."""
import subprocess
import sys
from types import SimpleNamespace
import time

import numpy as np
import pandas as pd
import psutil
import pytest

from pipeline.generated import (GeneratedPipelineError, _checked_predictions,
                                _safe_environment, evaluate_generated, validate_source)
from pipeline.model import HoldoutEvaluator


REGRESSION = '''import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    numeric = make_pipeline(SimpleImputer(strategy="median"))
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocess = ColumnTransformer([("numeric", numeric, metadata["numeric_columns"]),
                                    ("categorical", categorical, metadata["categorical_columns"])])
    pipeline = make_pipeline(preprocess, LinearRegression())
    pipeline.fit(X_train, y_train)
    return {"valid": pipeline.predict(X_valid), "test": pipeline.predict(X_test)}
'''

CLASSIFICATION = '''from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    preprocess = ColumnTransformer([("num", StandardScaler(), metadata["numeric_columns"]),
                                    ("cat", OneHotEncoder(handle_unknown="ignore"), metadata["categorical_columns"])])
    model = make_pipeline(preprocess, LogisticRegression(C=100, max_iter=500, random_state=metadata["seed"]))
    model.fit(X_train, y_train)
    return {"valid": model.predict_proba(X_valid)[:, ::-1],
            "test": model.predict_proba(X_test)[:, ::-1], "classes": model.classes_[::-1]}
'''


def task_data(classification=False, metric=None):
    rng = np.random.default_rng(42)
    x = rng.normal(size=80)
    group = np.where(np.arange(80) % 3, "a", "b")
    frame = pd.DataFrame({"id": np.arange(80), "x": x, "category": group})
    train, test = frame.iloc[:68].copy(), frame.iloc[68:].copy()
    train["target"] = np.where(x[:68] > 0, "yes", "no") if classification else 2 * x[:68] + (group[:68] == "a") * 3
    return SimpleNamespace(train=train, test=test, feature_cols=["x", "category"],
                           cat_cols=["category"], num_cols=["x"], id_col="id", target_col="target",
                           task_type="multiclass" if classification else "regression",
                           needs_proba=classification, eval_metric=metric or ("macro_f1" if classification else "rmse"))


@pytest.fixture(autouse=True)
def bounded_threads(monkeypatch):
    monkeypatch.setenv("ML_THREADS", "1")
    monkeypatch.setenv("VALIDATION_MODE", "random")


def test_generated_python_fits_real_preprocessor_and_regressor_and_caches_test_rows():
    task = task_data()
    evaluator = HoldoutEvaluator(task, n_splits=2)
    result = evaluate_generated(evaluator, REGRESSION, timeout_seconds=30)
    assert result.metric_value < 1e-10
    assert np.isfinite(result.oof_predictions).all()
    detail = result.diagnostics["generated_pipeline"]
    assert detail["memory_limit_bytes"] >= 128 * 1024**2
    assert detail["observed_peak_tree_rss_bytes"] > 0
    assert {key: value for key, value in detail.items() if key not in {
        "memory_limit_bytes", "observed_peak_tree_rss_bytes"}} == {
        "successful_folds": 2, "expected_folds": 2, "subprocesses": 2, "executed": True,
        "code_sha256": validate_source(REGRESSION), "validation_labels_exposed": False,
        "guard": "AST/import guard, not an OS sandbox"}
    assert result.model_config["python_source"] == REGRESSION
    assert result.model_config["backend"] == "generated"
    predictions = result.predict_test(task.test)
    expected = 2 * task.test.x + (task.test.category == "a") * 3
    assert np.allclose(predictions, expected)
    subset = task.test.iloc[[4, 2, 0]].copy()
    assert np.allclose(result.predict_test(subset), predictions[[4, 2, 0]])
    assert result.fold_indices[0].tolist() == evaluator.folds[0][1].tolist()


def test_generated_inputs_have_independent_range_indices_without_changing_parent_rows():
    task = task_data()
    task.train.index = np.arange(len(task.train)) * 7 + 1000
    task.test.index = np.arange(len(task.test)) * 11 + 5000
    original_train, original_test = task.train.copy(), task.test.copy()
    evaluator = HoldoutEvaluator(task, n_splits=2)
    source = REGRESSION.replace(
        '    numeric = make_pipeline',
        '''    assert list(X_train.index) == list(range(len(X_train)))
    assert list(y_train.index) == list(range(len(y_train)))
    assert list(X_valid.index) == list(range(len(X_valid)))
    assert list(X_test.index) == list(range(len(X_test)))
    X_train = X_train.loc[np.arange(len(X_train))]
    y_train = y_train.loc[np.arange(len(y_train))]
    X_valid = X_valid.loc[np.arange(len(X_valid))]
    X_test = X_test.loc[np.arange(len(X_test))]
    numeric = make_pipeline''')
    result = evaluate_generated(evaluator, source, timeout_seconds=30)
    assert result.metric_value < 1e-10
    expected = 2 * task.test.x + (task.test.category == "a") * 3
    assert np.allclose(result.predict_test(task.test), expected)
    pd.testing.assert_frame_equal(task.train, original_train)
    pd.testing.assert_frame_equal(task.test, original_test)
    for actual, (_, expected_fold) in zip(result.fold_indices, evaluator.folds):
        assert np.array_equal(actual, expected_fold)


def test_generated_fold_time_hint_reserves_time_for_remaining_folds():
    source = '''import numpy as np

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    value = metadata["time_limit_seconds"]
    return {"valid": np.full(len(X_valid), value), "test": np.full(len(X_test), value)}
'''
    evaluator = HoldoutEvaluator(task_data(), n_splits=2)
    result = evaluate_generated(evaluator, source, timeout_seconds=30)
    first = result.oof_predictions[evaluator.folds[0][1]]
    second = result.oof_predictions[evaluator.folds[1][1]]
    assert np.all((first > 0) & (first <= 15))
    assert np.all((second > first.max()) & (second < 30))


def test_generated_classifier_probabilities_realign_explicit_class_order():
    task = task_data(True)
    evaluator = HoldoutEvaluator(task, n_splits=2)
    result = evaluate_generated(evaluator, CLASSIFICATION, timeout_seconds=30)
    assert result.metric_value > 0.90
    assert result.test_predictions.shape == (len(task.test), 2)
    assert np.allclose(result.test_predictions.sum(axis=1), 1)
    assert result.classes.tolist() == ["no", "yes"]
    assert result.diagnostics["prior_cache_available"] is True
    changed = evaluator.apply_decision_prior(result, 0.1)
    assert np.isfinite(changed.metric_value)
    assert changed.model_config["python_source"] == CLASSIFICATION


def test_large_classifier_prior_cache_is_dropped_without_changing_test_predictions(monkeypatch):
    from pipeline import model
    monkeypatch.setattr(model, "_MAX_PRIOR_CACHE_BYTES", 1)
    task = task_data(True)
    evaluator = HoldoutEvaluator(task, n_splits=2)
    result = evaluate_generated(evaluator, CLASSIFICATION, timeout_seconds=30)
    assert result.diagnostics["prior_cache_available"] is False
    assert result.fold_test_predictions == []
    assert result.training_class_priors == []
    assert result.test_predictions.shape == (len(task.test), 2)
    assert np.allclose(result.predict_test(task.test), result.test_predictions)


def test_worker_only_receives_training_labels_and_parent_ignores_forged_score():
    source = '''import numpy as np

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    assert list(X_train.columns) == ["x", "category"]
    assert list(X_valid.columns) == ["x", "category"]
    assert list(X_test.columns) == ["x", "category"]
    assert len(y_train) == len(X_train)
    assert "y_valid" not in metadata
    assert metadata["task_type"] == "regression"
    assert metadata["time_limit_seconds"] > 0
    value = float(np.mean(y_train))
    return {"valid": np.full(len(X_valid), value), "test": np.full(len(X_test), value), "score": 99999999}
'''
    task = task_data()
    evaluator = HoldoutEvaluator(task, n_splits=2)
    result = evaluate_generated(evaluator, source, timeout_seconds=30)
    expected_oof = np.zeros(len(task.train))
    for train, valid in evaluator.folds:
        expected_oof[valid] = task.train.target.iloc[train].mean()
    expected_rmse = np.sqrt(np.mean((task.train.target - expected_oof) ** 2))
    assert result.metric_value == pytest.approx(expected_rmse)
    assert result.score == pytest.approx(-expected_rmse)


def test_rmsle_clips_the_same_regression_values_for_oof_and_submission():
    task = task_data(metric="rmsle")
    task.train.target = np.abs(task.train.target)
    evaluator = HoldoutEvaluator(task, n_splits=2)
    source = '''import numpy as np

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    return {"valid": np.full(len(X_valid), -10.0), "test": np.full(len(X_test), -10.0)}
'''
    result = evaluate_generated(evaluator, source, timeout_seconds=30)
    assert np.all(result.oof_predictions == 0)
    assert np.all(result.predict_test(task.test) == 0)
    assert result.metric_value == pytest.approx(np.sqrt(np.mean(np.log1p(task.train.target) ** 2)))


@pytest.mark.parametrize("code", [
    "import os", "from pathlib import Path", "import socket", "from numpy import ctypeslib",
    "import numpy as np\nnp.load('data.npy')", "import pandas as pd\npd.read_csv('secret.csv')",
    "open('secret.env')", "eval('1')", "globals()", "getattr(X_train, 'attrs')",
    "X_train.__class__", "X_train.to_csv('leak.csv')", "'x'.format(X_train)",
    "from sklearn import externals", "import numpy as np\nnp.f2py", "import numpy as np\nnp.linalg._umath_linalg",
])
def test_guard_rejects_files_network_environment_process_and_introspection(code):
    source = f"{code}\n\ndef fit_predict(X_train, y_train, X_valid, X_test, metadata):\n    return {{}}\n"
    with pytest.raises(GeneratedPipelineError):
        validate_source(source)


@pytest.mark.parametrize("source", [
    "def fit_predict():\n    return {}", "def another_name():\n    return {}",
    "def fit_predict(X_train, y_train, X_valid, X_test, metadata):\n    return {", "a" * 32769,
])
def test_guard_rejects_invalid_entrypoint_syntax_and_size(source):
    with pytest.raises(GeneratedPipelineError):
        validate_source(source)


def test_child_environment_does_not_inherit_provider_credentials_or_proxy(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "secret-test-value")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://private.invalid/v1")
    monkeypatch.setenv("HTTP_PROXY", "https://proxy.invalid")
    environment = _safe_environment("/tmp/generated-test", 2)
    assert not any(name in environment for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "HTTP_PROXY"))
    assert "secret-test-value" not in repr(environment)
    assert environment["HOME"] == "/tmp/generated-test"
    assert environment["LOKY_MAX_CPU_COUNT"] == "2"


def test_runtime_failure_returns_bounded_repair_message_and_generated_line():
    source = '''def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    raise ValueError("bad numerical transform /private/sensitive/file.csv sk-fakeunitsecret")
'''
    with pytest.raises(GeneratedPipelineError) as error:
        evaluate_generated(HoldoutEvaluator(task_data(), n_splits=2), source, timeout_seconds=30)
    message = str(error.value)
    assert "ValueError at generated line 2" in message
    assert "bad numerical transform" in message
    assert "sensitive" not in message
    assert "sk-fakeunitsecret" not in message


def test_supervisor_hard_timeout_stops_nonreturning_generated_function():
    source = '''def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    while True:
        pass
'''
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="deadline"):
        evaluate_generated(HoldoutEvaluator(task_data(), n_splits=2), source, timeout_seconds=2.5)
    assert time.monotonic() - started < 5


def test_candidate_timeout_stops_real_grid_search_workers(monkeypatch):
    from pipeline import generated
    # Check permissions before launching any parallel training. Local macOS
    # sandboxes may deny KERN_PROC_ALL even for this test's own descendants.
    try:
        psutil.Process().children(recursive=True)
    except (psutil.Error, OSError):
        pytest.skip("Owned process-tree inspection requires host process access")
    real_terminate = generated._terminate
    tracked = []
    worker_pids = []
    def observe_owned_then_terminate(process, tree=None):
        try:
            if process.poll() is None:
                children = psutil.Process(process.pid).children(recursive=True)
                tracked.extend(children)
                for child in children:
                    try:
                        if any("popen_loky_posix" in part for part in child.cmdline()):
                            worker_pids.append(child.pid)
                    except psutil.NoSuchProcess:
                        pass
        finally:
            real_terminate(process, tree)
    monkeypatch.setattr(generated, "_terminate", observe_owned_then_terminate)
    rng = np.random.default_rng(42)
    columns = ["x" + str(index) for index in range(16)]
    frame = pd.DataFrame(rng.normal(size=(16000, 16)), columns=columns)
    frame["id"] = np.arange(len(frame))
    train = frame.iloc[:15000].copy()
    train["target"] = rng.normal(size=len(train))
    task = SimpleNamespace(train=train, test=frame.iloc[15000:].copy(), feature_cols=columns,
                           cat_cols=[], num_cols=columns, id_col="id", target_col="target",
                           task_type="regression", eval_metric="rmse", needs_proba=False)
    source = '''from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import HistGradientBoostingRegressor

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    model = GridSearchCV(HistGradientBoostingRegressor(max_iter=100000, max_leaf_nodes=63, early_stopping=False),
                         {"learning_rate": [0.03, 0.05]}, cv=2, n_jobs=2, pre_dispatch=2)
    model.fit(X_train, y_train)
    return {"valid": model.predict(X_valid), "test": model.predict(X_test)}
'''
    def alive(process):
        try:
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
    try:
        with pytest.raises(TimeoutError, match="deadline"):
            evaluate_generated(HoldoutEvaluator(task, n_splits=2), source, timeout_seconds=8)
        assert len(set(worker_pids)) == 2, "The regression test must exercise real loky model workers"
        assert not any(alive(process) for process in tracked), "Candidate training descendants survived timeout"
    finally:
        # A regression must never leave the test's own training processes alive.
        for process in tracked:
            if alive(process):
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
        psutil.wait_procs(tracked, timeout=1)


def test_global_deadline_prevents_any_generated_fit():
    evaluator = HoldoutEvaluator(task_data(), seconds_left=lambda: 0)
    with pytest.raises(TimeoutError, match="deadline"):
        evaluate_generated(evaluator, REGRESSION, timeout_seconds=30)


@pytest.mark.parametrize("files,expected", [
    ({"/proc/self/cgroup": "0::/team\n", "/sys/fs/cgroup/team/memory.max": "1000",
      "/sys/fs/cgroup/team/memory.current": "250"}, 750),
    ({"/proc/self/cgroup": "5:memory:/team\n", "/sys/fs/cgroup/memory/team/memory.limit_in_bytes": "2000",
      "/sys/fs/cgroup/memory/team/memory.usage_in_bytes": "1800"}, 200),
    ({"/proc/self/cgroup": "0::/team/worker\n", "/sys/fs/cgroup/team/worker/memory.max": "max",
      "/sys/fs/cgroup/team/worker/memory.current": "100", "/sys/fs/cgroup/team/memory.max": "2000",
      "/sys/fs/cgroup/team/memory.current": "1900"}, 100),
    ({"/sys/fs/cgroup/memory.max": "max", "/sys/fs/cgroup/memory.current": "500"}, None),
    ({"/sys/fs/cgroup/memory.max": "100", "/sys/fs/cgroup/memory.current": "120"}, 0),
])
def test_container_memory_headroom_supports_v1_v2_and_unlimited(monkeypatch, files, expected):
    from pipeline import generated
    def read(path, *args, **kwargs):
        if str(path) not in files:
            raise FileNotFoundError(str(path))
        return files[str(path)]
    monkeypatch.setattr(generated.Path, "read_text", read)
    assert generated._cgroup_memory_headroom() == expected


@pytest.mark.parametrize("version", [1, 2])
def test_subtree_mount_maps_current_child_relative_to_mount_root(monkeypatch, version):
    """Independent review reproducer: /tenant/job is exposed as mount/job."""
    from pipeline import generated
    mib = 1024**2
    if version == 2:
        files = {"/proc/self/cgroup": "0::/tenant/job\n",
                 "/proc/self/mountinfo": "31 25 0:28 /tenant /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw\n",
                 "/sys/fs/cgroup/memory.max": "max",
                 "/sys/fs/cgroup/memory.current": str(768 * mib),
                 "/sys/fs/cgroup/job/memory.max": str(1024 * mib),
                 "/sys/fs/cgroup/job/memory.current": str(768 * mib)}
    else:
        files = {"/proc/self/cgroup": "5:memory:/tenant/job\n",
                 "/proc/self/mountinfo": "31 25 0:28 /tenant /sys/fs/cgroup/memory rw,nosuid,nodev,noexec,relatime - cgroup cgroup rw,memory\n",
                 "/sys/fs/cgroup/memory/memory.limit_in_bytes": str(2**63 - 4096),
                 "/sys/fs/cgroup/memory/memory.usage_in_bytes": str(768 * mib),
                 "/sys/fs/cgroup/memory/job/memory.limit_in_bytes": str(1024 * mib),
                 "/sys/fs/cgroup/memory/job/memory.usage_in_bytes": str(768 * mib)}
    def read(path, *args, **kwargs):
        if str(path) not in files:
            raise FileNotFoundError(str(path))
        return files[str(path)]
    monkeypatch.setattr(generated.Path, "read_text", read)
    assert generated._cgroup_memory_headroom() == 256 * mib


@pytest.mark.parametrize("files,expected", [
    # Optional mountinfo fields and a nonstandard mount point, plus a stricter
    # parent limit within the exposed subtree. Traversal stops at /limits.
    ({"/proc/self/cgroup": "0::/tenant/a/b\n",
      "/proc/self/mountinfo": "31 25 0:28 /tenant /limits rw shared:7 master:1 - cgroup2 none rw\n",
      "/limits/a/b/memory.max": "1000", "/limits/a/b/memory.current": "300",
      "/limits/a/memory.max": "500", "/limits/a/memory.current": "450",
      "/memory.max": "1", "/memory.current": "1"}, 50),
    # mountinfo escapes a space and a literal backslash in filesystem paths.
    ({"/proc/self/cgroup": "0::/tenant x/job\n",
      "/proc/self/mountinfo": r"31 25 0:28 /tenant\040x /cg\040mount\134name rw - cgroup2 none rw" + "\n",
      "/cg mount\\name/job/memory.max": "1000", "/cg mount\\name/job/memory.current": "100"}, 900),
    # Namespace root: don't duplicate a host hierarchy root into mount paths.
    ({"/proc/self/cgroup": "0::/\n",
      "/proc/self/mountinfo": "31 25 0:28 /host/tenant /limits rw - cgroup2 none rw\n",
      "/limits/memory.max": "1024", "/limits/memory.current": "768"}, 256),
    ({"/proc/self/cgroup": "0::/\n",
      "/proc/self/mountinfo": "31 25 0:28 /../.. /limits rw - cgroup2 none rw\n",
      "/limits/memory.max": "1024", "/limits/memory.current": "768"}, 256),
    # An unrelated v1 CPU mount must not be used as the memory controller.
    ({"/proc/self/cgroup": "4:cpu,cpuacct:/tenant/job\n5:memory:/tenant/job\n",
      "/proc/self/mountinfo": "30 25 0:27 /tenant /cpu rw - cgroup cgroup rw,cpu,cpuacct\n"
                               "31 25 0:28 /tenant /ram rw - cgroup cgroup rw,memory\n",
      "/cpu/job/memory.limit_in_bytes": "100", "/cpu/job/memory.usage_in_bytes": "100",
      "/ram/job/memory.limit_in_bytes": "2000", "/ram/job/memory.usage_in_bytes": "1000"}, 1000),
    # Malformed records must not hide a later valid controller/mount record.
    ({"/proc/self/cgroup": "malformed\n0::/tenant/job\n",
      "/proc/self/mountinfo": "broken -\n31 25 0:28 /tenant /limits rw - cgroup2 none rw\n",
      "/limits/job/memory.max": "1000", "/limits/job/memory.current": "200"}, 800),
])
def test_cgroup_mount_mapping_handles_escapes_namespaces_and_controller_selection(monkeypatch, files, expected):
    from pipeline import generated
    reads = []
    def read(path, *args, **kwargs):
        reads.append(str(path))
        if str(path) not in files:
            raise FileNotFoundError(str(path))
        return files[str(path)]
    monkeypatch.setattr(generated.Path, "read_text", read)
    assert generated._cgroup_memory_headroom() == expected
    assert "/memory.max" not in reads


@pytest.mark.parametrize("process_path", ["/tenant/../../outside", "/other/job", "relative/path"])
def test_cgroup_mount_mapping_never_follows_unknown_or_parent_paths_outside_mount(monkeypatch, process_path):
    from pipeline import generated
    files = {"/proc/self/cgroup": f"0::{process_path}\n",
             "/proc/self/mountinfo": "31 25 0:28 /tenant /limits rw - cgroup2 none rw\n",
             "/limits/memory.max": "max", "/limits/memory.current": "100"}
    reads = []
    def read(path, *args, **kwargs):
        reads.append(str(path))
        if str(path) not in files:
            raise FileNotFoundError(str(path))
        return files[str(path)]
    monkeypatch.setattr(generated.Path, "read_text", read)
    assert generated._cgroup_memory_headroom() is None
    assert set(reads) <= set(files)


def test_candidate_memory_budget_preserves_host_and_container_headroom(monkeypatch):
    from pipeline import generated
    mib = 1024**2
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=16000 * mib))
    monkeypatch.setattr(generated, "_cgroup_memory_headroom", lambda: 4000 * mib)
    monkeypatch.setenv("GENERATED_MEMORY_LIMIT_MB", "8192")
    assert generated._memory_budget() == 3000 * mib
    monkeypatch.setenv("GENERATED_MEMORY_LIMIT_MB", "1024")
    assert generated._memory_budget() == 1024 * mib
    monkeypatch.setattr(generated, "_cgroup_memory_headroom", lambda: 100 * mib)
    with pytest.raises(GeneratedPipelineError, match="Insufficient free memory"):
        generated._memory_budget()


@pytest.mark.parametrize("value", ["nan", "inf", "0", "127", "24577", "bad"])
def test_candidate_memory_budget_rejects_invalid_configuration(monkeypatch, value):
    from pipeline import generated
    monkeypatch.setenv("GENERATED_MEMORY_LIMIT_MB", value)
    with pytest.raises(GeneratedPipelineError, match="GENERATED_MEMORY_LIMIT_MB"):
        generated._memory_budget()


def test_linux_address_limit_preserves_existing_virtual_mappings(monkeypatch):
    import resource
    from pipeline import generated
    changes = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(psutil, "Process", lambda: SimpleNamespace(memory_info=lambda: SimpleNamespace(vms=4_000_000)))
    monkeypatch.setattr(resource, "getrlimit", lambda name: (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    monkeypatch.setattr(resource, "setrlimit", lambda name, values: changes.append(values))
    generated._limit_address_space(1_000_000)
    assert changes == [(5_000_000, resource.RLIM_INFINITY)]
    monkeypatch.setattr(resource, "getrlimit", lambda name: (4_500_000, 4_700_000))
    generated._limit_address_space(1_000_000)
    assert changes[-1] == (4_500_000, 4_700_000)


@pytest.mark.parametrize("limit_fails", [False, True])
def test_trusted_child_applies_address_limit_before_generated_code(monkeypatch, tmp_path, limit_fails):
    import json
    import pickle
    from pipeline import generated
    source = '''import numpy as np
def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    return {"valid": np.full(len(X_valid), 7.0), "test": np.full(len(X_test), 7.0)}
'''
    task = task_data()
    memory_limit = 256 * 1024**2
    payload = {"source": source, "X_train": task.train[task.feature_cols], "y_train": task.train.target,
               "X_valid": task.test[task.feature_cols], "X_test": task.test[task.feature_cols],
               "metadata": {"task_type": "regression", "classes": [], "threads": 1,
                            "memory_limit_bytes": memory_limit}}
    input_path, output_path, status_path = (tmp_path / name for name in ("input.pkl", "out.npz", "status.json"))
    input_path.write_bytes(pickle.dumps(payload))
    calls = []
    # Invoke the trusted child wrapper in-process with the OS operation replaced:
    # this tests actual wiring and order without limiting the pytest parent.
    def apply_limit(value):
        assert value == memory_limit
        calls.append("limit")
        if limit_fails:
            raise MemoryError("Synthetic address budget refusal")
    original_full = np.full
    def predict_array(*args, **kwargs):
        assert calls and calls[0] == "limit", "Generated code ran before the child memory backstop"
        calls.append("prediction")
        return original_full(*args, **kwargs)
    monkeypatch.setattr(generated, "_limit_address_space", apply_limit)
    monkeypatch.setattr(np, "full", predict_array)
    exit_code = generated._worker(str(input_path), str(output_path), str(status_path))
    status = json.loads(status_path.read_text())
    if limit_fails:
        assert exit_code == 1
        assert calls == ["limit"]
        assert status["ok"] is False and status["error_type"] == "MemoryError"
        assert not output_path.exists()
    else:
        assert exit_code == 0
        assert status == {"ok": True}
        assert calls == ["limit", "prediction", "prediction"]
        with np.load(output_path, allow_pickle=False) as result:
            assert result["valid"].tolist() == [7.0] * len(task.test)
            assert result["test"].tolist() == [7.0] * len(task.test)


def test_retained_descendant_is_stopped_after_its_parent_already_exited():
    from pipeline import generated
    try:
        psutil.Process().children(recursive=True)
    except (psutil.Error, OSError):
        pytest.skip("Owned process-tree inspection requires host process access")
    # Keep the root alive until the watcher observes its child, then make it
    # exit before cleanup. The descendant remains alive independently.
    root_code = ('import subprocess,sys; p=subprocess.Popen([sys.executable,"-c",'
                 '"import time;time.sleep(30)"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);'
                 'print(p.pid,flush=True);sys.stdin.readline()')
    process = subprocess.Popen([sys.executable, "-c", root_code], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)
    child = None
    tree = generated._ProcessTree(process)
    try:
        child = psutil.Process(int(process.stdout.readline().strip()))
        tree.sample()
        assert child.pid in tree.members
        process.stdin.write("exit\n")
        process.stdin.flush()
        process.wait(timeout=5)
        assert child.is_running()
        generated._terminate(process, tree)
        assert not child.is_running() or child.status() == psutil.STATUS_ZOMBIE
    finally:
        generated._terminate(process, tree)
        if child is not None:
            try:
                if child.is_running():
                    child.kill()
            except psutil.NoSuchProcess:
                pass
        process.stdin.close()
        process.stdout.close()


def test_tree_monitor_does_not_kill_a_reused_process_identity():
    from pipeline import generated
    class Gone:
        pid = 222
        def is_running(self):
            return False
        def kill(self):
            raise AssertionError("A stale process identity must never receive a signal")
        def wait(self, timeout):
            return 0
    process = SimpleNamespace(pid=111, poll=lambda: 0, wait=lambda timeout: None)
    tree = generated._ProcessTree.__new__(generated._ProcessTree)
    tree.members = {222: Gone()}
    tree.peak_rss = 0
    generated._terminate(process, tree)


def test_real_small_allocation_is_stopped_by_aggregate_memory_watchdog(monkeypatch):
    # Bound this test to a 96 MiB allocation, far below host/container limits.
    # Existing Python/pandas RSS plus these touched pages exceeds 128 MiB.
    monkeypatch.setenv("GENERATED_MEMORY_LIMIT_MB", "128")
    source = '''import numpy as np
def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    assert metadata["memory_limit_mb"] <= 128
    values = np.ones(96 * 1024 * 1024, dtype="uint8")
    while True:
        np.sum(values)
'''
    started = time.monotonic()
    with pytest.raises(GeneratedPipelineError, match="memory limit"):
        evaluate_generated(HoldoutEvaluator(task_data(), n_splits=2), source, timeout_seconds=15)
    assert time.monotonic() - started < 10


@pytest.mark.parametrize("values,classes", [
    ([[1.2, -0.2], [0.5, 0.5]], ["no", "yes"]),
    ([[0.4, 0.4], [0.5, 0.5]], ["no", "yes"]),
    ([[np.nan, 0.0], [0.5, 0.5]], ["no", "yes"]),
    ([[0.5, 0.5], [0.5, 0.5]], ["no", "no"]),
    ([[0.5, 0.5], [0.5, 0.5]], ["no", "unknown"]),
    ([0.5, 0.5], ["no", "yes"]),
    ([[0.5, 0.5], [0.5, 0.5]], []),
])
def test_parent_rejects_invalid_probability_contract(values, classes):
    with pytest.raises(GeneratedPipelineError):
        _checked_predictions(values, 2, True, classes, ["no", "yes"], "macro_f1")


def test_parent_fills_absent_training_class_but_never_reorders_silently():
    values = _checked_predictions([[1.0], [1.0]], 2, True, ["yes"], ["no", "yes"], "macro_f1")
    assert values.tolist() == [[0, 1], [0, 1]]


def test_generated_classifier_labels_are_rejected_instead_of_being_scored_as_probabilities():
    source = '''import numpy as np

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    return {"valid": np.zeros(len(X_valid)), "test": np.zeros(len(X_test)), "classes": metadata["classes"]}
'''
    with pytest.raises(GeneratedPipelineError, match="probabilities"):
        evaluate_generated(HoldoutEvaluator(task_data(True), n_splits=2), source, timeout_seconds=30)


def test_ordinary_hasattr_and_readonly_clock_work_in_real_generated_process():
    source = '''import numpy as np
import time

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    start = time.monotonic()
    assert hasattr(X_train, 'columns')
    values = np.asarray(y_train, dtype=float)
    assert time.monotonic() >= start
    return {'valid': np.full(len(X_valid), values.mean()),
            'test': np.full(len(X_test), values.mean())}
'''
    result = evaluate_generated(HoldoutEvaluator(task_data(), n_splits=2), source, timeout_seconds=30)
    assert np.isfinite(result.metric_value)


@pytest.mark.parametrize("setter", ["clock_settime", "clock_settime_ns"])
def test_clock_mutation_is_rejected_before_generated_execution(setter):
    source = f'''import time
def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    time.{setter}(0, 0)
    return {{}}
'''
    with pytest.raises(GeneratedPipelineError, match="Forbidden attribute"):
        validate_source(source)


def test_numpy_internal_compatibility_does_not_allow_explicit_private_import():
    source = '''import numpy.core._methods
def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    return {}
'''
    with pytest.raises(GeneratedPipelineError, match="outside allowed"):
        validate_source(source)
