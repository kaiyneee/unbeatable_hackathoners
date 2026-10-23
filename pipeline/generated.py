"""Model-written Python pipelines evaluated in disposable supervised processes.

The AST/import guard reduces accidental file/network/process access. It is not an
OS sandbox and is not a security boundary against adversarial Python. The runner
never supplies validation labels or inherited API credentials to generated code;
only the parent owns the fixed folds, metric calculation and model selection.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import psutil

_MAX_SOURCE_BYTES = 32 * 1024
_ALLOWED_IMPORTS = {
    "numpy", "numpy.random", "numpy.linalg", "pandas", "math", "statistics", "time",
    "scipy", "scipy.sparse", "scipy.special", "scipy.stats",
    "sklearn", "sklearn.pipeline", "sklearn.compose", "sklearn.preprocessing",
    "sklearn.impute", "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm",
    "sklearn.neighbors", "sklearn.tree", "sklearn.naive_bayes",
    "sklearn.feature_selection", "sklearn.decomposition", "sklearn.base",
    "sklearn.model_selection", "sklearn.metrics", "sklearn.utils",
    "sklearn.utils.class_weight", "sklearn.utils.multiclass",
    "catboost", "lightgbm", "lightgbm.sklearn", "xgboost", "xgboost.sklearn",
}
# ndarray.mean/std/var/sum/min/max use a C-level import hook in the calling
# frame. These imports are needed by the pinned NumPy itself, but remain
# unavailable as explicit imports in model-authored AST code.
_NUMPY_INTERNAL_IMPORTS = {"numpy.core._methods"}
_FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "input", "breakpoint", "getattr", "setattr",
    "delattr", "vars", "globals", "locals", "dir", "help", "exit", "quit",
    "os", "sys", "subprocess", "pathlib", "socket", "requests", "urllib", "http",
    "ctypes", "inspect", "importlib", "builtins", "pickle", "joblib", "cloudpickle",
    "environ", "environment", "getenv", "system", "popen", "spawn", "fork",
    "getframe", "f_back", "f_globals", "f_locals", "gi_frame", "cr_frame",
    "ag_frame", "tb_frame", "traceback", "settrace", "setprofile", "externals",
    "load", "loads", "save", "savetxt", "savez", "savez_compressed", "loadtxt",
    "genfromtxt", "fromfile", "tofile", "memmap", "dump", "dumps", "dump_model",
    "save_model", "load_model", "read", "write", "read_text", "read_bytes",
    "write_text", "write_bytes", "to_csv", "to_json", "to_pickle", "to_sql",
    "to_hdf", "to_feather", "to_parquet", "to_excel", "to_clipboard", "to_gbq",
    "to_stata", "to_latex", "to_xml", "to_html", "query", "format", "format_map",
    "set_config", "config_context", "seterrcall", "setbufsize", "fromregex",
    "clock_settime", "clock_settime_ns",
    "DataSource", "f2py", "ctypeslib", "distutils", "testing", "show_versions",
}
_SAFE_BUILTIN_NAMES = {
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "complex", "dict",
    "enumerate", "filter", "float", "frozenset", "hasattr", "int", "isinstance", "issubclass",
    "iter", "len", "list", "map", "max", "min", "next", "object", "ord", "pow",
    "range", "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum",
    "tuple", "type", "zip", "ValueError", "TypeError", "RuntimeError", "Exception",
    "ArithmeticError", "ZeroDivisionError", "AssertionError", "KeyError", "IndexError",
    "NotImplementedError", "StopIteration", "print",
}


class GeneratedPipelineError(ValueError):
    """A bounded contract, guard or generated-runtime error usable for repair."""


def _forbidden_name(name: str) -> bool:
    return "__" in name or name in _FORBIDDEN_NAMES or name.startswith("read_")


def validate_source(source: str) -> str:
    """Validate source without executing it; return the stable source SHA256."""
    if not isinstance(source, str) or not source.strip():
        raise GeneratedPipelineError("Pipeline source must be a nonempty Python string")
    if len(source.encode("utf-8")) > _MAX_SOURCE_BYTES:
        raise GeneratedPipelineError("Pipeline source exceeds 32768 UTF-8 bytes")
    try:
        tree = ast.parse(source, filename="<generated-pipeline>", mode="exec")
    except (SyntaxError, ValueError, RecursionError) as error:
        line = getattr(error, "lineno", None)
        raise GeneratedPipelineError(f"Invalid Python syntax at line {line or '?'}") from None
    definitions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "fit_predict"]
    if len(definitions) != 1:
        raise GeneratedPipelineError("Define exactly one top-level fit_predict function")
    function = definitions[0]
    expected = ["X_train", "y_train", "X_valid", "X_test", "metadata"]
    if ([arg.arg for arg in function.args.posonlyargs + function.args.args] != expected
            or function.args.vararg is not None or function.args.kwarg is not None
            or function.args.kwonlyargs or function.args.defaults or function.args.kw_defaults):
        raise GeneratedPipelineError("fit_predict requires exactly (X_train, y_train, X_valid, X_test, metadata)")
    try:
        nodes = list(ast.walk(tree))
    except RecursionError:
        raise GeneratedPipelineError("Pipeline syntax is too deeply nested") from None
    if len(nodes) > 12000:
        raise GeneratedPipelineError("Pipeline syntax exceeds 12000 nodes")
    for node in nodes:
        if isinstance(node, (ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith,
                             ast.ClassDef, ast.Global, ast.Nonlocal, ast.With)):
            raise GeneratedPipelineError(f"Unsupported Python statement {type(node).__name__} at line {node.lineno}")
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in _ALLOWED_IMPORTS:
                    raise GeneratedPipelineError(f"Import {alias.name!r} is outside allowed ML libraries at line {node.lineno}")
                if alias.asname and _forbidden_name(alias.asname):
                    raise GeneratedPipelineError(f"Forbidden import alias at line {node.lineno}")
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module not in _ALLOWED_IMPORTS:
                raise GeneratedPipelineError(f"Import {node.module!r} is outside allowed ML libraries at line {node.lineno}")
            if any(alias.name == "*" or _forbidden_name(alias.name)
                   or (alias.asname and _forbidden_name(alias.asname)) for alias in node.names):
                raise GeneratedPipelineError(f"Forbidden imported name at line {node.lineno}")
        if isinstance(node, (ast.Name, ast.arg, ast.FunctionDef)):
            name = node.id if isinstance(node, ast.Name) else node.arg if isinstance(node, ast.arg) else node.name
            if _forbidden_name(name):
                raise GeneratedPipelineError(f"Forbidden name at line {node.lineno}")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr == "test" or _forbidden_name(node.attr)):
            raise GeneratedPipelineError(f"Forbidden attribute at line {node.lineno}")
        if isinstance(node, ast.keyword) and node.arg is None:
            # Normal model **params is useful, but the parameters still remain
            # ordinary in-memory data; this is intentionally not a literal-only DSL.
            continue
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in _ALLOWED_IMPORTS | _NUMPY_INTERNAL_IMPORTS:
        raise ImportError("Generated pipeline import is outside allowed ML libraries")
    if any(item == "*" or _forbidden_name(item) for item in (fromlist or ())):
        raise ImportError("Generated pipeline imported name is forbidden")
    return builtins.__import__(name, globals, locals, fromlist, level)


def _runtime_message(error: BaseException) -> dict:
    # Do not export frames, locals or raw traceback. The child has no proxy key,
    # but paths/URLs and key-looking strings are also redacted defensively.
    message = str(error)[:800]
    message = re.sub(r"sk-[A-Za-z0-9_-]+", "[redacted]", message)
    message = re.sub(r"https?://[^\s'\"]+", "[url]", message)
    message = re.sub(r"(?<!\w)/(?:[^\s:;'\"]+/)*[^\s:;'\"]*", "[path]", message)
    line = None
    trace = error.__traceback__
    while trace is not None:
        if trace.tb_frame.f_code.co_filename == "<generated-pipeline>":
            line = trace.tb_lineno
        trace = trace.tb_next
    return {"ok": False, "error_type": type(error).__name__[:80], "message": message[:500], "line": line}


def _worker(input_path: str, output_path: str, status_path: str) -> int:
    """Trusted child entrypoint. Only this wrapper can access process/files."""
    try:
        with open(input_path, "rb") as stream:
            payload = pickle.load(stream)  # trusted parent-created input only
        _limit_address_space(payload["metadata"]["memory_limit_bytes"])
        validate_source(payload["source"])
        safe_builtins = {name: getattr(builtins, name) for name in _SAFE_BUILTIN_NAMES}
        safe_builtins["__import__"] = _guarded_import
        namespace = {"__builtins__": safe_builtins, "__name__": "generated_pipeline"}
        compiled = compile(payload["source"], "<generated-pipeline>", "exec")
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=payload["metadata"]["threads"]):
            exec(compiled, namespace, namespace)
            result = namespace["fit_predict"](payload["X_train"], payload["y_train"],
                                               payload["X_valid"], payload["X_test"], payload["metadata"])
        if not isinstance(result, dict) or not {"valid", "test"} <= set(result):
            raise GeneratedPipelineError("fit_predict must return a dict with valid and test arrays")
        valid = np.asarray(result["valid"], dtype="float64")
        test = np.asarray(result["test"], dtype="float64")
        classification = payload["metadata"]["task_type"] == "classification"
        width = len(payload["metadata"]["classes"]) if classification else 1
        if valid.size > len(payload["X_valid"]) * width or test.size > len(payload["X_test"]) * width:
            raise GeneratedPipelineError("Prediction arrays exceed the contract shape")
        classes = result.get("classes", [])
        if classification and not isinstance(classes, (list, tuple, np.ndarray, pd.Index)):
            raise GeneratedPipelineError("Classification requires an explicit classes list")
        classes = np.asarray(classes, dtype=str)
        if classes.ndim != 1 or len(classes) > width:
            raise GeneratedPipelineError("Classification classes have invalid shape")
        np.savez(output_path, valid=valid, test=test, classes=classes)
        status = {"ok": True}
    except BaseException as error:
        status = _runtime_message(error)
    with open(status_path, "w", encoding="utf-8") as stream:
        json.dump(status, stream, ensure_ascii=True)
    return 0 if status["ok"] else 1


def _safe_environment(directory: str, threads: int) -> dict:
    # Construct a fresh environment: never copy credentials, provider endpoint,
    # proxy variables or the rest of the agent's process environment.
    return {"PATH": os.defpath, "HOME": directory, "TMPDIR": directory,
            "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": str(threads), "OPENBLAS_NUM_THREADS": str(threads),
            "MKL_NUM_THREADS": str(threads), "NUMEXPR_NUM_THREADS": str(threads),
            "VECLIB_MAXIMUM_THREADS": str(threads), "LOKY_MAX_CPU_COUNT": str(threads)}


def _cgroup_memory_headroom() -> int | None:
    """Read visible v1/v2 limits, mapping hierarchy paths through mount roots."""
    names = {"cgroup2": ("memory.max", "memory.current"),
             "cgroup": ("memory.limit_in_bytes", "memory.usage_in_bytes")}
    def absolute_path(value):
        # mountinfo escapes whitespace/backslashes as octal. Never let a
        # namespace-relative '..' path escape the actual visible mount point.
        value = re.sub(r"\\([0-7]{3})", lambda match: chr(int(match[1], 8)), value)
        path = Path(value)
        return path if path.is_absolute() and ".." not in path.parts and "\0" not in value else None

    mounts = []
    try:
        for line in Path("/proc/self/mountinfo").read_text().splitlines():
            fields = line.split()
            try:
                separator = fields.index("-")
                kind = fields[separator + 1]
                if separator < 6 or len(fields) < separator + 4 or kind not in names:
                    continue
                if kind == "cgroup" and "memory" not in set(
                        (fields[5] + "," + fields[separator + 2] + "," + fields[separator + 3]).split(",")):
                    continue
                hierarchy_root, mount_point = absolute_path(fields[3]), absolute_path(fields[4])
                if mount_point is not None:
                    # A namespace may show a mount root such as '/..'. It
                    # cannot be mapped safely, but its visible root limit can
                    # still be read without following any parent component.
                    mounts.append((kind, hierarchy_root, mount_point))
            except (ValueError, IndexError):
                continue
    except OSError:
        pass
    if not mounts:
        # Older restricted environments may hide mountinfo. Preserve ordinary
        # root-mount discovery, without guessing a subtree offset.
        mounts = [("cgroup2", Path("/"), Path("/sys/fs/cgroup")),
                  ("cgroup", Path("/"), Path("/sys/fs/cgroup/memory"))]
    groups = []
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            try:
                _, controllers, relative = line.split(":", 2)
                kind = "cgroup2" if not controllers else "cgroup" if "memory" in controllers.split(",") else None
                path = absolute_path(relative)
                if kind is not None and path is not None:
                    groups.append((kind, path))
            except ValueError:
                continue
    except OSError:
        pass
    candidates = []
    for kind, hierarchy_root, mount_point in mounts:
        candidates.append((mount_point, *names[kind]))
        for group_kind, group_path in groups:
            if (group_kind != kind or hierarchy_root is None
                    or not group_path.is_relative_to(hierarchy_root)):
                # In cgroup namespaces only '/' may be visible while mountinfo
                # retains a host subtree root. The mount-point limit remains a
                # conservative fallback; do not invent a hidden child path.
                continue
            directory = mount_point / group_path.relative_to(hierarchy_root)
            while directory.is_relative_to(mount_point):
                candidates.append((directory, *names[kind]))
                if directory == mount_point:
                    break
                directory = directory.parent
    headrooms = []
    for directory, limit_name, usage_name in candidates:
        try:
            limit = int((directory / limit_name).read_text().strip())
            used = int((directory / usage_name).read_text().strip())
            if 0 < limit < 2**60 and used >= 0:
                headrooms.append(max(0, limit - used))
        except (OSError, ValueError):
            pass  # "max" means unlimited, not zero.
    return min(headrooms) if headrooms else None


def _memory_budget() -> int:
    """Leave headroom for the supervisor and native portfolio in the same cgroup."""
    try:
        requested_mb = float(os.environ.get("GENERATED_MEMORY_LIMIT_MB", "8192"))
    except ValueError:
        raise GeneratedPipelineError("GENERATED_MEMORY_LIMIT_MB must be a finite number between 128 and 24576") from None
    if not math.isfinite(requested_mb) or not 128 <= requested_mb <= 24576:
        raise GeneratedPipelineError("GENERATED_MEMORY_LIMIT_MB must be a finite number between 128 and 24576")
    limits = [int(requested_mb * 1024**2), int(psutil.virtual_memory().available * .5)]
    cgroup = _cgroup_memory_headroom()
    if cgroup is not None:
        limits.append(int(cgroup * .75))
    result = min(limits)
    if result < 128 * 1024**2:
        raise GeneratedPipelineError("Insufficient free memory for a generated pipeline; retaining the current champion")
    return result


def _limit_address_space(memory_budget: int):
    """Linux backstop: allow existing NumPy mappings plus a bounded growth.

    Virtual memory is not RSS. Setting RLIMIT_AS to the RSS budget alone breaks
    ordinary BLAS imports with large virtual reservations. The tree RSS watcher
    remains the aggregate limit, including joblib workers.
    """
    if not sys.platform.startswith("linux"):
        return
    import resource
    current = psutil.Process().memory_info().vms
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = current + int(memory_budget)
    if soft != resource.RLIM_INFINITY:
        limit = min(limit, soft)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


class _ProcessTree:
    """Retain process identities before they become reparented after a crash."""
    def __init__(self, process: subprocess.Popen):
        self.root_pid = process.pid
        self.members = {}
        self.peak_rss = 0
        try:
            root = psutil.Process(process.pid)
            root.create_time()  # Force identity caching before the PID can be reused.
            self.members[root.pid] = root
        except (psutil.Error, OSError):
            pass

    def sample(self) -> int:
        # Query saved members as well as the root: a reparented observed worker
        # can itself have children. psutil.is_running checks PID reuse.
        for member in list(self.members.values()):
            try:
                if member.is_running():
                    for child in member.children(recursive=True):
                        child.create_time()
                        if child.pid not in self.members or not self.members[child.pid].is_running():
                            self.members[child.pid] = child
            except (psutil.Error, OSError):
                pass
        rss = 0
        for member in list(self.members.values()):
            try:
                if member.is_running():
                    rss += member.memory_info().rss
            except (psutil.Error, OSError):
                pass
        self.peak_rss = max(rss, self.peak_rss)
        return rss

    def check_memory(self, budget: int):
        if self.sample() > budget:
            raise GeneratedPipelineError(
                f"Generated pipeline process tree exceeded its memory limit of {budget / 1024**2:.0f} MiB; "
                "use a smaller model, sparse features, or fewer parallel jobs")


def _terminate(process: subprocess.Popen, tree: _ProcessTree | None = None):
    # sklearn's parallel search may create joblib/loky descendants. Snapshot
    # only this candidate's tree before killing its root, because descendants
    # become reparented immediately afterward. Stop the root first so it cannot
    # launch replacement workers while the captured descendants are stopped.
    tree = tree or _ProcessTree(process)
    tree.sample()
    descendants = [member for member in tree.members.values() if member.pid != process.pid]
    try:
        if process.poll() is None:
            process.kill()
    except ProcessLookupError:
        pass
    for child in reversed(descendants):
        try:
            if child.is_running():
                child.kill()
        except (psutil.Error, OSError):
            pass
    process.wait(timeout=5)
    if descendants:
        try:
            psutil.wait_procs(descendants, timeout=1)
        except (psutil.Error, OSError):
            pass


def _checked_predictions(raw, rows: int, classification: bool, output_classes, expected_classes, metric: str):
    values = np.asarray(raw, dtype="float64")
    if not np.isfinite(values).all():
        raise GeneratedPipelineError("Predictions must contain only finite values")
    if not classification:
        if values.shape not in ((rows,), (rows, 1)):
            raise GeneratedPipelineError("Regression predictions must have one value per input row")
        values = values.reshape(rows)
        return np.maximum(values, 0.0) if metric == "rmsle" else values
    labels = list(np.asarray(output_classes, dtype=str))
    expected = list(np.asarray(expected_classes, dtype=str))
    if (not labels or len(set(labels)) != len(labels) or any(label not in expected for label in labels)
            or values.shape != (rows, len(labels))):
        raise GeneratedPipelineError("Classification probabilities require unique known classes and matching columns")
    if np.any(values < 0) or np.any(values > 1):
        raise GeneratedPipelineError("Classification probabilities must lie in [0, 1]")
    totals = values.sum(axis=1)
    if not np.allclose(totals, 1.0, atol=1e-5, rtol=1e-5):
        raise GeneratedPipelineError("Classification probability rows must sum to one")
    aligned = np.zeros((rows, len(expected)), dtype=float)
    for column, label in enumerate(labels):
        aligned[:, expected.index(label)] = values[:, column]
    if rows:
        aligned /= totals[:, None]
    return aligned


def evaluate_generated(evaluator, source: str, *, timeout_seconds: float | None = None):
    """Fit model-written Python on each *parent-owned* fold; score in the parent.

    Validation labels are never serialized. Fresh child processes also prevent a
    later fold from reading the prior fold's training labels through globals.
    The hard candidate deadline includes startup, serialization and every fold.
    """
    from .model import (EvalResult, _MAX_PRIOR_CACHE_BYTES, _cached_predictor, _diagnostics, _training_prior,
                        cpu_threads, report_metric, score_higher_better)
    source_hash = validate_source(source)
    memory_budget = _memory_budget()
    peak_rss = 0
    started = time.monotonic()
    if timeout_seconds is not None and (not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise TimeoutError("Generated pipeline candidate deadline reached")
    candidate_deadline = started + (timeout_seconds if timeout_seconds is not None else 900.0)
    def remaining():
        return min(candidate_deadline - time.monotonic(), evaluator.seconds_left())
    if remaining() <= 0:
        raise TimeoutError("Generated pipeline candidate deadline reached")
    task = evaluator.task
    classification = evaluator.task_type != "regression"
    shape = (len(evaluator.X), evaluator.n_classes) if classification else (len(evaluator.X),)
    oof = np.full(shape, np.nan)
    test_predictions, fold_scores, class_priors = [], [], []
    threads = cpu_threads()
    base_metadata = {"task_type": "classification" if classification else "regression",
                     "metric": evaluator.metric,
                     "classes": [str(value) for value in evaluator.classes] if classification else [],
                     "seed": 42, "threads": threads, "categorical_columns": list(evaluator.cat_cols),
                     "numeric_columns": list(evaluator.num_cols)}
    for fold_index, (train_indices, valid_indices) in enumerate(evaluator.folds):
        if remaining() <= 0:
            raise TimeoutError("Generated pipeline candidate deadline reached")
        with tempfile.TemporaryDirectory(prefix="automl-generated-") as directory:
            input_path, output_path, status_path = [str(Path(directory) / name)
                                                    for name in ("input.pkl", "predictions.npz", "status.json")]
            # The public function contract is row-position based. Fold slicing
            # retains non-contiguous source labels; normalize all four indices
            # so ordinary pandas/NumPy preprocessing cannot accidentally align
            # fold positions with the original task's index labels. The parent
            # keeps its original indices for OOF assignment and scoring.
            payload = {"source": source,
                       "X_train": evaluator.X.iloc[train_indices].reset_index(drop=True),
                       "y_train": evaluator.y.iloc[train_indices].reset_index(drop=True),
                       "X_valid": evaluator.X.iloc[valid_indices].reset_index(drop=True),
                       "X_test": task.test[task.feature_cols].reset_index(drop=True),
                       "metadata": {**base_metadata, "time_limit_seconds": max(
                           0.0, remaining() / (len(evaluator.folds) - fold_index)),
                           "memory_limit_bytes": memory_budget,
                           "memory_limit_mb": memory_budget / 1024**2}}
            with open(input_path, "wb") as stream:
                pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
            del payload
            if remaining() <= 0:
                raise TimeoutError("Generated pipeline candidate deadline reached")
            process = subprocess.Popen([sys.executable, "-I", str(Path(__file__).absolute()),
                                        "--worker", input_path, output_path, status_path],
                                       cwd=directory, env=_safe_environment(directory, threads),
                                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL)
            tree = _ProcessTree(process)
            try:
                while process.poll() is None:
                    tree.check_memory(memory_budget)
                    if remaining() <= 0:
                        raise TimeoutError("Generated pipeline candidate deadline reached")
                    time.sleep(min(0.05, max(0.001, remaining())))
                if remaining() <= 0:
                    raise TimeoutError("Generated pipeline candidate deadline reached")
            finally:
                _terminate(process, tree)
                peak_rss = max(peak_rss, tree.peak_rss)
            if not Path(status_path).is_file() or Path(status_path).stat().st_size > 8192:
                raise GeneratedPipelineError(f"Generated pipeline process exited without a valid result (exit code {process.returncode})")
            with open(status_path, encoding="utf-8") as stream:
                status = json.load(stream)
            if not status.get("ok"):
                location = f" at generated line {status['line']}" if status.get("line") else ""
                raise GeneratedPipelineError(f"{status.get('error_type', 'RuntimeError')}{location}: {status.get('message', 'pipeline failed')}")
            expected_bytes = 8 * (len(valid_indices) + len(task.test)) * evaluator.n_classes
            if not Path(output_path).is_file() or Path(output_path).stat().st_size > expected_bytes + 1024 * 1024:
                raise GeneratedPipelineError("Generated pipeline prediction file exceeds expected size")
            with np.load(output_path, allow_pickle=False) as values:
                prediction = _checked_predictions(values["valid"], len(valid_indices), classification,
                                                  values["classes"], evaluator.classes, evaluator.metric)
                test_prediction = _checked_predictions(values["test"], len(task.test), classification,
                                                       values["classes"], evaluator.classes, evaluator.metric)
        oof[valid_indices] = prediction
        test_predictions.append(test_prediction)
        fold_scores.append(score_higher_better(evaluator.y.iloc[valid_indices].to_numpy(), prediction,
                                              evaluator.metric, evaluator.classes))
        if classification:
            class_priors.append(_training_prior(evaluator.y.iloc[train_indices], evaluator.classes))
    if remaining() <= 0:
        raise TimeoutError("Generated pipeline candidate deadline reached")
    mask = evaluator.oof_mask.copy()
    y_true = evaluator.y.to_numpy(dtype=object if classification else float)
    test_mean = np.mean(test_predictions, axis=0)
    cache_priors = classification and sum(values.nbytes for values in test_predictions) <= _MAX_PRIOR_CACHE_BYTES
    name, metric_value = report_metric(y_true[mask], oof[mask], evaluator.metric, evaluator.classes)
    diagnostics = _diagnostics(task, y_true, oof, mask, evaluator.classes, evaluator.validation)
    diagnostics.update(backend="generated", full_refit=False, cpu_threads=threads,
                       prior_cache_available=cache_priors,
                       generated_pipeline={"successful_folds": len(fold_scores), "expected_folds": len(evaluator.folds),
                                            "executed": True,
                                            "subprocesses": len(fold_scores), "code_sha256": source_hash,
                                            "memory_limit_bytes": memory_budget, "observed_peak_tree_rss_bytes": peak_rss,
                                            "validation_labels_exposed": False,
                                            "guard": "AST/import guard, not an OS sandbox"})
    return EvalResult(score=score_higher_better(y_true[mask], oof[mask], name, evaluator.classes),
                      metric_name=name, metric_value=metric_value,
                      predict_test=_cached_predictor(task, test_mean, evaluator.classes),
                      fold_scores=fold_scores, seconds=time.monotonic() - started,
                      oof_predictions=oof, test_predictions=test_mean, oof_mask=mask,
                      classes=evaluator.classes, diagnostics=diagnostics, feature_config={},
                      model_config={"backend": "generated", "python_source": source, "code_sha256": source_hash},
                      fold_indices=[indices.copy() for _, indices in evaluator.folds],
                      y_true=y_true, task=task, fold_test_predictions=test_predictions if cache_priors else [],
                      training_class_priors=class_priors if cache_priors else [])


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--worker":
        raise SystemExit(2)
    raise SystemExit(_worker(sys.argv[2], sys.argv[3], sys.argv[4]))
