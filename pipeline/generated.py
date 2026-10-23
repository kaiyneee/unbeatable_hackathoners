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
    "numpy", "numpy.random", "numpy.linalg", "pandas", "math", "statistics",
    "scipy", "scipy.sparse", "scipy.special", "scipy.stats",
    "sklearn", "sklearn.pipeline", "sklearn.compose", "sklearn.preprocessing",
    "sklearn.impute", "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm",
    "sklearn.neighbors", "sklearn.tree", "sklearn.naive_bayes",
    "sklearn.feature_selection", "sklearn.decomposition", "sklearn.base",
    "sklearn.model_selection", "sklearn.metrics", "sklearn.utils",
    "sklearn.utils.class_weight", "sklearn.utils.multiclass",
    "catboost", "lightgbm", "lightgbm.sklearn", "xgboost", "xgboost.sklearn",
}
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
    "DataSource", "f2py", "ctypeslib", "distutils", "testing", "show_versions",
}
_SAFE_BUILTIN_NAMES = {
    "abs", "all", "any", "bool", "bytes", "callable", "chr", "complex", "dict",
    "enumerate", "filter", "float", "frozenset", "int", "isinstance", "issubclass",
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
    if level or name not in _ALLOWED_IMPORTS:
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


def _terminate(process: subprocess.Popen):
    if process.poll() is not None:
        return
    # sklearn's parallel search may create joblib/loky descendants. Snapshot
    # only this candidate's tree before killing its root, because descendants
    # become reparented immediately afterward. Stop the root first so it cannot
    # launch replacement workers while the captured descendants are stopped.
    descendants = []
    try:
        descendants = psutil.Process(process.pid).children(recursive=True)
    except (psutil.Error, OSError):
        # Some local macOS sandboxes deny reading even an owned process tree.
        # A failed optional inspection must still stop the direct child; the
        # outer worker process group remains the final global-deadline guard.
        pass
    try:
        process.kill()
    except ProcessLookupError:
        pass
    for child in reversed(descendants):
        try:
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
                           0.0, remaining() / (len(evaluator.folds) - fold_index))}}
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
            try:
                while process.poll() is None:
                    if remaining() <= 0:
                        raise TimeoutError("Generated pipeline candidate deadline reached")
                    time.sleep(min(0.05, max(0.001, remaining())))
                if remaining() <= 0:
                    raise TimeoutError("Generated pipeline candidate deadline reached")
            finally:
                _terminate(process)
            if not Path(status_path).is_file() or Path(status_path).stat().st_size > 8192:
                raise GeneratedPipelineError("Generated pipeline process exited without a valid result")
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
