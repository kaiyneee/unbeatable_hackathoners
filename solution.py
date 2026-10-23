"""Hackathon entry point: a durable submission plus a supervised AutoResearch worker."""
from __future__ import annotations

import gc
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
log = logging.getLogger("solution")
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
except ImportError:
    pass


def _number(name: str, default: float, low: float, high: float) -> float:
    value = float(os.environ.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _artifact_directory(task) -> Path:
    return Path(os.environ.get("RUN_ARTIFACTS_DIR", str(task.task_dir / "run_artifacts"))).resolve()


def _trivial_score(evaluator):
    """Measure the safety prediction with training-only fold statistics."""
    import numpy as np
    from pipeline.model import report_metric, score_higher_better
    task = evaluator.task
    y = evaluator.y
    if task.task_type == "regression":
        predictions = np.zeros(len(y))
    else:
        predictions = np.zeros((len(y), len(evaluator.classes)))
    mask = np.zeros(len(y), dtype=bool)
    for train_idx, valid_idx in evaluator.folds:
        train_y = y.iloc[train_idx]
        if task.task_type == "regression":
            value = train_y.median() if task.eval_metric in {"mae", "mape"} else train_y.mean()
            predictions[valid_idx] = value
        else:
            counts = train_y.value_counts(normalize=True)
            if task.needs_proba:
                predictions[valid_idx] = [counts.get(c, 0.0) for c in evaluator.classes]
            else:
                predictions[valid_idx, list(evaluator.classes).index(train_y.mode().iloc[0])] = 1.0
        mask[valid_idx] = True
    actual = y.iloc[np.flatnonzero(mask)].to_numpy()
    name, value = report_metric(actual, predictions[mask], task.eval_metric, evaluator.classes)
    return {"metric_name": name, "metric_value": value,
            "score": score_higher_better(actual, predictions[mask], task.eval_metric, evaluator.classes)}


def run_worker(task_arg: str) -> int:
    from pipeline.artifacts import RunRecorder, task_metadata
    from pipeline.data import discover, write_submission

    task = discover(Path(task_arg))
    recorder = RunRecorder(_artifact_directory(task), task_metadata(task))
    os.environ.setdefault("MPLCONFIGDIR", str(recorder.directory / ".mpl-cache"))
    from pipeline.model import HoldoutEvaluator, default_configs
    deadline = float(os.environ["_AUTORESEARCH_DEADLINE"])
    seconds_left = lambda: deadline - time.monotonic()
    evaluator = HoldoutEvaluator(task, seconds_left=seconds_left)
    baseline = _trivial_score(evaluator)
    recorder.report["baseline"] = baseline
    recorder.event({"event": "safety_validation", **baseline})
    champion_score = baseline["score"]

    def checkpoint(result, feat, model, stage="research"):
        nonlocal champion_score
        if result.score <= champion_score:
            recorder.event({"event": "below_safety", "metric_value": result.metric_value})
            return False
        # Replace the CSV before recording success; the old CSV survives any validation failure.
        write_submission(result.predict_test(task.test), task)
        champion_score = result.score
        try:
            recorder.checkpoint(result, feat, model, stage)
        except Exception:
            log.exception("CSV checkpoint is durable, but its report metadata could not be committed")
        log.info("Checkpoint: %s=%.6f, backend=%s", result.metric_name, result.metric_value, model.get("backend"))
        return True

    feat0, model0 = default_configs(task.task_type, task.eval_metric)
    core = None
    try:
        if seconds_left() <= 0:
            raise TimeoutError("No training budget remains")
        core = evaluator.evaluate(feat0, model0)
        checkpoint(core, core.feature_config or feat0, core.model_config or model0, "core")
    except TimeoutError as error:
        recorder.event({"event": "deadline", "stage": "core", "reason": str(error)})
        recorder.finish("time_budget_reached", output_path=task.output_path)
        return 0
    except Exception as error:
        log.exception("Core failed; durable safety submission remains")
        recorder.event({"event": "error", "stage": "core", "error": f"{type(error).__name__}: {error}"})
        # A failed optional backend must not make every subsequent experiment fail.
        feat0, model0 = default_configs(task.task_type, task.eval_metric)
        model0["backend"] = "histgb"
        try:
            core = evaluator.evaluate(feat0, model0)
            checkpoint(core, core.feature_config or feat0, core.model_config or model0, "fallback_core")
        except Exception as fallback_error:
            recorder.event({"event": "error", "stage": "fallback_core", "error": str(fallback_error)})
            recorder.finish("safety_only", output_path=task.output_path)
            return 0

    try:
        from agent.llm import LLMClient, TokenBudget
        from agent.research import AutoResearch
        budget = TokenBudget(int(_number("LLM_TOKEN_BUDGET", 32000, 0, 2000000)))
        llm = LLMClient(budget)
        recorder.report["llm_mode"] = llm.mode
        iters = int(_number("MAX_ITERS", os.environ.get("RESEARCH_MAX_ITERS", 16), 0, 100))
        research = AutoResearch(task, llm, seconds_left=seconds_left, evaluator=evaluator, base_eval=core,
                                max_iters=iters, on_improvement=checkpoint, on_event=recorder.event,
                                research_mode=os.environ.get("LLM_RESEARCH_MODE", "pipeline"))
        research.run()
        recorder.finish("completed" if seconds_left() > 0 else "time_budget_reached",
                        tokens_used=budget.used, llm_mode=llm.mode, output_path=task.output_path)
    except Exception as error:
        log.exception("Research failed; the last checkpoint remains available")
        recorder.event({"event": "error", "stage": "research", "error": f"{type(error).__name__}: {error}"})
        recorder.finish("research_error", output_path=task.output_path)
    return 0


def _stop_worker(process):
    # The worker owns a fresh session/process group. Its root may already have
    # exited while generated/joblib descendants still run in that group.
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pass
        finally:
            # Waiting for the root does not prove that the group is empty:
            # descendants may ignore TERM even when the root responds to it.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(timeout=2)
    else:
        try:
            process.terminate()
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        except ProcessLookupError:
            pass


def main(task_arg: str) -> int:
    started = time.monotonic()
    total = _number("TIME_BUDGET_SECONDS", 10800, 0.05, 10800)
    reserve = _number("TIME_BUFFER_SECONDS", min(300, max(0.1, total * .05)), 0, 3600)
    reserve = min(reserve, total * .25)
    from pipeline.artifacts import RunRecorder, task_metadata
    from pipeline.data import discover, write_trivial_submission
    task = discover(Path(task_arg))
    write_trivial_submission(task)
    directory = _artifact_directory(task)
    recorder = RunRecorder(directory, task_metadata(task), reset=True)
    recorder.record_submission_hash()
    recorder.report["stage"] = "safety"
    recorder.report["time_budget_seconds"] = total
    recorder.event({"event": "safety_written", "output_path": task.output_path})
    del task, recorder
    gc.collect()
    remaining = started + total - time.monotonic()
    if remaining <= reserve:
        recorder = RunRecorder(directory, {})
        recorder.offset = time.monotonic() - started
        recorder.started = time.monotonic()
        recorder.finish("time_budget_reached")
        return 0
    env = os.environ.copy()
    env["_AUTORESEARCH_DEADLINE"] = str(started + total - reserve)
    env["RUN_ARTIFACTS_DIR"] = str(directory)
    threads = str(max(1, min(8, int(env.get("ML_THREADS", "8")))))
    env["ML_THREADS"] = threads
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = threads
    process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "--worker", task_arg],
                               env=env, start_new_session=(os.name == "posix"))
    status = None
    previous_term = None
    if os.name == "posix":
        previous_term = signal.getsignal(signal.SIGTERM)
        def interrupted_by_term(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted_by_term)
    try:
        process.wait(timeout=max(.01, started + total - time.monotonic() - .1))
        if process.returncode:
            status = "worker_error"
    except subprocess.TimeoutExpired:
        log.warning("Hard time budget reached; preserving the last atomic checkpoint")
        status = "time_budget_reached"
    except KeyboardInterrupt:
        status = "interrupted"
    finally:
        try:
            _stop_worker(process)
        finally:
            if previous_term is not None:
                signal.signal(signal.SIGTERM, previous_term)
    recorder = RunRecorder(directory, {})
    # A worker can spend minutes between events. Final elapsed time must come
    # from the supervisor clock, not the last persisted event timestamp.
    recorder.offset = time.monotonic() - started
    recorder.started = time.monotonic()
    if status is not None:
        recorder.event({"event": status, "worker_exit_code": process.returncode})
        recorder.finish(status)
    recorder.verify_submission()
    log.info("Finished in %.1fs. Report: %s", time.monotonic() - started, directory / "report.html")
    return 0


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "--worker":
            raise SystemExit(run_worker(sys.argv[2]))
        raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "task.md"))
    except Exception:
        log.exception("Cannot initialize task; check input files and configuration")
        raise SystemExit(1)
