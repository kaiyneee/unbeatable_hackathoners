#!/usr/bin/env python3
"""Reproduce the regression experiments with fixed temporal folds and <=4 threads.

Example:
    python docs/benchmarks/optimized/reproduce_regression.py \
        --task DATA_DIR/task.md --output tasks/reproduced-regression/evidence.json --phase all

No API calls, environment-file loading, submissions, row-level labels, or private
paths are included in the output. Source feature names in configurations come
from the supplied dataset. The default phase runs nine parameter trials; `all`
also runs three recency replacements and two additional-channel experiments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=Path, required=True, help="Task description or dataset directory")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate JSON evidence destination")
    parser.add_argument("--phase", choices=("parameters", "all"), default="parameters")
    parser.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument("--seconds", type=float, default=600, help="Overall experiment deadline, seconds")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo))
    os.environ.update(ML_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
                      OPENBLAS_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      FULL_REFIT="0", CV_FOLDS="3", VALIDATION_MODE="auto")
    os.environ.setdefault("MPLCONFIGDIR", str(args.output.parent / ".matplotlib"))
    import numpy as np
    import pandas as pd
    import pipeline.model as models
    from agent.research import _temporal_combinations
    from pipeline.data import discover
    from pipeline.features import FeaturePipeline
    from pipeline.model import HoldoutEvaluator, blend_evaluations, default_configs, is_better

    started = time.monotonic()
    deadline = started + args.seconds
    task = discover(args.task)
    if task.task_type != "regression" or task.eval_metric != "rmse":
        parser.error("This experiment requires a regression task evaluated with RMSE")
    if not models._HAS_LGBM:
        parser.error("LightGBM is required to reproduce the recorded comparisons")
    evaluator = HoldoutEvaluator(task, n_splits=3, seconds_left=lambda: deadline - time.monotonic())
    groups, group_stats = _temporal_combinations(task, evaluator.validation)
    if evaluator.validation["strategy"] != "expanding_time" or not groups:
        parser.error("This experiment requires future-period validation and recurring feature combinations")
    features, model = default_configs(task.task_type, task.eval_metric)
    features.update(cat_encoding="target", target_smoothing=2.0, categorical_combinations=groups)
    model.update(backend="lgbm", n_estimators=600, learning_rate=.05, num_leaves=31,
                 min_child_samples=30, reg_lambda=5.0)
    report = {"schema_version": 1, "status": "running", "metric": "rmse", "threads": args.threads,
              "full_refit": False, "validation_strategy": evaluator.validation["strategy"],
              "feature_group_statistics": group_stats,
              "fold_indices_sha256": [hashlib.sha256(np.asarray(v, dtype=np.int64).tobytes()).hexdigest()
                                      for _, v in evaluator.folds],
              "source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                                for name in ("pipeline/model.py", "pipeline/features.py", "pipeline/data.py")},
              "parameter_trials": [], "recency_trials": [], "dual_trials": [], "blend_trials": [],
              "limitation": "All choices reuse the same public temporal CV; neither the gate nor this search guarantees hidden-test improvement."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_results = []

    def persist():
        report["elapsed_seconds"] = time.monotonic() - started
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")

    def evaluate(label, smoothing, patch=None, encoder=FeaturePipeline, bucket="parameter_trials"):
        if deadline - time.monotonic() <= 1:
            raise TimeoutError("Experiment deadline")
        config = {**copy.deepcopy(features), "target_smoothing": smoothing}
        parameters = {**copy.deepcopy(model), **(patch or {})}
        models.FeaturePipeline = encoder  # Local process only; no repository source is modified.
        try:
            result = evaluator.evaluate(config, parameters)
        finally:
            models.FeaturePipeline = FeaturePipeline
        item = {"label": label, "rmse": result.metric_value, "fold_rmse": [-s for s in result.fold_scores],
                "seconds": result.seconds, "best_iterations": result.diagnostics["best_iterations"],
                "features": result.feature_config, "model": result.model_config,
                "paired_gate_vs_reference": is_better(result, all_results[0][1]) if all_results else False}
        report[bucket].append(item)
        all_results.append((label, result))
        persist()
        print(json.dumps({"label": label, "rmse": result.metric_value, "seconds": result.seconds}), flush=True)
        return result

    def mixtures(first_name, first, others):
        for name, other in others:
            for weight in (.25, .5, .75):
                result = blend_evaluations(first, other, weight=weight)
                report["blend_trials"].append({"components": [first_name, name], "weight_first": weight,
                    "rmse": result.metric_value, "fold_rmse": [-s for s in result.fold_scores],
                    "paired_gate_vs_first": is_better(result, first)})

    class RecencyPipeline(FeaturePipeline):
        time_column = evaluator.validation["column"]
        half_life = 1.0

        def weights(self, index):
            period = self.periods.reindex(index)
            if period.isna().any():
                raise ValueError("Unaligned inner-fold period weights")
            if self.half_life == "latest":
                return period.eq(period.max()).to_numpy(dtype=float)
            return np.exp2((period.to_numpy(dtype=float) - period.max()) / self.half_life)

        def fit(self, X, y):
            values = X[self.time_column]
            if not pd.api.types.is_numeric_dtype(values):
                values = pd.to_datetime(values, errors="raise", utc=True)
            self.periods = pd.Series(pd.Categorical(values, categories=sorted(values.dropna().unique()),
                                                   ordered=True).codes, index=X.index, dtype=float)
            super().fit(X, y)
            self.state["target_prior"] = np.average(self._target_matrix(y), axis=0, weights=self.weights(X.index))
            return self

        def _target_table(self, values, target, smoothing):
            weights = self.weights(values.index)
            prior = np.average(target, axis=0, weights=weights)
            frame = pd.DataFrame(target * weights[:, None], columns=range(target.shape[1]))
            frame["category"], frame["weight"] = values.to_numpy(), weights
            grouped = frame.groupby("category", observed=True)
            sums, mass = grouped[list(range(target.shape[1]))].sum(), grouped["weight"].sum()
            encoded = (sums + smoothing * prior).div(mass + smoothing, axis=0)
            return {j: encoded[j].to_dict() for j in range(target.shape[1])}, prior

    class DualPipeline:
        def __init__(self, categories, numbers, config, task_type):
            self.mean = FeaturePipeline(categories, numbers, config, task_type)
            self.recent = RecencyPipeline(categories, numbers, config, task_type)
            self.native_columns = []
            self.names = [name for name, _ in self.mean.combinations]

        def combine(self, ordinary, recent):
            result = ordinary.copy()
            for name in self.names:
                result["__recency_" + name] = recent[name].to_numpy()
            self.native_columns = self.mean.native_columns
            return result

        def fit_transform(self, X, y):
            return self.combine(self.mean.fit_transform(X, y), self.recent.fit_transform(X, y))

        def transform(self, X):
            return self.combine(self.mean.transform(X), self.recent.transform(X))

    try:
        evaluate("reference_s2_l31_min30", 2.0)
        for smoothing in (.1, .5, 1., 5.):
            evaluate(f"smoothing_{smoothing}", smoothing)
        best_index = min(range(len(all_results)), key=lambda i: all_results[i][1].metric_value)
        smoothing = all_results[best_index][1].feature_config["target_smoothing"]
        for label, patch in (
            ("l63_min20_lr04", {"num_leaves": 63, "min_child_samples": 20, "n_estimators": 1200, "learning_rate": .04}),
            ("l127_min10_lr03", {"num_leaves": 127, "min_child_samples": 10, "n_estimators": 1800, "learning_rate": .03}),
            ("l63_min10_lr03_reg1", {"num_leaves": 63, "min_child_samples": 10, "n_estimators": 1800, "learning_rate": .03, "reg_lambda": 1.}),
            ("l31_min10_lr05_reg1", {"num_leaves": 31, "min_child_samples": 10, "n_estimators": 1200, "learning_rate": .05, "reg_lambda": 1.}),
        ):
            evaluate(label, smoothing, patch)
        ordered = sorted(all_results, key=lambda pair: pair[1].metric_value)
        best_name, best = ordered[0]
        others = ordered[1:4]
        if all(pair[0] != all_results[0][0] for pair in ordered[:4]):
            others.append(all_results[0])
        mixtures(best_name, best, others)
        report["selected_single"] = {"label": best_name, "rmse": best.metric_value,
                                     "features": best.feature_config, "model": best.model_config}
        if args.phase == "all":
            # The recency phase compares the same selected single-model config.
            features.update(best.feature_config)
            model.update(best.model_config)
            smoothing = features["target_smoothing"]
            for half_life in (1., 2., "latest"):
                RecencyPipeline.half_life = half_life
                label = f"half_life_{half_life}" if half_life != "latest" else "latest_only"
                result = evaluate(label, smoothing, encoder=RecencyPipeline, bucket="recency_trials")
                mixtures(best_name, best, [(label, result)])
            for half_life in (1., "latest"):
                RecencyPipeline.half_life = half_life
                label = "dual_half_life_1" if half_life != "latest" else "dual_latest_only"
                result = evaluate(label, smoothing, encoder=DualPipeline, bucket="dual_trials")
                mixtures(best_name, best, [(label, result)])
        report["status"] = "completed"
    except TimeoutError:
        report["status"] = "time_budget_reached"
    except Exception as error:
        report["status"], report["error_type"] = "error", type(error).__name__
        raise
    finally:
        models.FeaturePipeline = FeaturePipeline
        persist()
    return 0 if report["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
