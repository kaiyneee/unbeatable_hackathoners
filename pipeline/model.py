"""Resource-aware tabular models, honest validation and OOF ensembles.

The validation split is shared by every experiment. Future-period test sets use
expanding temporal folds; repeated feature rows stay together in grouped CV.
Only validated OOF rows participate in model selection. Test predictions are
cached, so rejected experiments and ensembles do not retain fitted models in RAM.
"""

from __future__ import annotations

import copy
import logging
import os
import re
import time
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import KFold, StratifiedKFold, StratifiedGroupKFold

from .data import positive_class
from .features import FeaturePipeline

log = logging.getLogger("pipeline.model")
SEED = 42
_LOWER_IS_BETTER = {"rmse", "rmsle", "mse", "mae", "mape", "logloss"}
_BACKENDS = ("catboost", "lgbm", "histgb")
_MAX_PRIOR_CACHE_BYTES = 128 * 1024 * 1024

try:
    import lightgbm as lgb
    _HAS_LGBM = True
except Exception as error:
    lgb = None
    _HAS_LGBM = False
    _LGBM_ERROR = str(error)
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    _HAS_CATBOOST = True
except Exception as error:
    _HAS_CATBOOST = False
    _CATBOOST_ERROR = str(error)


def cpu_threads() -> int:
    """Respect the platform's eight-CPU limit, including inherited BLAS workers."""
    return max(1, min(8, os.cpu_count() or 1, int(os.environ.get("ML_THREADS", "8"))))


def _probabilities(pred) -> np.ndarray:
    values = np.asarray(pred, dtype="float64")
    if values.ndim != 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("Classifier must return a finite probability matrix")
    values = np.clip(values, 1e-15, 1.0)
    return values / values.sum(axis=1, keepdims=True)


def _regression_predictions(pred, metric: str) -> np.ndarray:
    """Apply the same RMSLE output domain before validation and submission.

    Predictions below zero become zero; actual targets are never changed.
    NaNs outside a temporal OOF mask remain NaN until the mask is applied.
    """
    values = np.asarray(pred, dtype="float64")
    return np.maximum(values, 0.0) if metric == "rmsle" else values


def _precision_recall_score(y, proba, classes, metric: str) -> float:
    """Binary positive-class or multiclass macro one-vs-rest PR score.

    Average precision uses sklearn's step-weighted definition. ``pr_auc``
    instead integrates precision_recall_curve with the trapezoidal rule;
    these quantities are deliberately distinct. A class with no positives
    receives zero rather than an artificial trapezoidal endpoint area.
    """
    selected = [str(positive_class(list(classes)))] if len(classes) <= 2 else list(classes)
    values = []
    for label in selected:
        actual = y == label
        if not np.any(actual):
            values.append(0.0)
            continue
        scores = proba[:, list(classes).index(label)]
        if metric == "average_precision":
            values.append(float(skm.average_precision_score(actual, scores)))
        else:
            precision, recall, _ = skm.precision_recall_curve(actual, scores)
            values.append(float(skm.auc(recall, precision)))
    return float(np.mean(values))


def _bounded_coefficient(value, name: str, low: float, high: float) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    value = float(value)
    if not np.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    return value


def _training_class_weights(y, power: float) -> dict | None:
    power = _bounded_coefficient(power, "class_weight_power", 0, 1)
    if power == 0:
        return None
    counts = pd.Series(y).value_counts()
    return {label: float((len(y) / (len(counts) * count)) ** power)
            for label, count in counts.items()}


def _training_prior(y, classes) -> np.ndarray:
    counts = pd.Series(y).value_counts(normalize=True)
    return np.array([counts.get(label, 0.0) for label in classes], dtype=float)


def _prior_predictions(pred, prior, beta: float) -> np.ndarray:
    values = _probabilities(pred)
    prior = np.asarray(prior, dtype=float)
    if prior.shape != (values.shape[1],) or not np.isfinite(prior).all() or np.any(prior < 0):
        raise ValueError("Class prior must be finite, nonnegative and aligned with prediction columns")
    # These are positive weights, not probabilities yet: a rare-class weight
    # may legitimately exceed one. Clipping before normalization changes ratios.
    weighted = values * np.maximum(prior, 1e-12) ** (-beta)
    return weighted / weighted.sum(axis=1, keepdims=True)


def report_metric(y_true, pred, metric: str, classes=None) -> tuple[str, float]:
    if metric in ("rmse", "mse", "mae", "mape", "r2", "rmsle"):
        y, p = np.asarray(y_true, dtype="float64"), np.asarray(pred, dtype="float64")
        if not np.isfinite(y).all() or not np.isfinite(p).all():
            raise ValueError("Metric received non-finite values")
        if metric == "rmse":
            value = np.sqrt(skm.mean_squared_error(y, p))
        elif metric == "mse":
            value = skm.mean_squared_error(y, p)
        elif metric == "mae":
            value = skm.mean_absolute_error(y, p)
        elif metric == "mape":
            value = skm.mean_absolute_percentage_error(y, p)
        elif metric == "r2":
            value = skm.r2_score(y, p) if len(y) >= 2 else 0.0
        else:
            if np.any(y < 0):
                raise ValueError("RMSLE requires nonnegative actual targets")
            value = np.sqrt(skm.mean_squared_error(np.log1p(y),
                                                   np.log1p(_regression_predictions(p, metric))))
        return metric, float(value)
    proba = _probabilities(pred)
    classes = np.asarray(classes, dtype=str)
    y = np.asarray(y_true, dtype=str)
    labels = classes[proba.argmax(axis=1)]
    if metric == "roc_auc":
        if len(classes) == 2:
            pos = str(positive_class(list(classes)))
            binary = y == pos
            value = skm.roc_auc_score(binary, proba[:, list(classes).index(pos)]) if np.unique(binary).size == 2 else 0.5
        else:
            # A small/grouped validation fold may not contain every rare class.
            aucs = [skm.roc_auc_score(y == c, proba[:, j]) for j, c in enumerate(classes)
                    if 0 < np.count_nonzero(y == c) < len(y)]
            value = float(np.mean(aucs)) if aucs else 0.5
    elif metric in ("average_precision", "pr_auc"):
        value = _precision_recall_score(y, proba, classes, metric)
    elif metric == "logloss":
        value = skm.log_loss(y, proba, labels=list(classes)) if len(classes) > 1 else 0.0
    elif metric == "accuracy":
        value = skm.accuracy_score(y, labels)
    elif metric == "balanced_accuracy":
        value = skm.balanced_accuracy_score(y, labels)
    elif metric == "micro_f1":
        value = skm.f1_score(y, labels, labels=list(classes), average="micro", zero_division=0)
    elif metric == "f1" and len(classes) == 2:
        value = skm.f1_score(y, labels, pos_label=str(positive_class(list(classes))), zero_division=0)
    else:
        average = "weighted" if metric == "weighted_f1" else "macro"
        value = skm.f1_score(y, labels, labels=list(classes), average=average, zero_division=0)
    return metric, float(value)


def score_higher_better(y_true, pred, metric: str, classes=None) -> float:
    name, value = report_metric(y_true, pred, metric, classes)
    return -value if name in _LOWER_IS_BETTER else value


@dataclass
class EvalResult:
    score: float
    metric_name: str
    metric_value: float
    predict_test: Callable[[pd.DataFrame], np.ndarray]
    fold_scores: list[float] = field(default_factory=list)
    seconds: float = 0.0
    oof_predictions: np.ndarray | None = None
    test_predictions: np.ndarray | None = None
    oof_mask: np.ndarray | None = None
    classes: np.ndarray | None = None
    diagnostics: dict = field(default_factory=dict)
    feature_config: dict = field(default_factory=dict)
    model_config: dict = field(default_factory=dict)
    fold_indices: list[np.ndarray] = field(default_factory=list)
    y_true: np.ndarray | None = None
    task: object | None = field(default=None, repr=False)
    fold_test_predictions: list[np.ndarray] = field(default_factory=list, repr=False)
    training_class_priors: list[np.ndarray] = field(default_factory=list, repr=False)
    refit_test_predictions: np.ndarray | None = field(default=None, repr=False)
    refit_class_prior: np.ndarray | None = field(default=None, repr=False)


def is_better(new: EvalResult, old: EvalResult, min_se: float = 1.0) -> bool:
    """Require improvement in the official OOF metric AND paired fold evidence.

    Averaging fold RMSE/F1 is not the same as scoring all OOF predictions. Checking
    only fold differences can accept an objectively worse aggregate result.
    The SE gate is a heuristic; repeated CV selection is not a statistical guarantee.
    """
    if not np.isfinite(new.score) or not np.isfinite(old.score) or new.score <= old.score + 1e-12:
        return False
    if new.oof_mask is not None and old.oof_mask is not None and not np.array_equal(new.oof_mask, old.oof_mask):
        return False
    if not new.fold_scores or len(new.fold_scores) != len(old.fold_scores):
        return True
    diffs = np.asarray(new.fold_scores, dtype=float) - np.asarray(old.fold_scores, dtype=float)
    if not np.isfinite(diffs).all() or diffs.mean() <= 0:
        return False
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0
    return bool(diffs.mean() > min_se * se)


def _default_model_config(task_type: str, metric: str = "") -> dict:
    cfg = {
        "backend": "lgbm" if _HAS_LGBM else ("catboost" if _HAS_CATBOOST else "histgb"),
        "n_estimators": 600,
        "learning_rate": 0.05,
        "depth": 6,
        "num_leaves": 31,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_samples": 20,
        "reg_lambda": 3.0,
    }
    if task_type == "multiclass":
        cfg["class_weight"] = None
    else:
        cfg["objective"] = "l1" if metric == "mae" else "regression"
        cfg["target_transform"] = "log1p" if metric == "rmsle" else "none"
    return cfg


def _build_lgbm(task_type: str, n_classes: int, cfg: dict):
    params = dict(n_estimators=int(cfg.get("n_estimators", 900)),
                  learning_rate=float(cfg.get("learning_rate", 0.05)),
                  num_leaves=int(cfg.get("num_leaves", 63)),
                  subsample=float(cfg.get("subsample", 0.9)), subsample_freq=1,
                  colsample_bytree=float(cfg.get("colsample_bytree", 0.9)),
                  min_child_samples=int(cfg.get("min_child_samples", 20)),
                  reg_lambda=float(cfg.get("reg_lambda", 3.0)), random_state=SEED,
                  n_jobs=cpu_threads(), verbosity=-1, deterministic=True, force_col_wise=True)
    if cfg.get("objective") == "tweedie":
        if task_type != "regression":
            raise ValueError("Tweedie objective applies only to regression")
        params.update(tweedie_variance_power=_bounded_coefficient(
            cfg.get("tweedie_variance_power", 1.7), "tweedie_variance_power", 1.01, 1.99),
            metric="rmse")
    if task_type == "regression":
        objective = cfg.get("objective", "regression")
        return lgb.LGBMRegressor(objective=objective if objective in ("l1", "huber", "tweedie") else "regression", **params)
    return lgb.LGBMClassifier(objective="multiclass" if n_classes > 2 else "binary",
                              class_weight=cfg.get("class_weight"), **params)


def _build_catboost(task_type: str, n_classes: int, cfg: dict):
    params = dict(iterations=int(cfg.get("n_estimators", 900)),
                  learning_rate=float(cfg.get("learning_rate", 0.05)), depth=int(cfg.get("depth", 6)),
                  l2_leaf_reg=float(cfg.get("reg_lambda", 3.0)),
                  bootstrap_type="Bernoulli", subsample=float(cfg.get("subsample", 0.9)),
                  rsm=float(cfg.get("colsample_bytree", 0.9)), random_seed=SEED,
                  thread_count=cpu_threads(), allow_writing_files=False, verbose=False)
    if task_type == "regression":
        loss = {"l1": "MAE", "huber": "Huber:delta=1.0"}.get(cfg.get("objective"), "RMSE")
        return CatBoostRegressor(loss_function=loss, **params)
    if cfg.get("class_weight") == "balanced" and cfg.get("class_weight_power") is None:
        params["auto_class_weights"] = "Balanced"
    return CatBoostClassifier(loss_function="MultiClass" if n_classes > 2 else "Logloss", **params)


def _build_histgb(task_type: str, cfg: dict):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    params = dict(learning_rate=float(cfg.get("learning_rate", 0.05)),
                  max_iter=int(cfg.get("n_estimators", 900)), max_leaf_nodes=int(cfg.get("num_leaves", 63)),
                  l2_regularization=float(cfg.get("reg_lambda", 3.0)), early_stopping=True,
                  random_state=SEED, warm_start=True)
    if task_type == "regression":
        return HistGradientBoostingRegressor(loss="absolute_error" if cfg.get("objective") == "l1" else "squared_error", **params)
    return HistGradientBoostingClassifier(class_weight=cfg.get("class_weight"), **params)


def _temporal_candidate(X: pd.DataFrame, test: pd.DataFrame):
    candidates = []
    for c in X.columns:
        name = str(c).lower()
        if not re.search(r"year|date|time|period|год|дата|месяц", name):
            continue
        if re.search(r"built|birth|founded|construction", name):
            continue
        train_col, test_col = X[c], test[c]
        if pd.api.types.is_numeric_dtype(train_col):
            tr = pd.to_numeric(train_col, errors="coerce")
            te = pd.to_numeric(test_col, errors="coerce")
        else:
            tr = pd.to_datetime(train_col, errors="coerce", utc=True)
            te = pd.to_datetime(test_col, errors="coerce", utc=True)
        unique = tr.dropna().nunique()
        if unique < 3 or tr.isna().any() or te.isna().any() or len(te) == 0:
            continue
        if te.min() > tr.max():
            priority = int(bool(re.search(r"factor|period|дата|date", name)))
            candidates.append((priority, -unique, str(c), tr))
    return max(candidates, key=lambda item: item[:3]) if candidates else None


def _output_predictions(raw: np.ndarray, task, classes) -> np.ndarray:
    if task.task_type == "regression":
        return _regression_predictions(raw, task.eval_metric).copy()
    if task.needs_proba:
        return np.asarray(raw).copy()
    return np.asarray(classes)[np.asarray(raw).argmax(axis=1)]


def _cached_predictor(task, raw: np.ndarray, classes):
    """Predict the task's test rows (also accepts an ID permutation/subset)."""
    original = task.test
    original_ids = original[task.id_col] if task.id_col in original else None
    unique_ids = original_ids is not None and original_ids.is_unique
    def predict(test_df: pd.DataFrame) -> np.ndarray:
        if test_df is original or test_df.equals(original):
            return _output_predictions(raw, task, classes)
        if unique_ids and task.id_col in test_df:
            indexer = pd.Index(original_ids).get_indexer(test_df[task.id_col])
            if np.all(indexer >= 0):
                expected = original.iloc[indexer][task.feature_cols].reset_index(drop=True)
                actual = test_df[task.feature_cols].reset_index(drop=True)
                if actual.equals(expected):
                    return _output_predictions(raw[indexer], task, classes)
        raise ValueError("Cached evaluator predicts only the original task.test rows")
    return predict


def _diagnostics(task, y, oof, mask, classes, validation, feature_importance=None):
    diagnostics = {"validation": dict(validation), "validated_rows": int(mask.sum()),
                   "training_rows": len(y), "oof_coverage": float(mask.mean())}
    if feature_importance:
        diagnostics["top_features"] = dict(sorted(feature_importance.items(), key=lambda kv: -kv[1])[:12])
    if task.task_type == "multiclass":
        yy = np.asarray(y, dtype=str)[mask]
        pred = np.asarray(classes)[oof[mask].argmax(axis=1)]
        scores = skm.f1_score(yy, pred, labels=list(classes), average=None, zero_division=0)
        diagnostics["per_class"] = [{"class": str(c), "f1": float(f), "support": int(np.sum(yy == c))}
                                    for c, f in zip(classes, scores)]
        confusion = skm.confusion_matrix(yy, pred, labels=list(classes))
        pairs = [(int(confusion[i, j]), str(classes[i]), str(classes[j]))
                 for i in range(len(classes)) for j in range(len(classes)) if i != j and confusion[i, j]]
        diagnostics["confusions"] = [{"actual": a, "predicted": p, "count": n}
                                     for n, a, p in sorted(pairs, reverse=True)[:6]]
    else:
        residual = np.asarray(y, dtype=float)[mask] - np.asarray(oof)[mask]
        diagnostics["residual"] = {"bias": float(residual.mean()), "median_abs": float(np.median(abs(residual))),
                                   "p95_abs": float(np.quantile(abs(residual), 0.95))}
        segments = []
        frame = task.train.loc[mask]
        for c in task.cat_cols[:12]:
            groups = pd.DataFrame({"value": frame[c].astype("string").fillna("__missing__").to_numpy(),
                                   "error2": residual ** 2}).groupby("value")["error2"].agg(["mean", "size"])
            groups = groups[groups["size"] >= max(10, int(mask.sum() * 0.005))]
            for value, row in groups.nlargest(2, "mean").iterrows():
                segments.append({"feature": c, "value": str(value), "rmse": float(np.sqrt(row["mean"])),
                                 "support": int(row["size"])})
        diagnostics["worst_segments"] = sorted(segments, key=lambda s: -s["rmse"])[:8]
    return diagnostics


class HoldoutEvaluator:
    def __init__(self, task, n_splits: int | None = None, seed: int = SEED,
                 seconds_left: Callable[[], float] | None = None):
        self.task = task
        self.X = task.train[task.feature_cols]
        y = task.train[task.target_col]
        self.y = y.astype("float64") if task.task_type == "regression" else y.astype("string")
        self.task_type, self.metric, self.needs_proba = task.task_type, task.eval_metric, task.needs_proba
        if self.metric == "rmsle" and np.any(self.y.to_numpy() < 0):
            raise ValueError("RMSLE requires nonnegative actual targets")
        self.cat_cols, self.num_cols = task.cat_cols, task.num_cols
        self.seconds_left = seconds_left or (lambda: float("inf"))
        self.classes = np.array(sorted(self.y.unique().tolist()), dtype=object) if self.task_type != "regression" else None
        self.n_classes = len(self.classes) if self.classes is not None else 1
        n = len(self.X)
        if n < 2:
            raise ValueError("Need at least two labeled rows for validation")
        # Three folds leave compute for diverse models; CV_FOLDS=5 increases precision.
        requested = n_splits if n_splits is not None else int(os.environ.get("CV_FOLDS", "3"))
        k = max(2, min(int(requested), n))
        idx = np.arange(n)
        mode = os.environ.get("VALIDATION_MODE", "auto").lower()
        allowed_modes = {"auto", "random", "group", "time", "temporal"}
        if mode not in allowed_modes:
            raise ValueError(f"Unknown VALIDATION_MODE={mode!r}; choose auto, random, group, or temporal")
        self.validation = {"strategy": "random", "folds": k, "seed": seed}
        temporal = _temporal_candidate(self.X, task.test[task.feature_cols]) if mode in ("auto", "time", "temporal") else None
        if mode in ("time", "temporal") and temporal is None:
            raise ValueError(
                f"VALIDATION_MODE={mode!r} requires a recognizable time column with every test period "
                "strictly later than all training periods; no such future-period column was found"
            )
        if temporal:
            _, _, column, periods = temporal
            values = sorted(periods.unique())
            if len(values) > max(12, k * 4):
                # Daily timestamps and continuous time columns need useful-sized
                # validation windows rather than three single-day/single-row folds.
                windows = [list(window) for window in np.array_split(np.asarray(values, dtype=object), k + 1)][1:]
            else:
                windows = [[value] for value in values[-min(k, len(values) - 1):]]
            self.folds = [(np.flatnonzero((periods < window[0]).to_numpy()),
                           np.flatnonzero(periods.isin(window).to_numpy())) for window in windows]
            self.validation = {"strategy": "expanding_time", "column": column,
                               "folds": len(self.folds), "validation_periods": [
                                   str(window[0]) if len(window) == 1 else f"{window[0]} .. {window[-1]}"
                                   for window in windows],
                               "reason": "All test periods are strictly later than training periods"}
        else:
            hashes = pd.util.hash_pandas_object(self.X, index=False).to_numpy()
            repeated = float(pd.Series(hashes).duplicated(keep=False).mean())
            groups = np.unique(hashes).size
            grouped = mode == "group" or (mode == "auto" and repeated >= 0.02 and groups >= 2)
            if grouped and groups >= 2:
                k = min(k, groups)
                if self.task_type == "multiclass":
                    self.folds = list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(idx, self.y, hashes))
                else:
                    # Greedy randomized assignment balances exact-duplicate group sizes.
                    from sklearn.model_selection import GroupKFold
                    self.folds = list(GroupKFold(k).split(idx, groups=hashes))
                self.validation = {"strategy": "grouped_duplicates", "folds": k, "seed": seed,
                                   "duplicate_row_fraction": repeated, "groups": int(groups)}
            elif self.task_type == "multiclass" and self.y.value_counts().min() >= 2:
                k = min(k, int(self.y.value_counts().min()))
                self.folds = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(idx, self.y))
                self.validation.update(strategy="stratified", folds=k)
            else:
                self.folds = list(KFold(k, shuffle=True, random_state=seed).split(idx))
                self.validation["folds"] = k
        self.oof_mask = np.zeros(n, dtype=bool)
        for _, valid in self.folds:
            self.oof_mask[valid] = True
        log.info("Validation: %s", self.validation)

    def _check_deadline(self):
        if self.seconds_left() <= 0:
            raise TimeoutError("Experiment deadline reached")

    def _backend(self, model_config: dict) -> str:
        backend = model_config.get("backend", "catboost")
        if backend not in _BACKENDS:
            raise ValueError(f"Unknown backend: {backend}")
        if backend == "catboost" and not _HAS_CATBOOST:
            log.warning("CatBoost unavailable, using fallback: %s", globals().get("_CATBOOST_ERROR", "unknown import error"))
            backend = "lgbm" if _HAS_LGBM else "histgb"
        if backend == "lgbm" and not _HAS_LGBM:
            log.warning("LightGBM unavailable, using histgb: %s", globals().get("_LGBM_ERROR", "unknown import error"))
            backend = "histgb"
        return backend

    def _build(self, backend: str, model_config: dict):
        if backend == "catboost":
            return _build_catboost(self.task_type, self.n_classes, model_config)
        if backend == "lgbm":
            return _build_lgbm(self.task_type, self.n_classes, model_config)
        return _build_histgb(self.task_type, model_config)

    @staticmethod
    def _model_frames(fp, Xtr, Xva, Xte, backend):
        frames = [Xtr.copy(), Xva.copy() if Xva is not None else None, Xte.copy()]
        native = [Xtr.columns.get_loc(c) for c in fp.native_columns]
        if backend == "lgbm":
            for c in fp.native_columns:
                cats = sorted(Xtr[c].unique())
                for frame in frames:
                    if frame is not None:
                        frame[c] = pd.Categorical(frame[c], categories=cats)
        # Raw CSV feature names can contain JSON-special characters rejected by LGBM.
        names = [f"f{i}" for i in range(Xtr.shape[1])]
        for frame in frames:
            if frame is not None:
                frame.columns = names
        return (*frames, native)

    def _fit(self, model, Xtr, ytr, Xva, yva, backend, native, early_stopping=True):
        self._check_deadline()
        if backend == "catboost":
            evaluator = self
            class Deadline:
                expired = False
                def after_iteration(self, info):
                    self.expired = evaluator.seconds_left() <= 0
                    return not self.expired
            timer = Deadline()
            kwargs = {"cat_features": native, "callbacks": [timer]}
            if early_stopping and Xva is not None:
                kwargs.update(eval_set=(Xva, yva), early_stopping_rounds=60, use_best_model=True)
            model.fit(Xtr, ytr, **kwargs)
            if timer.expired:
                raise TimeoutError("CatBoost reached experiment deadline")
        elif backend == "lgbm":
            def deadline_callback(env):
                self._check_deadline()
            deadline_callback.order = 5
            callbacks = [deadline_callback, lgb.log_evaluation(0)]
            kwargs = {"callbacks": callbacks}
            if early_stopping and Xva is not None:
                kwargs["eval_set"] = [(Xva, yva)]
                callbacks.append(lgb.early_stopping(60, verbose=False))
            model.fit(Xtr, ytr, **kwargs)
        else:
            from threadpoolctl import threadpool_limits
            maximum = model.max_iter
            safe_validation = len(ytr) >= 100 and (self.task_type == "regression" or pd.Series(ytr).value_counts().min() >= 2)
            model.set_params(early_stopping=bool(early_stopping and safe_validation))
            # sklearn has no fit callback; warm-start in bounded blocks.
            with threadpool_limits(limits=cpu_threads()):
                for upto in range(min(50, maximum), maximum + 50, 50):
                    self._check_deadline()
                    target = min(upto, maximum)
                    model.set_params(max_iter=target)
                    model.fit(Xtr, ytr)
                    if model.n_iter_ < target or target == maximum:
                        break
        self._check_deadline()
        return model

    def _predict(self, model, X, log_target):
        if self.task_type == "regression":
            pred = np.asarray(model.predict(X), dtype=float)
            if log_target:
                pred = np.expm1(np.clip(pred, -700, 700))
            return _regression_predictions(pred, self.metric)
        values = np.asarray(model.predict_proba(X))
        proba = np.zeros((len(X), self.n_classes))
        pos = {str(c): i for i, c in enumerate(self.classes)}
        for j, c in enumerate(model.classes_):
            proba[:, pos[str(c)]] = values[:, j]
        return _probabilities(proba)

    def _weighted_model(self, backend, config, y):
        model = self._build(backend, config)
        if self.task_type != "regression" and config.get("class_weight_power") is not None:
            weights = _training_class_weights(y, config["class_weight_power"])
            if backend == "histgb" and weights is not None:
                # sklearn 1.5 applies HistGB class weights after label encoding.
                weights = {index: weights[label] for index, label in enumerate(sorted(weights))}
            model.set_params(**{"class_weights" if backend == "catboost" else "class_weight": weights})
        return model

    @staticmethod
    def _iterations(model, backend, cfg):
        if backend == "catboost":
            return max(1, int(model.tree_count_))
        if backend == "lgbm":
            return max(1, int(model.best_iteration_ or cfg.get("n_estimators", 900)))
        return max(1, int(model.n_iter_))

    def evaluate(self, feat_config: dict, model_config: dict) -> EvalResult:
        started = time.monotonic()
        self._check_deadline()
        backend = self._backend(model_config)
        if model_config.get("objective") == "tweedie":
            if self.task_type != "regression":
                raise ValueError("Tweedie objective applies only to regression")
            if model_config.get("backend", "catboost") != "lgbm" or backend != "lgbm":
                raise ValueError("Tweedie objective requires the available LightGBM backend; fallback is not supported")
            if model_config.get("target_transform", "none") != "none":
                raise ValueError("Tweedie objective requires target_transform='none'")
            target = self.y.to_numpy(dtype=float)
            if not np.isfinite(target).all() or np.any(target < 0) or not np.any(target > 0):
                raise ValueError("Tweedie objective requires finite, nonnegative targets with at least one positive value")
            # Record the effective likelihood coefficient without changing the caller's hypothesis.
            model_config = {**copy.deepcopy(model_config), "tweedie_variance_power": _bounded_coefficient(
                model_config.get("tweedie_variance_power", 1.7), "tweedie_variance_power", 1.01, 1.99)}
        if self.task_type == "regression" and any(key in model_config for key in ("class_weight_power", "decision_prior_beta")):
            raise ValueError("Class coefficients apply only to classification")
        power = model_config.get("class_weight_power")
        if power is not None:
            _bounded_coefficient(power, "class_weight_power", 0, 1)
        beta = _bounded_coefficient(model_config.get("decision_prior_beta", 0.0), "decision_prior_beta", -0.5, 0.5)
        features = copy.deepcopy(feat_config)
        if backend == "histgb" and features.get("cat_encoding", "native") == "native":
            features["cat_encoding"] = "ordinal"
        log_target = self.task_type == "regression" and model_config.get("target_transform") == "log1p" and self.y.min() >= 0
        y_fit = np.log1p(self.y) if log_target else self.y
        shape = (len(self.X),) if self.task_type == "regression" else (len(self.X), self.n_classes)
        oof = np.full(shape, np.nan)
        test_preds, fold_scores, iterations, durations = [], [], [], []
        importance = {}
        class_priors = []
        refit_pred, refit_prior = None, None
        X_test = self.task.test[self.task.feature_cols]
        for fold_number, (tr_idx, va_idx) in enumerate(self.folds, 1):
            self._check_deadline()
            fold_started = time.monotonic()
            log.info("Fold %d/%d starting: backend=%s train=%d valid=%d threads=%d",
                     fold_number, len(self.folds), backend, len(tr_idx), len(va_idx), cpu_threads())
            ytr, yva = y_fit.iloc[tr_idx], y_fit.iloc[va_idx]
            fp = FeaturePipeline(self.cat_cols, self.num_cols, features, self.task_type)
            Xtr = fp.fit_transform(self.X.iloc[tr_idx], ytr)
            Xva, Xte = fp.transform(self.X.iloc[va_idx]), fp.transform(X_test)
            feature_names = list(Xtr.columns)
            Xtr, Xva, Xte, native = self._model_frames(fp, Xtr, Xva, Xte, backend)
            constant = ytr.nunique() == 1
            if constant:
                if self.task_type == "regression":
                    value = float(np.expm1(ytr.iloc[0]) if log_target else ytr.iloc[0])
                    pred, test_pred = np.full(len(va_idx), value), np.full(len(Xte), value)
                else:
                    row = np.zeros(self.n_classes)
                    row[list(self.classes).index(str(ytr.iloc[0]))] = 1.0
                    pred, test_pred = np.tile(row, (len(va_idx), 1)), np.tile(row, (len(Xte), 1))
                iterations.append(1)
            else:
                model = self._fit(self._weighted_model(backend, model_config, ytr), Xtr, ytr, Xva, yva, backend, native)
                pred, test_pred = self._predict(model, Xva, log_target), self._predict(model, Xte, log_target)
                iterations.append(self._iterations(model, backend, model_config))
                values = getattr(model, "feature_importances_", None)
                if values is not None:
                    scale = float(np.sum(values)) or 1.0
                    for c, v in zip(feature_names, values):
                        importance[c] = importance.get(c, 0.0) + float(v) / scale / len(self.folds)
            if self.task_type != "regression":
                prior = _training_prior(ytr, self.classes)
                class_priors.append(prior)
                if beta:
                    pred, test_pred = _prior_predictions(pred, prior, beta), _prior_predictions(test_pred, prior, beta)
            oof[va_idx] = pred
            test_preds.append(test_pred)
            fold_scores.append(score_higher_better(self.y.iloc[va_idx].to_numpy(), pred, self.metric, self.classes))
            durations.append(time.monotonic() - fold_started)
            metric_value = -fold_scores[-1] if self.metric in _LOWER_IS_BETTER else fold_scores[-1]
            log.info("Fold %d/%d complete: %s=%.6f best_iterations=%d seconds=%.1f remaining=%.0f",
                     fold_number, len(self.folds), self.metric, metric_value, iterations[-1],
                     durations[-1], self.seconds_left())
        raw_test = np.mean(test_preds, axis=0)
        refitted = False
        # Temporal folds omit the latest labeled period from some training sets.
        # Refit on all labels when the measured budget can afford one more fit.
        estimated_refit = max(durations) * len(self.X) / min(len(tr) for tr, _ in self.folds)
        if os.environ.get("FULL_REFIT", "1") != "0" and self.seconds_left() > estimated_refit * 1.3:
            try:
                log.info("Full refit starting: backend=%s rows=%d iterations=%d estimated_seconds=%.1f",
                         backend, len(self.X), int(np.median(iterations)), estimated_refit)
                refit_started = time.monotonic()
                fp = FeaturePipeline(self.cat_cols, self.num_cols, features, self.task_type)
                Xtr, Xte = fp.fit_transform(self.X, y_fit), fp.transform(X_test)
                Xtr, _, Xte, native = self._model_frames(fp, Xtr, None, Xte, backend)
                cfg = {**model_config, "n_estimators": int(np.median(iterations))}
                if y_fit.nunique() > 1:
                    model = self._fit(self._weighted_model(backend, cfg, y_fit), Xtr, y_fit, None, None, backend, native, early_stopping=False)
                    full_pred = self._predict(model, Xte, log_target)
                    if self.task_type != "regression":
                        refit_prior = _training_prior(y_fit, self.classes)
                        if beta:
                            full_pred = _prior_predictions(full_pred, refit_prior, beta)
                        refit_pred = full_pred
                    # Future prediction uses the freshest full-data fit. On random CV,
                    # average it with fold bagging for lower prediction variance.
                    raw_test = full_pred if self.validation["strategy"] == "expanding_time" else 0.5 * (raw_test + full_pred)
                    refitted = True
                    log.info("Full refit complete in %.1fs", time.monotonic() - refit_started)
            except TimeoutError:
                log.info("Full refit exceeded remaining budget; retain cached fold predictions")
            except Exception:
                log.exception("Optional full refit failed; retain cached fold predictions")
        mask = self.oof_mask.copy()
        y_true = self.y.to_numpy(dtype=float if self.task_type == "regression" else object)
        score = score_higher_better(y_true[mask], oof[mask], self.metric, self.classes)
        name, value = report_metric(y_true[mask], oof[mask], self.metric, self.classes)
        diagnostics = _diagnostics(self.task, y_true, oof, mask, self.classes, self.validation, importance)
        diagnostics.update(backend=backend, full_refit=refitted, best_iterations=iterations,
                           cpu_threads=cpu_threads())
        cache = (self.task_type != "regression"
                 and sum(pred.nbytes for pred in test_preds) + (refit_pred.nbytes if refit_pred is not None else 0)
                 <= _MAX_PRIOR_CACHE_BYTES)
        if self.task_type != "regression":
            diagnostics.update(class_weight_power=power, decision_prior_beta=beta,
                               coefficient_statistics="training rows of each fold only", prior_cache_available=cache)
        return EvalResult(score=score, metric_name=name, metric_value=value,
                          predict_test=_cached_predictor(self.task, raw_test, self.classes),
                          fold_scores=fold_scores, seconds=time.monotonic() - started,
                          oof_predictions=oof, test_predictions=raw_test, oof_mask=mask,
                          classes=self.classes, diagnostics=diagnostics, feature_config=copy.deepcopy(features),
                          model_config={**copy.deepcopy(model_config), "backend": backend},
                          fold_indices=[v.copy() for _, v in self.folds],
                          y_true=y_true, task=self.task,
                          fold_test_predictions=test_preds if cache else [],
                          training_class_priors=class_priors if cache else [],
                          refit_test_predictions=refit_pred if cache else None,
                          refit_class_prior=refit_prior if cache else None)

    def blend(self, first: EvalResult, second: EvalResult, weight: float = 0.5) -> EvalResult:
        return blend_evaluations(first, second, weight)

    def apply_decision_prior(self, result: EvalResult, beta: float) -> EvalResult:
        """Rescore a single classifier's cached predictions; never fit on OOF labels."""
        beta = _bounded_coefficient(beta, "decision_prior_beta", -0.5, 0.5)
        if (result.task is not self.task or self.task_type == "regression" or result.model_config.get("backend") == "blend"
                or result.oof_predictions is None or result.oof_mask is None or result.y_true is None
                or not np.array_equal(result.classes, self.classes) or not np.array_equal(result.oof_mask, self.oof_mask)
                or len(result.fold_indices) != len(self.folds)
                or any(not np.array_equal(valid, expected) for valid, (_, expected) in zip(result.fold_indices, self.folds))
                or len(result.fold_test_predictions) != len(self.folds)
                or len(result.training_class_priors) != len(self.folds)):
            raise ValueError("Decision prior requires a cached single classifier from the same evaluator task")
        old_beta = _bounded_coefficient(result.model_config.get("decision_prior_beta", 0.0), "decision_prior_beta", -0.5, 0.5)
        oof = result.oof_predictions.copy()
        predictions = []
        for valid, prior, test in zip(result.fold_indices, result.training_class_priors, result.fold_test_predictions):
            oof[valid] = _prior_predictions(oof[valid], prior, beta - old_beta)
            predictions.append(_prior_predictions(test, prior, beta - old_beta))
        raw_test = np.mean(predictions, axis=0)
        full = None
        if result.refit_test_predictions is not None:
            full = _prior_predictions(result.refit_test_predictions, result.refit_class_prior, beta - old_beta)
            raw_test = full if self.validation["strategy"] == "expanding_time" else 0.5 * (raw_test + full)
        mask, y, classes = result.oof_mask, result.y_true, result.classes
        name, value = report_metric(y[mask], oof[mask], self.metric, classes)
        diagnostics = _diagnostics(self.task, y, oof, mask, classes, self.validation)
        diagnostics.update(backend=result.model_config["backend"], full_refit=result.diagnostics.get("full_refit", False),
                           best_iterations=result.diagnostics.get("best_iterations", []), decision_prior_beta=beta,
                           class_weight_power=result.model_config.get("class_weight_power"),
                           coefficient_statistics="training rows of each fold only", prior_cache_available=True,
                           selection_note="Fixed prior powers selected on the same CV; not independent validation")
        return replace(result, score=score_higher_better(y[mask], oof[mask], name, classes), metric_name=name,
                       metric_value=value, predict_test=_cached_predictor(self.task, raw_test, classes),
                       fold_scores=[score_higher_better(y[idx], oof[idx], name, classes) for idx in result.fold_indices],
                       oof_predictions=oof, test_predictions=raw_test, diagnostics=diagnostics,
                       model_config={**copy.deepcopy(result.model_config), "decision_prior_beta": beta},
                       fold_test_predictions=predictions, refit_test_predictions=full, seconds=0.0)


def blend_evaluations(first: EvalResult, second: EvalResult, weight: float = 0.5) -> EvalResult:
    """Blend cached raw predictions and measure the blend on the same OOF rows."""
    if not 0 <= weight <= 1:
        raise ValueError("Blend weight must be in [0, 1]")
    if first.task is None or first.task is not second.task or first.metric_name != second.metric_name:
        raise ValueError("Only results from the same task can be blended")
    if any(v is None for v in (first.oof_predictions, second.oof_predictions,
                                first.test_predictions, second.test_predictions, first.oof_mask, second.oof_mask)):
        raise ValueError("Blend requires cached OOF and test predictions")
    if not np.array_equal(first.oof_mask, second.oof_mask) or len(first.fold_indices) != len(second.fold_indices):
        raise ValueError("Blend requires the same validation folds")
    if any(not np.array_equal(a, b) for a, b in zip(first.fold_indices, second.fold_indices)):
        raise ValueError("Blend requires identical validation row indices")
    if first.classes is not None and not np.array_equal(first.classes, second.classes):
        raise ValueError("Blend requires identical class order")
    if (first.oof_predictions.shape != second.oof_predictions.shape
            or first.test_predictions.shape != second.test_predictions.shape):
        raise ValueError("Blend requires matching prediction shapes")
    oof = weight * first.oof_predictions + (1 - weight) * second.oof_predictions
    test = weight * first.test_predictions + (1 - weight) * second.test_predictions
    if first.task.task_type == "regression":
        oof = _regression_predictions(oof, first.metric_name)
        test = _regression_predictions(test, first.metric_name)
    mask, y, classes = first.oof_mask, first.y_true, first.classes
    name, value = report_metric(y[mask], oof[mask], first.metric_name, classes)
    score = score_higher_better(y[mask], oof[mask], name, classes)
    folds = [score_higher_better(y[idx], oof[idx], name, classes) for idx in first.fold_indices]
    diagnostics = _diagnostics(first.task, y, oof, mask, classes, first.diagnostics.get("validation", {}))
    diagnostics["backend"] = "blend"
    diagnostics["components"] = [{"metric_value": ev.metric_value,
                                   "backend": ev.model_config.get("backend", "unknown")}
                                  for ev in (first, second)]
    components = [{"features": copy.deepcopy(ev.feature_config), "model": copy.deepcopy(ev.model_config)}
                  for ev in (first, second)]
    config = {"backend": "blend", "weight": weight, "components": components}
    return EvalResult(score, name, value, _cached_predictor(first.task, test, classes), folds,
                      oof_predictions=oof, test_predictions=test, oof_mask=mask.copy(), classes=classes,
                      diagnostics=diagnostics, model_config=config, fold_indices=first.fold_indices,
                      y_true=y, task=first.task)


def default_configs(task_type: str, metric: str = "") -> tuple[dict, dict]:
    from .features import DEFAULT_FEATURE_CONFIG
    return copy.deepcopy(DEFAULT_FEATURE_CONFIG), _default_model_config(task_type, metric)


def train_autogluon(task, time_limit: int) -> np.ndarray | None:
    """Optional compatibility helper; never replaces validated OOF model selection."""
    try:
        from autogluon.tabular import TabularPredictor
        metric = {"rmse": "root_mean_squared_error", "mse": "mean_squared_error", "mae": "mean_absolute_error",
                  "r2": "r2", "macro_f1": "f1_macro", "weighted_f1": "f1_weighted", "f1": "f1",
                  "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
                  "micro_f1": "f1_micro", "average_precision": "average_precision",
                  "roc_auc": "roc_auc", "logloss": "log_loss"}.get(task.eval_metric)
        if metric is None:
            return None
        problem = "regression" if task.task_type == "regression" else ("binary" if task.train[task.target_col].nunique() == 2 else "multiclass")
        predictor = TabularPredictor(label=task.target_col, problem_type=problem, eval_metric=metric).fit(
            task.train[task.feature_cols + [task.target_col]], time_limit=time_limit,
            presets="medium_quality", num_cpus=cpu_threads(), verbosity=1)
        if task.needs_proba:
            proba = predictor.predict_proba(task.test[task.feature_cols])
            classes = sorted(task.train[task.target_col].astype(str).unique())
            proba.columns = proba.columns.astype(str)
            return proba.reindex(columns=classes).to_numpy()
        return predictor.predict(task.test[task.feature_cols]).to_numpy()
    except Exception:
        log.exception("Optional AutoGluon helper failed")
        return None
