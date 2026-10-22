"""Обучение, валидация и метрики.

Здесь живёт «честная проверка», о которой кейс отдельно предупреждает: агент
оценивает гипотезы на отложенных данных, и именно по ним мы решаем, принять
изменение или откатить. Метрику считаем ту же, что назвала задача (RMSE, Macro F1,
ROC-AUC, ...), чтобы наша валидация не расходилась с реальным скором.

Валидация — K фиксированных фолдов, а не один холдаут: на одном разбиении 80/20
разница между конфигами часто тонет в шуме, и агент начинает принимать случайные
колебания за улучшения (то есть подгоняться под валидацию).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.model_selection import KFold, StratifiedKFold

from .data import positive_class
from .features import FeaturePipeline

log = logging.getLogger("pipeline.model")

try:
    import lightgbm as lgb
    _HAS_LGBM = True
except Exception:  # на платформе lightgbm есть, но код не должен падать без него
    _HAS_LGBM = False

_BACKENDS = ("lgbm", "histgb")
SEED = 42


# Метрики «меньше — лучше». Остальные — «больше — лучше».
_LOWER_IS_BETTER = {"rmse", "rmsle", "mse", "mae", "mape", "logloss"}


def report_metric(y_true, pred, metric: str, classes=None) -> tuple[str, float]:
    """Человеческая метрика: как её напишут в лидерборде.

    Для классификации pred — матрица вероятностей (колонки = classes); метки получаем
    как argmax. Для регрессии pred — значения.
    """
    if metric in ("rmse", "mse", "mae", "mape", "r2", "rmsle"):
        y = np.asarray(y_true, dtype="float64")
        p = np.asarray(pred, dtype="float64")
        if metric == "rmse":
            value = np.sqrt(skm.mean_squared_error(y, p))
        elif metric == "mse":
            value = skm.mean_squared_error(y, p)
        elif metric == "mae":
            value = skm.mean_absolute_error(y, p)
        elif metric == "mape":
            value = skm.mean_absolute_percentage_error(y, p)
        elif metric == "r2":
            value = skm.r2_score(y, p)
        else:
            value = np.sqrt(skm.mean_squared_error(np.log1p(np.clip(y, 0, None)),
                                                   np.log1p(np.clip(p, 0, None))))
        return metric, float(value)

    proba = np.asarray(pred, dtype="float64")
    classes = np.asarray(classes, dtype=object)
    y = np.asarray(y_true, dtype=object)
    labels = classes[proba.argmax(axis=1)]
    if metric == "roc_auc":
        if len(classes) == 2:
            pos = positive_class(list(classes))
            j = list(classes).index(pos)
            value = skm.roc_auc_score(y == pos, proba[:, j])
        else:
            value = skm.roc_auc_score(y, proba, multi_class="ovr", labels=list(classes))
    elif metric == "logloss":
        value = skm.log_loss(y, np.clip(proba, 1e-15, 1), labels=list(classes))
    elif metric == "accuracy":
        value = skm.accuracy_score(y, labels)
    elif metric == "weighted_f1":
        value = skm.f1_score(y, labels, average="weighted")
    elif metric == "f1" and len(classes) == 2:
        value = skm.f1_score(y, labels, pos_label=positive_class(list(classes)), average="binary")
    else:  # macro_f1, а также «просто F1» для многоклассовой задачи
        value = skm.f1_score(y, labels, average="macro")
    return metric, float(value)


def score_higher_better(y_true, pred, metric: str, classes=None) -> float:
    """Единая шкала для агента: всегда «больше — лучше».

    Метрики «меньше — лучше» (RMSE, LogLoss, ...) берём со знаком минус —
    так один и тот же код сравнения гипотез работает для любых задач.
    """
    name, value = report_metric(y_true, pred, metric, classes)
    return -value if name in _LOWER_IS_BETTER else value


@dataclass
class EvalResult:
    score: float                              # по шкале «больше — лучше», на всех out-of-fold предсказаниях
    metric_name: str
    metric_value: float                       # человеческое значение (RMSE или F1)
    # предсказать test ансамблем фолдовых моделей: значения, метки или вероятности —
    # ровно то, что нужно писать в ответ (см. TaskData.needs_proba)
    predict_test: Callable[[pd.DataFrame], np.ndarray]
    fold_scores: list[float] = field(default_factory=list)  # скор на каждом фолде, та же шкала
    seconds: float = 0.0                      # сколько заняла оценка — нужно для планирования времени


def is_better(new: EvalResult, old: EvalResult, min_se: float = 1.0) -> bool:
    """Принять новый конфиг, только если он лучше не случайно.

    Фолды у всех конфигов одни и те же, поэтому сравниваем попарно: разница по каждому
    фолду, её среднее должно быть положительным и больше min_se стандартных ошибок.
    Так мелкие колебания на уровне шума не проходят.
    """
    diffs = np.asarray(new.fold_scores) - np.asarray(old.fold_scores)
    if len(diffs) == 0 or len(diffs) != len(old.fold_scores):
        return new.score > old.score
    mean = float(diffs.mean())
    if mean <= 0:
        return False
    if len(diffs) < 2:
        return True
    se = float(diffs.std(ddof=1) / np.sqrt(len(diffs)))
    return mean > min_se * se


def _default_model_config(task_type: str, metric: str = "") -> dict:
    cfg = {
        "backend": "lgbm",       # lgbm | histgb
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_samples": 20,
        "reg_lambda": 1.0,
    }
    if task_type == "multiclass":
        cfg["class_weight"] = None  # None | "balanced" — для Macro F1 балансировка часто помогает
    else:
        # Функция потерь под метрику: MAE оптимизируется l1, остальное — квадратичной.
        cfg["objective"] = "l1" if metric == "mae" else "regression"   # regression | l1 | huber
        # Для RMSLE учимся на log1p(y) — тогда квадратичная ошибка и есть RMSLE.
        cfg["target_transform"] = "log1p" if metric == "rmsle" else "none"  # none | log1p
    return cfg


def _build_lgbm(task_type: str, n_classes: int, cfg: dict):
    params = dict(
        n_estimators=cfg.get("n_estimators", 600),
        learning_rate=cfg.get("learning_rate", 0.05),
        num_leaves=cfg.get("num_leaves", 63),
        subsample=cfg.get("subsample", 0.9),
        subsample_freq=1,
        colsample_bytree=cfg.get("colsample_bytree", 0.9),
        min_child_samples=cfg.get("min_child_samples", 20),
        reg_lambda=cfg.get("reg_lambda", 1.0),
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )
    if task_type == "regression":
        objective = cfg.get("objective", "regression")
        if objective not in ("regression", "l1", "huber"):
            objective = "regression"
        return lgb.LGBMRegressor(objective=objective, **params)
    objective = "multiclass" if n_classes > 2 else "binary"
    return lgb.LGBMClassifier(objective=objective, class_weight=cfg.get("class_weight"), **params)


def _build_histgb(task_type: str, cfg: dict):
    # Фолбэк на случай, если lightgbm недоступен. Всегда есть в scikit-learn.
    from sklearn.ensemble import (HistGradientBoostingClassifier,
                                  HistGradientBoostingRegressor)
    common = dict(
        learning_rate=cfg.get("learning_rate", 0.05),
        max_iter=cfg.get("n_estimators", 600),
        max_leaf_nodes=cfg.get("num_leaves", 63),
        l2_regularization=cfg.get("reg_lambda", 1.0),
        early_stopping=True,
        random_state=SEED,  # без него внутренний валид случайный и скор плавает от запуска к запуску
    )
    if task_type == "regression":
        loss = "absolute_error" if cfg.get("objective") == "l1" else "squared_error"
        return HistGradientBoostingRegressor(loss=loss, **common)
    return HistGradientBoostingClassifier(class_weight=cfg.get("class_weight"), **common)


def _fit_model(model, Xtr, ytr, Xva, yva, backend: str):
    """Обучение с ранней остановкой, где бэкенд её поддерживает."""
    if backend == "lgbm":
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
    else:
        model.fit(Xtr, ytr)
    return model


class HoldoutEvaluator:
    """Фиксированные K фолдов на всю задачу.

    Держим разбиение постоянным: тогда сравнение гипотез честное — меняется только
    конфиг, а выборка под ногами не плывёт. Предсказание test — среднее по фолдовым
    моделям, поэтому после выбора конфига ничего не нужно дообучать.
    """

    def __init__(self, task, n_splits: int | None = None, seed: int = SEED):
        self.task = task
        self.X = task.train[task.feature_cols]
        y = task.train[task.target_col]
        self.y = y.astype("float64") if task.task_type == "regression" else y.astype("string")
        self.task_type = task.task_type
        self.metric = task.eval_metric
        self.needs_proba = task.needs_proba
        self.cat_cols = task.cat_cols
        self.num_cols = task.num_cols

        n_splits = n_splits or int(os.environ.get("CV_FOLDS", 5))
        idx = np.arange(len(self.X))
        if task.task_type == "multiclass":
            self.classes = np.array(sorted(self.y.unique().tolist()), dtype=object)
            self.n_classes = len(self.classes)
            # Стратификация невозможна, если в каком-то классе примеров меньше, чем фолдов.
            if self.y.value_counts().min() >= n_splits:
                splitter = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
                self.folds = list(splitter.split(idx, self.y))
            else:
                splitter = KFold(n_splits, shuffle=True, random_state=seed)
                self.folds = list(splitter.split(idx))
        else:
            self.classes = None
            self.n_classes = 1
            self.folds = list(KFold(n_splits, shuffle=True, random_state=seed).split(idx))

    def _backend(self, model_config: dict) -> str:
        backend = model_config.get("backend", "lgbm")
        if backend not in _BACKENDS:
            log.warning("Неизвестный бэкенд %r, использую lgbm", backend)
            backend = "lgbm"
        if backend == "lgbm" and not _HAS_LGBM:
            backend = "histgb"
        return backend

    def _build(self, backend: str, model_config: dict):
        if backend == "lgbm":
            return _build_lgbm(self.task_type, self.n_classes, model_config)
        return _build_histgb(self.task_type, model_config)

    def _predict(self, model, X: pd.DataFrame, log_target: bool) -> np.ndarray:
        """Регрессия — значения; классификация — вероятности, выровненные по self.classes."""
        if self.task_type == "regression":
            pred = model.predict(X)
            return np.expm1(pred) if log_target else pred
        # В редком случае фолдовая модель могла не увидеть какой-то класс.
        p = model.predict_proba(X)
        proba = np.zeros((len(X), self.n_classes))
        pos = {c: i for i, c in enumerate(self.classes)}
        for j, c in enumerate(model.classes_):
            proba[:, pos[c]] = p[:, j]
        return proba

    def evaluate(self, feat_config: dict, model_config: dict) -> EvalResult:
        started = time.monotonic()
        backend = self._backend(model_config)
        log_target = (self.task_type == "regression"
                      and model_config.get("target_transform") == "log1p" and self.y.min() >= 0)
        y_fit = np.log1p(self.y) if log_target else self.y

        if self.task_type == "regression":
            oof = np.zeros(len(self.X))
        else:
            oof = np.zeros((len(self.X), self.n_classes))
        fold_scores: list[float] = []
        fitted = []  # (пайплайн фичей, колонки, модель) по каждому фолду — для предсказания test

        for tr_idx, va_idx in self.folds:
            ytr, yva = y_fit.iloc[tr_idx], y_fit.iloc[va_idx]
            fp = FeaturePipeline(self.cat_cols, self.num_cols, feat_config, self.task_type)
            Xtr = fp.fit_transform(self.X.iloc[tr_idx], ytr)
            # Выравниваем колонки на случай, если one-hot дал разный набор на train/valid.
            Xva = fp.transform(self.X.iloc[va_idx]).reindex(columns=Xtr.columns, fill_value=0)

            model = _fit_model(self._build(backend, model_config), Xtr, ytr, Xva, yva, backend)
            pred = self._predict(model, Xva, log_target)
            oof[va_idx] = pred
            fold_scores.append(score_higher_better(self.y.iloc[va_idx].to_numpy(), pred,
                                                   self.metric, self.classes))
            fitted.append((fp, list(Xtr.columns), model))

        y_true = self.y.to_numpy() if self.task_type == "regression" else self.y.to_numpy(dtype=object)
        score = score_higher_better(y_true, oof, self.metric, self.classes)
        name, value = report_metric(y_true, oof, self.metric, self.classes)

        def predict_test(test_df: pd.DataFrame) -> np.ndarray:
            X_test = test_df[self.task.feature_cols]
            preds = [self._predict(m, fp.transform(X_test).reindex(columns=cols, fill_value=0), log_target)
                     for fp, cols, m in fitted]
            avg = np.mean(preds, axis=0)
            if self.task_type == "regression" or self.needs_proba:
                return avg
            return self.classes[avg.argmax(axis=1)]

        return EvalResult(score=score, metric_name=name, metric_value=value,
                          predict_test=predict_test, fold_scores=fold_scores,
                          seconds=time.monotonic() - started)


def default_configs(task_type: str, metric: str = "") -> tuple[dict, dict]:
    """Стартовая точка цикла: безопасный конфиг фичей и модели."""
    from .features import DEFAULT_FEATURE_CONFIG
    return dict(DEFAULT_FEATURE_CONFIG), _default_model_config(task_type, metric)


# --- Сильный путь ядра на AutoGluon (опционально, включается переменной окружения) ---

def train_autogluon(task, time_limit: int) -> np.ndarray | None:
    """Обучить AutoGluon и вернуть предсказания на test.

    AutoGluon сам делает препроцессинг и кросс-валидацию, поэтому даёт сильный
    базовый результат почти без ручной настройки. Возвращаем None, если он
    недоступен или не уложился, — тогда остаётся результат LightGBM-ядра.
    """
    try:
        from autogluon.tabular import TabularPredictor
    except Exception:
        log.info("AutoGluon недоступен, пропускаю сильный путь")
        return None

    ag_metrics = {"rmse": "root_mean_squared_error", "mse": "mean_squared_error",
                  "mae": "mean_absolute_error", "mape": "mean_absolute_percentage_error",
                  "r2": "r2", "rmsle": "root_mean_squared_error", "macro_f1": "f1_macro",
                  "weighted_f1": "f1_weighted", "f1": "f1", "accuracy": "accuracy",
                  "roc_auc": "roc_auc", "logloss": "log_loss"}
    eval_metric = ag_metrics.get(task.eval_metric, "root_mean_squared_error")
    n_classes = task.train[task.target_col].nunique()
    problem = "regression" if task.task_type == "regression" else ("binary" if n_classes == 2 else "multiclass")

    train_df = task.train[task.feature_cols + [task.target_col]]
    try:
        predictor = TabularPredictor(
            label=task.target_col, problem_type=problem, eval_metric=eval_metric,
        ).fit(train_df, time_limit=time_limit, presets="medium_quality", verbosity=1)
        preds = predictor.predict(task.test[task.feature_cols])
        log.info("AutoGluon обучен, лучшая модель на валидации: %s", predictor.model_best)
        return preds.to_numpy()
    except Exception as e:  # ядро на бустинге всё равно уже дало валидный сабмит
        log.warning("AutoGluon упал (%s), остаёмся на LightGBM-ядре", e)
        return None
