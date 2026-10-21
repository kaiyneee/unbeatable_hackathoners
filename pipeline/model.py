"""Обучение, валидация и метрики.

Здесь живёт «честная проверка», о которой кейс отдельно предупреждает: агент
оценивает гипотезы на отложенной выборке, и именно по ней мы решаем, принять
изменение или откатить. Метрику считаем так же, как её будут считать на платформе
(RMSE для регрессии, Macro F1 для многоклассовой), чтобы наш холдаут не расходился
с реальным скором.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import train_test_split

from .features import FeaturePipeline

log = logging.getLogger("pipeline.model")

try:
    import lightgbm as lgb
    _HAS_LGBM = True
except Exception:  # на платформе lightgbm есть, но код не должен падать без него
    _HAS_LGBM = False


def report_metric(y_true, y_pred, task_type: str) -> tuple[str, float]:
    """Человеческая метрика: как её напишут в лидерборде."""
    if task_type == "regression":
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        return "rmse", rmse
    f1 = float(f1_score(y_true, y_pred, average="macro"))
    return "macro_f1", f1


def score_higher_better(y_true, y_pred, task_type: str) -> float:
    """Единая шкала для агента: всегда «больше — лучше».

    Для регрессии RMSE чем меньше, тем лучше, поэтому берём со знаком минус —
    так один и тот же код сравнения гипотез работает для обеих задач.
    """
    name, value = report_metric(y_true, y_pred, task_type)
    return -value if name == "rmse" else value


@dataclass
class EvalResult:
    score: float                              # по шкале «больше — лучше»
    metric_name: str
    metric_value: float                       # человеческое значение (RMSE или F1)
    predict_test: Callable[[pd.DataFrame], np.ndarray]  # дообучить на всём train и предсказать test


def _default_model_config(task_type: str) -> dict:
    return {
        "backend": "lgbm",       # lgbm | histgb
        "n_estimators": 600,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "min_child_samples": 20,
        "reg_lambda": 1.0,
    }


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
        n_jobs=-1,
        verbosity=-1,
    )
    if task_type == "regression":
        return lgb.LGBMRegressor(objective="regression", **params)
    objective = "multiclass" if n_classes > 2 else "binary"
    return lgb.LGBMClassifier(objective=objective, **params)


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
    )
    if task_type == "regression":
        return HistGradientBoostingRegressor(**common)
    return HistGradientBoostingClassifier(**common)


def _fit_model(model, Xtr, ytr, Xva, yva, task_type: str, backend: str):
    """Обучение с ранней остановкой, где бэкенд её поддерживает."""
    if backend == "lgbm" and _HAS_LGBM:
        model.fit(
            Xtr, ytr,
            eval_set=[(Xva, yva)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
    else:
        model.fit(Xtr, ytr)
    return model


class HoldoutEvaluator:
    """Один фиксированный раскол train → (обучение, валидация).

    Держим раскол постоянным на всю задачу: тогда сравнение гипотез честное —
    меняется только конфиг, а выборка под ногами не плывёт.
    """

    def __init__(self, task, test_size: float = 0.2, seed: int = 42):
        self.task = task
        self.X = task.train[task.feature_cols]
        y = task.train[task.target_col]
        self.y = y.astype("float64") if task.task_type == "regression" else y.astype("string")
        self.task_type = task.task_type
        self.cat_cols = task.cat_cols
        self.num_cols = task.num_cols

        stratify = self.y if task.task_type == "multiclass" else None
        idx = np.arange(len(self.X))
        self.tr_idx, self.va_idx = train_test_split(
            idx, test_size=test_size, random_state=seed, stratify=stratify
        )
        self.n_classes = int(self.y.nunique()) if task.task_type == "multiclass" else 1

    def evaluate(self, feat_config: dict, model_config: dict) -> EvalResult:
        Xtr_raw = self.X.iloc[self.tr_idx]
        Xva_raw = self.X.iloc[self.va_idx]
        ytr = self.y.iloc[self.tr_idx]
        yva = self.y.iloc[self.va_idx]

        fp = FeaturePipeline(self.cat_cols, self.num_cols, feat_config, self.task_type)
        Xtr = fp.fit_transform(Xtr_raw, ytr)
        Xva = fp.transform(Xva_raw)
        # Выравниваем колонки на случай, если one-hot дал разный набор на train/valid.
        Xva = Xva.reindex(columns=Xtr.columns, fill_value=0)

        backend = model_config.get("backend", "lgbm")
        use_lgbm = backend == "lgbm" and _HAS_LGBM
        model = _build_lgbm(self.task_type, self.n_classes, model_config) if use_lgbm \
            else _build_histgb(self.task_type, model_config)
        _fit_model(model, Xtr, ytr, Xva, yva, self.task_type, backend if use_lgbm else "histgb")

        pred_va = model.predict(Xva)
        score = score_higher_better(yva, pred_va, self.task_type)
        name, value = report_metric(yva, pred_va, self.task_type)

        # Замыкание: если гипотезу принимаем, этим дообучаемся на всём train и бьём по test.
        def predict_test(test_df: pd.DataFrame) -> np.ndarray:
            fp_full = FeaturePipeline(self.cat_cols, self.num_cols, feat_config, self.task_type)
            Xfull = fp_full.fit_transform(self.X, self.y)
            Xtest = fp_full.transform(test_df[self.task.feature_cols])
            Xtest = Xtest.reindex(columns=Xfull.columns, fill_value=0)

            m = _build_lgbm(self.task_type, self.n_classes, model_config) if use_lgbm \
                else _build_histgb(self.task_type, model_config)
            # Небольшой внутренний валид для ранней остановки при дообучении на всём train.
            strat = self.y if self.task_type == "multiclass" else None
            Xa, Xb, ya, yb = train_test_split(Xfull, self.y, test_size=0.1,
                                              random_state=0, stratify=strat)
            _fit_model(m, Xa, ya, Xb, yb, self.task_type, backend if use_lgbm else "histgb")
            return m.predict(Xtest)

        return EvalResult(score=score, metric_name=name, metric_value=value,
                          predict_test=predict_test)


def default_configs(task_type: str) -> tuple[dict, dict]:
    """Стартовая точка цикла: безопасный конфиг фичей и модели."""
    from .features import DEFAULT_FEATURE_CONFIG
    return dict(DEFAULT_FEATURE_CONFIG), _default_model_config(task_type)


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

    eval_metric = "root_mean_squared_error" if task.task_type == "regression" else "f1_macro"
    problem = "regression" if task.task_type == "regression" else "multiclass"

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
