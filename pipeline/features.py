"""Примитивы препроцессинга и генерации признаков.

Все они включаются/выключаются через простой словарь-конфиг. Именно этот конфиг
и перебирает агент в цикле AutoResearch: меняет один-два флага, мы пересчитываем
холдаут и смотрим, стало ли лучше.

Важно: всё учится только на обучающей части фолда (fit на train, transform на valid/test),
иначе получим утечку таргета и красивый, но лживый результат на валидации.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Конфиг по умолчанию — разумная безопасная база, с которой стартует ядро.
DEFAULT_FEATURE_CONFIG: dict = {
    "numeric_impute": "median",     # median | mean | zero
    "missing_indicators": True,     # добавить флаги "здесь был пропуск"
    "cat_encoding": "ordinal",      # ordinal | target | count | onehot
    "rare_threshold": 0.0,          # доля, ниже которой категории схлопываются в "__rare__"
    "log_skew": False,              # log1p для сильно скошенных положительных признаков
    "clip_quantile": 0.0,           # обрезка выбросов по квантилю (0 = выключено)
    "onehot_max_card": 15,          # до скольки уникальных значений разрешаем one-hot
}


class FeaturePipeline:
    """Обучается на train-части и одинаково применяется к valid и test."""

    def __init__(self, cat_cols: list[str], num_cols: list[str], config: dict, task_type: str):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.cfg = {**DEFAULT_FEATURE_CONFIG, **(config or {})}
        self.task_type = task_type
        self.state: dict = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeaturePipeline":
        cfg = self.cfg
        st = self.state

        # --- числовые: статистики для импутации, клиппинга, лог-преобразования ---
        st["num_fill"] = {}
        st["clip"] = {}
        st["log"] = {}
        for c in self.num_cols:
            col = pd.to_numeric(X[c], errors="coerce")
            if cfg["numeric_impute"] == "mean":
                st["num_fill"][c] = col.mean()
            elif cfg["numeric_impute"] == "zero":
                st["num_fill"][c] = 0.0
            else:
                st["num_fill"][c] = col.median()

            if cfg["clip_quantile"] and 0 < cfg["clip_quantile"] < 0.5:
                q = cfg["clip_quantile"]
                st["clip"][c] = (col.quantile(q), col.quantile(1 - q))

            # лог применяем только к неотрицательным и заметно скошенным признакам
            if cfg["log_skew"] and col.min(skipna=True) is not None and col.min(skipna=True) >= 0:
                if abs(col.skew()) > 1.0:
                    st["log"][c] = True

        # --- категориальные: редкие категории, способ кодирования ---
        st["rare"] = {}
        st["enc"] = {}
        st["encoding"] = cfg["cat_encoding"]

        y_num = self._target_as_number(y) if cfg["cat_encoding"] == "target" else None
        global_mean = float(np.mean(y_num)) if y_num is not None else 0.0
        st["target_global_mean"] = global_mean

        for c in self.cat_cols:
            s = X[c].astype("string").fillna("__nan__")

            if cfg["rare_threshold"] > 0:
                freq = s.value_counts(normalize=True)
                rare = set(freq[freq < cfg["rare_threshold"]].index)
                st["rare"][c] = rare
                s = s.where(~s.isin(rare), "__rare__")

            card = s.nunique()
            method = cfg["cat_encoding"]
            if method == "onehot" and card > cfg["onehot_max_card"]:
                method = "ordinal"  # слишком много колонок — откатываемся на порядковое

            if method == "target" and y_num is not None:
                means = pd.DataFrame({"c": s.values, "y": y_num}).groupby("c")["y"].mean()
                st["enc"][c] = ("target", means.to_dict())
            elif method == "count":
                st["enc"][c] = ("count", s.value_counts().to_dict())
            elif method == "onehot":
                st["enc"][c] = ("onehot", sorted(s.unique().tolist()))
            else:
                cats = sorted(s.unique().tolist())
                st["enc"][c] = ("ordinal", {v: i for i, v in enumerate(cats)})

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cfg = self.cfg
        st = self.state
        out = {}

        for c in self.num_cols:
            col = pd.to_numeric(X[c], errors="coerce")
            if cfg["missing_indicators"]:
                out[f"{c}__isna"] = col.isna().astype("int8")
            col = col.fillna(st["num_fill"][c])
            if c in st["clip"]:
                lo, hi = st["clip"][c]
                col = col.clip(lo, hi)
            if st["log"].get(c):
                col = np.log1p(col.clip(lower=0))
            out[c] = col.astype("float32")

        for c in self.cat_cols:
            s = X[c].astype("string").fillna("__nan__")
            if c in st["rare"] and st["rare"][c]:
                s = s.where(~s.isin(st["rare"][c]), "__rare__")
            kind, table = st["enc"][c]
            if cfg["missing_indicators"]:
                out[f"{c}__isna"] = X[c].isna().astype("int8")

            if kind == "target":
                mapped = s.map(table).astype("float32")
                out[c] = mapped.fillna(st["target_global_mean"]).astype("float32")
            elif kind == "count":
                out[c] = s.map(table).fillna(0).astype("float32")
            elif kind == "onehot":
                for v in table:
                    out[f"{c}__{v}"] = (s == v).astype("int8")
            else:  # ordinal
                out[c] = s.map(table).fillna(-1).astype("float32")

        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    @staticmethod
    def _target_as_number(y: pd.Series) -> np.ndarray:
        """Для target-кодирования нужен числовой таргет. В классификации берём коды классов."""
        if pd.api.types.is_numeric_dtype(y):
            return y.to_numpy(dtype="float64")
        return pd.Categorical(y).codes.astype("float64")
