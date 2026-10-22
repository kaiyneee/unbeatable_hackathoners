"""Fold-local preprocessing, native categories and cross-fitted target encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

DEFAULT_FEATURE_CONFIG: dict = {
    "numeric_impute": "median",
    "missing_indicators": True,
    "cat_encoding": "native",       # native | ordinal | target | count | onehot
    "rare_threshold": 0.0,
    "log_skew": False,
    "clip_quantile": 0.0,
    "onehot_max_card": 15,
    "target_smoothing": 20.0,
    "target_hierarchy": False,     # combo TE shrinks through source-column prefixes
    "generated_features": [],
    "categorical_combinations": [],
}


def _numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


class FeaturePipeline:
    """Fit statistics only on training rows; never use validation/test targets.

    Target encoding needs an additional inner split: training rows must not contain
    their own label in their encoded feature. The stored mapping still uses all
    training rows when transforming independent validation/test rows.
    """

    def __init__(self, cat_cols: list[str], num_cols: list[str], config: dict, task_type: str):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols)
        self.cfg = {**DEFAULT_FEATURE_CONFIG, **(config or {})}
        self.task_type = task_type
        self.state: dict = {}
        self.native_columns: list[str] = []
        self.combinations: list[tuple[str, list[str]]] = []
        combinations = self.cfg.get("categorical_combinations", [])
        available = set(cat_cols) | set(num_cols)
        if not isinstance(combinations, list) or len(combinations) > 4:
            raise ValueError("categorical_combinations must contain at most four groups")
        for i, columns in enumerate(combinations):
            if (not isinstance(columns, list) or not 2 <= len(columns) <= 6
                    or any(not isinstance(c, str) for c in columns)
                    or len(set(columns)) != len(columns) or not set(columns) <= available):
                raise ValueError("Each categorical combination needs 2..6 distinct original feature columns")
            name = f"__combo_{i}__"
            while name in available:
                name += "_"
            self.combinations.append((name, list(columns)))
            self.cat_cols.append(name)
        hierarchy = self.cfg["target_hierarchy"]
        if type(hierarchy) is not bool:
            raise ValueError("target_hierarchy must be a boolean")
        if hierarchy and (self.cfg["cat_encoding"] != "target" or not self.combinations):
            raise ValueError("target_hierarchy requires target encoding and categorical combinations")
        self.hierarchy_levels = list(dict.fromkeys(tuple(columns[:depth])
                                                  for _, columns in self.combinations
                                                  for depth in range(1, len(columns) + 1))) if hierarchy else []
        self.hierarchy_levels.sort(key=lambda group: (len(group), group))

    def _augment(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.combinations:
            return X
        result = X.copy()
        for name, columns in self.combinations:
            parts = []
            for column in columns:
                if column in self.num_cols:
                    series = _numeric(X[column]).map(lambda v: format(v, ".12g") if pd.notna(v) else "__missing__")
                else:
                    series = X[column].astype("string").fillna("__missing__")
                # Length prefixes avoid collisions when source strings contain '|'.
                series = series.astype("string")
                parts.append(series.str.len().astype(str) + ":" + series)
            combined = parts[0]
            for part in parts[1:]:
                combined = combined + "|" + part
            result[name] = combined.astype(str)
        return result

    def _category(self, X: pd.DataFrame, column: str) -> pd.Series:
        s = X[column].astype("string").fillna("__missing__")
        rare = self.state.get("rare", {}).get(column, set())
        return s.where(~s.isin(rare), "__rare__") if rare else s

    def _hierarchy_keys(self, X: pd.DataFrame) -> dict:
        """Use the same collision-safe source representation as combinations."""
        parts = {}
        for column in dict.fromkeys(c for group in self.hierarchy_levels for c in group):
            if column in self.num_cols:
                values = _numeric(X[column]).map(lambda v: format(v, ".12g") if pd.notna(v) else "__missing__")
            else:
                values = X[column].astype("string").fillna("__missing__")
            values = values.astype("string")
            parts[column] = values.str.len().astype(str) + ":" + values
        keys = {}
        for group in self.hierarchy_levels:
            key = parts[group[0]]
            for column in group[1:]:
                key = key + "|" + parts[column]
            keys[group] = key
        return keys

    def _hierarchy_table(self, keys: dict, target: np.ndarray) -> dict:
        """Train-only EB estimates: each child shrinks to its trained parent."""
        prior = target.mean(axis=0)
        mappings = {}
        columns = list(range(target.shape[1]))
        for group in self.hierarchy_levels:
            frame = pd.DataFrame(target, columns=columns)
            frame["category"] = keys[group].to_numpy()
            if len(group) > 1:
                frame["parent"] = keys[group[:-1]].to_numpy()
            grouped = frame.groupby("category", sort=False, observed=True)
            sums, counts = grouped[columns].sum(), grouped.size()
            parent_keys = grouped["parent"].first() if len(group) > 1 else None
            table = {}
            for j in columns:
                parent_prior = parent_keys.map(mappings[group[:-1]][j]) if parent_keys is not None else prior[j]
                values = (sums[j] + 2.0 * parent_prior) / (counts + 2.0)
                table[j] = values.to_dict()
            mappings[group] = table
        return {"prior": prior, "mappings": mappings}

    def _hierarchy_values(self, keys: dict, table: dict, index: pd.Index) -> dict:
        out = {}
        for name, columns in self.combinations:
            for j, prior in enumerate(table["prior"]):
                values = np.full(len(index), prior, dtype=float)
                for depth in range(1, len(columns) + 1):
                    group = tuple(columns[:depth])
                    mapped = keys[group].map(table["mappings"][group][j]).to_numpy(dtype=float, na_value=np.nan)
                    known = np.isfinite(mapped)
                    values[known] = mapped[known]
                output_name = name if len(table["prior"]) == 1 else f"{name}__te{j}"
                out[output_name] = pd.Series(values.astype("float32"), index=index)
        return out

    @staticmethod
    def _target_table(s: pd.Series, target: np.ndarray, smoothing: float):
        prior = target.mean(axis=0)
        frame = pd.DataFrame(target, columns=range(target.shape[1]))
        frame["category"] = s.to_numpy()
        grouped = frame.groupby("category", observed=True)
        sums = grouped[list(range(target.shape[1]))].sum()
        counts = grouped.size()
        table = (sums + smoothing * prior).div(counts + smoothing, axis=0)
        return {j: table[j].to_dict() for j in range(target.shape[1])}, prior

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeaturePipeline":
        X = self._augment(X)
        cfg = self.cfg
        self.state = {"num_fill": {}, "clip": {}, "log": {}, "rare": {}, "enc": {}}
        self.native_columns = []
        st = self.state
        for c in self.num_cols:
            col = _numeric(X[c])
            if cfg["numeric_impute"] == "mean":
                fill = col.mean()
            elif cfg["numeric_impute"] == "zero":
                fill = 0.0
            else:
                fill = col.median() if col.notna().any() else 0.0
            st["num_fill"][c] = float(fill) if pd.notna(fill) and np.isfinite(fill) else 0.0
            q = float(cfg["clip_quantile"])
            if 0 < q < 0.5 and col.notna().any():
                st["clip"][c] = (col.quantile(q), col.quantile(1 - q))
            if cfg["log_skew"] and col.notna().any() and col.min() >= 0:
                if abs(col.skew()) > 1.0:
                    st["log"][c] = True

        target = self._target_matrix(y) if cfg["cat_encoding"] == "target" else None
        st["target_prior"] = target.mean(axis=0) if target is not None else None
        for c in self.cat_cols:
            s = X[c].astype("string").fillna("__missing__")
            if cfg["rare_threshold"] > 0:
                frequencies = s.value_counts(normalize=True)
                st["rare"][c] = set(frequencies[frequencies < cfg["rare_threshold"]].index)
                s = self._category(X, c)
            method = cfg["cat_encoding"]
            if method == "onehot" and s.nunique() > cfg["onehot_max_card"]:
                method = "ordinal"
            if method == "target":
                mapping, _ = self._target_table(s, target, float(cfg["target_smoothing"]))
                st["enc"][c] = ("target", mapping)
            elif method == "count":
                st["enc"][c] = ("count", s.value_counts().to_dict())
            elif method == "onehot":
                st["enc"][c] = ("onehot", sorted(s.unique().tolist()))
            elif method == "native":
                st["enc"][c] = ("native", None)
                self.native_columns.append(c)
            else:
                st["enc"][c] = ("ordinal", {v: i for i, v in enumerate(sorted(s.unique().tolist()))})
        if cfg["target_hierarchy"]:
            st["hierarchy"] = self._hierarchy_table(self._hierarchy_keys(X), target)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._augment(X)
        out = {}
        st, cfg = self.state, self.cfg
        for c in self.num_cols:
            col = _numeric(X[c])
            if cfg["missing_indicators"]:
                out[f"{c}__isna"] = col.isna().astype("int8")
            col = col.fillna(st["num_fill"][c])
            if c in st["clip"]:
                col = col.clip(*st["clip"][c])
            if st["log"].get(c):
                col = np.log1p(col.clip(lower=0))
            bound = np.finfo(np.float32).max
            out[c] = col.clip(-bound, bound).astype("float32")
        for c in self.cat_cols:
            s = self._category(X, c)
            kind, table = st["enc"][c]
            if cfg["missing_indicators"]:
                out[f"{c}__isna"] = X[c].isna().astype("int8")
            if kind == "target":
                for j, mapping in table.items():
                    name = c if len(table) == 1 else f"{c}__te{j}"
                    out[name] = s.map(mapping).astype("float32").fillna(st["target_prior"][j])
            elif kind == "native":
                out[c] = s.astype(str)
            elif kind == "count":
                out[c] = s.map(table).fillna(0).astype("float32")
            elif kind == "onehot":
                for j, value in enumerate(table):
                    out[f"{c}__oh{j}"] = (s == value).astype("int8")
            else:
                out[c] = s.map(table).fillna(-1).astype("float32")
        if cfg["target_hierarchy"]:
            out.update(self._hierarchy_values(self._hierarchy_keys(X), st["hierarchy"], X.index))
        result = pd.DataFrame(out, index=X.index)
        if cfg.get("generated_features"):
            from .expressions import apply_program
            numeric = X[self.num_cols].apply(_numeric)
            extra = apply_program(numeric, cfg["generated_features"])
            bound = np.finfo(np.float32).max
            for c in extra.columns:
                if c in result.columns:
                    raise ValueError(f"Generated feature shadows existing column: {c}")
                result[c] = _numeric(extra[c]).fillna(0).clip(-bound, bound).astype("float32")
        if result.shape[1] == 0:
            result["__constant__"] = np.zeros(len(X), dtype="float32")
        return result

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        self.fit(X, y)
        result = self.transform(X)
        if self.cfg["cat_encoding"] != "target" or not self.cat_cols:
            return result
        target = self._target_matrix(y)
        X = self._augment(X)
        if len(X) < 2:
            for c in self.cat_cols:
                for j in range(target.shape[1]):
                    result[c if target.shape[1] == 1 else f"{c}__te{j}"] = 0.0
            return result
        splitter = KFold(n_splits=min(5, len(X)), shuffle=True, random_state=42)
        hierarchy_keys = self._hierarchy_keys(X) if self.cfg["target_hierarchy"] else None
        for fit_idx, held_idx in splitter.split(X):
            for c in self.cat_cols:
                s = self._category(X, c)
                table, prior = self._target_table(s.iloc[fit_idx], target[fit_idx],
                                                 float(self.cfg["target_smoothing"]))
                for j, mapping in table.items():
                    name = c if len(table) == 1 else f"{c}__te{j}"
                    values = s.iloc[held_idx].map(mapping).fillna(prior[j]).to_numpy("float32")
                    result.iloc[held_idx, result.columns.get_loc(name)] = values
            if hierarchy_keys is not None:
                fit_keys = {group: values.iloc[fit_idx] for group, values in hierarchy_keys.items()}
                held_keys = {group: values.iloc[held_idx] for group, values in hierarchy_keys.items()}
                table = self._hierarchy_table(fit_keys, target[fit_idx])
                values = self._hierarchy_values(held_keys, table, X.index[held_idx])
                for name, column in values.items():
                    result.iloc[held_idx, result.columns.get_loc(name)] = column.to_numpy("float32")
        return result

    def _target_matrix(self, y: pd.Series) -> np.ndarray:
        if self.task_type == "regression":
            values = _numeric(y)
            fill = values.median() if values.notna().any() else 0.0
            return values.fillna(fill).to_numpy("float64")[:, None]
        labels = y.astype("string")
        classes = sorted(labels.unique().tolist())
        matrix = np.column_stack([(labels == c).to_numpy(dtype="float64") for c in classes])
        return matrix[:, 1:] if matrix.shape[1] == 2 else matrix
