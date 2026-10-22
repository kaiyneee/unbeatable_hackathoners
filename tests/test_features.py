import numpy as np
import pandas as pd
import pytest

from pipeline.features import FeaturePipeline


def test_target_encoding_training_row_does_not_use_its_own_target():
    X = pd.DataFrame({"category": [f"id-{i}" for i in range(30)]})
    y = pd.Series(np.arange(30, dtype=float))
    config = {"cat_encoding": "target", "target_smoothing": 0, "missing_indicators": False}
    first = FeaturePipeline(["category"], [], config, "regression").fit_transform(X, y)
    altered = y.copy()
    altered.iloc[0] += 1_000_000
    second = FeaturePipeline(["category"], [], config, "regression").fit_transform(X, altered)
    assert first.loc[0, "category"] == second.loc[0, "category"]
    assert not np.allclose(first["category"], y)


def test_unseen_target_encoding_uses_training_prior():
    X = pd.DataFrame({"category": ["a", "b", "b"]})
    fp = FeaturePipeline(["category"], [], {"cat_encoding": "target"}, "regression")
    fp.fit(X, pd.Series([10.0, 20.0, 30.0]))
    assert fp.transform(pd.DataFrame({"category": ["new"]}))["category"].iloc[0] == 20.0


def test_all_missing_and_infinite_numeric_values_become_finite():
    X = pd.DataFrame({"empty": [np.nan] * 4, "infinite": [np.inf, -np.inf, np.nan, 1e100]})
    fp = FeaturePipeline([], list(X), {}, "regression")
    result = fp.fit_transform(X, pd.Series([1, 2, 3, 4]))
    assert np.isfinite(result.to_numpy()).all()
    assert result["empty"].eq(0).all()
    assert result["infinite__isna"].tolist() == [1, 1, 1, 0]


def test_imputation_is_fitted_only_on_training_data():
    fp = FeaturePipeline([], ["x"], {}, "regression")
    fp.fit(pd.DataFrame({"x": [1.0, 3.0]}), pd.Series([0, 1]))
    assert fp.transform(pd.DataFrame({"x": [np.nan, 1e10]}))["x"].iloc[0] == 2.0


def test_native_categories_preserve_unseen_strings_and_missing_values():
    fp = FeaturePipeline(["cat"], [], {"cat_encoding": "native"}, "multiclass")
    fp.fit(pd.DataFrame({"cat": ["a", None]}), pd.Series(["yes", "no"]))
    result = fp.transform(pd.DataFrame({"cat": ["new", None]}))
    assert result["cat"].tolist() == ["new", "__missing__"]
    assert fp.native_columns == ["cat"]


def test_multiclass_target_encoding_has_fixed_columns():
    X = pd.DataFrame({"cat": ["a", "b", "c"] * 5})
    y = pd.Series(["major"] * 13 + ["rare", "other"])
    fp = FeaturePipeline(["cat"], [], {"cat_encoding": "target"}, "multiclass")
    encoded = fp.fit_transform(X, y)
    assert encoded.filter(like="__te").shape == (15, 3)
    assert np.isfinite(encoded.to_numpy()).all()


def test_generated_features_receive_numeric_inputs_and_remain_finite():
    X = pd.DataFrame({"x": [1.0, np.inf, 3.0], "cat": ["a", "b", "c"]})
    config = {"generated_features": [{"name": "feat_square", "expression": 'col("x") * col("x")'}]}
    fp = FeaturePipeline(["cat"], ["x"], config, "regression")
    result = fp.fit_transform(X, pd.Series([1, 2, 3]))
    assert result["feat_square"].tolist() == [1.0, 0.0, 9.0]


def test_categorical_combination_is_stable_for_native_and_numeric_types():
    X = pd.DataFrame({"city": ["a|b", "a", None], "area": [42, 42, 50]})
    config = {"categorical_combinations": [["city", "area"]]}
    fp = FeaturePipeline(["city"], ["area"], config, "regression")
    train = fp.fit_transform(X, pd.Series([1, 2, 3]))
    test = X.copy()
    test["area"] = test["area"].astype(float)
    transformed = fp.transform(test)
    assert train["__combo_0__"].tolist() == transformed["__combo_0__"].tolist()
    assert train["__combo_0__"].nunique() == 3
    assert "__combo_0__" in fp.native_columns


def test_categorical_combination_target_encoding_is_cross_fitted():
    X = pd.DataFrame({"city": ["a"] * 30, "area": np.arange(30)})
    config = {"categorical_combinations": [["city", "area"]], "cat_encoding": "target"}
    y = pd.Series(np.arange(30, dtype=float))
    first = FeaturePipeline(["city"], ["area"], config, "regression").fit_transform(X, y)
    y.iloc[0] += 10_000
    second = FeaturePipeline(["city"], ["area"], config, "regression").fit_transform(X, y)
    assert first.loc[0, "__combo_0__"] == second.loc[0, "__combo_0__"]


def test_categorical_combination_cannot_use_target_or_id():
    with pytest.raises(ValueError):
        FeaturePipeline(["city"], ["area"], {"categorical_combinations": [["city", "target"]]}, "regression")
