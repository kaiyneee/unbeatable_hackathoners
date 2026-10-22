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


def _hierarchy_fixture():
    X = pd.DataFrame({"kind": ["A", "A", "B", "B", "C"] * 6,
                      "region": ["x", "y", "x", "z", "y", "x"] * 5,
                      "size": np.tile([1., 2., 3.], 10)}, index=np.arange(30) * 7 + 101)
    y = pd.Series(np.arange(30, dtype=float) * 3 + 1, index=X.index)
    cfg = {"cat_encoding": "target", "target_smoothing": .1, "target_hierarchy": True,
           "categorical_combinations": [["kind", "region"], ["kind", "region", "size"]]}
    return X, y, cfg


def test_hierarchy_own_target_cannot_change_any_encoded_channel_for_any_row():
    X, y, cfg = _hierarchy_fixture()
    first = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X, y)
    for row in range(len(X)):
        changed = y.copy()
        changed.iloc[row] += 1_000_000
        altered = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X, changed)
        np.testing.assert_array_equal(altered.iloc[row].to_numpy(), first.iloc[row].to_numpy())


def test_hierarchy_excludes_entire_inner_held_fold_at_all_parent_levels():
    from sklearn.model_selection import KFold
    X, y, cfg = _hierarchy_fixture()
    _, held = next(KFold(n_splits=5, shuffle=True, random_state=42).split(X))
    first = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X, y)
    changed = y.copy()
    changed.iloc[held] = np.arange(len(held)) * 10_000_000
    altered = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X, changed)
    np.testing.assert_array_equal(altered.iloc[held].to_numpy(), first.iloc[held].to_numpy())


def test_hierarchy_unseen_children_use_trained_parent_then_global_prior():
    X = pd.DataFrame({"kind": ["A", "A", "B", "B"], "region": ["x", "y", "x", "y"], "size": [1., 2., 1., 2.]})
    cfg = {"cat_encoding": "target", "target_hierarchy": True,
           "categorical_combinations": [["kind", "region", "size"]]}
    fp = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit(X, pd.Series([10., 20., 100., 200.]))
    held = pd.DataFrame({"kind": ["A", "A", "NEW"], "region": ["NEW", "x", "NEW"], "size": [99., 99., 99.]}, index=[800, 44, -9])
    prior = 82.5
    parent_a = (10. + 20. + 2 * prior) / 4
    parent_ax = (10. + 2 * parent_a) / 3
    expected = pd.Series([parent_a, parent_ax, prior], index=held.index, dtype="float32", name="__combo_0__")
    first = fp.transform(held)["__combo_0__"]
    pd.testing.assert_series_equal(first, expected)
    # Transforming a new batch cannot add its rows to any target statistic.
    fp.transform(pd.concat([held] * 3))
    pd.testing.assert_series_equal(fp.transform(held)["__combo_0__"], expected)


def test_hierarchy_keeps_ordinary_columns_and_row_index_unchanged():
    X, y, cfg = _hierarchy_fixture()
    plain = FeaturePipeline(["kind", "region"], ["size"], {**cfg, "target_hierarchy": False}, "regression").fit_transform(X, y)
    actual = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X, y)
    ordinary_columns = [c for c in actual if not c.startswith("__combo_")]
    pd.testing.assert_frame_equal(actual[ordinary_columns], plain[ordinary_columns])
    assert actual.columns.equals(plain.columns)
    assert actual.index.equals(X.index)


def test_hierarchy_single_training_row_does_not_reveal_its_target():
    X, y, cfg = _hierarchy_fixture()
    first = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X.iloc[:1], y.iloc[:1])
    second = FeaturePipeline(["kind", "region"], ["size"], cfg, "regression").fit_transform(X.iloc[:1], y.iloc[:1] + 1000)
    pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("flag", [None, False])
def test_disabled_hierarchy_is_byte_equal_to_frozen_legacy_frames(flag):
    X = pd.DataFrame({"kind": ["a", "b", None, "a", "b", "c"], "size": [1., np.nan, 3., 1., 5., 6.]},
                     index=[9, 3, 50, 12, -2, 100])
    y = pd.Series([1., 2., 3., 4., 5., 6.], index=X.index)
    cfg = {"cat_encoding": "target", "target_smoothing": 2., "missing_indicators": False,
           "numeric_impute": "zero", "categorical_combinations": [["kind", "size"]]}
    if flag is not None:
        cfg["target_hierarchy"] = flag
    fp = FeaturePipeline(["kind"], ["size"], cfg, "regression")
    # Recorded before target_hierarchy was introduced; float32 rounding is exact.
    training = np.array([[1., 4.333333492279053, 4.333333492279053], [0., 4.666666507720947, 4.5],
                         [3., 3.5999999046325684, 3.5999999046325684], [1., 2.5999999046325684, 2.5999999046325684],
                         [5., 2.799999952316284, 3.200000047683716], [6., 3., 3.]], dtype="float32")
    transformed = np.array([[1., 3., 3.], [0., 3.5, 3.], [3., 3.3333332538604736, 3.3333332538604736],
                            [1., 3., 3.], [5., 3.5, 4.], [6., 4.333333492279053, 4.333333492279053]], dtype="float32")
    expected_train = pd.DataFrame(training, index=X.index, columns=["size", "kind", "__combo_0__"])
    expected_transform = pd.DataFrame(transformed, index=X.index, columns=expected_train.columns)
    actual_train = fp.fit_transform(X, y)
    actual_transform = fp.transform(X)
    pd.testing.assert_frame_equal(actual_train, expected_train, check_exact=True)
    pd.testing.assert_frame_equal(actual_transform, expected_transform, check_exact=True)
    assert actual_train.to_numpy().tobytes() == training.tobytes()
    assert actual_transform.to_numpy().tobytes() == transformed.tobytes()


@pytest.mark.parametrize("bad", [1, 0, "true", [], None])
def test_hierarchy_flag_requires_an_actual_boolean(bad):
    with pytest.raises(ValueError, match="target_hierarchy"):
        FeaturePipeline(["kind"], ["size"], {"target_hierarchy": bad}, "regression")


@pytest.mark.parametrize("cfg", [{"cat_encoding": "native", "categorical_combinations": [["kind", "size"]]},
                                 {"cat_encoding": "target", "categorical_combinations": []}])
def test_enabled_hierarchy_requires_target_encoding_and_groups(cfg):
    with pytest.raises(ValueError, match="target_hierarchy"):
        FeaturePipeline(["kind"], ["size"], {**cfg, "target_hierarchy": True}, "regression")


def test_hierarchy_multiclass_channels_remain_aligned_and_exclude_own_label():
    X, _, cfg = _hierarchy_fixture()
    y = pd.Series(["a", "b", "c"] * 10, index=X.index)
    first = FeaturePipeline(["kind", "region"], ["size"], cfg, "multiclass").fit_transform(X, y)
    changed = y.copy()
    changed.iloc[0] = "b"
    second = FeaturePipeline(["kind", "region"], ["size"], cfg, "multiclass").fit_transform(X, changed)
    np.testing.assert_array_equal(first.iloc[0].to_numpy(), second.iloc[0].to_numpy())
    assert first.columns.equals(second.columns)
    assert np.isfinite(first.to_numpy()).all()
    channels = first.filter(like="__combo_0__").filter(like="__te")
    assert channels.shape[1] == 3
    np.testing.assert_allclose(channels.sum(axis=1), 1., atol=1e-6)
