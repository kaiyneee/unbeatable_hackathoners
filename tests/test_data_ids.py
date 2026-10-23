import csv

import pandas as pd
import pytest

from pipeline.data import discover, write_submission, write_trivial_submission


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_id_task(directory, test_ids, *, train_ids=("10", "11", "12"), sample_ids=None,
                 id_name="id", classification=False):
    directory.mkdir(parents=True, exist_ok=True)
    train = [{id_name: value, "x": i + .5, "category": "NA" if i == 0 else "known",
              "target": ("alpha" if i % 2 == 0 else "beta") if classification else i + 1.25}
             for i, value in enumerate(train_ids)]
    test = [{id_name: value, "x": i + .5, "category": "known"} for i, value in enumerate(test_ids)]
    sample_ids = list(reversed(test_ids)) if sample_ids is None else sample_ids
    sample = [{id_name: value, "target": "alpha" if classification else 0.0} for value in sample_ids]
    write_table(directory / "train.csv", [id_name, "x", "category", "target"], train)
    write_table(directory / "test.csv", [id_name, "x", "category"], test)
    write_table(directory / "sample_submission.csv", [id_name, "target"], sample)
    (directory / "task.md").write_text("Основная метрика: " + ("Macro F1" if classification else "RMSE"),
                                        encoding="utf-8")
    return directory / "task.md"


def output_ids(path, name="id"):
    with path.open(encoding="utf-8", newline="") as stream:
        return [row[name] for row in csv.DictReader(stream)]


@pytest.mark.parametrize("identifiers", [
    ["01", "1"],
    ["009", "007"],
    ["NA", "null", "NaN", "N/A"],
    ["18446744073709551617", "18446744073709551619"],
    ["9223372036854775807", "9223372036854775808"],
    ["9007199254740993.0", "9007199254740992.0"],
    ["1e3", "1000"],
    ["1.00", "1.0"],
    ["-0.0", "0.0"],
    ["record,one", 'record "two"', "record\nthree"],
])
def test_literal_ids_survive_discovery_and_csv_round_trip(tmp_path, identifiers):
    task = discover(make_id_task(tmp_path, identifiers))
    write_trivial_submission(task)
    assert output_ids(task.output_path) == identifiers
    assert task.test[task.id_col].astype(str).tolist() == identifiers
    assert set(task.sample_submission[task.id_col].astype(str)) == set(identifiers)


def test_recovery_changes_all_id_columns_but_no_feature_or_target_types(tmp_path):
    path = make_id_task(tmp_path, ["01", "1"])
    original_train = pd.read_csv(tmp_path / "train.csv")
    original_test = pd.read_csv(tmp_path / "test.csv")
    task = discover(path)
    for frame in (task.train, task.test, task.sample_submission):
        assert isinstance(frame.id.dtype, pd.StringDtype)
    assert task.train.id.tolist() == ["10", "11", "12"]
    pd.testing.assert_frame_equal(task.train.drop(columns="id"), original_train.drop(columns="id"))
    pd.testing.assert_frame_equal(task.test.drop(columns="id"), original_test.drop(columns="id"))
    assert pd.isna(task.train.category.iloc[0])  # Default NA handling remains for features.


def test_plain_numeric_ids_keep_previous_numeric_types_and_output(tmp_path):
    task = discover(make_id_task(tmp_path, ["9", "7"]))
    for frame in (task.train, task.test, task.sample_submission):
        assert pd.api.types.is_integer_dtype(frame.id)
    write_submission([2., 3.], task)
    assert pd.read_csv(task.output_path).id.tolist() == [9, 7]
    assert output_ids(task.output_path) == ["9", "7"]


def test_literal_missing_marker_in_train_also_restores_numeric_test_ids(tmp_path):
    task = discover(make_id_task(tmp_path, ["9", "7"], train_ids=["NA", "null", "10"]))
    assert task.train.id.tolist() == ["NA", "null", "10"]
    assert task.test.id.tolist() == ["9", "7"]
    write_trivial_submission(task)
    assert output_ids(task.output_path) == ["9", "7"]


@pytest.mark.parametrize("table", ["test.csv", "sample_submission.csv"])
@pytest.mark.parametrize("blank", ["", " ", "\t"])
def test_empty_or_whitespace_only_ids_are_rejected(tmp_path, table, blank):
    path = make_id_task(tmp_path, ["9", "7"])
    frame = pd.read_csv(tmp_path / table, dtype=str, keep_default_na=False)
    frame.loc[0, "id"] = blank
    frame.to_csv(tmp_path / table, index=False)
    with pytest.raises(ValueError, match="Пустые идентификаторы"):
        discover(path)


@pytest.mark.parametrize("blank", ["", " ", "\t"])
@pytest.mark.parametrize("missing_target", [False, True])
def test_unused_training_id_can_be_blank(tmp_path, blank, missing_target):
    path = make_id_task(tmp_path, ["9", "7"])
    frame = pd.read_csv(tmp_path / "train.csv", dtype=str, keep_default_na=False)
    frame.loc[0, "id"] = blank
    if missing_target:
        frame.loc[0, "target"] = ""
    frame.to_csv(tmp_path / "train.csv", index=False)
    task = discover(path)
    assert len(task.train) == (2 if missing_target else 3)
    write_trivial_submission(task)
    assert output_ids(task.output_path) == ["9", "7"]


def test_real_duplicate_literal_ids_still_rejected(tmp_path):
    path = make_id_task(tmp_path, ["01", "01"])
    with pytest.raises(ValueError, match="уникальными"):
        discover(path)


def test_literal_id_mismatch_is_not_hidden_by_numeric_inference(tmp_path):
    path = make_id_task(tmp_path, ["01", "2"], sample_ids=["1", "2"])
    with pytest.raises(ValueError, match="не совпадают"):
        discover(path)


def test_classification_output_and_custom_id_name_preserve_literal_values(tmp_path):
    task = discover(make_id_task(tmp_path, ["001", "1"], id_name="record_key", classification=True))
    write_submission(["alpha", "beta"], task)
    assert output_ids(task.output_path, "record_key") == ["001", "1"]
    assert pd.read_csv(task.output_path).target.tolist() == ["alpha", "beta"]


def test_training_data_without_identifier_is_supported(tmp_path):
    path = make_id_task(tmp_path, ["001", "1"])
    train = pd.read_csv(tmp_path / "train.csv").drop(columns="id")
    train.to_csv(tmp_path / "train.csv", index=False)
    task = discover(path)
    assert "id" not in task.train
    write_trivial_submission(task)
    assert output_ids(task.output_path) == ["001", "1"]
