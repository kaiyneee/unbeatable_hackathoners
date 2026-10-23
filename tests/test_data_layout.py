from pathlib import Path

import pandas as pd
import pytest

from pipeline.data import discover, resolve_input_paths, write_trivial_submission


INPUTS = ("train.csv", "test.csv", "sample_submission.csv")


def dataset(directory, *, dictionary=True, offset=0):
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": [1, 2, 3], "x": [0, 1, 2], "target": [1.5 + offset, 2.5, 3.5]}).to_csv(
        directory / "train.csv", index=False)
    pd.DataFrame({"id": [9, 7], "x": [1, 2]}).to_csv(directory / "test.csv", index=False)
    pd.DataFrame({"id": [7, 9], "target": [0.0, 0.0]}).to_csv(
        directory / "sample_submission.csv", index=False)
    if dictionary:
        pd.DataFrame({"feature": ["x"], "description": [directory.name]}).to_csv(
            directory / "data_dictionary.csv", index=False)


def references(directory, *, style="code"):
    names = (*INPUTS, "data_dictionary.csv")
    paths = [f"{directory}/{name}" for name in names]
    if style == "link":
        return "\n".join(f"- [{name}](<{path}>)" for name, path in zip(names, paths))
    if style == "bare":
        return "\n".join(paths)
    return "\n".join(f"- `{path}`" for path in paths)


@pytest.mark.parametrize("style", ["code", "link", "bare"])
def test_nested_explicit_inputs_keep_output_beside_markdown(tmp_path, monkeypatch, style):
    monkeypatch.delenv("SUBMISSION_PATH", raising=False)
    nested = tmp_path / "regression" / "participants"
    dataset(nested)
    (tmp_path / "task.md").write_text("Метрика: RMSE\n" + references("regression/participants", style=style))

    task = discover(tmp_path / "task.md")
    assert len(task.train) == 3 and len(task.test) == 2
    assert task.task_dir == tmp_path
    assert task.output_path == tmp_path / "submission.csv"
    assert task.data_dictionary.description.tolist() == ["participants"]
    write_trivial_submission(task)
    assert pd.read_csv(tmp_path / "submission.csv").id.tolist() == [9, 7]
    assert not (nested / "submission.csv").exists()


@pytest.mark.parametrize("style", ["code", "link"])
def test_structured_markdown_path_preserves_spaces(tmp_path, style):
    dataset(tmp_path / "данные задачи")
    paths = resolve_input_paths(tmp_path, references("данные задачи", style=style))
    assert {path.parent for path in paths.values()} == {tmp_path / "данные задачи"}


def test_complete_flat_dataset_wins_over_stale_nested_links(tmp_path):
    dataset(tmp_path, offset=10)
    dataset(tmp_path / "nested", offset=100)
    (tmp_path / "task.md").write_text("Метрика: RMSE\n" + references("nested"))
    task = discover(tmp_path / "task.md")
    assert task.train.target.iloc[0] == 11.5
    assert task.data_dictionary.description.tolist() == [tmp_path.name]


def test_partial_flat_dataset_is_not_mixed_with_nested_layout(tmp_path):
    dataset(tmp_path / "nested", offset=100)
    pd.DataFrame({"id": [42], "x": [0], "target": [42]}).to_csv(tmp_path / "train.csv", index=False)
    paths = resolve_input_paths(tmp_path, references("nested"))
    assert all(path.parent == tmp_path / "nested" for path in paths.values())


def test_distinct_directories_are_not_combined(tmp_path):
    for name, directory in zip(INPUTS, ("a", "b", "c")):
        dataset(tmp_path / directory)
        for other in INPUTS:
            if other != name:
                (tmp_path / directory / other).unlink()
    markdown = "\n".join(f"`{directory}/{name}`" for name, directory in zip(INPUTS, ("a", "b", "c")))
    with pytest.raises(FileNotFoundError, match="одном каталоге"):
        resolve_input_paths(tmp_path, markdown)


def test_multiple_complete_referenced_datasets_are_ambiguous(tmp_path):
    dataset(tmp_path / "a")
    dataset(tmp_path / "b")
    with pytest.raises(ValueError, match="неоднозначен"):
        resolve_input_paths(tmp_path, references("a") + "\n" + references("b"))


@pytest.mark.parametrize("unsafe", [
    "../outside/train.csv", "a/../../outside/train.csv", "/tmp/train.csv",
    "https://example.invalid/train.csv", "//example.invalid/train.csv",
    "file:///tmp/train.csv", "C:/data/train.csv", r"C:\data\train.csv",
    "data/train.csv?download=1", "data/train.csv#fragment", "~/train.csv",
])
def test_unsafe_explicit_input_paths_are_rejected(tmp_path, unsafe):
    dataset(tmp_path / "safe")
    with pytest.raises(ValueError, match="относительные пути"):
        resolve_input_paths(tmp_path, references("safe") + f"\n`{unsafe}`")


@pytest.mark.parametrize("flat", [False, True])
def test_input_file_symlink_cannot_escape_task(tmp_path, flat):
    root = tmp_path / "task"
    selected = root if flat else root / "nested"
    dataset(selected)
    outside = tmp_path / "outside.csv"
    outside.write_bytes((selected / "train.csv").read_bytes())
    (selected / "train.csv").unlink()
    (selected / "train.csv").symlink_to(outside)
    with pytest.raises(ValueError, match="symlink"):
        resolve_input_paths(root, "" if flat else references("nested"))


def test_input_directory_symlink_cannot_escape_task(tmp_path):
    root = tmp_path / "task"
    root.mkdir()
    dataset(tmp_path / "outside")
    (root / "linked").symlink_to(tmp_path / "outside", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        resolve_input_paths(root, references("linked"))


def test_dictionary_comes_only_from_selected_layout(tmp_path):
    dataset(tmp_path / "nested", dictionary=False)
    pd.DataFrame({"feature": ["wrong"]}).to_csv(tmp_path / "data_dictionary.csv", index=False)
    (tmp_path / "task.md").write_text("Метрика: RMSE\n" + references("nested"))
    assert discover(tmp_path / "task.md").data_dictionary is None


def test_no_recursive_search_for_unmentioned_dataset(tmp_path):
    dataset(tmp_path / "unmentioned")
    with pytest.raises(FileNotFoundError, match="не указан полный набор"):
        resolve_input_paths(tmp_path, "train.csv, test.csv, sample_submission.csv")


def test_missing_nested_input_does_not_fall_back_to_other_directory(tmp_path):
    dataset(tmp_path / "nested")
    (tmp_path / "nested" / "test.csv").unlink()
    pd.DataFrame({"id": [9, 7], "x": [1, 2]}).to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(FileNotFoundError, match="одном каталоге"):
        resolve_input_paths(tmp_path, references("nested"))


def test_case_insensitive_names_do_not_allow_ambiguous_files(tmp_path):
    dataset(tmp_path)
    # macOS may use a case-insensitive filesystem. Check the logical lookup
    # without relying on creating two same-case variants on disk.
    from unittest.mock import patch
    with patch.object(Path, "iterdir", return_value=iter([tmp_path / "train.csv", tmp_path / "TRAIN.csv"])):
        with patch.object(Path, "is_file", return_value=True):
            with pytest.raises(ValueError, match="Неоднозначные имена"):
                resolve_input_paths(tmp_path, "")


def test_nested_input_cannot_be_overwritten_by_environment_output(tmp_path, monkeypatch):
    dataset(tmp_path / "nested")
    (tmp_path / "task.md").write_text("Метрика: RMSE\n" + references("nested"))
    before = (tmp_path / "nested" / "train.csv").read_bytes()
    monkeypatch.setenv("SUBMISSION_PATH", str(tmp_path / "nested" / "train.csv"))
    with pytest.raises(ValueError, match="перезапись"):
        discover(tmp_path / "task.md")
    assert (tmp_path / "nested" / "train.csv").read_bytes() == before
