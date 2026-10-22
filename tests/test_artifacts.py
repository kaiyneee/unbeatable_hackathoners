import hashlib

from pipeline.artifacts import source_hashes


def test_source_hashes_cover_flat_task_files_without_reading_parent_or_data(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    files = {"solution.py": "# entry", "automl_artifacts.py": "# recorder",
             "automl_data.py": "# data"}
    for name, text in files.items():
        (task / name).write_text(text)
    (task / "train.csv").write_text("not code")
    (tmp_path / "solution.py").write_text("wrong parent")
    assert source_hashes(task / "automl_artifacts.py") == {
        name: hashlib.sha256(text.encode()).hexdigest() for name, text in files.items()}


def test_source_hashes_preserve_repository_layout(tmp_path):
    (tmp_path / "pipeline").mkdir()
    (tmp_path / "agent").mkdir()
    for name in ["solution.py", "pipeline/artifacts.py", "pipeline/data.py", "agent/llm.py"]:
        (tmp_path / name).write_text("# " + name)
    hashes = source_hashes(tmp_path / "pipeline/artifacts.py")
    assert set(hashes) == {"solution.py", "pipeline/artifacts.py", "pipeline/data.py", "agent/llm.py"}
