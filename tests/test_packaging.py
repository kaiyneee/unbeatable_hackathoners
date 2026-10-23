"""The platform ZIP is flat, reproducible, self-contained Python source."""
import ast
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest
from scripts import package_solution
from scripts.package_solution import ARCHIVE_NAMES, build_archive, rewrite_module, validate_archive

@pytest.fixture
def source_tree(tmp_path):
    root = tmp_path / "project"
    files = {
        "solution.py": '"""Preserved entry-point docstring."""\nfrom pipeline.model import value\nfrom agent.research import check\nif __name__ == "__main__":\n    print(value() + check())\n',
        "requirements.txt": "numpy==1.26.4\n",
        "pipeline/__init__.py": "",
        "pipeline/data.py": "VALUE = 40\n",
        "pipeline/features.py": "from .data import VALUE\ndef feature():\n    from .expressions import plus\n    return plus(VALUE)\n",
        "pipeline/model.py": "from .features import feature\ndef value():\n    return feature()\n",
        "pipeline/artifacts.py": "VERSION = 1\n",
        "pipeline/expressions.py": "def plus(value):\n    return value + 1\n",
        "pipeline/generated.py": "from .expressions import plus\nif __name__ == '__main__':\n    print(plus(41))\n",
        "agent/__init__.py": "",
        "agent/llm.py": "MODE = 'mock'\n",
        "agent/research.py": "from pipeline.expressions import plus\nfrom .llm import MODE\ndef check():\n    return plus(0) if MODE == 'mock' else 0\n",
        "README.md": "# Development README\n",
        "docs/architecture.md": "# Architecture\n",
        "data/train.csv": "id,target\n0,1\n",
        "tasks/private/task.md": "private task\n",
        "pipeline/__pycache__/model.pyc": "compiled",
        "submission.csv": "id,target\n1,2\n",
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root

def test_flat_archive_is_deterministic_and_omits_all_nonruntime_files(source_tree, tmp_path):
    first = build_archive(source_tree, tmp_path / "first.zip")
    second = build_archive(source_tree, tmp_path / "second.zip")
    assert first.read_bytes() == second.read_bytes()
    assert validate_archive(first) == ARCHIVE_NAMES
    with ZipFile(first) as archive:
        assert len(archive.namelist()) == 10
        assert all("/" not in name for name in archive.namelist())
        assert archive.read("requirements.txt") == (source_tree / "requirements.txt").read_bytes()
        assert ast.get_docstring(ast.parse(archive.read("solution.py"))) == "Preserved entry-point docstring."
        assert all(entry.date_time == (1980, 1, 1, 0, 0, 0) for entry in archive.infolist())

def test_flattened_entrypoint_runs_after_only_root_files_are_copied(source_tree, tmp_path):
    archive_path = build_archive(source_tree, tmp_path / "solution.zip")
    copied = tmp_path / "platform-task"
    copied.mkdir()
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            (copied / name).write_bytes(archive.read(name))
    env = dict(os.environ, PYTHONPATH="")
    result = subprocess.run([sys.executable, "-s", "solution.py"], cwd=copied, env=env,
                            capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"
    assert not (copied / "pipeline").exists()
    assert not (copied / "agent").exists()


def test_flattened_generated_runner_is_also_an_executable_root_module(source_tree, tmp_path):
    archive_path = build_archive(source_tree, tmp_path / "solution.zip")
    copied = tmp_path / "platform-task"
    copied.mkdir()
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            (copied / name).write_bytes(archive.read(name))
    result = subprocess.run([sys.executable, "-s", "automl_generated.py"], cwd=copied,
                            env=dict(os.environ, PYTHONPATH=""), capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"

def test_deferred_alias_and_literal_dynamic_imports_are_rewritten():
    source = b'''"""module doc"""
def deferred():
    from .expressions import plus
    from pipeline import data as data_module
    import pipeline.model as model
    from agent.llm import MODE
    import importlib
    return importlib.import_module("pipeline.expressions")
'''
    rewritten = rewrite_module(source, "pipeline.features", "automl_features.py")
    tree = ast.parse(rewritten)
    assert ast.get_docstring(tree) == "module doc"
    assert b"import automl_model as model" in rewritten
    assert b"import automl_data as data_module" in rewritten
    assert b"automl_expressions" in rewritten
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert not node.module.startswith(("pipeline", "agent"))
    assert b"import_module('automl_expressions')" in rewritten

def test_short_realistic_api_key_in_source_blocks_without_echoing(source_tree, tmp_path):
    token = "sk-" + "b" * 22
    (source_tree / "agent" / "llm.py").write_text(f"KEY = '{token}'\n")
    with pytest.raises(ValueError, match="API key") as error:
        build_archive(source_tree, tmp_path / "blocked.zip")
    assert token not in str(error.value)
    assert not (tmp_path / "blocked.zip").exists()

def test_symlinked_allowlisted_source_is_rejected(source_tree, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("VALUE = 42\n")
    target = source_tree / "pipeline" / "data.py"
    target.unlink()
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlinks"):
        build_archive(source_tree, tmp_path / "blocked.zip")

@pytest.mark.parametrize("extra", [".env", "README.md", "pipeline/model.py", "docs/report.json"])
def test_archive_rejects_every_file_the_platform_will_not_copy(source_tree, tmp_path, extra):
    output = build_archive(source_tree, tmp_path / "solution.zip")
    with ZipFile(output, "a") as archive:
        archive.writestr(extra, "not runtime")
    with pytest.raises(ValueError, match="flat runtime"):
        validate_archive(output)

def test_unknown_internal_dependency_fails_closed(source_tree, tmp_path):
    (source_tree / "pipeline" / "model.py").write_text("from .new_dependency import value\n")
    with pytest.raises(ValueError, match="Unknown project dependency"):
        build_archive(source_tree, tmp_path / "blocked.zip")

def test_nontrivial_package_initialization_cannot_be_silently_lost(source_tree, tmp_path):
    (source_tree / "pipeline" / "__init__.py").write_text("IMPORTANT_SIDE_EFFECT = True\n")
    with pytest.raises(ValueError, match="nontrivial"):
        build_archive(source_tree, tmp_path / "blocked.zip")

def test_official_zip_size_limit_is_enforced_without_large_fixture(source_tree, tmp_path, monkeypatch):
    monkeypatch.setattr(package_solution, "MAX_ZIP_BYTES", 1)
    with pytest.raises(ValueError, match="100 MB"):
        build_archive(source_tree, tmp_path / "oversized.zip")
    assert not (tmp_path / "oversized.zip").exists()

def test_documentation_and_evidence_are_not_submission_dependencies(source_tree, tmp_path):
    evidence = source_tree / "docs" / "benchmarks"
    evidence.mkdir()
    (evidence / "report.json").write_text('{"best":{"metric_value":43.0}}')
    (evidence / "report.html").write_text("<html>local evidence</html>")
    names = validate_archive(build_archive(source_tree, tmp_path / "solution.zip"))
    assert not any(name.endswith((".md", ".html", ".json")) for name in names)
