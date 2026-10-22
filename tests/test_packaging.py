"""The release archive is an explicit, reproducible source artifact."""

from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.package_solution import build_archive, validate_archive


@pytest.fixture
def source_tree(tmp_path):
    root = tmp_path / "project"
    for name, content in {
        "solution.py": "print('ready')\n",
        "requirements.txt": "numpy==1.26.4\n",
        "README.md": "# Local solution\n",
        "pipeline/__init__.py": "",
        "pipeline/model.py": "VALUE = 42\n",
        "agent/__init__.py": "",
        "agent/llm.py": "MODE = 'mock'\n",
        "docs/architecture.md": "# Architecture\n",
        ".env": "OPENAI_API_KEY=sk-" + "a" * 40,
        "data/train.csv": "id,target\n0,1\n",
        "tasks/private/task.md": "private task\n",
        "pipeline/__pycache__/model.pyc": "compiled",
        "pipeline/debug.json": "{}",
        "submission.csv": "id,target\n1,2\n",
    }.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def test_archive_contains_only_allowlisted_sources_and_is_deterministic(source_tree, tmp_path):
    first = build_archive(source_tree, tmp_path / "first.zip")
    second = build_archive(source_tree, tmp_path / "second.zip")
    assert first.read_bytes() == second.read_bytes()
    assert validate_archive(first) == [
        "README.md", "agent/__init__.py", "agent/llm.py", "docs/architecture.md",
        "pipeline/__init__.py", "pipeline/model.py", "requirements.txt", "solution.py",
    ]
    with ZipFile(first) as archive:
        assert archive.read("solution.py") == b"print('ready')\n"
        assert all(entry.date_time == (1980, 1, 1, 0, 0, 0) for entry in archive.infolist())


def test_actual_secret_in_source_blocks_packaging_without_echoing_secret(source_tree, tmp_path):
    token = "sk-" + "b" * 40
    (source_tree / "agent" / "llm.py").write_text(f"KEY = '{token}'\n")
    with pytest.raises(ValueError, match="API key") as error:
        build_archive(source_tree, tmp_path / "blocked.zip")
    assert token not in str(error.value)
    assert not (tmp_path / "blocked.zip").exists()


def test_symlinked_source_is_rejected(source_tree, tmp_path):
    outside = tmp_path / "outside.py"
    outside.write_text("SECRET = 'private'\n")
    (source_tree / "pipeline" / "escape.py").symlink_to(outside)
    with pytest.raises(ValueError, match="Symlinks"):
        build_archive(source_tree, tmp_path / "blocked.zip")


def test_archive_validation_rejects_unexpected_entries(source_tree, tmp_path):
    output = build_archive(source_tree, tmp_path / "solution.zip")
    with ZipFile(output, "a") as archive:
        archive.writestr(".env", "KEY=private")
    with pytest.raises(ValueError):
        validate_archive(output)


def test_only_curated_benchmark_reports_enter_release(source_tree, tmp_path):
    evidence = source_tree / 'docs' / 'benchmarks'
    evidence.mkdir()
    (evidence / 'regression.json').write_text('{"best":{"metric_value":43.0}}')
    (evidence / 'regression.html').write_text('<html><p>Local validation report</p></html>')
    (evidence / 'train.csv').write_text('id,target\n0,99\n')
    names = validate_archive(build_archive(source_tree, tmp_path / 'evidence.zip'))
    assert 'docs/benchmarks/regression.json' in names
    assert 'docs/benchmarks/regression.html' in names
    assert 'docs/benchmarks/train.csv' not in names
