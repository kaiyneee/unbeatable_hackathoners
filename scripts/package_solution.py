"""Build a reproducible submission archive from an explicit source allowlist.

    python scripts/package_solution.py
    python scripts/package_solution.py --output dist/solution.zip

Input datasets, generated predictions, caches, and environment files are never
visited. Secret checks apply only to files that will enter the archive.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = ("solution.py", "requirements.txt", "README.md")
SOURCE_GLOBS = ("pipeline/*.py", "agent/*.py", "docs/*.md", "docs/benchmarks/*.json", "docs/benchmarks/*.html")
# Match recognizable credentials, not configuration variable names or examples.
SECRET_PATTERNS = (
    ("OpenAI-compatible API key", re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}\b")),
    ("GitHub token", re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("AWS access key", re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
)


def collect_sources(root: Path) -> dict[str, bytes]:
    """Read only allowlisted regular files and reject symlinks and known secrets."""
    root = root.resolve()
    paths = [root / name for name in ROOT_FILES]
    missing = [str(path.relative_to(root)) for path in paths if not path.is_file()]
    if missing:
        raise ValueError("Missing required source files: " + ", ".join(missing))
    for pattern in SOURCE_GLOBS:
        paths.extend(sorted(root.glob(pattern)))
    sources = {}
    for path in sorted(set(paths)):
        name = path.relative_to(root).as_posix()
        # Check every path component: a symlinked source directory is unsafe too.
        ancestors = [root.joinpath(*PurePosixPath(name).parts[:i])
                     for i in range(1, len(PurePosixPath(name).parts) + 1)]
        if any(item.is_symlink() for item in ancestors):
            raise ValueError(f"Symlinks are not allowed in the submission: {name}")
        if not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Not a regular source file: {name}")
        content = path.read_bytes()
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(content):
                # Never put matched credentials into an exception or CLI output.
                raise ValueError(f"Possible {label} in allowlisted file {name}")
        sources[name] = content
    for required in ("pipeline/__init__.py", "agent/__init__.py"):
        if required not in sources:
            raise ValueError(f"Missing required package source: {required}")
    return dict(sorted(sources.items()))


def validate_archive(path: Path, expected_names: list[str] | None = None) -> list[str]:
    """Verify that the archive contains only supported, root-relative sources."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        if names != sorted(set(names)):
            raise ValueError("Archive entries must be sorted and unique")
        if expected_names is not None and names != expected_names:
            raise ValueError("Archive content differs from the source allowlist")
        for name in names:
            entry = PurePosixPath(name)
            evidence = (len(entry.parts) == 3 and entry.parts[:2] == ("docs", "benchmarks")
                        and entry.suffix in {".json", ".html"})
            allowed = evidence or name in ROOT_FILES or (
                len(entry.parts) == 2
                and ((entry.parts[0] in {"pipeline", "agent"} and entry.suffix == ".py")
                     or (entry.parts[0] == "docs" and entry.suffix == ".md"))
            )
            if entry.is_absolute() or ".." in entry.parts or "\\" in name or not allowed:
                raise ValueError(f"Unexpected archive entry: {name}")
            if stat.S_ISLNK(archive.getinfo(name).external_attr >> 16):
                raise ValueError(f"Archive contains a symlink: {name}")
        for name in (*ROOT_FILES, "pipeline/__init__.py", "agent/__init__.py"):
            if name not in names:
                raise ValueError(f"Required archive entry is missing: {name}")
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupted archive entry: {bad}")
        return names


def build_archive(root: Path = ROOT, output: Path | None = None) -> Path:
    sources = collect_sources(root)
    output = (output or root / "dist" / "solution.zip").resolve()
    if output in {root.resolve() / name for name in sources}:
        raise ValueError("Archive output cannot overwrite a source file")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
            for name, content in sources.items():
                info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o644) << 16
                info.compress_type = ZIP_DEFLATED
                archive.writestr(info, content, compress_type=ZIP_DEFLATED, compresslevel=9)
        validate_archive(temporary, list(sources))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist" / "solution.zip")
    args = parser.parse_args()
    try:
        output = build_archive(ROOT, args.output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Packaging failed: {error}\n")
    names = validate_archive(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    with ZipFile(output) as archive:
        manifest = {"archive": output.name, "sha256": digest, "files": [
            {"path": name, "bytes": archive.getinfo(name).file_size,
             "sha256": hashlib.sha256(archive.read(name)).hexdigest()} for name in names]}
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(f"Archive: {output}\nFiles: {len(names)}\nSHA256: {digest}\nManifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
