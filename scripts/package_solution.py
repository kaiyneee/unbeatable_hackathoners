"""Build the platform's flat, reproducible Python submission ZIP.

    python scripts/package_solution.py --output dist/solution.zip

Only root .py and requirements.txt enter the task directory. Imports are
rewritten statically at build time, without a runtime source-loader/bootstrap.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MODULE_SOURCES = {
    "solution.py": "solution",
    "pipeline/data.py": "pipeline.data",
    "pipeline/features.py": "pipeline.features",
    "pipeline/model.py": "pipeline.model",
    "pipeline/artifacts.py": "pipeline.artifacts",
    "pipeline/expressions.py": "pipeline.expressions",
    "pipeline/generated.py": "pipeline.generated",
    "agent/llm.py": "agent.llm",
    "agent/research.py": "agent.research",
}
MODULE_NAMES = {name: "solution" if name == "solution" else "automl_" + name.split(".")[-1]
                for name in MODULE_SOURCES.values()}
ARCHIVE_NAMES = sorted([name + ".py" for name in MODULE_NAMES.values()] + ["requirements.txt"])
MAX_ZIP_BYTES = 100_000_000
SECRET_PATTERNS = (
    ("OpenAI-compatible API key", re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{16,}\b")),
    ("GitHub token", re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b")),
    ("AWS access key", re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("private key", re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA )?PRIVATE KEY-----")),
)

def _internal(name: str) -> bool:
    return name in {"pipeline", "agent"} or name.startswith(("pipeline.", "agent."))

def _mapped(name: str) -> str:
    if name not in MODULE_NAMES:
        raise ValueError(f"Unknown project dependency: {name}")
    return MODULE_NAMES[name]

class _FlatImports(ast.NodeTransformer):
    def __init__(self, module: str):
        self.package = module.rpartition(".")[0]

    def visit_ImportFrom(self, node):
        module = node.module or ""
        if node.level:
            if node.level != 1 or not self.package:
                raise ValueError("Unsupported relative project import")
            module = self.package + ("." + module if module else "")
        if module in {"pipeline", "agent"}:
            return [ast.copy_location(ast.Import(names=[ast.alias(
                name=_mapped(module + "." + alias.name), asname=alias.asname or alias.name)]), node)
                    for alias in node.names]
        if _internal(module):
            node.module, node.level = _mapped(module), 0
        return node

    def visit_Import(self, node):
        for alias in node.names:
            if _internal(alias.name):
                if not alias.asname:
                    raise ValueError("Qualified project imports require an explicit alias before flattening")
                alias.name = _mapped(alias.name)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        import_module = ((isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
                         or (isinstance(node.func, ast.Name) and node.func.id == "import_module"))
        raw_import = isinstance(node.func, ast.Name) and node.func.id == "__import__"
        if (import_module or raw_import) and node.args and isinstance(node.args[0], ast.Constant):
            name = node.args[0].value
            if isinstance(name, str) and _internal(name):
                if raw_import:
                    raise ValueError("Use import_module for project dynamic imports before flattening")
                node.args[0] = ast.copy_location(ast.Constant(_mapped(name)), node.args[0])
        return node

def validate_flat_source(content: bytes, name: str) -> None:
    tree = ast.parse(content, filename=name)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.level or _internal(node.module or "")):
            raise ValueError(f"Non-flat project import remains in {name}")
        if isinstance(node, ast.Import) and any(_internal(alias.name) for alias in node.names):
            raise ValueError(f"Non-flat project import remains in {name}")
    compile(tree, name, "exec")

def rewrite_module(content: bytes, module: str, filename: str) -> bytes:
    tree = ast.parse(content, filename=filename)
    tree = _FlatImports(module).visit(tree)
    ast.fix_missing_locations(tree)
    result = (ast.unparse(tree) + "\n").encode("utf-8")
    validate_flat_source(result, filename)
    return result

def _read_source(root: Path, name: str) -> bytes:
    path = root / name
    parts = PurePosixPath(name).parts
    if any(root.joinpath(*parts[:i]).is_symlink() for i in range(1, len(parts) + 1)):
        raise ValueError(f"Symlinks are not allowed in the submission: {name}")
    if not path.is_file() or not path.resolve().is_relative_to(root):
        raise ValueError(f"Missing required regular source file: {name}")
    content = path.read_bytes()
    for label, pattern in SECRET_PATTERNS:
        if pattern.search(content):
            raise ValueError(f"Possible {label} in allowlisted file {name}")
    return content

def collect_sources(root: Path) -> dict[str, bytes]:
    """Read only the explicit runtime allowlist; return generated flat sources."""
    root = root.resolve()
    # Package initialization disappears in a flat layout: reject hidden behavior.
    for package in ("pipeline", "agent"):
        if (root / package / "__init__.py").exists():
            tree = ast.parse(_read_source(root, f"{package}/__init__.py"))
            if any(not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, str)) and not isinstance(node, ast.Pass)
                   for node in tree.body):
                raise ValueError(f"Cannot flatten nontrivial {package}/__init__.py")
    sources = {"requirements.txt": _read_source(root, "requirements.txt")}
    for filename, module in MODULE_SOURCES.items():
        flat_name = MODULE_NAMES[module] + ".py"
        sources[flat_name] = rewrite_module(_read_source(root, filename), module, flat_name)
    return dict(sorted(sources.items()))

def validate_archive(path: Path, expected_names: list[str] | None = None) -> list[str]:
    """Require exactly the root files copied by the official platform."""
    if path.stat().st_size > MAX_ZIP_BYTES:
        raise ValueError("Submission ZIP exceeds the official 100 MB limit")
    with ZipFile(path) as archive:
        names = archive.namelist()
        if names != ARCHIVE_NAMES or (expected_names is not None and names != expected_names):
            raise ValueError("Archive must contain exactly the flat runtime .py allowlist and requirements.txt")
        for name in names:
            entry = PurePosixPath(name)
            if len(entry.parts) != 1 or entry.is_absolute() or "\\" in name:
                raise ValueError(f"Non-root archive entry: {name}")
            info = archive.getinfo(name)
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Archive contains a symlink: {name}")
            if name.endswith(".py"):
                validate_flat_source(archive.read(name), name)
        bad = archive.testzip()
        if bad:
            raise ValueError(f"Corrupted archive entry: {bad}")
    return names

def build_archive(root: Path = ROOT, output: Path | None = None) -> Path:
    root = root.resolve()
    sources = collect_sources(root)
    output = (output or root / "dist" / "solution.zip").resolve()
    if output in {root / name for name in (*MODULE_SOURCES, "requirements.txt")}:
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
    except (OSError, ValueError, SyntaxError) as error:
        parser.exit(1, f"Packaging failed: {error}\n")
    names = validate_archive(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    with ZipFile(output) as archive:
        manifest = {"format": "platform-flat-v1", "archive": output.name, "sha256": digest,
                    "source_map": {source: MODULE_NAMES[module] + ".py" for source, module in MODULE_SOURCES.items()},
                    "files": [{"path": name, "bytes": archive.getinfo(name).file_size,
                               "sha256": hashlib.sha256(archive.read(name)).hexdigest()} for name in names]}
    manifest_path = output.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output.with_suffix(".sha256").write_text(f"{digest}  {output.name}\n", encoding="utf-8")
    print(f"Archive: {output}\nFiles: {len(names)}\nSHA256: {digest}\nManifest: {manifest_path}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
