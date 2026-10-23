"""Reproduce the documented Boosters launch without inheriting local tuning.

    python scripts/reproduce_boosters.py DATA/task.md --archive dist/solution.zip
    python scripts/reproduce_boosters.py DATA/task.md --docker-image prepared-python312

This never installs packages or builds/pulls an image. Live credentials must
already be in the caller's environment; .env is deliberately not loaded.
Native execution is useful evidence, but is not a Linux/cgroup reproduction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4
from zipfile import ZipFile

import psutil

try:
    from .benchmark import _copy_task, _stop_process, check_submission, classify_run
    from .live_benchmark import configured_provider, export_public, live_evidence, _KEY_PATTERN, _redact_credentials
    from .smoke_package import _copy_platform_files
except ImportError:
    from benchmark import _copy_task, _stop_process, check_submission, classify_run
    from live_benchmark import configured_provider, export_public, live_evidence, _KEY_PATTERN, _redact_credentials
    from smoke_package import _copy_platform_files


ROOT = Path(__file__).resolve().parents[1]
PLATFORM_SECONDS = 10800
PLATFORM_MEMORY = 32 * 1024**3
PROVIDER_FIELDS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL")
OVERRIDE_FIELDS = {"time_budget": "TIME_BUDGET_SECONDS", "max_iters": "MAX_ITERS",
                   "token_budget": "LLM_TOKEN_BUDGET"}


def isolated_environment(task_dir: Path, provider: dict, overrides: dict,
                         *, container: bool = False, mock: bool = False) -> dict[str, str]:
    """Allowlist host values: no inherited proxies, tuning, credentials or paths."""
    root = Path("/work") if container else task_dir
    environment = {"PATH": os.defpath, "HOME": str(root / ".runtime-home"),
                   "TMPDIR": str(root / ".runtime-tmp"), "LANG": "C.UTF-8",
                   "PYTHONNOUSERSITE": "1"}
    if mock:
        environment["LLM_MODE"] = "mock"
    else:
        environment.update({name: provider[name] for name in PROVIDER_FIELDS if name in provider})
    for field, value in overrides.items():
        if field not in OVERRIDE_FIELDS:
            raise ValueError("Unsupported reproduction override")
        if value is not None:
            environment[OVERRIDE_FIELDS[field]] = str(value)
    return environment


_PREFLIGHT = r'''
import importlib.metadata as metadata,json,os,platform,re,sys
from pathlib import Path
import psutil
packages=[]
for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines():
    matched=re.fullmatch(r"\s*([^#\s=]+)==([^#\s]+)\s*",line)
    if not matched: continue
    distribution,required=matched.groups()
    distribution=distribution.split("[")[0]
    try: installed=metadata.version(distribution)
    except metadata.PackageNotFoundError: installed=None
    packages.append({"distribution":distribution,"required":required,"installed":installed,
                     "matches":installed==required})
cgroups={}
for name in ("memory.max","cpu.max","pids.max"):
    p=Path("/sys/fs/cgroup")/name
    if p.is_file(): cgroups[name]=p.read_text().strip()
print(json.dumps({"python":platform.python_version(),"platform":platform.platform(),
    "system":platform.system(),"machine":platform.machine(),"cpu_count":os.cpu_count(),
    "physical_memory_bytes":psutil.virtual_memory().total,"cgroup_v2":cgroups,
    "dependencies":packages,"all_official_dependencies_match":all(p["matches"] for p in packages),
    "python_312":sys.version_info[:2]==(3,12)}))
'''


def docker_command(image: str, directory: Path, environment: dict, *, name: str | None = None,
                   context: str | None = None, memory_gib: int = 32) -> list[str]:
    """Forward values through Docker's environment, never through argv."""
    command = ["docker", *(["--context", context] if context else []),
               "run", *([] if name else ["--rm"]), "--pull=never", "--cpus=8", f"--memory={memory_gib}g",
               f"--memory-swap={memory_gib}g", "--workdir=/work",
               "--volume", f"{directory}:/work"]
    if os.name == "posix":
        # Bind-mounted outputs must stay writable by the host-side redactor.
        command += ["--user", f"{os.getuid()}:{os.getgid()}"]
    if name:
        command += ["--name", name]
    for field in sorted(environment):
        if field != "PATH":  # Use the image's Python/system search path.
            # Docker needs the host HOME for its daemon context; the container
            # HOME remains isolated. Credentials always travel by name only.
            command += ["--env", f"{field}={environment[field]}" if field in {"HOME", "TMPDIR"} else field]
    return command + ["--entrypoint", "python3", image]


def controller_environment(environment: dict, docker_image: str | None) -> dict:
    if not docker_image:
        return environment
    controller = dict(environment)
    for field in ("PATH", "HOME", "TMPDIR", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG",
                  "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"):
        if field in os.environ:
            controller[field] = os.environ[field]
        elif field == "TMPDIR":
            controller.pop(field, None)
    return controller


def runtime_preflight(python: Path, directory: Path, environment: dict,
                       docker_image: str | None = None, docker_context: str | None = None,
                       docker_memory_gib: int = 32) -> dict:
    command = (docker_command(docker_image, directory, environment, context=docker_context,
                              memory_gib=docker_memory_gib) if docker_image
               else [str(python)]) + ["-c", _PREFLIGHT]
    completed = subprocess.run(command, cwd=directory, env=controller_environment(environment, docker_image),
                               capture_output=True, text=True, timeout=60, check=True)
    return json.loads(completed.stdout)


def _finish_container(name: str, context: str | None, environment: dict, path: Path) -> dict:
    """Preserve OOM/exit diagnostics before removing only this run's container."""
    control = ["docker", *(["--context", context] if context else [])]
    result = {}
    try:
        inspected = subprocess.run([*control, "inspect", "--format={{json .State}}", name],
            env=environment, capture_output=True, text=True, timeout=10, check=True)
        state = json.loads(inspected.stdout)
        result["state"] = {field: state[field] for field in
                           ("Status", "OOMKilled", "ExitCode", "Error", "FinishedAt") if field in state}
    except (OSError, subprocess.SubprocessError, ValueError, TypeError) as error:
        result["inspect_error_type"] = type(error).__name__
    finally:
        # Persist before removal, including cancellation paths where no result is returned.
        try:
            export_public(result, path, (environment.get("OPENAI_API_KEY", ""),))
        except OSError as error:
            result["diagnostic_export_error_type"] = type(error).__name__
        try:
            subprocess.run([*control, "rm", "--force", name], env=environment,
                           capture_output=True, timeout=10, check=False)
        except (OSError, subprocess.SubprocessError) as error:
            result["cleanup_error_type"] = type(error).__name__
    return result


def _supervise(command: list[str], directory: Path, environment: dict, log_path: Path,
               wall_limit: float, docker_name: str | None = None,
               docker_context: str | None = None) -> dict:
    """Observe own process-tree RSS; a Docker run instead has real cgroup caps."""
    observations = {"peak_process_tree_rss_bytes": None if docker_name else 0,
                    "rss_sampling_seconds": 0.25, "rss_observation_errors": 0,
                    "rss_is_sampled_not_cgroup_peak": not bool(docker_name)}
    timed_out = False
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=directory, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=os.name == "posix")
        try:
            while process.poll() is None:
                if not docker_name:
                    try:
                        parent = psutil.Process(process.pid)
                        members = [parent, *parent.children(recursive=True)]
                        rss = 0
                        for member in members:
                            try:
                                rss += member.memory_info().rss
                            except psutil.NoSuchProcess:
                                pass
                        observations["peak_process_tree_rss_bytes"] = max(
                            observations["peak_process_tree_rss_bytes"], rss)
                    except (psutil.Error, PermissionError):
                        observations["rss_observation_errors"] += 1
                if time.monotonic() - started >= wall_limit:
                    timed_out = True
                    break
                time.sleep(0.25)
        finally:
            try:
                if process.poll() is None:
                    try:
                        if docker_name:
                            # Stopping the Docker client alone does not stop its container.
                            control = ["docker", *(["--context", docker_context] if docker_context else [])]
                            try:
                                subprocess.run([*control, "stop", "--time=2", docker_name],
                                               env=environment, capture_output=True, timeout=15, check=False)
                            except subprocess.SubprocessError:
                                subprocess.run([*control, "kill", docker_name], env=environment,
                                               capture_output=True, timeout=15, check=False)
                    finally:
                        _stop_process(process)
            finally:
                if docker_name:
                    observations["container_diagnostics"] = _finish_container(
                        docker_name, docker_context, environment, log_path.parent / "docker-state.public.json")
    return {**observations, "exit_code": process.returncode, "timed_out": timed_out,
            "wall_seconds": round(time.monotonic() - started, 3)}


def reproduction_gaps(preflight: dict, overrides: dict, docker_image: str | None) -> list[str]:
    gaps = []
    if preflight.get("system") != "Linux":
        gaps.append("Execution OS differs from the platform's Linux runtime")
    if not preflight.get("python_312"):
        gaps.append("Runtime is not Python 3.12")
    if not preflight.get("all_official_dependencies_match"):
        gaps.append("Some official direct/indirect dependency pins are missing or different")
    if any(value is not None for value in overrides.values()):
        gaps.append("Explicit local budget/iteration overrides differ from deployment defaults")
    if not docker_image:
        gaps.append("CPU/RAM are observed natively; platform cgroup limits are not enforced")
    elif not preflight.get("cgroup_v2"):
        gaps.append("Container cgroup v2 limits could not be independently read")
    if preflight.get("physical_memory_bytes", 0) < PLATFORM_MEMORY:
        gaps.append("Host physical RAM is below the platform's 32 GiB allowance")
    gaps.append("Organizer image, hidden tasks, proxy-only egress and hidden scoring are unavailable")
    return gaps


def _redact_runtime_outputs(log_path: Path, artifact_dir: Path, secret: str) -> list[dict]:
    """A raw file's permissions must not prevent a safe independent summary."""
    errors = []
    paths = [log_path]
    try:
        paths.extend(artifact_dir.iterdir())
    except FileNotFoundError:
        pass  # Initialization may fail before the runtime creates its journal.
    except OSError as error:
        errors.append({"artifact": "runtime_directory", "operation": "list",
                       "error_type": type(error).__name__})
    known = {"solution.log", "report.json", "report.html", "experiments.jsonl", "best_config.json"}
    for path in paths:
        role = path.name if path.name in known else "other_runtime_output"
        operation = "read"
        try:
            if not path.is_file() or path.suffix not in {".log", ".json", ".jsonl", ".html"}:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            safe = text.replace(secret, "<redacted>") if secret else text
            safe = _KEY_PATTERN.sub("<redacted>", safe)
            if safe != text:
                operation = "write"
                path.write_text(safe, encoding="utf-8")
        except OSError as error:
            errors.append({"artifact": role, "operation": operation, "error_type": type(error).__name__})
    return errors


def reproduce(source: Path, archive: Path, output: Path, python: Path, provider: dict,
              overrides: dict | None = None, docker_image: str | None = None,
              *, mock: bool = False, docker_context: str | None = None,
              docker_memory_gib: int = 32) -> dict:
    overrides = overrides or {}
    configuration = {} if mock else configured_provider(provider)
    secret = configuration.get("OPENAI_API_KEY", "")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    task_dir = output / "platform-task"
    result = {"schema_version": 1, "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
              "platform_command": ["python3", "solution.py", "task.md"], "mode": "mock" if mock else "live",
              "overrides": {key: value for key, value in overrides.items() if value is not None},
              "docker_image": docker_image, "docker_context": docker_context,
              "workspace": str(task_dir), "ok": False}
    log_path = output / "solution.log"
    try:
        copied = _copy_platform_files(archive, output / "runtime")
        result["input_sha256"] = _copy_task(source, task_dir)
        for name in copied:
            shutil.copy2(output / "runtime" / name, task_dir / name)
        for name in (".runtime-home", ".runtime-tmp"):
            (task_dir / name).mkdir()
        environment = isolated_environment(task_dir, configuration, overrides,
                                           container=bool(docker_image), mock=mock)
        result["environment_fields"] = sorted(environment)  # Values are deliberately omitted.
        result["platform_copied_files"] = copied
        result["preflight"] = runtime_preflight(python, task_dir, environment, docker_image,
                                                docker_context, docker_memory_gib)
        result["reproduction_gaps"] = reproduction_gaps(result["preflight"], overrides, docker_image)
        if docker_image and docker_memory_gib != 32:
            result["reproduction_gaps"].append(
                f"Container RAM cap is explicitly stricter: {docker_memory_gib} GiB instead of platform 32 GiB")
        name = "boosters-repro-" + uuid4().hex[:16] if docker_image else None
        command = (docker_command(docker_image, task_dir, environment, name=name, context=docker_context,
                                  memory_gib=docker_memory_gib) if docker_image
                   else [str(python)]) + ["solution.py", "task.md"]
        result["command"] = command
        result["resource_policy"] = {"cpu_limit": 8 if docker_image else None,
            "memory_limit_bytes": docker_memory_gib * 1024**3 if docker_image else None,
            "wall_limit_seconds": overrides.get("time_budget") or PLATFORM_SECONDS,
            "proxy_only_egress_enforced": False}
        result.update(_supervise(command, task_dir, controller_environment(environment, docker_image), log_path,
                                 result["resource_policy"]["wall_limit_seconds"], name, docker_context))
        report_path = task_dir / "run_artifacts" / "report.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("Runtime report is not an object")
        result["report"] = report
        result["contract"] = check_submission(task_dir, task_dir / "submission.csv", report)
        result["submission_sha256"] = hashlib.sha256((task_dir / "submission.csv").read_bytes()).hexdigest()
        with ZipFile(archive) as zipped:
            hashes = {name: hashlib.sha256(zipped.read(name)).hexdigest()
                      for name in copied if name.endswith(".py")}
        loaded = report.get("metadata", {}).get("source_sha256", {})
        result["runtime_sources_match_archive"] = loaded == hashes
        result["report_csv_hash_matches"] = (result["submission_sha256"] == report.get("output_sha256")
                                              == report.get("submission_sha256"))
        classify_run(result)
        result.update(live_evidence(report))
        result["reproduction_passed"] = bool(result["ok"] and result["quality_ready"]
            and result["runtime_sources_match_archive"] and result["report_csv_hash_matches"])
    except Exception as error:
        # SDK/subprocess errors may contain credential values; never export their text.
        result["error"] = {"type": type(error).__name__}
        result["reproduction_passed"] = False
    finally:
        redaction_errors = _redact_runtime_outputs(log_path, task_dir / "run_artifacts", secret)
        result["raw_output_redaction"] = {"complete": not redaction_errors, "errors": redaction_errors}
        if redaction_errors:
            result.update(ok=False, reproduction_passed=False, readiness="failed")
        if secret:
            result = _redact_credentials(result, secret)
        export_public(result, output / "reproduction.public.json", (secret,))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", type=Path)
    parser.add_argument("--archive", type=Path, default=ROOT / "dist" / "solution.zip")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv" / "bin" / "python3")
    parser.add_argument("--docker-image", help="Existing local image only; never builds or pulls")
    parser.add_argument("--docker-context", help="Explicit local Docker context; default context is not changed")
    parser.add_argument("--memory-gib", type=int, default=32,
                        help="Docker RAM cap; values below platform 32 GiB are marked as stricter")
    parser.add_argument("--mock", action="store_true", help="Offline infrastructure check, not live Qwen proof")
    parser.add_argument("--time-budget", type=int, help="Optional bounded run; otherwise unchanged 10800s default")
    parser.add_argument("--max-iters", type=int, help="Optional bounded run; otherwise unchanged 16 default")
    parser.add_argument("--token-budget", type=int, help="Optional bounded run; otherwise unchanged 32000 default")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    for name, maximum in (("time_budget", PLATFORM_SECONDS), ("max_iters", 100), ("token_budget", 2000000)):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= maximum:
            parser.error("Invalid explicit limit")
    if args.time_budget == 0:
        parser.error("--time-budget must be positive")
    if not 1 <= args.memory_gib <= 32:
        parser.error("--memory-gib must be between 1 and 32")
    if args.docker_image and shutil.which("docker") is None:
        parser.error("Docker is unavailable; no container software will be installed")
    run_id = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S-%fZ-") + uuid4().hex[:12]
    destination = args.output_dir or ROOT / "tasks" / "boosters-reproduction" / run_id
    passed = True
    for number, source in enumerate(args.tasks, 1):
        result = reproduce(source, args.archive.resolve(), destination / f"task-{number:02d}",
            args.python.absolute(), os.environ, {key: getattr(args, key) for key in OVERRIDE_FIELDS},
            args.docker_image, mock=args.mock, docker_context=args.docker_context,
            docker_memory_gib=args.memory_gib)
        passed = passed and result["reproduction_passed"]
        print(f"Task {number}: passed={result['reproduction_passed']}; "
              f"summary={destination / f'task-{number:02d}' / 'reproduction.public.json'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
