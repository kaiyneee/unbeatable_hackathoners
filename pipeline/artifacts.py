"""Durable experiment journal and a self-contained, offline run report."""
from __future__ import annotations

import html
import hashlib
import json
import sys
from importlib.metadata import version, PackageNotFoundError
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def atomic_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=".report-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


class RunRecorder:
    def __init__(self, directory: Path, metadata: dict, reset: bool = False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.report_path = self.directory / "report.json"
        if reset or not self.report_path.exists():
            self.report = {"schema_version": 1, "status": "running", "metadata": clean(metadata),
                           "events": [], "best": None, "elapsed_seconds": 0.0}
            atomic_text(self.directory / "experiments.jsonl", "")
        else:
            self.report = json.loads(self.report_path.read_text())
        self.started = time.monotonic()
        self.offset = self.report.get("elapsed_seconds", 0)
        self.persist()

    def event(self, event: dict):
        item = clean({**event, "elapsed_seconds": round(self.offset + time.monotonic() - self.started, 3)})
        self.report["events"].append(item)
        with (self.directory / "experiments.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.persist()

    def checkpoint(self, result, feat: dict, model: dict, stage: str):
        self.record_submission_hash()
        self.report["stage"] = stage
        self.report["best"] = clean({"metric_name": result.metric_name, "metric_value": result.metric_value,
                                    "score": result.score, "fold_scores": result.fold_scores,
                                    "seconds": result.seconds, "features": feat, "model": model,
                                    "diagnostics": result.diagnostics})
        atomic_text(self.directory / "best_config.json", json.dumps(
            clean({"features": feat, "model": model}), ensure_ascii=False, indent=2, allow_nan=False))
        self.event({"event": "checkpoint", "stage": stage, "metric_name": result.metric_name,
                    "metric_value": result.metric_value, "model": model})

    def record_submission_hash(self):
        output = self.report.get("metadata", {}).get("output_path")
        if output and Path(output).is_file():
            self.report["submission_sha256"] = hashlib.sha256(Path(output).read_bytes()).hexdigest()

    def verify_submission(self):
        output = self.report.get("metadata", {}).get("output_path")
        if not output or not Path(output).is_file():
            return
        actual = hashlib.sha256(Path(output).read_bytes()).hexdigest()
        self.report["output_sha256"] = actual
        expected = self.report.get("submission_sha256")
        if expected and expected != actual:
            self.report["last_recorded_best"] = self.report.get("best")
            self.report["best"] = None
            self.report["status"] = "checkpoint_metadata_incomplete"
            self.event({"event": "checkpoint_metadata_incomplete", "reason": "CSV changed before its metric metadata was committed; score of current CSV is unknown"})
        self.persist()

    def finish(self, status: str, **extra):
        self.report.update(clean({"status": status, **extra}))
        self.persist()

    def persist(self):
        self.report["elapsed_seconds"] = round(self.offset + time.monotonic() - self.started, 3)
        payload = json.dumps(clean(self.report), ensure_ascii=False, indent=2, allow_nan=False)
        atomic_text(self.report_path, payload)
        atomic_text(self.directory / "report.html", render_report(self.report))


def source_hashes(module_path: Path | None = None) -> dict[str, str]:
    """Fingerprint repo modules or the root-only files copied by the platform."""
    module_path = Path(module_path or __file__).resolve()
    if module_path.name == "artifacts.py" and module_path.parent.name == "pipeline":
        root = module_path.parent.parent
        sources = [root / "solution.py", *sorted((root / "pipeline").glob("*.py")),
                   *sorted((root / "agent").glob("*.py"))]
    else:
        root = module_path.parent
        sources = [root / "solution.py", *sorted(root.glob("automl_*.py"))]
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources}


def task_metadata(task) -> dict:
    y = task.train[task.target_col]
    metadata = {"task": task.task_dir.name, "type": task.task_type, "metric": task.eval_metric,
                "target": task.target_col, "train_rows": len(task.train), "test_rows": len(task.test),
                "features": len(task.feature_cols), "categorical_features": task.cat_cols,
                "output_path": task.output_path, "seed": 42,
                "missing_fraction": task.train[task.feature_cols].isna().mean().to_dict()}
    metadata["python"] = sys.version.split()[0]
    metadata["library_versions"] = {}
    for package in ("numpy", "pandas", "scikit-learn", "lightgbm", "catboost", "openai"):
        try:
            metadata["library_versions"][package] = version(package)
        except PackageNotFoundError:
            metadata["library_versions"][package] = None
    metadata["source_sha256"] = source_hashes()
    metadata["target_distribution"] = (y.describe().to_dict() if task.task_type == "regression"
                                       else y.value_counts().to_dict())
    return clean(metadata)


def render_report(report: dict) -> str:
    esc = lambda v: html.escape(str(v))
    metadata = report.get("metadata", {})
    best = report.get("best") or {}
    checkpoints = [e for e in report.get("events", []) if e.get("event") == "checkpoint"]
    metric_value = best.get("metric_value")
    metric_text = f"{metric_value:.6f}" if isinstance(metric_value, (int, float)) else "—"
    cards = [("TRAIN / TEST", f"{metadata.get('train_rows', 0):,} / {metadata.get('test_rows', 0):,}"),
             ("BEST VALIDATION", f"{best.get('metric_name', metadata.get('metric', '—'))} · "
                                 f"{metric_text}"),
             ("ELAPSED", f"{report.get('elapsed_seconds', 0):.1f} s"),
             ("CHECKPOINTS", str(len(checkpoints)))]
    cards_html = "".join(f'<article><small>{esc(label)}</small><strong>{esc(value)}</strong></article>'
                         for label, value in cards)
    rows = []
    for event in report.get("events", []):
        kind = event.get("event", event.get("type", "experiment"))
        value = event.get("metric_value", event.get("score", ""))
        note = event.get("rationale", event.get("reason", event.get("error", event.get("stage", ""))))
        rows.append(f"<tr><td>{esc(event.get('elapsed_seconds', ''))}s</td><td>{esc(kind)}</td>"
                    f"<td>{esc(event.get('source', ''))}</td><td>{esc(value)}</td><td>{esc(event.get('status', ''))}</td><td>{esc(note)}</td></tr>")
    diagnostics = esc(json.dumps(best.get("diagnostics", {}), ensure_ascii=False, indent=2))
    config = esc(json.dumps({"features": best.get("features", {}), "model": best.get("model", {})},
                            ensure_ascii=False, indent=2))
    chart = ""
    if checkpoints:
        points = [float(c["metric_value"]) for c in checkpoints]
        lo, hi = min(points), max(points)
        span = max(hi - lo, 1e-9)
        lower = metadata.get("metric") in {"rmse", "mse", "mae", "mape", "rmsle", "logloss"}
        coords = []
        for i, value in enumerate(points):
            x = 35 + i * 930 / max(len(points) - 1, 1)
            y = 35 + ((value - lo) / span if lower else (hi - value) / span) * 140
            coords.append((x, y))
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
        circles = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5"><title>{esc(v)}</title></circle>'
                          for (x, y), v in zip(coords, points))
        labels = "".join(f'<text x="{x:.1f}" y="{min(202, y+26):.1f}" text-anchor="{("end" if i == len(coords)-1 and i else "start")}">{v:.3f}</text>'
                         for i, ((x,y),v) in enumerate(zip(coords, points)))
        chart = f'<svg viewBox="0 0 1000 210" role="img" aria-label="Best validation checkpoints">' \
                f'<path d="M35 185 H965" class="axis"/><polyline points="{path}"/>{circles}{labels}</svg>'
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>AutoResearch · {esc(metadata.get('task', 'Run'))}</title><style>
:root{{color-scheme:dark;font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#0d1016;color:#edf1f7}}
*{{box-sizing:border-box}}body{{margin:0 auto;max-width:1200px;padding:48px 28px}}header{{border-top:4px solid #f4434b;padding-top:24px}}
.eyebrow,small{{letter-spacing:.12em;color:#98a3b4;font-size:11px}}h1{{font-size:clamp(28px,5vw,52px);letter-spacing:-.04em;margin:12px 0}}
p{{color:#aeb8c7;line-height:1.7}}.status{{display:inline-block;background:#232c3b;border:1px solid #3c4b60;padding:6px 12px;border-radius:30px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin:32px 0}}
article,section{{background:#151b25;border:1px solid #283140;border-radius:14px;padding:22px}}strong{{display:block;font-size:22px;margin-top:12px;overflow-wrap:anywhere}}
section{{margin:16px 0}}h2{{font-size:18px;margin-top:0}}svg{{width:100%;max-height:210px}}polyline{{fill:none;stroke:#70e1bc;stroke-width:3}}circle{{fill:#70e1bc}}svg text{{fill:#b2c1d4;font-size:25px}}.axis{{stroke:#303c4d}}
table{{width:100%;border-collapse:collapse;font-size:13px}}td,th{{text-align:left;padding:12px 8px;border-bottom:1px solid #283140;vertical-align:top}}th{{color:#98a3b4;font-weight:500}}
.scroll{{overflow:auto}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;color:#bdd1e9;line-height:1.6;font-size:12px}}footer{{padding:20px 0;color:#748297;font-size:12px}}
</style><header><div class="eyebrow">UNBEATABLE HACKATHONERS / AUTONOMOUS ML LAB</div>
<h1>Исследование, которое можно проверить.</h1><p>{esc(metadata.get('task', 'Run'))} · {esc(metadata.get('type', ''))} · <span class="status">{esc(report.get('status'))}</span></p></header>
<div class="cards">{cards_html}</div><section><h2>Сохранённые улучшения</h2>{chart}<p>Метрика рассчитана на внутренней валидации. Качество скрытого теста и место в рейтинге неизвестны.</p></section>
<section><h2>Журнал решений</h2><div class="scroll"><table><thead><tr><th>Время</th><th>Событие</th><th>Источник</th><th>Метрика</th><th>Решение</th><th>Обоснование</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section><h2>Что модель поняла о своих ошибках</h2><pre>{diagnostics}</pre></section>
<section><h2>Воспроизводимый конфиг</h2><pre>{config}</pre></section>
<footer>Offline report · данные задачи не загружаются во внешние сервисы этим отчётом · seed 42</footer></html>'''
