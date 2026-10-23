"""Чтение задачи и запись сабмита.

Главная идея универсальности: мы не хардкодим ни имя таргета, ни тип задачи, ни метрику.
Всё вытягиваем из файлов, которые приходят с каждой задачей одинаковым набором
(task.md, train.csv, test.csv, sample_submission.csv, data_dictionary.csv):

  * таргет — колонка, которая есть в train, но спрятана в test;
  * sample_submission сообщает формат ответа: метки, одна вероятность или вероятность
    на каждый класс;
  * метрику и тип задачи берём из текста task.md — скрытые задачи могут оцениваться
    не RMSE и не Macro F1, и модель должна оптимизировать именно то, что будут считать.
"""

from __future__ import annotations

import logging
import tempfile
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

log = logging.getLogger("pipeline.data")

# Сколько уникальных значений в числовом таргете мы ещё готовы считать классами,
# а не непрерывной величиной. Выше порога — регрессия.
_MAX_CLASSES_FOR_NUMERIC_TARGET = 20

# (метрика, тип задачи, регулярное выражение). Ищем в тексте задачи без учёта регистра.
# Если в одной строке упомянуто несколько метрик, побеждает упомянутая раньше —
# «Основная метрика: Macro F1. Accuracy и Weighted F1 — справочные» даёт macro_f1.
_METRIC_PATTERNS = [
    ("rmsle", "regression", r"\brmsle\b|root mean squared log"),
    ("rmse", "regression", r"\brmse\b|root mean squared? error|корень из среднеквадратичн"),
    ("mse", "regression", r"\bmse\b|mean squared error|среднеквадратичн\w* ошибк"),
    ("mae", "regression", r"\bmae\b|mean absolute error|средн\w* абсолютн\w* ошибк"),
    ("mape", "regression", r"\bmape\b|percentage error|процентн\w* ошибк"),
    ("r2", "regression", r"\br2\b|\br\^2\b|r²|коэффициент детерминации"),
    ("average_precision", "multiclass", r"average[\s_-]*precision(?:[\s_-]*score)?|\bap\b|средн\w*\s+точност"),
    ("pr_auc", "multiclass", r"\bpr[\s_-]*auc\b|\bauc[\s_-]*pr\b|precision[\s_-]*recall[\s_-]*auc"),
    ("roc_auc", "multiclass", r"roc[\s_-]*auc|\bauc\b|\bgini\b|джини"),
    ("logloss", "multiclass", r"log[\s_-]*loss|кросс[\s-]*энтропи|cross[\s_-]*entropy"),
    ("macro_f1", "multiclass", r"macro[\s_-]*f1|f1[\s_-]*macro|макро[\s_-]*f1"),
    ("micro_f1", "multiclass", r"micro[\s_-]*f1|f1[\s_-]*micro|микро[\s_-]*f1"),
    ("weighted_f1", "multiclass", r"weighted[\s_-]*f1|f1[\s_-]*weighted|взвешенн\w*\s+f1"),
    ("f1", "multiclass", r"\bf1\b|f-?мер[аы]|f[\s_-]?score"),
    ("balanced_accuracy", "multiclass", r"balanced[\s_-]*accuracy|сбалансированн\w*\s+точност"),
    ("accuracy", "multiclass", r"\baccuracy\b|доля правильных"),
]
# Метрики, которым нужны вероятности, а не метки.
PROBA_METRICS = {"roc_auc", "logloss", "average_precision", "pr_auc"}
_POSITIVE_LABELS = {"1", "1.0", "true", "yes", "да", "positive", "pos"}
_REQUIRED_INPUTS = ("train.csv", "test.csv", "sample_submission.csv")
_INPUT_NAMES = (*_REQUIRED_INPUTS, "data_dictionary.csv")


@dataclass
class TaskData:
    task_dir: Path
    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    data_dictionary: pd.DataFrame | None
    id_col: str
    target_col: str
    task_type: str          # "regression" | "multiclass" (двухклассовая — частный случай)
    eval_metric: str        # см. _METRIC_PATTERNS
    output_path: Path
    task_md: str = ""
    cat_cols: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)
    needs_proba: bool = False                 # писать в ответ вероятности, а не метки
    output_cols: list[str] = field(default_factory=list)  # колонки ответа кроме id

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in self.train.columns if c not in (self.id_col, self.target_col)]


def positive_class(classes) -> object:
    """Какой класс считать положительным в бинарной задаче: «1/yes/true», иначе последний по порядку."""
    for c in classes:
        if str(c).strip().lower() in _POSITIVE_LABELS:
            return c
    return sorted(classes, key=str)[-1]


def _find(task_dir: Path, *names: str) -> Path | None:
    """Ищем файл по нескольким возможным именам, без учёта регистра."""
    wanted = {n.lower() for n in names}
    matches = [p for p in task_dir.iterdir() if p.is_file() and p.name.lower() in wanted]
    if len(matches) > 1:
        raise ValueError(f"Неоднозначные имена CSV в каталоге {task_dir}: {sorted(p.name for p in matches)}")
    return matches[0] if matches else None


def _csv_mentions(task_md: str) -> list[str]:
    """Extract literal CSV references, preserving spaces inside Markdown paths.

    Markdown is data, not executable configuration. Only the four input
    basenames are considered later; there is no recursive filesystem search.
    Mask structured references before scanning bare tokens so a path such as
    ``data files/train.csv`` is not also interpreted as ``files/train.csv``.
    """
    mentions, spans = [], []
    patterns = (r"`([^`\r\n]+)`", r"\]\(\s*(<[^>\r\n]+>|[^\s)\r\n]+)(?:\s+[^)\r\n]*)?\)")
    for pattern in patterns:
        for match in re.finditer(pattern, task_md):
            value = match.group(1).strip().strip("<>")
            if ".csv" in value.lower():
                mentions.append(value)
                spans.append(match.span())
    remaining = list(task_md)
    for start, end in spans:
        remaining[start:end] = " " * (end - start)
    mentions.extend(re.findall(r"[^\s`\"'<>()\[\]]+\.csv(?:[?#][^\s`\"'<>()\[\]]*)?",
                               "".join(remaining), flags=re.IGNORECASE))
    return list(dict.fromkeys(mentions))


def _contained_input(path: Path, root: Path) -> Path:
    """Keep the task-relative name, allowing organizer-provided data symlinks.

    The platform may mount data elsewhere and expose canonical input names as
    links. Containment applies to the literal task path, not its physical target.
    Resolved input paths are still used below to prevent output/input collisions.
    """
    absolute = Path(os.path.abspath(path))
    if not absolute.is_relative_to(root):
        raise ValueError("Путь входного CSV выходит за каталог задачи")
    return absolute


def resolve_input_paths(task_dir: Path, task_md: str) -> dict[str, Path]:
    """Select one complete input layout inside the task's directory.

    The participant archive has flat CSVs despite stale nested paths in its
    Markdown, so a complete flat layout has priority. Otherwise all required
    files must be explicitly referenced in one directory. Never combine files
    from different layouts, accept external path references, or search recursively.
    Existing data symlinks may point to a separate platform-provided mount.
    """
    root = Path(task_dir).resolve()

    def files_in(directory):
        return {name: path for name in _INPUT_NAMES if (path := _find(directory, name)) is not None}

    flat = files_in(root)
    if all(name in flat for name in _REQUIRED_INPUTS):
        return {name: _contained_input(path, root) for name, path in flat.items()}

    directories: dict[Path, set[str]] = {}
    for raw in _csv_mentions(task_md):
        # Backslashes are not separators on the Linux platform. Reject Windows
        # or escaped paths rather than silently resolving a different file.
        normalized = raw.replace("\\", "/")
        try:
            parsed = urlsplit(normalized)
        except ValueError as error:
            raise ValueError("Некорректный путь входного CSV в task.md") from error
        name = PurePosixPath(parsed.path).name.lower()
        if name not in _INPUT_NAMES:
            continue
        relative = PurePosixPath(normalized)
        if (parsed.scheme or parsed.netloc or parsed.query or parsed.fragment
                or relative.is_absolute() or "\\" in raw or ".." in relative.parts
                or normalized.startswith("~")):
            raise ValueError("Входные CSV в task.md должны иметь безопасные относительные пути внутри задачи")
        candidate = _contained_input(root.joinpath(*relative.parts), root)
        directories.setdefault(candidate.parent, set()).add(name)

    layouts = []
    for directory, mentioned in directories.items():
        if not all(name in mentioned for name in _REQUIRED_INPUTS) or not directory.is_dir():
            continue
        files = files_in(directory)
        if all(name in files for name in _REQUIRED_INPUTS):
            layouts.append({name: _contained_input(path, root) for name, path in files.items()})
    if len(layouts) > 1:
        raise ValueError("В task.md указано несколько полных наборов входных CSV; каталог неоднозначен")
    if layouts:
        return layouts[0]
    missing = [name for name in _REQUIRED_INPUTS if name not in flat]
    raise FileNotFoundError(
        f"В папке задачи нет обязательных файлов: {missing} ({root}); "
        "в task.md также не указан полный набор CSV в одном каталоге"
    )


def _read_csv(path: Path) -> pd.DataFrame:
    # Кодировка и разделители зафиксированы в условии: UTF-8, запятая, точка.
    return pd.read_csv(path, encoding="utf-8")


def _preserve_id_columns(tables: tuple[tuple[Path, pd.DataFrame], ...], id_col: str) -> None:
    """Recover literal identifiers if CSV type inference changed any of them.

    Features and targets retain their normal inferred types. Plain integer IDs
    keep the previous numeric representation, but ``01``/``1``, literal ``NA``
    and large or specially formatted numbers must remain distinct CSV values.
    Restore every available ID column together before validating membership.
    """
    recovered = []
    changed = False
    for path, frame in tables:
        if id_col not in frame:
            continue
        raw = pd.read_csv(path, encoding="utf-8", usecols=[id_col],
                          dtype={id_col: "string"}, keep_default_na=False)[id_col]
        changed = (changed or not frame[id_col].astype("string").equals(raw)
                   or frame[id_col].nunique(dropna=False) != raw.nunique(dropna=False))
        recovered.append((frame, raw))
    if changed:
        for frame, raw in recovered:
            frame[id_col] = raw


def _resolve_output_path(task_dir: Path, task_md: str, sample_name: str) -> Path:
    """The platform contract fixes submission.csv beside task.md.

    Retain an explicit environment override for local tools. Filenames in task
    prose (including old examples) must not redirect the platform's output.
    """
    env_path = os.environ.get("SUBMISSION_PATH")
    if env_path:
        return Path(env_path)

    return task_dir / "submission.csv"


def _pick_id_and_target(train: pd.DataFrame, test: pd.DataFrame,
                        sample: pd.DataFrame) -> tuple[str, str, list[str]]:
    """id — общая колонка sample и test. Таргет — колонка train, которой нет в test.

    Возвращаем ещё колонки ответа из sample_submission: обычно это одна колонка с именем
    таргета, но для вероятностных метрик бывает по колонке на класс.
    """
    sample_cols = list(sample.columns)
    test_cols = set(test.columns)

    id_candidates = [c for c in sample_cols if c in test_cols]
    id_col = id_candidates[0] if id_candidates else sample_cols[0]
    output_cols = [c for c in sample_cols if c != id_col]

    hidden = [c for c in train.columns if c not in test_cols and c != id_col]
    if len(hidden) == 1:
        target = hidden[0]
    elif len(output_cols) == 1 and output_cols[0] in train.columns:
        target = output_cols[0]
    else:
        log.warning("Не удалось однозначно найти таргет (кандидаты %s), беру по sample_submission", hidden)
        target = next((c for c in output_cols if c in train.columns), hidden[0] if hidden else output_cols[0])
    return id_col, target, output_cols


def _detect_metric(task_md: str) -> str | None:
    """Найти метрику в тексте задачи. Строки про «основную» метрику важнее остальных."""
    lines = task_md.lower().splitlines()
    main_re = r"основн|primary|main|целев"
    tiers = [
        # «Справочно: accuracy. Основная метрика: logloss» — смотрим только после слова «основная».
        [ln[re.search(main_re, ln).start():] for ln in lines
         if re.search(main_re, ln) and re.search(r"метрик|metric", ln)],
        [ln for ln in lines if re.search(r"метрик|metric|оценива|scor", ln)],
        lines,
    ]
    for tier in tiers:
        for line in tier:
            found = []
            for order, (name, _, pattern) in enumerate(_METRIC_PATTERNS):
                m = re.search(pattern, line)
                if m:
                    found.append((m.start(), order, name))
            if found:
                return min(found)[2]
    return None


def _infer_task(train: pd.DataFrame, target: str, task_md: str,
                sample: pd.DataFrame, output_cols: list[str]) -> tuple[str, str, bool]:
    """Тип задачи, метрика и нужны ли вероятности.

    Порядок доверия: явная метрика в тексте → ключевые слова → сам таргет.
    Метрика надёжнее слов: «логистическая регрессия» в тексте не делает задачу регрессией.
    """
    y = train[target].dropna()
    md = task_md.lower()
    metric = _detect_metric(task_md)

    if metric is not None:
        task_type = next(t for n, t, _ in _METRIC_PATTERNS if n == metric)
    else:
        said_regression = "регресс" in md or "regression" in md
        said_classification = "классифик" in md or "classif" in md
        if said_regression and not said_classification:
            task_type = "regression"
        elif said_classification and not said_regression:
            task_type = "multiclass"
        elif not pd.api.types.is_numeric_dtype(y) or y.nunique() <= _MAX_CLASSES_FOR_NUMERIC_TARGET:
            task_type = "multiclass"
        else:
            task_type = "regression"

    # Метрика из текста могла оказаться регрессионной при явно категориальном таргете —
    # данным верим больше.
    if task_type == "regression" and not pd.api.types.is_numeric_dtype(y):
        log.warning("Метрика %s регрессионная, но таргет нечисловой — считаю классификацией", metric)
        task_type, metric = "multiclass", None

    # Формат ответа: дробные значения в sample_submission или по колонке на класс — вероятности.
    proba_by_format = False
    if task_type == "multiclass":
        if len(output_cols) > 1:
            proba_by_format = True
        else:
            s = pd.to_numeric(sample[output_cols[0]], errors="coerce")
            frac = s.notna().all() and s.between(0, 1).all() and (s % 1 != 0).any()
            proba_by_format = bool(frac)

    if metric is None:
        if task_type == "regression":
            metric = "rmse"
        elif proba_by_format:
            metric = "roc_auc" if y.nunique() == 2 else "logloss"
        else:
            metric = "macro_f1"

    needs_proba = metric in PROBA_METRICS or proba_by_format
    return task_type, metric, needs_proba


def _split_column_types(train: pd.DataFrame, feature_cols: list[str]) -> tuple[list[str], list[str]]:
    cat, num = [], []
    for c in feature_cols:
        if pd.api.types.is_numeric_dtype(train[c]):
            num.append(c)
        else:
            cat.append(c)
    return cat, num


def discover(task_path: Path) -> TaskData:
    """Собрать всё о задаче из её папки. task_path — путь к task.md (или к папке)."""
    # The platform may provide task.md as a symlink, just like its CSVs. The
    # logical task directory remains the runtime folder where the script runs.
    task_path = Path(task_path).absolute()
    task_dir = task_path.parent if task_path.is_file() else task_path
    task_md_path = task_path if task_path.is_file() else task_dir / "task.md"
    task_md = task_md_path.read_text(encoding="utf-8") if task_md_path.is_file() else ""

    inputs = resolve_input_paths(task_dir, task_md)
    train_p, test_p, sample_p = (inputs[name] for name in _REQUIRED_INPUTS)
    dict_p = inputs.get("data_dictionary.csv")

    train = _read_csv(train_p)
    test = _read_csv(test_p)
    sample = _read_csv(sample_p)
    data_dict = _read_csv(dict_p) if dict_p else None

    id_col, target_col, output_cols = _pick_id_and_target(train, test, sample)
    if train.empty or test.empty or sample.empty:
        raise ValueError("train, test и sample_submission должны содержать строки")
    if target_col not in train or not output_cols:
        raise ValueError("Не удалось определить таргет и формат ответа")
    if id_col not in test or id_col not in sample:
        raise ValueError("Идентификатор отсутствует в test или sample_submission")
    _preserve_id_columns(((train_p, train), (test_p, test), (sample_p, sample)), id_col)
    for frame in (test, sample):
        if frame[id_col].isna().any() or frame[id_col].astype("string").str.strip().eq("").any():
            raise ValueError("Пустые идентификаторы и идентификаторы из пробелов недопустимы")
    if test[id_col].duplicated().any() or sample[id_col].duplicated().any():
        raise ValueError("Идентификаторы test/sample_submission должны быть уникальными")
    if len(test) != len(sample) or set(test[id_col]) != set(sample[id_col]):
        raise ValueError("Идентификаторы sample_submission не совпадают с test")
    train = train[train[target_col].notna()].reset_index(drop=True)
    if len(train) < 2:
        raise ValueError("Для обучения нужно не менее двух непустых таргетов")
    task_type, metric, needs_proba = _infer_task(train, target_col, task_md, sample, output_cols)
    if metric == "rmsle" and (train[target_col] < 0).any():
        raise ValueError("RMSLE requires nonnegative target values")

    feature_cols = [c for c in train.columns if c not in (id_col, target_col) and c in test.columns]
    cat_cols, num_cols = _split_column_types(train, feature_cols)

    output_path = _resolve_output_path(task_dir, task_md, sample_p.name).resolve()
    input_paths = [p.resolve() for p in (train_p, test_p, sample_p, dict_p) if p is not None]
    if output_path in input_paths:
        raise ValueError("Путь ответа совпадает с входными данными; перезапись запрещена")

    log.info("Задача: тип=%s метрика=%s%s id=%s target=%s признаков=%d (кат=%d, числ=%d)",
             task_type, metric, " (вероятности)" if needs_proba else "", id_col, target_col,
             len(feature_cols), len(cat_cols), len(num_cols))
    log.info("train=%d строк, test=%d строк, ответ пишем в %s",
             len(train), len(test), output_path.name)

    task = TaskData(
        task_dir=task_dir, train=train, test=test, sample_submission=sample,
        data_dictionary=data_dict, id_col=id_col, target_col=target_col,
        task_type=task_type, eval_metric=metric, output_path=output_path,
        task_md=task_md, cat_cols=cat_cols, num_cols=num_cols,
        needs_proba=needs_proba, output_cols=output_cols,
    )
    # Признаки, которых нет в test, модели бесполезны (их нечем будет заполнить).
    extra = [c for c in train.columns if c not in test.columns and c not in (id_col, target_col)]
    if extra:
        log.warning("Колонки есть только в train, игнорирую: %s", extra)
        task.train = train.drop(columns=extra)
    return task


def _format_output(predictions, task: TaskData) -> pd.DataFrame:
    """Превратить предсказания в колонки ответа по формату sample_submission.

    predictions — значения/метки (1D) или матрица вероятностей (2D, колонки = классы
    в порядке sorted(str)), как её отдаёт pipeline.model.
    """
    preds = np.asarray(predictions, dtype=object if np.ndim(predictions) == 1 else float)
    if preds.ndim == 1:
        return pd.DataFrame({task.output_cols[0] if task.output_cols else task.target_col: preds})

    classes = sorted(task.train[task.target_col].astype("string").unique().tolist())
    if len(task.output_cols) > 1:
        # По колонке на класс: сопоставляем имена колонок с метками классов как строки.
        pos = {str(c): i for i, c in enumerate(classes)}
        out = {}
        for col in task.output_cols:
            out[col] = preds[:, pos[str(col)]] if str(col) in pos else 0.0
        return pd.DataFrame(out)
    # Одна колонка вероятности — вероятность положительного класса.
    return pd.DataFrame({task.output_cols[0]: preds[:, classes.index(positive_class(classes))]})


def _cast_like_train(values: pd.Series, task: TaskData) -> pd.Series:
    """Метки классов приходят строками; если в train таргет числовой — вернуть числа."""
    if task.task_type != "multiclass" or task.needs_proba:
        return values
    if pd.api.types.is_numeric_dtype(task.train[task.target_col]):
        num = pd.to_numeric(values, errors="coerce")
        if num.notna().all():
            if pd.api.types.is_integer_dtype(task.train[task.target_col]):
                return num.round().astype("int64")
            return num
    return values


def write_submission(predictions, task: TaskData) -> Path:
    """Проверить контракт и атомарно заменить ответ. При ошибке старый файл цел."""
    preds = np.asarray(predictions)
    if preds.ndim not in (1, 2) or len(preds) != len(task.test):
        raise ValueError("Число предсказаний не совпадает с test или неверна размерность")
    if preds.ndim == 2:
        n_classes = task.train[task.target_col].nunique()
        if preds.shape[1] != n_classes or not task.needs_proba:
            raise ValueError("Неверная форма вероятностей")
    out = _format_output(preds, task)
    if set(out.columns) != set(task.output_cols):
        raise ValueError("Колонки предсказаний не совпадают с шаблоном")
    for col in task.output_cols:
        out[col] = _cast_like_train(out[col], task)
        if out[col].isna().any():
            raise ValueError("Пропуски в предсказаниях недопустимы")
        if task.task_type == "regression" or task.needs_proba:
            values = pd.to_numeric(out[col], errors="raise").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError("Предсказания должны быть конечными числами")
            if task.eval_metric == "rmsle" and task.task_type == "regression":
                values = np.maximum(values, 0.0)
            if task.needs_proba and ((values < 0).any() or (values > 1).any()):
                raise ValueError("Вероятности должны лежать в [0,1]")
            out[col] = values
        else:
            allowed = set(task.train[task.target_col].astype(str))
            if not out[col].astype(str).isin(allowed).all():
                raise ValueError("Предсказан неизвестный класс")
    if task.needs_proba and len(task.output_cols) > 1:
        if not np.allclose(out[task.output_cols].sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Вероятности классов должны суммироваться в 1")
    out.insert(0, task.id_col, task.test[task.id_col].values)
    # Официальный контракт требует порядок test. Шаблон определяет имена и порядок колонок.
    out = out[list(task.sample_submission.columns)]
    task.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".tmp", prefix=".submission-",
                                         dir=task.output_path.parent, encoding="utf-8", delete=False) as f:
            temporary = Path(f.name)
            out.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, task.output_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    log.info("Сабмит записан: %s (%d строк)", task.output_path, len(out))
    return task.output_path


def write_trivial_submission(task: TaskData) -> Path:
    """Самый тупой, но всегда валидный ответ: медиана для регрессии, мода или доли классов.

    Нужен как страховка — чтобы файл предсказаний существовал ещё до того,
    как мы начали обучать что-либо серьёзное.
    """
    y = task.train[task.target_col]
    if task.task_type == "regression":
        value = (pd.to_numeric(y, errors="coerce").median() if task.eval_metric in {"mae", "mape"}
                 else pd.to_numeric(y, errors="coerce").mean())
        return write_submission([value] * len(task.test), task)
    if task.needs_proba:
        classes = sorted(y.astype("string").unique().tolist())
        freq = y.astype("string").value_counts(normalize=True)
        row = np.array([freq.get(c, 0.0) for c in classes])
        return write_submission(np.tile(row, (len(task.test), 1)), task)
    return write_submission([str(y.astype("string").mode().iloc[0])] * len(task.test), task)
