"""Чтение задачи и запись сабмита.

Главная идея универсальности: мы не хардкодим ни имя таргета, ни тип задачи.
Всё вытягиваем из файлов, которые приходят с каждой задачей одинаковым набором
(train.csv, test.csv, sample_submission.csv, data_dictionary.csv). sample_submission
по сути сам сообщает нам, что от нас хотят: какая колонка-идентификатор и какой таргет.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

log = logging.getLogger("pipeline.data")

# Сколько уникальных значений в числовом таргете мы ещё готовы считать классами,
# а не непрерывной величиной. Выше порога — регрессия.
_MAX_CLASSES_FOR_NUMERIC_TARGET = 20


@dataclass
class TaskData:
    task_dir: Path
    train: pd.DataFrame
    test: pd.DataFrame
    sample_submission: pd.DataFrame
    data_dictionary: pd.DataFrame | None
    id_col: str
    target_col: str
    task_type: str          # "regression" | "multiclass"
    eval_metric: str        # "rmse" | "macro_f1"
    output_path: Path
    task_md: str = ""
    cat_cols: list[str] = field(default_factory=list)
    num_cols: list[str] = field(default_factory=list)

    @property
    def feature_cols(self) -> list[str]:
        return [c for c in self.train.columns if c not in (self.id_col, self.target_col)]


def _find(task_dir: Path, *names: str) -> Path | None:
    """Ищем файл по нескольким возможным именам, без учёта регистра."""
    wanted = {n.lower() for n in names}
    for p in task_dir.iterdir():
        if p.is_file() and p.name.lower() in wanted:
            return p
    return None


def _read_csv(path: Path) -> pd.DataFrame:
    # Кодировка и разделители зафиксированы в условии: UTF-8, запятая, точка.
    return pd.read_csv(path, encoding="utf-8")


def _resolve_output_path(task_dir: Path, task_md: str, sample_name: str) -> Path:
    """Куда писать предсказания.

    Приоритет: явный путь из переменной окружения (если платформа его задаёт),
    затем имя, упомянутое в task.md, иначе — соглашение submission.csv рядом с задачей.
    """
    import os

    env_path = os.environ.get("SUBMISSION_PATH")
    if env_path:
        return Path(env_path)

    # В тексте задачи иногда прямо сказано, как назвать файл ответа.
    m = re.search(r"([A-Za-z0-9_\-]+\.csv)", task_md)
    if m and "submission" in m.group(1).lower():
        return task_dir / m.group(1)

    return task_dir / "submission.csv"


def _pick_id_and_target(sample: pd.DataFrame, test: pd.DataFrame) -> tuple[str, str]:
    """Таргет — это колонка, которой нет в test (там её прячут). id — общая колонка."""
    sample_cols = list(sample.columns)
    test_cols = set(test.columns)

    target_candidates = [c for c in sample_cols if c not in test_cols]
    id_candidates = [c for c in sample_cols if c in test_cols]

    if len(target_candidates) == 1 and id_candidates:
        return id_candidates[0], target_candidates[0]

    # Запасной вариант, если что-то нестандартное: первая колонка — id, вторая — таргет.
    log.warning("Не удалось однозначно развести id/target по пересечению с test, беру по порядку")
    return sample_cols[0], sample_cols[1]


def _infer_task_type(train: pd.DataFrame, target: str, task_md: str) -> tuple[str, str]:
    """Регрессия или многоклассовая классификация.

    Сначала смотрим на сам таргет, потом подстраховываемся ключевыми словами из условия.
    """
    y = train[target].dropna()
    md = task_md.lower()

    said_regression = "регресс" in md
    said_classification = "классифик" in md

    if not pd.api.types.is_numeric_dtype(y):
        task_type = "multiclass"
    elif y.nunique() > _MAX_CLASSES_FOR_NUMERIC_TARGET:
        task_type = "regression"
    else:
        # Пограничный случай: чисел мало. Доверяем тексту задачи, по умолчанию — классы.
        if said_regression and not said_classification:
            task_type = "regression"
        else:
            task_type = "multiclass"

    # Текст задачи перебивает эвристику, если он однозначен.
    if said_regression and not said_classification:
        task_type = "regression"
    elif said_classification and not said_regression:
        task_type = "multiclass"

    metric = "rmse" if task_type == "regression" else "macro_f1"
    return task_type, metric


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
    task_path = Path(task_path).resolve()
    task_dir = task_path.parent if task_path.is_file() else task_path
    task_md = task_path.read_text(encoding="utf-8") if task_path.is_file() else ""

    train_p = _find(task_dir, "train.csv")
    test_p = _find(task_dir, "test.csv")
    sample_p = _find(task_dir, "sample_submission.csv")
    dict_p = _find(task_dir, "data_dictionary.csv")

    missing = [n for n, p in [("train.csv", train_p), ("test.csv", test_p),
                              ("sample_submission.csv", sample_p)] if p is None]
    if missing:
        raise FileNotFoundError(f"В папке задачи нет обязательных файлов: {missing} ({task_dir})")

    train = _read_csv(train_p)
    test = _read_csv(test_p)
    sample = _read_csv(sample_p)
    data_dict = _read_csv(dict_p) if dict_p else None

    id_col, target_col = _pick_id_and_target(sample, test)
    task_type, metric = _infer_task_type(train, target_col, task_md)

    feature_cols = [c for c in train.columns if c not in (id_col, target_col)]
    cat_cols, num_cols = _split_column_types(train, feature_cols)

    output_path = _resolve_output_path(task_dir, task_md, sample_p.name)

    log.info("Задача: тип=%s метрика=%s id=%s target=%s признаков=%d (кат=%d, числ=%d)",
             task_type, metric, id_col, target_col, len(feature_cols), len(cat_cols), len(num_cols))
    log.info("train=%d строк, test=%d строк, ответ пишем в %s",
             len(train), len(test), output_path.name)

    return TaskData(
        task_dir=task_dir, train=train, test=test, sample_submission=sample,
        data_dictionary=data_dict, id_col=id_col, target_col=target_col,
        task_type=task_type, eval_metric=metric, output_path=output_path,
        task_md=task_md, cat_cols=cat_cols, num_cols=num_cols,
    )


def write_submission(predictions, task: TaskData) -> Path:
    """Записать предсказания в формате sample_submission: ровно те же колонки и порядок id.

    predictions — массив/Series в порядке строк test. Выравниваем по id,
    чтобы точно совпасть с ожидаемым форматом независимо от сортировки.
    """
    out = pd.DataFrame({
        task.id_col: task.test[task.id_col].values,
        task.target_col: list(predictions),
    })

    # Порядок строк берём из sample_submission — так безопаснее для проверяющей системы.
    order = task.sample_submission[[task.id_col]].merge(out, on=task.id_col, how="left")

    # Подстраховка от пропусков после merge (если id вдруг не совпали) — заполним разумным дефолтом.
    if order[task.target_col].isna().any():
        if task.task_type == "regression":
            fill = pd.to_numeric(task.train[task.target_col], errors="coerce").median()
        else:
            fill = task.train[task.target_col].mode().iloc[0]
        order[task.target_col] = order[task.target_col].fillna(fill)
        log.warning("Часть id не совпала при merge, пропуски заполнены дефолтом")

    task.output_path.parent.mkdir(parents=True, exist_ok=True)
    order.to_csv(task.output_path, index=False, encoding="utf-8")
    log.info("Сабмит записан: %s (%d строк)", task.output_path, len(order))
    return task.output_path


def write_trivial_submission(task: TaskData) -> Path:
    """Самый тупой, но всегда валидный ответ: медиана для регрессии, мода для классов.

    Нужен как страховка — чтобы файл предсказаний существовал ещё до того,
    как мы начали обучать что-либо серьёзное.
    """
    if task.task_type == "regression":
        value = pd.to_numeric(task.train[task.target_col], errors="coerce").median()
    else:
        value = task.train[task.target_col].mode().iloc[0]
    return write_submission([value] * len(task.test), task)
