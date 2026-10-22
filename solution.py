"""Точка входа решения.

Платформа запускает этот файл так же, как референсный baseline.py:
путь к task.md приходит аргументом, доступ к модели — через переменные окружения
OPENAI_API_KEY / OPENAI_MODEL / OPENAI_BASE_URL.

Логика сдачи выстроена «от страховки к апсайду», чтобы ни при каком сбое не остаться
без ответа:

  Этап 0. Пишем тривиальный, но валидный сабмит (медиана/мода) — файл существует сразу.
  Этап 1. Детерминированное ядро на бустинге → перезаписываем сабмит. Это гарантированный
          пол по баллам: оно уверенно бьёт бейзлайн на любой задаче.
  Этап 2. Цикл AutoResearch с LLM → перезаписываем сабмит, только если побили холдаут.

Каждый этап обёрнут так, что падение на нём оставляет лучший предыдущий результат.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stderr,
)
log = logging.getLogger("solution")

# Локально ключ лежит в .env рядом с solution.py. На платформе переменные уже заданы
# окружением — override=False гарантирует, что их ничто не перебьёт.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env", override=False)
except Exception:
    pass

# Общий лимит времени на задачу. На платформе — 3 часа; оставляем буфер на финальную запись.
TIME_BUDGET_SECONDS = int(os.environ.get("TIME_BUDGET_SECONDS", 3 * 3600))
TIME_BUFFER_SECONDS = int(os.environ.get("TIME_BUFFER_SECONDS", 300))
# Потолок токенов на одну задачу. Нужен, чтобы не выжечь дневной лимит команды.
LLM_TOKEN_BUDGET = int(os.environ.get("LLM_TOKEN_BUDGET", 200_000))


def main(task_arg: str) -> int:
    started = time.monotonic()
    deadline = started + TIME_BUDGET_SECONDS - TIME_BUFFER_SECONDS

    def seconds_left() -> float:
        return deadline - time.monotonic()

    # --- Этап 0: разобрать задачу и сразу положить страховочный ответ ---
    from pipeline.data import discover, write_submission, write_trivial_submission

    task = discover(Path(task_arg))
    write_trivial_submission(task)

    # --- Этап 1: детерминированное ядро ---
    from pipeline.model import HoldoutEvaluator, default_configs

    core_eval = None
    evaluator = None
    try:
        evaluator = HoldoutEvaluator(task)
        feat0, model0 = default_configs(task.task_type, task.eval_metric)
        core_eval = evaluator.evaluate(feat0, model0)
        log.info("Ядро на CV (%d фолдов, %.0f c): %s = %.4f", len(core_eval.fold_scores),
                 core_eval.seconds, core_eval.metric_name, core_eval.metric_value)
        preds = core_eval.predict_test(task.test)
        write_submission(preds, task)
        log.info("Этап 1 готов, валидный сабмит от ядра записан")
    except Exception:
        log.exception("Ядро упало — остаёмся на тривиальном сабмите")

    # --- Этап 2: AutoResearch ---
    if seconds_left() <= 0:
        log.info("Времени на исследование не осталось, сдаём результат ядра")
        return 0

    try:
        from agent.llm import LLMClient, TokenBudget
        from agent.research import AutoResearch

        budget = TokenBudget(LLM_TOKEN_BUDGET)
        llm = LLMClient(budget)

        # Предсказание test делают уже обученные фолдовые модели, дообучать ничего не надо,
        # так что цикл может работать прямо до deadline (в нём уже есть буфер на запись).
        research = AutoResearch(task, llm, seconds_left=seconds_left,
                                evaluator=evaluator, base_eval=core_eval)
        state = research.run()

        core_value = core_eval.metric_value if core_eval else None
        if state.best_eval is not None and state.best_eval is not core_eval:
            preds = state.best_eval.predict_test(task.test)
            write_submission(preds, task)
            msg = f"{state.best_eval.metric_name} = {state.best_eval.metric_value:.4f}"
            if core_value is not None:
                msg += f" (ядро было {core_value:.4f})"
            log.info("Этап 2 готов, финальный сабмит от AutoResearch: %s", msg)
        else:
            log.info("AutoResearch не превзошёл ядро, оставляю сабмит ядра")
        log.info("Потрачено токенов: %d из %d", budget.used, budget.max_tokens)
    except Exception:
        log.exception("AutoResearch упал — сдаём результат ядра")

    log.info("Готово за %.0f c, ответ: %s", time.monotonic() - started, task.output_path)
    return 0


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "task.md"
    sys.exit(main(arg))
