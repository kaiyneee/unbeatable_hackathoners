"""Доступ к языковой модели и учёт её расхода.

Платформа даёт OpenAI-совместимый эндпоинт (на хакатоне это Qwen). Ключ, модель
и адрес приходят из переменных окружения — ничего не хардкодим, тот же код работает
и локально, и в контейнере.

Два режима:
  * live — реальные вызовы Qwen;
  * mock — заранее заготовленные гипотезы, без сети и без расхода токенов.
Мок нужен, чтобы отлаживать всю петлю AutoResearch, не трогая дневной лимит в 600 ₽.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time

log = logging.getLogger("agent.llm")

# Сколько раз повторяем один запрос к модели и после скольких неудачных запросов подряд
# перестаём ходить в сеть до конца прогона.
_RETRIES_PER_CALL = 2
_MAX_CONSECUTIVE_FAILURES = 3


class TokenBudget:
    """Простой счётчик токенов с мягким потолком.

    Когда потолок исчерпан, агент просто перестаёт обращаться к модели и
    остаётся на лучшем найденном решении — ничего не ломается.
    """

    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.used = 0

    def add(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.used += int(prompt_tokens) + int(completion_tokens)

    @property
    def exhausted(self) -> bool:
        return self.used >= self.max_tokens

    @property
    def left(self) -> int:
        return max(0, self.max_tokens - self.used)


# Набор осмысленных гипотез для мок-режима. Каждая — это дифф к текущему конфигу.
# В live-режиме ровно такие же по форме диффы будет присылать Qwen. Этот же список —
# запасной: если модель недоступна или бюджет кончился, берём гипотезы отсюда.
_MOCK_HYPOTHESES = [
    {"rationale": "Target-кодирование категорий обычно сильнее порядкового на табличных данных",
     "changes": {"features": {"cat_encoding": "target"}}},
    {"rationale": "Лог-преобразование скошенных признаков стабилизирует бустинг",
     "changes": {"features": {"log_skew": True}}},
    {"rationale": "Схлопывание редких категорий снижает переобучение на шумных уровнях",
     "changes": {"features": {"rare_threshold": 0.01}}},
    {"rationale": "Меньше learning_rate при большем числе деревьев часто улучшает обобщение",
     "changes": {"model": {"learning_rate": 0.03, "n_estimators": 1200}}},
    {"rationale": "Больше листьев повышает ёмкость модели на крупной выборке",
     "changes": {"model": {"num_leaves": 127}}},
    {"rationale": "Обрезка выбросов по квантилю уменьшает влияние хвостов на RMSE",
     "changes": {"features": {"clip_quantile": 0.01}}},
    {"rationale": "Count-кодирование как альтернатива, если target-кодирование переобучилось",
     "changes": {"features": {"cat_encoding": "count"}}},
    {"rationale": "Сильнее регуляризация, чтобы не переобучаться на холдаут",
     "changes": {"model": {"reg_lambda": 5.0, "min_child_samples": 50}}},
    {"rationale": "Балансировка классов обычно поднимает Macro F1 на редких классах",
     "changes": {"model": {"class_weight": "balanced"}}},
    {"rationale": "Меньше признаков на дерево — больше разнообразия деревьев",
     "changes": {"model": {"colsample_bytree": 0.6}}},
    {"rationale": "Меньше листьев — проще модель, если данных немного",
     "changes": {"model": {"num_leaves": 31}}},
    {"rationale": "Обучение на log1p(y) помогает при скошенном положительном таргете",
     "changes": {"model": {"target_transform": "log1p"}}},
    {"rationale": "Huber-потери устойчивее к выбросам в таргете",
     "changes": {"model": {"objective": "huber"}}},
]


SYSTEM_PROMPT = (
    "Ты ML-исследователь внутри автономного агента. Тебе дают сводку по табличной "
    "задаче, текущий лучший результат на валидации и список уже проверенных гипотез. "
    "Твоя задача — предложить РОВНО ОДНУ следующую гипотезу, которая может улучшить метрику. "
    "Отвечай только JSON-объектом вида "
    '{\"rationale\": \"...\", \"changes\": {\"features\": {...}, \"model\": {...}}}. '
    "Меняй только те ключи, которые реально хочешь поменять, и только из перечисленных в "
    "описании пространства конфигов — остальные будут проигнорированы. "
    "Не повторяй уже проверенные гипотезы."
)


class LLMClient:
    def __init__(self, budget: TokenBudget, mode: str | None = None):
        self.budget = budget
        self.mode = mode or os.environ.get("LLM_MODE", "")
        self._mock_i = 0
        self._client = None
        self._model = os.environ.get("OPENAI_MODEL", "")
        self._failures = 0

        if not self.mode:
            # Автоопределение: есть ключ и имя модели — работаем вживую, иначе мок.
            live = os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_MODEL")
            self.mode = "live" if live else "mock"

        if self.mode == "live":
            try:
                from openai import OpenAI
                self._client = OpenAI(
                    api_key=os.environ["OPENAI_API_KEY"],
                    base_url=os.environ.get("OPENAI_BASE_URL") or None,
                    timeout=60, max_retries=1,  # свои повторы ниже, SDK-шные не множим
                )
            except Exception as e:
                log.warning("Не удалось поднять OpenAI-клиент (%s), перехожу в мок-режим", e)
                self.mode = "mock"

        log.info("LLM режим: %s, лимит токенов: %d", self.mode, self.budget.max_tokens)

    def propose(self, context: str) -> dict | None:
        """Вернуть одну гипотезу как dict, либо None, если гипотез больше нет совсем.

        Сбой одного запроса не останавливает исследование: на этой итерации берём
        запасную гипотезу, а после нескольких сбоев подряд перестаём ходить в сеть.
        """
        if self.mode == "live" and not self.budget.exhausted:
            hyp = self._propose_live(context)
            if hyp is not None:
                self._failures = 0
                return hyp
            self._failures += 1
            if self._failures >= _MAX_CONSECUTIVE_FAILURES:
                log.warning("Модель не ответила %d раз подряд, дальше только запасные гипотезы",
                            self._failures)
                self.mode = "fallback"
        elif self.mode == "live":
            log.info("Бюджет токенов исчерпан, дальше только запасные гипотезы")
            self.mode = "fallback"
        return self._propose_mock()

    def _propose_mock(self) -> dict | None:
        if self._mock_i >= len(_MOCK_HYPOTHESES):
            return None
        h = _MOCK_HYPOTHESES[self._mock_i]
        self._mock_i += 1
        if self.mode == "mock":
            # Условно считаем расход, чтобы вести себя как live и упираться в лимит в тестах.
            self.budget.add(300, 80)
        return h

    def _propose_live(self, context: str) -> dict | None:
        for attempt in range(1, _RETRIES_PER_CALL + 1):
            if self.budget.exhausted:
                return None
            try:
                resp = self._client.chat.completions.create(
                    model=self._model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": context},
                    ],
                    temperature=0.4,
                )
                usage = resp.usage
                if usage:
                    self.budget.add(usage.prompt_tokens, usage.completion_tokens)
                content = resp.choices[0].message.content or ""
                hyp = _extract_json(content)
                if hyp is not None:
                    return hyp
                log.warning("Ответ модели не разобрался как JSON (попытка %d): %.200s", attempt, content)
            except Exception as e:
                log.warning("Запрос к модели не удался (попытка %d): %s", attempt, e)
                time.sleep(2 ** attempt)
        return None


def _extract_json(text: str) -> dict | None:
    """Достать JSON из ответа модели, даже если он завёрнут в ```json ... ``` или пояснения."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fence.group(1) if fence else None
    if candidate is None:
        brace = re.search(r"\{.*\}", text, re.DOTALL)
        candidate = brace.group(0) if brace else None
    if candidate is None:
        return None
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        return None
