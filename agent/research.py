"""Цикл AutoResearch.

По сути это и есть «агент-исследователь» из кейса, только с жёсткой страховкой:
лучший результат всегда определяется честной проверкой на отложенной выборке,
а не словами модели. Поэтому агент физически не может сделать хуже стартового
ядра — только лучше. Это же наш ответ на риск «агент подгоняется под метрику»:
решение о принятии гипотезы принимает код, а не LLM.
"""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pipeline.model import EvalResult, HoldoutEvaluator, default_configs

log = logging.getLogger("agent.research")


@dataclass
class ResearchState:
    best_score: float
    best_feat: dict
    best_model: dict
    best_eval: EvalResult
    history: list[dict] = field(default_factory=list)


def _data_summary(task) -> str:
    """Короткая сводка по данным для модели. Держим компактной — это экономит токены."""
    tr = task.train
    y = tr[task.target_col]
    lines = [
        f"Тип задачи: {task.task_type}, метрика: {task.eval_metric}.",
        f"Строк train: {len(tr)}, признаков: {len(task.feature_cols)} "
        f"(числовых: {len(task.num_cols)}, категориальных: {len(task.cat_cols)}).",
    ]
    if task.task_type == "regression":
        yn = pd.to_numeric(y, errors="coerce")
        lines.append(f"Таргет: min={yn.min():.3g}, median={yn.median():.3g}, "
                     f"max={yn.max():.3g}, skew={yn.skew():.2f}.")
    else:
        vc = y.value_counts()
        lines.append(f"Классов: {y.nunique()}. Баланс (топ-5): "
                     f"{dict(vc.head(5).round(0).astype(int))}.")

    miss = tr[task.feature_cols].isna().mean().sort_values(ascending=False)
    high_miss = miss[miss > 0.1]
    if len(high_miss):
        lines.append(f"Признаки с >10% пропусков: {len(high_miss)}.")
    if task.cat_cols:
        card = {c: int(tr[c].nunique()) for c in task.cat_cols[:8]}
        lines.append(f"Кардинальность категорий (первые): {card}.")
    return "\n".join(lines)


def _merge_config(base: dict, diff: dict | None) -> dict:
    out = copy.deepcopy(base)
    if diff:
        out.update(diff)
    return out


def _apply_hypothesis(hyp: dict, feat: dict, model: dict) -> tuple[dict, dict]:
    changes = hyp.get("changes", {}) if isinstance(hyp, dict) else {}
    new_feat = _merge_config(feat, changes.get("features"))
    new_model = _merge_config(model, changes.get("model"))
    return new_feat, new_model


def _history_text(history: list[dict]) -> str:
    if not history:
        return "Пока ничего не проверяли."
    rows = []
    for h in history[-8:]:  # последние несколько, чтобы не раздувать контекст
        verdict = "принято" if h["accepted"] else "отклонено"
        rows.append(f"- {h['rationale'][:80]} → {h['metric_name']}={h['metric_value']:.4f} ({verdict})")
    return "Уже проверено:\n" + "\n".join(rows)


class AutoResearch:
    def __init__(self, task, llm, seconds_left, max_iters: int = 30):
        self.task = task
        self.llm = llm
        self.seconds_left = seconds_left        # функция: сколько секунд ещё можно работать
        self.max_iters = max_iters
        self.evaluator = HoldoutEvaluator(task)

    def run(self) -> ResearchState:
        feat0, model0 = default_configs(self.task.task_type)

        log.info("Оцениваю стартовое ядро на холдауте...")
        base_eval = self.evaluator.evaluate(feat0, model0)
        log.info("Ядро: %s = %.4f", base_eval.metric_name, base_eval.metric_value)

        state = ResearchState(
            best_score=base_eval.score, best_feat=feat0, best_model=model0, best_eval=base_eval,
        )

        it = 0
        while it < self.max_iters:
            if self.seconds_left() <= 0:
                log.info("Время на исследование вышло, останавливаю цикл")
                break

            context = (
                _data_summary(self.task)
                + f"\n\nТекущий лучший результат: {base_eval.metric_name}="
                + f"{-state.best_score if base_eval.metric_name == 'rmse' else state.best_score:.4f}.\n"
                + _history_text(state.history)
                + "\n\nПредложи одну следующую гипотезу (только JSON)."
            )

            hyp = self.llm.propose(context)
            if hyp is None:
                log.info("Гипотез больше нет (бюджет/лимит), завершаю цикл")
                break

            it += 1
            new_feat, new_model = _apply_hypothesis(hyp, state.best_feat, state.best_model)
            rationale = hyp.get("rationale", "без пояснения")

            try:
                ev = self.evaluator.evaluate(new_feat, new_model)
            except Exception as e:
                log.warning("Гипотеза #%d упала при проверке (%s), пропускаю", it, e)
                state.history.append({"rationale": rationale, "accepted": False,
                                      "metric_name": base_eval.metric_name, "metric_value": float("nan")})
                continue

            improved = ev.score > state.best_score + 1e-9
            if improved:
                log.info("Гипотеза #%d ПРИНЯТА: %s %.4f → %.4f (%s)",
                         it, ev.metric_name, state.best_eval.metric_value, ev.metric_value, rationale[:60])
                state.best_score = ev.score
                state.best_feat, state.best_model, state.best_eval = new_feat, new_model, ev
            else:
                log.info("Гипотеза #%d отклонена: %.4f (лучший %.4f) — %s",
                         it, ev.metric_value, state.best_eval.metric_value, rationale[:60])

            state.history.append({"rationale": rationale, "accepted": improved,
                                  "metric_name": ev.metric_name, "metric_value": ev.metric_value})

        accepted = sum(h["accepted"] for h in state.history)
        log.info("AutoResearch завершён: проверено %d гипотез, принято %d, итог %s=%.4f",
                 len(state.history), accepted, state.best_eval.metric_name, state.best_eval.metric_value)
        return state
