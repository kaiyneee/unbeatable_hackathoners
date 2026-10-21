"""Цикл AutoResearch.

По сути это и есть «агент-исследователь» из кейса, только с жёсткой страховкой:
лучший результат всегда определяется честной проверкой на отложенных фолдах,
а не словами модели. Поэтому агент физически не может сделать хуже стартового
ядра — только лучше. Это же наш ответ на риск «агент подгоняется под метрику»:
решение о принятии гипотезы принимает код, а не LLM, и принимает только
улучшение, которое заметно больше шума между фолдами.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field

import pandas as pd

from pipeline.model import EvalResult, HoldoutEvaluator, default_configs, is_better

log = logging.getLogger("agent.research")

# Подсказка для модели: какие ключи конфига существуют и что они значат.
# Без неё модель придумывает свои ключи, и итерации тратятся впустую.
_CONFIG_SPACE = """Пространство конфигов (менять можно только эти ключи):
features:
  numeric_impute: median | mean | zero
  missing_indicators: true | false — флаги пропусков
  cat_encoding: ordinal | target | count | onehot
  rare_threshold: 0..0.1 — доля, ниже которой категории схлопываются
  log_skew: true | false — log1p для скошенных неотрицательных признаков
  clip_quantile: 0..0.05 — обрезка выбросов по квантилю (0 = выкл)
  onehot_max_card: целое — максимум уникальных значений для one-hot
  target_smoothing: число >= 0 — сглаживание target-кодирования
model:
  backend: lgbm | histgb
  n_estimators: целое (есть ранняя остановка)
  learning_rate: 0.005..0.3
  num_leaves: 7..255
  subsample, colsample_bytree: 0.3..1.0
  min_child_samples: целое
  reg_lambda: число >= 0"""

_CLASS_WEIGHT_HINT = "\n  class_weight: null | balanced"
_REGRESSION_HINT = ("\n  objective: regression | l1 | huber — функция потерь"
                    "\n  target_transform: none | log1p — учиться на log1p(y) (для скошенного таргета)")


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


def _merge_config(base: dict, diff, name: str) -> dict:
    """Применить дифф, отбросив ключи, которых в конфиге нет."""
    out = copy.deepcopy(base)
    if not isinstance(diff, dict):
        return out
    for k, v in diff.items():
        if k in base:
            out[k] = v
        else:
            log.info("Неизвестный ключ %s.%s в гипотезе, игнорирую", name, k)
    return out


def _apply_hypothesis(hyp: dict, feat: dict, model: dict) -> tuple[dict, dict]:
    changes = hyp.get("changes", {}) if isinstance(hyp, dict) else {}
    if not isinstance(changes, dict):
        changes = {}
    new_feat = _merge_config(feat, changes.get("features"), "features")
    new_model = _merge_config(model, changes.get("model"), "model")
    return new_feat, new_model


def _config_key(feat: dict, model: dict) -> str:
    return json.dumps({"f": feat, "m": model}, sort_keys=True, default=str)


def _history_text(history: list[dict]) -> str:
    if not history:
        return "Пока ничего не проверяли."
    rows = []
    for h in history[-8:]:  # последние несколько, чтобы не раздувать контекст
        verdict = "принято" if h["accepted"] else "отклонено"
        rows.append(f"- {h['rationale'][:80]} → {h['metric_name']}={h['metric_value']:.4f} ({verdict})")
    return "Уже проверено:\n" + "\n".join(rows)


class AutoResearch:
    def __init__(self, task, llm, seconds_left, evaluator: HoldoutEvaluator | None = None,
                 base_eval: EvalResult | None = None, max_iters: int = 100):
        self.task = task
        self.llm = llm
        self.seconds_left = seconds_left        # функция: сколько секунд ещё можно работать
        self.max_iters = max_iters
        self.evaluator = evaluator or HoldoutEvaluator(task)
        self.base_eval = base_eval              # ядро уже оценено в solution.py — не считаем заново

    def run(self) -> ResearchState:
        feat0, model0 = default_configs(self.task.task_type, self.task.eval_metric)

        base_eval = self.base_eval
        if base_eval is None:
            log.info("Оцениваю стартовое ядро...")
            base_eval = self.evaluator.evaluate(feat0, model0)
            log.info("Ядро: %s = %.4f", base_eval.metric_name, base_eval.metric_value)

        state = ResearchState(
            best_score=base_eval.score, best_feat=feat0, best_model=model0, best_eval=base_eval,
        )
        seen = {_config_key(feat0, model0)}
        space = _CONFIG_SPACE + (_CLASS_WEIGHT_HINT if self.task.task_type == "multiclass"
                                 else _REGRESSION_HINT)
        last_seconds = base_eval.seconds

        it = 0
        while it < self.max_iters:
            # Не начинаем итерацию, которая не успеет закончиться до дедлайна.
            if self.seconds_left() <= last_seconds * 1.3:
                log.info("Времени на ещё одну проверку не хватит, останавливаю цикл")
                break

            context = (
                _data_summary(self.task)
                + "\n\n" + space
                + "\n\nТекущий лучший конфиг: "
                + json.dumps({"features": state.best_feat, "model": state.best_model}, default=str)
                + f"\nТекущий лучший результат: {state.best_eval.metric_name}="
                + f"{state.best_eval.metric_value:.4f}.\n"
                + _history_text(state.history)
                + "\n\nПредложи одну следующую гипотезу (только JSON)."
            )

            hyp = self.llm.propose(context)
            if hyp is None:
                log.info("Гипотез больше нет (бюджет/лимит), завершаю цикл")
                break

            it += 1
            new_feat, new_model = _apply_hypothesis(hyp, state.best_feat, state.best_model)
            rationale = str(hyp.get("rationale", "без пояснения"))

            key = _config_key(new_feat, new_model)
            if key in seen:
                log.info("Гипотеза #%d не даёт нового конфига (уже проверяли), пропускаю — %s",
                         it, rationale[:60])
                state.history.append({"rationale": rationale + " [повтор, не проверялась]",
                                      "accepted": False, "metric_name": base_eval.metric_name,
                                      "metric_value": state.best_eval.metric_value})
                continue
            seen.add(key)

            try:
                ev = self.evaluator.evaluate(new_feat, new_model)
            except Exception as e:
                log.warning("Гипотеза #%d упала при проверке (%s), пропускаю", it, e)
                state.history.append({"rationale": rationale + f" [ошибка: {str(e)[:60]}]",
                                      "accepted": False, "metric_name": base_eval.metric_name,
                                      "metric_value": float("nan")})
                continue
            last_seconds = max(last_seconds, ev.seconds)

            improved = is_better(ev, state.best_eval)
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
