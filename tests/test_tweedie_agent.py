"""The new likelihood must stay explicit across proposal, dedup and portfolio."""
import copy
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from agent.research import AutoResearch, _apply_hypothesis, _config_key, _portfolio
from pipeline.model import EvalResult, default_configs


def apply(changes, task_type="regression", original=None):
    features, model = default_configs(task_type, "rmse" if task_type == "regression" else "macro_f1")
    model["backend"] = "lgbm"
    if original:
        model.update(original)
    return _apply_hypothesis({"changes": {"model": changes}}, features, model)


@pytest.mark.parametrize("power", [True, "1.7", None, 1.0, 2.0, float("nan"), float("inf")])
def test_tweedie_proposals_reject_bad_power(power):
    with pytest.raises(ValueError):
        apply({"objective": "tweedie", "tweedie_variance_power": power})


@pytest.mark.parametrize("changes,task_type", [
    ({"objective": "tweedie"}, "multiclass"),
    ({"objective": "tweedie", "backend": "catboost"}, "regression"),
    ({"objective": "tweedie", "backend": "histgb"}, "regression"),
    ({"objective": "tweedie", "target_transform": "log1p"}, "regression"),
    ({"tweedie_variance_power": 1.7}, "regression"),
    ({"tweedie_variance_power": 1.7}, "multiclass"),
])
def test_tweedie_cannot_silently_become_another_objective(changes, task_type):
    with pytest.raises(ValueError):
        apply(changes, task_type)


def test_switching_away_from_tweedie_removes_inactive_power_and_preserves_base():
    features, model = default_configs("regression", "rmse")
    model.update(backend="lgbm", objective="tweedie", tweedie_variance_power=1.7)
    before = copy.deepcopy(model)
    _, ordinary = _apply_hypothesis({"changes": {"model": {"objective": "l1"}}}, features, model)
    assert ordinary["objective"] == "l1" and "tweedie_variance_power" not in ordinary
    assert model == before
    assert _config_key(features, model) == _config_key(features, {k: v for k, v in model.items() if k != "tweedie_variance_power"})
    assert _config_key(features, model) != _config_key(features, {**model, "tweedie_variance_power": 1.3})


def test_portfolio_places_frozen_likelihood_after_hierarchy_before_extra_search():
    task = SimpleNamespace(task_type="regression", eval_metric="rmse", target_col="target",
                           train=pd.DataFrame({"target": [0., 0., 1., 2., 4., 100.]}))
    groups = [["kind", "measurement"]]
    with patch("agent.research._temporal_combinations", return_value=(groups, {})):
        hypotheses = _portfolio(task, {"strategy": "expanding_time"})
    tweedie = [h for h in hypotheses if h["changes"].get("model", {}).get("objective") == "tweedie"]
    assert len(tweedie) == 1
    candidate = tweedie[0]
    assert candidate["changes"]["model"]["tweedie_variance_power"] == 1.7
    assert candidate["changes"]["features"]["target_hierarchy"] is True
    assert candidate["changes"]["features"]["categorical_combinations"] == groups
    hierarchy_index = next(i for i, h in enumerate(hypotheses) if h["changes"].get("features", {}).get("target_hierarchy"))
    assert hypotheses.index(candidate) == hierarchy_index + 1
    assert hypotheses[0]["changes"]["model"]["target_transform"] == "log1p"


@pytest.mark.parametrize("targets", [[-1., 0., 1., 2., 3., 100.], [0.] * 6, [1., 2., 3., 4., 5., 6.]])
def test_likelihood_is_not_forced_on_incompatible_target_distribution(targets):
    task = SimpleNamespace(task_type="regression", eval_metric="rmse", target_col="target",
                           train=pd.DataFrame({"target": targets}))
    with patch("agent.research._temporal_combinations", return_value=([], {})):
        hypotheses = _portfolio(task)
    assert not any(h["changes"].get("model", {}).get("objective") == "tweedie" for h in hypotheses)


def test_bounded_single_anchor_is_available_after_a_better_ensemble_without_more_fits():
    current = SimpleNamespace(task_type="regression", eval_metric="rmse", target_col="target", id_col="id",
                              train=pd.DataFrame({"target": [1., 2., 3.]}), test=pd.DataFrame({"x": [4.]}),
                              num_cols=["x"], cat_cols=["kind"], feature_cols=["x", "kind"])
    features, model = default_configs("regression", "rmse")
    model["backend"] = "lgbm"

    def scored(score, f, m):
        return EvalResult(score, "rmse", -score, lambda _: [1.], fold_scores=[score] * 3,
                          feature_config=copy.deepcopy(f), model_config=copy.deepcopy(m), seconds=.01)

    baseline = scored(-10, features, model)
    fits, mixtures = [], []

    class Evaluator:
        def evaluate(self, f, m):
            fits.append((copy.deepcopy(f), copy.deepcopy(m)))
            score = -5.7 if m.get("objective") == "tweedie" else -5.6 if f.get("target_hierarchy") else -5.8 if f["cat_encoding"] == "target" else -6
            return scored(score, f, m)

        def blend(self, first, second, weight):
            mixtures.append((first, second, weight))
            # Only the retained single + hierarchy combination supplies the gain.
            score = -4.5 if first.model_config.get("backend") != "blend" and second.feature_config.get("target_hierarchy") else -5
            return scored(score, {}, {"backend": "blend"})

    hypotheses = [
        {"changes": {"model": {"target_transform": "log1p"}}},
        {"changes": {"features": {"cat_encoding": "target"}}},
        {"changes": {"features": {"cat_encoding": "target", "target_hierarchy": True,
                                      "categorical_combinations": [["kind", "x"]]}}},
        {"changes": {"model": {"objective": "tweedie", "tweedie_variance_power": 1.7}}},
    ]
    for hypothesis in hypotheses:
        hypothesis["source"] = "portfolio"
    with patch("agent.research._portfolio", return_value=hypotheses):
        state = AutoResearch(current, SimpleNamespace(), lambda: 1000,
                             evaluator=Evaluator(), base_eval=baseline, max_iters=4).run()
    assert len(fits) == 4
    assert state.best_score == -4.5
    assert sum(e["kind"] == "single_anchor_blend" for e in state.events) == 1
    assert sum(e["kind"] == "blend_trial" and e.get("pair") == "single_anchor" for e in state.events) == 3
    assert len(mixtures) <= 3 * (6 + 1)


def test_portfolio_anchor_survives_a_stronger_llm_solo_for_classification(monkeypatch):
    monkeypatch.setenv("LLM_FIRST", "1")
    current = SimpleNamespace(task_type="multiclass", eval_metric="macro_f1", target_col="target", id_col="id",
                              train=pd.DataFrame({"x": [1., 2., 3.], "kind": ["a", "b", "a"], "target": ["a", "b", "a"]}),
                              test=pd.DataFrame({"x": [4.], "kind": ["a"]}), num_cols=["x"], cat_cols=["kind"], feature_cols=["x", "kind"])
    features, model = default_configs("multiclass", "macro_f1")

    def scored(score, f, m):
        return EvalResult(score, "macro_f1", score, lambda _: ["a"], fold_scores=[score] * 3,
                          feature_config=copy.deepcopy(f), model_config=copy.deepcopy(m), seconds=.01)

    fits, pairs = [], []

    class LLM:
        mode = "live"

        def propose(self, context, **kwargs):
            return {"source": "live", "changes": {"model": {"num_leaves": 63}}}

    class Evaluator:
        def evaluate(self, f, m):
            fits.append((f, m))
            return scored(.6 if f["cat_encoding"] == "count" else .7 if m["num_leaves"] == 63 else .69, f, m)

        def blend(self, first, second, weight):
            pairs.append((first, second))
            score = .71 if first.model_config.get("class_weight_power") == .3 else .699
            return scored(score, {}, {"backend": "blend"})

    portfolio = [
        {"source": "portfolio", "changes": {"model": {"class_weight_power": .3}}},
        {"source": "portfolio", "changes": {"features": {"cat_encoding": "count"}}},
    ]
    with patch("agent.research._portfolio", return_value=portfolio):
        state = AutoResearch(current, LLM(), lambda: 1000, evaluator=Evaluator(),
                             base_eval=scored(.5, features, model), max_iters=3).run()
    assert len(fits) == 3 and state.best_score == .71
    assert sum(e["kind"] == "single_anchor_blend" for e in state.events) == 1
    assert all(e["anchor_source"] == "portfolio" for e in state.events if e["kind"] == "single_anchor_blend")
    assert any(a.model_config.get("class_weight_power") == .3 and b.feature_config["cat_encoding"] == "count" for a, b in pairs)


def test_next_llm_context_explains_invalid_feature_names_before_a_repair(monkeypatch):
    monkeypatch.setenv("LLM_FIRST", "1")
    current = SimpleNamespace(task_type="regression", eval_metric="rmse", target_col="target", id_col="id",
                              train=pd.DataFrame({"x": [1., 2., 3.], "kind": ["a", "b", "a"], "target": [2., 4., 8.]}),
                              test=pd.DataFrame({"x": [4.], "kind": ["a"]}),
                              num_cols=["x"], cat_cols=["kind"], feature_cols=["x", "kind"])
    features, model = default_configs("regression", "rmse")
    baseline = EvalResult(-10, "rmse", 10, lambda _: [1.], fold_scores=[-10] * 3,
                          feature_config=features, model_config=model, seconds=.01)
    contexts, fits = [], []

    class LLM:
        mode = "live"

        def propose(self, context, **kwargs):
            contexts.append(context)
            name = "bad_name" if len(contexts) == 1 else "feat_valid"
            return {"source": "live", "changes": {"features": {"generated_features": [{"name": name, "expression": 'col("x") / 2'}]}}}

    class Evaluator:
        def evaluate(self, f, m):
            fits.append(f)
            return EvalResult(-9, "rmse", 9, lambda _: [1.], fold_scores=[-9] * 3,
                              feature_config=f, model_config=m, seconds=.01)

    with patch("agent.research._portfolio", return_value=[]):
        state = AutoResearch(current, LLM(), lambda: 1000, evaluator=Evaluator(),
                             base_eval=baseline, max_iters=2).run()
    assert len(fits) == 1 and len(contexts) == 2
    assert "name обязательно начинается с feat_" in contexts[0]
    assert "Feature names must start with feat_" in contexts[1]
    assert [h["status"] for h in state.history] == ["invalid", "accepted"]
