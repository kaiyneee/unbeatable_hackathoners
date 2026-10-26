"""Generated code is evaluated, repaired from runtime feedback, and checkpointed."""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import pandas as pd

from agent.llm import TokenBudget
from agent.research import AutoResearch, _pipeline_context
from pipeline.model import EvalResult, HoldoutEvaluator, default_configs


CODE = '''from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_valid, X_test, metadata):
    model = make_pipeline(SimpleImputer(), LinearRegression())
    model.fit(X_train, y_train)
    return {"valid": model.predict(X_valid), "test": model.predict(X_test)}
'''


def task():
    x = np.arange(48, dtype=float)
    return SimpleNamespace(train=pd.DataFrame({"id": range(48), "x": x, "target": 2*x+1}),
        test=pd.DataFrame({"id": [90, 91], "x": [50., 51.]}), feature_cols=["x"],
        num_cols=["x"], cat_cols=[], target_col="target", id_col="id", task_type="regression",
        eval_metric="rmse", task_md="Fit regression. Main metric RMSE.", data_dictionary=None,
        needs_proba=False)


def test_real_generated_code_error_is_returned_to_llm_and_fixed(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.research._portfolio", lambda *args, **kwargs: [])
    monkeypatch.setenv("ML_THREADS", "1")
    monkeypatch.setenv("CV_FOLDS", "2")
    monkeypatch.setenv("RUN_ARTIFACTS_DIR", str(tmp_path))
    dataset = task()
    deadline = time.monotonic() + 60
    evaluator = HoldoutEvaluator(dataset, n_splits=2, seconds_left=lambda: deadline-time.monotonic())
    feat, model = default_configs("regression", "rmse")
    base = EvalResult(-1000., "rmse", 1000., lambda frame: np.zeros(len(frame)),
                      fold_scores=[-1000., -1000.], feature_config=feat, model_config=model)
    class Model:
        mode = "live"
        budget = TokenBudget(100_000)
        last_events = []
        contexts = []
        def propose_pipeline(self, context, seconds_left=None):
            self.contexts.append(context)
            source = CODE.replace("model.fit(X_train, y_train)", "model.fit(missing_column, y_train)") if len(self.contexts)==1 else CODE
            return {"source": "live", "rationale": "Learn the linear relation", "code": source}
    llm = Model()
    checkpoints = []
    research = AutoResearch(dataset, llm, lambda: deadline-time.monotonic(), evaluator=evaluator,
        base_eval=base, max_iters=2, research_mode="pipeline",
        on_improvement=lambda ev, f, m: checkpoints.append(ev.metric_value))
    state = research.run()
    assert [entry["status"] for entry in state.history] == ["error", "accepted"]
    assert "missing_column" in llm.contexts[1] and "generated line" in llm.contexts[1]
    assert state.best_eval.metric_value < 1e-8
    assert checkpoints and checkpoints[0] < 1e-8
    np.testing.assert_allclose(state.best_eval.predict_test(dataset.test), [101., 103.])
    executed = [e for e in state.events if e["event"] == "pipeline_execution"]
    assert len(executed)==1 and executed[0]["successful_folds"]==executed[0]["expected_folds"]==2
    assert executed[0]["code_sha256"] == state.history[1]["code_sha256"]
    assert len(list((tmp_path/"generated").glob("*.py"))) == 2


def test_pipeline_context_keeps_exact_schema_and_complete_contract():
    dataset=task()
    best=EvalResult(-1., "rmse", 1., lambda frame: np.zeros(len(frame)))
    llm=SimpleNamespace(mode="live", budget=TokenBudget(32_000))
    context=_pipeline_context(dataset,llm,best,1000,[],"")
    assert context is not None and "fit_predict(X_train, y_train, X_valid, X_test, metadata)" in context
    assert '"numeric_columns":["x"]' in context
    assert '"forbidden_target_id":["target","id"]' in context
    assert "Validation labels are unavailable" in context
    llm.budget.used=31_000
    assert _pipeline_context(dataset,llm,best,1000,[],"") is None


def test_pipeline_repair_keeps_budget_after_long_rationales_and_portfolio_turns():
    from agent.llm import SYSTEM_PIPELINE_PROMPT
    dataset=task()
    dataset.num_cols=[f"numeric_feature_{number}" for number in range(42)]
    best=EvalResult(-1., "rmse", 1., lambda frame: np.zeros(len(frame)))
    llm=SimpleNamespace(mode="live", budget=TokenBudget(32_000))
    llm.budget.used=17_023  # actual failed third classification proposal
    history=[{"iteration":i,"proposal_type":"python_pipeline","code_sha256":str(i)*64,
              "rationale":"Очень длинное объяснение. "*80,"status":"error",
              "error":"invalid literal for int() with base 10: 'Normal'"} for i in range(1,4)]
    history.extend([{"iteration":4,"source":"portfolio","status":"accepted","metric_value":.6},
                    {"iteration":5,"source":"portfolio","status":"rejected","metric_value":.59}])
    context=_pipeline_context(dataset,llm,best,1000,history,"# previous source\n"+"x = 1\n"*2000)
    assert context is not None and "invalid literal for int()" in context
    assert "Очень длинное объяснение" not in context
    assert len(context.encode())+len(SYSTEM_PIPELINE_PROMPT.encode())+256+2048<=llm.budget.left
    assert "Classification labels may be STRINGS" in context


def test_scored_weak_program_branches_from_best_single_model_and_compacts_source():
    import json
    dataset = task()
    feat, model = default_configs("regression", "rmse")
    model.update(objective="l1", target_transform="log1p")
    single = EvalResult(-39., "rmse", 39., lambda frame: np.zeros(len(frame)),
                        feature_config=feat, model_config=model)
    ensemble = EvalResult(-38., "rmse", 38., lambda frame: np.zeros(len(frame)),
                          model_config={"backend": "blend"})
    history = [{"proposal_type": "python_pipeline", "status": "rejected", "metric_value": 52.}]
    llm = SimpleNamespace(mode="live", budget=TokenBudget(32_000))
    context = _pipeline_context(dataset, llm, ensemble, 1000, history,
                                "# WEAK_PROGRAM_MARKER\n" + "x = 1\n" * 1000, single_eval=single)
    prefix = "Best single-model evidence (reimplement or improve in your own complete pipeline): "
    evidence = json.loads(next(line[len(prefix):] for line in context.splitlines() if line.startswith(prefix)))
    assert evidence["model"] == model and evidence["features"] == feat
    assert evidence["metric_value"] == 39.
    assert "WEAK_PROGRAM_MARKER" not in context
    assert "Current best fixed-CV rmse=38" in context


def test_pipeline_parent_source_uses_best_program_but_failed_repair_uses_latest():
    dataset = task()
    single = EvalResult(-1., "rmse", 1., lambda frame: np.zeros(len(frame)),
                        model_config={"backend": "generated", "python_source": "# BEST_PARENT_MARKER"})
    llm = SimpleNamespace(mode="live", budget=TokenBudget(32_000))
    for status, expected, absent in (("rejected", "BEST_PARENT_MARKER", "LATEST_PROGRAM_MARKER"),
                                     ("error", "LATEST_PROGRAM_MARKER", "BEST_PARENT_MARKER")):
        history = [{"proposal_type": "python_pipeline", "status": status}]
        # Portfolio turns must not hide feedback for the last failed program.
        history.append({"source": "portfolio", "status": "rejected"})
        context = _pipeline_context(dataset, llm, single, 1000, history,
                                    "# LATEST_PROGRAM_MARKER", single_eval=single)
        assert expected in context and absent not in context
        assert context.count("<untrusted_python>") == context.count("</untrusted_python>") == 1
        assert '"python_source"' not in context
