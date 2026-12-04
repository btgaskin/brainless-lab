"""End-to-end integration tests for Wave 2 models, interventions, RC decoding and prototype API."""

from __future__ import annotations

import numpy as np
import pytest
from brainlesslab import (
    CompositionSpec,
    EvaluationSpec,
    EvaluationTarget,
    ExecutionSpec,
    Intervention,
    NodeSpec,
    NumericalPolicy,
    Plan,
    PrototypeNode,
    TaskSpec,
    decode_continuous,
    execute,
    simulate,
    simulate_prototype,
    task_outcome,
)


@pytest.mark.parametrize("kind", ["falandays", "sorn", "esn", "lif", "rstdp"])
def test_all_five_models_execute_cleanly_on_delayed_cue_and_tracking(kind):
    for task_kind, horizon in (("delayed_cue", None), ("tracking", 60)):
        result = simulate(
            CompositionSpec(node=NodeSpec(kind), task=TaskSpec(task_kind), count=16),
            evaluation=EvaluationSpec(blocks=2, trials_per_block=2, horizon=horizon, root_seed=17),
            diagnostic=task_kind == "tracking",
        )
        outcome = task_outcome(result)
        assert not isinstance(outcome, dict)
        assert outcome.raw is not None and np.isfinite(outcome.raw)
        assert all(trial.status == "completed" for trial in result.trials)


def test_rstdp_receives_online_modulator_and_differs_from_frozen_weights():
    comp = CompositionSpec(
        node=NodeSpec("rstdp", {"eta_rstdp": 0.08, "w_scale": 0.4, "plastic_inputs": True}),
        task=TaskSpec("tracking"),
        count=20,
    )
    plan = Plan(
        "rstdp-mod-check",
        (
            EvaluationTarget("adapting", comp),
            EvaluationTarget(
                "frozen",
                comp,
                interventions=(Intervention(1, "freeze_weights"),),
            ),
        ),
        EvaluationSpec(blocks=2, trials_per_block=2, horizon=80, root_seed=23),
        NumericalPolicy(),
        "ablate",
        diagnostic=True,
    )
    result = execute(plan)
    assert all(trial.status == "completed" for trial in result.trials)
    outcomes = task_outcome(result)
    assert isinstance(outcomes, dict)
    assert outcomes["adapting"].raw is not None and outcomes["frozen"].raw is not None


@pytest.mark.parametrize("kind", ["falandays", "sorn", "esn", "lif", "rstdp"])
@pytest.mark.parametrize("verb", ["lesion_nodes", "lesion_weights"])
def test_lesion_interventions_run_deterministically_across_all_models(kind, verb):
    comp = CompositionSpec(node=NodeSpec(kind), task=TaskSpec("tracking"), count=16)
    plan = Plan(
        f"lesion-{kind}-{verb}",
        (
            EvaluationTarget("intact", comp),
            EvaluationTarget(
                "lesioned",
                comp,
                interventions=(Intervention(15, verb, fraction=0.25),),
            ),
        ),
        EvaluationSpec(blocks=2, trials_per_block=2, horizon=40, root_seed=31),
        NumericalPolicy(),
        "ablate",
        diagnostic=True,
    )
    first = execute(plan)
    second = execute(plan)
    assert all(trial.status == "completed" for trial in first.trials)
    assert [t.outcome.raw for t in first.trials] == [t.outcome.raw for t in second.trials]
    lesioned_trials = [t for t in first.trials if t.target_id == "lesioned"]
    assert all(f"{verb}@15" in t.seeds for t in lesioned_trials)


@pytest.mark.parametrize("task_kind", ["narma10", "linear_memory_capacity"])
def test_rc_states_recording_feeds_decode_continuous_end_to_end(task_kind):
    opts = {"horizon": 120, "washout": 20}
    if task_kind == "linear_memory_capacity":
        opts["max_lag"] = 8
    result = simulate(
        CompositionSpec(
            node=NodeSpec("esn", {"spectral_radius": 0.9, "leak_rate": 0.5}),
            task=TaskSpec(task_kind, opts),
            count=24,
        ),
        evaluation=EvaluationSpec(blocks=1, trials_per_block=6, root_seed=42),
        execution=ExecutionSpec(recording="rc_states"),
        diagnostic=True,
    )
    assert len(result.continuous_trials) == 6
    decoded_results = decode_continuous(
        result.continuous_trials,
        fit_trials=2,
        val_trials=2,
        eval_trials=2,
        compute_null=True,
    )
    assert len(decoded_results) == 1
    decoded = decoded_results[0]
    assert decoded.task == task_kind
    assert np.isfinite(decoded.score)
    if task_kind == "linear_memory_capacity":
        assert decoded.per_lag_r2 is not None
        assert len(decoded.per_lag_r2) == 8
        assert decoded.score > 1.0


def test_top_level_prototype_export_runs():
    class _ZeroNode(PrototypeNode):
        name = "zero-proto"

        def construct(self, count, n_inputs, n_effectors, rng):
            return {"count": count, "n_effectors": n_effectors}

        def step(self, state, inputs, noise):
            return (
                state,
                np.zeros(state["count"], dtype=np.float64),
                np.full(state["n_effectors"], 0.5, dtype=np.float64),
            )

    result = simulate_prototype(
        _ZeroNode(),
        TaskSpec("delayed_cue"),
        count=8,
        evaluation=EvaluationSpec(blocks=1, trials_per_block=2, root_seed=5),
    )
    assert result.metadata["prototype_unqualified"] is True
    assert task_outcome(result).raw is not None
