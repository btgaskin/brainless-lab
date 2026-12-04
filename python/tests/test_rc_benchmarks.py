"""Tests for NARMA-10, Linear Memory Capacity, continuous ridge readout and RC calibration."""

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import quadrants as qd
from brainlesslab.analysis import ContinuousTrial, decode_continuous
from brainlesslab.calibration import (
    CalibrationSignature,
    analytic_calibration,
    create_empirical_calibration,
    null_adjusted,
)
from brainlesslab.specs import TASKS, NumericalPolicy, TaskSpec, plain
from brainlesslab.tasks import TaskBatch, definition, prepare, resolve, validate_controller
from brainlesslab.tasks._prepare import narma10_targets


@pytest.fixture(scope="module", autouse=True)
def runtime():
    try:
        _ = qd.lang.impl.get_runtime().prog
    except qd.lang.exception.QuadrantsRuntimeError:
        qd.init(
            arch=qd.cpu,
            default_fp=qd.f64,
            fast_math=False,
            enable_fallback=False,
            cpu_max_num_threads=1,
            raise_on_templated_floats=True,
            debug=True,
            offline_cache_file_path=str(Path(tempfile.gettempdir()) / "brainlesslab-rc-qd-cache"),
        )


def _upload(values, dtype=qd.f64):
    host = np.array(
        values, dtype=np.int32 if dtype == qd.i32 else np.float32 if dtype == qd.f32 else np.float64
    )
    array = qd.ndarray(dtype, host.shape)
    array.from_numpy(host)
    return array


def test_narma10_equation_exactness_and_offline_isolation():
    assert "narma10" in TASKS and "linear_memory_capacity" in TASKS
    u = np.array([0.1, 0.2, 0.3, 0.4, 0.2, 0.1, 0.5, 0.3, 0.2, 0.4, 0.3, 0.2], dtype=np.float64)
    got = narma10_targets(u)
    # Reference step-by-step recurrence: y[t+1] = 0.3*y[t] + 0.05*y[t]*sum_{k=0..9} y[t-k]
    #                                            + 1.5*u[t-9]*u[t] + 0.1
    y = [0.0]
    for t in range(len(u)):
        y_sum = sum(y[t - k] for k in range(10) if t - k >= 0)
        u_lag = u[t - 9] if t >= 9 else 0.0
        y.append(0.3 * y[t] + 0.05 * y[t] * y_sum + 1.5 * u_lag * u[t] + 0.1)
    expected = np.array(y[1:], dtype=np.float64)
    np.testing.assert_allclose(got, expected, atol=1e-15, rtol=0)
    assert got[0] == pytest.approx(0.1)
    assert got[1] == pytest.approx(0.3 * 0.1 + 0.05 * 0.1 * 0.1 + 0.1)
    # Prepared initial keeps targets offline in metadata and feeds only scalar u[t] on stimuli.
    initial = prepare(TaskSpec("narma10"), np.random.default_rng(17))
    assert initial.stimuli.shape == (400, 1)
    assert initial.definition.n_inputs == 1 and initial.definition.n_effectors == 2
    assert not initial.definition.is_probe
    assert initial.definition.outcome_key == "narma10_score"
    np.testing.assert_allclose(
        np.array(initial.metadata["targets"]),
        narma10_targets(initial.stimuli[:, 0]),
        atol=1e-15,
        rtol=0,
    )


def test_rc_task_options_controllers_and_taskbatch_execution():
    for kind in ("narma10", "linear_memory_capacity"):
        spec = TaskSpec(kind)
        assert resolve(spec)["horizon"] == 400
        assert validate_controller(spec, "reservoir") == "reservoir"
        assert validate_controller(spec, "reference_null") == "reference_null"
        with pytest.raises(ValueError):
            validate_controller(spec, "oracle")

    for bad_spec in (
        TaskSpec("narma10", {"horizon": 50, "washout": 49}),
        TaskSpec("narma10", {"input_low": 0.5, "input_high": 0.5}),
        TaskSpec("linear_memory_capacity", {"max_lag": 0}),
        TaskSpec("linear_memory_capacity", {"horizon": 33, "washout": 10, "max_lag": 32}),
    ):
        with pytest.raises(ValueError):
            definition(bad_spec)

    # Run TaskBatch on both tasks (float64 and float32) and confirm zero modulator & completion.
    for kind in ("narma10", "linear_memory_capacity"):
        spec = TaskSpec(
            kind, {"horizon": 60, "washout": 10, **({"max_lag": 8} if kind != "narma10" else {})}
        )
        initials = [prepare(spec, np.random.default_rng(10 + i)) for i in range(2)]
        for dtype in ("float64", "float32"):
            real = qd.f64 if dtype == "float64" else qd.f32
            batch = TaskBatch(initials, dtype=dtype)
            active = _upload([1, 1], qd.i32)
            rng = np.random.default_rng(99)
            for tick in range(60):
                batch.encode(1, active)
                np.testing.assert_allclose(
                    batch.inputs.to_numpy()[:, 0],
                    [v.stimuli[tick, 0] for v in initials],
                    atol=1e-6 if dtype == "float32" else 1e-12,
                )
                eff = batch.control("reference_null", _upload(rng.random(2), real), active)
                batch.accumulate(eff, 1, active)
                batch.advance(eff, active)
                np.testing.assert_array_equal(batch.modulator.to_numpy(), np.zeros(2))
            snap = batch.snapshot()
            np.testing.assert_array_equal(snap["done"], [1, 1])
            np.testing.assert_array_equal(snap["finite"], [1, 1])
            assert np.all(np.isfinite(snap["outcome"]))
            if kind == "linear_memory_capacity":
                assert np.all((snap["outcome"] >= 0.0) & (snap["outcome"] <= 1.0))
            else:
                assert np.all(snap["outcome"] <= 1.0)


def _shift_register_trials(depth=8, n_trials=12, horizon=400, washout=50, max_lag=20):
    """Build an exact D-step delay-line reservoir where x[t] = [u[t-1], ..., u[t-D]]."""
    trials = []
    feature_ids = tuple(f"tap/{j}" for j in range(1, depth + 1))
    for i in range(n_trials):
        rng = np.random.default_rng(1000 + i)
        u = rng.uniform(-1.0, 1.0, size=horizon)
        states = np.zeros((horizon, depth), dtype=np.float64)
        for j in range(depth):
            lag = j + 1
            states[lag:, j] = u[:-lag]
        trials.append(
            ContinuousTrial(
                target_id="shift-register",
                task="linear_memory_capacity",
                block_id=0,
                trial_id=i,
                entity_id="delay_line",
                feature_ids=feature_ids,
                states=states,
                inputs=u,
                washout=washout,
                max_lag=max_lag,
                wiring_id="fixed-delay-line",
                world_seed=f"mc-world-{i}",
                node_signature="shift-register-v1",
                interface_signature="mc-1in",
            )
        )
    return trials


def test_linear_memory_capacity_analytical_shift_register():
    depth = 8
    max_lag = 20
    trials = _shift_register_trials(depth=depth, n_trials=12, horizon=400, max_lag=max_lag)
    results = decode_continuous(
        trials,
        fit_trials=4,
        val_trials=4,
        eval_trials=4,
        split_seed=701,
        permutation_seed=702,
    )
    assert len(results) == 1
    res = results[0]
    assert res.task == "linear_memory_capacity"
    assert res.memory_capacity is not None
    assert len(res.per_lag_r2) == max_lag
    # Exact algebraic consistency: MC == sum(per_lag_r2) == mean(eval_trial_scores).
    assert res.memory_capacity == pytest.approx(sum(res.per_lag_r2), abs=1e-12)
    assert res.score == pytest.approx(res.memory_capacity, abs=1e-12)
    # Taps 1..depth are recovered near-exactly; lags > depth collapse near zero.
    for lag_idx in range(depth):
        assert res.per_lag_r2[lag_idx] > 0.999
    for lag_idx in range(depth, max_lag):
        assert res.per_lag_r2[lag_idx] < 0.05
    assert depth - 0.05 <= res.memory_capacity <= depth + 0.35
    # On an F=D orthonormal basis, an independent random linear readout has E[MC_null] = 1.0 << D.
    assert res.permutation_score is not None and res.permutation_score < 2.5
    # Result is cleanly serialisable via plain().
    serial = plain(res)
    assert isinstance(serial["per_lag_r2"], list)


def _narma10_synthetic_trials(n_trials=12, horizon=300, washout=50, invert=False):
    trials = []
    feature_ids = ("f0", "f1", "f2", "const")
    for i in range(n_trials):
        rng = np.random.default_rng(2000 + i)
        u = rng.uniform(0.0, 0.5, size=horizon)
        y = narma10_targets(u)
        # Construct causal features strongly correlated with y (plus a constant feature).
        noise = rng.normal(scale=0.005, size=(horizon, 2))
        states = np.column_stack(
            [
                (-y if invert else y) + noise[:, 0],
                u + noise[:, 1],
                np.roll(u, 9),
                np.full(horizon, 3.0),
            ]
        )
        trials.append(
            ContinuousTrial(
                target_id="narma-cond",
                task="narma10",
                block_id=0,
                trial_id=i,
                entity_id="reservoir",
                feature_ids=feature_ids,
                states=states,
                inputs=u,
                targets=y,
                washout=washout,
                wiring_id="fixed-wiring",
                world_seed=f"narma-world-{i}",
                node_signature="synth-v1",
                interface_signature="narma-1in",
            )
        )
    return trials


def test_narma10_continuous_decoder_and_zero_fit_eval_leakage():
    trials = _narma10_synthetic_trials()
    original = decode_continuous(
        trials, fit_trials=4, val_trials=4, eval_trials=4, split_seed=51, permutation_seed=52
    )[0]
    assert original.nrmse is not None and original.nrmse < 0.2
    assert original.score == pytest.approx(1.0 - original.nrmse, abs=1e-12)
    assert original.score > 0.8
    assert original.scale[3] == 1.0  # Constant feature protected from zero division.
    assert original.permutation_score is not None and original.permutation_score < 0.25

    # Mutating evaluation trials must NOT change fit centre, scale, intercept, or lambda.
    eval_ids = set(original.evaluation_trial_ids)
    mutated = [
        replace(t, states=t.states + 1e4, targets=t.targets * -50.0 + 999.0)
        if t.trial_id in eval_ids
        else t
        for t in trials
    ]
    after = decode_continuous(
        mutated, fit_trials=4, val_trials=4, eval_trials=4, split_seed=51, permutation_seed=52
    )[0]
    assert after.best_lambda == original.best_lambda
    assert after.centre == original.centre
    assert after.scale == original.scale
    assert after.intercept == original.intercept
    # Unclipped negative score preserved on wildly mismatched evaluation targets!
    assert after.score < 0.0

    # Same zero-leakage check for linear_memory_capacity.
    mc_trials = _shift_register_trials(depth=4, n_trials=10, horizon=200, max_lag=8)
    mc_orig = decode_continuous(
        mc_trials, fit_trials=4, val_trials=3, eval_trials=3, split_seed=61, permutation_seed=62
    )[0]
    mc_eval_ids = set(mc_orig.evaluation_trial_ids)
    mc_mutated = [
        replace(t, states=t.states * 100.0 + 777.0, inputs=t.inputs * -10.0)
        if t.trial_id in mc_eval_ids
        else t
        for t in mc_trials
    ]
    mc_after = decode_continuous(
        mc_mutated, fit_trials=4, val_trials=3, eval_trials=3, split_seed=61, permutation_seed=62
    )[0]
    assert mc_after.best_lambda == mc_orig.best_lambda
    assert mc_after.centre == mc_orig.centre
    assert mc_after.scale == mc_orig.scale
    assert mc_after.intercept == mc_orig.intercept


def test_continuous_trial_ownership_and_validation_guards():
    raw_states = np.ones((20, 2))
    raw_inputs = np.linspace(-1, 1, 20)
    trial = ContinuousTrial(
        "t",
        "linear_memory_capacity",
        0,
        0,
        "res",
        ("a", "b"),
        raw_states,
        raw_inputs,
        washout=4,
        max_lag=4,
        wiring_id="w",
        world_seed=1,
        node_signature="n",
        interface_signature="i",
    )
    raw_states[:] = 999.0
    raw_inputs[:] = -999.0
    assert trial.states[0, 0] == 1.0 and trial.inputs[0] == -1.0
    assert not trial.states.flags.writeable and not trial.inputs.flags.writeable

    trials = _shift_register_trials(depth=4, n_trials=6, horizon=120, washout=20, max_lag=8)
    with pytest.raises(ValueError, match="exactly"):
        decode_continuous(trials, fit_trials=4, val_trials=4, eval_trials=4)
    with pytest.raises(MemoryError, match="budget"):
        decode_continuous(trials, fit_trials=2, val_trials=2, eval_trials=2, memory_budget_bytes=10)
    with pytest.raises(ValueError, match="distinct seeds"):
        bad = list(trials)
        bad[0] = replace(bad[0], world_seed=bad[1].world_seed)
        decode_continuous(bad, fit_trials=2, val_trials=2, eval_trials=2)


def test_rc_calibration_bounds_and_unclipped_negative_narma10():
    def sig(task, options=None):
        return CalibrationSignature(
            task=task,
            task_options=options or {},
            initialisation_policy="task-factory-v1",
            scoring_horizon=400,
            warmup=0,
            action_cadence=1,
            numerics=NumericalPolicy(),
            world_source_hashes={"tasks/_prepare.py": "sha256-test"},
        )

    # NARMA-10 permits negative finite raw scores (1 - NRMSE) and rejects > 1.0.
    narma_sig = sig("narma10")
    neg_scores = np.linspace(-2.5, 0.2, 1024)
    cal = create_empirical_calibration(narma_sig, neg_scores, repetitions=20)
    assert cal.upper_bound == 1.0 and cal.null_mean < 0.0
    outcome = null_adjusted(-0.5, cal, key="narma10_score", scoring_window=350)
    assert outcome.raw == -0.5 and outcome.normalised is not None
    with pytest.raises(ValueError, match="bounds"):
        create_empirical_calibration(narma_sig, np.full(1024, 1.05), repetitions=20)
    with pytest.raises(ValueError, match="binary"):
        analytic_calibration(narma_sig)

    # Linear Memory Capacity uses dynamic max_lag upper bound (default 32.0).
    mc_default = create_empirical_calibration(
        sig("linear_memory_capacity"), np.full(1024, 1.5), repetitions=20
    )
    assert mc_default.upper_bound == 32.0
    mc_custom = create_empirical_calibration(
        sig("linear_memory_capacity", {"max_lag": 16}), np.full(1024, 1.2), repetitions=20
    )
    assert mc_custom.upper_bound == 16.0
    with pytest.raises(ValueError, match="bounds"):
        create_empirical_calibration(
            sig("linear_memory_capacity", {"max_lag": 16}), np.full(1024, 16.5), repetitions=20
        )
    with pytest.raises(ValueError, match="bounds"):
        create_empirical_calibration(
            sig("linear_memory_capacity"), np.full(1024, -0.1), repetitions=20
        )
