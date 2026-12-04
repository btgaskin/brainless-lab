"""Tests for the unqualified CPU/NumPy prototype node adapter."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import quadrants as qd
from brainlesslab import (
    EvaluationSpec,
    ExecutionSpec,
    Intervention,
    NumericalPolicy,
    TaskSpec,
    decode,
    task_outcome,
)
from brainlesslab.backend import initialise
from brainlesslab.models import falandays
from brainlesslab.models.prototype_numpy import (
    PROTOTYPE_WARNING,
    PrototypeModelBatch,
    PrototypeNode,
    PrototypeNodeProtocol,
    simulate_prototype,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_SCRIPT = REPO_ROOT / "python" / "examples" / "custom_numpy_node.py"


def _upload(value, dtype=qd.f64):
    np_dtype = np.int32 if dtype == qd.i32 else np.float32 if dtype == qd.f32 else np.float64
    host = np.array(value, dtype=np_dtype, order="C", copy=True)
    array = qd.ndarray(dtype, host.shape)
    array.from_numpy(host)
    return array


@dataclass
class _LeakyState:
    acts: np.ndarray
    weights: np.ndarray
    input_weights: np.ndarray
    output_mask: np.ndarray
    step_count: int = 0
    weights_frozen: bool = False
    plasticity_frozen: bool = False
    modulator_sum: float = 0.0


class _DeterministicLeakyNode(PrototypeNode):
    name = "deterministic_leaky_tanh"
    needs_noise = False
    supports_modulation = True

    def __init__(self, *, leak: float = 0.25, hebbian_rate: float = 0.0, use_noise: bool = False):
        self.leak = leak
        self.hebbian_rate = hebbian_rate
        self.needs_noise = use_noise

    def construct(
        self, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
    ) -> _LeakyState:
        weights = 0.2 * rng.standard_normal((count, count))
        np.fill_diagonal(weights, 0.0)
        input_weights = 0.5 * rng.standard_normal((count, n_inputs))
        output_mask = np.zeros((count, n_effectors), dtype=np.float64)
        for eff in range(n_effectors):
            output_mask[eff::n_effectors, eff] = 1.0
        return _LeakyState(
            acts=np.zeros(count, dtype=np.float64),
            weights=weights,
            input_weights=input_weights,
            output_mask=output_mask,
        )

    def step(
        self, state: _LeakyState, inputs: np.ndarray, noise: np.ndarray
    ) -> tuple[_LeakyState, np.ndarray, np.ndarray]:
        pre = state.acts
        drive = state.weights @ pre + state.input_weights @ inputs
        if self.needs_noise:
            drive = drive + 0.05 * noise
        acts = (1.0 - self.leak) * pre + self.leak * np.tanh(drive)
        if self.hebbian_rate > 0 and not state.weights_frozen and not state.plasticity_frozen:
            state.weights = np.clip(state.weights + self.hebbian_rate * np.outer(acts, pre), -2, 2)
        state.acts = acts
        state.step_count += 1
        counts = np.maximum(1.0, state.output_mask.sum(axis=0))
        effectors = 0.5 * (1.0 + (state.output_mask.T @ acts) / counts)
        return state, acts, effectors

    def modulate(self, state: _LeakyState, modulator: float) -> _LeakyState:
        state.modulator_sum += modulator
        return state

    def freeze_weights(self, state: _LeakyState) -> _LeakyState:
        state.weights_frozen = True
        return state

    def freeze_plasticity(self, state: _LeakyState) -> _LeakyState:
        state.weights_frozen = True
        state.plasticity_frozen = True
        return state

    def lesion_nodes(self, state: _LeakyState, node_mask: np.ndarray) -> _LeakyState:
        killed = np.asarray(node_mask, dtype=bool)
        state.acts[killed] = 0.0
        state.weights[killed, :] = 0.0
        state.weights[:, killed] = 0.0
        state.input_weights[killed, :] = 0.0
        return state

    def lesion_weights(self, state: _LeakyState, weight_mask: np.ndarray) -> _LeakyState:
        state.weights[np.asarray(weight_mask, dtype=bool)] = 0.0
        return state

    def snapshot(self, state: _LeakyState) -> dict[str, np.ndarray]:
        return {
            "acts": state.acts.copy(),
            "weights": state.weights.copy(),
            "step_count": np.array(state.step_count, dtype=np.int32),
            "modulator_sum": np.array(state.modulator_sum, dtype=np.float64),
        }


class _FalandaysNumpyReference(PrototypeNode):
    """Exact NumPy implementation of Falandays equations for conformance checking."""

    name = "falandays_numpy_ref"
    needs_noise = True

    def __init__(self, initial: falandays.InitialState) -> None:
        self._initial = initial

    def construct(
        self, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
    ) -> dict[str, np.ndarray]:
        del count, n_inputs, n_effectors, rng
        return {
            "acts": self._initial.acts.copy(),
            "targets": self._initial.targets.copy(),
            "spikes": self._initial.spikes.copy(),
            "weights": self._initial.weights.copy(),
            "weights_enabled": np.array(True),
            "learning_enabled": np.array(True),
        }

    def step(
        self, state: dict[str, np.ndarray], inputs: np.ndarray, noise: np.ndarray
    ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        init = self._initial
        cfg = init.config
        previous = state["spikes"].copy()
        acts = state["acts"] * (1.0 - cfg.leak)
        acts = acts + init.input_weights @ inputs + state["weights"] @ (previous * init.signs)
        threshold = state["targets"] * cfg.threshold_mult
        if cfg.drive == "oosawa":
            acts = acts + noise * (
                cfg.membrane_noise + cfg.noise_gain * np.maximum(0.0, threshold - acts)
            )
        if cfg.rectify:
            acts = np.maximum(0.0, acts)
        spikes = (acts >= threshold).astype(np.float64)
        acts = acts - spikes * threshold
        errors = acts - state["targets"]
        weights = state["weights"].copy()
        targets = state["targets"].copy()
        if cfg.learn_on and bool(state["learning_enabled"]):
            if bool(state["weights_enabled"]):
                for i in range(previous.size):
                    selected = (init.recurrent_mask[i] != 0) & (previous != 0)
                    count = np.count_nonzero(selected)
                    if count:
                        delta = errors[i] / count * cfg.lrate_wmat
                        if cfg.axis == "dale":
                            weights[i, selected] = np.maximum(
                                0.0, weights[i, selected] - delta * init.signs[selected]
                            )
                        else:
                            weights[i, selected] -= delta
                if cfg.axis == "dale" and np.any(
                    (init.recurrent_mask != 0) & (previous[None, :] != 0)
                ):
                    weights[init.recurrent_mask == 0] = 0.0
            targets = np.maximum(cfg.targ_min, targets + errors * cfg.lrate_targ)
        totals = spikes @ init.output_mask
        counts = init.output_mask.sum(axis=0)
        effectors = np.divide(totals, counts, out=np.zeros_like(totals), where=counts > 0)
        state["acts"] = acts
        state["targets"] = targets
        state["spikes"] = spikes
        state["weights"] = weights
        return state, spikes, effectors


def test_simulate_prototype_delayed_cue_and_tracking_with_task_outcome():
    node = _DeterministicLeakyNode(leak=0.3, hebbian_rate=1e-3)
    assert isinstance(node, PrototypeNodeProtocol)

    dc = simulate_prototype(
        node,
        TaskSpec("delayed_cue", {"delays": (0, 8)}),
        count=16,
        evaluation=EvaluationSpec(blocks=2, trials_per_block=4, root_seed=11),
        execution=ExecutionSpec(backend="cpu", batch_size=4),
    )
    dc_outcome = task_outcome(dc)
    assert not isinstance(dc_outcome, dict)
    assert dc_outcome.key == "recall_accuracy"
    assert dc_outcome.raw is not None and 0.0 <= dc_outcome.raw <= 1.0
    assert dc_outcome.normalised is not None
    assert dc_outcome.normalisation_status == "null_adjusted_analytic"
    assert dc.summaries[0].completed_trials == 8
    assert dc.summaries[0].failed_trials == 0
    assert dc.summaries[0].independent_blocks == 2
    assert dc.metadata["prototype_unqualified"] is True
    assert dc.metadata["adapter_name"] == node.name
    assert dc.metadata["warning"] == PROTOTYPE_WARNING
    assert dc.resolved.targets[0].target.composition.node.kind == f"prototype:{node.name}"

    tr = simulate_prototype(
        node,
        "tracking",
        count=16,
        evaluation=EvaluationSpec(blocks=2, trials_per_block=2, horizon=40, root_seed=12),
        execution=ExecutionSpec(backend="cpu", batch_size=2),
        diagnostic=True,
    )
    tr_outcome = task_outcome(tr)
    assert not isinstance(tr_outcome, dict)
    assert tr_outcome.key == "track_score"
    assert tr_outcome.raw is not None and -1.0 <= tr_outcome.raw <= 1.0
    assert tr_outcome.scoring_window == 40
    assert tr.summaries[0].completed_trials == 4
    assert tr.summaries[0].failed_trials == 0
    assert tr.metadata["prototype_unqualified"] is True


def test_exact_numerical_agreement_hand_calculated_and_falandays_parity():
    initialise(ExecutionSpec(backend="cpu"), NumericalPolicy("float64"))

    # 1. Hand-calculated leaky-tanh trajectory (atol=1e-12).
    leak = 0.4
    w = np.array([[0.0, 0.5], [-0.3, 0.0]], dtype=np.float64)
    w_in = np.array([[0.8, -0.2], [0.1, 0.7]], dtype=np.float64)
    out_mask = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    state0 = _LeakyState(
        acts=np.array([0.25, -0.5], dtype=np.float64),
        weights=w.copy(),
        input_weights=w_in.copy(),
        output_mask=out_mask.copy(),
    )
    node = _DeterministicLeakyNode(leak=leak, hebbian_rate=0.0)
    batch = PrototypeModelBatch(node, [state0], count=2, n_inputs=2, n_effectors=2, dtype="float64")

    inputs_seq = [
        np.array([1.0, 0.5], dtype=np.float64),
        np.array([-0.4, 0.9], dtype=np.float64),
        np.array([0.0, -1.0], dtype=np.float64),
    ]
    expected_acts = state0.acts.copy()
    active = _upload([1], qd.i32)
    zeros_noise = _upload(np.zeros((1, 2)), qd.f64)

    for u in inputs_seq:
        expected_acts = (1.0 - leak) * expected_acts + leak * np.tanh(w @ expected_acts + w_in @ u)
        expected_eff = 0.5 * (1.0 + out_mask.T @ expected_acts)
        batch.step(_upload(u[None, :], qd.f64), zeros_noise, active)
        np.testing.assert_allclose(
            batch.activity.to_numpy()[0], expected_acts, rtol=0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            batch.effectors.to_numpy()[0], expected_eff, rtol=0.0, atol=1e-12
        )
        assert int(batch.finite.to_numpy()[0]) == 1

    # 2. Exact parity with compiled falandays.ModelBatch on identical InitialState & inputs.
    rng = np.random.Generator(np.random.Philox(42))
    cfg = falandays.FalandaysConfig(drive="oosawa", membrane_noise=0.05, noise_gain=0.1)
    init = falandays.construct(cfg, count=12, n_inputs=4, n_effectors=2, rng=rng)
    compiled = falandays.ModelBatch([init], dtype="float64")
    proto_adapter = _FalandaysNumpyReference(init)
    proto_init = proto_adapter.construct(12, 4, 2, rng)
    proto_batch = PrototypeModelBatch(
        proto_adapter, [proto_init], count=12, n_inputs=4, n_effectors=2, dtype="float64"
    )
    drive_rng = np.random.Generator(np.random.Philox(99))
    for _ in range(15):
        u = drive_rng.standard_normal((1, 4))
        z = drive_rng.standard_normal((1, 12))
        u_dev, z_dev = _upload(u, qd.f64), _upload(z, qd.f64)
        compiled.step(u_dev, z_dev, active)
        proto_batch.step(u_dev, z_dev, active)
        np.testing.assert_allclose(
            proto_batch.activity.to_numpy(), compiled.activity.to_numpy(), rtol=0.0, atol=1e-12
        )
        np.testing.assert_allclose(
            proto_batch.effectors.to_numpy(), compiled.effectors.to_numpy(), rtol=0.0, atol=1e-12
        )
        assert int(proto_batch.finite.to_numpy()[0]) == int(compiled.finite.to_numpy()[0]) == 1


def test_reset_isolation_batch_independence_and_reproducibility():
    initialise(ExecutionSpec(backend="cpu"), NumericalPolicy("float64"))
    node = _DeterministicLeakyNode(leak=0.35, hebbian_rate=0.05, use_noise=True)
    rng0 = np.random.Generator(np.random.Philox(7))
    rng1 = np.random.Generator(np.random.Philox(8))
    s0 = node.construct(6, 3, 2, rng0)
    s1 = node.construct(6, 3, 2, rng1)
    original_w0 = s0.weights.copy()

    batch = PrototypeModelBatch(node, [s0, s1], count=6, n_inputs=3, n_effectors=2, dtype="float64")
    # Mutating caller's initial object must not affect stored reset backup.
    s0.weights.fill(999.0)

    both = _upload([1, 1], qd.i32)
    u = _upload([[0.5, -0.2, 0.3], [-0.1, 0.4, 0.2]], qd.f64)
    z = _upload(np.ones((2, 6)) * 0.25, qd.f64)
    batch.step(u, z, both)
    first_act_0 = batch.activity.to_numpy()[0].copy()
    first_eff_0 = batch.effectors.to_numpy()[0].copy()
    slot1_snap_before = batch.snapshot()["weights"][1].copy()

    batch.step(u, z, both)
    # Reset only slot 0; slot 1 must remain untouched.
    only0 = _upload([1, 0], qd.i32)
    batch.reset(only0)
    snap_after_reset = batch.snapshot()
    np.testing.assert_allclose(snap_after_reset["weights"][0], original_w0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(snap_after_reset["activity"][0], np.zeros(6), rtol=0.0, atol=0.0)
    assert not np.allclose(snap_after_reset["weights"][1], slot1_snap_before)

    # Stepping slot 0 again replays the exact first step identically.
    batch.step(u, z, only0)
    np.testing.assert_allclose(batch.activity.to_numpy()[0], first_act_0, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(batch.effectors.to_numpy()[0], first_eff_0, rtol=0.0, atol=1e-12)

    # End-to-end deterministic reproducibility & batch-size invariance.
    eval_spec = EvaluationSpec(blocks=2, trials_per_block=3, root_seed=2025)
    task = TaskSpec("delayed_cue", {"delays": (0, 4)})
    a = simulate_prototype(
        node, task, count=10, evaluation=eval_spec, execution=ExecutionSpec(batch_size=1)
    )
    b = simulate_prototype(
        node, task, count=10, evaluation=eval_spec, execution=ExecutionSpec(batch_size=6)
    )
    assert a.trials == b.trials
    assert a.summaries == b.summaries
    assert all("drive" in t.seeds for t in a.trials)

    # Construction scopes produce exact expected wiring counts.
    for scope, expected_wirings in (("evaluation", 1), ("block", 2), ("trial", 6)):
        scoped = simulate_prototype(
            node,
            task,
            count=8,
            evaluation=EvaluationSpec(
                blocks=2, trials_per_block=3, construction_scope=scope, root_seed=99
            ),
            execution=ExecutionSpec(batch_size=4),
        )
        assert len({t.wiring_id for t in scoped.trials}) == expected_wirings


@pytest.mark.parametrize("backend", ["metal", "cuda"])
def test_rejects_non_cpu_backends(backend):
    node = _DeterministicLeakyNode()
    numerics = NumericalPolicy("float32") if backend == "metal" else NumericalPolicy("float64")
    with pytest.raises(ValueError, match="CPU only"):
        simulate_prototype(
            node,
            TaskSpec("delayed_cue", {"delays": (0,)}),
            count=8,
            numerics=numerics,
            execution=ExecutionSpec(backend=backend),
        )


@pytest.mark.parametrize("evidence", ["confirmed", "promoted"])
def test_rejects_confirmed_or_promoted_evidence(evidence):
    node = _DeterministicLeakyNode()
    with pytest.raises(ValueError, match="confirmed or promoted"):
        simulate_prototype(
            node,
            TaskSpec("delayed_cue", {"delays": (0,)}),
            count=8,
            evidence=evidence,
        )


class _FaultyNode(PrototypeNode):
    name = "faulty_node"

    def __init__(self, mode: str, fail_tick: int = 2) -> None:
        self.mode = mode
        self.fail_tick = fail_tick

    def construct(
        self, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
    ) -> dict[str, int]:
        del rng
        return {"count": count, "n_effectors": n_effectors, "tick": 0}

    def step(
        self, state: dict[str, int], inputs: np.ndarray, noise: np.ndarray
    ) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
        del inputs, noise
        state["tick"] += 1
        act = np.zeros(state["count"], dtype=np.float64)
        eff = np.full(state["n_effectors"], 0.5, dtype=np.float64)
        if state["tick"] == self.fail_tick:
            if self.mode == "nan_activity":
                act[0] = np.nan
            elif self.mode == "inf_activity":
                act[0] = np.inf
            elif self.mode == "nan_effector":
                eff[0] = np.nan
            elif self.mode == "high_effector":
                eff[0] = 1.01
            elif self.mode == "low_effector":
                eff[0] = -0.01
        return state, act, eff


@pytest.mark.parametrize(
    "mode",
    ["nan_activity", "inf_activity", "nan_effector", "high_effector", "low_effector"],
)
def test_nonfinite_and_out_of_range_effectors_latch_permanently_and_fail_trials(mode):
    initialise(ExecutionSpec(backend="cpu"), NumericalPolicy("float64"))
    faulty = _FaultyNode(mode=mode, fail_tick=2)

    # Direct PrototypeModelBatch latching check: once failed on tick 2, tick 3 stays latched 0.
    s0 = faulty.construct(4, 3, 2, np.random.Generator(np.random.Philox(1)))
    batch = PrototypeModelBatch(faulty, [s0], count=4, n_inputs=3, n_effectors=2, dtype="float64")
    active = _upload([1], qd.i32)
    u = _upload(np.zeros((1, 3)), qd.f64)
    z = _upload(np.zeros((1, 4)), qd.f64)

    batch.step(u, z, active)
    assert int(batch.finite.to_numpy()[0]) == 1
    batch.step(u, z, active)
    assert int(batch.finite.to_numpy()[0]) == 0
    # Tick 3 would otherwise return finite [0.5, 0.5], but latch must stay 0 until reset.
    batch.step(u, z, active)
    assert int(batch.finite.to_numpy()[0]) == 0
    batch.reset(active)
    assert int(batch.finite.to_numpy()[0]) == 1

    # End-to-end simulate_prototype marks trials failed and invalidates summary outcome.
    result = simulate_prototype(
        faulty,
        TaskSpec("delayed_cue", {"delays": (0,)}),
        count=4,
        evaluation=EvaluationSpec(blocks=2, trials_per_block=2, root_seed=5),
        execution=ExecutionSpec(batch_size=2),
    )
    assert all(t.status == "failed" for t in result.trials)
    assert all(t.outcome.raw is None for t in result.trials)
    assert all(t.error is not None for t in result.trials)
    assert result.summaries[0].failed_trials == 4
    assert result.summaries[0].completed_trials == 0
    assert result.summaries[0].outcome.raw is None
    assert result.summaries[0].raw_interval is None
    assert result.summaries[0].adjusted is None


def test_optional_hooks_interventions_probe_events_and_snapshot_ownership():
    initialise(ExecutionSpec(backend="cpu"), NumericalPolicy("float64"))
    node = _DeterministicLeakyNode(leak=0.3, hebbian_rate=0.05)
    rng = np.random.Generator(np.random.Philox(33))
    s0 = node.construct(6, 3, 2, rng)
    s1 = node.construct(6, 3, 2, rng)
    batch = PrototypeModelBatch(node, [s0, s1], count=6, n_inputs=3, n_effectors=2, dtype="float64")

    only0 = _upload([1, 0], qd.i32)
    batch.modulate(_upload([1.5, -2.0], qd.f64), only0)
    snap = batch.snapshot()
    assert snap["modulator_sum"][0] == pytest.approx(1.5)
    assert snap["modulator_sum"][1] == pytest.approx(0.0)
    # Snapshot arrays must be independent copies.
    snap["weights"][0].fill(-99.0)
    assert not np.all(batch.snapshot()["weights"][0] == -99.0)

    # Lesion nodes & weights affect only active slots.
    node_mask = np.array([True, False, False, False, False, False])
    batch.lesion_nodes(only0, node_mask)
    after_node_lesion = batch.snapshot()["weights"]
    assert np.all(after_node_lesion[0, 0, :] == 0.0)
    assert np.all(after_node_lesion[0, :, 0] == 0.0)
    assert np.any(after_node_lesion[1, 0, :] != 0.0)

    weight_mask = np.zeros((6, 6), dtype=bool)
    weight_mask[1, 2] = True
    batch.lesion_weights(only0, weight_mask)
    assert batch.snapshot()["weights"][0, 1, 2] == 0.0

    # Non-finite modulator latches failure.
    batch.modulate(_upload([np.nan, 0.0], qd.f64), only0)
    assert int(batch.finite.to_numpy()[0]) == 0
    assert int(batch.finite.to_numpy()[1]) == 1

    # Interventions and probe_events decoding work end-to-end.
    result = simulate_prototype(
        node,
        TaskSpec("delayed_cue", {"delays": (2,)}),
        count=8,
        evaluation=EvaluationSpec(blocks=1, trials_per_block=12, root_seed=19),
        execution=ExecutionSpec(batch_size=4, recording="probe_events"),
        interventions=(Intervention(1, "freeze_weights"), Intervention(2, "shuffle_input")),
    )
    assert all(t.status == "completed" for t in result.trials)
    assert all("input_shuffle" in t.seeds for t in result.trials)
    assert len(result.events) == 36
    assert len(result.probe_trials) == 12
    decoded = decode(
        result.events,
        result.probe_trials,
        fit_trials=4,
        validation_trials=4,
        evaluation_trials=4,
    )
    assert len(decoded) == 3

    # Minimal duck-typed adapter without optional hooks works for simulation,
    # and raises NotImplementedError when missing optional hooks are invoked.
    class _MinimalDuck:
        name = "minimal_duck"

        def construct(self, count, n_inputs, n_effectors, rng):
            del n_inputs, rng
            return (count, n_effectors)

        def step(self, state, inputs, noise):
            del inputs, noise
            count, n_eff = state
            return state, np.zeros(count), np.full(n_eff, 0.5)

    duck = _MinimalDuck()
    duck_batch = PrototypeModelBatch(
        duck,
        [duck.construct(4, 3, 2, rng)],
        count=4,
        n_inputs=3,
        n_effectors=2,
        dtype="float64",
    )
    with pytest.raises(NotImplementedError):
        duck_batch.freeze_weights(_upload([1], qd.i32))
    with pytest.raises(NotImplementedError):
        duck_batch.lesion_nodes(_upload([1], qd.i32), np.zeros(4, dtype=bool))


def test_custom_numpy_node_example_executes_cleanly():
    proc = subprocess.run(
        [sys.executable, str(EXAMPLE_SCRIPT)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "delayed_cue" in proc.stdout
    assert "tracking" in proc.stdout
    assert "prototype_unqualified=True" in proc.stdout
    assert PROTOTYPE_WARNING in proc.stdout
