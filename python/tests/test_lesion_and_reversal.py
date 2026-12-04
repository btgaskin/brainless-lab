"""Tests for lesion interventions, expanded reversal presets, and per-tick task.modulator."""

import math
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import quadrants as qd
from brainlesslab.specs import (
    EvaluationTarget,
    ExecutionSpec,
    Intervention,
    NodeSpec,
    TaskSpec,
)
from brainlesslab.tasks import TaskBatch, capacity_probe_presets, definition, prepare, resolve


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
            offline_cache_file_path=str(
                Path(tempfile.gettempdir()) / "brainlesslab-lesion-qd-cache"
            ),
        )


def _upload(values, dtype=qd.f64):
    host = np.array(
        values, dtype=np.int32 if dtype == qd.i32 else np.float32 if dtype == qd.f32 else np.float64
    )
    array = qd.ndarray(dtype, host.shape)
    array.from_numpy(host)
    return array


def _run_oracle(initials, horizon=None):
    batch = TaskBatch(initials)
    active = _upload(np.ones(len(initials)), qd.i32)
    randoms = _upload(np.full(len(initials), 0.6))
    for _ in range(horizon or max(v.definition.default_horizon for v in initials)):
        for frame in range(1, batch.definition.neural_frames + 1):
            batch.encode(frame, active)
            effectors = batch.control("oracle", randoms, active)
            batch.accumulate(effectors, frame, active)
        batch.advance(effectors, active)
    return batch


def test_intervention_lesion_validation_and_spec_expansions():
    for kind in ("falandays", "sorn", "esn", "lif", "rstdp"):
        assert NodeSpec(kind).kind == kind
    with pytest.raises(ValueError):
        NodeSpec("ctrnn")

    assert ExecutionSpec(recording="rc_states").recording == "rc_states"

    for verb in ("lesion_nodes", "lesion_weights"):
        item = Intervention(10, verb, fraction=0.25)
        assert item.fraction == 0.25 and isinstance(item.fraction, float)
        for bad in (None, 0.0, 1.0, -0.2, 1.5, math.nan, math.inf, True, False):
            with pytest.raises(ValueError, match="fraction"):
                Intervention(10, verb, fraction=bad)

    for verb in ("freeze_weights", "freeze_plasticity", "blind_input", "shuffle_input"):
        assert Intervention(5, verb).fraction is None
        with pytest.raises(ValueError, match="fraction"):
            Intervention(5, verb, fraction=0.5)

    # Duplicate (tick, verb) is still rejected even if fractions differ.
    with pytest.raises(ValueError, match="duplicate"):
        EvaluationTarget(
            "t",
            interventions=(
                Intervention(10, "lesion_nodes", 0.2),
                Intervention(10, "lesion_nodes", 0.4),
            ),
        )
    # Distinct verbs at same tick or same verb at different ticks are allowed.
    target = EvaluationTarget(
        "t",
        interventions=(
            Intervention(10, "lesion_nodes", 0.2),
            Intervention(10, "lesion_weights", 0.3),
            Intervention(20, "lesion_nodes", 0.2),
        ),
    )
    assert len(target.interventions) == 3


def test_all_72_presets_and_nine_reversal_cells():
    presets = capacity_probe_presets()
    assert len(presets) == len({p.id for p in presets}) == 72
    reversals = [p for p in presets if p.task == "reversal_adaptation"]
    assert len(reversals) == 9
    assert reversals[0].id == "reversal_adaptation__single_reversal"
    assert reversals[0].horizon == 96 * 24

    initials = [
        prepare(TaskSpec(p.task, p.task_options), np.random.default_rng(200 + i))
        for i, p in enumerate(reversals)
    ]
    for preset, initial in zip(reversals, initials, strict=True):
        m = initial.options["num_reversals"]
        w = initial.options["scored_post_rounds"]
        revs = initial.metadata["reversal_rounds"]
        assert len(revs) == m
        assert initial.metadata["reversal_round"] == revs[0]
        assert initial.stimuli.shape[0] == preset.horizon
        for idx in range(m - 1):
            assert revs[idx + 1] - revs[idx] >= w

    batch = _run_oracle(initials, horizon=max(p.horizon for p in reversals))
    snap = batch.snapshot()
    np.testing.assert_array_equal(snap["done"], np.ones(len(reversals)))
    np.testing.assert_array_equal(snap["finite"], np.ones(len(reversals)))
    expected = [
        (v.options["scored_post_rounds"] - 1) / v.options["scored_post_rounds"] for v in initials
    ]
    np.testing.assert_allclose(snap["outcome"], expected, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(snap["ticks"], [v.stimuli.shape[0] for v in initials])


def test_reversal_backward_compatibility_and_option_validation():
    # Default options match the exact legacy single-reversal schedule.
    initial = prepare(TaskSpec("reversal_adaptation"), np.random.default_rng(42))
    assert initial.options["num_reversals"] == 1
    assert initial.options["scored_post_rounds"] == 16
    assert initial.options["delay_ticks"] == 0
    assert initial.stimuli.shape == (96 * 24, 8)
    # With delay_ticks=0, cue channel stays on during cue + response ticks.
    cue_chan = 0 if initial.stimuli[0, 0] == 1 else 1
    np.testing.assert_array_equal(initial.stimuli[:16, cue_chan], np.ones(16))

    # With delay_ticks > 0, cue is off during delay and response ticks.
    delayed = prepare(
        TaskSpec("reversal_adaptation", {"delay_ticks": 6}), np.random.default_rng(42)
    )
    assert delayed.stimuli.shape == (96 * 30, 8)
    cue_chan = 0 if delayed.stimuli[0, 0] == 1 else 1
    np.testing.assert_array_equal(delayed.stimuli[:8, cue_chan], np.ones(8))
    np.testing.assert_array_equal(delayed.stimuli[8:22, cue_chan], np.zeros(14))
    np.testing.assert_array_equal(delayed.stimuli[14:22, 2], np.ones(8))

    for bad_opts in (
        {"num_reversals": 0},
        {"num_reversals": 5},
        {"scored_post_rounds": 3},
        {"delay_ticks": -1},
        {"num_reversals": 3, "scored_post_rounds": 16, "reversal_range": (32, 60)},
        {"num_reversals": 2, "scored_post_rounds": 16, "rounds": 48, "reversal_range": (20, 40)},
    ):
        with pytest.raises(ValueError):
            resolve(TaskSpec("reversal_adaptation", bad_opts))


def test_modulator_pulses_tracking_pong_cartpole():
    # 1. Tracking: cos(wrap(theta - phi, pi)) on active world, 0.0 on inactive.
    t_init = prepare(TaskSpec("tracking", {"randomize_start": False}), np.random.default_rng(1))
    t_batch = TaskBatch([t_init, t_init])
    np.testing.assert_array_equal(t_batch.modulator.to_numpy(), [0.0, 0.0])
    active = _upload([1, 0], qd.i32)
    t_batch.advance(_upload([[0.25, 0.0], [0.0, 0.0]]), active)
    snap = t_batch.snapshot()
    err = (snap["theta"][0] - snap["phi"][0] + math.pi) % (2 * math.pi) - math.pi
    assert snap["modulator"][0] == pytest.approx(math.cos(err), abs=1e-12)
    assert snap["modulator"][1] == 0.0

    # 2. Pong: +1.0 on hit tick, -1.0 on miss tick, 0.0 on normal flight tick.
    p_base = prepare(TaskSpec("pong"), np.random.default_rng(3), horizon=20)
    hit_phys = p_base.physical.copy()
    # x -> 113 <= 115, |y - paddle| = 0 -> HIT
    hit_phys[:7] = [118.0, 250.0, 250.0, -5.0, 0.0, 0.0, 0.0]
    miss_phys = p_base.physical.copy()
    miss_phys[:7] = [2.0, 250.0, 450.0, -5.0, 0.0, 1.0, 0.0]  # x -> -3 < 0 -> MISS
    fly_phys = p_base.physical.copy()
    fly_phys[:7] = [500.0, 250.0, 250.0, -5.0, 0.0, 0.0, 0.0]  # normal flight -> 0.0
    p_batch = TaskBatch(
        [
            replace(p_base, physical=hit_phys),
            replace(p_base, physical=miss_phys),
            replace(p_base, physical=fly_phys),
        ]
    )
    p_batch.advance(_upload([[0.0, 0.0]] * 3), _upload([1, 1, 1], qd.i32))
    np.testing.assert_array_equal(p_batch.modulator.to_numpy(), [1.0, -1.0, 0.0])

    # 3. CartPole: +1.0 on alive step, -1.0 on failure step, 0.0 once already done.
    c_base = prepare(TaskSpec("cartpole_plank_easy"), np.random.default_rng(5))
    alive_phys = c_base.physical.copy()
    alive_phys[:4] = [0.0, 0.0, 0.0, 0.0]
    fail_phys = c_base.physical.copy()
    fail_phys[:4] = [2.39, 10.0, 0.0, 0.0]  # x + 0.02*10 = 2.59 > 2.4 -> FAIL
    c_batch = TaskBatch([replace(c_base, physical=alive_phys), replace(c_base, physical=fail_phys)])
    c_active = _upload([1, 1], qd.i32)
    c_batch.accumulate(_upload([[1.0, 0.0], [1.0, 0.0]]), 1, c_active)
    c_batch.advance(_upload([[1.0, 0.0], [1.0, 0.0]]), c_active)
    np.testing.assert_array_equal(c_batch.modulator.to_numpy(), [1.0, -1.0])
    np.testing.assert_array_equal(c_batch.done.to_numpy(), [0, 1])
    # Next tick: failed world stays done and its modulator resets cleanly to 0.0.
    c_batch.advance(_upload([[1.0, 0.0], [1.0, 0.0]]), c_active)
    np.testing.assert_array_equal(c_batch.modulator.to_numpy(), [1.0, 0.0])


def test_modulator_pulses_reversal_and_strict_zero_on_non_feedback_probes():
    # Reversal adaptation: +1 on correct round completion, -1 on incorrect, 0 on other ticks;
    # strictly 0 when feedback_mode == "hidden".
    vis = prepare(
        TaskSpec(
            "reversal_adaptation",
            {
                "rounds": 48,
                "cue_ticks": 2,
                "response_ticks": 2,
                "feedback_ticks": 2,
                "reversal_range": (24, 24),
            },
        ),
        np.random.default_rng(7),
    )
    hid = prepare(
        TaskSpec(
            "reversal_adaptation",
            {
                "rounds": 48,
                "cue_ticks": 2,
                "response_ticks": 2,
                "feedback_ticks": 2,
                "reversal_range": (24, 24),
                "feedback_mode": "hidden",
            },
        ),
        np.random.default_rng(7),
    )
    batch = TaskBatch([vis, hid])
    active = _upload([1, 1], qd.i32)
    # Round 0: ticks 0,1 cue; ticks 2,3 response (completion at tick 3); ticks 4,5 feedback.
    # Round 1: ticks 6,7 cue; ticks 8,9 response (completion at tick 9); ticks 10,11 feedback.
    # Choose correct on round 0 and wrong on round 1.
    label0, label1 = int(vis.labels[0]), int(vis.labels[1])
    correct_eff = [1.0, 0.0] if label0 == 1 else [0.0, 1.0]
    wrong_eff = [0.0, 1.0] if label1 == 1 else [1.0, 0.0]
    for tick in range(12):
        eff = correct_eff if tick < 6 else wrong_eff
        batch.advance(_upload([eff, eff]), active)
        mod = batch.modulator.to_numpy()
        assert mod[1] == 0.0  # Hidden feedback NEVER emits a modulator pulse.
        if tick == 3:
            assert mod[0] == 1.0
        elif tick == 9:
            assert mod[0] == -1.0
        else:
            assert mod[0] == 0.0

    # All 6 non-feedback episodic probes must keep modulator strictly 0.0 on every tick.
    probe_specs = (
        TaskSpec("delayed_cue", {"cue_ticks": 2, "delays": (2,), "response_ticks": 2}),
        TaskSpec("recall_interference", {"cue_ticks": 2, "delay": 32, "response_ticks": 2}),
        TaskSpec("delayed_xor", {"cue_ticks": 2, "gap": 2, "response_ticks": 2}),
        TaskSpec(
            "evidence_accumulation",
            {"pulse_count": 4, "evidence_fraction": 0.5, "response_ticks": 2},
        ),
        TaskSpec(
            "context_integration",
            {"cue_ticks": 2, "pulse_count": 4, "evidence_fraction": 0.5, "response_ticks": 2},
        ),
        TaskSpec(
            "temporal_order", {"cue_ticks": 2, "gap": 2, "terminal_ticks": 2, "response_ticks": 2}
        ),
    )
    for spec in probe_specs:
        initial = prepare(spec, np.random.default_rng(13))
        b = TaskBatch([initial])
        act = _upload([1], qd.i32)
        rand = _upload([0.5])
        for _ in range(definition(spec).default_horizon):
            b.encode(1, act)
            eff = b.control("oracle", rand, act)
            b.accumulate(eff, 1, act)
            b.advance(eff, act)
            assert b.modulator.to_numpy()[0] == 0.0
