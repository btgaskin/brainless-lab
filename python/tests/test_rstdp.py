"""Independent equation and contract tests for the three-factor R-STDP model."""

import math
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import quadrants as qd
from brainlesslab.models.rstdp import (
    InitialState,
    ModelBatch,
    RSTDPConfig,
    construct,
    memory_bytes,
)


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
            debug=True,
            raise_on_templated_floats=True,
            offline_cache_file_path=str(
                Path(tempfile.gettempdir()) / "brainlesslab-rstdp-qd-cache"
            ),
        )


def upload(values, dtype=qd.f64):
    np_dtype = np.int32 if dtype == qd.i32 else np.float32 if dtype == qd.f32 else np.float64
    host = np.ascontiguousarray(values, dtype=np_dtype)
    array = qd.ndarray(dtype, host.shape)
    array.from_numpy(host)
    return array


def qd_real(dtype_name: str):
    return qd.f64 if np.dtype(dtype_name) == np.dtype("float64") else qd.f32


def reference_init(initial: InitialState) -> dict[str, np.ndarray | int]:
    n = initial.v0.size
    r = initial.input_weights.shape[1]
    e = initial.output_mask.shape[1]
    return {
        "v": initial.v0.copy(),
        "refrac": np.zeros(n, dtype=np.int32),
        "spikes": np.zeros(n, dtype=np.float64),
        "prev_spikes": np.zeros(n, dtype=np.float64),
        "readout": np.zeros(e, dtype=np.float64),
        "thresh": initial.thresh0.copy(),
        "pre_trace": np.zeros(n, dtype=np.float64),
        "post_trace": np.zeros(n, dtype=np.float64),
        "in_trace": np.zeros(r, dtype=np.float64),
        "wmat": initial.wmat.copy(),
        "wmask": initial.wmask.copy(),
        "w_in": initial.input_weights.copy(),
        "elig": np.zeros((n, n), dtype=np.float64),
        "elig_in": np.zeros((n, r), dtype=np.float64),
        "lesioned_nodes": np.zeros(n, dtype=np.int32),
        "weights_frozen": 0,
        "plasticity_frozen": 0,
        "finite": 1,
    }


def reference_step(
    initial: InitialState,
    state: dict,
    inputs: np.ndarray,
    noise: np.ndarray,
) -> dict:
    """Independent NumPy reference for one R-STDP step."""
    c = initial.config
    n = initial.v0.size
    r_dim = initial.input_weights.shape[1]
    e_dim = initial.output_mask.shape[1]

    alpha_m = c.dt / c.tau_m
    alpha_r = 1.0 / c.readout_tau
    decay_pre = math.exp(-c.dt / c.tau_pre)
    decay_post = math.exp(-c.dt / c.tau_post)
    decay_elig = math.exp(-c.dt / c.tau_elig)

    prev_spikes = state["spikes"].copy()
    v = state["v"].copy()
    refrac = state["refrac"].copy()
    spikes = np.zeros(n, dtype=np.float64)
    lesioned = state["lesioned_nodes"]
    wmat = state["wmat"]
    wmask = state["wmask"]
    w_in = state["w_in"]
    thresh = state["thresh"].copy()

    finite = int(state["finite"])

    for i in range(n):
        if lesioned[i] != 0:
            v[i] = c.v_rest
            spikes[i] = 0.0
            refrac[i] = 0
        else:
            i_ext = float(np.sum(w_in[i] * inputs * (initial.input_mask[i] != 0)))
            i_rec = float(np.sum(wmat[i] * (prev_spikes * initial.signs) * (wmask[i] != 0)))
            if not (
                math.isfinite(i_ext)
                and math.isfinite(i_rec)
                and math.isfinite(float(noise[i]))
                and math.isfinite(float(thresh[i]))
            ):
                finite = 0
            if refrac[i] > 0:
                v[i] = c.v_reset
                spikes[i] = 0.0
                refrac[i] -= 1
            else:
                v_next = (
                    v[i]
                    + alpha_m * (-(v[i] - c.v_rest) + i_rec + i_ext)
                    + c.noise_std * float(noise[i])
                )
                if not math.isfinite(v_next):
                    finite = 0
                if v_next >= thresh[i]:
                    spikes[i] = 1.0
                    v[i] = c.v_reset
                    refrac[i] = c.refractory_ticks
                else:
                    spikes[i] = 0.0
                    v[i] = v_next
                    refrac[i] = 0

    in_trace = decay_pre * state["in_trace"] + inputs

    elig = state["elig"].copy()
    elig_in = state["elig_in"].copy()
    pre_trace_old = state["pre_trace"]
    post_trace_old = state["post_trace"]

    for i in range(n):
        if lesioned[i] != 0:
            elig[i, :] = 0.0
            elig_in[i, :] = 0.0
            continue
        post_dec = decay_post * post_trace_old[i]
        for j in range(n):
            if wmask[i, j] != 0 and initial.signs[j] > 0 and lesioned[j] == 0:
                pre_dec = decay_pre * pre_trace_old[j]
                delta = c.a_plus * pre_dec * spikes[i] - c.a_minus * post_dec * spikes[j]
                e_new = decay_elig * elig[i, j] + delta
                if not math.isfinite(e_new):
                    finite = 0
                elig[i, j] = np.clip(e_new, -c.elig_clip, c.elig_clip)
            else:
                elig[i, j] = 0.0

        for r in range(r_dim):
            if c.plastic_inputs and initial.input_mask[i, r] != 0:
                delta_in = c.a_plus * in_trace[r] * spikes[i] - c.a_minus * post_dec * inputs[r]
                e_in_new = decay_elig * elig_in[i, r] + delta_in
                if not math.isfinite(e_in_new):
                    finite = 0
                elig_in[i, r] = np.clip(e_in_new, -c.elig_clip, c.elig_clip)
            else:
                elig_in[i, r] = 0.0

        if c.homeostasis_on and c.learn_on and state["plasticity_frozen"] == 0:
            t_new = thresh[i] + c.eta_ip * (spikes[i] - c.target_rate)
            if not math.isfinite(t_new):
                finite = 0
            thresh[i] = np.clip(t_new, c.thresh_min, c.thresh_max)

    pre_trace = np.where(lesioned != 0, 0.0, decay_pre * pre_trace_old + spikes)
    post_trace = np.where(lesioned != 0, 0.0, decay_post * post_trace_old + spikes)

    readout = state["readout"].copy()
    for e in range(e_dim):
        denom = float(np.sum(initial.output_mask[:, e]))
        inst = float(np.sum(spikes * initial.output_mask[:, e])) / denom if denom > 0 else 0.0
        readout[e] = (1.0 - alpha_r) * readout[e] + alpha_r * inst

    if not (
        np.all(np.isfinite(v))
        and np.all(np.isfinite(thresh))
        and np.all(np.isfinite(pre_trace))
        and np.all(np.isfinite(post_trace))
        and np.all(np.isfinite(in_trace))
        and np.all(np.isfinite(readout))
    ):
        finite = 0

    return {
        "v": v,
        "refrac": refrac,
        "spikes": spikes,
        "prev_spikes": prev_spikes,
        "readout": readout,
        "thresh": thresh,
        "pre_trace": pre_trace,
        "post_trace": post_trace,
        "in_trace": in_trace,
        "wmat": wmat.copy(),
        "wmask": wmask.copy(),
        "w_in": w_in.copy(),
        "elig": elig,
        "elig_in": elig_in,
        "lesioned_nodes": lesioned.copy(),
        "weights_frozen": state["weights_frozen"],
        "plasticity_frozen": state["plasticity_frozen"],
        "finite": finite,
    }


def reference_modulate(initial: InitialState, state: dict, modulator: float) -> dict:
    """Independent NumPy reference for one R-STDP modulation pulse."""
    c = initial.config
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in state.items()}
    if not math.isfinite(modulator):
        out["finite"] = 0
        return out
    if (
        out["finite"] != 0
        and c.learn_on
        and out["weights_frozen"] == 0
        and out["plasticity_frozen"] == 0
        and modulator != 0.0
    ):
        scale = c.eta_rstdp * modulator
        exc_mask = (out["wmask"] != 0) & (initial.signs[None, :] > 0)
        w_new = np.where(exc_mask, out["wmat"] + scale * out["elig"], out["wmat"])
        if not np.all(np.isfinite(w_new)):
            out["finite"] = 0
        out["wmat"] = np.where(exc_mask, np.clip(w_new, 0.0, c.w_max), out["wmat"])
        if c.plastic_inputs:
            in_mask = initial.input_mask != 0
            w_in_new = np.where(in_mask, out["w_in"] + scale * out["elig_in"], out["w_in"])
            if not np.all(np.isfinite(w_in_new)):
                out["finite"] = 0
            out["w_in"] = np.where(in_mask, np.clip(w_in_new, 0.0, c.w_max), out["w_in"])
    return out


def test_config_and_initial_state_validation():
    assert ModelBatch.supports_modulation is True
    assert memory_bytes(64, 8, 4) > memory_bytes(16, 8, 4) > 0

    with pytest.raises(ValueError, match="tau_elig"):
        RSTDPConfig(tau_elig=0.0)
    with pytest.raises(ValueError, match="inhibitory_fraction"):
        RSTDPConfig(inhibitory_fraction=1.0)
    with pytest.raises(ValueError, match="readout_tau"):
        RSTDPConfig(readout_tau=0.5)
    with pytest.raises(ValueError, match="thresh_min"):
        RSTDPConfig(thresh_min=3.0, thresh_max=2.0)
    with pytest.raises(TypeError, match="refractory_ticks"):
        RSTDPConfig(refractory_ticks=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="learn_on"):
        RSTDPConfig(learn_on=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="port_mode"):
        RSTDPConfig(port_mode="invalid")  # type: ignore[arg-type]

    initial = construct(RSTDPConfig(), 10, 3, 2, np.random.Generator(np.random.Philox(7)))
    assert not initial.wmat.flags.writeable
    assert not initial.wmask.flags.writeable
    assert not initial.signs.flags.writeable
    assert not initial.input_weights.flags.writeable
    assert not initial.input_mask.flags.writeable
    assert not initial.output_mask.flags.writeable
    assert not initial.v0.flags.writeable
    assert not initial.thresh0.flags.writeable
    assert np.all(np.diag(initial.wmask) == 0)

    with pytest.raises(ValueError, match="binary before"):
        replace(initial, wmask=np.full((10, 10), 0.5))
    with pytest.raises(ValueError, match="signs"):
        replace(initial, signs=np.zeros(10, dtype=np.int32))


def test_construct_determinism_and_port_modes():
    cfg_fd = RSTDPConfig(port_mode="fixed_degree", port_degree=4, inhibitory_fraction=0.25)
    a = construct(cfg_fd, 12, 3, 2, np.random.Generator(np.random.Philox(42)))
    b = construct(cfg_fd, 12, 3, 2, np.random.Generator(np.random.Philox(42)))
    for field in (
        "wmat",
        "wmask",
        "signs",
        "input_weights",
        "input_mask",
        "output_mask",
        "v0",
        "thresh0",
    ):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    np.testing.assert_array_equal(a.input_mask.sum(axis=0), [4, 4, 4])
    np.testing.assert_array_equal(a.output_mask.sum(axis=0), [4.0, 4.0])
    assert int(np.sum(a.signs == -1)) == 3

    cfg_bern = RSTDPConfig(port_mode="bernoulli", port_prob=0.5, inhibitory_fraction=0.0)
    c = construct(cfg_bern, 12, 3, 2, np.random.Generator(np.random.Philox(99)))
    assert np.all(c.signs == 1)
    assert np.all((c.output_mask == 0.0) | (c.output_mask == 1.0))


@pytest.mark.parametrize(
    "dtype,atol,rtol",
    [
        ("float64", 1e-12, 1e-12),
        ("float32", 2e-5, 2e-5),
    ],
)
@pytest.mark.parametrize("plastic_inputs", [True, False])
@pytest.mark.parametrize("readout_tau", [1.0, 4.0])
def test_equations_against_independent_numpy(dtype, atol, rtol, plastic_inputs, readout_tau):
    config = RSTDPConfig(
        dt=1.0,
        tau_m=5.0,
        v_thresh=0.65,
        refractory_ticks=2,
        inhibitory_fraction=0.25,
        connectivity=0.45,
        w_scale=0.55,
        inh_scale=2.5,
        input_scale=1.1,
        noise_std=0.04,
        port_degree=4,
        readout_tau=readout_tau,
        tau_pre=10.0,
        tau_post=12.0,
        tau_elig=25.0,
        eta_rstdp=0.15,
        a_plus=1.0,
        a_minus=0.8,
        w_max=1.8,
        elig_clip=2.5,
        homeostasis_on=True,
        eta_ip=0.015,
        target_rate=0.15,
        thresh_min=0.25,
        thresh_max=2.0,
        plastic_inputs=plastic_inputs,
        learn_on=True,
    )
    initial = construct(config, 12, 3, 2, np.random.Generator(np.random.Philox(17)))
    batch = ModelBatch([initial], dtype=dtype)
    ref = reference_init(initial)
    real = qd_real(dtype)
    active = upload([1], qd.i32)

    rng = np.random.Generator(np.random.Philox(101))
    mod_schedule = [0.0, 0.0, 1.0, 0.0, -0.75, 0.0, 0.5, 0.0, 0.0, -1.25, 0.0, 0.8, 0.0, -0.4, 0.0]
    saw_spikes = False
    saw_weight_change = False

    for mod_val in mod_schedule:
        inp = rng.uniform(0.0, 1.8, size=(1, 3)).astype(dtype)
        nse = rng.standard_normal(size=(1, 12)).astype(dtype)
        batch.step(upload(inp, real), upload(nse, real), active)
        ref = reference_step(initial, ref, inp[0].astype(np.float64), nse[0].astype(np.float64))

        batch.modulate(upload([mod_val], real), active)
        ref = reference_modulate(initial, ref, float(np.asarray(mod_val, dtype=dtype)))

        snap = batch.snapshot()
        if np.any(snap["spikes"] > 0):
            saw_spikes = True
        if not np.allclose(snap["wmat"][0], initial.wmat.astype(dtype)):
            saw_weight_change = True

        for key in (
            "v",
            "spikes",
            "prev_spikes",
            "readout",
            "thresh",
            "pre_trace",
            "post_trace",
            "in_trace",
            "wmat",
            "w_in",
            "elig",
            "elig_in",
        ):
            np.testing.assert_allclose(snap[key][0], ref[key], atol=atol, rtol=rtol, err_msg=key)
        for key in ("refrac", "wmask", "lesioned_nodes"):
            np.testing.assert_array_equal(snap[key][0], ref[key], err_msg=key)
        assert snap["finite"][0] == ref["finite"] == 1
        assert np.all((snap["readout"] >= 0.0) & (snap["readout"] <= 1.0))

    assert saw_spikes
    assert saw_weight_change
    if not plastic_inputs:
        np.testing.assert_array_equal(
            batch.snapshot()["w_in"][0], initial.input_weights.astype(dtype)
        )
    # Inhibitory columns must never be mutated by R-STDP.
    inh_cols = initial.signs < 0
    np.testing.assert_array_equal(
        batch.snapshot()["wmat"][0][:, inh_cols],
        initial.wmat[:, inh_cols].astype(dtype),
    )


def test_zero_modulator_preserves_weights_while_eligibility_evolves():
    config = RSTDPConfig(
        tau_m=4.0,
        v_thresh=0.5,
        connectivity=0.5,
        w_scale=0.6,
        input_scale=1.2,
        tau_elig=15.0,
        eta_rstdp=0.2,
        plastic_inputs=True,
        learn_on=True,
    )
    initial = construct(config, 10, 2, 2, np.random.Generator(np.random.Philox(5)))
    batch = ModelBatch([initial])
    active = upload([1], qd.i32)
    zero_mod = upload([0.0], qd.f64)
    zeros_noise = upload(np.zeros((1, 10)), qd.f64)

    # Drive spikes to build non-zero eligibility traces.
    for _ in range(8):
        batch.step(upload([[1.5, 1.5]], qd.f64), zeros_noise, active)
        batch.modulate(zero_mod, active)

    mid = batch.snapshot()
    assert np.any(np.abs(mid["elig"]) > 0.0)
    assert np.any(np.abs(mid["elig_in"]) > 0.0)
    np.testing.assert_array_equal(mid["wmat"][0], initial.wmat)
    np.testing.assert_array_equal(mid["w_in"][0], initial.input_weights)

    # Silence inputs so eligibility traces decay while weights remain untouched.
    peak_elig = float(np.max(np.abs(mid["elig"])))
    peak_elig_in = float(np.max(np.abs(mid["elig_in"])))
    for _ in range(10):
        batch.step(upload([[0.0, 0.0]], qd.f64), zeros_noise, active)
        batch.modulate(zero_mod, active)

    after = batch.snapshot()
    assert float(np.max(np.abs(after["elig"]))) < peak_elig
    assert float(np.max(np.abs(after["elig_in"]))) < peak_elig_in
    np.testing.assert_array_equal(after["wmat"][0], initial.wmat)
    np.testing.assert_array_equal(after["w_in"][0], initial.input_weights)


def test_freeze_weights_vs_freeze_plasticity_and_learn_off():
    config = RSTDPConfig(
        tau_m=4.0,
        v_thresh=0.5,
        connectivity=0.5,
        w_scale=0.6,
        input_scale=1.2,
        eta_rstdp=0.2,
        homeostasis_on=True,
        eta_ip=0.05,
        target_rate=0.1,
        plastic_inputs=True,
        learn_on=True,
    )
    init_on = construct(config, 10, 2, 2, np.random.Generator(np.random.Philox(11)))
    init_off = replace(init_on, config=replace(config, learn_on=False))
    # Slots: 0 = freeze_weights, 1 = freeze_plasticity, 2 = fully plastic, 3 = learn_on=False
    batch = ModelBatch([init_on, init_on, init_on, init_off])
    before = batch.snapshot()

    batch.freeze_weights(upload([1, 0, 0, 0], qd.i32))
    batch.freeze_plasticity(upload([0, 1, 0, 0], qd.i32))

    active = upload([1, 1, 1, 1], qd.i32)
    zeros_noise = upload(np.zeros((4, 10)), qd.f64)
    inputs = upload(np.full((4, 2), 1.5), qd.f64)
    pos_mod = upload([1.0, 1.0, 1.0, 1.0], qd.f64)

    for _ in range(8):
        batch.step(inputs, zeros_noise, active)
        batch.modulate(pos_mod, active)

    after = batch.snapshot()
    # Slot 0 (freeze_weights): weights frozen, thresholds still adapt!
    np.testing.assert_array_equal(after["wmat"][0], before["wmat"][0])
    np.testing.assert_array_equal(after["w_in"][0], before["w_in"][0])
    assert np.any(after["thresh"][0] != before["thresh"][0])

    # Slot 1 (freeze_plasticity): both weights and thresholds frozen!
    np.testing.assert_array_equal(after["wmat"][1], before["wmat"][1])
    np.testing.assert_array_equal(after["w_in"][1], before["w_in"][1])
    np.testing.assert_array_equal(after["thresh"][1], before["thresh"][1])

    # Slot 2 (fully plastic): both weights and thresholds adapt!
    assert np.any(after["wmat"][2] != before["wmat"][2])
    assert np.any(after["w_in"][2] != before["w_in"][2])
    assert np.any(after["thresh"][2] != before["thresh"][2])

    # Slot 3 (learn_on=False): both weights and thresholds frozen!
    np.testing.assert_array_equal(after["wmat"][3], before["wmat"][3])
    np.testing.assert_array_equal(after["w_in"][3], before["w_in"][3])
    np.testing.assert_array_equal(after["thresh"][3], before["thresh"][3])


def test_nonfinite_modulator_and_overflow_latch_permanently_until_reset():
    config = RSTDPConfig(
        tau_m=4.0,
        v_thresh=0.5,
        connectivity=0.5,
        w_scale=0.6,
        input_scale=1.2,
        eta_rstdp=0.2,
    )
    initial = construct(config, 8, 2, 2, np.random.Generator(np.random.Philox(23)))
    batch = ModelBatch([initial, initial])
    active = upload([1, 1], qd.i32)
    zeros_noise = upload(np.zeros((2, 8)), qd.f64)
    inputs = upload([[1.5, 1.5], [1.5, 1.5]], qd.f64)

    for _ in range(4):
        batch.step(inputs, zeros_noise, active)

    before_bad = batch.snapshot()
    batch.modulate(upload([float("nan"), 1.0], qd.f64), active)
    after_bad = batch.snapshot()
    np.testing.assert_array_equal(after_bad["finite"], [0, 1])
    # Slot 0 skipped weight update when modulator was NaN; slot 1 updated normally.
    np.testing.assert_array_equal(after_bad["wmat"][0], before_bad["wmat"][0])
    np.testing.assert_array_equal(after_bad["w_in"][0], before_bad["w_in"][0])
    assert np.any(after_bad["w_in"][1] != before_bad["w_in"][1])

    # Subsequent valid step + modulate MUST keep finite[0] == 0 latched.
    batch.step(inputs, zeros_noise, active)
    batch.modulate(upload([1.0, 1.0], qd.f64), active)
    later = batch.snapshot()
    np.testing.assert_array_equal(later["finite"], [0, 1])
    np.testing.assert_array_equal(later["wmat"][0], before_bad["wmat"][0])

    # Reset clears the latch for slot 0 only.
    batch.reset(upload([1, 0], qd.i32))
    np.testing.assert_array_equal(batch.finite.to_numpy(), [1, 1])

    # Overflow inside modulate() in float32 cannot be hidden by [0, w_max] clipping.
    overflow_cfg = replace(config, eta_rstdp=1e30)
    overflow_init = construct(overflow_cfg, 6, 2, 1, np.random.Generator(np.random.Philox(3)))
    batch32 = ModelBatch([overflow_init], dtype="float32")
    batch32.step(
        upload([[1.5, 1.5]], qd.f32), upload(np.zeros((1, 6)), qd.f32), upload([1], qd.i32)
    )
    batch32.modulate(upload([1e20], qd.f32), upload([1], qd.i32))
    assert batch32.finite.to_numpy()[0] == 0


def test_lesion_nodes_and_lesion_weights_and_reset():
    config = RSTDPConfig(
        tau_m=3.0,
        v_thresh=0.4,
        connectivity=0.6,
        w_scale=0.6,
        input_scale=1.5,
        eta_rstdp=0.2,
        homeostasis_on=True,
        eta_ip=0.05,
    )
    initial = construct(config, 8, 2, 2, np.random.Generator(np.random.Philox(31)))
    batch = ModelBatch([initial, initial])
    original = batch.snapshot()
    active = upload([1, 1], qd.i32)
    zeros_noise = upload(np.zeros((2, 8)), qd.f64)
    inputs = upload([[2.0, 2.0], [2.0, 2.0]], qd.f64)

    # Lesion nodes 0, 1, 2 in slot 0 only.
    node_mask = np.zeros((2, 8), dtype=np.int32)
    node_mask[0, :3] = 1
    batch.lesion_nodes(upload([1, 0], qd.i32), upload(node_mask, qd.i32))

    # Lesion all incoming synapses to node 4 in slot 1 only.
    weight_mask = np.zeros((2, 8, 8), dtype=np.int32)
    weight_mask[1, 4, :] = 1
    batch.lesion_weights(upload([0, 1], qd.i32), upload(weight_mask, qd.i32))

    for _ in range(6):
        batch.step(inputs, zeros_noise, active)
        batch.modulate(upload([1.0, 1.0], qd.f64), active)

    snap = batch.snapshot()
    # Slot 0: lesioned nodes 0..2 stayed silent, unadapted, and zero eligibility.
    np.testing.assert_array_equal(snap["lesioned_nodes"][0, :3], [1, 1, 1])
    np.testing.assert_array_equal(snap["lesioned_nodes"][1], np.zeros(8, dtype=np.int32))
    np.testing.assert_array_equal(snap["spikes"][0, :3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(snap["pre_trace"][0, :3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(snap["post_trace"][0, :3], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(snap["thresh"][0, :3], original["thresh"][0, :3])
    np.testing.assert_array_equal(snap["elig"][0, :3, :], np.zeros((3, 8)))
    np.testing.assert_array_equal(snap["elig"][0, :, :3], np.zeros((8, 3)))
    np.testing.assert_array_equal(snap["elig_in"][0, :3, :], np.zeros((3, 2)))

    # Slot 1: lesioned row 4 weights and mask stayed zero despite positive modulation.
    np.testing.assert_array_equal(snap["wmask"][1, 4, :], np.zeros(8, dtype=np.int32))
    np.testing.assert_array_equal(snap["wmat"][1, 4, :], np.zeros(8))
    np.testing.assert_array_equal(snap["elig"][1, 4, :], np.zeros(8))

    # Mutate returned snapshot to ensure ownership, then reset both slots.
    snap["wmat"][:] = -999.0
    batch.reset(active)
    restored = batch.snapshot()
    for key, expected in original.items():
        np.testing.assert_array_equal(restored[key], expected, err_msg=key)


def test_inactive_slots_and_batch_independence():
    initials = [
        construct(
            RSTDPConfig(tau_m=5.0, v_thresh=0.6, connectivity=0.4, eta_rstdp=0.1),
            10,
            2,
            2,
            np.random.Generator(np.random.Philox(seed)),
        )
        for seed in (10, 20, 30)
    ]
    batch = ModelBatch(initials)
    single = ModelBatch(initials[:1])
    before = batch.snapshot()

    rng = np.random.Generator(np.random.Philox(77))
    for step_idx in range(8):
        inp0 = rng.uniform(0.0, 1.5, size=(1, 2))
        nse0 = rng.standard_normal(size=(1, 10))
        mod0 = 1.0 if step_idx % 2 == 0 else -0.5

        single.step(upload(inp0), upload(nse0), upload([1], qd.i32))
        single.modulate(upload([mod0]), upload([1], qd.i32))

        # Slot 1 is inactive and gets adversarial NaN inputs & NaN modulator.
        inp_batch = np.vstack([inp0, [[np.nan, np.nan]], rng.uniform(0.0, 1.5, size=(1, 2))])
        nse_batch = np.vstack([nse0, np.full((1, 10), np.nan), rng.standard_normal(size=(1, 10))])
        mod_batch = [mod0, float("nan"), -mod0]
        active = upload([1, 0, 1], qd.i32)

        batch.step(upload(inp_batch), upload(nse_batch), active)
        batch.modulate(upload(mod_batch), active)

    batch_snap = batch.snapshot()
    single_snap = single.snapshot()
    for key in batch_snap:
        np.testing.assert_array_equal(batch_snap[key][0], single_snap[key][0], err_msg=key)
        np.testing.assert_array_equal(batch_snap[key][1], before[key][1], err_msg=key)


def test_associative_modulation_shifts_weights_in_opposite_directions():
    """Positive vs negative modulation shifts active stimulus-response weights oppositely."""
    config = RSTDPConfig(
        dt=1.0,
        tau_m=2.0,
        v_thresh=0.55,
        refractory_ticks=1,
        inhibitory_fraction=0.0,
        connectivity=0.0,
        w_scale=0.35,
        input_scale=0.8,
        tau_pre=10.0,
        tau_post=10.0,
        tau_elig=30.0,
        eta_rstdp=0.06,
        a_plus=1.0,
        a_minus=1.0,
        w_max=2.0,
        homeostasis_on=False,
        plastic_inputs=True,
        learn_on=True,
    )
    # Construct a clean 2-node causal chain: input 0 -> node 0 -> node 1 -> effector 0.
    initial = InitialState(
        config=config,
        wmat=np.array([[0.0, 0.0], [1.2, 0.0]]),
        wmask=np.array([[0, 0], [1, 0]], dtype=np.int32),
        signs=np.array([1, 1], dtype=np.int32),
        input_weights=np.array([[0.9], [0.0]]),
        input_mask=np.array([[1], [0]], dtype=np.int32),
        output_mask=np.array([[0.0], [1.0]]),
        v0=np.zeros(2),
        thresh0=np.array([0.55, 0.55]),
    )

    # Three identical slots: +1 reward, 0 neutral, -1 punishment.
    batch = ModelBatch([initial, initial, initial])
    active = upload([1, 1, 1], qd.i32)
    zeros_noise = upload(np.zeros((3, 2)), qd.f64)

    for _episode in range(8):
        # Present brief stimulus pulse that drives node 0, then causally drives node 1.
        for stim in (2.0, 0.0, 0.0, 0.0, 0.0):
            batch.step(upload([[stim], [stim], [stim]]), zeros_noise, active)
            batch.modulate(upload([0.0, 0.0, 0.0]), active)
        # Deliver delayed scalar modulator pulse while eligibility trace is still positive.
        batch.modulate(upload([1.0, 0.0, -1.0]), active)

    snap = batch.snapshot()
    # Input synapse (0, 0): positive > neutral == initial > negative
    w_in_pos = snap["w_in"][0, 0, 0]
    w_in_zero = snap["w_in"][1, 0, 0]
    w_in_neg = snap["w_in"][2, 0, 0]
    assert w_in_zero == pytest.approx(0.9)
    assert w_in_pos > w_in_zero + 0.15
    assert w_in_neg < w_in_zero - 0.15

    # Causal recurrent synapse (dst=1, src=0): positive > neutral == initial > negative
    w_rec_pos = snap["wmat"][0, 1, 0]
    w_rec_zero = snap["wmat"][1, 1, 0]
    w_rec_neg = snap["wmat"][2, 1, 0]
    assert w_rec_zero == pytest.approx(1.2)
    assert w_rec_pos > w_rec_zero + 0.1
    assert w_rec_neg < w_rec_zero - 0.1


def test_precision_cast_rejection_and_input_validation():
    overflow = construct(
        RSTDPConfig(eta_rstdp=1e40), 4, 1, 1, np.random.Generator(np.random.Philox(1))
    )
    with pytest.raises(ValueError, match="after casting"):
        ModelBatch([overflow], dtype="float32")

    underflow = construct(
        RSTDPConfig(tau_elig=1e-50), 4, 1, 1, np.random.Generator(np.random.Philox(1))
    )
    with pytest.raises(ValueError, match="positive after casting"):
        ModelBatch([underflow], dtype="float32")

    initial = construct(RSTDPConfig(), 4, 2, 1, np.random.Generator(np.random.Philox(2)))
    batch = ModelBatch([initial], dtype="float64")
    with pytest.raises(ValueError, match="model dtype"):
        batch.step(
            upload([[0.0, 0.0]], qd.f32),
            upload(np.zeros((1, 4)), qd.f64),
            upload([1], qd.i32),
        )
    with pytest.raises(ValueError, match="model dtype"):
        batch.modulate(upload([1.0], qd.f32), upload([1], qd.i32))
    with pytest.raises(ValueError, match="shape"):
        batch.modulate(upload([[1.0]], qd.f64), upload([1], qd.i32))

    # Non-finite input in step() latches finite[0] = 0 permanently until reset.
    batch.step(
        upload([[float("inf"), 0.0]], qd.f64),
        upload(np.zeros((1, 4)), qd.f64),
        upload([1], qd.i32),
    )
    assert batch.finite.to_numpy()[0] == 0
    batch.step(
        upload([[0.0, 0.0]], qd.f64),
        upload(np.zeros((1, 4)), qd.f64),
        upload([1], qd.i32),
    )
    assert batch.finite.to_numpy()[0] == 0
    batch.reset(upload([1], qd.i32))
    assert batch.finite.to_numpy()[0] == 1

    # NumPy broadcast masks work cleanly for lesion_nodes and lesion_weights.
    batch.lesion_nodes(np.array([1], dtype=np.int32), np.array([1, 0, 0, 0], dtype=np.int32))
    assert batch.snapshot()["lesioned_nodes"][0, 0] == 1
    batch.lesion_weights(np.array([1], dtype=np.int32), np.ones((4, 4), dtype=np.int32))
    np.testing.assert_array_equal(batch.snapshot()["wmask"][0], np.zeros((4, 4), dtype=np.int32))
