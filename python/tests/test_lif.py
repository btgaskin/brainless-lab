"""Independent equation and contract tests for LIF and the model registry."""

import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import quadrants as qd
from brainlesslab.models._registry import MODEL_KINDS, MODELS, get_model, load_model_module
from brainlesslab.models.esn import ESNConfig
from brainlesslab.models.falandays import FalandaysConfig
from brainlesslab.models.lif import InitialState, LIFConfig, ModelBatch, construct
from brainlesslab.models.sorn import SORNConfig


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
            offline_cache_file_path=str(Path(tempfile.gettempdir()) / "brainlesslab-lif-qd-cache"),
        )


def upload(value, dtype=qd.f64):
    host = np.array(
        value,
        dtype=np.int32 if dtype == qd.i32 else np.float32 if dtype == qd.f32 else np.float64,
    )
    array = qd.ndarray(dtype, host.shape)
    array.from_numpy(host)
    return array


def reference_initial(initial: InitialState):
    denom = initial.output_mask.sum(axis=1)
    eff0 = np.divide(
        initial.output_mask @ initial.spikes0,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    return {
        "v": initial.v0.copy(),
        "thresh": initial.thresh0.copy(),
        "spikes": initial.spikes0.copy(),
        "prev_spikes": np.zeros_like(initial.spikes0),
        "refrac": np.zeros(initial.v0.size, dtype=np.int32),
        "pre_trace": np.zeros_like(initial.v0),
        "post_trace": np.zeros_like(initial.v0),
        "wmat": initial.wmat.copy(),
        "wmask": initial.wmask.copy(),
        "effectors": np.clip(eff0, 0.0, 1.0),
        "lesioned_nodes": np.zeros(initial.v0.size, dtype=np.int32),
    }


def reference_step(
    initial: InitialState,
    state: dict[str, np.ndarray],
    inputs: np.ndarray,
    noise: np.ndarray,
    *,
    learning_enabled: bool = True,
    weights_enabled: bool = True,
):
    """Independent NumPy LIF equation oracle."""
    cfg = initial.config
    n = initial.v0.size
    signs = initial.signs
    prev_spikes = state["spikes"].copy()
    v = state["v"].copy()
    thresh = state["thresh"].copy()
    spikes = np.zeros(n, dtype=np.float64)
    refrac = state["refrac"].copy()
    pre_trace = state["pre_trace"].copy()
    post_trace = state["post_trace"].copy()
    wmat = state["wmat"].copy()
    wmask = state["wmask"].copy()
    lesioned = state["lesioned_nodes"].copy()

    # Integrate membrane potential
    i_rec = wmat @ (prev_spikes * signs)
    i_ext = initial.input_weights @ inputs
    for i in range(n):
        if lesioned[i] != 0:
            v[i] = cfg.v_reset
            spikes[i] = 0.0
            refrac[i] = 0
            pre_trace[i] = 0.0
            post_trace[i] = 0.0
        elif refrac[i] > 0:
            refrac[i] -= 1
            v[i] = cfg.v_reset
            spikes[i] = 0.0
        else:
            dv = (cfg.dt / cfg.tau_m) * (-(v[i] - cfg.v_rest) + i_rec[i] + i_ext[i]) + (
                cfg.noise_std * noise[i]
            )
            v_new = v[i] + dv
            if v_new >= thresh[i]:
                spikes[i] = 1.0
                v[i] = cfg.v_reset
                refrac[i] = cfg.refractory_ticks
            else:
                spikes[i] = 0.0
                v[i] = v_new

    # Decay traces before plasticity
    decay_pre = math.exp(-cfg.dt / cfg.tau_pre)
    decay_post = math.exp(-cfg.dt / cfg.tau_post)
    for i in range(n):
        if lesioned[i] == 0:
            pre_trace[i] *= decay_pre
            post_trace[i] *= decay_post

    # Adapt weights & thresholds
    if cfg.learn_on and learning_enabled:
        for i in range(n):
            if lesioned[i] != 0:
                continue
            if weights_enabled:
                if (cfg.stdp_on or cfg.istdp_on) and signs[i] == 1:
                    for j in range(n):
                        if wmask[i, j] != 0:
                            w = wmat[i, j]
                            if cfg.stdp_on and signs[j] == 1:
                                dw = cfg.eta_stdp * (
                                    pre_trace[j] * spikes[i] - post_trace[i] * spikes[j]
                                )
                                w += dw
                            elif cfg.istdp_on and signs[j] == -1:
                                alpha_i = 2.0 * cfg.target_rate * cfg.tau_post
                                dw = (
                                    cfg.eta_istdp * (post_trace[i] - alpha_i) * spikes[j]
                                    + cfg.eta_istdp * pre_trace[j] * spikes[i]
                                )
                                w += dw
                            wmat[i, j] = np.clip(w, 0.0, cfg.w_max)
                if cfg.weight_norm_on and initial.exc_row_target[i] > 0:
                    exc_sel = (wmask[i] != 0) & (signs == 1)
                    exc_sum = wmat[i, exc_sel].sum()
                    if exc_sum > 0:
                        scale = initial.exc_row_target[i] / exc_sum
                        wmat[i, exc_sel] = np.clip(wmat[i, exc_sel] * scale, 0.0, cfg.w_max)
            if cfg.homeostasis_on:
                thresh[i] = np.clip(
                    thresh[i] + cfg.eta_ip * (spikes[i] - cfg.target_rate),
                    cfg.thresh_min,
                    cfg.thresh_max,
                )

    # Increment traces with new spikes
    for i in range(n):
        if lesioned[i] == 0:
            pre_trace[i] += spikes[i]
            post_trace[i] += spikes[i]

    # Effector readout
    denom = initial.output_mask.sum(axis=1)
    inst = np.divide(
        initial.output_mask @ spikes,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    if cfg.readout_tau <= 1.0:
        effectors = np.clip(inst, 0.0, 1.0)
    else:
        alpha = 1.0 / cfg.readout_tau
        effectors = np.clip((1.0 - alpha) * state["effectors"] + alpha * inst, 0.0, 1.0)

    return {
        "v": v,
        "thresh": thresh,
        "spikes": spikes,
        "prev_spikes": prev_spikes,
        "refrac": refrac,
        "pre_trace": pre_trace,
        "post_trace": post_trace,
        "wmat": wmat,
        "wmask": wmask,
        "effectors": effectors,
        "lesioned_nodes": lesioned,
    }


@pytest.mark.parametrize(
    ("cfg_kwargs", "dtype", "qd_type", "tol"),
    [
        (dict(readout_tau=1.0), "float64", qd.f64, 1e-12),
        (dict(readout_tau=4.0, noise_std=0.05), "float64", qd.f64, 1e-12),
        (dict(stdp_on=True, eta_stdp=0.05, readout_tau=1.0), "float64", qd.f64, 1e-12),
        (dict(istdp_on=True, eta_istdp=0.04, readout_tau=1.0), "float64", qd.f64, 1e-12),
        (dict(homeostasis_on=True, eta_ip=0.05, readout_tau=1.0), "float64", qd.f64, 1e-12),
        (
            dict(
                stdp_on=True,
                eta_stdp=0.05,
                istdp_on=True,
                eta_istdp=0.03,
                homeostasis_on=True,
                eta_ip=0.04,
                weight_norm_on=True,
                readout_tau=3.0,
                noise_std=0.02,
            ),
            "float64",
            qd.f64,
            1e-12,
        ),
        (
            dict(
                stdp_on=True,
                eta_stdp=0.05,
                istdp_on=True,
                eta_istdp=0.03,
                homeostasis_on=True,
                eta_ip=0.04,
                weight_norm_on=True,
                readout_tau=3.0,
            ),
            "float32",
            qd.f32,
            2e-5,
        ),
    ],
)
def test_lif_equations_match_independent_numpy(cfg_kwargs, dtype, qd_type, tol):
    rng = np.random.Generator(np.random.Philox(202))
    cfg = LIFConfig(
        dt=1.0,
        tau_m=5.0,
        v_thresh=0.5,
        refractory_ticks=2,
        inhibitory_fraction=0.25,
        connectivity=0.6,
        w_scale=0.4,
        inh_scale=2.0,
        input_scale=1.8,
        port_degree=5,
        **cfg_kwargs,
    )
    initial = construct(cfg, 12, 3, 2, rng)
    batch = ModelBatch([initial], dtype=dtype)
    assert batch.supports_modulation is False
    ref = reference_initial(initial)
    active = upload([1], qd.i32)

    for _ in range(25):
        u = rng.uniform(0.0, 2.0, size=3)
        z = rng.standard_normal(12)
        batch.step(upload(u[None, :], qd_type), upload(z[None, :], qd_type), active)
        ref = reference_step(initial, ref, u, z)
        snap = batch.snapshot()
        for key in ("v", "thresh", "spikes", "pre_trace", "post_trace", "wmat", "effectors"):
            np.testing.assert_allclose(snap[key][0], ref[key], atol=tol, rtol=tol)
        np.testing.assert_array_equal(snap["refrac"][0], ref["refrac"])
        assert np.all(snap["wmat"][0] >= 0.0)
        assert np.all(snap["wmat"][0] <= cfg.w_max + tol)
        assert np.all((snap["effectors"][0] >= 0.0) & (snap["effectors"][0] <= 1.0))
        assert snap["finite"][0] == 1


def test_dales_law_refractory_stdp_direction_and_weight_norm():
    # Two excitatory (0, 1) and one inhibitory (2) neuron
    cfg = LIFConfig(
        dt=1.0,
        tau_m=1.0,
        v_rest=0.0,
        v_reset=0.0,
        v_thresh=1.0,
        refractory_ticks=2,
        stdp_on=True,
        eta_stdp=0.1,
        tau_pre=10.0,
        tau_post=10.0,
        istdp_on=True,
        eta_istdp=0.1,
        w_max=2.0,
    )
    initial = InitialState(
        config=cfg,
        wmat=np.array([[0.0, 0.5, 0.6], [0.5, 0.0, 0.6], [0.5, 0.5, 0.0]]),
        wmask=np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.int32),
        signs=np.array([1, 1, -1], dtype=np.int32),
        input_weights=np.eye(3),
        output_mask=np.array([[1.0, 1.0, 0.0]]),
        v0=np.zeros(3),
        thresh0=np.ones(3),
        spikes0=np.zeros(3),
        exc_row_target=np.array([0.5, 0.5, 1.0]),
    )
    batch = ModelBatch([initial])
    active = upload([1], qd.i32)
    zero_noise = upload(np.zeros((1, 3)))

    # Tick 1: drive excitatory neuron 0 to spike; neuron 0 becomes refractory for 2 ticks
    batch.step(upload([[1.2, 0.0, 0.0]]), zero_noise, active)
    s1 = batch.snapshot()
    np.testing.assert_array_equal(s1["spikes"][0], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(s1["refrac"][0], [2, 0, 0])

    # Tick 2: drive neuron 1 to spike (pre=0 -> post=1 LTP on wmat[1, 0]!),
    # neuron 0 stays refractory despite huge input
    batch.step(upload([[10.0, 1.2, 0.0]]), zero_noise, active)
    s2 = batch.snapshot()
    np.testing.assert_array_equal(s2["spikes"][0], [0.0, 1.0, 0.0])
    assert s2["refrac"][0, 0] == 1
    expected_ltp = 0.5 + 0.1 * math.exp(-1.0 / 10.0)
    assert s2["wmat"][0, 1, 0] == pytest.approx(expected_ltp, rel=1e-12)

    # Tick 3: inhibitory neuron 2 spikes; tick 4 inhibitory current suppresses neuron 0
    batch.step(upload([[0.0, 0.0, 1.5]]), zero_noise, active)
    s3 = batch.snapshot()
    assert s3["spikes"][0, 2] == 1.0
    assert s3["refrac"][0, 0] == 0  # refractory period finishes

    # Tick 4: no external input; inhibitory spike from neuron 2 drives negative v on neuron 0
    batch.step(upload([[0.0, 0.0, 0.0]]), zero_noise, active)
    s4 = batch.snapshot()
    assert s4["v"][0, 0] < 0.0  # Dale's law: inhibitory synapse hyperpolarises post neuron


def test_config_plasticity_properties_and_freeze_distinction():
    assert LIFConfig().plastic_weights is False
    assert LIFConfig().plastic_thresholds is False
    assert LIFConfig(stdp_on=True).plastic_weights is True
    assert LIFConfig(istdp_on=True).plastic_weights is True
    assert LIFConfig(homeostasis_on=True).plastic_thresholds is True
    assert LIFConfig(stdp_on=True, learn_on=False).plastic_weights is False
    assert LIFConfig(homeostasis_on=True, learn_on=False).plastic_thresholds is False

    rng = np.random.Generator(np.random.Philox(303))
    cfg = LIFConfig(
        dt=1.0,
        tau_m=3.0,
        v_thresh=0.4,
        connectivity=0.8,
        port_degree=3,
        stdp_on=True,
        eta_stdp=0.1,
        homeostasis_on=True,
        eta_ip=0.05,
        input_scale=2.0,
    )
    initial = construct(cfg, 8, 2, 2, rng)
    batch = ModelBatch([initial, initial, initial])
    original = batch.snapshot()

    # Slot 0: full plasticity; Slot 1: freeze_weights; Slot 2: freeze_plasticity
    batch.freeze_weights(upload([0, 1, 0], qd.i32))
    batch.freeze_plasticity(upload([0, 0, 1], qd.i32))
    active = upload([1, 1, 1], qd.i32)

    for tick in range(12):
        u = np.array([[2.0, 0.0]] if tick % 2 == 0 else [[0.0, 2.0]])
        batch.step(upload(np.repeat(u, 3, axis=0)), upload(np.zeros((3, 8))), active)

    after = batch.snapshot()
    assert np.any(after["wmat"][0] != original["wmat"][0])
    np.testing.assert_array_equal(after["wmat"][1], original["wmat"][1])
    np.testing.assert_array_equal(after["wmat"][2], original["wmat"][2])
    assert np.any(after["thresh"][0] != original["thresh"][0])
    assert np.any(after["thresh"][1] != original["thresh"][1])
    np.testing.assert_array_equal(after["thresh"][2], original["thresh"][2])

    # Reset slots 1 and 2 restores everything including learning flags
    batch.reset(upload([0, 1, 1], qd.i32))
    restored = batch.snapshot()
    for key in ("v", "thresh", "spikes", "wmat", "wmask", "refrac", "pre_trace", "post_trace"):
        np.testing.assert_array_equal(restored[key][0], after[key][0])
        np.testing.assert_array_equal(restored[key][1], original[key][1])
        np.testing.assert_array_equal(restored[key][2], original[key][2])
    np.testing.assert_array_equal(restored["learning"], [1, 1, 1])
    np.testing.assert_array_equal(restored["weight_learning"], [1, 1, 1])


def test_lif_lesion_nodes_weights_batch_independence_and_finite_latching():
    rng = np.random.Generator(np.random.Philox(404))
    cfg = LIFConfig(
        dt=1.0,
        tau_m=4.0,
        v_thresh=0.4,
        connectivity=0.7,
        stdp_on=True,
        eta_stdp=0.05,
        homeostasis_on=True,
        eta_ip=0.02,
        input_scale=2.0,
    )
    initials = [construct(cfg, 8, 2, 2, rng) for _ in range(3)]
    batch = ModelBatch(initials)
    single0 = ModelBatch([initials[0]])
    before = batch.snapshot()

    # Batch independence + inactive slot 1
    active = upload([1, 0, 1], qd.i32)
    for _ in range(6):
        u = rng.uniform(0.0, 2.0, size=(3, 2))
        z = np.zeros((3, 8))
        batch.step(upload(u), upload(z), active)
        single0.step(upload(u[0:1]), upload(z[0:1]), upload([1], qd.i32))

    snap = batch.snapshot()
    for key in snap:
        np.testing.assert_array_equal(snap[key][0], single0.snapshot()[key][0])
        np.testing.assert_array_equal(snap[key][1], before[key][1])

    # Lesion nodes on slot 0 and weights on slot 2
    nmask = np.zeros((3, 8), dtype=np.int32)
    nmask[0, [0, 3, 6]] = 1
    batch.lesion_nodes(upload([1, 0, 0], qd.i32), upload(nmask, qd.i32))

    wmask = np.zeros((3, 8, 8), dtype=np.int32)
    wmask[2, 0, :] = 1
    batch.lesion_weights(upload([0, 0, 1], qd.i32), upload(wmask, qd.i32))

    for _ in range(4):
        batch.step(
            upload(np.full((3, 2), 3.0)),
            upload(np.zeros((3, 8))),
            upload([1, 0, 1], qd.i32),
        )
    after_lesion = batch.snapshot()
    for node in (0, 3, 6):
        assert after_lesion["spikes"][0, node] == 0.0
        assert after_lesion["pre_trace"][0, node] == 0.0
        assert after_lesion["post_trace"][0, node] == 0.0
    np.testing.assert_array_equal(after_lesion["wmat"][2, 0, :], np.zeros(8))
    np.testing.assert_array_equal(after_lesion["wmask"][2, 0, :], np.zeros(8, dtype=np.int32))

    # Finite latching (including when a neuron may be refractory)
    batch.step(
        upload([[np.inf, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        upload(np.zeros((3, 8))),
        upload([1, 1, 1], qd.i32),
    )
    np.testing.assert_array_equal(batch.finite.to_numpy(), [0, 1, 1])
    batch.step(
        upload([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]),
        upload(np.zeros((3, 8))),
        upload([1, 1, 1], qd.i32),
    )
    np.testing.assert_array_equal(batch.finite.to_numpy(), [0, 1, 1])

    # Reset clears lesions, weights, masks, and finite latch
    batch.reset(upload([1, 1, 1], qd.i32))
    restored = batch.snapshot()
    np.testing.assert_array_equal(restored["finite"], [1, 1, 1])
    np.testing.assert_array_equal(restored["lesioned_nodes"], np.zeros((3, 8), dtype=np.int32))
    for b in range(3):
        np.testing.assert_array_equal(restored["wmat"][b], initials[b].wmat)
        np.testing.assert_array_equal(restored["wmask"][b], initials[b].wmask)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(dt=0.0),
        dict(tau_m=-1.0),
        dict(refractory_ticks=-1),
        dict(refractory_ticks=True),
        dict(inhibitory_fraction=1.0),
        dict(inhibitory_fraction=-0.1),
        dict(connectivity=0.0),
        dict(w_scale=-0.1),
        dict(inh_scale=-1.0),
        dict(readout_tau=0.5),
        dict(tau_pre=0.0),
        dict(tau_post=-5.0),
        dict(target_rate=1.2),
        dict(thresh_min=2.0, thresh_max=1.0),
        dict(w_max=-0.1),
        dict(port_mode="bad"),
        dict(stdp_on=1),
    ],
)
def test_invalid_lif_config_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        LIFConfig(**kwargs)


def test_model_registry_descriptors_and_validation():
    assert MODEL_KINDS == ("falandays", "sorn", "esn", "lif", "rstdp")
    assert tuple(MODELS.keys()) == MODEL_KINDS

    with pytest.raises(ValueError, match="unsupported node"):
        get_model("unknown")

    # Falandays
    fd = get_model("falandays")
    assert fd.config_type is FalandaysConfig
    assert load_model_module("falandays") is fd.module
    assert fd.needs_noise(FalandaysConfig()) is True
    assert fd.supports_modulation(FalandaysConfig()) is False
    assert fd.cohort_key(FalandaysConfig(), 200) == (200,)
    assert fd.memory_bytes(FalandaysConfig(), 50, 4, 2) > 0
    fd.validate_intervention(FalandaysConfig(), "freeze_weights")
    fd.validate_intervention(FalandaysConfig(), "lesion_nodes")
    with pytest.raises(ValueError):
        fd.validate_intervention(FalandaysConfig(learn_on=False), "freeze_weights")
    with pytest.raises(ValueError):
        fd.validate_intervention(FalandaysConfig(lrate_wmat=0.0), "freeze_weights")

    # SORN
    sd = get_model("sorn")
    assert sd.config_type is SORNConfig
    assert sd.needs_noise(SORNConfig()) is False
    assert sd.supports_modulation(SORNConfig()) is False
    assert sd.cohort_key(SORNConfig(), 200) == (167,)
    sd.validate_intervention(SORNConfig(), "freeze_plasticity")
    with pytest.raises(ValueError):
        sd.validate_intervention(SORNConfig(learn_on=False), "freeze_plasticity")

    # ESN
    ed = get_model("esn")
    assert ed.config_type is ESNConfig
    assert ed.needs_noise(ESNConfig(noise_std=0.0)) is False
    assert ed.needs_noise(ESNConfig(noise_std=0.1)) is True
    assert ed.supports_modulation(ESNConfig()) is False
    assert ed.cohort_key(ESNConfig(), 64) == (64,)
    ed.validate_intervention(ESNConfig(), "lesion_nodes")
    ed.validate_intervention(ESNConfig(), "lesion_weights")
    with pytest.raises(ValueError):
        ed.validate_intervention(ESNConfig(), "freeze_weights")
    with pytest.raises(ValueError):
        ed.validate_intervention(ESNConfig(), "freeze_plasticity")

    # LIF
    ld = get_model("lif")
    assert ld.config_type is LIFConfig
    assert ld.needs_noise(LIFConfig(noise_std=0.0)) is False
    assert ld.needs_noise(LIFConfig(noise_std=0.05)) is True
    assert ld.supports_modulation(LIFConfig()) is False
    assert ld.cohort_key(LIFConfig(), 100) == (100,)
    with pytest.raises(ValueError):
        ld.validate_intervention(LIFConfig(), "freeze_weights")
    with pytest.raises(ValueError):
        ld.validate_intervention(LIFConfig(), "freeze_plasticity")
    ld.validate_intervention(LIFConfig(stdp_on=True), "freeze_weights")
    ld.validate_intervention(LIFConfig(homeostasis_on=True), "freeze_plasticity")
    with pytest.raises(ValueError):
        ld.validate_intervention(LIFConfig(homeostasis_on=True), "freeze_weights")

    # R-STDP descriptor contract (without requiring Wave 2B module import yet)
    @dataclass(frozen=True)
    class _MockRSTDP:
        learn_on: bool = True
        rstdp_on: bool = True
        eta_rstdp: float = 0.01
        noise_std: float = 0.0

    rd = get_model("rstdp")
    assert rd.supports_modulation(_MockRSTDP()) is True
    assert rd.needs_noise(_MockRSTDP(noise_std=0.0)) is False
    assert rd.needs_noise(_MockRSTDP(noise_std=0.2)) is True
    assert rd.memory_bytes(_MockRSTDP(), 100, 4, 2) > ld.memory_bytes(LIFConfig(), 100, 4, 2)
    rd.validate_intervention(_MockRSTDP(), "freeze_weights")
    rd.validate_intervention(_MockRSTDP(), "lesion_weights")
    with pytest.raises(ValueError):
        rd.validate_intervention(replace(_MockRSTDP(), learn_on=False), "freeze_weights")
    with pytest.raises(ValueError, match="unsupported intervention"):
        rd.validate_intervention(_MockRSTDP(), "bogus_verb")
