"""Independent equation and contract tests for the discrete-time leaky ESN model."""

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import quadrants as qd
from brainlesslab.models.esn import ESNConfig, InitialState, ModelBatch, construct
from brainlesslab.models.falandays import FalandaysConfig
from brainlesslab.models.falandays import ModelBatch as FalandaysBatch
from brainlesslab.models.falandays import construct as construct_falandays
from brainlesslab.models.sorn import ModelBatch as SORNBatch
from brainlesslab.models.sorn import SORNConfig
from brainlesslab.models.sorn import construct as construct_sorn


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
            offline_cache_file_path=str(Path(tempfile.gettempdir()) / "brainlesslab-esn-qd-cache"),
        )


def upload(value, dtype=qd.f64):
    host = np.array(
        value,
        dtype=np.int32 if dtype == qd.i32 else np.float32 if dtype == qd.f32 else np.float64,
    )
    array = qd.ndarray(dtype, host.shape)
    array.from_numpy(host)
    return array


def reference_step(initial: InitialState, x, inputs, noise, wmat=None, lesioned=None):
    """Independent NumPy ESN equation oracle."""
    cfg = initial.config
    w = initial.wmat if wmat is None else wmat
    prev_x = x.copy()
    pre = w @ prev_x + initial.input_weights @ inputs + initial.bias + cfg.noise_std * noise
    next_x = (1.0 - cfg.leak_rate) * prev_x + cfg.leak_rate * np.tanh(pre)
    if lesioned is not None:
        next_x = np.where(lesioned != 0, 0.0, next_x)
    denom = initial.output_mask.sum(axis=1)
    mean = np.divide(
        initial.output_mask @ next_x,
        denom,
        out=np.zeros_like(denom),
        where=denom > 0,
    )
    effectors = np.clip(0.5 * (1.0 + mean), 0.0, 1.0)
    return next_x, prev_x, effectors


@pytest.mark.parametrize(
    ("dtype", "qd_type", "tol"),
    [("float64", qd.f64, 1e-12), ("float32", qd.f32, 2e-5)],
)
def test_esn_equations_match_independent_numpy(dtype, qd_type, tol):
    rng = np.random.Generator(np.random.Philox(101))
    config = ESNConfig(
        spectral_radius=0.92,
        leak_rate=0.35,
        input_scale=0.8,
        bias_scale=0.25,
        connectivity=0.4,
        noise_std=0.1,
        port_mode="fixed_degree",
        port_degree=4,
    )
    initial = construct(config, 10, 3, 2, rng)
    batch = ModelBatch([initial], dtype=dtype)
    assert batch.supports_modulation is False
    active = upload([1], qd.i32)
    x_ref = initial.x0.copy()

    for _ in range(15):
        u = rng.uniform(-1.0, 1.0, size=3)
        z = rng.standard_normal(10)
        batch.step(upload(u[None, :], qd_type), upload(z[None, :], qd_type), active)
        x_ref, prev_ref, eff_ref = reference_step(initial, x_ref, u, z)
        snap = batch.snapshot()
        np.testing.assert_allclose(snap["x"][0], x_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(snap["prev_x"][0], prev_ref, atol=tol, rtol=tol)
        np.testing.assert_allclose(snap["effectors"][0], eff_ref, atol=tol, rtol=tol)
        assert np.all((snap["effectors"][0] >= 0.0) & (snap["effectors"][0] <= 1.0))
        assert snap["finite"][0] == 1


@pytest.mark.parametrize(
    ("connectivity", "target_radius"),
    [(1.0, 0.95), (0.35, 1.25), (0.5, 0.0)],
)
def test_spectral_radius_construction_exact(connectivity, target_radius):
    rng = np.random.Generator(np.random.Philox(77))
    cfg = ESNConfig(spectral_radius=target_radius, connectivity=connectivity)
    initial = construct(cfg, 32, 2, 2, rng)
    measured = float(np.max(np.abs(np.linalg.eigvals(initial.wmat))))
    if target_radius == 0.0:
        np.testing.assert_array_equal(initial.wmat, np.zeros((32, 32)))
    else:
        assert measured == pytest.approx(target_radius, rel=1e-12, abs=1e-12)


def test_construction_determinism_ports_and_read_only_arrays():
    cfg_fixed = ESNConfig(port_mode="fixed_degree", port_degree=3, bias_scale=0.5)
    a = construct(cfg_fixed, 12, 4, 2, np.random.Generator(np.random.Philox(11)))
    b = construct(cfg_fixed, 12, 4, 2, np.random.Generator(np.random.Philox(11)))
    for name in ("wmat", "input_weights", "output_mask", "bias", "x0"):
        arr_a = getattr(a, name)
        arr_b = getattr(b, name)
        np.testing.assert_array_equal(arr_a, arr_b)
        assert not np.shares_memory(arr_a, arr_b)
        assert not arr_a.flags.writeable
    np.testing.assert_array_equal((a.input_weights != 0).sum(axis=0), [3, 3, 3, 3])
    np.testing.assert_array_equal(a.output_mask.sum(axis=1), [3, 3])

    cfg_bern = ESNConfig(port_mode="bernoulli", port_prob=0.5)
    c = construct(cfg_bern, 16, 3, 2, np.random.Generator(np.random.Philox(12)))
    assert c.input_weights.shape == (16, 3)
    assert c.output_mask.shape == (2, 16)


def test_freeze_noops_batch_independence_and_inactive_slots():
    rng = np.random.Generator(np.random.Philox(23))
    initials = [
        construct(ESNConfig(noise_std=0.05, bias_scale=0.1), 8, 2, 2, rng) for _ in range(3)
    ]
    batch = ModelBatch(initials)
    single0 = ModelBatch([initials[0]])
    single2 = ModelBatch([initials[2]])

    # freeze_weights / freeze_plasticity are clean no-ops
    batch.freeze_weights(upload([1, 1, 1], qd.i32))
    batch.freeze_plasticity(upload([1, 1, 1], qd.i32))

    before = batch.snapshot()
    active = upload([1, 0, 1], qd.i32)
    active1 = upload([1], qd.i32)
    for _ in range(8):
        u = rng.uniform(-1.0, 1.0, size=(3, 2))
        z = rng.standard_normal((3, 8))
        batch.step(upload(u), upload(z), active)
        single0.step(upload(u[0:1]), upload(z[0:1]), active1)
        single2.step(upload(u[2:3]), upload(z[2:3]), active1)

    snap = batch.snapshot()
    for key in snap:
        np.testing.assert_array_equal(snap[key][0], single0.snapshot()[key][0])
        np.testing.assert_array_equal(snap[key][1], before[key][1])
        np.testing.assert_array_equal(snap[key][2], single2.snapshot()[key][0])


def test_lesion_nodes_weights_and_full_reset():
    rng = np.random.Generator(np.random.Philox(55))
    cfg = ESNConfig(spectral_radius=0.9, leak_rate=0.5, connectivity=0.8, bias_scale=0.2)
    initial = construct(cfg, 6, 2, 2, rng)
    batch = ModelBatch([initial, initial])
    active = upload([1, 1], qd.i32)

    u1 = rng.uniform(-1.0, 1.0, size=(2, 2))
    z1 = np.zeros((2, 6))
    batch.step(upload(u1), upload(z1), active)

    # Lesion nodes [0, 2] on slot 0 only, and lesion weights on slot 1 only
    node_mask = np.zeros((2, 6), dtype=np.int32)
    node_mask[0, [0, 2]] = 1
    batch.lesion_nodes(upload([1, 0], qd.i32), upload(node_mask, qd.i32))

    snap = batch.snapshot()
    assert snap["lesioned_nodes"][0, 0] == 1 and snap["lesioned_nodes"][0, 2] == 1
    assert np.all(snap["lesioned_nodes"][1] == 0)
    assert snap["x"][0, 0] == 0.0 and snap["x"][0, 2] == 0.0

    weight_mask = np.zeros((2, 6, 6), dtype=np.int32)
    weight_mask[1, 1, :] = 1
    batch.lesion_weights(upload([0, 1], qd.i32), upload(weight_mask, qd.i32))
    snap = batch.snapshot()
    np.testing.assert_array_equal(snap["wmat"][0], initial.wmat)
    np.testing.assert_array_equal(snap["wmat"][1, 1, :], np.zeros(6))

    # Step forward and verify parity against independent reference with lesions applied
    x0_ref = snap["x"][0].copy()
    x1_ref = snap["x"][1].copy()
    w1_ref = initial.wmat.copy()
    w1_ref[1, :] = 0.0
    for _ in range(5):
        u = rng.uniform(-1.0, 1.0, size=(2, 2))
        batch.step(upload(u), upload(z1), active)
        x0_ref, _, eff0_ref = reference_step(initial, x0_ref, u[0], z1[0], lesioned=node_mask[0])
        x1_ref, _, eff1_ref = reference_step(initial, x1_ref, u[1], z1[1], wmat=w1_ref)
        snap = batch.snapshot()
        assert snap["x"][0, 0] == 0.0 and snap["x"][0, 2] == 0.0
        np.testing.assert_allclose(snap["x"][0], x0_ref, atol=1e-12)
        np.testing.assert_allclose(snap["effectors"][0], eff0_ref, atol=1e-12)
        np.testing.assert_allclose(snap["x"][1], x1_ref, atol=1e-12)
        np.testing.assert_allclose(snap["effectors"][1], eff1_ref, atol=1e-12)

    # Reset slot 0 and 1 restores everything completely
    batch.reset(active)
    restored = batch.snapshot()
    for b in (0, 1):
        np.testing.assert_array_equal(restored["x"][b], initial.x0)
        np.testing.assert_array_equal(restored["wmat"][b], initial.wmat)
        np.testing.assert_array_equal(restored["lesioned_nodes"][b], np.zeros(6, dtype=np.int32))
        np.testing.assert_array_equal(restored["effectors"][b], np.full(2, 0.5))
        assert restored["finite"][b] == 1


def test_finite_latching_and_reset():
    rng = np.random.Generator(np.random.Philox(33))
    initial = construct(ESNConfig(noise_std=0.1), 4, 2, 1, rng)
    batch = ModelBatch([initial, initial])
    active = upload([1, 1], qd.i32)

    # Inject Inf into slot 0 only; tanh(inf)=1.0 must NOT hide pre-activation overflow!
    batch.step(upload([[np.inf, 0.0], [0.5, -0.5]]), upload(np.zeros((2, 4))), active)
    np.testing.assert_array_equal(batch.finite.to_numpy(), [0, 1])

    # Subsequent finite input must keep slot 0 latched to 0
    batch.step(upload([[0.0, 0.0], [0.1, 0.2]]), upload(np.zeros((2, 4))), active)
    np.testing.assert_array_equal(batch.finite.to_numpy(), [0, 1])

    # Reset slot 0 clears latch
    batch.reset(upload([1, 0], qd.i32))
    np.testing.assert_array_equal(batch.finite.to_numpy(), [1, 1])


def test_zero_effector_mask_returns_neutral_midpoint():
    rng = np.random.Generator(np.random.Philox(99))
    initial = construct(ESNConfig(), 4, 2, 2, rng)
    initial = replace(initial, output_mask=np.zeros((2, 4)))
    batch = ModelBatch([initial])
    batch.step(upload([[1.0, -1.0]]), upload(np.zeros((1, 4))), upload([1], qd.i32))
    np.testing.assert_array_equal(batch.effectors.to_numpy(), [[0.5, 0.5]])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(learn_on=True),
        dict(spectral_radius=-0.1),
        dict(spectral_radius=np.nan),
        dict(leak_rate=0.0),
        dict(leak_rate=1.1),
        dict(input_scale=-1.0),
        dict(bias_scale=-0.1),
        dict(connectivity=0.0),
        dict(connectivity=1.1),
        dict(noise_std=-0.1),
        dict(port_mode="invalid"),
        dict(port_degree=0),
        dict(port_prob=-0.1),
        dict(port_prob=1.5),
    ],
)
def test_invalid_esn_config_rejected(kwargs):
    with pytest.raises((ValueError, TypeError)):
        ESNConfig(**kwargs)


def test_falandays_and_sorn_lesion_hooks_and_reset():
    # Verify Falandays lesion_nodes, lesion_weights, reset, and supports_modulation
    rng = np.random.Generator(np.random.Philox(41))
    f_init = construct_falandays(FalandaysConfig(link_p=0.5), 6, 2, 2, rng)
    f_batch = FalandaysBatch([f_init, f_init])
    assert f_batch.supports_modulation is False
    active = upload([1, 1], qd.i32)
    f_batch.step(upload([[2.0, 2.0], [2.0, 2.0]]), upload(np.zeros((2, 6))), active)

    nmask = np.zeros((2, 6), dtype=np.int32)
    nmask[0, [1, 3]] = 1
    f_batch.lesion_nodes(upload([1, 0], qd.i32), upload(nmask, qd.i32))
    wmask = np.zeros((2, 6, 6), dtype=np.int32)
    wmask[1, 0, :] = 1
    f_batch.lesion_weights(upload([0, 1], qd.i32), upload(wmask, qd.i32))

    f_batch.step(upload([[3.0, 3.0], [3.0, 3.0]]), upload(np.zeros((2, 6))), active)
    fsnap = f_batch.snapshot()
    assert fsnap["spikes"][0, 1] == 0.0 and fsnap["spikes"][0, 3] == 0.0
    assert fsnap["acts"][0, 1] == 0.0 and fsnap["acts"][0, 3] == 0.0
    np.testing.assert_array_equal(fsnap["weights"][1, 0, :], np.zeros(6))
    np.testing.assert_array_equal(fsnap["mask"][1, 0, :], np.zeros(6, dtype=np.int32))

    f_batch.reset(active)
    frestored = f_batch.snapshot()
    np.testing.assert_array_equal(frestored["lesioned_nodes"], np.zeros((2, 6), dtype=np.int32))
    np.testing.assert_array_equal(frestored["mask"][1], f_init.recurrent_mask)
    np.testing.assert_array_equal(frestored["weights"][1], f_init.weights)

    # Verify SORN lesion_nodes (both E and I) and lesion_weights (E<-E, E<-I, I<-E) + reset
    s_init = construct_sorn(SORNConfig(inhibitory_fraction=0.5, p_ee=0.6), 6, 2, 2, rng)
    assert s_init.n_e == 4 and (s_init.count - s_init.n_e) == 2
    s_batch = SORNBatch([s_init, s_init])
    assert s_batch.supports_modulation is False
    s_batch.step(upload([[1.0, 1.0], [1.0, 1.0]]), upload(np.zeros((2, 6))), active)

    snmask = np.zeros((2, 6), dtype=np.int32)
    snmask[0, [0, 4]] = 1  # one E node (0) and one I node (4 = n_e + 0)
    s_batch.lesion_nodes(upload([1, 0], qd.i32), upload(snmask, qd.i32))

    swmask = np.zeros((2, 6, 6), dtype=np.int32)
    swmask[1, 0, 1] = 1  # E <- E
    swmask[1, 1, 4] = 1  # E <- I (i=1, k=0)
    swmask[1, 5, 2] = 1  # I <- E (k=1, j=2)
    s_batch.lesion_weights(upload([0, 1], qd.i32), upload(swmask, qd.i32))

    s_batch.step(upload([[2.0, 2.0], [2.0, 2.0]]), upload(np.zeros((2, 6))), active)
    ssnap = s_batch.snapshot()
    assert ssnap["activity"][0, 0] == 0.0 and ssnap["activity"][0, 4] == 0.0
    assert ssnap["w_ee"][1, 0, 1] == 0.0 and ssnap["ee_mask"][1, 0, 1] == 0
    assert ssnap["w_ei"][1, 1, 0] == 0.0
    assert ssnap["w_ie"][1, 1, 2] == 0.0

    s_batch.reset(active)
    srestored = s_batch.snapshot()
    np.testing.assert_array_equal(srestored["lesioned_nodes"], np.zeros((2, 6), dtype=np.int32))
    np.testing.assert_array_equal(srestored["w_ee"][1], s_init.w_ee)
    np.testing.assert_array_equal(srestored["ee_mask"][1], s_init.ee_mask)
    np.testing.assert_array_equal(srestored["w_ei"][1], s_init.w_ei)
    np.testing.assert_array_equal(srestored["w_ie"][1], s_init.w_ie)
