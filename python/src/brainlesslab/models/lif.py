"""Discrete-time Leaky Integrate-and-Fire spiking E/I network with optional local plasticity.

Runtime weights use ``[batch, destination, source]``. Dale's law is enforced via
a per-node sign vector (``+1`` excitatory, ``-1`` inhibitory) and nonnegative
synaptic weights clipped to ``[0, w_max]`` within the structural mask.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Literal

import numpy as np
import quadrants as qd

from ._validation import validate_cast


@dataclass(frozen=True)
class LIFConfig:
    dt: float = 1.0
    tau_m: float = 20.0
    v_rest: float = 0.0
    v_reset: float = 0.0
    v_thresh: float = 1.0
    refractory_ticks: int = 2
    inhibitory_fraction: float = 0.2
    connectivity: float = 0.1
    w_scale: float = 0.3
    inh_scale: float = 4.0
    input_scale: float = 1.0
    noise_std: float = 0.0
    port_mode: Literal["fixed_degree", "bernoulli"] = "fixed_degree"
    port_degree: int = 6
    port_prob: float = 0.1
    readout_tau: float = 1.0
    stdp_on: bool = False
    eta_stdp: float = 0.005
    tau_pre: float = 20.0
    tau_post: float = 20.0
    istdp_on: bool = False
    eta_istdp: float = 0.005
    homeostasis_on: bool = False
    eta_ip: float = 0.002
    target_rate: float = 0.1
    thresh_min: float = 0.2
    thresh_max: float = 5.0
    weight_norm_on: bool = False
    w_max: float = 2.0
    learn_on: bool = True

    def __post_init__(self):
        bool_fields = ("stdp_on", "istdp_on", "homeostasis_on", "weight_norm_on", "learn_on")
        for name in bool_fields:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        if (
            isinstance(self.refractory_ticks, bool)
            or not isinstance(self.refractory_ticks, (int, np.integer))
            or self.refractory_ticks < 0
        ):
            raise ValueError("refractory_ticks must be a nonnegative integer")
        if (
            isinstance(self.port_degree, bool)
            or not isinstance(self.port_degree, (int, np.integer))
            or self.port_degree < 1
        ):
            raise ValueError("port_degree must be a positive integer")
        if self.port_mode not in ("fixed_degree", "bernoulli"):
            raise ValueError("port_mode must be 'fixed_degree' or 'bernoulli'")
        float_fields = (
            "dt",
            "tau_m",
            "v_rest",
            "v_reset",
            "v_thresh",
            "inhibitory_fraction",
            "connectivity",
            "w_scale",
            "inh_scale",
            "input_scale",
            "noise_std",
            "port_prob",
            "readout_tau",
            "eta_stdp",
            "tau_pre",
            "tau_post",
            "eta_istdp",
            "eta_ip",
            "target_rate",
            "thresh_min",
            "thresh_max",
            "w_max",
        )
        for name in float_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise TypeError(f"{name} must be a real number")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("dt", "tau_m", "tau_pre", "tau_post"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in (
            "w_scale",
            "inh_scale",
            "input_scale",
            "noise_std",
            "eta_stdp",
            "eta_istdp",
            "eta_ip",
            "w_max",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if not 0 <= self.inhibitory_fraction < 1:
            raise ValueError("inhibitory_fraction must lie in [0, 1)")
        if not 0 < self.connectivity <= 1:
            raise ValueError("connectivity must lie in (0, 1]")
        if not 0 <= self.port_prob <= 1:
            raise ValueError("port_prob must lie in [0, 1]")
        if self.readout_tau < 1.0:
            raise ValueError("readout_tau must be >= 1.0")
        if not 0 <= self.target_rate <= 1:
            raise ValueError("target_rate must lie in [0, 1]")
        if self.thresh_min > self.thresh_max:
            raise ValueError("thresh_min must not exceed thresh_max")

    @property
    def plastic_weights(self) -> bool:
        return self.learn_on and (self.stdp_on or self.istdp_on)

    @property
    def plastic_thresholds(self) -> bool:
        return self.learn_on and self.homeostasis_on


@dataclass(frozen=True)
class InitialState:
    config: LIFConfig
    wmat: np.ndarray
    wmask: np.ndarray
    signs: np.ndarray
    input_weights: np.ndarray
    output_mask: np.ndarray
    v0: np.ndarray
    thresh0: np.ndarray
    spikes0: np.ndarray
    exc_row_target: np.ndarray

    def __post_init__(self):
        if not isinstance(self.config, LIFConfig):
            raise TypeError("config must be a LIFConfig")
        if not np.all(np.isin(self.wmask, (0, 1))):
            raise ValueError("wmask must be binary before integer conversion")
        if not np.all(np.isin(self.signs, (-1, 1))):
            raise ValueError("signs must be exactly +1 or -1")
        if not np.all(np.isin(self.spikes0, (0, 1))):
            raise ValueError("spikes0 must be binary")
        for name in (
            "wmat",
            "wmask",
            "signs",
            "input_weights",
            "output_mask",
            "v0",
            "thresh0",
            "spikes0",
            "exc_row_target",
        ):
            kind = np.int32 if name in ("wmask", "signs") else np.float64
            value = np.array(getattr(self, name), dtype=kind, order="C", copy=True)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        n = self.v0.size
        if self.v0.shape != (n,) or n < 1:
            raise ValueError("v0 must be a nonempty vector")
        if self.wmat.shape != (n, n) or self.wmask.shape != (n, n):
            raise ValueError("recurrent arrays must be destination-by-source square matrices")
        if np.any(self.wmat < 0):
            raise ValueError("wmat must be nonnegative (Dale's law signs are in signs)")
        if (
            self.input_weights.ndim != 2
            or self.input_weights.shape[0] != n
            or self.input_weights.shape[1] < 1
        ):
            raise ValueError("input_weights must be node-by-receptor")
        if (
            self.output_mask.ndim != 2
            or self.output_mask.shape[1] != n
            or self.output_mask.shape[0] < 1
        ):
            raise ValueError("output_mask must be effector-by-node")
        if np.any(self.output_mask < 0):
            raise ValueError("output_mask must be nonnegative")
        if any(
            getattr(self, name).shape != (n,)
            for name in ("signs", "thresh0", "spikes0", "exc_row_target")
        ):
            raise ValueError("node vectors must match node count")
        if np.any(self.exc_row_target < 0):
            raise ValueError("exc_row_target must be nonnegative")


def _fixed_degree_input_mask(
    count: int, n_inputs: int, degree: int, rng: np.random.Generator
) -> np.ndarray:
    mask = np.zeros((count, n_inputs), dtype=bool)
    k = min(count, degree)
    for receptor in range(n_inputs):
        mask[rng.permutation(count)[:k], receptor] = True
    return mask


def _fixed_degree_output_mask(
    count: int, n_effectors: int, degree: int, rng: np.random.Generator
) -> np.ndarray:
    mask = np.zeros((n_effectors, count), dtype=np.float64)
    k = min(count, degree)
    for effector in range(n_effectors):
        mask[effector, rng.permutation(count)[:k]] = 1.0
    return mask


def construct(
    config: LIFConfig, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
) -> InitialState:
    """Construct a seeded Dale's-law LIF E/I network."""
    if not isinstance(config, LIFConfig):
        raise TypeError("config must be a LIFConfig")
    if any(
        isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1
        for v in (count, n_inputs, n_effectors)
    ):
        raise ValueError("node and port counts must be positive integers")
    if not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be an owned numpy Generator")

    count = int(count)
    n_inputs = int(n_inputs)
    n_effectors = int(n_effectors)

    n_inh = min(count - 1, max(0, round(count * config.inhibitory_fraction)))
    n_exc = count - n_inh
    signs = np.ones(count, dtype=np.int32)
    signs[n_exc:] = -1

    if config.connectivity < 1.0:
        wmask = rng.random((count, count)) < config.connectivity
    else:
        wmask = np.ones((count, count), dtype=bool)
    np.fill_diagonal(wmask, False)

    col_scale = np.where(signs == 1, config.w_scale, config.w_scale * config.inh_scale)
    wmat = rng.random((count, count)) * col_scale[None, :]
    wmat = np.where(wmask, np.clip(wmat, 0.0, config.w_max), 0.0)

    if config.port_mode == "fixed_degree":
        in_mask = _fixed_degree_input_mask(count, n_inputs, config.port_degree, rng)
        output_mask = _fixed_degree_output_mask(count, n_effectors, config.port_degree, rng)
    else:
        in_mask = rng.random((count, n_inputs)) < config.port_prob
        output_mask = (rng.random((n_effectors, count)) < config.port_prob).astype(np.float64)

    input_weights = in_mask.astype(np.float64) * config.input_scale
    v0 = np.full(count, config.v_rest, dtype=np.float64)
    thresh0 = np.full(count, config.v_thresh, dtype=np.float64)
    spikes0 = np.zeros(count, dtype=np.float64)
    exc_row_target = np.sum(wmat[:, signs == 1], axis=1)

    return InitialState(
        config=config,
        wmat=wmat,
        wmask=wmask.astype(np.int32),
        signs=signs,
        input_weights=input_weights,
        output_mask=output_mask,
        v0=v0,
        thresh0=thresh0,
        spikes0=spikes0,
        exc_row_target=exc_row_target,
    )


# Live annotations are intentional: Quadrants inspects concrete bundle types.
@dataclass(frozen=True)
class _State:
    v: qd.types.NDArray[None, 2]
    thresh: qd.types.NDArray[None, 2]
    spikes: qd.types.NDArray[None, 2]
    prev_spikes: qd.types.NDArray[None, 2]
    refrac: qd.types.NDArray[qd.i32, 2]
    pre_trace: qd.types.NDArray[None, 2]
    post_trace: qd.types.NDArray[None, 2]
    wmat: qd.types.NDArray[None, 3]
    wmask: qd.types.NDArray[qd.i32, 3]
    effectors: qd.types.NDArray[None, 2]
    finite: qd.types.NDArray[qd.i32, 1]
    learning: qd.types.NDArray[qd.i32, 1]
    weight_learning: qd.types.NDArray[qd.i32, 1]
    raw_finite: qd.types.NDArray[qd.i32, 2]
    lesioned_nodes: qd.types.NDArray[qd.i32, 2]


@dataclass(frozen=True)
class _Fixed:
    wmat0: qd.types.NDArray[None, 3]
    wmask0: qd.types.NDArray[qd.i32, 3]
    signs: qd.types.NDArray[qd.i32, 2]
    input_weights: qd.types.NDArray[None, 3]
    output_mask: qd.types.NDArray[None, 3]
    v0: qd.types.NDArray[None, 2]
    thresh0: qd.types.NDArray[None, 2]
    spikes0: qd.types.NDArray[None, 2]
    exc_row_target: qd.types.NDArray[None, 2]
    # params columns:
    # 0: dt, 1: tau_m, 2: v_rest, 3: v_reset, 4: noise_std, 5: readout_tau,
    # 6: eta_stdp, 7: decay_pre, 8: decay_post, 9: eta_istdp, 10: tau_post,
    # 11: eta_ip, 12: target_rate, 13: thresh_min, 14: thresh_max, 15: w_max
    params: qd.types.NDArray[None, 2]
    # flags columns:
    # 0: refractory_ticks, 1: stdp_on, 2: istdp_on,
    # 3: homeostasis_on, 4: weight_norm_on, 5: learn_on
    flags: qd.types.NDArray[qd.i32, 2]


@qd.func
def _real_zero(precision: qd.template()):  # pyright: ignore[reportInvalidTypeForm]
    if qd.static(precision == 64):
        return qd.cast(0, qd.f64)
    else:
        return qd.cast(0, qd.f32)


@qd.func
def _real_one(precision: qd.template()):  # pyright: ignore[reportInvalidTypeForm]
    if qd.static(precision == 64):
        return qd.cast(1, qd.f64)
    else:
        return qd.cast(1, qd.f32)


@qd.func
def _is_finite(value):
    return not qd.math.isnan(value) and not qd.math.isinf(value)


@qd.kernel(fastcache=True)
def _save_previous(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b, i in qd.ndrange(s.spikes.shape[0], s.spikes.shape[1]):
        if active[b] != 0:
            s.prev_spikes[b, i] = s.spikes[b, i]


@qd.kernel(fastcache=True)
def _integrate(
    s: _State,
    f: _Fixed,
    inputs: qd.types.NDArray[None, 2],
    noise: qd.types.NDArray[None, 2],
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0:
            zero = _real_zero(real)
            one = _real_one(real)
            if s.lesioned_nodes[b, i] != 0:
                s.v[b, i] = f.params[b, 3]
                s.spikes[b, i] = zero
                s.refrac[b, i] = 0
                s.pre_trace[b, i] = zero
                s.post_trace[b, i] = zero
                s.raw_finite[b, i] = 1
            else:
                i_rec = zero
                for j in range(s.v.shape[1]):
                    i_rec += s.wmat[b, i, j] * (s.prev_spikes[b, j] * f.signs[b, j])
                i_ext = zero
                for r in range(inputs.shape[1]):
                    i_ext += f.input_weights[b, i, r] * inputs[b, r]
                noise_term = f.params[b, 4] * noise[b, i]
                if s.refrac[b, i] > 0:
                    s.refrac[b, i] = s.refrac[b, i] - 1
                    s.v[b, i] = f.params[b, 3]
                    s.spikes[b, i] = zero
                    s.raw_finite[b, i] = qd.cast(
                        _is_finite(i_rec)
                        and _is_finite(i_ext)
                        and _is_finite(noise_term)
                        and _is_finite(s.thresh[b, i]),
                        qd.i32,
                    )
                else:
                    dt_over_tau = f.params[b, 0] / f.params[b, 1]
                    dv = dt_over_tau * (-(s.v[b, i] - f.params[b, 2]) + i_rec + i_ext) + noise_term
                    v_new = s.v[b, i] + dv
                    th = s.thresh[b, i]
                    s.raw_finite[b, i] = qd.cast(_is_finite(v_new) and _is_finite(th), qd.i32)
                    if v_new >= th:
                        s.spikes[b, i] = one
                        s.v[b, i] = f.params[b, 3]
                        s.refrac[b, i] = f.flags[b, 0]
                    else:
                        s.spikes[b, i] = zero
                        s.v[b, i] = v_new


@qd.kernel(fastcache=True)
def _decay_traces(s: _State, f: _Fixed, active: qd.types.NDArray[qd.i32, 1]):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0 and s.lesioned_nodes[b, i] == 0:
            s.pre_trace[b, i] = s.pre_trace[b, i] * f.params[b, 7]
            s.post_trace[b, i] = s.post_trace[b, i] * f.params[b, 8]


@qd.kernel(fastcache=True)
def _adapt(
    s: _State,
    f: _Fixed,
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0 and s.learning[b] != 0 and s.lesioned_nodes[b, i] == 0:
            zero = _real_zero(real)
            w_max = f.params[b, 15]
            if s.weight_learning[b] != 0:
                stdp_on = f.flags[b, 1] != 0
                istdp_on = f.flags[b, 2] != 0
                if (stdp_on or istdp_on) and f.signs[b, i] == 1:
                    for j in range(s.v.shape[1]):
                        if s.wmask[b, i, j] != 0:
                            w = s.wmat[b, i, j]
                            if stdp_on and f.signs[b, j] == 1:
                                dw = f.params[b, 6] * (
                                    s.pre_trace[b, j] * s.spikes[b, i]
                                    - s.post_trace[b, i] * s.spikes[b, j]
                                )
                                w = w + dw
                            elif istdp_on and f.signs[b, j] == -1:
                                alpha_i = 2 * f.params[b, 12] * f.params[b, 10]
                                dw = (
                                    f.params[b, 9] * (s.post_trace[b, i] - alpha_i) * s.spikes[b, j]
                                    + f.params[b, 9] * s.pre_trace[b, j] * s.spikes[b, i]
                                )
                                w = w + dw
                            if not _is_finite(w):
                                s.raw_finite[b, i] = 0
                            else:
                                w = qd.min(w_max, qd.max(zero, w))
                            s.wmat[b, i, j] = w
                if f.flags[b, 4] != 0 and f.exc_row_target[b, i] > 0:
                    exc_sum = zero
                    for j in range(s.v.shape[1]):
                        if s.wmask[b, i, j] != 0 and f.signs[b, j] == 1:
                            exc_sum += s.wmat[b, i, j]
                    if not _is_finite(exc_sum):
                        s.raw_finite[b, i] = 0
                    elif exc_sum > 0:
                        scale = f.exc_row_target[b, i] / exc_sum
                        if not _is_finite(scale):
                            s.raw_finite[b, i] = 0
                        else:
                            for j in range(s.v.shape[1]):
                                if s.wmask[b, i, j] != 0 and f.signs[b, j] == 1:
                                    w = s.wmat[b, i, j] * scale
                                    if not _is_finite(w):
                                        s.raw_finite[b, i] = 0
                                    else:
                                        w = qd.min(w_max, qd.max(zero, w))
                                    s.wmat[b, i, j] = w
            if f.flags[b, 3] != 0:
                th = s.thresh[b, i] + f.params[b, 11] * (s.spikes[b, i] - f.params[b, 12])
                if not _is_finite(th):
                    s.raw_finite[b, i] = 0
                else:
                    th = qd.min(f.params[b, 14], qd.max(f.params[b, 13], th))
                s.thresh[b, i] = th


@qd.kernel(fastcache=True)
def _increment_traces(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0 and s.lesioned_nodes[b, i] == 0:
            s.pre_trace[b, i] = s.pre_trace[b, i] + s.spikes[b, i]
            s.post_trace[b, i] = s.post_trace[b, i] + s.spikes[b, i]


@qd.kernel(fastcache=True)
def _readout(
    s: _State,
    f: _Fixed,
    active: qd.types.NDArray[qd.i32, 1],
    instantaneous_only: qd.i32,
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, m in qd.ndrange(s.effectors.shape[0], s.effectors.shape[1]):
        if active[b] != 0:
            zero = _real_zero(real)
            one = _real_one(real)
            total = zero
            denom = zero
            for i in range(s.spikes.shape[1]):
                total += f.output_mask[b, m, i] * s.spikes[b, i]
                denom += f.output_mask[b, m, i]
            inst = zero
            if denom > 0:
                inst = total / denom
            tau = f.params[b, 5]
            value = inst
            if instantaneous_only == 0 and tau > 1:
                alpha = one / tau
                value = (one - alpha) * s.effectors[b, m] + alpha * inst
            if _is_finite(value):
                value = qd.min(one, qd.max(zero, value))
            s.effectors[b, m] = value


@qd.kernel(fastcache=True)
def _finite(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b in range(s.v.shape[0]):
        if active[b] != 0:
            valid = s.finite[b]
            for i in range(s.v.shape[1]):
                if (
                    s.raw_finite[b, i] == 0
                    or not _is_finite(s.v[b, i])
                    or not _is_finite(s.thresh[b, i])
                    or not _is_finite(s.pre_trace[b, i])
                    or not _is_finite(s.post_trace[b, i])
                ):
                    valid = 0
            for m in range(s.effectors.shape[1]):
                if not _is_finite(s.effectors[b, m]):
                    valid = 0
            s.finite[b] = valid


@qd.kernel(fastcache=True)
def _reset(
    s: _State,
    f: _Fixed,
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0:
            zero = _real_zero(real)
            s.v[b, i] = f.v0[b, i]
            s.thresh[b, i] = f.thresh0[b, i]
            s.spikes[b, i] = f.spikes0[b, i]
            s.prev_spikes[b, i] = zero
            s.refrac[b, i] = 0
            s.pre_trace[b, i] = zero
            s.post_trace[b, i] = zero
            s.raw_finite[b, i] = 1
            s.lesioned_nodes[b, i] = 0
            for j in range(s.v.shape[1]):
                s.wmat[b, i, j] = f.wmat0[b, i, j]
                s.wmask[b, i, j] = f.wmask0[b, i, j]
    for b in range(s.v.shape[0]):
        if active[b] != 0:
            s.learning[b] = f.flags[b, 5]
            s.weight_learning[b] = f.flags[b, 5]
            s.finite[b] = 1
            for m in range(s.effectors.shape[1]):
                s.effectors[b, m] = _real_zero(real)


@qd.kernel(fastcache=True)
def _freeze(s: _State, active: qd.types.NDArray[qd.i32, 1], all_plasticity: qd.i32):
    for b in range(s.learning.shape[0]):
        if active[b] != 0:
            s.weight_learning[b] = 0
            if all_plasticity != 0:
                s.learning[b] = 0


@qd.kernel(fastcache=True)
def _lesion_nodes(
    s: _State,
    f: _Fixed,
    slot_mask: qd.types.NDArray[qd.i32, 1],
    node_mask: qd.types.NDArray[qd.i32, 2],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if slot_mask[b] != 0 and node_mask[b, i] != 0:
            zero = _real_zero(real)
            s.lesioned_nodes[b, i] = 1
            s.v[b, i] = f.params[b, 3]
            s.spikes[b, i] = zero
            s.refrac[b, i] = 0
            s.pre_trace[b, i] = zero
            s.post_trace[b, i] = zero


@qd.kernel(fastcache=True)
def _lesion_weights(
    s: _State,
    slot_mask: qd.types.NDArray[qd.i32, 1],
    weight_mask: qd.types.NDArray[qd.i32, 3],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i, j in qd.ndrange(s.wmat.shape[0], s.wmat.shape[1], s.wmat.shape[2]):
        if slot_mask[b] != 0 and weight_mask[b, i, j] != 0:
            s.wmat[b, i, j] = _real_zero(real)
            s.wmask[b, i, j] = 0


class ModelBatch:
    """Persistent device state for batched LIF E/I spiking networks."""

    supports_modulation: bool = False

    def __init__(self, initials: Sequence[InitialState], dtype="float64"):
        initials = tuple(initials)
        if not initials:
            raise ValueError("a model batch needs at least one initial state")
        for state in initials:
            if not isinstance(state, InitialState):
                raise TypeError("initials must contain LIF InitialState values")
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float64"), np.dtype("float32")):
            raise ValueError("dtype must be float64 or float32")
        validate_cast(initials, dtype)
        for state in initials:
            for name in ("dt", "tau_m", "tau_pre", "tau_post"):
                if np.asarray(getattr(state.config, name), dtype=dtype) <= 0:
                    raise ValueError(f"{name} must remain positive after casting to {dtype.name}")
        shape = (
            initials[0].v0.size,
            initials[0].input_weights.shape[1],
            initials[0].output_mask.shape[0],
        )
        if any(
            (v.v0.size, v.input_weights.shape[1], v.output_mask.shape[0]) != shape for v in initials
        ):
            raise ValueError("batch slots must have equal node and port widths")
        self.batch_size = len(initials)
        self.count, self.n_inputs, self.n_effectors = shape
        self.dtype = dtype
        self._real = qd.f64 if dtype == np.dtype("float64") else qd.f32
        self._precision = 64 if dtype == np.dtype("float64") else 32

        def upload(values, integer=False):
            host = np.array(values, dtype=np.int32 if integer else dtype, order="C", copy=True)
            array = qd.ndarray(qd.i32 if integer else self._real, host.shape)
            array.from_numpy(host)
            return array

        def stack(name, integer=False):
            return upload(np.stack([getattr(v, name) for v in initials]), integer)

        def zeros_node():
            return upload(np.zeros((self.batch_size, self.count)))

        self._state = _State(
            v=stack("v0"),
            thresh=stack("thresh0"),
            spikes=stack("spikes0"),
            prev_spikes=zeros_node(),
            refrac=upload(np.zeros((self.batch_size, self.count)), True),
            pre_trace=zeros_node(),
            post_trace=zeros_node(),
            wmat=stack("wmat"),
            wmask=stack("wmask", True),
            effectors=upload(np.zeros((self.batch_size, self.n_effectors))),
            finite=upload(np.ones(self.batch_size), True),
            learning=upload([v.config.learn_on for v in initials], True),
            weight_learning=upload([v.config.learn_on for v in initials], True),
            raw_finite=upload(np.ones((self.batch_size, self.count)), True),
            lesioned_nodes=upload(np.zeros((self.batch_size, self.count)), True),
        )
        self._fixed = _Fixed(
            wmat0=stack("wmat"),
            wmask0=stack("wmask", True),
            signs=stack("signs", True),
            input_weights=stack("input_weights"),
            output_mask=stack("output_mask"),
            v0=stack("v0"),
            thresh0=stack("thresh0"),
            spikes0=stack("spikes0"),
            exc_row_target=stack("exc_row_target"),
            params=upload(
                [
                    [
                        v.config.dt,
                        v.config.tau_m,
                        v.config.v_rest,
                        v.config.v_reset,
                        v.config.noise_std,
                        v.config.readout_tau,
                        v.config.eta_stdp,
                        math.exp(-v.config.dt / v.config.tau_pre),
                        math.exp(-v.config.dt / v.config.tau_post),
                        v.config.eta_istdp,
                        v.config.tau_post,
                        v.config.eta_ip,
                        v.config.target_rate,
                        v.config.thresh_min,
                        v.config.thresh_max,
                        v.config.w_max,
                    ]
                    for v in initials
                ]
            ),
            flags=upload(
                [
                    [
                        v.config.refractory_ticks,
                        v.config.stdp_on,
                        v.config.istdp_on,
                        v.config.homeostasis_on,
                        v.config.weight_norm_on,
                        v.config.learn_on,
                    ]
                    for v in initials
                ],
                True,
            ),
        )
        _readout(
            self._state, self._fixed, upload(np.ones(self.batch_size), True), 1, self._precision
        )

    @property
    def activity(self):
        return self._state.spikes

    @property
    def effectors(self):
        return self._state.effectors

    @property
    def finite(self):
        return self._state.finite

    def _check_active(self, active):
        if active.shape != (self.batch_size,) or active.dtype != qd.i32:
            raise ValueError("active must be a rank-one int32 Quadrants array matching batch width")

    def step(self, inputs, noise, active):
        self._check_active(active)
        if inputs.shape != (self.batch_size, self.n_inputs) or noise.shape != (
            self.batch_size,
            self.count,
        ):
            raise ValueError("input or noise shape does not match model batch")
        if inputs.dtype != self._real or noise.dtype != self._real:
            raise ValueError("inputs and noise must match the model dtype")
        _save_previous(self._state, active)
        _integrate(self._state, self._fixed, inputs, noise, active, self._precision)
        _decay_traces(self._state, self._fixed, active)
        _adapt(self._state, self._fixed, active, self._precision)
        _increment_traces(self._state, active)
        _readout(self._state, self._fixed, active, 0, self._precision)
        _finite(self._state, active)

    def reset(self, active):
        self._check_active(active)
        _reset(self._state, self._fixed, active, self._precision)
        _readout(self._state, self._fixed, active, 1, self._precision)

    def freeze_weights(self, active):
        self._check_active(active)
        _freeze(self._state, active, 0)

    def freeze_plasticity(self, active):
        self._check_active(active)
        _freeze(self._state, active, 1)

    def lesion_nodes(self, slot_mask, node_mask):
        self._check_active(slot_mask)
        if node_mask.shape != (self.batch_size, self.count) or node_mask.dtype != qd.i32:
            raise ValueError("node_mask must have [batch, node] int32 dimensions")
        _lesion_nodes(self._state, self._fixed, slot_mask, node_mask, self._precision)
        _readout(self._state, self._fixed, slot_mask, 0, self._precision)

    def lesion_weights(self, slot_mask, weight_mask):
        self._check_active(slot_mask)
        if (
            weight_mask.shape != (self.batch_size, self.count, self.count)
            or weight_mask.dtype != qd.i32
        ):
            raise ValueError("weight_mask must have [batch, node, node] int32 dimensions")
        _lesion_weights(self._state, slot_mask, weight_mask, self._precision)

    def snapshot(self):
        """Return independent host arrays for diagnostics, outside the hot path."""
        return {
            item.name: np.array(getattr(self._state, item.name).to_numpy(), copy=True)
            for item in fields(_State)
        }
