"""Three-factor reward-modulated STDP (R-STDP) spiking E/I network in Quadrants.

All recurrent weight and eligibility matrices use ``[batch, destination, source]``.
During ``step()``, synaptic plasticity accumulates causal pair-based STDP increments
into decaying eligibility traces without mutating weights. During ``modulate()``,
a scalar per-slot modulator scales eligibility into bounded excitatory recurrent
weights (and optionally sensory input weights).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Literal

import numpy as np
import quadrants as qd

from ._validation import validate_cast


@dataclass(frozen=True)
class RSTDPConfig:
    # LIF E/I dynamics
    dt: float = 1.0
    tau_m: float = 20.0
    v_rest: float = 0.0
    v_reset: float = 0.0
    v_thresh: float = 1.0
    refractory_ticks: int = 2
    inhibitory_fraction: float = 0.2
    connectivity: float = 0.15
    w_scale: float = 0.35
    inh_scale: float = 4.0
    input_scale: float = 1.0
    noise_std: float = 0.0
    port_mode: Literal["fixed_degree", "bernoulli"] = "fixed_degree"
    port_degree: int = 6
    port_prob: float = 0.1
    readout_tau: float = 1.0
    # Three-factor eligibility + modulation parameters
    tau_pre: float = 20.0
    tau_post: float = 20.0
    tau_elig: float = 100.0
    eta_rstdp: float = 0.02
    a_plus: float = 1.0
    a_minus: float = 1.0
    w_max: float = 2.0
    elig_clip: float = 5.0
    # Optional local homeostatic threshold adaptation
    homeostasis_on: bool = True
    eta_ip: float = 0.002
    target_rate: float = 0.1
    thresh_min: float = 0.2
    thresh_max: float = 5.0
    # Optional input-to-reservoir three-factor plasticity
    plastic_inputs: bool = True
    learn_on: bool = True

    def __post_init__(self):
        for name in ("homeostasis_on", "plastic_inputs", "learn_on"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        for name in ("refractory_ticks", "port_degree"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
        if self.refractory_ticks < 0:
            raise ValueError("refractory_ticks must be nonnegative")
        if self.port_degree < 1:
            raise ValueError("port_degree must be at least 1")
        if self.port_mode not in ("fixed_degree", "bernoulli"):
            raise ValueError("port_mode must be 'fixed_degree' or 'bernoulli'")

        for item in fields(self):
            value = getattr(self, item.name)
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float, np.number)) and not math.isfinite(float(value)):
                raise ValueError(f"{item.name} must be finite")

        for name in ("dt", "tau_m", "tau_pre", "tau_post", "tau_elig", "w_max", "elig_clip"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.readout_tau < 1.0:
            raise ValueError("readout_tau must be at least 1.0")
        for name in (
            "w_scale",
            "inh_scale",
            "input_scale",
            "noise_std",
            "eta_rstdp",
            "a_plus",
            "a_minus",
            "eta_ip",
        ):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if not 0.0 <= self.inhibitory_fraction < 1.0:
            raise ValueError("inhibitory_fraction must lie in [0, 1)")
        for name in ("connectivity", "port_prob", "target_rate"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must lie in [0, 1]")
        if self.thresh_min > self.thresh_max:
            raise ValueError("thresh_min must not exceed thresh_max")


@dataclass(frozen=True)
class InitialState:
    config: RSTDPConfig
    wmat: np.ndarray
    wmask: np.ndarray
    signs: np.ndarray
    input_weights: np.ndarray
    input_mask: np.ndarray
    output_mask: np.ndarray
    v0: np.ndarray
    thresh0: np.ndarray

    def __post_init__(self):
        if not isinstance(self.config, RSTDPConfig):
            raise TypeError("config must be an RSTDPConfig")
        for name in ("wmask", "input_mask"):
            raw = np.asarray(getattr(self, name))
            if not np.all(np.isin(raw, (0, 1))):
                raise ValueError(f"{name} must be binary before integer conversion")
        if not np.all(np.isin(np.asarray(self.signs), (-1, 1))):
            raise ValueError("signs must be +1 or -1")

        int_fields = ("wmask", "signs", "input_mask")
        all_fields = (
            "wmat",
            "wmask",
            "signs",
            "input_weights",
            "input_mask",
            "output_mask",
            "v0",
            "thresh0",
        )
        for name in all_fields:
            kind = np.int32 if name in int_fields else np.float64
            value = np.array(getattr(self, name), dtype=kind, order="C", copy=True)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            value.flags.writeable = False
            object.__setattr__(self, name, value)

        n = self.v0.size
        if self.v0.shape != (n,) or n < 1:
            raise ValueError("v0 must be a nonempty vector")
        if self.thresh0.shape != (n,) or self.signs.shape != (n,):
            raise ValueError("thresh0 and signs must match node count")
        if self.wmat.shape != (n, n) or self.wmask.shape != (n, n):
            raise ValueError("wmat and wmask must be destination-by-source square matrices")
        if (
            self.input_weights.ndim != 2
            or self.input_weights.shape[0] != n
            or self.input_weights.shape[1] < 1
        ):
            raise ValueError("input_weights must be node-by-receptor")
        if self.input_mask.shape != self.input_weights.shape:
            raise ValueError("input_mask must match input_weights shape")
        if (
            self.output_mask.ndim != 2
            or self.output_mask.shape[0] != n
            or self.output_mask.shape[1] < 1
        ):
            raise ValueError("output_mask must be node-by-effector")
        if np.any(self.output_mask < 0):
            raise ValueError("output_mask must be nonnegative")


def _fixed_degree_mask(
    count: int, n_ports: int, degree: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample distinct nodes independently for each port."""
    mask = np.zeros((count, n_ports), dtype=np.int32)
    fanout = min(count, degree)
    for port in range(n_ports):
        mask[rng.permutation(count)[:fanout], port] = 1
    return mask


def construct(
    config: RSTDPConfig,
    count: int,
    n_inputs: int,
    n_effectors: int,
    rng: np.random.Generator,
) -> InitialState:
    """Construct seeded E/I wiring and ports using an owned NumPy Generator."""
    if not isinstance(config, RSTDPConfig):
        raise TypeError("config must be an RSTDPConfig")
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

    n_inh = min(count - 1, max(0, round(config.inhibitory_fraction * count)))
    n_exc = count - n_inh
    signs = np.ones(count, dtype=np.int32)
    if n_inh > 0:
        signs[n_exc:] = -1

    wmask = (rng.random((count, count)) < config.connectivity).astype(np.int32)
    np.fill_diagonal(wmask, 0)

    magnitudes = rng.uniform(0.5, 1.5, size=(count, count))
    col_scale = np.where(signs > 0, config.w_scale, config.w_scale * config.inh_scale)
    wmat = magnitudes * col_scale[None, :] * wmask
    if n_exc > 0:
        wmat[:, :n_exc] = np.minimum(wmat[:, :n_exc], config.w_max)

    if config.port_mode == "fixed_degree":
        input_mask = _fixed_degree_mask(count, n_inputs, config.port_degree, rng)
        output_mask = _fixed_degree_mask(count, n_effectors, config.port_degree, rng).astype(
            np.float64
        )
    else:
        input_mask = (rng.random((count, n_inputs)) < config.port_prob).astype(np.int32)
        output_mask = (rng.random((count, n_effectors)) < config.port_prob).astype(np.float64)

    input_weights = input_mask.astype(np.float64) * config.input_scale
    if config.plastic_inputs:
        input_weights = np.minimum(input_weights, config.w_max)

    v0 = np.full(count, config.v_rest, dtype=np.float64)
    thresh0 = np.full(count, config.v_thresh, dtype=np.float64)
    return InitialState(
        config=config,
        wmat=wmat,
        wmask=wmask,
        signs=signs,
        input_weights=input_weights,
        input_mask=input_mask,
        output_mask=output_mask,
        v0=v0,
        thresh0=thresh0,
    )


# Live annotations are intentional: Quadrants expands these frozen bundles.
@dataclass(frozen=True)
class _State:
    v: qd.types.NDArray[None, 2]
    refrac: qd.types.NDArray[qd.i32, 2]
    spikes: qd.types.NDArray[None, 2]
    prev_spikes: qd.types.NDArray[None, 2]
    readout: qd.types.NDArray[None, 2]
    thresh: qd.types.NDArray[None, 2]
    pre_trace: qd.types.NDArray[None, 2]
    post_trace: qd.types.NDArray[None, 2]
    in_trace: qd.types.NDArray[None, 2]
    wmat: qd.types.NDArray[None, 3]
    wmask: qd.types.NDArray[qd.i32, 3]
    w_in: qd.types.NDArray[None, 3]
    elig: qd.types.NDArray[None, 3]
    elig_in: qd.types.NDArray[None, 3]
    lesioned_nodes: qd.types.NDArray[qd.i32, 2]
    weights_frozen: qd.types.NDArray[qd.i32, 1]
    plasticity_frozen: qd.types.NDArray[qd.i32, 1]
    finite: qd.types.NDArray[qd.i32, 1]
    raw_finite: qd.types.NDArray[qd.i32, 2]


@dataclass(frozen=True)
class _Fixed:
    wmat0: qd.types.NDArray[None, 3]
    wmask0: qd.types.NDArray[qd.i32, 3]
    signs: qd.types.NDArray[qd.i32, 2]
    w_in0: qd.types.NDArray[None, 3]
    input_mask: qd.types.NDArray[qd.i32, 3]
    output_mask: qd.types.NDArray[None, 3]
    v0: qd.types.NDArray[None, 2]
    thresh0: qd.types.NDArray[None, 2]
    params: qd.types.NDArray[None, 2]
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


@qd.func
def _clip(value, low, high):
    result = value
    if result < low:
        result = low
    if result > high:
        result = high
    return result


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
                s.v[b, i] = f.params[b, 1]
                s.spikes[b, i] = zero
                s.refrac[b, i] = 0
                s.raw_finite[b, i] = 1
            else:
                i_ext = zero
                for r in range(inputs.shape[1]):
                    if f.input_mask[b, i, r] != 0:
                        i_ext += s.w_in[b, i, r] * inputs[b, r]
                i_rec = zero
                for j in range(s.v.shape[1]):
                    if s.wmask[b, i, j] != 0:
                        i_rec += s.wmat[b, i, j] * (s.prev_spikes[b, j] * f.signs[b, j])
                valid = (
                    _is_finite(i_ext)
                    and _is_finite(i_rec)
                    and _is_finite(noise[b, i])
                    and _is_finite(s.thresh[b, i])
                )
                if s.refrac[b, i] > 0:
                    s.v[b, i] = f.params[b, 2]
                    s.spikes[b, i] = zero
                    s.refrac[b, i] = s.refrac[b, i] - 1
                    s.raw_finite[b, i] = qd.cast(valid, qd.i32)
                else:
                    v_next = (
                        s.v[b, i]
                        + f.params[b, 0] * (-(s.v[b, i] - f.params[b, 1]) + i_rec + i_ext)
                        + f.params[b, 3] * noise[b, i]
                    )
                    valid = valid and _is_finite(v_next)
                    s.raw_finite[b, i] = qd.cast(valid, qd.i32)
                    if v_next >= s.thresh[b, i]:
                        s.spikes[b, i] = one
                        s.v[b, i] = f.params[b, 2]
                        s.refrac[b, i] = f.flags[b, 0]
                    else:
                        s.spikes[b, i] = zero
                        s.v[b, i] = v_next
                        s.refrac[b, i] = 0


@qd.kernel(fastcache=True)
def _update_in_trace(
    s: _State,
    f: _Fixed,
    inputs: qd.types.NDArray[None, 2],
    active: qd.types.NDArray[qd.i32, 1],
):
    for b, r in qd.ndrange(s.in_trace.shape[0], s.in_trace.shape[1]):
        if active[b] != 0:
            s.in_trace[b, r] = f.params[b, 5] * s.in_trace[b, r] + inputs[b, r]


@qd.kernel(fastcache=True)
def _update_eligibility_and_homeostasis(
    s: _State,
    f: _Fixed,
    inputs: qd.types.NDArray[None, 2],
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0:
            zero = _real_zero(real)
            if s.lesioned_nodes[b, i] != 0:
                for j in range(s.v.shape[1]):
                    s.elig[b, i, j] = zero
                for r in range(inputs.shape[1]):
                    s.elig_in[b, i, r] = zero
            else:
                decay_pre = f.params[b, 5]
                decay_post = f.params[b, 6]
                decay_elig = f.params[b, 7]
                a_plus = f.params[b, 9]
                a_minus = f.params[b, 10]
                e_clip = f.params[b, 12]
                post_dec = decay_post * s.post_trace[b, i]
                spk_i = s.spikes[b, i]

                for j in range(s.v.shape[1]):
                    if s.wmask[b, i, j] != 0 and f.signs[b, j] > 0 and s.lesioned_nodes[b, j] == 0:
                        pre_dec = decay_pre * s.pre_trace[b, j]
                        delta = a_plus * pre_dec * spk_i - a_minus * post_dec * s.spikes[b, j]
                        e_new = decay_elig * s.elig[b, i, j] + delta
                        if not _is_finite(e_new):
                            s.raw_finite[b, i] = 0
                        s.elig[b, i, j] = _clip(e_new, -e_clip, e_clip)
                    else:
                        s.elig[b, i, j] = zero

                for r in range(inputs.shape[1]):
                    if f.flags[b, 2] != 0 and f.input_mask[b, i, r] != 0:
                        delta_in = (
                            a_plus * s.in_trace[b, r] * spk_i - a_minus * post_dec * inputs[b, r]
                        )
                        e_in_new = decay_elig * s.elig_in[b, i, r] + delta_in
                        if not _is_finite(e_in_new):
                            s.raw_finite[b, i] = 0
                        s.elig_in[b, i, r] = _clip(e_in_new, -e_clip, e_clip)
                    else:
                        s.elig_in[b, i, r] = zero

                if f.flags[b, 1] != 0 and f.flags[b, 3] != 0 and s.plasticity_frozen[b] == 0:
                    t_new = s.thresh[b, i] + f.params[b, 13] * (spk_i - f.params[b, 14])
                    if not _is_finite(t_new):
                        s.raw_finite[b, i] = 0
                    s.thresh[b, i] = _clip(t_new, f.params[b, 15], f.params[b, 16])


@qd.kernel(fastcache=True)
def _update_spike_traces(
    s: _State,
    f: _Fixed,
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0:
            zero = _real_zero(real)
            if s.lesioned_nodes[b, i] != 0:
                s.pre_trace[b, i] = zero
                s.post_trace[b, i] = zero
            else:
                s.pre_trace[b, i] = f.params[b, 5] * s.pre_trace[b, i] + s.spikes[b, i]
                s.post_trace[b, i] = f.params[b, 6] * s.post_trace[b, i] + s.spikes[b, i]


@qd.kernel(fastcache=True)
def _readout(
    s: _State,
    f: _Fixed,
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, e in qd.ndrange(s.readout.shape[0], s.readout.shape[1]):
        if active[b] != 0:
            zero = _real_zero(real)
            one = _real_one(real)
            total = zero
            count = zero
            for i in range(s.spikes.shape[1]):
                total += s.spikes[b, i] * f.output_mask[b, i, e]
                count += f.output_mask[b, i, e]
            inst = zero
            if count > zero:
                inst = total / count
            alpha_r = f.params[b, 4]
            s.readout[b, e] = (one - alpha_r) * s.readout[b, e] + alpha_r * inst


@qd.kernel(fastcache=True)
def _latch_step_finite(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b in range(s.v.shape[0]):
        if active[b] != 0:
            valid = 1
            for i in range(s.v.shape[1]):
                if s.raw_finite[b, i] == 0:
                    valid = 0
                if (
                    not _is_finite(s.v[b, i])
                    or not _is_finite(s.thresh[b, i])
                    or not _is_finite(s.pre_trace[b, i])
                    or not _is_finite(s.post_trace[b, i])
                ):
                    valid = 0
            for r in range(s.in_trace.shape[1]):
                if not _is_finite(s.in_trace[b, r]):
                    valid = 0
            for e in range(s.readout.shape[1]):
                if not _is_finite(s.readout[b, e]):
                    valid = 0
            if valid == 0:
                s.finite[b] = 0


@qd.kernel(fastcache=True)
def _check_modulator(
    s: _State,
    modulator: qd.types.NDArray[None, 1],
    active: qd.types.NDArray[qd.i32, 1],
):
    for b in range(s.v.shape[0]):
        if active[b] != 0:
            if not _is_finite(modulator[b]):
                s.finite[b] = 0


@qd.kernel(fastcache=True)
def _apply_modulation(
    s: _State,
    f: _Fixed,
    modulator: qd.types.NDArray[None, 1],
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if active[b] != 0:
            s.raw_finite[b, i] = 1
            zero = _real_zero(real)
            if (
                s.finite[b] != 0
                and f.flags[b, 3] != 0
                and s.weights_frozen[b] == 0
                and s.plasticity_frozen[b] == 0
                and modulator[b] != zero
            ):
                scale = f.params[b, 8] * modulator[b]
                w_max = f.params[b, 11]
                if not _is_finite(scale):
                    s.raw_finite[b, i] = 0
                else:
                    for j in range(s.v.shape[1]):
                        if s.wmask[b, i, j] != 0 and f.signs[b, j] > 0:
                            w_new = s.wmat[b, i, j] + scale * s.elig[b, i, j]
                            if not _is_finite(w_new):
                                s.raw_finite[b, i] = 0
                            s.wmat[b, i, j] = _clip(w_new, zero, w_max)
                    if f.flags[b, 2] != 0:
                        for r in range(s.w_in.shape[2]):
                            if f.input_mask[b, i, r] != 0:
                                w_in_new = s.w_in[b, i, r] + scale * s.elig_in[b, i, r]
                                if not _is_finite(w_in_new):
                                    s.raw_finite[b, i] = 0
                                s.w_in[b, i, r] = _clip(w_in_new, zero, w_max)


@qd.kernel(fastcache=True)
def _latch_modulate_finite(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b in range(s.v.shape[0]):
        if active[b] != 0:
            valid = 1
            for i in range(s.v.shape[1]):
                if s.raw_finite[b, i] == 0:
                    valid = 0
            if valid == 0:
                s.finite[b] = 0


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
            s.refrac[b, i] = 0
            s.spikes[b, i] = zero
            s.prev_spikes[b, i] = zero
            s.thresh[b, i] = f.thresh0[b, i]
            s.pre_trace[b, i] = zero
            s.post_trace[b, i] = zero
            s.lesioned_nodes[b, i] = 0
            s.raw_finite[b, i] = 1
            for j in range(s.v.shape[1]):
                s.wmat[b, i, j] = f.wmat0[b, i, j]
                s.wmask[b, i, j] = f.wmask0[b, i, j]
                s.elig[b, i, j] = zero
            for r in range(s.w_in.shape[2]):
                s.w_in[b, i, r] = f.w_in0[b, i, r]
                s.elig_in[b, i, r] = zero
    for b in range(s.v.shape[0]):
        if active[b] != 0:
            zero = _real_zero(real)
            s.weights_frozen[b] = 0
            s.plasticity_frozen[b] = 0
            s.finite[b] = 1
            for r in range(s.in_trace.shape[1]):
                s.in_trace[b, r] = zero
            for e in range(s.readout.shape[1]):
                s.readout[b, e] = zero


@qd.kernel(fastcache=True)
def _freeze(s: _State, active: qd.types.NDArray[qd.i32, 1], all_plasticity: qd.i32):
    for b in range(s.weights_frozen.shape[0]):
        if active[b] != 0:
            s.weights_frozen[b] = 1
            if all_plasticity != 0:
                s.plasticity_frozen[b] = 1


@qd.kernel(fastcache=True)
def _lesion_nodes(
    s: _State,
    f: _Fixed,
    slot_mask: qd.types.NDArray[qd.i32, 1],
    node_mask: qd.types.NDArray[qd.i32, 2],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if slot_mask[b] != 0:
            zero = _real_zero(real)
            if node_mask[b, i] != 0:
                s.lesioned_nodes[b, i] = 1
                s.v[b, i] = f.params[b, 1]
                s.spikes[b, i] = zero
                s.prev_spikes[b, i] = zero
                s.refrac[b, i] = 0
                s.pre_trace[b, i] = zero
                s.post_trace[b, i] = zero
                for j in range(s.v.shape[1]):
                    s.elig[b, i, j] = zero
                for r in range(s.w_in.shape[2]):
                    s.elig_in[b, i, r] = zero
            else:
                for j in range(s.v.shape[1]):
                    if node_mask[b, j] != 0:
                        s.elig[b, i, j] = zero


@qd.kernel(fastcache=True)
def _lesion_weights(
    s: _State,
    slot_mask: qd.types.NDArray[qd.i32, 1],
    weight_mask: qd.types.NDArray[qd.i32, 3],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.v.shape[0], s.v.shape[1]):
        if slot_mask[b] != 0:
            zero = _real_zero(real)
            for j in range(s.v.shape[1]):
                if weight_mask[b, i, j] != 0:
                    s.wmask[b, i, j] = 0
                    s.wmat[b, i, j] = zero
                    s.elig[b, i, j] = zero


def memory_bytes(count: int, n_inputs: int, n_effectors: int) -> int:
    """Conservative managed-buffer byte estimate per trajectory for admission control."""
    n, r, e = int(count), int(n_inputs), int(n_effectors)
    return 96 * n * n + 80 * n * r + 24 * n * e + 256 * n + 256 * r + 64 * e + 4096


class ModelBatch:
    """Persistent device state for batched three-factor R-STDP spiking reservoirs."""

    supports_modulation: bool = True

    def __init__(self, initials: Sequence[InitialState], dtype="float64"):
        initials = tuple(initials)
        if not initials:
            raise ValueError("a model batch needs at least one initial state")
        for state in initials:
            if not isinstance(state, InitialState):
                raise TypeError("initials must contain RSTDP InitialState values")
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float64"), np.dtype("float32")):
            raise ValueError("dtype must be float64 or float32")
        validate_cast(initials, dtype)
        for index, state in enumerate(initials):
            cfg = state.config
            for name in ("dt", "tau_m", "tau_pre", "tau_post", "tau_elig", "w_max", "elig_clip"):
                if np.asarray(getattr(cfg, name), dtype=dtype) <= 0:
                    raise ValueError(
                        f"initial[{index}].config.{name} must remain positive after casting to "
                        f"{dtype.name}"
                    )
            if np.asarray(cfg.readout_tau, dtype=dtype) < 1:
                raise ValueError(
                    f"initial[{index}].config.readout_tau must remain >= 1 after casting to "
                    f"{dtype.name}"
                )

        shape = (
            initials[0].v0.size,
            initials[0].input_weights.shape[1],
            initials[0].output_mask.shape[1],
        )
        if any(
            (v.v0.size, v.input_weights.shape[1], v.output_mask.shape[1]) != shape for v in initials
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

        def zeros_node(integer=False):
            return upload(np.zeros((self.batch_size, self.count)), integer)

        params_rows = []
        flags_rows = []
        for state in initials:
            c = state.config
            row = [
                c.dt / c.tau_m,
                c.v_rest,
                c.v_reset,
                c.noise_std,
                1.0 / c.readout_tau,
                math.exp(-c.dt / c.tau_pre),
                math.exp(-c.dt / c.tau_post),
                math.exp(-c.dt / c.tau_elig),
                c.eta_rstdp,
                c.a_plus,
                c.a_minus,
                c.w_max,
                c.elig_clip,
                c.eta_ip,
                c.target_rate,
                c.thresh_min,
                c.thresh_max,
            ]
            cast_row = np.asarray(row, dtype=dtype)
            if not np.all(np.isfinite(cast_row)):
                raise ValueError(f"derived parameters overflow after casting to {dtype.name}")
            params_rows.append(row)
            flags_rows.append(
                [
                    c.refractory_ticks,
                    int(c.homeostasis_on),
                    int(c.plastic_inputs),
                    int(c.learn_on),
                ]
            )

        self._state = _State(
            v=stack("v0"),
            refrac=zeros_node(True),
            spikes=zeros_node(),
            prev_spikes=zeros_node(),
            readout=upload(np.zeros((self.batch_size, self.n_effectors))),
            thresh=stack("thresh0"),
            pre_trace=zeros_node(),
            post_trace=zeros_node(),
            in_trace=upload(np.zeros((self.batch_size, self.n_inputs))),
            wmat=stack("wmat"),
            wmask=stack("wmask", True),
            w_in=stack("input_weights"),
            elig=upload(np.zeros((self.batch_size, self.count, self.count))),
            elig_in=upload(np.zeros((self.batch_size, self.count, self.n_inputs))),
            lesioned_nodes=zeros_node(True),
            weights_frozen=upload(np.zeros(self.batch_size), True),
            plasticity_frozen=upload(np.zeros(self.batch_size), True),
            finite=upload(np.ones(self.batch_size), True),
            raw_finite=upload(np.ones((self.batch_size, self.count)), True),
        )
        self._fixed = _Fixed(
            wmat0=stack("wmat"),
            wmask0=stack("wmask", True),
            signs=stack("signs", True),
            w_in0=stack("input_weights"),
            input_mask=stack("input_mask", True),
            output_mask=stack("output_mask"),
            v0=stack("v0"),
            thresh0=stack("thresh0"),
            params=upload(params_rows),
            flags=upload(flags_rows, True),
        )

    @property
    def activity(self):
        return self._state.spikes

    @property
    def effectors(self):
        return self._state.readout

    @property
    def finite(self):
        return self._state.finite

    def _check_active(self, active, name="active"):
        if active.shape != (self.batch_size,) or active.dtype != qd.i32:
            raise ValueError(
                f"{name} must be a rank-one int32 Quadrants array matching batch width"
            )

    def _as_i32_mask(self, mask, expected_shape, name):
        if isinstance(mask, np.ndarray):
            host = np.asarray(mask)
            if host.shape == expected_shape[1:]:
                host = np.broadcast_to(host[None, ...], expected_shape)
            if host.shape != expected_shape:
                raise ValueError(f"{name} must have shape {expected_shape}")
            if not np.all(np.isin(host, (0, 1))):
                raise ValueError(f"{name} must be binary before integer conversion")
            arr = qd.ndarray(qd.i32, expected_shape)
            arr.from_numpy(np.ascontiguousarray(host, dtype=np.int32))
            return arr
        if getattr(mask, "dtype", None) != qd.i32:
            raise ValueError(f"{name} must have int32 dtype")
        if mask.shape == expected_shape:
            return mask
        if mask.shape == expected_shape[1:]:
            host = np.broadcast_to(mask.to_numpy()[None, ...], expected_shape)
            arr = qd.ndarray(qd.i32, expected_shape)
            arr.from_numpy(np.ascontiguousarray(host, dtype=np.int32))
            return arr
        raise ValueError(f"{name} must have shape {expected_shape}")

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
        _update_in_trace(self._state, self._fixed, inputs, active)
        _update_eligibility_and_homeostasis(
            self._state, self._fixed, inputs, active, self._precision
        )
        _update_spike_traces(self._state, self._fixed, active, self._precision)
        _readout(self._state, self._fixed, active, self._precision)
        _latch_step_finite(self._state, active)

    def modulate(self, modulator, active):
        self._check_active(active)
        if modulator.shape != (self.batch_size,):
            raise ValueError("modulator must have shape (batch_size,)")
        if modulator.dtype != self._real:
            raise ValueError("modulator must match the model dtype")
        _check_modulator(self._state, modulator, active)
        _apply_modulation(self._state, self._fixed, modulator, active, self._precision)
        _latch_modulate_finite(self._state, active)

    def reset(self, active):
        self._check_active(active)
        _reset(self._state, self._fixed, active, self._precision)

    def freeze_weights(self, active):
        self._check_active(active)
        _freeze(self._state, active, 0)

    def freeze_plasticity(self, active):
        self._check_active(active)
        _freeze(self._state, active, 1)

    def lesion_nodes(self, slot_mask, node_mask):
        slot_dev = self._as_i32_mask(slot_mask, (self.batch_size,), "slot_mask")
        node_dev = self._as_i32_mask(node_mask, (self.batch_size, self.count), "node_mask")
        _lesion_nodes(self._state, self._fixed, slot_dev, node_dev, self._precision)

    def lesion_weights(self, slot_mask, weight_mask):
        slot_dev = self._as_i32_mask(slot_mask, (self.batch_size,), "slot_mask")
        weight_dev = self._as_i32_mask(
            weight_mask, (self.batch_size, self.count, self.count), "weight_mask"
        )
        _lesion_weights(self._state, slot_dev, weight_dev, self._precision)

    def snapshot(self):
        """Return independent host arrays for diagnostics, outside the hot path."""
        return {
            item.name: np.array(getattr(self._state, item.name).to_numpy(), copy=True)
            for item in fields(_State)
        }
