"""Discrete-time leaky Echo State Network, with ordered destination-owned updates.

Runtime weights use ``[batch, destination, source]``. ESN is a purely unplastic
rate-based reference reservoir with exact spectral-radius scaling and bounded
``[0, 1]`` effector readouts.
"""

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import Literal

import numpy as np
import quadrants as qd

from ._validation import validate_cast


@dataclass(frozen=True)
class ESNConfig:
    spectral_radius: float = 0.95
    leak_rate: float = 0.3
    input_scale: float = 1.0
    bias_scale: float = 0.0
    connectivity: float = 0.1
    noise_std: float = 0.0
    port_mode: Literal["fixed_degree", "bernoulli"] = "fixed_degree"
    port_degree: int = 6
    port_prob: float = 0.1
    learn_on: bool = False

    def __post_init__(self):
        if not isinstance(self.learn_on, bool):
            raise TypeError("learn_on must be a bool")
        if self.learn_on:
            raise ValueError("ESN is an unplastic rate baseline; learn_on must be False")
        if (
            isinstance(self.port_degree, bool)
            or not isinstance(self.port_degree, (int, np.integer))
            or self.port_degree < 1
        ):
            raise ValueError("port_degree must be a positive integer")
        if self.port_mode not in ("fixed_degree", "bernoulli"):
            raise ValueError("port_mode must be 'fixed_degree' or 'bernoulli'")
        for name in (
            "spectral_radius",
            "leak_rate",
            "input_scale",
            "bias_scale",
            "connectivity",
            "noise_std",
            "port_prob",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
                raise TypeError(f"{name} must be a real number")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
        for name in ("spectral_radius", "input_scale", "bias_scale", "noise_std"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if not 0 < self.leak_rate <= 1:
            raise ValueError("leak_rate must lie in (0, 1]")
        if not 0 < self.connectivity <= 1:
            raise ValueError("connectivity must lie in (0, 1]")
        if not 0 <= self.port_prob <= 1:
            raise ValueError("port_prob must lie in [0, 1]")


@dataclass(frozen=True)
class InitialState:
    config: ESNConfig
    wmat: np.ndarray
    input_weights: np.ndarray
    output_mask: np.ndarray
    bias: np.ndarray
    x0: np.ndarray

    def __post_init__(self):
        if not isinstance(self.config, ESNConfig):
            raise TypeError("config must be an ESNConfig")
        for name in ("wmat", "input_weights", "output_mask", "bias", "x0"):
            value = np.array(getattr(self, name), dtype=np.float64, order="C", copy=True)
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} must be finite")
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        n = self.x0.size
        if self.x0.shape != (n,) or n < 1:
            raise ValueError("x0 must be a nonempty vector")
        if self.bias.shape != (n,):
            raise ValueError("bias must match node count")
        if self.wmat.shape != (n, n):
            raise ValueError("wmat must be a destination-by-source square matrix")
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
    config: ESNConfig, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
) -> InitialState:
    """Construct a seeded discrete-time leaky Echo State Network."""
    if not isinstance(config, ESNConfig):
        raise TypeError("config must be an ESNConfig")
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

    if config.connectivity < 1.0:
        conn_mask = rng.random((count, count)) < config.connectivity
    else:
        conn_mask = np.ones((count, count), dtype=bool)
    raw_weights = rng.standard_normal((count, count)) * conn_mask
    if config.spectral_radius == 0.0:
        wmat = np.zeros((count, count), dtype=np.float64)
    else:
        max_eig = float(np.max(np.abs(np.linalg.eigvals(raw_weights))))
        if max_eig > 0.0:
            wmat = raw_weights * (config.spectral_radius / max_eig)
        else:
            wmat = raw_weights

    if config.port_mode == "fixed_degree":
        in_mask = _fixed_degree_input_mask(count, n_inputs, config.port_degree, rng)
        output_mask = _fixed_degree_output_mask(count, n_effectors, config.port_degree, rng)
    else:
        in_mask = rng.random((count, n_inputs)) < config.port_prob
        output_mask = (rng.random((n_effectors, count)) < config.port_prob).astype(np.float64)

    input_weights = rng.uniform(-1.0, 1.0, size=(count, n_inputs)) * in_mask * config.input_scale
    bias = rng.uniform(-1.0, 1.0, size=count) * config.bias_scale
    x0 = np.zeros(count, dtype=np.float64)
    return InitialState(config, wmat, input_weights, output_mask, bias, x0)


# Live annotations are intentional: Quadrants inspects concrete bundle types.
@dataclass(frozen=True)
class _State:
    x: qd.types.NDArray[None, 2]
    prev_x: qd.types.NDArray[None, 2]
    wmat: qd.types.NDArray[None, 3]
    effectors: qd.types.NDArray[None, 2]
    finite: qd.types.NDArray[qd.i32, 1]
    raw_finite: qd.types.NDArray[qd.i32, 2]
    lesioned_nodes: qd.types.NDArray[qd.i32, 2]


@dataclass(frozen=True)
class _Fixed:
    wmat0: qd.types.NDArray[None, 3]
    input_weights: qd.types.NDArray[None, 3]
    output_mask: qd.types.NDArray[None, 3]
    bias: qd.types.NDArray[None, 2]
    x0: qd.types.NDArray[None, 2]
    params: qd.types.NDArray[None, 2]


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
def _real_half(precision: qd.template()):  # pyright: ignore[reportInvalidTypeForm]
    if qd.static(precision == 64):
        return qd.cast(0.5, qd.f64)
    else:
        return qd.cast(0.5, qd.f32)


@qd.func
def _is_finite(value):
    return not qd.math.isnan(value) and not qd.math.isinf(value)


@qd.kernel(fastcache=True)
def _save_previous(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b, i in qd.ndrange(s.x.shape[0], s.x.shape[1]):
        if active[b] != 0:
            s.prev_x[b, i] = s.x[b, i]


@qd.kernel(fastcache=True)
def _advance(
    s: _State,
    f: _Fixed,
    inputs: qd.types.NDArray[None, 2],
    noise: qd.types.NDArray[None, 2],
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.x.shape[0], s.x.shape[1]):
        if active[b] != 0:
            if s.lesioned_nodes[b, i] != 0:
                s.x[b, i] = _real_zero(real)
                s.raw_finite[b, i] = 1
            else:
                rec = _real_zero(real)
                for j in range(s.x.shape[1]):
                    rec += s.wmat[b, i, j] * s.prev_x[b, j]
                ext = _real_zero(real)
                for r in range(inputs.shape[1]):
                    ext += f.input_weights[b, i, r] * inputs[b, r]
                pre = rec + ext + f.bias[b, i] + f.params[b, 1] * noise[b, i]
                alpha = f.params[b, 0]
                value = (1 - alpha) * s.prev_x[b, i] + alpha * qd.math.tanh(pre)
                s.raw_finite[b, i] = qd.cast(_is_finite(pre) and _is_finite(value), qd.i32)
                s.x[b, i] = value


@qd.kernel(fastcache=True)
def _readout(
    s: _State,
    f: _Fixed,
    active: qd.types.NDArray[qd.i32, 1],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, m in qd.ndrange(s.effectors.shape[0], s.effectors.shape[1]):
        if active[b] != 0:
            total = _real_zero(real)
            denom = _real_zero(real)
            for i in range(s.x.shape[1]):
                total += f.output_mask[b, m, i] * s.x[b, i]
                denom += f.output_mask[b, m, i]
            value = _real_half(real)
            if denom > 0:
                value = _real_half(real) * (1 + total / denom)
            if _is_finite(value):
                value = qd.min(_real_one(real), qd.max(_real_zero(real), value))
            s.effectors[b, m] = value


@qd.kernel(fastcache=True)
def _finite(s: _State, active: qd.types.NDArray[qd.i32, 1]):
    for b in range(s.x.shape[0]):
        if active[b] != 0:
            valid = s.finite[b]
            for i in range(s.x.shape[1]):
                if s.raw_finite[b, i] == 0 or not _is_finite(s.x[b, i]):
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
    for b, i in qd.ndrange(s.x.shape[0], s.x.shape[1]):
        if active[b] != 0:
            s.x[b, i] = f.x0[b, i]
            s.prev_x[b, i] = _real_zero(real)
            s.raw_finite[b, i] = 1
            s.lesioned_nodes[b, i] = 0
            for j in range(s.x.shape[1]):
                s.wmat[b, i, j] = f.wmat0[b, i, j]
    for b in range(s.x.shape[0]):
        if active[b] != 0:
            s.finite[b] = 1
            for m in range(s.effectors.shape[1]):
                s.effectors[b, m] = _real_half(real)


@qd.kernel(fastcache=True)
def _lesion_nodes(
    s: _State,
    slot_mask: qd.types.NDArray[qd.i32, 1],
    node_mask: qd.types.NDArray[qd.i32, 2],
    real: qd.template(),  # pyright: ignore[reportInvalidTypeForm]
):
    for b, i in qd.ndrange(s.x.shape[0], s.x.shape[1]):
        if slot_mask[b] != 0 and node_mask[b, i] != 0:
            s.lesioned_nodes[b, i] = 1
            s.x[b, i] = _real_zero(real)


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


class ModelBatch:
    """Persistent device state for batched ESN reservoirs."""

    supports_modulation: bool = False

    def __init__(self, initials: Sequence[InitialState], dtype="float64"):
        initials = tuple(initials)
        if not initials:
            raise ValueError("a model batch needs at least one initial state")
        for state in initials:
            if not isinstance(state, InitialState):
                raise TypeError("initials must contain ESN InitialState values")
        dtype = np.dtype(dtype)
        if dtype not in (np.dtype("float64"), np.dtype("float32")):
            raise ValueError("dtype must be float64 or float32")
        validate_cast(initials, dtype)
        for state in initials:
            if np.asarray(state.config.leak_rate, dtype=dtype) <= 0:
                raise ValueError(f"leak_rate must remain positive after casting to {dtype.name}")
        shape = (
            initials[0].x0.size,
            initials[0].input_weights.shape[1],
            initials[0].output_mask.shape[0],
        )
        if any(
            (v.x0.size, v.input_weights.shape[1], v.output_mask.shape[0]) != shape for v in initials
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

        self._state = _State(
            x=stack("x0"),
            prev_x=upload(np.zeros((self.batch_size, self.count))),
            wmat=stack("wmat"),
            effectors=upload(np.full((self.batch_size, self.n_effectors), 0.5)),
            finite=upload(np.ones(self.batch_size), True),
            raw_finite=upload(np.ones((self.batch_size, self.count)), True),
            lesioned_nodes=upload(np.zeros((self.batch_size, self.count)), True),
        )
        self._fixed = _Fixed(
            wmat0=stack("wmat"),
            input_weights=stack("input_weights"),
            output_mask=stack("output_mask"),
            bias=stack("bias"),
            x0=stack("x0"),
            params=upload([[v.config.leak_rate, v.config.noise_std] for v in initials]),
        )
        _readout(self._state, self._fixed, upload(np.ones(self.batch_size), True), self._precision)

    @property
    def activity(self):
        return self._state.x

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
        _advance(self._state, self._fixed, inputs, noise, active, self._precision)
        _readout(self._state, self._fixed, active, self._precision)
        _finite(self._state, active)

    def reset(self, active):
        self._check_active(active)
        _reset(self._state, self._fixed, active, self._precision)
        _readout(self._state, self._fixed, active, self._precision)

    def freeze_weights(self, active):
        self._check_active(active)

    def freeze_plasticity(self, active):
        self._check_active(active)

    def lesion_nodes(self, slot_mask, node_mask):
        self._check_active(slot_mask)
        if node_mask.shape != (self.batch_size, self.count) or node_mask.dtype != qd.i32:
            raise ValueError("node_mask must have [batch, node] int32 dimensions")
        _lesion_nodes(self._state, slot_mask, node_mask, self._precision)
        _readout(self._state, self._fixed, slot_mask, self._precision)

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
