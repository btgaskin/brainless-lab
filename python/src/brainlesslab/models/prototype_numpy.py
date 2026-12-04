"""Unqualified CPU/NumPy prototype adapter for exploring custom local node rules.

External researchers can test new neuron equations and local plasticity rules in
pure Python/NumPy against BrainlessLab's deterministic task suite, calibration
layer and statistical summaries before porting them to Quadrants kernels.

Prototype executions are strictly restricted to CPU and are permanently tagged
as ``prototype_unqualified = True`` in result metadata so they can never be
mistaken for qualified compiled Quadrants runs.
"""

from __future__ import annotations

import copy
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from types import MappingProxyType
from typing import Any, Protocol, cast, runtime_checkable

import numpy as np

from ..analysis import DECODABLE_TASKS, POINTS, ProbeEvent, ProbeTrial
from ..backend import admit_batch, initialise
from ..calibration import (
    CalibrationRecord,
    adjusted_interval,
    analytic_calibration,
    null_adjusted,
)
from ..evaluation import _interval, _rng, _source_hashes, calibration_signature
from ..plans import ResolvedPlan, ResolvedTarget, digest
from ..random import SCHEME, NoiseTape, seed_for
from ..results import EvaluationResult, TargetSummary, TrialResult
from ..specs import (
    EvaluationSpec,
    EvaluationTarget,
    ExecutionSpec,
    Intervention,
    NumericalPolicy,
    Plan,
    TaskSpec,
    plain,
)

PROTOTYPE_WARNING = (
    "Unqualified CPU/NumPy prototype execution; port to Quadrants for compiled qualification."
)

_ALLOWED_EVIDENCE = ("planned", "exploratory", "tuned", "frozen", "retired")
_FORBIDDEN_EVIDENCE = ("confirmed", "promoted")
_REPLAY_DISPLAY_KEYS = (
    "theta",
    "phi",
    "direction",
    "ball_x",
    "ball_y",
    "paddle_y",
    "vx",
    "vy",
    "width",
    "height",
    "paddle_x",
    "paddle_h",
    "paddle_min_y",
    "paddle_max_y",
    "ball_r",
    "x",
    "x_dot",
    "theta_dot",
    "max_x",
    "pole_length",
    "done",
    "round",
)


@runtime_checkable
class PrototypeNodeProtocol(Protocol):
    """Structural protocol accepted by :class:`PrototypeModelBatch` and :func:`simulate_prototype`.

    Required attributes and methods:
    - ``name: str`` — non-empty stable adapter identifier.
    - ``construct(count, n_inputs, n_effectors, rng) -> state``
    - ``step(state, inputs, noise) -> (new_state, activity, effectors)``

    Optional attributes (default ``False`` when omitted):
    - ``needs_noise: bool``
    - ``supports_modulation: bool``

    Optional hooks:
    - ``clone_state(state) -> state`` (defaults to :func:`copy.deepcopy`)
    - ``modulate(state, modulator: float) -> state``
    - ``freeze_weights(state) -> state``
    - ``freeze_plasticity(state) -> state``
    - ``lesion_nodes(state, node_mask: np.ndarray) -> state``
    - ``lesion_weights(state, weight_mask: np.ndarray) -> state``
    - ``snapshot(state) -> dict[str, np.ndarray]``
    """

    name: str

    def construct(
        self, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
    ) -> Any: ...

    def step(
        self, state: Any, inputs: np.ndarray, noise: np.ndarray
    ) -> tuple[Any, np.ndarray, np.ndarray]: ...


class PrototypeNode:
    """Base interface for pure Python/NumPy prototype node adapters.

    Subclasses must set a non-empty ``name`` and implement :meth:`construct`
    and :meth:`step`. Optional hooks (``modulate``, ``freeze_weights``,
    ``freeze_plasticity``, ``lesion_nodes``, ``lesion_weights``, ``snapshot``)
    may be defined when the prototype mechanism supports them.
    """

    name: str = ""
    needs_noise: bool = False
    supports_modulation: bool = False

    def construct(
        self, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
    ) -> Any:
        raise NotImplementedError("PrototypeNode subclasses must implement construct()")

    def step(
        self, state: Any, inputs: np.ndarray, noise: np.ndarray
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        raise NotImplementedError("PrototypeNode subclasses must implement step()")

    def clone_state(self, state: Any) -> Any:
        return copy.deepcopy(state)


@dataclass(frozen=True)
class PrototypeConfig:
    """Metadata-only configuration bundle for an unqualified prototype node."""

    adapter_name: str
    needs_noise: bool = False
    supports_modulation: bool = False
    unqualified: bool = True


@dataclass(frozen=True)
class PrototypeNodeSpec:
    """Unqualified node descriptor that cannot be confused with compiled specs."""

    kind: str
    adapter_name: str
    unqualified: bool = True


@dataclass(frozen=True)
class PrototypeCompositionSpec:
    """Composition descriptor for a prototype simulation."""

    node: PrototypeNodeSpec
    task: TaskSpec
    count: int
    input_gain: float = 1.0


@dataclass(frozen=True)
class PrototypeTarget:
    """Target descriptor mirroring :class:`EvaluationTarget` for prototype runs."""

    id: str
    composition: PrototypeCompositionSpec
    label: str = ""
    pairing_key: str = "paired-worlds"
    construction_key: str = "paired-construction"
    mechanism_key: str = "paired-mechanism"
    controller: str = "reservoir"
    interventions: tuple[Intervention, ...] = ()


@dataclass(frozen=True)
class PrototypePlan:
    """Non-portable in-memory plan bundle for an unqualified prototype run."""

    id: str
    targets: tuple[PrototypeTarget, ...]
    evaluation: EvaluationSpec = field(default_factory=EvaluationSpec)
    numerics: NumericalPolicy = field(default_factory=NumericalPolicy)
    operation: str = "profile"
    question: str = ""
    version: str = "1"
    evidence: str = "exploratory"
    diagnostic: bool = False
    prototype_unqualified: bool = True


@dataclass(frozen=True)
class _PrototypeJob:
    index: int
    target: ResolvedTarget
    block: int
    trial: int
    world_seed: int
    construction_seed: int
    mechanism_seed: int
    wiring_id: str


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _validate_adapter(adapter: object) -> tuple[str, bool, bool]:
    name = getattr(adapter, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise ValueError("prototype adapter requires a non-empty string 'name'")
    if not callable(getattr(adapter, "construct", None)):
        raise TypeError("prototype adapter must implement callable construct()")
    if not callable(getattr(adapter, "step", None)):
        raise TypeError("prototype adapter must implement callable step()")
    needs_noise = getattr(adapter, "needs_noise", False)
    if not isinstance(needs_noise, bool):
        raise TypeError("prototype adapter 'needs_noise' must be a bool")
    supports_modulation = getattr(adapter, "supports_modulation", False)
    if not isinstance(supports_modulation, bool):
        raise TypeError("prototype adapter 'supports_modulation' must be a bool")
    if supports_modulation and not callable(getattr(adapter, "modulate", None)):
        raise ValueError(
            f"prototype adapter {name!r} sets supports_modulation=True without a modulate() hook"
        )
    return name, needs_noise, supports_modulation


def _assert_cpu_runtime() -> None:
    import quadrants as qd

    try:
        arch = qd.lang.impl.current_cfg().arch
    except qd.lang.exception.QuadrantsRuntimeError:
        return
    arch_name = str(arch).lower()
    if any(token in arch_name for token in ("metal", "cuda", "vulkan", "amdgpu", "dx11", "opengl")):
        raise ValueError(
            f"prototype NumPy adapters run on CPU only; active Quadrants arch is {arch}"
        )


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "to_numpy") and callable(value.to_numpy):
        return np.asarray(value.to_numpy())
    return np.asarray(value)


class PrototypeModelBatch:
    """Host-NumPy ``ModelBatch`` bridge backed by Quadrants CPU transfer buffers.

    Implements the full ``ModelBatch`` surface (``.activity``, ``.effectors``,
    ``.finite``, ``.supports_modulation``, ``.step``, ``.modulate``, ``.reset``,
    ``.freeze_weights``, ``.freeze_plasticity``, ``.lesion_nodes``,
    ``.lesion_weights``, ``.snapshot``) while enforcing strict finiteness and
    ``[0, 1]`` effector bounds with permanent per-slot latching until reset.
    """

    def __init__(
        self,
        adapter: PrototypeNodeProtocol,
        initials: Sequence[Any],
        *,
        count: int,
        n_inputs: int,
        n_effectors: int,
        dtype: str | np.dtype[Any] = "float64",
    ) -> None:
        name, needs_noise, supports_modulation = _validate_adapter(adapter)
        _assert_cpu_runtime()
        items = tuple(initials)
        if not items:
            raise ValueError("a prototype model batch needs at least one initial state")
        self.count = _positive_int(count, "count")
        self.n_inputs = _positive_int(n_inputs, "n_inputs")
        self.n_effectors = _positive_int(n_effectors, "n_effectors")
        np_dtype = np.dtype(dtype)
        if np_dtype not in (np.dtype("float64"), np.dtype("float32")):
            raise ValueError("dtype must be float64 or float32")

        import quadrants as qd

        self._adapter = adapter
        self.adapter_name = name
        self.needs_noise = needs_noise
        self.supports_modulation = supports_modulation
        self.batch_size = len(items)
        self.dtype = np_dtype
        self._qd = qd
        self._real = qd.f64 if np_dtype == np.dtype("float64") else qd.f32
        clone_hook = getattr(adapter, "clone_state", None)
        self._clone_fn: Callable[[Any], Any] = (
            cast("Callable[[Any], Any]", clone_hook) if callable(clone_hook) else copy.deepcopy
        )

        # Own both immutable-intent reset backups and live working states.
        self._initials: list[Any] = [self._clone_fn(state) for state in items]
        self._states: list[Any] = [self._clone_fn(state) for state in self._initials]
        self._failure_reasons: list[str | None] = [None] * self.batch_size

        self._activity_host = np.zeros((self.batch_size, self.count), dtype=np_dtype)
        self._effectors_host = np.zeros((self.batch_size, self.n_effectors), dtype=np_dtype)
        self._finite_host = np.ones(self.batch_size, dtype=np.int32)

        self._activity = qd.ndarray(self._real, self._activity_host.shape)
        self._effectors = qd.ndarray(self._real, self._effectors_host.shape)
        self._finite = qd.ndarray(qd.i32, self._finite_host.shape)
        self._sync_buffers()

    def _sync_buffers(self) -> None:
        self._activity.from_numpy(np.ascontiguousarray(self._activity_host, dtype=self.dtype))
        self._effectors.from_numpy(np.ascontiguousarray(self._effectors_host, dtype=self.dtype))
        self._finite.from_numpy(np.ascontiguousarray(self._finite_host, dtype=np.int32))

    @property
    def activity(self) -> Any:
        return self._activity

    @property
    def effectors(self) -> Any:
        return self._effectors

    @property
    def finite(self) -> Any:
        return self._finite

    def failure_reason(self, slot: int) -> str | None:
        return self._failure_reasons[slot]

    def _check_active(self, active: Any) -> np.ndarray:
        if active.shape != (self.batch_size,) or active.dtype != self._qd.i32:
            raise ValueError("active must be a rank-one int32 Quadrants array matching batch width")
        return np.asarray(active.to_numpy(), dtype=np.int32)

    def _latch_failure(self, slot: int, reason: str) -> None:
        self._finite_host[slot] = 0
        if self._failure_reasons[slot] is None:
            self._failure_reasons[slot] = reason

    def step(self, inputs: Any, noise: Any, active: Any) -> None:
        active_host = self._check_active(active)
        if inputs.shape != (self.batch_size, self.n_inputs) or noise.shape != (
            self.batch_size,
            self.count,
        ):
            raise ValueError("input or noise shape does not match model batch")
        if inputs.dtype != self._real or noise.dtype != self._real:
            raise ValueError("inputs and noise must match the model dtype")

        inputs_host = np.asarray(inputs.to_numpy(), dtype=self.dtype)
        noise_host = np.asarray(noise.to_numpy(), dtype=self.dtype)

        for slot in range(self.batch_size):
            if active_host[slot] == 0 or self._finite_host[slot] == 0:
                continue
            slot_inputs = np.array(inputs_host[slot], dtype=self.dtype, copy=True)
            slot_noise = np.array(noise_host[slot], dtype=self.dtype, copy=True)
            if not np.all(np.isfinite(slot_inputs)):
                self._latch_failure(slot, "non-finite prototype inputs")
                continue
            if self.needs_noise and not np.all(np.isfinite(slot_noise)):
                self._latch_failure(slot, "non-finite prototype noise")
                continue

            step_output = self._adapter.step(self._states[slot], slot_inputs, slot_noise)
            if not isinstance(step_output, tuple) or len(step_output) != 3:
                raise ValueError(
                    "prototype step() must return a 3-tuple (new_state, activity, effectors)"
                )
            new_state, raw_act, raw_eff = step_output
            act_f64 = np.asarray(raw_act, dtype=np.float64)
            eff_f64 = np.asarray(raw_eff, dtype=np.float64)
            if act_f64.shape != (self.count,):
                raise ValueError(
                    f"prototype activity must have shape ({self.count},); got {act_f64.shape}"
                )
            if eff_f64.shape != (self.n_effectors,):
                raise ValueError(
                    f"prototype effectors must have shape ({self.n_effectors},); "
                    f"got {eff_f64.shape}"
                )

            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                act_cast = np.asarray(act_f64, dtype=self.dtype)
                eff_cast = np.asarray(eff_f64, dtype=self.dtype)

            if not (np.all(np.isfinite(act_f64)) and np.all(np.isfinite(act_cast))):
                self._latch_failure(slot, "non-finite prototype activity")
                continue
            if not (np.all(np.isfinite(eff_f64)) and np.all(np.isfinite(eff_cast))):
                self._latch_failure(slot, "non-finite prototype effectors")
                continue
            if not (
                np.all((eff_f64 >= 0.0) & (eff_f64 <= 1.0))
                and np.all((eff_cast >= 0.0) & (eff_cast <= 1.0))
            ):
                self._latch_failure(slot, "prototype effectors outside [0, 1]")
                continue

            self._states[slot] = new_state
            self._activity_host[slot] = act_cast
            self._effectors_host[slot] = eff_cast

        self._sync_buffers()

    def modulate(self, modulator: Any, active: Any) -> None:
        active_host = self._check_active(active)
        if modulator.shape != (self.batch_size,):
            raise ValueError("modulator must match batch width")
        if hasattr(modulator, "dtype") and modulator.dtype != self._real:
            raise ValueError("modulator must match the model dtype")
        if not self.supports_modulation:
            return
        hook = getattr(self._adapter, "modulate", None)
        if not callable(hook):
            raise NotImplementedError(
                f"prototype adapter {self.adapter_name!r} does not implement modulate()"
            )
        mod_host = _to_numpy(modulator)
        for slot in range(self.batch_size):
            if active_host[slot] == 0 or self._finite_host[slot] == 0:
                continue
            value = float(mod_host[slot])
            if not math.isfinite(value):
                self._latch_failure(slot, "non-finite prototype modulator")
                continue
            updated = hook(self._states[slot], value)
            if updated is not None:
                self._states[slot] = updated
        self._finite.from_numpy(np.ascontiguousarray(self._finite_host, dtype=np.int32))

    def reset(self, active: Any) -> None:
        active_host = self._check_active(active)
        for slot in range(self.batch_size):
            if active_host[slot] != 0:
                self._states[slot] = self._clone_fn(self._initials[slot])
                self._activity_host[slot].fill(0)
                self._effectors_host[slot].fill(0)
                self._finite_host[slot] = 1
                self._failure_reasons[slot] = None
        self._sync_buffers()

    def _apply_hook(self, hook_name: str, active: Any) -> None:
        active_host = self._check_active(active)
        hook = getattr(self._adapter, hook_name, None)
        if not callable(hook):
            raise NotImplementedError(
                f"prototype adapter {self.adapter_name!r} does not implement {hook_name}()"
            )
        for slot in range(self.batch_size):
            if active_host[slot] != 0 and self._finite_host[slot] != 0:
                updated = hook(self._states[slot])
                if updated is not None:
                    self._states[slot] = updated

    def freeze_weights(self, active: Any) -> None:
        self._apply_hook("freeze_weights", active)

    def freeze_plasticity(self, active: Any) -> None:
        self._apply_hook("freeze_plasticity", active)

    def lesion_nodes(self, active: Any, node_mask: Any) -> None:
        active_host = self._check_active(active)
        hook = getattr(self._adapter, "lesion_nodes", None)
        if not callable(hook):
            raise NotImplementedError(
                f"prototype adapter {self.adapter_name!r} does not implement lesion_nodes()"
            )
        mask_arr = _to_numpy(node_mask)
        if mask_arr.shape == (self.count,):
            per_slot = False
        elif mask_arr.shape == (self.batch_size, self.count):
            per_slot = True
        else:
            raise ValueError(
                f"node_mask must have shape ({self.count},) or "
                f"({self.batch_size}, {self.count}); got {mask_arr.shape}"
            )
        for slot in range(self.batch_size):
            if active_host[slot] != 0 and self._finite_host[slot] != 0:
                slot_mask = np.array(mask_arr[slot] if per_slot else mask_arr, copy=True)
                updated = hook(self._states[slot], slot_mask)
                if updated is not None:
                    self._states[slot] = updated

    def lesion_weights(self, active: Any, weight_mask: Any) -> None:
        active_host = self._check_active(active)
        hook = getattr(self._adapter, "lesion_weights", None)
        if not callable(hook):
            raise NotImplementedError(
                f"prototype adapter {self.adapter_name!r} does not implement lesion_weights()"
            )
        mask_arr = _to_numpy(weight_mask)
        if mask_arr.shape == (self.count, self.count):
            per_slot = False
        elif mask_arr.shape == (self.batch_size, self.count, self.count):
            per_slot = True
        else:
            raise ValueError(
                f"weight_mask must have shape ({self.count}, {self.count}) or "
                f"({self.batch_size}, {self.count}, {self.count}); got {mask_arr.shape}"
            )
        for slot in range(self.batch_size):
            if active_host[slot] != 0 and self._finite_host[slot] != 0:
                slot_mask = np.array(mask_arr[slot] if per_slot else mask_arr, copy=True)
                updated = hook(self._states[slot], slot_mask)
                if updated is not None:
                    self._states[slot] = updated

    def snapshot(self) -> dict[str, np.ndarray]:
        """Return independent host NumPy copies for diagnostics outside the hot path."""
        result: dict[str, np.ndarray] = {
            "activity": self._activity_host.copy(),
            "effectors": self._effectors_host.copy(),
            "finite": self._finite_host.copy(),
        }
        hook = getattr(self._adapter, "snapshot", None)
        if callable(hook):
            raw_maps = [hook(state) for state in self._states]
            if any(not isinstance(item, Mapping) for item in raw_maps):
                raise TypeError("prototype snapshot() must return a mapping of numpy arrays")
            slot_maps = cast("list[Mapping[str, Any]]", raw_maps)
            keys = set(slot_maps[0].keys())
            if any(set(item.keys()) != keys for item in slot_maps[1:]):
                raise ValueError("prototype snapshot() keys must match across all batch slots")
            for key in sorted(keys):
                if key in result:
                    continue
                result[str(key)] = np.stack(
                    [np.array(item[key], copy=True) for item in slot_maps], axis=0
                )
        return result


def _normalise_calibrations(
    calibration: CalibrationRecord | Sequence[CalibrationRecord] | None,
) -> tuple[CalibrationRecord, ...]:
    if calibration is None:
        return ()
    if isinstance(calibration, CalibrationRecord):
        return (calibration,)
    records = tuple(calibration)
    if any(not isinstance(record, CalibrationRecord) for record in records):
        raise TypeError("calibration must be a CalibrationRecord or sequence of CalibrationRecords")
    return records


def _prototype_trajectory_bytes(
    task_kind: str,
    count: int,
    n_inputs: int,
    horizon: int,
    needs_noise: bool,
    execution: ExecutionSpec,
) -> int:
    model = 64 * (count * count + count * n_inputs + 12 * count)
    world = (horizon + 1) * (
        64
        if task_kind == "pong"
        else n_inputs * 24
        if task_kind in (*DECODABLE_TASKS, "reversal_adaptation")
        else 0
    )
    noise = 24 * execution.noise_tile_frames * count if needs_noise else 0
    return model + world + noise + n_inputs * 128 + 64 * 1024


def _recording_admission(
    task_kind: str,
    count: int,
    n_inputs: int,
    horizon: int,
    total_jobs: int,
    execution: ExecutionSpec,
) -> int:
    required = 0
    if execution.recording == "probe_events":
        if task_kind not in DECODABLE_TASKS:
            raise ValueError("probe_events requires a reservoir and a single binary probe episode")
        required = total_jobs * 3 * (count * 16 + 1024)
    elif execution.recording == "replay":
        required = total_jobs * horizon * (count * 32 + n_inputs * 32 + 4096)
    if required > execution.recording_budget_bytes:
        raise MemoryError(
            f"recording needs an estimated {required} bytes; recording budget is "
            f"{execution.recording_budget_bytes}; reduce trials or recording"
        )
    return required


def _run_prototype_batch(
    adapter: PrototypeNodeProtocol,
    jobs: Sequence[_PrototypeJob],
    plan: PrototypePlan,
    execution: ExecutionSpec,
    calibration: CalibrationRecord | None,
) -> tuple[
    list[tuple[int, TrialResult]],
    list[ProbeEvent],
    list[ProbeTrial],
    dict[str, tuple[Mapping[str, object], ...]],
]:
    import quadrants as qd

    from .. import _kernels as kernels
    from ..tasks import TaskBatch, prepare

    first = jobs[0].target
    comp = cast("PrototypeCompositionSpec", first.target.composition)
    evaluation = plan.evaluation
    dtype = np.dtype(plan.numerics.dtype)
    real = qd.f64 if dtype == np.dtype("float64") else qd.f32
    b, n, ports = len(jobs), comp.count, first.n_inputs
    frames = first.neural_frames
    tile_ticks = execution.noise_tile_frames // frames

    def upload(value: Any, integer: bool = False) -> Any:
        host = np.asarray(value, dtype=np.int32 if integer else dtype)
        device = qd.ndarray(qd.i32 if integer else real, host.shape)
        device.from_numpy(host)
        return device

    worlds = [prepare(comp.task, _rng(job.world_seed), horizon=job.target.horizon) for job in jobs]
    task_batch = TaskBatch(worlds, dtype=dtype.name, warmup=evaluation.warmup)

    constructed: dict[str, Any] = {}
    initials: list[Any] = []
    for job in jobs:
        if job.wiring_id not in constructed:
            constructed[job.wiring_id] = adapter.construct(
                n, ports, first.n_effectors, _rng(job.construction_seed)
            )
        initials.append(constructed[job.wiring_id])
    model = PrototypeModelBatch(
        adapter,
        initials,
        count=n,
        n_inputs=ports,
        n_effectors=first.n_effectors,
        dtype=dtype.name,
    )
    del initials, constructed

    finite = model.finite
    active, cursors = upload(np.ones(b), True), upload(np.zeros(b), True)
    horizons = upload([job.target.horizon for job in jobs], True)
    scratch = upload(np.zeros((b, ports)))
    gains = upload([comp.input_gain for _ in jobs])
    blind, shuffle = upload(np.zeros(b), True), upload(np.zeros(b), True)

    permutations = []
    shuffle_seeds: dict[int, int] = {}
    for job in jobs:
        if any(i.verb == "shuffle_input" for i in job.target.target.interventions):
            seed = seed_for(
                evaluation.root_seed,
                evaluation.seed_partition,
                "input-shuffle",
                job.target.target.mechanism_key,
                comp.node.kind,
                job.block,
                job.trial,
            )
            shuffle_seeds[job.index] = seed
            permutations.append(_rng(seed).permutation(ports))
        else:
            permutations.append(np.arange(ports))
    permutation = upload(permutations, True)

    noise = upload(np.zeros((b, n)))
    noise_tile = (
        upload(np.zeros((execution.noise_tile_frames, b, n))) if model.needs_noise else None
    )
    tapes = (
        [NoiseTape(_rng(job.mechanism_seed), n, execution.noise_tile_frames) for job in jobs]
        if noise_tile is not None
        else []
    )

    schedule = features = counts = None
    if execution.recording == "probe_events":
        schedule = upload(
            [[w.cue_ends[0], w.response_start[0], w.response_end[0]] for w in worlds], True
        )
        features = upload(np.zeros((b, 3, n)))
        counts = upload(np.zeros((b, 3)), True)

    intervention_masks: dict[tuple[int, str], np.ndarray] = {}
    for slot, job in enumerate(jobs):
        for intervention in job.target.target.interventions:
            key = (intervention.tick, intervention.verb)
            intervention_masks.setdefault(key, np.zeros(b, np.int32))[slot] = 1
    selected_masks = {key: upload(value, True) for key, value in intervention_masks.items()}
    mask = upload(np.zeros(b), True)
    replay: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    old_cursors = np.zeros(b, np.int32)
    maximum = max(job.target.horizon for job in jobs)

    for start in range(0, maximum, tile_ticks):
        ticks = min(tile_ticks, maximum - start)
        if noise_tile is not None:
            host = np.zeros(noise_tile.shape, dtype=dtype)
            host[: ticks * frames] = np.stack([t.preview(ticks * frames) for t in tapes], axis=1)
            noise_tile.from_numpy(host)
        for offset in range(ticks):
            effectors = None
            kernels.update_active(
                task_batch.done, finite, task_batch.finite, task_batch.ticks, horizons, active
            )
            for (tick, verb), selected in selected_masks.items():
                if tick == start + offset + 1:
                    kernels.selected_active(selected, active, mask)
                    if verb == "blind_input":
                        kernels.enable_flags(blind, mask)
                    elif verb == "shuffle_input":
                        kernels.enable_flags(shuffle, mask)
                    else:
                        getattr(model, verb)(mask)
            for frame in range(1, frames + 1):
                kernels.update_active(
                    task_batch.done, finite, task_batch.finite, task_batch.ticks, horizons, active
                )
                task_batch.encode(frame, active)
                kernels.filter_finite(active, finite, task_batch.finite)
                kernels.transform_inputs(
                    task_batch.inputs, permutation, scratch, gains, blind, shuffle
                )
                if noise_tile is not None:
                    kernels.noise_frame(
                        noise_tile, noise, active, cursors, offset * frames + frame - 1
                    )
                else:
                    kernels.count_frame(active, cursors)
                model.step(scratch, noise, active)
                effectors = model.effectors
                kernels.filter_finite(active, finite, task_batch.finite)
                task_batch.accumulate(effectors, frame, active)
                kernels.filter_finite(active, finite, task_batch.finite)
            if effectors is None:
                raise RuntimeError("task requires at least one neural frame")
            task_batch.advance(effectors, active)
            kernels.filter_finite(active, finite, task_batch.finite)
            if model.supports_modulation and hasattr(task_batch, "modulator"):
                model.modulate(task_batch.modulator, active)
                kernels.filter_finite(active, finite, task_batch.finite)
            if features is not None:
                assert schedule is not None and counts is not None
                kernels.capture_events(
                    model.activity, task_batch.ticks, active, schedule, features, counts
                )
            if execution.recording == "replay":
                snapshot = task_batch.snapshot()
                advanced = active.to_numpy()
                activity = model.activity.to_numpy()
                emitted, observations = effectors.to_numpy(), task_batch.inputs.to_numpy()
                for slot, job in enumerate(jobs):
                    if advanced[slot]:
                        replay[f"{job.target.target.id}/{job.block}/{job.trial}"].append(
                            {
                                "tick": int(snapshot["ticks"][slot]),
                                "activity": activity[slot].tolist(),
                                "effectors": emitted[slot].tolist(),
                                "inputs": observations[slot].tolist(),
                                "world": {
                                    key: snapshot[key][slot].item()
                                    for key in _REPLAY_DISPLAY_KEYS
                                    if key in snapshot
                                },
                            }
                        )
        current_cursors = cursors.to_numpy()
        for slot, tape in enumerate(tapes):
            tape.consume(int(current_cursors[slot] - old_cursors[slot]))
        old_cursors = current_cursors
        kernels.update_active(
            task_batch.done, finite, task_batch.finite, task_batch.ticks, horizons, active
        )
        if not np.any(active.to_numpy()):
            break

    snapshot, model_finite = task_batch.snapshot(), finite.to_numpy()
    feature_values = features.to_numpy() if features is not None else None
    feature_counts = counts.to_numpy() if counts is not None else None
    results: list[tuple[int, TrialResult]] = []
    events: list[ProbeEvent] = []
    probe_trials: list[ProbeTrial] = []

    for slot, job in enumerate(jobs):
        r, target = job.target, job.target.target
        ticks = int(snapshot["ticks"][slot])
        failed = model_finite[slot] == 0 or snapshot["finite"][slot] == 0
        finished = bool(snapshot["done"][slot]) or ticks >= r.horizon
        status = "failed" if failed else "completed" if finished else "incomplete"
        value = float(snapshot["outcome"][slot])
        raw = value if status == "completed" and np.isfinite(value) else None
        if status == "completed" and raw is None:
            status = "incomplete"
        seeds = {
            "world": f"{job.world_seed:064x}",
            "construction": f"{job.construction_seed:064x}",
        }
        if tapes:
            seeds["drive"] = f"{job.mechanism_seed:064x}"
        if job.index in shuffle_seeds:
            seeds["input_shuffle"] = f"{shuffle_seeds[job.index]:064x}"
        outcome = null_adjusted(
            raw,
            calibration,
            key=r.outcome_key,
            scoring_window=max(0, ticks - evaluation.warmup),
        )
        error = (model.failure_reason(slot) or "non-finite trajectory") if failed else None
        results.append(
            (
                job.index,
                TrialResult(
                    target.id,
                    comp.task.kind,
                    job.block,
                    job.trial,
                    outcome,
                    status,
                    ticks,
                    int(old_cursors[slot]),
                    seeds["world"],
                    job.wiring_id,
                    seeds,
                    error,
                ),
            )
        )
        if feature_values is not None and status == "completed" and raw is not None:
            assert feature_counts is not None
            if not np.array_equal(feature_counts[slot], np.ones(3)):
                raise RuntimeError("probe event schedule did not emit exactly one event per point")
            ids = tuple(f"neuron/{i}" for i in range(n))
            w = worlds[slot]
            for point_index, point in enumerate(POINTS):
                events.append(
                    ProbeEvent(
                        target.id,
                        comp.task.kind,
                        job.block,
                        job.trial,
                        "reservoir",
                        ids,
                        point,
                        int((w.cue_ends[0], w.response_start[0], w.response_end[0])[point_index]),
                        1,
                        int(w.labels[0]),
                        feature_values[slot, point_index],
                    )
                )
            probe_trials.append(
                ProbeTrial(
                    target.id,
                    comp.task.kind,
                    job.block,
                    job.trial,
                    raw,
                    job.wiring_id,
                    seeds["world"],
                    digest({"node": comp.node, "config": r.model_config}),
                    digest({"task": comp.task, "ports": ports, "gain": comp.input_gain}),
                    evaluation.construction_scope,
                )
            )
    return results, events, probe_trials, {k: tuple(v) for k, v in replay.items()}


def simulate_prototype(
    adapter: PrototypeNodeProtocol,
    task: TaskSpec | str,
    *,
    count: int = 64,
    input_gain: float = 1.0,
    evaluation: EvaluationSpec | None = None,
    numerics: NumericalPolicy | None = None,
    execution: ExecutionSpec | None = None,
    calibration: CalibrationRecord | Sequence[CalibrationRecord] | None = None,
    interventions: Sequence[Intervention] = (),
    diagnostic: bool = False,
    evidence: str = "exploratory",
) -> EvaluationResult:
    """Simulate a pure Python/NumPy prototype node on a BrainlessLab task.

    Uses the same Philox seed partitioning, ``TaskBatch`` world preparation,
    warm-up/horizon contract, full-reset semantics, block aggregation and
    calibration handling as :func:`brainlesslab.evaluation.simulate`, while
    strictly enforcing CPU-only execution and marking provenance metadata with
    ``prototype_unqualified = True``.
    """
    started = perf_counter()
    adapter_name, needs_noise, supports_modulation = _validate_adapter(adapter)
    execution = execution or ExecutionSpec()
    if execution.backend != "cpu":
        raise ValueError(
            f"prototype NumPy adapters run on CPU only; got execution.backend={execution.backend!r}"
        )
    if evidence in _FORBIDDEN_EVIDENCE:
        raise ValueError("prototype adapters cannot confer confirmed or promoted evidence")
    if evidence not in _ALLOWED_EVIDENCE:
        raise ValueError(f"unknown evidence state {evidence!r}")

    task_spec = TaskSpec(task) if isinstance(task, str) else task
    if not isinstance(task_spec, TaskSpec):
        raise TypeError("task must be a TaskSpec or declared task name")
    node_count = _positive_int(count, "count")
    if (
        isinstance(input_gain, bool)
        or not isinstance(input_gain, (int, float))
        or not math.isfinite(input_gain)
        or input_gain < 0
    ):
        raise ValueError("input_gain must be finite and non-negative")
    gain = float(input_gain)

    evaluation = evaluation or EvaluationSpec()
    numerics = numerics or NumericalPolicy()
    calibrations = _normalise_calibrations(calibration)
    intervention_tuple = tuple(interventions)
    if len({(i.tick, i.verb) for i in intervention_tuple}) != len(intervention_tuple):
        raise ValueError("duplicate intervention")

    from ..tasks import definition
    from ..tasks import resolve as resolve_task

    info = definition(task_spec)
    task_options = resolve_task(task_spec)
    horizon = evaluation.horizon or info.default_horizon
    scored = horizon - evaluation.warmup
    if scored <= 0:
        raise ValueError("horizon must exceed warm-up")
    if not diagnostic and scored < info.minimum_scored_ticks:
        raise ValueError(f"{task_spec.kind} requires {info.minimum_scored_ticks} scored ticks")
    if task_spec.kind not in ("tracking", "pong") and evaluation.warmup:
        raise ValueError("episode tasks require warmup=0")
    if info.is_probe and horizon < info.default_horizon:
        raise ValueError("probe horizon must contain the entire episode or session")
    if info.neural_frames > execution.noise_tile_frames:
        raise ValueError("noise_tile_frames must hold at least one complete neural cycle")

    for intervention in intervention_tuple:
        if intervention.tick > horizon:
            raise ValueError("intervention is beyond the trial horizon")
        if intervention.verb == "blind_input" and gain == 0:
            raise ValueError("blind_input would not change the declared interface")
        if intervention.verb == "shuffle_input" and (gain == 0 or info.n_inputs < 2):
            raise ValueError("shuffle_input would not change the declared interface")
        if intervention.verb not in ("blind_input", "shuffle_input") and not callable(
            getattr(adapter, intervention.verb, None)
        ):
            raise NotImplementedError(
                f"prototype adapter {adapter_name!r} does not implement {intervention.verb}()"
            )

    node_kind = f"prototype:{adapter_name}"
    proto_config = PrototypeConfig(
        adapter_name=adapter_name,
        needs_noise=needs_noise,
        supports_modulation=supports_modulation,
        unqualified=True,
    )
    proto_comp = PrototypeCompositionSpec(
        node=PrototypeNodeSpec(kind=node_kind, adapter_name=adapter_name, unqualified=True),
        task=task_spec,
        count=node_count,
        input_gain=gain,
    )
    proto_target = PrototypeTarget(
        id="baseline",
        composition=proto_comp,
        interventions=intervention_tuple,
    )
    proto_plan = PrototypePlan(
        id=f"prototype:{adapter_name}",
        targets=(proto_target,),
        evaluation=evaluation,
        numerics=numerics,
        operation="profile",
        evidence=evidence,
        diagnostic=diagnostic,
        prototype_unqualified=True,
    )
    resolved_target = ResolvedTarget(
        target=cast("EvaluationTarget", proto_target),
        horizon=horizon,
        model_config=cast("Any", proto_config),
        n_inputs=info.n_inputs,
        n_effectors=info.n_effectors,
        neural_frames=info.neural_frames,
        outcome_key=info.outcome_key,
        upper_bound=info.upper_bound,
        task_options=MappingProxyType(task_options),
    )
    resolved = ResolvedPlan(
        request=cast("Plan", proto_plan),
        targets=(resolved_target,),
        contract_hash=digest({"request": proto_plan, "targets": (resolved_target,)}),
    )

    jobs: list[_PrototypeJob] = []
    for block in range(evaluation.blocks):
        for trial in range(evaluation.trials_per_block):
            scope = (
                (block, trial)
                if evaluation.construction_scope == "trial"
                else (block,)
                if evaluation.construction_scope == "block"
                else ()
            )
            construction = seed_for(
                evaluation.root_seed,
                evaluation.seed_partition,
                "construction",
                proto_target.construction_key,
                node_kind,
                node_count,
                info.n_inputs,
                info.n_effectors,
                *scope,
            )
            world = seed_for(
                evaluation.root_seed,
                evaluation.seed_partition,
                "world",
                proto_target.pairing_key,
                task_spec.kind,
                block,
                trial,
            )
            mechanism = seed_for(
                evaluation.root_seed,
                evaluation.seed_partition,
                "drive",
                proto_target.mechanism_key,
                node_kind,
                block,
                trial,
            )
            wiring = digest(
                {
                    "seed": str(construction),
                    "node": node_kind,
                    "count": node_count,
                    "ports": (info.n_inputs, info.n_effectors),
                    "config": proto_config,
                }
            )
            jobs.append(
                _PrototypeJob(
                    len(jobs), resolved_target, block, trial, world, construction, mechanism, wiring
                )
            )

    worlds = {f"{job.world_seed:064x}" for job in jobs}
    if any(c.method == "empirical" and worlds.intersection(c.trajectory_ids) for c in calibrations):
        raise ValueError("calibration and evaluation world identities must be disjoint")

    recording_bytes = _recording_admission(
        task_spec.kind, node_count, info.n_inputs, horizon, len(jobs), execution
    )
    per_trial_bytes = _prototype_trajectory_bytes(
        task_spec.kind, node_count, info.n_inputs, horizon, needs_noise, execution
    )
    batch_capacity = admit_batch(per_trial_bytes, execution, fixed_bytes=recording_bytes)

    runtime = initialise(execution, numerics)
    signature = calibration_signature(resolved_target, cast("Plan", proto_plan), runtime)
    matches = [c for c in calibrations if c.signature.id == signature.id]
    if len(matches) > 1:
        raise ValueError("ambiguous calibration records for one task contract")
    if not matches and any(c.signature.task == signature.task for c in calibrations):
        raise ValueError(f"calibration signature mismatch for {signature.task}")
    applicable = (
        matches[0]
        if matches
        else analytic_calibration(signature)
        if signature.task in (*DECODABLE_TASKS, "reversal_adaptation")
        else None
    )

    prepared_at = perf_counter()
    trial_map: dict[int, TrialResult] = {}
    events: list[ProbeEvent] = []
    probe_trials: list[ProbeTrial] = []
    replays: dict[str, tuple[Mapping[str, object], ...]] = {}

    for start in range(0, len(jobs), batch_capacity):
        batch = _run_prototype_batch(
            adapter, jobs[start : start + batch_capacity], proto_plan, execution, applicable
        )
        for index, trial_result in batch[0]:
            trial_map[index] = trial_result
        events.extend(batch[1])
        probe_trials.extend(batch[2])
        replays.update(batch[3])
    run_finished = perf_counter()

    if set(trial_map) != set(range(len(jobs))):
        raise RuntimeError("internal scheduler omitted a trial")
    completed = tuple(trial_map[index] for index in range(len(jobs)))

    failed = sum(t.status != "completed" for t in completed)
    blocks: defaultdict[int, list[float]] = defaultdict(list)
    for row in completed:
        if row.status == "completed" and row.outcome.raw is not None:
            blocks[row.block_id].append(row.outcome.raw)
    values = [
        float(np.mean(blocks[i]))
        for i in range(evaluation.blocks)
        if len(blocks[i]) == evaluation.trials_per_block
    ]
    raw_mean = float(np.mean(values)) if not failed else None
    summary_seed = seed_for(
        evaluation.root_seed,
        evaluation.seed_partition,
        "summary-bootstrap",
        digest(
            {
                "composition": proto_comp,
                "interventions": proto_target.interventions,
                "pairing": proto_target.pairing_key,
                "mechanism": proto_target.mechanism_key,
            }
        ),
    )
    adjusted = (
        adjusted_interval(values, applicable, seed=summary_seed)
        if applicable is not None and not failed
        else None
    )
    summary = TargetSummary(
        proto_target.id,
        task_spec.kind,
        null_adjusted(
            raw_mean,
            applicable,
            key=resolved_target.outcome_key,
            scoring_window=horizon - evaluation.warmup,
        ),
        len(completed) - failed,
        failed,
        len(values),
        "world_blocks_conditional_on_fixed_wiring"
        if evaluation.construction_scope == "evaluation"
        else "independent_wiring_blocks"
        if evaluation.construction_scope == "block"
        else "independent_randomised_blocks",
        _interval(values, summary_seed) if not failed else None,
        adjusted,
    )
    used_calibrations = (applicable,) if applicable is not None else ()

    return EvaluationResult(
        resolved,
        completed,
        (summary,),
        (),
        tuple(events),
        tuple(probe_trials),
        used_calibrations,
        replays,
        {
            **runtime,
            "rng_scheme": SCHEME,
            "source_hashes": _source_hashes(),
            "execution": plain(execution),
            "batch_capacities": [batch_capacity],
            "reset": "full",
            "evidence": evidence,
            "diagnostic": diagnostic,
            "recording_estimate_bytes": recording_bytes,
            "prototype_unqualified": True,
            "adapter_name": adapter_name,
            "warning": PROTOTYPE_WARNING,
        },
        {
            "resolve_and_runtime_seconds": prepared_at - started,
            "construction_compile_run_seconds": run_finished - prepared_at,
            "total_seconds": perf_counter() - started,
        },
    )


__all__ = [
    "PROTOTYPE_WARNING",
    "PrototypeCompositionSpec",
    "PrototypeConfig",
    "PrototypeModelBatch",
    "PrototypeNode",
    "PrototypeNodeProtocol",
    "PrototypeNodeSpec",
    "PrototypePlan",
    "PrototypeTarget",
    "simulate_prototype",
]
