"""Offline whole-trial diagnostics over sparse emitted-activity observations.

Labels are analysis metadata. The fitted decoder never controls a task, and an
accuracy here is not a measure of cognition or a native task outcome.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .random import generator

DECODABLE_TASKS = (
    "delayed_cue",
    "recall_interference",
    "delayed_xor",
    "evidence_accumulation",
    "context_integration",
    "temporal_order",
)
CONTINUOUS_TASKS = ("narma10", "linear_memory_capacity")
DEFAULT_CONTINUOUS_LAMBDAS = (1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0)
POINTS = ("cue_end", "delay_end", "response")


@dataclass(frozen=True)
class ProbeEvent:
    target_id: str
    task: str
    block_id: int
    trial_id: int
    entity_id: str
    feature_ids: tuple[str, ...]
    point: str
    tick: int
    round: int
    label: int
    features: np.ndarray
    channel: str = "emitted_activity"

    def __post_init__(self):
        features = np.array(self.features, dtype=np.float64, copy=True)
        ids = tuple(self.feature_ids)
        if features.ndim != 1 or not len(features) or not np.isfinite(features).all():
            raise ValueError("probe features must be a finite non-empty vector")
        if len(ids) != len(features) or len(set(ids)) != len(ids) or any(not i for i in ids):
            raise ValueError("stable feature IDs must uniquely identify each feature")
        if not self.target_id or not self.entity_id:
            raise ValueError("probe events require stable target and entity IDs")
        if self.label not in (1, 2) or self.tick < 0 or self.round != 1:
            raise ValueError("binary probe diagnostics require labels 1/2 and round 1")
        features.setflags(write=False)
        object.__setattr__(self, "features", features)
        object.__setattr__(self, "feature_ids", ids)


@dataclass(frozen=True)
class ProbeTrial:
    target_id: str
    task: str
    block_id: int
    trial_id: int
    native_score: float
    wiring_id: str
    world_seed: str | int
    node_signature: str
    interface_signature: str
    construction_scope: str = "block"
    reset: str = "full"


@dataclass(frozen=True)
class DecoderFit:
    regularisation: float
    weights: tuple[float, ...]
    intercept: float
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    predictions: tuple[int, ...]
    validation_accuracy: float


@dataclass(frozen=True)
class DecoderResult:
    target_id: str
    task: str
    block_id: int
    point: str
    entity_id: str
    feature_ids: tuple[str, ...]
    trial_ids: tuple[int, ...]
    fit_trial_ids: tuple[int, ...]
    validation_trial_ids: tuple[int, ...]
    evaluation_trial_ids: tuple[int, ...]
    labels: tuple[int, ...]
    permutation_labels: tuple[int, ...]
    native_scores: tuple[float, ...]
    fitted: DecoderFit
    permutation: DecoderFit
    accuracy: float
    native_accuracy: float
    permutation_accuracy: float
    constant_accuracy: float
    constant_prediction: int
    chance_accuracy: float = 0.5
    independent_blocks: int = 1
    channel: str = "emitted_activity"


def _ridge(features, labels, fit, validation, grid) -> DecoderFit:
    centre = np.mean(features[fit], axis=0)
    scale = np.std(features[fit], axis=0, ddof=0)
    scale[scale == 0] = 1
    standard = (features - centre) / scale
    targets = np.where(labels[fit] == 1, 1.0, -1.0)
    intercept = float(np.mean(targets))
    gram = standard[fit].T @ standard[fit]
    rhs = standard[fit].T @ (targets - intercept)
    best = None
    for regularisation in grid:
        weights = np.linalg.solve(gram + regularisation * np.eye(features.shape[1]), rhs)
        predictions = np.where(standard @ weights + intercept >= 0, 1, 2)
        accuracy = float(np.mean(predictions[validation] == labels[validation]))
        if best is None or accuracy > best.validation_accuracy:
            best = DecoderFit(
                float(regularisation),
                tuple(map(float, weights)),
                intercept,
                tuple(map(float, centre)),
                tuple(map(float, scale)),
                tuple(map(int, predictions)),
                accuracy,
            )
    if best is None:
        raise ValueError("ridge requires at least one regularisation value")
    return best


def decode(
    events: Sequence[ProbeEvent],
    trials: Sequence[ProbeTrial],
    *,
    points=POINTS,
    fit_trials=256,
    validation_trials=128,
    evaluation_trials=256,
    lambdas=(1e-4, 1e-2, 1.0, 100.0),
    split_seed=701,
    permutation_seed=702,
    memory_budget_bytes=32 * 1024 * 1024,
) -> tuple[DecoderResult, ...]:
    """Fit independent ridge diagnostics at each point with one shared trial split.

    Exactly the declared number of whole trials is required per wiring block.
    Scaling uses fit trials only; tuning uses validation labels only. The null
    separately permutes fit and validation labels, retaining evaluation truth.
    A conservative dense-solver storage check bounds the offline allocation.
    """
    points = tuple(points)
    if not points or len(set(points)) != len(points) or any(p not in POINTS for p in points):
        raise ValueError("points must be distinct cue_end, delay_end or response")
    counts = (fit_trials, validation_trials, evaluation_trials)
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in counts):
        raise ValueError("each split requires at least two whole trials")
    grid = tuple(sorted(set(lambdas)))
    if not grid or any(not math.isfinite(v) or v <= 0 for v in grid):
        raise ValueError("ridge lambdas must be finite and positive")
    groups: defaultdict[tuple[str, str, int], list[ProbeTrial]] = defaultdict(list)
    trial_keys = set()
    for trial in trials:
        key = (trial.target_id, trial.task, trial.block_id, trial.trial_id)
        if key in trial_keys:
            raise ValueError("duplicate decoder trial IDs")
        trial_keys.add(key)
        if trial.task not in DECODABLE_TASKS:
            raise ValueError("decoder supports only the six stimulus-driven binary probe tasks")
        if trial.construction_scope != "block" or trial.reset != "full":
            raise ValueError("decoder requires block construction and full reset")
        if not math.isfinite(trial.native_score) or not 0 <= trial.native_score <= 1:
            raise ValueError("every trial needs a completed native score in [0, 1]")
        groups[key[:3]].append(trial)
    if not groups:
        raise ValueError("decoder requires trials")
    event_map = {}
    for event in events:
        key = (event.target_id, event.task, event.block_id, event.trial_id)
        if key not in trial_keys:
            raise ValueError("probe event has no corresponding trial")
        if event.point not in points:
            continue
        point_key = (*key, event.point)
        if point_key in event_map:
            raise ValueError("exactly one observation per trial and point is required")
        if event.channel != "emitted_activity" or event.round != 1:
            raise ValueError("decoder requires emitted activity from round 1")
        event_map[point_key] = event
    results = []
    for identity, members in sorted(groups.items()):
        members.sort(key=lambda trial: trial.trial_id)
        if len(members) != sum(counts):
            raise ValueError(f"decoder requires exactly {sum(counts)} whole trials per block")
        provenance = {(t.wiring_id, t.node_signature, t.interface_signature) for t in members}
        if len(provenance) != 1 or any(not v for v in next(iter(provenance))):
            raise ValueError("trials must share fixed wiring, node parameters and interface")
        if len({t.world_seed for t in members}) != len(members):
            raise ValueError("trial worlds must have distinct seeds")
        order = generator(split_seed, "analysis", "probe-split").permutation(len(members))
        a, b, _ = counts
        fit, validation, evaluation = order[:a], order[a : a + b], order[a + b :]
        trial_ids = tuple(t.trial_id for t in members)
        native = np.array([t.native_score for t in members])
        reference_labels = None
        reference_features = None
        for point in points:
            observations = []
            for trial in members:
                key = (*identity, trial.trial_id, point)
                if key not in event_map:
                    raise ValueError(
                        "missing observation: exactly one event per trial and point is required"
                    )
                observations.append(event_map[key])
            reference = observations[0]
            feature_identity = (reference.entity_id, reference.feature_ids)
            if any((e.entity_id, e.feature_ids) != feature_identity for e in observations):
                raise ValueError("incompatible entity or feature IDs across trials")
            if reference_features is not None and feature_identity != reference_features:
                raise ValueError("feature identities must be stable across observation points")
            reference_features = feature_identity
            feature_count = len(reference.feature_ids)
            # X, standardised X, fit copies and solver matrices/workspace.
            required = 8 * (6 * len(members) * feature_count + 4 * feature_count**2)
            if required > memory_budget_bytes:
                raise MemoryError("decoder exceeds the declared offline memory budget")
            features = np.stack([e.features for e in observations])
            labels = np.array([e.label for e in observations])
            if reference_labels is not None and not np.array_equal(labels, reference_labels):
                raise ValueError("labels must agree across observation points within each trial")
            reference_labels = labels.copy()
            for subset in (fit, validation, evaluation):
                if len(np.unique(labels[subset])) != 2:
                    raise ValueError(
                        "every split needs both classes; revise the declared split seed"
                    )
            fitted = _ridge(features, labels, fit, validation, grid)
            permuted = labels.copy()
            rng = generator(permutation_seed, "analysis", "probe-label-permutation")
            permuted[fit] = rng.permutation(labels[fit])
            permuted[validation] = rng.permutation(labels[validation])
            null = _ridge(features, permuted, fit, validation, grid)
            constant = 1 if np.count_nonzero(labels[fit] == 1) >= len(fit) / 2 else 2
            results.append(
                DecoderResult(
                    *identity,
                    point,
                    reference.entity_id,
                    reference.feature_ids,
                    trial_ids,
                    tuple(trial_ids[i] for i in fit),
                    tuple(trial_ids[i] for i in validation),
                    tuple(trial_ids[i] for i in evaluation),
                    tuple(map(int, labels)),
                    tuple(map(int, permuted)),
                    tuple(map(float, native)),
                    fitted,
                    null,
                    float(np.mean(np.array(fitted.predictions)[evaluation] == labels[evaluation])),
                    float(np.mean(native[evaluation])),
                    float(np.mean(np.array(null.predictions)[evaluation] == labels[evaluation])),
                    float(np.mean(labels[evaluation] == constant)),
                    constant,
                )
            )
    return tuple(results)


@dataclass(frozen=True)
class ContinuousTrial:
    """Owned whole-trial reservoir trajectory for offline continuous RC evaluation."""

    target_id: str
    task: str
    block_id: int
    trial_id: int
    entity_id: str
    feature_ids: tuple[str, ...]
    states: np.ndarray
    inputs: np.ndarray
    targets: np.ndarray | None = None
    washout: int = 50
    max_lag: int = 32
    wiring_id: str = ""
    world_seed: str | int = ""
    node_signature: str = ""
    interface_signature: str = ""
    construction_scope: str = "block"
    reset: str = "full"

    def __post_init__(self) -> None:
        if self.task not in CONTINUOUS_TASKS:
            raise ValueError(f"continuous decoder supports only {CONTINUOUS_TASKS}")
        if not self.target_id or not self.entity_id:
            raise ValueError("continuous trials require stable target and entity IDs")
        if isinstance(self.washout, bool) or not isinstance(self.washout, int) or self.washout < 0:
            raise ValueError("washout must be a non-negative integer")
        if isinstance(self.max_lag, bool) or not isinstance(self.max_lag, int) or self.max_lag < 1:
            raise ValueError("max_lag must be a positive integer")
        states = np.array(self.states, dtype=np.float64, order="C", copy=True)
        if states.ndim != 2 or states.shape[0] < 2 or states.shape[1] < 1:
            raise ValueError("states must have shape (T, F) with T >= 2 and F >= 1")
        if not np.isfinite(states).all():
            raise ValueError("states must contain only finite values")
        ids = tuple(self.feature_ids)
        if len(ids) != states.shape[1] or len(set(ids)) != len(ids) or any(not i for i in ids):
            raise ValueError("stable feature IDs must uniquely identify each feature")
        raw_inputs = np.array(self.inputs, dtype=np.float64, order="C", copy=True)
        if raw_inputs.ndim == 2 and raw_inputs.shape[1] == 1:
            raw_inputs = raw_inputs[:, 0].copy()
        if raw_inputs.ndim != 1 or raw_inputs.shape[0] != states.shape[0]:
            raise ValueError("inputs must have shape (T,) matching states")
        if not np.isfinite(raw_inputs).all():
            raise ValueError("inputs must contain only finite values")
        if self.task == "narma10":
            if self.targets is None:
                raise ValueError("narma10 trials require offline targets")
            if states.shape[0] - self.washout < 2:
                raise ValueError("narma10 requires at least two post-washout ticks")
        else:
            if states.shape[0] - max(self.washout, self.max_lag) < 2:
                raise ValueError(
                    "linear_memory_capacity needs at least two scored ticks after washout/max_lag"
                )
        owned_targets = None
        if self.targets is not None:
            owned_targets = np.array(self.targets, dtype=np.float64, order="C", copy=True)
            if owned_targets.ndim != 1 or owned_targets.shape[0] != states.shape[0]:
                raise ValueError("targets must have shape (T,) matching states")
            if not np.isfinite(owned_targets).all():
                raise ValueError("targets must contain only finite values")
            owned_targets.setflags(write=False)
        states.setflags(write=False)
        raw_inputs.setflags(write=False)
        object.__setattr__(self, "states", states)
        object.__setattr__(self, "inputs", raw_inputs)
        object.__setattr__(self, "targets", owned_targets)
        object.__setattr__(self, "feature_ids", ids)


@dataclass(frozen=True)
class ContinuousDecoderResult:
    """Whole-trial continuous ridge evaluation result for one independent wiring block."""

    target_id: str
    task: str
    block_id: int
    entity_id: str
    feature_ids: tuple[str, ...]
    trial_ids: tuple[int, ...]
    fit_trial_ids: tuple[int, ...]
    validation_trial_ids: tuple[int, ...]
    evaluation_trial_ids: tuple[int, ...]
    washout: int
    max_lag: int
    best_lambda: float
    centre: tuple[float, ...]
    scale: tuple[float, ...]
    intercept: tuple[float, ...]
    score: float
    eval_trial_scores: tuple[float, ...]
    nrmse: float | None = None
    eval_trial_nrmse: tuple[float, ...] = ()
    memory_capacity: float | None = None
    per_lag_r2: tuple[float, ...] = ()
    permutation_score: float | None = None
    independent_blocks: int = 1
    channel: str = "rc_states"


def _nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    std = float(np.std(y_true, ddof=0))
    if not math.isfinite(std) or std <= 0.0:
        raise ValueError("target variance must be positive to compute NRMSE")
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    return rmse / std


def _squared_corr_columns(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Jaeger (2002) per-lag squared Pearson correlation clipped to [0, 1]."""
    yt = y_true - np.mean(y_true, axis=0, keepdims=True)
    yp = y_pred - np.mean(y_pred, axis=0, keepdims=True)
    num = np.sum(yt * yp, axis=0)
    den = np.sum(yt * yt, axis=0) * np.sum(yp * yp, axis=0)
    r2 = np.zeros(y_true.shape[1], dtype=np.float64)
    valid = den > 0.0
    r2[valid] = (num[valid] * num[valid]) / den[valid]
    return np.clip(r2, 0.0, 1.0)


def _lag_targets(inputs: np.ndarray, start: int, max_lag: int) -> np.ndarray:
    length = inputs.shape[0]
    cols = [inputs[start - lag : length - lag] for lag in range(1, max_lag + 1)]
    return np.column_stack(cols)


def _shift_series(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = values.shape[0]
    lo = max(1, n // 4)
    hi = max(lo + 1, (3 * n) // 4 + 1)
    if values.ndim == 1:
        if n < 4:
            return values[rng.permutation(n)]
        return np.roll(values, int(rng.integers(lo, hi)))
    out = np.empty_like(values)
    for col in range(values.shape[1]):
        if n < 4:
            out[:, col] = values[rng.permutation(n), col]
        else:
            out[:, col] = np.roll(values[:, col], int(rng.integers(lo, hi)))
    return out


def _fit_narma10_ridge(
    x_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    grid: tuple[float, ...],
) -> tuple[float, np.ndarray, float]:
    x_fit = np.concatenate([x_list[i] for i in fit_idx], axis=0)
    y_fit = np.concatenate([y_list[i] for i in fit_idx], axis=0)
    intercept = float(np.mean(y_fit))
    gram = x_fit.T @ x_fit
    rhs = x_fit.T @ (y_fit - intercept)
    eye = np.eye(x_fit.shape[1], dtype=np.float64)
    best_lambda = grid[0]
    best_weights = None
    best_val_nrmse = math.inf
    for lam in grid:
        weights = np.linalg.solve(gram + lam * eye, rhs)
        val_nrmse = float(
            np.mean([_nrmse(y_list[i], x_list[i] @ weights + intercept) for i in val_idx])
        )
        if best_weights is None or val_nrmse < best_val_nrmse:
            best_lambda = lam
            best_weights = weights
            best_val_nrmse = val_nrmse
    assert best_weights is not None
    return best_lambda, best_weights, intercept


def _fit_mc_ridge(
    x_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    fit_idx: np.ndarray,
    val_idx: np.ndarray,
    grid: tuple[float, ...],
) -> tuple[float, np.ndarray, np.ndarray]:
    x_fit = np.concatenate([x_list[i] for i in fit_idx], axis=0)
    y_fit = np.concatenate([y_list[i] for i in fit_idx], axis=0)
    intercept = np.mean(y_fit, axis=0)
    gram = x_fit.T @ x_fit
    rhs = x_fit.T @ (y_fit - intercept)
    eye = np.eye(x_fit.shape[1], dtype=np.float64)
    best_lambda = grid[0]
    best_weights = None
    best_val_mc = -math.inf
    for lam in grid:
        weights = np.linalg.solve(gram + lam * eye, rhs)
        val_mc = float(
            np.mean(
                [
                    float(np.sum(_squared_corr_columns(y_list[i], x_list[i] @ weights + intercept)))
                    for i in val_idx
                ]
            )
        )
        if best_weights is None or val_mc > best_val_mc:
            best_lambda = lam
            best_weights = weights
            best_val_mc = val_mc
    assert best_weights is not None
    return best_lambda, best_weights, intercept


def decode_continuous(
    trials: Sequence[ContinuousTrial],
    *,
    fit_trials: int = 8,
    val_trials: int = 4,
    eval_trials: int = 8,
    lambdas: Sequence[float] = DEFAULT_CONTINUOUS_LAMBDAS,
    split_seed: int = 701,
    permutation_seed: int = 702,
    compute_null: bool = True,
    memory_budget_bytes: int = 64 * 1024 * 1024,
) -> tuple[ContinuousDecoderResult, ...]:
    """Fit leakage-free continuous ridge readouts across independent whole trials.

    Scaling uses post-washout fit-trial states only; regularisation tuning uses
    validation trials only; evaluation trials remain completely untouched during
    fitting and tuning. Optional shifted-target permutation nulls shift fit and
    validation targets while leaving evaluation targets untouched.
    """
    counts = (fit_trials, val_trials, eval_trials)
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in counts):
        raise ValueError("each split requires at least two whole trials")
    grid = tuple(sorted({float(v) for v in lambdas}))
    if not grid or any(not math.isfinite(v) or v <= 0 for v in grid):
        raise ValueError("ridge lambdas must be finite and positive")
    groups: defaultdict[tuple[str, str, int], list[ContinuousTrial]] = defaultdict(list)
    seen = set()
    for trial in trials:
        key = (trial.target_id, trial.task, trial.block_id, trial.trial_id)
        if key in seen:
            raise ValueError("duplicate continuous decoder trial IDs")
        seen.add(key)
        if trial.construction_scope != "block" or trial.reset != "full":
            raise ValueError("continuous decoder requires block construction and full reset")
        groups[key[:3]].append(trial)
    if not groups:
        raise ValueError("continuous decoder requires trials")
    results = []
    for identity, members in sorted(groups.items()):
        members.sort(key=lambda trial: trial.trial_id)
        if len(members) != sum(counts):
            raise ValueError(
                f"continuous decoder requires exactly {sum(counts)} whole trials per block"
            )
        provenance = {(t.wiring_id, t.node_signature, t.interface_signature) for t in members}
        if len(provenance) != 1 or any(not v for v in next(iter(provenance))):
            raise ValueError("trials must share fixed wiring, node parameters and interface")
        if len({t.world_seed for t in members}) != len(members):
            raise ValueError("trial worlds must have distinct seeds")
        ref = members[0]
        if any(
            (t.entity_id, t.feature_ids, t.washout, t.max_lag)
            != (ref.entity_id, ref.feature_ids, ref.washout, ref.max_lag)
            for t in members
        ):
            raise ValueError("incompatible entity, feature IDs, washout or max_lag across trials")
        task = ref.task
        washout = ref.washout
        max_lag = ref.max_lag
        start = washout if task == "narma10" else max(washout, max_lag)
        feature_count = len(ref.feature_ids)
        total_rows = sum(t.states.shape[0] - start for t in members)
        required = 8 * (4 * total_rows * feature_count + 4 * feature_count**2)
        if required > memory_budget_bytes:
            raise MemoryError("continuous decoder exceeds the declared offline memory budget")
        order = generator(split_seed, "analysis", "rc-split").permutation(len(members))
        a, b, _ = counts
        fit_idx, val_idx, eval_idx = order[:a], order[a : a + b], order[a + b :]
        raw_fit = np.concatenate([members[i].states[start:] for i in fit_idx], axis=0)
        centre = np.mean(raw_fit, axis=0)
        scale = np.std(raw_fit, axis=0, ddof=0)
        scale[scale == 0] = 1.0
        x_std = [(t.states[start:] - centre) / scale for t in members]
        trial_ids = tuple(t.trial_id for t in members)
        fit_ids = tuple(trial_ids[i] for i in fit_idx)
        val_ids = tuple(trial_ids[i] for i in val_idx)
        eval_ids = tuple(trial_ids[i] for i in eval_idx)
        if task == "narma10":
            y_all = []
            for t in members:
                assert t.targets is not None
                y_all.append(t.targets[start:])
            best_lambda, best_w, intercept_scalar = _fit_narma10_ridge(
                x_std, y_all, fit_idx, val_idx, grid
            )
            eval_nrmses = tuple(
                _nrmse(y_all[i], x_std[i] @ best_w + intercept_scalar) for i in eval_idx
            )
            eval_scores = tuple(1.0 - v for v in eval_nrmses)
            mean_nrmse = float(np.mean(eval_nrmses))
            mean_score = float(np.mean(eval_scores))
            perm_score = None
            if compute_null:
                rng = generator(permutation_seed, "analysis", "rc-null-shift")
                y_shifted = list(y_all)
                for i in fit_idx:
                    y_shifted[i] = _shift_series(y_all[i], rng)
                for i in val_idx:
                    y_shifted[i] = _shift_series(y_all[i], rng)
                _, null_w, null_intercept = _fit_narma10_ridge(
                    x_std, y_shifted, fit_idx, val_idx, grid
                )
                null_nrmses = [
                    _nrmse(y_all[i], x_std[i] @ null_w + null_intercept) for i in eval_idx
                ]
                perm_score = float(np.mean([1.0 - v for v in null_nrmses]))
            results.append(
                ContinuousDecoderResult(
                    *identity,
                    ref.entity_id,
                    ref.feature_ids,
                    trial_ids,
                    fit_ids,
                    val_ids,
                    eval_ids,
                    washout,
                    max_lag,
                    best_lambda,
                    tuple(map(float, centre)),
                    tuple(map(float, scale)),
                    (intercept_scalar,),
                    mean_score,
                    eval_scores,
                    nrmse=mean_nrmse,
                    eval_trial_nrmse=eval_nrmses,
                    memory_capacity=None,
                    per_lag_r2=(),
                    permutation_score=perm_score,
                )
            )
        else:
            y_lags = [_lag_targets(t.inputs, start, max_lag) for t in members]
            best_lambda, best_w, intercept_vec = _fit_mc_ridge(
                x_std, y_lags, fit_idx, val_idx, grid
            )
            r2_trials = [
                _squared_corr_columns(y_lags[i], x_std[i] @ best_w + intercept_vec)
                for i in eval_idx
            ]
            mc_trials = tuple(float(np.sum(r2)) for r2 in r2_trials)
            per_lag = tuple(float(v) for v in np.mean(r2_trials, axis=0))
            mean_mc = float(np.mean(mc_trials))
            perm_score = None
            if compute_null:
                rng = generator(permutation_seed, "analysis", "rc-null-shift")
                y_shifted = list(y_lags)
                for i in fit_idx:
                    y_shifted[i] = _shift_series(y_lags[i], rng)
                for i in val_idx:
                    y_shifted[i] = _shift_series(y_lags[i], rng)
                _, null_w, null_intercept = _fit_mc_ridge(x_std, y_shifted, fit_idx, val_idx, grid)
                null_mcs = [
                    float(
                        np.sum(_squared_corr_columns(y_lags[i], x_std[i] @ null_w + null_intercept))
                    )
                    for i in eval_idx
                ]
                perm_score = float(np.mean(null_mcs))
            results.append(
                ContinuousDecoderResult(
                    *identity,
                    ref.entity_id,
                    ref.feature_ids,
                    trial_ids,
                    fit_ids,
                    val_ids,
                    eval_ids,
                    washout,
                    max_lag,
                    best_lambda,
                    tuple(map(float, centre)),
                    tuple(map(float, scale)),
                    tuple(map(float, intercept_vec)),
                    mean_mc,
                    mc_trials,
                    nrmse=None,
                    eval_trial_nrmse=(),
                    memory_capacity=mean_mc,
                    per_lag_r2=per_lag,
                    permutation_score=perm_score,
                )
            )
    return tuple(results)
