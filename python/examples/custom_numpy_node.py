"""Prototype a custom leaky tanh/Hebbian node in pure NumPy before porting to Quadrants.

Prototype runs execute on CPU only and carry ``prototype_unqualified = True`` in
result metadata so they remain clearly separate from qualified Quadrants runs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from brainlesslab import EvaluationSpec, ExecutionSpec, TaskSpec, task_outcome
from brainlesslab.models.prototype_numpy import PrototypeNode, simulate_prototype


@dataclass
class _LeakyHebbianState:
    acts: np.ndarray
    weights: np.ndarray
    recurrent_mask: np.ndarray
    input_weights: np.ndarray
    output_mask: np.ndarray
    weights_frozen: bool = False
    plasticity_frozen: bool = False


class LeakyHebbianNode(PrototypeNode):
    """Minimal leaky tanh reservoir with bounded Oja/Hebbian recurrent updates."""

    name = "leaky_hebbian_tanh"
    needs_noise = False
    supports_modulation = False

    def __init__(
        self,
        *,
        leak: float = 0.3,
        spectral_scale: float = 0.9,
        connectivity: float = 0.2,
        input_scale: float = 0.8,
        hebbian_rate: float = 1e-3,
        weight_bound: float = 2.0,
    ) -> None:
        self.leak = float(leak)
        self.spectral_scale = float(spectral_scale)
        self.connectivity = float(connectivity)
        self.input_scale = float(input_scale)
        self.hebbian_rate = float(hebbian_rate)
        self.weight_bound = float(weight_bound)

    def construct(
        self, count: int, n_inputs: int, n_effectors: int, rng: np.random.Generator
    ) -> _LeakyHebbianState:
        mask = rng.random((count, count)) < self.connectivity
        np.fill_diagonal(mask, False)
        weights = rng.standard_normal((count, count)) * mask
        if np.any(mask):
            radius = float(np.max(np.abs(np.linalg.eigvals(weights))))
            if radius > 0:
                weights = weights * (self.spectral_scale / radius)

        input_weights = np.zeros((count, n_inputs), dtype=np.float64)
        degree = max(1, min(count, round(self.connectivity * count)))
        for port in range(n_inputs):
            chosen = rng.permutation(count)[:degree]
            input_weights[chosen, port] = self.input_scale * rng.choice((-1.0, 1.0), size=degree)

        output_mask = np.zeros((count, n_effectors), dtype=np.float64)
        for eff in range(n_effectors):
            chosen = rng.permutation(count)[:degree]
            output_mask[chosen, eff] = 1.0

        return _LeakyHebbianState(
            acts=np.zeros(count, dtype=np.float64),
            weights=weights,
            recurrent_mask=mask.astype(np.float64),
            input_weights=input_weights,
            output_mask=output_mask,
        )

    def step(
        self, state: _LeakyHebbianState, inputs: np.ndarray, noise: np.ndarray
    ) -> tuple[_LeakyHebbianState, np.ndarray, np.ndarray]:
        del noise
        pre = state.acts
        drive = state.weights @ pre + state.input_weights @ inputs
        acts = (1.0 - self.leak) * pre + self.leak * np.tanh(drive)

        if self.hebbian_rate > 0 and not state.weights_frozen and not state.plasticity_frozen:
            delta = self.hebbian_rate * (np.outer(acts, pre) - (acts[:, None] ** 2) * state.weights)
            state.weights = np.clip(
                (state.weights + delta) * state.recurrent_mask,
                -self.weight_bound,
                self.weight_bound,
            )

        state.acts = acts
        counts = np.maximum(1.0, state.output_mask.sum(axis=0))
        effectors = 0.5 * (1.0 + (state.output_mask.T @ acts) / counts)
        return state, acts, effectors

    def freeze_weights(self, state: _LeakyHebbianState) -> _LeakyHebbianState:
        state.weights_frozen = True
        return state

    def freeze_plasticity(self, state: _LeakyHebbianState) -> _LeakyHebbianState:
        state.weights_frozen = True
        state.plasticity_frozen = True
        return state

    def snapshot(self, state: _LeakyHebbianState) -> dict[str, np.ndarray]:
        return {
            "acts": state.acts.copy(),
            "weights": state.weights.copy(),
        }


def _report(label: str, result) -> None:
    outcome = task_outcome(result)
    assert not isinstance(outcome, dict)
    summary = result.summaries[0]
    print(f"=== {label} ===")
    print(
        f"outcome: key={outcome.key} raw={outcome.raw:.4f} "
        f"normalised={outcome.normalised} status={outcome.normalisation_status} "
        f"window={outcome.scoring_window}"
    )
    print(
        f"trials: completed={summary.completed_trials} failed={summary.failed_trials} "
        f"independent_blocks={summary.independent_blocks}"
    )
    print(
        f"provenance: adapter={result.metadata['adapter_name']} "
        f"backend={result.metadata['requested_backend']} dtype={result.metadata['dtype']} "
        f"prototype_unqualified={result.metadata['prototype_unqualified']}"
    )
    print(f"warning: {result.metadata['warning']}")


def main() -> None:
    node = LeakyHebbianNode()
    execution = ExecutionSpec(backend="cpu", batch_size=8)

    delayed_cue = simulate_prototype(
        node,
        TaskSpec("delayed_cue", {"delays": (8, 32)}),
        count=32,
        evaluation=EvaluationSpec(blocks=2, trials_per_block=4, root_seed=101),
        execution=execution,
    )
    _report("delayed_cue", delayed_cue)

    tracking = simulate_prototype(
        node,
        TaskSpec("tracking"),
        count=32,
        evaluation=EvaluationSpec(blocks=2, trials_per_block=2, horizon=200, root_seed=102),
        execution=execution,
        diagnostic=True,
    )
    _report("tracking (diagnostic horizon=200)", tracking)


if __name__ == "__main__":
    main()
