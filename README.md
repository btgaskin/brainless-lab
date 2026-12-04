# BrainlessLab

[![Python CI](https://github.com/btgaskin/brainless-lab/actions/workflows/python.yml/badge.svg)](https://github.com/btgaskin/brainless-lab/actions/workflows/python.yml)

<p align="center"><img src="brainless-lab.png" alt="BrainlessLab" width="760"></p>

BrainlessLab is an open-source Python and Quadrants framework for reservoir computing and spiking neural networks. It lets you study locally adapting neural reservoirs—**Falandays**, **SORN**, **ESN**, **LIF**, and three-factor **R-STDP**—driving closed-loop control, working-memory, and canonical reservoir-capacity tasks **without backpropagation or offline-trained online controllers**, paired with strict numerical and statistical controls. NumPy constructs models and analyses records; Quadrants advances neural and world state in bounded batches.

Twelve task families are supported: three physical control tasks (Tracking, Pong, CartPole), seven capacity-probe families (delayed cue and six additional probes spanning 72 preset difficulty cells, including multi-reversal sessions), and two canonical continuous reservoir-computing benchmarks (**NARMA-10** and **Linear Memory Capacity**) evaluated with offline whole-trial ridge regression (`decode_continuous`). External researchers can also prototype custom local rules in pure Python and NumPy via the CPU-only unqualified `PrototypeNode` adapter (`simulate_prototype`) before writing Quadrants kernels. Read the published investigations at [brainless-lab.com/research](https://brainless-lab.com/research/).

> [!NOTE]
> **Scientific boundaries:** Software availability and completed runs establish execution, not cognition, general capability, or biological fidelity. Equation conformance, backend qualification, and observed task outcomes are separate evidence. Task upper bounds are declared scaling anchors, not implemented oracles, and null-adjusted scores may remain negative.

## Start a recorded evaluation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then use the locked Python 3.12 environment:

```bash
git clone https://github.com/btgaskin/brainless-lab.git
cd brainless-lab
uv sync --locked
uv run brainlesslab check python/plans/delayed-cue.toml
uv run brainlesslab run python/plans/delayed-cue.toml --root records
```

`check` resolves the protocol without simulation. `run` writes a portable record under a new record directory. Inspect the directory printed by the command:

```bash
uv run brainlesslab inspect records/RECORD_ID
```

Continue with the [first-run guide](https://brainless-lab.com/tutorials/first-simulation/) for the public Python API and record interpretation, [published research articles](https://brainless-lab.com/research/) for completed investigations, [extending BrainlessLab](https://brainless-lab.com/handbook/extending/) for the `PrototypeNode` NumPy adapter, and [platform limits](https://brainless-lab.com/platform-limits/) for supported scope and qualification receipts.

Use the [performance guide](docs/python/performance.md) to measure startup, warmed evaluation, batching, recording and memory. Keep total trials fixed across batch capacities and compare CPU and GPU backends under matched precision policies. The `benchmark` operation measures task outcomes; hardware speed uses the separate profiler.

## Architecture and controls

`NodeSpec` (`falandays`, `sorn`, `esn`, `lif`, `rstdp`) and `TaskSpec` (12 declared task families) describe one model and task. `CompositionSpec` adds node count and input gain. `EvaluationSpec` declares independent blocks, trials, horizon, warm-up and scientific seed partition. `EvaluationTarget` gives each condition stable identities and optional timed `Intervention` controls (`freeze_weights`, `freeze_plasticity`, `blind_input`, `shuffle_input`, `lesion_nodes`, `lesion_weights`). `Plan` names a question, evidence state and operation. `ExecutionSpec` controls backend (`cpu`, `metal`, `cuda`), batch size, memory budgets and recording (`summary`, `probe_events`, `replay`, `rc_states`) without changing the scientific protocol.

Task outcomes retain their native key and raw value. Null-adjusted outcomes use `(raw - null_mean) / (upper_bound - null_mean)` without clipping, and adjusted intervals independently resample model blocks and calibration trajectories. Offline decoding (`decode` for binary probes; `decode_continuous` for NARMA-10 and Linear Memory Capacity) uses whole-trial fit/validation/evaluation splits and fit-only scaling; diagnostic labels and offline targets never enter the online controller.

## Reproduce the implementation

```bash
uv sync --locked --group dev
uv build
BRAINLESSLAB_TEST_WHEEL=dist/brainlesslab-0.5.0-py3-none-any.whl uv run pytest
uv run ruff check python
uv run ruff format --check python
uv run pyright
cd site
bun install --frozen-lockfile
bun test
bun run typecheck
bun run build
```

The CPU reference policy is strict ordered `float64` arithmetic. Metal uses an explicit `float32` policy and requires separate qualification. CUDA support (`float64` via `data64` and `float32`) is implemented with a dedicated qualification workflow (`.github/workflows/qualify-cuda.yml`), with qualification pending a measured Linux CUDA GPU receipt. The CI matrix requests Ubuntu x64, Windows x64 and macOS arm64 CPU checks; configured CI jobs are not passed architecture receipts until their runs succeed.

## Research records, v2 reconstitution and history

Read active investigations and replications at [brainless-lab.com/research](https://brainless-lab.com/research/). Version 2 publications (`format_version = 2`, capped at `LOCAL_PUBLICATION_LIMIT = 5 MiB` in Git) store lightweight specification bundles, local raster figures, manifest checksums and optional HTTPS SHA-256-pinned external archive links. Any v2 publication can be deterministically reconstituted locally:

```bash
uv run brainlesslab report reconstitute research/reports/REPORT_ID/vN --output reconstituted
```

[Version history](https://brainless-lab.com/legacy/) locates the earlier implementation and its source-pinned Falandays reference trajectories. Accepted historical contributions, protocols and benchmark tables retain their original source revisions and evidence states without automatic reruns or promotion.

See [CONTRIBUTING.md](CONTRIBUTING.md), the project-local [BrainlessLab skill](skills/brainless-lab/SKILL.md), [qualification receipts](docs/python/qualification/README.md) and the [implementation exercises](docs/python/learning.md).

For attribution, cite this software and the original work underlying the model you use. See [CITATION.cff](CITATION.cff) and the model guides. BrainlessLab is MIT-licensed.
