---
name: brainless-lab
description: Operate and extend the Python and Quadrants BrainlessLab platform, maintain experiment workspaces and share reports while preserving scientific identity, numerical conformance and research evidence.
---

# BrainlessLab

Read the current worktree's `AGENTS.md` before editing. The package is
`python/src/brainlesslab/`; the public guide is `site/src/content/docs/`.
Use this project-local skill. Do not install a second global copy.

## Start small

```bash
uv sync --locked --group dev
uv run brainlesslab check python/plans/delayed-cue.toml
uv run brainlesslab run python/plans/delayed-cue.toml --root records
uv run brainlesslab inspect records/RECORD_ID
```

Use the path printed by `run`. Check resolves without simulation; inspect verifies
checksums. A complete record establishes software execution, not scientific confirmation.

## Plan, resume and present experiments

For a suggested experiment, related investigations or a shareable report, read
[experiment workspaces](references/experiment-workspaces.md). It covers bounded
resumption, linked runs, analysis receipts, retention decisions and publication.
Keep the existing plan and runner; a workspace does not prescribe a research sequence.
For a reader-facing article under Experiments, follow the metadata, figure and
publication flow in [experiment articles](references/experiment-articles.md).

Version 2 publications (`format_version = 2`, `renderer_version = 3`,
`LOCAL_PUBLICATION_LIMIT = 5 MiB`) store lightweight specification bundles and local
raster assets in Git with optional HTTPS SHA-256-pinned external archives. Re-execute
and verify a v2 publication locally with:

```bash
uv run brainlesslab report reconstitute research/reports/REPORT_ID/vN --output reconstituted
```

## Keep the core precise

Scientific specifications own model, task, protocol and seed identity.
`ExecutionSpec` owns placement (`cpu`, `metal`, `cuda`), batch capacity, memory, cache
and recording (`summary`, `probe_events`, `replay`, `rc_states`).
Use stable IDs, destination/source matrices, owned snapshots and complete trial reset.
Preserve synchronous updates and permanent per-frame failure masks.
Changing batch capacity or display labels must not change scientific work.

Five compiled models are registered in `models/_registry.py`: `falandays`, `sorn`,
`esn`, `lif` and `rstdp`. Each has its own equation and conformance boundary.
Three-factor `rstdp` reads `task.modulator` (strictly zero on non-feedback episodic
probes and continuous RC benchmarks). Custom pure-NumPy rules can be explored via
`PrototypeNode` and `simulate_prototype()`, which enforce CPU-only execution,
`prototype_unqualified = True` provenance, and no `confirmed`/`promoted` evidence.

Twelve task families are implemented: 3 physical control tasks (`tracking`, `pong`,
`cartpole_plank_easy`), 7 capacity-probe families spanning 72 preset cells (including
9 `reversal_adaptation` cells), and 2 canonical continuous RC benchmarks (`narma10`,
`linear_memory_capacity`) evaluated offline with `decode_continuous()` over whole
trials. Timed `Intervention` verbs include `freeze_weights`, `freeze_plasticity`,
`blind_input`, `shuffle_input`, `lesion_nodes` and `lesion_weights` (requiring
`fraction` in `(0, 1)`).

Keep immutable fixtures and accepted records unchanged. Never inspect sealed worlds
for planning or debugging. Report task outcome key, raw and normalised value together.
Do not clip negative adjustments or combine task units into a competence score.

Use independent blocks or trials as inferential units. Keep calibration, development
and confirmation worlds disjoint. Offline labels and continuous RC targets never enter
the online controller. Only a human maintainer accepts research contributions.

CPU64 is the reference arithmetic policy; Metal requires `float32`; `cuda` supports
`float64` (requires `data64`) and `float32` and remains pending a measured Linux CUDA
GPU qualification receipt.

## Use the maintained guide

| Need | Read |
| --- | --- |
| First run and results | [First simulation](../../site/src/content/docs/tutorials/first-simulation.mdx) |
| Compare conditions | [Comparison guide](../../site/src/content/docs/tutorials/compare-conditions.mdx) |
| Models (`falandays`, `sorn`, `esn`, `lif`, `rstdp`) | [Neural models](../../site/src/content/docs/benchmarks/models/index.mdx) |
| Tasks, probes & RC benchmarks | [Choose a task](../../site/src/content/docs/benchmarks/tasks/index.mdx) |
| Prototyping & graduating models | [Extending](../../site/src/content/docs/handbook/extending.mdx) |
| Architecture and ownership | [Architecture](../../docs/python/architecture.md) |
| Plans and CLI | [Plan reference](../../site/src/content/docs/reference/plan-format.mdx) |
| Analysis, calibration & continuous decoding | [Analysis](../../site/src/content/docs/reference/analysis.mdx) |
| Speed, memory and profiling | [Performance guide](../../site/src/content/docs/python/performance.mdx) |
| Supported scope & CUDA status | [Platform limits](../../site/src/content/docs/platform-limits.mdx) |

Follow `AGENTS.md` for checks and `docs/WRITING.md` for prose. Run focused tests,
execute documented examples and complete package/site gates for public changes.
For report presentation and custom figures, follow
[report presentation](references/report-presentation.md). Use the shared chart style,
verify image loading and responsive layouts, and preserve immutable revisions.
Inspect activity before timing; match precision and work, run GPU jobs serially,
and retain failures. Warm evaluation is not kernel-only time. RSS is not VRAM.
Report measured results separately from hypotheses and configured CI.
