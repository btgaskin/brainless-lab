## Summary

State the problem addressed and the resulting behaviour in one or two short paragraphs.

## Scientific and software boundary

- [ ] Scientific specifications (`NodeSpec`, `TaskSpec`, `CompositionSpec`, `EvaluationSpec`) remain independent of `ExecutionSpec` placement, batching and memory settings.
- [ ] Deterministic RNG streams, owned snapshots, synchronous updates, complete trial reset and per-frame failure masks are preserved.
- [ ] Offline probe labels do not reach the online controller, and sealed evaluation data were not inspected.
- [ ] Immutable reference fixtures under `test/fixtures/` and accepted directories under `research/` are unchanged.
- [ ] Public documentation matches implemented commands, outputs and supported scope.

## Verification

List the exact commands run, backend and `NumericalPolicy` (for example CPU float64 or Metal float32), and observed outcomes:

- [ ] `uv run pytest`
- [ ] `uv run ruff check python`
- [ ] `uv run pyright`
- [ ] `git diff --check`
- [ ] `cd site && bun test && bun run build` (when site or public guidance changed)

## Caveats and remaining limits

Separate verified results, inferred behaviour, unqualified backends and experimental features.
