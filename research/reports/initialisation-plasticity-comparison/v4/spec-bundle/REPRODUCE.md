# Deterministic reconstitution: Recurrent scale and adaptation: Falandays and SORN

This v2 publication retains the submitted operation plans, resolved specifications, calibrations, original record manifests, compact summaries, and analysis scripts.

## Reconstitute locally

```bash
uv sync --locked --extra reports
uv run brainlesslab report reconstitute research/reports/initialisation-plasticity-comparison/v4 --output reconstituted-initialisation-plasticity-comparison
```

Use `--verify-only` to check that every submitted plan parses and resolves cleanly without running simulations.

## Boundaries

- A reconstitution run checks numerical reproducibility against pinned summaries; it is not an additional independent sample.
- Cross-backend bit-exactness is not promised.
- Custom analysis commands under `spec-bundle/analyses/` run manually in a trusted environment.
