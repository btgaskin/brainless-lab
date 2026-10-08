# Initialisation study workflow check

## Question

Can the standard plan, record, workspace, analysis and report workflow preserve this study?

## Interpretation

Only authoring and preflight checks have run. This workspace has no execution records.
It uses four nodes, two scales, four adaptation policies, two wiring blocks and one
trial per block. Its separately seeded diagnostic results will serve software checks.

## Next action

Wait for authorisation to start simulations. Then run the diagnostic coarse plans,
analyse their records and inspect the generated report before running scientific plans.

## Commands for later execution

```bash
uv run brainlesslab workspace status research/workspaces/initialisation-plasticity-smoke --json
uv run python research/workspaces/initialisation-plasticity-smoke/analyses/study.py run --stage coarse
uv run python research/workspaces/initialisation-plasticity-smoke/analyses/study.py analyse --label smoke
uv run python research/workspaces/initialisation-plasticity-smoke/analyses/study.py report --label smoke
uv run brainlesslab report check research/workspaces/initialisation-plasticity-smoke/reports/initialisation-plasticity-smoke --json
uv run brainlesslab report build research/workspaces/initialisation-plasticity-smoke/reports/initialisation-plasticity-smoke
```

The helper uses the standard captured-source CLI. Its original records are attached
inside this workspace. The smoke helper is an exact copy of the scientific helper;
the tests check that they stay synchronised.
