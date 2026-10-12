# Recurrent scale and adaptation in Falandays and SORN

## Question

Does the scale–adaptation relationship observed in Falandays-type networks extend
to SORN under shared Tracking and Pong worlds and fixed-degree sensory/output ports?

## Interpretation

Four standard plans are prepared, with 20 conditions and 2,560 planned trials each.
The complete candidate sweep contains 10,240 reservoir trials. There are no execution
records or task results in this workspace. The existing Falandays report retains its
original Bernoulli-wiring study; these are fresh references and a SORN comparison.

SORN's excitatory row sum is both an initial weight budget and the normalisation
target maintained during adaptation. Falandays' multiplier changes initial recurrent
weights. The comparison tests analogous questions using each model's declared rules.

## Next action

Review `notes/protocol.md` and `notes/sorn-source-review.md`. Validate the plans with:

```bash
uv run python research/workspaces/initialisation-plasticity-comparison/analyses/prepare.py
uv run brainlesslab workspace check research/workspaces/initialisation-plasticity-comparison --json
```

Preparation resolves plans and reconstructs host initial states. It selects no backend
and executes no neural or task dynamics. `analyses/preparation.json` lists plan hashes,
the workload, port checks, pairing checks and seed separation from the original study.
Starting the candidate sweep is a separate action after settling its scientific scope.
