# Recurrent scale and adaptation in Falandays and SORN

## Question

Does the scale–adaptation relationship observed in Falandays-type networks extend
to SORN under shared Tracking and Pong worlds and fixed-degree sensory/output ports?

## Interpretation

Across these tasks, adaptation's value depends on recurrent strength, the local
mechanism and the task. Synaptic and intrinsic adaptation have distinct, interacting
effects. Timed freezing after a shared adaptation period is the next direct test of
whether adaptation establishes a useful operating regime or continues helping it.

All four reviewed plans completed on 14 October 2026: 80 cells and 10,240 trials,
with no failures. Each cell contains 32 independent wiring blocks × four reset trials.
The existing Falandays report retains its original Bernoulli-wiring study; these are
fresh fixed-degree references and a SORN comparison.

Falandays retains a frozen-synapse advantage on Pong across the five sampled scales.
Tracking favours frozen synapses at 0.3 and adapting synapses at 1 and 3. SORN's clearest
effect is on Pong: threshold adaptation reduces hit rate at budgets 0.03 and 0.1 and
increases it at 1. Its Tracking adaptation contrasts include zero throughout.

Read `reports/initialisation-plasticity-comparison/report.md` for estimates and bounds.
The self-contained export is `../../reports/initialisation-plasticity-comparison/v3/index.html`.
The analysis receipt is `analyses/analysis.toml`; complete tables and shared-style
figures are in the report's `assets/` directory. Original records remain in `records/`.
Revision 2 arranges models in adjacent columns for readable figures at the report
width. Revision 1 is preserved, and every numerical estimate is unchanged.
Revision 3 adds the interpretation across models and tasks and the timed-freezing
question. Earlier revisions, figures and numerical estimates are preserved.

SORN's excitatory row sum is both an initial weight budget and the normalisation
target maintained during adaptation. Falandays' multiplier changes initial recurrent
weights. The comparison tests analogous questions using each model's declared rules.

## Next action

Check the retained evidence or regenerate the analysis with:

```bash
uv run brainlesslab workspace check research/workspaces/initialisation-plasticity-comparison --json
uv run python research/workspaces/initialisation-plasticity-comparison/analyses/analyse.py
uv run brainlesslab report check research/workspaces/initialisation-plasticity-comparison/reports/initialisation-plasticity-comparison --json
```

`analyses/run.py` uses the standard captured runner and skips matching completed
records; it stops on a previous failed attempt for review. `analyses/prepare.py` remains
a host-only construction check. Its receipt describes preparation, while the workspace
index and attached records describe execution. The original proposed protocol is
retained in `notes/protocol.md`; the user authorised its execution on 14 October 2026.

Next experiments can examine timed freezing and mechanism trajectories with newly
declared partitions and recording plans. No additional follow-up run is included here.
