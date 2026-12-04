# Initial weight scale and homeostatic plasticity

## Question

How does initial recurrent weight scale change the contributions of weight and target
adaptation in Tracking, Pong, CartPole and delayed cue? Personal correspondence with
[Marc Bacvanski](https://www.mbacvanski.xyz/) prompted this exploration.

Read [the fixed protocol](notes/protocol.md) and [the source mapping](notes/source-map.md).
The workspace preserves every plan, attempt, analysis and follow-up decision.

## Interpretation

All twelve scientific plans completed on 12 October 2026: 5,632 completed trials,
176 cells and zero failed trials. The final paired analysis and report draft are ready.
Tracking shows a scale-dependent frozen-weight reversal; Pong favours frozen weights
at all eleven sampled scales. CartPole and delayed cue show less consistent contrasts.
Eight wiring blocks, rather than nodes or ticks, define the sample.

## Next action

Review the findings-first article at `research/reports/initialisation-plasticity/v5`.
It opens with the surprises, retains all original data and includes the prepared
SORN comparison near the end. Earlier immutable revisions remain available.

The candidate follow-up is in
[the comparison workspace](../initialisation-plasticity-comparison/README.md).
It pairs new fixed-degree Falandays references with SORN on Tracking and Pong.
Its four plans are prepared and host-checked; no comparison simulations have started.
SORN's row-sum axis sets initial strength and the maintained normalisation budget.

## Commands

Run from the repository root after `uv sync --locked --group dev --extra reports`:

```bash
uv run brainlesslab workspace status research/workspaces/initialisation-plasticity --json
uv run brainlesslab workspace check research/workspaces/initialisation-plasticity --json
uv run brainlesslab report check research/workspaces/initialisation-plasticity/reports/initialisation-plasticity --json
```

These commands inspect the completed workspace and article without simulation.
The fixed exploration budget is complete. Its records use the earlier Bernoulli port
construction; reproduction uses their captured source and frozen analysis selections.

## Reproduction and presentation

Original operation commands remain in the captured source and publication inputs.
Use the recorded numerical settings and source for reproduction. A failed earlier
attempt remains part of the retained history. The current platform's default port
policy belongs to the separately prepared follow-up.

The article is now authored directly with the standard report commands. The old
helper's `report` command assembles its original template; retain the revised article
when regenerating figures or checking the report.

Expect 896 coarse trial rows per task and 256 rows per two-scale refinement plan.
Retain all cells, native outcome units, pointwise uncertainty and calibration status.
The paired contrast describes this declared task protocol. Freeze-timing questions
remain linked follow-ups.

Use the standard `report check`, `report build` and `report export` commands after
authoring the article. The immutable exported research bundle can be submitted in a PR.

Analysis receipts retain a frozen record selection and helper source snapshot. Run their
recorded commands from this workspace directory to reproduce the selected analysis.
Refinement replay checks the retained decision and plans without changing them.
