# Initial weight scale and homeostatic plasticity

## Question

How does initial recurrent weight scale change the contributions of weight and target
adaptation in Tracking, Pong, CartPole and delayed cue? Personal correspondence with
[Marc Bacvanski](https://www.mbacvanski.xyz/) prompted this exploration.

Read [the fixed protocol](notes/protocol.md) and [the source mapping](notes/source-map.md).
The workspace preserves every plan, attempt, analysis and follow-up decision.

## Interpretation

The study is authored. Scientific execution and interpretation will be recorded as the
exploration progresses. Eight wiring blocks, rather than nodes or ticks, define the sample.

## Next action

Simulation is deferred at the author's request. Complete authoring checks now. When
execution is authorised, verify the separate smoke workspace, then execute the coarse
plans. Check workspace status before resuming and inspect failed attempts before
deliberately retrying them.

## Commands

Run from the repository root after `uv sync --locked --group dev --extra reports`:

```bash
uv run brainlesslab workspace status research/workspaces/initialisation-plasticity --json
uv run python research/workspaces/initialisation-plasticity/analyses/study.py author
uv run brainlesslab workspace check research/workspaces/initialisation-plasticity --json
```

These commands resolve plans and inspect the workspace without simulation. The report
draft records the question, attribution, source mapping and methods. Report build/export
requires selected execution records, so it follows the exploration.

## Commands for later execution

```bash
uv run python research/workspaces/initialisation-plasticity/analyses/study.py run --stage coarse
uv run python research/workspaces/initialisation-plasticity/analyses/study.py analyse --label coarse
uv run python research/workspaces/initialisation-plasticity/analyses/study.py refine --round 1
uv run python research/workspaces/initialisation-plasticity/analyses/study.py run --stage refine1
uv run python research/workspaces/initialisation-plasticity/analyses/study.py analyse --label refine1
uv run python research/workspaces/initialisation-plasticity/analyses/study.py refine --round 2
uv run python research/workspaces/initialisation-plasticity/analyses/study.py run --stage refine2
uv run python research/workspaces/initialisation-plasticity/analyses/study.py analyse --label final
uv run python research/workspaces/initialisation-plasticity/analyses/study.py report --label final
```

`run` invokes the existing captured-source CLI and attaches its original records. It
skips already complete identical plans. A failed earlier attempt requires inspection.
`refine` only authors new plans and records its selections; execution remains explicit.

Expect 896 coarse trial rows per task and 256 rows per two-scale refinement plan.
Retain all cells, native outcome units, pointwise uncertainty and calibration status.
The paired contrast describes this declared task protocol. Freeze-timing questions
remain linked follow-ups.

Use the standard `report check`, `report build` and `report export` commands after
authoring the article. The immutable exported research bundle can be submitted in a PR.

Analysis receipts retain a frozen record selection and helper source snapshot. Run their
recorded commands from this workspace directory to reproduce the selected analysis.
Refinement replay checks the retained decision and plans without changing them.
