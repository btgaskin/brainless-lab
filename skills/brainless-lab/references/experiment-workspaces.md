# Experiment workspaces and reports

Use this reference when starting or resuming an investigation, curating its results,
or preparing a report contribution. Read the worktree's `AGENTS.md` for scientific
and Git rules. The maintained [worked example](../../../site/src/content/docs/tutorials/experiment-workspace.mdx)
contains executable commands; the [format reference](../../../site/src/content/docs/reference/experiment-reports.mdx)
defines report and analysis fields.

## Start from the question

Record the question, motivation, controls, independent units and permitted conclusion.
Choose seed partitions before running. Keep plans in `plans/`, observations and
interpretation in ordinary Markdown, and analyses under `analyses/`.

Initialise `research/workspaces/ID` with `workspace init PATH --id ID`. Update the
workspace README's Question, Interpretation and Next action sections as the work
develops. One workspace can hold a sweep, follow-ups, a new model investigation or
several related questions. No programme tree or fixed sequence is required.
The initialiser writes a local `.gitignore` for records and generated report builds.
Counts describe indexed references; plans and notes can be indexed manually when useful.

## Resume with bounded context

Run `workspace status PATH --json` first. It returns counts, the latest 20 references,
unresolved references, unattached attempts and bounded authored text. Read the linked
README or particular plans and receipts when they matter. Do not load complete trial
tables just to discover what was done. Status checks referenced manifest hashes;
`workspace check PATH --json` verifies the original record inventories and plans.

Keep failed and unfinished attempts visible. `run` prints a JSON receipt containing
the destination and lifecycle status. Attach a finalised record with
`workspace attach PATH --record RECORD_PATH`. Attachment preserves the original
record and is idempotent for the same identity, path and manifest hash. A failure is
an execution outcome. Preserve it when retrying deliberately; each new attempt gets
a new record identity.
An active or unfinalised attempt remains visible as unattached; it cannot be attached
before its manifest is finalised. Capture required external inputs with
`run --input NAME=PATH`. The input is copied to its declared location in the captured
source working directory; it cannot overwrite captured source.

Use optional `followup_of`, `uses_calibration` or `reproduces` reference IDs to explain
relationships. A linked reproduction does not create another independent sample.

## Analyse and interpret

Execute analysis separately from report generation. Preserve its source, input
selection, parameters, seeds, actual environment, method, independent unit and
output hashes in an analysis receipt. Report commands validate these declarations;
they never run submitted analysis commands or archived simulation code.

Record observations separately from interpretation and next actions. State failures,
exclusions, uncertainty, calibration status and limitations. If the question changes,
update the authored explanation and create the appropriate new plan.

## Curate the report

Use `report init PATH --id REPORT_ID` to create an ordinary Markdown article and
`report.toml`. Select the supporting runs explicitly and explain why they were selected.
Built-in views display recorded statistics. Use a declared custom raster figure or
CSV table and its analysis receipt for another analysis. Use an explicitly attributed
illustration for imagery that does not report analysis. Do not put executable MDX,
templates, raw HTML or widgets in the article.

Choose retention deliberately. The core carries summaries and declared replication
material. Add full original run-data supplements when trial audit, reanalysis,
debugging or illustration needs them. Retaining compact trial data is usually useful.
Keep irreplaceable inputs whenever a reported result depends on them.

Record what was omitted, why, its exact regeneration procedure and the analyses or
checks that omission prevents. Regenerating an omitted array creates new simulation
output; it does not verify the original array. A manifest cannot establish that
arbitrary analysis code has no undeclared dependencies.

Run `report check DRAFT --json`, then `report build DRAFT`. Inspect the HTML, figures,
captions and evidence statements. A report revision has a hard 25 MiB total cap,
including all submitted files and repeated bytes. If export exceeds the cap, use
its size breakdown to narrow the presentation or optional retention deliberately.
Do not drop required dependencies to make the export fit.

## Prepare sharing

Export to `research/reports/REPORT_ID/vREVISION` with `report export DRAFT --revision N
--output DESTINATION`. Keep local bulky records out of Git. Include all exported
authoring, presentation, core and declared supplement files in the contribution.
Follow the [sharing guide](../../../site/src/content/docs/handbook/share-results.mdx)
when preparing a PR.
For a concise article in the site's Experiments section, continue with
[experiment articles](experiment-articles.md) after validating the exported report.

Describe reproduction capabilities separately: readable report, declared replication
material, retained original analysis inputs, specified rerun and verified execution.
Only an actual linked rerun or reanalysis comparison receipt supports a verified claim.
Publication acceptance remains a human maintainer decision.

## Compare an actual rerun

Use a new execution record for a reproduction attempt. Retain the full original
run-data supplement when independent comparison is required: the core's projected
receipt cannot replace the original trial values and manifest. Extract the supplement
and inspect its `record/` directory.

After deliberately running the retained reproduction procedure, use
`brainlesslab reproduce compare ORIGINAL REPLAY --output FILE --atol 0 --rtol 0`.
Choose and state justified numerical tolerances before comparison. Exact defaults
compare the recorded trial outcomes, summaries and contrasts; identities, seeds,
resolved protocol and calibration policy must agree exactly. The receipt retains
both source hashes and discrepancies.

Keep the comparison receipt with the research history and link it during contribution
review. To include it in a report, add its workspace-relative path to `reproductions`;
select both original and replay records and retain both full run-data supplements.
Export recomputes comparisons from those retained records. Mismatches remain visible.
It establishes the declared numerical comparison only. It does not verify
all trajectories, rerun arbitrary analysis, create another independent result or
accept a scientific claim. The rerun flag is true only when every selected originating
record has a matching receipt and every linked comparison matches. Cyclic reproduction
relationships are rejected. Reanalysis verification is a separate capability.
