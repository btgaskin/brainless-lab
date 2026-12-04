# Experiment articles in the docs

The exported report is the public article, listed automatically at `/research/`.
Keep Research navigation to Articles and Contribute. Drive article grouping, ordering
and cross-study links from publication metadata (`tier`, `display_order`, `summary`,
`related_reports` and `further_work` in `release.json`) rather than hardcoding study
IDs in `ResearchArticles.astro` or `RelatedResearch.astro`. Retain methods and
uncertainty in the article; deterministic reconstitution commands, external archive
links and version metadata belong in the Data and code panel.

An optional overview can synthesise several articles. The first worked example is
`site/src/content/docs/experiments/initialisation-plasticity.mdx`.
The public [sharing guide](../../../site/src/content/docs/handbook/share-results.mdx)
connects report export, article preparation and publication checks.

## Keep each source's role clear

The workspace retains the evolving question, plans, observations and analysis
receipts. The report draft selects and explains that evidence. Export creates an
immutable publication revision. The docs article summarises its findings for readers
and links to that revision. Author the article after the supporting report validates.

Review numerical statements against retained tables or analysis outputs, using the
report to locate them. Explain task scores and adaptation mechanisms on first use.
Separate observed results, interpretation and proposed follow-ups. Publication
checks establish file integrity and rendering; they do not review scientific claims.

For an editorial article correction, edit the MDX and update its date metadata as
appropriate. For changed results, methods or report presentation, export a new
revision first, then review article claims, figure revisions and links together.
An article may intentionally retain an earlier revision when its scope is unchanged.

## Metadata and navigation

Create `site/src/content/docs/experiments/SLUG.mdx` with standard title and
description fields, plus the validated article metadata:

```yaml
experiment_article:
  authors: [Ben Gaskin]
  date: '2026-10-17'
  evidence_state: exploratory
  report: /reports/initialisation-plasticity-comparison/v3/
```

Use the actual credited authors. `date` is the docs edition date, independent of
the execution date; quote ISO dates. After publication, retain `date` and add an
optional `updated` date for a substantive revision. State execution dates in the
methods where useful. Preparing a dated draft does not establish deployment.
`PageTitle.astro` renders authors, dates, evidence state and the report link.
Use the existing evidence vocabulary: planned, exploratory, tuned, frozen,
confirmed, promoted or retired. Publication alone does not change evidence state.

The article list reads exported `title`, `authors`, `summary` (falling back to
`description`), `tier` (`flagship` or `background`) and `display_order`. Give each
report a concise summary of its question or finding, place flagship investigations in
the main list and tag exploratory or earlier pilot studies as `background`. Declare
`related_reports` (`id`, `label`, optional `note` and `revision`) and `further_work`
in the report metadata so `RelatedResearch.astro` renders them automatically without
editing Astro components. An optional overview is an additional reading route; readers
can open the full article directly from the list.
Keep historical entries labelled under History. Link an explicit report revision
so subsequent exports do not silently change the article's supporting evidence.

## Narrative and figures

Choose a small number of findings that form one clear line of inquiry. Explain each
once, with just enough evidence to understand its meaning. Keep secondary contrasts,
full methods, construction history and dense multi-panel figures in the linked
report, or place a short methods note in a collapsed details block. Introduce a
comparison model where it changes the interpretation. The article should remain
understandable without opening the detail, while making that evidence easy to reach.

Lead with the findings and their meaning. Discuss surprising results when they help
explain the investigation; surprise is optional framing. Then explain the motivating question,
comparison, results, uncertainty and next discriminating experiment. Attribute
external prompts in paraphrase with an authorised public reference; keep private
correspondence out of the article. State distinctions between model axes beside
the comparison they affect. Keep detailed tables in the linked report.

Reuse validated figures with their original captions and full-size links:

```mdx
import ReportFigure from '../../../components/ReportFigure.astro';

<ReportFigure report="initialisation-plasticity-comparison" revision={3} view="tracking-contrasts" />
```

The component resolves a named view in the validated publication, uses the shared
figure routes (extracted content-hashed bytes for v1 exports or validated local
`assets/` for v2 exports) and fails the build for a missing report or view.
Choose raster figure views. Preserve their analysis, uncertainty and axis meaning.
Follow [report presentation](report-presentation.md) for chart styling.

## Verify and prepare publication

Run site tests, typecheck and build from `site/`. Inspect the resulting article at
desktop and narrow widths in light and dark themes. Check the byline, headings,
figure loading, full-size links, deterministic reconstitution command, external archive
checksums (when declared) and pinned report/download routes.

Include the complete lightweight `research/reports/ID/vN/` packages in the publication
change (`release.json`, `article.json`, `authoring/`, `assets/`, `spec-bundle/`). For
v2 exports, keep bulky run archives out of Git and pin any optional external archives
in `external_artefacts` by HTTPS URL, byte size and SHA-256. Local ignored run
directories cannot supply a clean checkout. Inspect Git status for untracked
dependencies. Inspect the staged diff and outgoing commit list; keep unrelated
workspace changes separate. Before pushing, build a clean checkout of the intended
commit so ignored records and untracked packages cannot conceal missing dependencies.
Preserve prior immutable report revisions. Report the local preview, commit/push
and deployment outcomes separately, following the user's requested release scope.
