# Research workspaces and published reports

This directory holds active Python experiment workspaces (`workspaces/`) and immutable
published report revisions (`reports/`). Generated local run directories remain outside Git.

## Structure

```text
research/
├── workspaces/<workspace-id>/    # Authored plans, notes, analyses and report drafts
├── reports/<report-id>/v<N>/     # Lean format_version = 2 publication revisions
└── catalogue.json                # Legacy historical index (retained for compatibility)
```

## Run and maintain a workspace

Create a workspace, run operation plans into its untracked `records/` directory, and attach
completed records to `workspace.toml`:

```bash
uv sync --locked --extra reports
uv run brainlesslab workspace init research/workspaces/my-study --id my-study
uv run brainlesslab check research/workspaces/my-study/plans/plan.toml
uv run brainlesslab run research/workspaces/my-study/plans/plan.toml \
  --root research/workspaces/my-study/records
uv run brainlesslab workspace attach research/workspaces/my-study \
  --record research/workspaces/my-study/records/RECORD_ID
uv run brainlesslab workspace check research/workspaces/my-study
```

`workspace check` validates manifest hashes and resolves every plan without executing a
simulation. A complete record establishes software execution, not scientific confirmation.

## Author and export a v2 publication

Initialise a report draft, check it, and export an immutable `format_version = 2` revision:

```bash
uv run brainlesslab report init research/workspaces/my-study --id my-study
uv run brainlesslab report check research/workspaces/my-study/reports/my-study
uv run brainlesslab report export research/workspaces/my-study/reports/my-study \
  --revision 1 --output research/reports/my-study/v1
```

A `format_version = 2` publication keeps Git light (at most 5 MiB per local revision, with no
committed `.zip` files, `seeds.csv`, `trials.csv`, `uv.lock` duplicates, or standalone
`index.html`):

- `release.json` — publication metadata (`tier`, `display_order`, `summary`,
  `related_reports`, `further_work`), capabilities, reconstitution specification, local
  artefact checksums, and optional `external_artefacts`.
- `article.json` — rendered article HTML referencing relative `assets/` paths rather than
  inline base64 blobs.
- `authoring/` — `report.toml` and `report.md`.
- `assets/` — lightweight raster figures and CSV tables referenced by the report.
- `spec-bundle/` — `workspace.toml`, `workspace-readme.md`, `REPRODUCE.md`, per-run
  `submitted-plan.toml`, `resolved.toml`, `original-record.toml`, `receipt.json`,
  `summary.json`, optional `calibration.json`, plus declared analysis receipts, analysis
  source scripts, and Markdown notes.

To archive bulk trial tables, seeds and analysis inputs for external hosting (GitHub Releases,
Cloudflare R2, or Zenodo), pass `--external-dir`, `--external-base-url` and
`--external-storage`:

```bash
uv run brainlesslab report export research/workspaces/my-study/reports/my-study \
  --revision 1 --output research/reports/my-study/v1 \
  --external-dir dist/report-archives \
  --external-base-url https://github.com/btgaskin/brainless-lab/releases/download/reports-v1 \
  --external-storage github-release
```

## Verify and deterministically reconstitute

Validate every publication revision locally using the trusted validator (including HTTPS
checksum verification for any pinned `external_artefacts`):

```bash
uv run --locked --extra reports python -m brainlesslab.publications check \
  --verify-external research/reports
```

Re-execute every declared plan in a v2 publication and compare reconstituted summaries against
the pinned `spec-bundle/runs/*/summary.json`:

```bash
uv run brainlesslab report reconstitute research/reports/my-study/v1 \
  --output reconstituted-my-study --verify-only
uv run brainlesslab report reconstitute research/reports/my-study/v1 \
  --output reconstituted-my-study
```

`--verify-only` checks that every submitted plan parses and resolves without running a
simulation. Full reconstitution executes each declared plan into `reconstituted-my-study/records/`
and writes `reconstitution-receipt.json`. A reconstitution run checks numerical reproducibility;
it is not an additional independent sample.

## Governance

- Only a human maintainer accepts research contributions by reviewing and merging a pull request.
- Accepted publication revisions are immutable; submit a new `vN` revision for corrections.
- Neither submitted analysis scripts nor archived source code executes during publication checks.
- Earlier Julia records and historical experiment specifications remain addressable at their
  declared Git revisions; see [version history](../site/src/content/docs/legacy.mdx).
