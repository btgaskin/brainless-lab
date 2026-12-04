# Published experiment reports

Submit new immutable revisions under `REPORT_ID/vN/`, with a positive integer revision and a
lowercase kebab-case report ID. Use `brainlesslab report export` to prepare the directory.

New revisions use `format_version = 2` (`renderer_version = 3`). Local Git artefacts must stay
within 5 MiB per revision and cannot contain `.zip` archives, `seeds.csv`, `trials.csv`,
`package-source.zip`, `uv.lock`, or committed standalone `index.html`.

Each v2 revision contains:

- `release.json` — manifest, presentation metadata, capabilities, reconstitution spec, local
  SHA-256 inventory and optional pinned `external_artefacts`;
- `article.json` — trusted rendered article referencing relative `assets/` paths;
- `authoring/` — `report.toml` and `report.md`;
- `assets/` — raster figures and CSV tables;
- `spec-bundle/` — workspace index, `REPRODUCE.md`, per-run submitted plans, resolved configs,
  original record manifests, receipts, summaries, optional calibrations, analysis receipts and
  scripts, and declared notes.

Standalone offline HTML is generated on demand via `brainlesslab.reports.render_standalone_html`
or during the website build. Bulk tables and seeds can be regenerated locally with
`brainlesslab report reconstitute` or pinned via HTTPS `external_artefacts`.

Only a human maintainer accepts a contribution by reviewing and merging its pull request.
Acceptance does not establish a successful simulation rerun or scientific confirmation.
Existing accepted directories remain unchanged; publish a new revision for corrections.

The report pull-request workflow reads submitted files as data and validates them with the
trusted validator from the base revision, including `--verify-external` for any pinned external
archives. Neither submitted analysis scripts nor archived simulation code executes during
publication checks.

See [research/README.md](../README.md) and the maintained
[sharing guide](../../site/src/content/docs/handbook/share-results.mdx) for commands and
review checks.
