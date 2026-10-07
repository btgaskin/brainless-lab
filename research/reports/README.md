# Published experiment reports

Submit new immutable revisions under `REPORT_ID/vN/`, with a positive integer
revision and a lowercase kebab-case report ID. Use `brainlesslab report export`
to prepare the directory. The total submitted revision, including duplicated
files and archives, must be at most 25 MiB.

Each revision includes its authoring sources, `article.json`, standalone
`index.html`, `core.zip`, declared supplements and `release.json`. The manifest
inventories every file except itself. The trusted renderer regenerates the
presentation from the package's retained inputs before accepting its HTML.

Only a human maintainer accepts a contribution by reviewing and merging its PR.
Acceptance does not establish a successful simulation rerun or scientific
confirmation. Existing accepted directories remain unchanged; publish a new
revision for corrections.

The report-only PR job reads submitted files as data and uses the validator and
locked dependencies from the base revision. New renderer or schema support must
land before reports that require it. Neither submitted analysis code nor archived
simulation source runs during publication checks.

The existing Astro/Starlight and Cloudflare Pages site serves articles at
`/reports/REPORT_ID/vN/`, latest-revision links at `/reports/REPORT_ID/`, and
declared HTML, ZIP and manifest downloads at `/report-downloads/REPORT_ID/vN/`.
Authoring sources do not become independent public site assets. The catalogue
and Pagefind search show the latest revision by default; older revision URLs
remain available.

See the maintained [sharing guide](../../site/src/content/docs/handbook/share-results.mdx)
for the commands, retention decisions and review checks.
