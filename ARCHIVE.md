# Historical implementation

[Version history](site/src/content/docs/legacy.mdx) retains the earlier source revision,
checkout commands, migration details and validation boundary.

The maintained source is `python/src/brainlesslab/`; its version 4 plans live under
`python/plans/`.

Active Python reference fixtures remain unchanged under `test/fixtures/`.
The historical Julia `benchmarks/` and `experiments/` directories and the 19
legacy-only Julia fixtures were removed from `main` HEAD and remain permanently
preserved at Git revision `d0fc756d` (tag `julia-v0.3-final`).

`research/` retains historical plans, tables, source revisions and evidence status.
Historical studies require their declared source revision. The Python rewrite
neither reruns nor promotes them. No accepted contribution directory is changed.

Historical reproduction requires each protocol's declared source revision.
Current development uses the Python CPU and site workflow.

Python records may be inspected without importing the historical runtime.
They do not migrate old protocols or checkpoint state. Use the
[current architecture](docs/python/architecture.md) and
[implementation exercises](docs/python/learning.md) for the successor.
