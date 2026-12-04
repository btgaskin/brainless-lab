# Implementation qualification

This directory records software qualification receipts and runbooks for BrainlessLab.
Qualification receipts establish software behaviour on the measured host, backend, and
numerical policy. They do not qualify unmeasured machines, promote historical studies,
or establish biological validity.

## Platform qualification status

Each CPU architecture and GPU backend requires an explicit passed receipt. Configured CI
workflows alone do not constitute a passed qualification receipt.

| Platform target | Precision | Status | Evidence |
| --- | --- | --- | --- |
| `macos-arm64-cpu` | `float64` | Local receipt recorded (7 October 2026) | [software.json](software.json), [cpu-calibration-receipt.json](cpu-calibration-receipt.json) |
| `macos-arm64-metal` | `float32` | Local receipt recorded (7 October 2026) | [backend-conformance.json](backend-conformance.json), [metal-calibration-receipt.json](metal-calibration-receipt.json) |
| `linux-x64-cpu` | `float64` | Implemented; CI job configured, receipt pending | `.github/workflows/python.yml` |
| `windows-x64-cpu` | `float64` | Implemented; CI job configured, receipt pending | `.github/workflows/python.yml` |
| `linux-x64-cuda-float64` | `float64` | Implemented; qualification pending GPU receipt | `.github/workflows/qualify-cuda.yml` |
| `linux-x64-cuda-float32` | `float32` | Implemented; qualification pending GPU receipt | `.github/workflows/qualify-cuda.yml` |

## Recorded macOS arm64 receipts

The checked-in receipts describe the Python rewrite verified on 7 October 2026. The host
was macOS arm64 with Python 3.12.13 and Quadrants 1.3.3, build `00423caa`, LLVM 22.1.0.

| Check | Result | Receipt |
| --- | --- | --- |
| CPU64 package suite | 182 tests passed, including an installed wheel | [software.json](software.json) |
| Ruff and Pyright | Lint and formatting passed; no type errors or warnings | [software.json](software.json) |
| CPU32 versus Metal32 | 637 snapshots; maximum absolute difference 0.00000190735 | [backend-conformance.json](backend-conformance.json) |
| Fused reference controllers | Exact state and frame-ledger parity for 55 policies and 27 staged failures on Metal32 | [software.json](software.json) |
| Both core plans | 32 completed, calibrated trials and four paired contrasts per node | [runtime.json](runtime.json) |
| Sparse-event decoding | Two independent wiring blocks per node; six results per node | [runtime.json](runtime.json) |
| Capacity authoring | All 64 plans per node resolved; trajectories were not executed | [runtime.json](runtime.json) |
| Recorded website | Eight tests, type check and 58-page build passed; desktop and phone inspection completed | [software.json](software.json) |

Falandays tests compare independent equations and the three unchanged 40-step reference
fixtures. The authors-source fixture is an independent transcription, not an
author-produced artefact. These checks preserve the declared trajectory boundary;
they do not transfer historical behavioural evidence. SORN has its own independent
equation and state-transition checks.

Backend conformance covers short injected trajectories, reset, frozen adaptation,
inactive slots and all ten task families. Float comparisons use default tolerances of
`2e-5` for `float32` and `1e-12` for `float64`. Integer and declared discrete states use
exact comparison. Conformance does not establish long-run bit equality. Metal does not
support the compiler's out-of-bounds checking mode; host validation and parity checks
remain active.

The runtime decoder check uses 16 fit, eight validation and eight evaluation trials per
block. This is a bounded software diagnostic. The default research diagnostic retains
256/128/256 whole-trial splits. Neither check establishes learning or cognition.
Output names in `runtime.json` identify local verification artefacts, which are not
bundled here. Fresh runs write their own complete records.

## Task null calibrations

The [CPU receipt](cpu-calibration-receipt.json) and
[Metal receipt](metal-calibration-receipt.json) each cover Tracking, Pong and
CartPole. Each frozen calibration contains 1,024 unique independent trajectories.
The three CPU sets contain 3,072 mutually disjoint world identities. Core evaluation
worlds are also disjoint from those calibration worlds.

Full scores, identities, uncertainty and content hashes are retained in
[`calibrations/`](calibrations/). The signature binds task defaults, timing, numerical
policy, backend, runtime build and relevant source hashes. Reuse is accepted only when
these values match. Other platforms, backends, or changed world code require fresh
calibration.

Run the core CPU plan with these records when the signature matches:

```bash
uv run brainlesslab run python/plans/falandays-core.toml --root records \
  --calibration docs/python/qualification/calibrations/cpu-tracking.json \
  --calibration docs/python/qualification/calibrations/cpu-pong.json \
  --calibration docs/python/qualification/calibrations/cpu-cartpole_plank_easy.json
```

Use `python/plans/sorn-core.toml` for SORN. Both plans share declared world streams
with their task nulls. A complete record retains raw and signed null-adjusted outcomes.
It remains development evidence.

## Compilation and timing

The [profile receipt](backend-profile.json) separates a cold cache, a warm cache in
a new process and warm execution for an eight-world, 256-node Falandays probe.
Both backends retained the same kernel count when runtime scalars and dimensions
changed. Changing a declared static mode added exactly one compiled specialisation.

Background processes were observed and the diagnostic opt-in was recorded. These
wall times are not a reliable CPU/GPU throughput comparison. No fixed speedup is
claimed. Use the [profiling exercises](../learning.md) for a controlled measurement.

The maintained engine has 5,185 nonblank Python lines in 19 modules. The earlier implementation's
`src/` and `ext/` contained 38,273 nonblank lines in 97 files: an 86.5% reduction.
The new capability scope is narrower. This is not feature equivalence or a measure
of algorithmic speed. [ARCHIVE.md](../../../ARCHIVE.md) locates the complete predecessor.

## Platform qualification runbooks

Use `python/examples/qualify_platform.py` to emit a standardised
`brainlesslab-platform-qualification` receipt (`version: 1`) on any supported host.
Run GPU jobs serially so driver contention does not invalidate conformance or timings.

### Linux x64 CPU (`float64`)

Question: Does the locked Python package pass CPU64 equations, runtime checks, wheel
installation, and smoke simulation on Linux x64?

```bash
uv sync --locked --group dev --extra reports --python 3.12
uv build
uv run pytest -m "not metal and not cuda"
uv run ruff check python
uv run ruff format --check python
uv run pyright
uv run python python/examples/qualify_platform.py \
  --backend cpu --dtype float64 --skip-pytest \
  --wheel dist/brainlesslab-*.whl \
  --output artifacts/qualification-receipt-linux-x64-cpu.json
```

Expected output: all non-GPU tests pass and the receipt JSON reports `"status": "passed"`,
`"target": "linux-x64-cpu"`, and `"actual_arch": "Arch.x64"`.
Permitted conclusion: software behaviour is verified on that Linux x64 CPU environment.
Next step: generate Linux x64 task null calibrations if you intend to normalise scores on
that platform.

### Windows x64 CPU (`float64`)

Question: Does the locked Python package pass CPU64 equations, runtime checks, wheel
installation, and smoke simulation on Windows x64?

```powershell
uv sync --locked --group dev --extra reports --python 3.12
uv build
$wheel = (Get-Item dist\brainlesslab-*.whl).FullName
$env:BRAINLESSLAB_TEST_WHEEL = $wheel
uv run pytest -m "not metal and not cuda"
uv run ruff check python
uv run ruff format --check python
uv run pyright
uv run python python/examples/qualify_platform.py `
  --backend cpu --dtype float64 --skip-pytest `
  --wheel $wheel `
  --output artifacts\qualification-receipt-windows-x64-cpu.json
```

Expected output: all non-GPU tests pass and the receipt JSON reports `"status": "passed"`,
`"target": "windows-x64-cpu"`, and a non-empty `runtime_fingerprint` that includes
Quadrants Windows `.dll` and `.pyd` binaries.
Permitted conclusion: software behaviour is verified on that Windows x64 CPU environment.
Next step: retain the receipt alongside the workflow run or generate Windows x64 task
null calibrations.

### macOS arm64 CPU (`float64`) and Metal (`float32`)

Question: Do CPU64, Metal32 conformance, and fused controller checks pass on Apple
Silicon?

```bash
uv sync --locked --group dev --extra reports --python 3.12
uv build
BRAINLESSLAB_TEST_WHEEL=dist/brainlesslab-0.4.0-py3-none-any.whl uv run pytest -m "not cuda"
uv run ruff check python
uv run ruff format --check python
uv run pyright
uv run python python/examples/qualify_backends.py fresh-conformance \
  --reference cpu --target metal --dtype float32
uv run python python/examples/qualify_platform.py \
  --backend metal --dtype float32 --skip-pytest --run-conformance \
  --output artifacts/qualification-receipt-macos-arm64-metal.json
```

Expected output: `fresh-conformance/receipt.json` reports `"status": "passed"` within
`2e-5` tolerance and the platform receipt reports `"target": "macos-arm64-metal"`.
Metal requires `float32`; requesting `float64` on Metal fails explicitly.
Permitted conclusion: software conformance holds for short deterministic tapes on that
Apple Silicon host.

### Linux x64 CUDA (`float64` and `float32`)

**Status:** CUDA support is implemented in `ExecutionSpec`, `backend.py`,
`CalibrationSignature`, `qualify_backends.py`, `profile_backend.py`,
`generate_calibrations.py`, `qualify_platform.py`, and `.github/workflows/qualify-cuda.yml`.
Qualification remains pending an actual GPU receipt recorded on a CUDA host.

Question: Do CUDA `float64` (`data64` extension) and CUDA `float32` match CPU reference
trajectories, pass fused controller parity, and produce valid task null calibrations on a
Linux x64 NVIDIA host?

```bash
uv sync --locked --group dev --extra reports --python 3.12
uv build
BRAINLESSLAB_REQUIRE_CUDA=1 uv run pytest -m cuda
uv run python python/examples/qualify_backends.py artifacts/conformance-cuda-float64 \
  --reference cpu --target cuda --dtype float64
uv run python python/examples/qualify_backends.py artifacts/conformance-cuda-float32 \
  --reference cpu --target cuda --dtype float32
uv run python python/examples/generate_calibrations.py artifacts/calibrations-cuda-float64 \
  --backends cuda --dtype float64
uv run python python/examples/generate_calibrations.py artifacts/calibrations-cuda-float32 \
  --backends cuda --dtype float32
uv run python python/examples/qualify_platform.py \
  --backend cuda --dtype float64 --skip-pytest \
  --output artifacts/qualification-receipt-linux-x64-cuda-float64.json
uv run python python/examples/qualify_platform.py \
  --backend cuda --dtype float32 --skip-pytest \
  --output artifacts/qualification-receipt-linux-x64-cuda-float32.json
```

Expected output:

- `pytest -m cuda` passes fused controller parity in both `float64` and `float32`.
- `conformance-cuda-float64/receipt.json` passes within `1e-12` tolerance and
  `conformance-cuda-float32/receipt.json` passes within `2e-5` tolerance.
- Both platform receipts record `"actual_arch": "Arch.cuda"`, `runtime_fingerprint`, and
  diagnostic `cuda_device` metadata when exposed by Quadrants.
- Both calibration directories contain 1,024 independent null trajectories per task.

Permitted conclusion: once these receipts pass on a measured GPU host, CUDA software
qualification is established for that host, driver, and Quadrants build. You can also
trigger the same serial sequence through the manual `.github/workflows/qualify-cuda.yml`
workflow on a self-hosted CUDA runner.

Follow [the architecture](../architecture.md) for responsibility boundaries and
[the upstream reproduction](../upstream/README.md) for the isolated Quadrants issue.
