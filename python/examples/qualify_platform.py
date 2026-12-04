"""Emit a standardised cross-platform software qualification receipt.

This script records host environment metadata, git revision, runtime
initialisation, a bounded smoke simulation, optional pytest execution, and
optional cross-backend conformance on one host and numerical policy. It
establishes software behaviour on the measured host only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLES_DIR.parents[1]


def _normalise_system(system: str) -> str:
    lowered = system.lower()
    if lowered == "darwin":
        return "macos"
    if lowered.startswith("linux"):
        return "linux"
    if lowered.startswith("win"):
        return "windows"
    return lowered


def _normalise_arch(machine: str) -> str:
    lowered = machine.lower()
    if lowered in ("x86_64", "amd64"):
        return "x64"
    if lowered in ("arm64", "aarch64"):
        return "arm64"
    return lowered


def platform_target(system: str, machine: str, backend: str, dtype: str) -> str:
    os_tag = _normalise_system(system)
    arch_tag = _normalise_arch(machine)
    if backend == "cuda":
        return f"{os_tag}-{arch_tag}-cuda-{dtype}"
    if backend == "metal":
        return f"{os_tag}-{arch_tag}-metal"
    if dtype == "float64":
        return f"{os_tag}-{arch_tag}-cpu"
    return f"{os_tag}-{arch_tag}-cpu-{dtype}"


def git_revision() -> dict[str, object]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return {"status": "captured", "commit": commit, "dirty": bool(status)}
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "unavailable", "diagnostic": f"{type(error).__name__}: {error}"}


def wheel_metadata(wheel: Path | None) -> dict[str, object]:
    if wheel is None:
        return {"status": "not_provided"}
    resolved = wheel.resolve()
    if not resolved.is_file():
        return {"status": "failed", "path": str(resolved), "error": "wheel file not found"}
    return {
        "status": "recorded",
        "filename": resolved.name,
        "size_bytes": resolved.stat().st_size,
        "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(),
    }


def run_pytest(backend: str, wheel: Path | None) -> dict[str, object]:
    marker = (
        "not metal and not cuda" if backend == "cpu" else "metal" if backend == "metal" else "cuda"
    )
    env = os.environ.copy()
    if wheel is not None:
        env["BRAINLESSLAB_TEST_WHEEL"] = str(wheel.resolve())
    if backend == "cuda":
        env["BRAINLESSLAB_REQUIRE_CUDA"] = "1"
    command = [sys.executable, "-m", "pytest", "-m", marker]
    run = subprocess.run(command, cwd=REPO_ROOT, env=env, capture_output=True, text=True)
    summary_line = next(
        (line.strip() for line in reversed(run.stdout.splitlines()) if line.strip()),
        "",
    )
    return {
        "status": "passed" if run.returncode == 0 else "failed",
        "marker_expression": marker,
        "returncode": run.returncode,
        "summary": summary_line,
    }


def run_conformance(backend: str, dtype: str) -> dict[str, object]:
    if backend == "cpu":
        return {"status": "skipped", "reason": "cpu is the reference backend"}
    with tempfile.TemporaryDirectory(prefix="brainlesslab-conformance-") as temp_dir:
        destination = Path(temp_dir) / "conformance"
        command = [
            sys.executable,
            str(EXAMPLES_DIR / "qualify_backends.py"),
            str(destination),
            "--reference",
            "cpu",
            "--target",
            backend,
            "--dtype",
            dtype,
        ]
        run = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
        receipt_path = destination / "receipt.json"
        if run.returncode == 0 and receipt_path.is_file():
            payload = json.loads(receipt_path.read_text())
            return {
                "status": payload.get("status", "passed"),
                "reference": payload.get("reference"),
                "target": payload.get("target"),
                "dtype": payload.get("dtype"),
                "snapshots": payload.get("snapshots"),
                "rtol": payload.get("rtol"),
                "atol": payload.get("atol"),
                "maximum_absolute_difference": payload.get("maximum_absolute_difference"),
            }
        return {
            "status": "failed",
            "returncode": run.returncode,
            "stderr_tail": run.stderr.splitlines()[-10:],
        }


def run_runtime_smoke(backend: str, dtype: str) -> tuple[dict[str, object], dict[str, object]]:
    import brainlesslab
    from brainlesslab.backend import initialise
    from brainlesslab.evaluation import simulate
    from brainlesslab.specs import (
        CompositionSpec,
        EvaluationSpec,
        ExecutionSpec,
        NodeSpec,
        NumericalPolicy,
        TaskSpec,
    )

    with tempfile.TemporaryDirectory(prefix="brainlesslab-qualify-cache-") as cache_dir:
        previous_cache = os.environ.get("BRAINLESSLAB_CACHE_DIR")
        os.environ["BRAINLESSLAB_CACHE_DIR"] = cache_dir
        try:
            execution = ExecutionSpec(backend=backend, batch_size=1, cache=False)
            numerics = NumericalPolicy(dtype=dtype)
            runtime = initialise(execution, numerics)
            result = simulate(
                CompositionSpec(NodeSpec("falandays"), TaskSpec("delayed_cue"), count=8),
                evaluation=EvaluationSpec(blocks=1, trials_per_block=1, root_seed=17),
                numerics=numerics,
                execution=execution,
            )
        finally:
            if previous_cache is None:
                os.environ.pop("BRAINLESSLAB_CACHE_DIR", None)
            else:
                os.environ["BRAINLESSLAB_CACHE_DIR"] = previous_cache

    trial = result.trials[0]
    smoke_passed = trial.status == "completed" and trial.outcome.raw is not None
    environment: dict[str, object] = {
        "system": platform.system(),
        "machine": platform.machine(),
        "arch_normalised": _normalise_arch(platform.machine()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "python_build": list(platform.python_build()),
        "logical_cpu_count": os.cpu_count(),
        "package_version": brainlesslab.__version__,
        "quadrants_version": runtime.get("quadrants_version"),
        "numpy_version": importlib.metadata.version("numpy"),
        "requested_backend": runtime.get("requested_backend"),
        "actual_arch": runtime.get("actual_arch"),
        "dtype": runtime.get("dtype"),
        "fast_math": runtime.get("fast_math"),
        "runtime_fingerprint": runtime.get("runtime_fingerprint"),
    }
    if "cuda_device" in runtime:
        environment["cuda_device"] = runtime["cuda_device"]

    checks = {
        "runtime_initialisation": {
            "status": "passed",
            "requested_backend": runtime.get("requested_backend"),
            "actual_arch": runtime.get("actual_arch"),
            "dtype": runtime.get("dtype"),
        },
        "smoke_simulation": {
            "status": "passed" if smoke_passed else "failed",
            "task": "delayed_cue",
            "node": "falandays",
            "count": 8,
            "trial_status": trial.status,
            "completed_ticks": trial.completed_ticks,
            "raw_outcome": trial.outcome.raw,
        },
    }
    return environment, checks


def parser_for() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "metal", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float64", "float32"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-conformance", action="store_true")
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--skip-pytest", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = parser_for()
    args = parser.parse_args(argv)
    dtype = args.dtype or ("float32" if args.backend == "metal" else "float64")
    if args.backend == "metal" and dtype != "float32":
        parser.error("Metal qualification requires --dtype float32")

    checks: dict[str, dict[str, object]] = {}
    checks["wheel"] = wheel_metadata(args.wheel)
    if args.skip_pytest:
        checks["pytest"] = {"status": "skipped", "reason": "skipped by --skip-pytest"}
    else:
        checks["pytest"] = run_pytest(args.backend, args.wheel)

    if args.run_conformance:
        checks["backend_conformance"] = run_conformance(args.backend, dtype)
    else:
        checks["backend_conformance"] = {
            "status": "skipped",
            "reason": "pass --run-conformance to run cross-backend conformance",
        }

    try:
        environment, runtime_checks = run_runtime_smoke(args.backend, dtype)
        checks.update(runtime_checks)
    except Exception as error:
        environment = {
            "system": platform.system(),
            "machine": platform.machine(),
            "arch_normalised": _normalise_arch(platform.machine()),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "requested_backend": args.backend,
            "dtype": dtype,
        }
        checks["runtime_initialisation"] = {
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
        }
        checks["smoke_simulation"] = {
            "status": "skipped",
            "reason": "runtime initialisation failed",
        }

    failed = any(entry.get("status") == "failed" for entry in checks.values())
    receipt = {
        "format": "brainlesslab-platform-qualification",
        "version": 1,
        "target": platform_target(platform.system(), platform.machine(), args.backend, dtype),
        "status": "failed" if failed else "passed",
        "generated_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "git_revision": git_revision(),
        "environment": environment,
        "checks": checks,
        "limits": [
            "This receipt records software checks on one host, backend, and numerical policy.",
            "It does not qualify unmeasured machines, operating systems, or driver stacks.",
            (
                "It does not establish long-run cross-backend bit equality, "
                "biological validity, or confirmed study evidence."
            ),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(args.output)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
