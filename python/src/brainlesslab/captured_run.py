"""Captured-source execution and immutable v3 attempt receipts.

Only the launcher executes code. Inspection treats all recorded files as data.
"""

from __future__ import annotations

import csv
import importlib.metadata
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import tomli_w

from .random import seed_for
from .records import (
    RecordReservation,
    _contained,
    _json,
    _sha,
    _source_bundle,
    reserve_record,
    write_record,
)

_CONTROL = {"record.toml", ".RESERVED", "DONE", "FAILED"}
_STATES = {"prepared", "running", "completed", "failed", "interrupted"}


def _owned(reservation):
    marker = _contained(reservation.path, ".RESERVED")
    if not marker.is_file() or marker.read_text() != reservation.token:
        raise ValueError("record attempt is no longer owned or is already finalised")


def _inventory(root):
    return {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.relative_to(root).as_posix() not in _CONTROL
    }


def _manifest(reservation, state, **details):
    _owned(reservation)
    root = reservation.path
    previous = {}
    if (root / "record.toml").is_file():
        with (root / "record.toml").open("rb") as stream:
            previous = tomllib.load(stream)
    hashes = _inventory(root)
    document = (
        previous
        | {
            "format": "brainlesslab-record",
            "format_version": 3,
            "id": root.name,
            "kind": previous.get("kind", "unresolved"),
            "created_utc": previous.get("created_utc", datetime.now(UTC).isoformat()),
            "updated_utc": datetime.now(UTC).isoformat(),
            "lifecycle": state,
            "artifacts": sorted(hashes),
            "artifact_sha256": hashes,
        }
        | details
    )
    # Atomic replacement prevents readers seeing half of a lifecycle receipt.
    temporary = root / ".manifest-next"
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(tomli_w.dumps(document))
    temporary.replace(root / "record.toml")


def _copy_input(source, destination):
    source = Path(source)
    if source.is_symlink() or any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("captured inputs cannot contain symlinks")
    if source.is_dir():
        shutil.copytree(source, destination)
    elif source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    else:
        raise ValueError("a declared input must exist")


def begin_record(destination, *, submitted_plan, execution, calibrations=(), inputs=None):
    """Reserve and capture; capture errors remain inspectable failed attempts."""
    reservation = reserve_record(destination)
    root = reservation.path
    _manifest(reservation, "prepared")
    try:
        contents = (
            submitted_plan
            if isinstance(submitted_plan, bytes)
            else Path(submitted_plan).read_bytes()
        )
        (root / "submitted-plan.toml").write_bytes(contents)
        _json(root / "execution.json", execution)
        environment = root / "environment"
        environment.mkdir()
        _source_bundle(environment)
        captured = []
        for index, source in enumerate(calibrations):
            name = f"inputs/calibration-{index:04d}"
            _copy_input(source, _contained(root, name))
            captured.append(name)
        named = {}
        for name, source in (inputs or {}).items():
            target = f"inputs/auxiliary/{name}"
            _copy_input(source, _contained(root, target))
            named[name] = target
        _json(root / "inputs.json", {"calibrations": captured, "auxiliary": named})
        (root / "reproduce.py").write_text(
            '"""Rerun with exact captured settings; creates a fresh attempt."""\n'
            "import argparse, json, secrets\n"
            "from datetime import datetime, UTC\n"
            "from pathlib import Path\n"
            "from brainlesslab.captured_run import run_captured_record\n"
            "from brainlesslab.records import begin_record, inspect_record\n"
            "from brainlesslab.specs import ExecutionSpec\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--root', type=Path, default=Path('reproductions'))\n"
            "args = parser.parse_args()\n"
            "record = Path(__file__).resolve().parent\n"
            "execution = ExecutionSpec(**json.loads((record/'execution.json').read_text()))\n"
            "inputs = json.loads((record/'inputs.json').read_text())\n"
            "stamp = datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')\n"
            "attempt = begin_record(args.root/f'reproduction-{stamp}-{secrets.token_hex(4)}',\n"
            "    submitted_plan=record/'submitted-plan.toml', execution=execution,\n"
            "    calibrations=tuple(record/name for name in inputs['calibrations']),\n"
            "    inputs={key:record/name for key,name in inputs['auxiliary'].items()})\n"
            "run_captured_record(attempt)\n"
            "inspection = inspect_record(attempt.path)\n"
            "print(json.dumps({'record':str(attempt.path),'status':inspection['status']}))\n"
            "raise SystemExit(0 if inspection['complete'] else 1)\n",
            encoding="utf-8",
        )
        (root / "REPRODUCE.md").write_text(
            "# Reproduce this attempt\n\n"
            "Extract environment/package-source.zip into a new directory. Install the "
            "captured project with `uv sync --locked` using its declared Python version. "
            "From that source directory, run `uv run python /absolute/path/to/record/"
            "reproduce.py --root new-records`. This uses the exact submitted plan, "
            "execution.json settings and retained calibration inputs. Auxiliary inputs "
            "are retained data; their analysis use must be declared separately.\n\n"
            "A new run is a reproduction attempt, not another independent result. "
            "Runtime and backend qualification are reported separately.\n",
            encoding="utf-8",
        )
        _manifest(reservation, "prepared", captured_sha256=_inventory(root))
    except (Exception, KeyboardInterrupt) as error:
        finalise_record(reservation, error=error)
        raise
    return reservation


def _capture_valid(root, manifest):
    return all(
        _contained(root, name).is_file() and _sha(_contained(root, name)) == expected
        for name, expected in manifest.get("captured_sha256", {}).items()
    ) and bool(manifest.get("captured_sha256"))


def finalise_record(reservation, *, result=None, error=None):
    """Finalise once; the original capture never becomes post-hoc provenance."""
    _owned(reservation)
    root = reservation.path
    with (root / "record.toml").open("rb") as stream:
        manifest = tomllib.load(stream)
    state = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
    details = {}
    if result is not None:
        if not _capture_valid(root, manifest):
            raise ValueError("captured execution inputs changed")
        with tempfile.TemporaryDirectory(prefix="brainlesslab-result-") as temporary:
            stage = write_record(result, Path(temporary) / "result")
            for path in sorted(stage.rglob("*")):
                relative = path.relative_to(stage)
                if not path.is_file() or relative.as_posix() in _CONTROL:
                    continue
                target = root / relative
                if target.exists():
                    if relative.as_posix() in {"request.toml", "resolved.toml"}:
                        if target.read_bytes() != path.read_bytes():
                            raise ValueError(
                                "executed result differs from its resolved launch plan"
                            )
                        continue
                    # Pre-execution source, lock and source receipt are authoritative.
                    if relative.as_posix() not in {
                        "environment/package-source.zip",
                        "environment/uv.lock",
                        "environment/source.json",
                    }:
                        raise FileExistsError("attempt output conflicts with captured inputs")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, target)
        state = "completed" if all(t.status == "completed" for t in result.trials) else "failed"
        details = {
            "kind": result.resolved.request.operation,
            "contract_hash": result.resolved.contract_hash,
            "evidence": result.resolved.request.evidence,
            "trial_status_counts": {
                status: sum(t.status == status for t in result.trials)
                for status in sorted({t.status for t in result.trials})
            },
        }
    if error is not None:
        details["error_type"] = type(error).__name__
        details["error_message"] = str(error).replace(str(root), "<record>")
    _manifest(reservation, state, **details)
    # Check scientific shape without executing recorded source or loading a backend.
    with (root / "record.toml").open("rb") as stream:
        final = tomllib.load(stream)
    inspection = inspect_attempt(root, final)
    if state == "completed" and not inspection["checksums_valid"]:
        _manifest(
            reservation,
            "failed",
            error_type="RecordIntegrityError",
            error_message="new record failed structural validation",
        )
        state = "failed"
    marker = "DONE" if state == "completed" else "FAILED"
    _json(root / marker, {"status": state})
    (root / ".RESERVED").unlink()
    return root


def _semantic_errors(root, manifest):
    errors = []
    if manifest.get("lifecycle") != "completed":
        return errors
    required = {
        "submitted-plan.toml",
        "execution.json",
        "inputs.json",
        "request.toml",
        "resolved.toml",
        "trials.csv",
        "seeds.csv",
        "summary/summary.json",
        "environment/package-source.zip",
        "environment/source.json",
        "environment/uv.lock",
        "environment/runtime.json",
        "environment/environment.json",
    }
    if missing := required - set(manifest["artifacts"]):
        errors.append("missing required artifacts: " + ", ".join(sorted(missing)))
        return errors
    try:
        with (root / "resolved.toml").open("rb") as stream:
            resolved = tomllib.load(stream)
        evaluation = resolved["request"]["evaluation"]
        blocks, trials_per_block = evaluation["blocks"], evaluation["trials_per_block"]
        if (
            type(blocks) is not int
            or type(trials_per_block) is not int
            or blocks < 1
            or trials_per_block < 1
            or blocks * trials_per_block * len(resolved["targets"]) > 1_000_000
        ):
            return ["trial identity coverage exceeds the inspection limit"]
        with (root / "trials.csv").open(newline="", encoding="utf-8") as stream:
            trials = list(csv.DictReader(stream))
        with (root / "seeds.csv").open(newline="", encoding="utf-8") as stream:
            seeds = list(csv.DictReader(stream))
        keys = {(t["target_id"], t["block_id"], t["trial_id"]) for t in trials}
        expected = {
            (target["target"]["id"], str(block), str(trial))
            for target in resolved["targets"]
            for block in range(evaluation["blocks"])
            for trial in range(evaluation["trials_per_block"])
        }
        if keys != expected or len(keys) != len(trials):
            errors.append("trial identities do not cover the resolved plan")
        seed_keys = {(s["target_id"], s["block_id"], s["trial_id"]) for s in seeds}
        if seed_keys != keys:
            errors.append("seed identities do not cover the attempted trials")
        streams = {(s["target_id"], s["block_id"], s["trial_id"], s["stream"]) for s in seeds}
        if len(streams) != len(seeds):
            errors.append("duplicate trial seed streams")
        world = {s[:3] for s in streams if s[3] == "world"}
        if world != keys:
            errors.append("each trial requires its declared world seed")
        targets = {target["target"]["id"]: target["target"] for target in resolved["targets"]}
        by_key = {(t["target_id"], t["block_id"], t["trial_id"]): t for t in trials}
        for seed in seeds:
            key = (seed["target_id"], seed["block_id"], seed["trial_id"])
            trial = by_key.get(key)
            if trial is None:
                continue
            if seed["world_seed"] != trial["world_seed"] or seed["wiring_id"] != trial["wiring_id"]:
                errors.append("seed provenance disagrees with its trial")
                break
            if seed["stream"] == "world":
                target = targets[trial["target_id"]]
                expected_world = seed_for(
                    evaluation["root_seed"],
                    evaluation["seed_partition"],
                    "world",
                    target["pairing_key"],
                    target["composition"]["task"]["kind"],
                    int(trial["block_id"]),
                    int(trial["trial_id"]),
                )
                if seed["seed"] != f"{expected_world:064x}" or seed["seed"] != trial["world_seed"]:
                    errors.append("world seeds disagree with the resolved seed policy")
                    break
        from .records import read_calibration

        calibrations = (
            {record.id for record in read_calibration(root / "calibration.json")}
            if (root / "calibration.json").is_file()
            else set()
        )
        for trial in trials:
            if not trial["key"] or int(trial["scoring_window"]) < 0:
                errors.append("trial outcomes require a key and scoring window")
                break
            for column in ("raw", "normalised"):
                if trial[column] and not math.isfinite(float(trial[column])):
                    errors.append("trial outcome values must be finite or missing")
            if trial["calibration_id"] and trial["calibration_id"] not in calibrations:
                errors.append("trial calibration dependency is missing")
                break
        actual_counts = {
            status: sum(t["status"] == status for t in trials)
            for status in {t["status"] for t in trials}
        }
        if actual_counts != manifest.get("trial_status_counts"):
            errors.append("trial status counts disagree with the manifest")
        if any(t["status"] != "completed" for t in trials):
            errors.append("completed attempt contains unsuccessful trials")
    except (KeyError, TypeError, ValueError, OSError, tomllib.TOMLDecodeError):
        errors.append("scientific record tables or resolved configuration are malformed")
    return errors


def inspect_attempt(root, manifest):
    """Read lifecycle, bytes and scientific structure independently."""
    if manifest.get("format") != "brainlesslab-record" or manifest.get("lifecycle") not in _STATES:
        raise ValueError("unsupported v3 attempt manifest")
    hashes = manifest.get("artifact_sha256", {})
    artifacts = manifest.get("artifacts", [])
    if (
        not isinstance(hashes, dict)
        or len(artifacts) != len(set(artifacts))
        or set(artifacts) != set(hashes)
    ):
        raise ValueError("record artifact inventory does not match its checksums")
    invalid = []
    for name, expected in hashes.items():
        path = _contained(root, name)
        if (
            not isinstance(expected, str)
            or len(expected) != 64
            or any(c not in "0123456789abcdef" for c in expected)
        ):
            raise ValueError("artifact checksum must be a SHA-256 hexadecimal value")
        if not path.is_file() or _sha(path) != expected:
            invalid.append(name)
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    extras = sorted(actual - set(artifacts) - _CONTROL)
    semantic = _semantic_errors(root, manifest) if not invalid else []
    capture_valid = _capture_valid(root, manifest)
    # A failure while capturing can truthfully have no complete capture.
    if manifest.get("captured_sha256") and not capture_valid:
        semantic.append("original captured inputs changed")
    valid = not invalid and not extras and not semantic
    lifecycle = manifest["lifecycle"]
    finalised = not (root / ".RESERVED").exists()
    complete = (
        lifecycle == "completed"
        and (root / "DONE").is_file()
        and not (root / "FAILED").exists()
        and valid
        and finalised
    )
    return {
        "manifest": manifest,
        "checksums_valid": valid,
        "invalid_artifacts": invalid,
        "unlisted_artifacts": extras,
        "semantic_errors": semantic,
        "capture_valid": capture_valid,
        "integrity": "valid" if valid else "corrupt",
        "lifecycle": lifecycle,
        "finalised": finalised,
        "complete": complete,
        "status": "complete"
        if complete
        else lifecycle
        if lifecycle in {"failed", "interrupted"} and finalised
        else "incomplete",
    }


def run_captured_record(reservation):
    """Execute with captured package imports and explicitly selected dependencies."""
    _owned(reservation)
    root = reservation.path.resolve()
    with (root / "record.toml").open("rb") as stream:
        manifest = tomllib.load(stream)
    if not _capture_valid(root, manifest):
        raise ValueError("captured execution inputs changed before launch")
    _manifest(reservation, "running")
    with tempfile.TemporaryDirectory(prefix="brainlesslab-captured-") as temporary:
        source = Path(temporary)
        with zipfile.ZipFile(root / "environment/package-source.zip") as archive:
            for entry in archive.infolist():
                target = _contained(source, entry.filename)
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(entry))
        with (root / "inputs.json").open() as stream:
            auxiliary = json.load(stream)["auxiliary"]
        for name, captured in auxiliary.items():
            destination = _contained(source, name)
            if destination.exists():
                raise ValueError("auxiliary input cannot replace captured project source")
            _copy_input(_contained(root, captured), destination)
        dependencies = [
            str(Path(p).resolve())
            for p in sys.path
            if p and Path(p).name in {"site-packages", "dist-packages"}
        ]
        bootstrap = (
            "import sys,json; "
            "sys.path[:0]=[sys.argv[1]]+json.loads(sys.argv[4]); "
            "from brainlesslab.captured_run import _child; "
            "raise SystemExit(_child(sys.argv[2],sys.argv[3],sys.argv[1]))"
        )
        environment = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        command = [
            sys.executable,
            "-I",
            "-S",
            "-c",
            bootstrap,
            str(source / "python/src"),
            str(root),
            reservation.token,
            json.dumps(dependencies),
        ]
        with (root / "execution.log").open("x", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=source,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
            )
            try:
                process.wait()
            except KeyboardInterrupt:
                process.terminate()
                process.wait()
                raise
        # The child redirects log descriptors before finalising, including C-level writers.
        if (root / ".RESERVED").exists():
            finalise_record(
                reservation,
                error=RuntimeError(
                    f"captured process exited without finalising (exit {process.returncode})"
                ),
            )
    return root


def _freeze_logs():
    sys.stdout.flush()
    sys.stderr.flush()
    descriptor = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
    finally:
        os.close(descriptor)


def _child(directory, token, source):
    root = Path(directory)
    reservation = RecordReservation(root, token)
    try:
        import brainlesslab

        if not Path(brainlesslab.__file__).resolve().is_relative_to(Path(source).resolve()):
            raise RuntimeError("execution imported a live BrainlessLab package")
        _json(
            root / "environment/runtime.json",
            {
                "python_version": platform.python_version(),
                "interpreter": sys.executable,
                "platform": platform.platform(),
                "machine": platform.machine(),
                "package_source": "captured",
                "isolation": "-I -S; explicit dependency paths",
                "dependencies": {
                    d.metadata["Name"]: d.version
                    for d in importlib.metadata.distributions()
                    if d.metadata["Name"]
                },
            },
        )
        from .plans import read_plan, resolve, without_none, write_plan
        from .records import _portable, _portable_mapping, read_calibration
        from .specs import ExecutionSpec

        resolved = resolve(read_plan(root / "submitted-plan.toml"))
        write_plan(resolved.request, root / "request.toml")
        (root / "resolved.toml").write_text(
            tomli_w.dumps(_portable_mapping(without_none(_portable(resolved)))), encoding="utf-8"
        )
        _manifest(
            reservation,
            "running",
            kind=resolved.request.operation,
            contract_hash=resolved.contract_hash,
            evidence=resolved.request.evidence,
        )
        with (root / "execution.json").open() as stream:
            execution = ExecutionSpec(**json.load(stream))
        if execution.backend == "metal" and resolved.request.numerics.dtype != "float32":
            raise ValueError("Metal requires an explicit Float32 plan")
        with (root / "inputs.json").open() as stream:
            inputs = json.load(stream)
        calibrations = tuple(
            record
            for name in inputs["calibrations"]
            for record in read_calibration(_contained(root, name))
        )
        from .evaluation import execute

        result = execute(resolved, execution=execution, calibrations=calibrations)
        # Flush execution logs before their final checksum is captured.
        _freeze_logs()
        finalise_record(reservation, result=result)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(f"brainlesslab: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
        _freeze_logs()
        if (root / ".RESERVED").exists():
            finalise_record(reservation, error=error)
        return 130 if isinstance(error, KeyboardInterrupt) else 1
