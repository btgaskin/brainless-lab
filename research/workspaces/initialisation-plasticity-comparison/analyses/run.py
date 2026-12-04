"""Execute the four reviewed plans serially, preserving every attempt."""

import json
import platform
import subprocess
import sys
from pathlib import Path

from brainlesslab.backend import runtime_fingerprint
from brainlesslab.evaluation import _jobs, calibration_signature
from brainlesslab.plans import read_plan, resolve
from brainlesslab.records import inspect_record, read_calibration
from brainlesslab.workspaces import attach_record, read_workspace

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]


def main():
    architecture = {"arm64": "Arch.arm64", "x86_64": "Arch.x64"}[platform.machine()]
    runtime = dict(
        requested_backend="cpu",
        actual_arch=architecture,
        runtime_fingerprint=runtime_fingerprint(),
    )
    for path in sorted((ROOT / "plans").glob("*.toml")):
        plan = read_plan(path)
        for ref in read_workspace(ROOT).references:
            if ref.kind != "record":
                continue
            record = ROOT / ref.path
            captured = record / "request.toml"
            if captured.exists() and read_plan(captured) == plan:
                inspection = inspect_record(record)
                if inspection["status"] != "complete" or not inspection["checksums_valid"]:
                    raise RuntimeError(f"Inspect previous attempt before retrying: {record}")
                break
        else:
            resolved = resolve(plan)
            kind = plan.targets[0].composition.task.kind
            calibration = REPOSITORY / "docs/python/qualification/calibrations" / f"cpu-{kind}.json"
            calibrations = read_calibration(calibration)
            signatures = {calibration_signature(t, plan, runtime).id for t in resolved.targets}
            assert signatures <= {c.signature.id for c in calibrations}
            worlds = {j.world_seed for j in _jobs(resolved)}
            assert all(not worlds.intersection(c.trajectory_ids) for c in calibrations)
            print(
                json.dumps(dict(plan=plan.id, status="starting", calibration="matched")), flush=True
            )
            command = [
                sys.executable,
                "-m",
                "brainlesslab",
                "run",
                str(path),
                "--root",
                str(ROOT / "records"),
                "--backend",
                "cpu",
                "--batch-size",
                "128",
                "--memory-budget-mib",
                "256",
                "--cpu-threads",
                "1",
                "--recording",
                "summary",
                "--calibration",
                str(calibration),
                "--input",
                f"comparison/run.py={Path(__file__).resolve()}",
                "--input",
                f"comparison/protocol.md={ROOT / 'notes/protocol.md'}",
            ]
            process = subprocess.run(command, cwd=REPOSITORY, text=True, capture_output=True)
            if process.stderr:
                print(process.stderr, file=sys.stderr, flush=True)
            lines = [line for line in process.stdout.splitlines() if line.startswith('{"record":')]
            if not lines:
                raise RuntimeError(process.stdout + process.stderr)
            receipt = json.loads(lines[-1])
            record = Path(receipt["record"])
            inspection = inspect_record(record)
            assert inspection["checksums_valid"], record
            attach_record(ROOT, record)
            print(json.dumps(receipt), flush=True)
            if process.returncode:
                raise RuntimeError(f"Attempt retained; inspect {record / 'execution.log'}")
            continue
        print(json.dumps(dict(plan=plan.id, status="already-complete")), flush=True)


if __name__ == "__main__":
    main()
