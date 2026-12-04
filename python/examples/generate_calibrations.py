"""Freeze fresh task nulls after conformance, using separate backend processes."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path


def _resolve_dtype(backend: str, explicit: str | None) -> str:
    if explicit is None:
        return "float32" if backend == "metal" else "float64"
    if backend == "metal" and explicit != "float32":
        raise ValueError("Metal calibrations require --dtype float32")
    return explicit


def worker(args: argparse.Namespace) -> None:
    from brainlesslab import ExecutionSpec, NumericalPolicy, TaskSpec, calibrate
    from brainlesslab.records import write_record

    dtype = _resolve_dtype(args.worker, args.dtype)
    execution = ExecutionSpec(backend=args.worker, batch_size=128, noise_tile_frames=512)
    numerics = NumericalPolicy(dtype=dtype)
    receipt = []
    for task in ("tracking", "pong", "cartpole_plank_easy"):
        result = calibrate(TaskSpec(task), root_seed=91337, numerics=numerics, execution=execution)
        path = write_record(result, args.destination / f"{args.worker}-{task}")
        calibration = next(c for c in result.calibrations if c.signature.task == task)
        receipt.append(
            {
                "task": task,
                "backend": args.worker,
                "dtype": numerics.dtype,
                "architecture": calibration.signature.architecture,
                "machine": platform.machine(),
                "platform": platform.platform(),
                "runtime_fingerprint": calibration.signature.runtime_fingerprint,
                "record": path.name,
                "calibration_id": calibration.id,
                "null_mean": calibration.null_mean,
                "null_interval": calibration.null_interval,
                "trajectories": len(calibration.trial_scores),
                "timings": dict(result.timings),
            }
        )
        print(json.dumps(receipt[-1]), flush=True)
    (args.destination / f"{args.worker}-receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--backends", nargs="+", choices=("cpu", "metal", "cuda"), default=["cpu"])
    parser.add_argument("--dtype", choices=("float64", "float32"))
    parser.add_argument("--worker", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    if args.worker:
        try:
            _resolve_dtype(args.worker, args.dtype)
        except ValueError as error:
            parser.error(str(error))
        worker(args)
        return
    for backend in args.backends:
        try:
            _resolve_dtype(backend, args.dtype)
        except ValueError as error:
            parser.error(str(error))
    args.destination.mkdir(parents=True, exist_ok=False)
    for backend in args.backends:
        command = [
            sys.executable,
            __file__,
            str(args.destination),
            "--worker",
            backend,
            "--dtype",
            _resolve_dtype(backend, args.dtype),
        ]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
