"""Serial cross-backend conformance over injected models and all task families.

This checks one software workload between a reference backend (default CPU) and
a target backend (Metal or CUDA) at a matched numerical precision. It does not
promise cross-backend long-run bit equality, biological validity or
qualification of machines not measured.
"""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

DEFAULT_TOLERANCES = {
    "float32": (2e-5, 2e-5),
    "float64": (1e-12, 1e-12),
}


def worker(backend: str, dtype: str, destination: Path) -> None:
    import quadrants as qd
    from brainlesslab.backend import initialise
    from brainlesslab.models import falandays, sorn
    from brainlesslab.specs import TASKS, ExecutionSpec, NumericalPolicy, TaskSpec
    from brainlesslab.tasks import TaskBatch, prepare

    runtime = initialise(ExecutionSpec(backend=backend), NumericalPolicy(dtype=dtype))
    host_float = np.float64 if dtype == "float64" else np.float32
    qd_float = qd.f64 if dtype == "float64" else qd.f32

    def upload(value, integer=False):
        host = np.asarray(value, dtype=np.int32 if integer else host_float)
        device = qd.ndarray(qd.i32 if integer else qd_float, host.shape)
        device.from_numpy(host)
        return device

    values = {}
    active = upload([1, 0], True)
    inputs, noise = upload(np.zeros((2, 3))), upload(np.zeros((2, 12)))
    for name, module, config in (
        ("falandays", falandays, falandays.FalandaysConfig(drive="oosawa", membrane_noise=0.05)),
        ("sorn", sorn, sorn.SORNConfig(p_ee=0.4)),
    ):
        initial = module.construct(config, 12, 3, 2, np.random.Generator(np.random.Philox(714)))
        model = module.ModelBatch([initial, initial], dtype=dtype)
        rng = np.random.Generator(np.random.Philox(281))
        for frame in range(12):
            inputs.from_numpy(rng.uniform(-0.2, 1.7, (2, 3)).astype(host_float))
            noise.from_numpy(rng.standard_normal((2, 12)).astype(host_float))
            if frame == 6:
                model.freeze_weights(active)
            model.step(inputs, noise, active)
            for key, value in model.snapshot().items():
                values[f"{name}/{frame}/{key}"] = value
        model.reset(active)
        for key, value in model.snapshot().items():
            values[f"{name}/reset/{key}"] = value
    task_active, effectors = upload([1, 0], True), upload([[0.75, 0.125], [0.3, 0.6]])
    for name in TASKS:
        initial = prepare(
            TaskSpec(name),
            np.random.Generator(np.random.Philox(817)),
            horizon=None if name not in TASKS[:3] else 96,
        )
        task = TaskBatch([initial, initial], dtype=dtype)
        horizon = 32 if name in TASKS[:3] else initial.definition.default_horizon
        for _tick in range(horizon):
            for frame in range(1, task.definition.neural_frames + 1):
                task.encode(frame, task_active)
                task.accumulate(effectors, frame, task_active)
            task.advance(effectors, task_active)
        for key, value in task.snapshot().items():
            values[f"{name}/world/{key}"] = value
    qd.sync()
    np.savez_compressed(destination / f"{backend}.npz", **values)
    (destination / f"{backend}.json").write_text(json.dumps(runtime, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--reference", choices=("cpu",), default="cpu")
    parser.add_argument("--target", choices=("metal", "cuda"), default="metal")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--atol", type=float)
    parser.add_argument("--worker", choices=("cpu", "metal", "cuda"))
    args = parser.parse_args()
    if args.worker:
        if args.worker == "metal" and args.dtype != "float32":
            parser.error("Metal qualification requires --dtype float32")
        worker(args.worker, args.dtype, args.destination)
        return
    if args.target == "metal" and args.dtype != "float32":
        parser.error("Metal qualification requires --dtype float32")
    if args.reference == args.target:
        parser.error("--reference and --target must be distinct backends")
    default_rtol, default_atol = DEFAULT_TOLERANCES[args.dtype]
    rtol = default_rtol if args.rtol is None else args.rtol
    atol = default_atol if args.atol is None else args.atol

    args.destination.mkdir(parents=True, exist_ok=False)
    for backend in (args.reference, args.target):
        result = subprocess.run(
            [
                sys.executable,
                __file__,
                str(args.destination),
                "--worker",
                backend,
                "--dtype",
                args.dtype,
            ],
            capture_output=True,
            text=True,
        )
        (args.destination / f"{backend}.stdout.txt").write_text(result.stdout)
        (args.destination / f"{backend}.stderr.txt").write_text(result.stderr)
        if result.returncode:
            raise RuntimeError(f"{backend} qualification failed; inspect saved process logs")

    reference = np.load(args.destination / f"{args.reference}.npz")
    target = np.load(args.destination / f"{args.target}.npz")
    reference_runtime = json.loads((args.destination / f"{args.reference}.json").read_text())
    target_runtime = json.loads((args.destination / f"{args.target}.json").read_text())

    if set(reference.files) != set(target.files):
        raise AssertionError("backend snapshot inventories differ")
    maximum = 0.0
    for key in reference.files:
        a, b = reference[key], target[key]
        if np.issubdtype(a.dtype, np.integer) or key.endswith(
            ("/spikes", "/activity", "/x", "/y", "/prev_x", "/prev_y")
        ):
            # x/y are neural arrays here; physical x is also expected identical
            # for this fixed short action tape, unless numeric tolerances apply.
            if "/world/" not in key or np.issubdtype(a.dtype, np.integer):
                np.testing.assert_array_equal(a, b, err_msg=key)
                continue
        np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True, err_msg=key)
        finite = np.isfinite(a) & np.isfinite(b)
        if np.any(finite):
            maximum = max(maximum, float(np.max(np.abs(a[finite] - b[finite]))))

    environment = {
        "system": platform.system(),
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "quadrants": target_runtime.get("quadrants_version"),
        "runtime_fingerprint": target_runtime.get("runtime_fingerprint"),
        "reference_backend": args.reference,
        "target_backend": args.target,
        "reference_arch": reference_runtime.get("actual_arch"),
        "target_arch": target_runtime.get("actual_arch"),
        "dtype": args.dtype,
    }
    if "cuda_device" in target_runtime:
        environment["cuda_device"] = target_runtime["cuda_device"]

    receipt = {
        "format": "brainlesslab-backend-conformance",
        "version": 1,
        "status": "passed",
        "reference": args.reference,
        "target": args.target,
        "snapshots": len(reference.files),
        "dtype": args.dtype,
        "rtol": rtol,
        "atol": atol,
        "maximum_absolute_difference": maximum,
        "environment": environment,
        "coverage": "12 injected model frames, freeze/reset/inactive slots; all ten task families",
        "limits": "one host, short deterministic action tapes; no long-run bit-equality claim",
    }
    (args.destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
