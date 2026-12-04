"""Build the four cross-model-baselines plans and fresh CPU64 task calibrations."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

import tomli_w
from brainlesslab import (
    CompositionSpec,
    EvaluationSpec,
    EvaluationTarget,
    ExecutionSpec,
    NodeSpec,
    NumericalPolicy,
    Plan,
    TaskSpec,
    calibrate,
    read_plan,
    write_plan,
)
from brainlesslab.plans import resolve
from brainlesslab.records import _portable, read_calibration

ROOT = Path(__file__).resolve().parents[1]
QUESTION = (
    "How do locally adapting reservoirs (Falandays, SORN) compare against canonical "
    "unplastic (ESN) and spiking (LIF static and plastic) baselines across closed-loop "
    "physical control (Tracking, Pong) and offline-decoded dynamical capacity "
    "(NARMA-10, Linear Memory Capacity)?"
)
SEED_PARTITION = "cross-model-baselines-v1"

CONDITION_DEFS: tuple[tuple[str, str, str, dict[str, object]], ...] = (
    (
        "falandays-adapting",
        "Falandays adapting",
        "falandays",
        {
            "port_wiring": "fixed_degree",
            "link_p": 0.1,
            "input_weight": 1.875,
            "weight_init_mode": "excitatory",
            "recurrent_init_scale": 0.3,
            "lrate_wmat": 1.0,
            "lrate_targ": 0.01,
            "learn_on": True,
        },
    ),
    (
        "falandays-frozen",
        "Falandays frozen",
        "falandays",
        {
            "port_wiring": "fixed_degree",
            "link_p": 0.1,
            "input_weight": 1.875,
            "weight_init_mode": "excitatory",
            "recurrent_init_scale": 0.3,
            "lrate_wmat": 1.0,
            "lrate_targ": 0.01,
            "learn_on": False,
        },
    ),
    (
        "sorn-adapting",
        "SORN adapting",
        "sorn",
        {
            "inhibitory_fraction": 0.2,
            "p_input": 6.0 / 53.0,
            "p_output": 6.0 / 53.0,
            "ee_row_sum": 0.1,
            "eta_stdp": 0.001,
            "eta_ip": 0.001,
            "learn_on": True,
        },
    ),
    (
        "sorn-frozen",
        "SORN frozen",
        "sorn",
        {
            "inhibitory_fraction": 0.2,
            "p_input": 6.0 / 53.0,
            "p_output": 6.0 / 53.0,
            "ee_row_sum": 0.1,
            "eta_stdp": 0.001,
            "eta_ip": 0.001,
            "learn_on": False,
        },
    ),
    (
        "esn-sr05",
        "ESN (sr 0.5)",
        "esn",
        {
            "spectral_radius": 0.5,
            "leak_rate": 0.3,
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "learn_on": False,
        },
    ),
    (
        "esn-sr09",
        "ESN (sr 0.9)",
        "esn",
        {
            "spectral_radius": 0.9,
            "leak_rate": 0.3,
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "learn_on": False,
        },
    ),
    (
        "lif-static",
        "LIF static",
        "lif",
        {
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "stdp_on": False,
            "homeostasis_on": False,
            "learn_on": False,
        },
    ),
    (
        "lif-plastic",
        "LIF plastic",
        "lif",
        {
            "port_mode": "fixed_degree",
            "port_degree": 6,
            "stdp_on": True,
            "homeostasis_on": True,
            "learn_on": True,
        },
    ),
)


def make_targets(task: TaskSpec, pairing: str) -> tuple[EvaluationTarget, ...]:
    return tuple(
        EvaluationTarget(
            id=tid,
            composition=CompositionSpec(
                node=NodeSpec(kind, params),
                task=task,
                count=64,
                input_gain=1.0,
            ),
            label=label,
            pairing_key=pairing,
            construction_key=f"{pairing}-{kind}-construction",
            mechanism_key=f"{pairing}-{kind}-mechanism",
        )
        for tid, label, kind, params in CONDITION_DEFS
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_calibration(task_kind: str, root_seed: int, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    exe = ExecutionSpec(backend="cpu", batch_size=32, cpu_threads=1)
    result = calibrate(TaskSpec(task_kind), root_seed=root_seed, execution=exe)
    payload = {
        "format": "brainlesslab-calibrations",
        "version": 1,
        "calibrations": _portable(result.calibrations),
    }
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    loaded = read_calibration(destination)
    assert len(loaded) == 1 and loaded[0].frozen
    print(
        f"calibrated {task_kind}: null_mean={loaded[0].null_mean:.6f}, "
        f"interval={loaded[0].null_interval}, id={loaded[0].id[:12]}"
    )


def main() -> None:
    plans_dir = ROOT / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)

    plans = (
        Plan(
            id="tracking",
            targets=make_targets(TaskSpec("tracking"), "cmb-tracking-worlds"),
            evaluation=EvaluationSpec(
                blocks=16,
                trials_per_block=4,
                root_seed=5101,
                seed_partition=SEED_PARTITION,
                construction_scope="block",
            ),
            numerics=NumericalPolicy(),
            operation="profile",
            question=QUESTION,
            version="1",
            evidence="planned",
            diagnostic=False,
        ),
        Plan(
            id="pong",
            targets=make_targets(TaskSpec("pong"), "cmb-pong-worlds"),
            evaluation=EvaluationSpec(
                blocks=16,
                trials_per_block=4,
                root_seed=5102,
                seed_partition=SEED_PARTITION,
                construction_scope="block",
            ),
            numerics=NumericalPolicy(),
            operation="profile",
            question=QUESTION,
            version="1",
            evidence="planned",
            diagnostic=False,
        ),
        Plan(
            id="narma10",
            targets=make_targets(
                TaskSpec("narma10", {"horizon": 300, "washout": 50}), "cmb-narma10-worlds"
            ),
            evaluation=EvaluationSpec(
                blocks=8,
                trials_per_block=10,
                root_seed=5103,
                seed_partition=SEED_PARTITION,
                construction_scope="block",
            ),
            numerics=NumericalPolicy(),
            operation="profile",
            question=QUESTION,
            version="1",
            evidence="planned",
            diagnostic=False,
        ),
        Plan(
            id="linear-memory-capacity",
            targets=make_targets(
                TaskSpec(
                    "linear_memory_capacity",
                    {"horizon": 300, "washout": 50, "max_lag": 24},
                ),
                "cmb-mc-worlds",
            ),
            evaluation=EvaluationSpec(
                blocks=8,
                trials_per_block=10,
                root_seed=5104,
                seed_partition=SEED_PARTITION,
                construction_scope="block",
            ),
            numerics=NumericalPolicy(),
            operation="profile",
            question=QUESTION,
            version="1",
            evidence="planned",
            diagnostic=False,
        ),
    )

    plan_refs = []
    for plan in plans:
        path = plans_dir / f"{plan.id}.toml"
        if path.exists():
            path.unlink()
        write_plan(plan, path)
        roundtrip = read_plan(path)
        assert roundtrip == plan
        resolved = resolve(roundtrip)
        assert len(resolved.targets) == 8
        plan_refs.append(
            {
                "id": plan.id,
                "kind": "plan",
                "path": f"plans/{plan.id}.toml",
                "sha256": sha256(path),
            }
        )
        print(f"wrote and validated {path.relative_to(ROOT)} ({len(resolved.targets)} targets)")

    cal_dir = ROOT / "calibrations"
    write_calibration("tracking", 95101, cal_dir / "cpu-tracking.json")
    write_calibration("pong", 95102, cal_dir / "cpu-pong.json")

    ws_path = ROOT / "workspace.toml"
    workspace = tomllib.loads(ws_path.read_text(encoding="utf-8"))
    workspace["question"] = QUESTION
    workspace["authors"] = ["Ben Gaskin"]
    workspace["tags"] = [
        "cross-model",
        "baselines",
        "falandays",
        "sorn",
        "esn",
        "lif",
        "closed-loop",
        "dynamical-capacity",
        "exploratory",
    ]
    existing = [r for r in workspace.get("references", []) if r.get("kind") != "plan"]
    workspace["references"] = plan_refs + existing
    ws_path.write_text(tomli_w.dumps(workspace), encoding="utf-8")
    print("updated workspace.toml")


if __name__ == "__main__":
    main()
