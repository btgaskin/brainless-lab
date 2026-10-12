"""Prepare and check paired model-comparison plans without selecting a backend."""

import hashlib
import json
import tomllib
from pathlib import Path

import numpy as np
import tomli_w
from brainlesslab import (
    CompositionSpec,
    EvaluationSpec,
    EvaluationTarget,
    Intervention,
    NodeSpec,
    Plan,
    TaskSpec,
    read_plan,
    resolve,
    write_plan,
)
from brainlesslab.evaluation import _jobs, _rng
from brainlesslab.models import falandays, sorn

ROOT = Path(__file__).resolve().parents[1]
SCALES = (0.03, 0.1, 0.3, 1.0, 3.0)
POLICIES = ("both-adapting", "thresholds-adapting", "synapses-adapting", "both-frozen")
EVALUATION = EvaluationSpec(
    blocks=32,
    trials_per_block=4,
    warmup=0,
    construction_scope="block",
    root_seed=2026101201,
    seed_partition="initialisation-plasticity-comparison-v1",
)


def author(model, task):
    targets = []
    for scale in SCALES:
        for policy in POLICIES:
            intrinsic = policy != "synapses-adapting"
            interventions = (
                (Intervention(1, "freeze_weights"),)
                if policy == "thresholds-adapting"
                else (Intervention(1, "freeze_plasticity"),)
                if policy == "both-frozen"
                else ()
            )
            if model == "sorn":
                parameters = dict(
                    inhibitory_fraction=0.2,
                    p_input=6 / 53,
                    p_output=6 / 53,
                    ee_row_sum=scale,
                    eta_stdp=0.001,
                    eta_ip=0.001 if intrinsic else 0.0,
                )
            else:
                parameters = dict(
                    port_wiring="fixed_degree",
                    link_p=0.1,
                    input_weight=1.875,
                    weight_init_mode="pong_mixed" if task == "pong" else "excitatory",
                    recurrent_init_scale=scale,
                    lrate_wmat=1.0,
                    lrate_targ=0.01 if intrinsic else 0.0,
                )
            targets.append(
                EvaluationTarget(
                    id=f"s-{scale:g}-{policy}",
                    label=f"{policy.replace('-', ' ')}, scale {scale:g}",
                    composition=CompositionSpec(
                        node=NodeSpec(model, parameters),
                        task=TaskSpec(task),
                        count=64,
                        input_gain=1,
                    ),
                    pairing_key=f"{task}-comparison-worlds",
                    construction_key=f"{task}-{model}-construction",
                    mechanism_key=f"{task}-{model}-mechanism",
                    interventions=interventions,
                )
            )
    plan = Plan(
        id=f"{model}-{task}-scale",
        operation="sweep",
        question="How do recurrent scale and local adaptation interact across Falandays and SORN?",
        evidence="planned",
        targets=tuple(targets),
        evaluation=EVALUATION,
    )
    resolved = resolve(plan)
    path = ROOT / "plans" / f"{plan.id}.toml"
    if path.exists():
        assert read_plan(path) == plan, "prepared plan differs; declare a new version"
    else:
        write_plan(plan, path)
    return resolved, path


worlds = {}
initials = {}
checks = []
for model in ("falandays", "sorn"):
    for task in ("tracking", "pong"):
        plan, path = author(model, task)
        module = falandays if model == "falandays" else sorn
        for job in _jobs(plan):
            key = (task, job.block, job.trial)
            assert worlds.setdefault(key, job.world_seed) == job.world_seed
            if job.trial:
                continue
            r = job.resolved
            initial = module.construct(
                r.model_config, 64, r.n_inputs, r.n_effectors, _rng(job.construction_seed)
            )
            reference = initials.setdefault((model, task, job.block), initial)
            if model == "sorn":
                for name in (
                    "ee_mask",
                    "w_ei",
                    "w_ie",
                    "w_eu",
                    "output_mask",
                    "t_e",
                    "t_i",
                    "x",
                    "y",
                ):
                    assert np.array_equal(getattr(initial, name), getattr(reference, name))
                assert np.allclose(
                    initial.w_ee, reference.w_ee * r.model_config.ee_row_sum / SCALES[0]
                )
                assert np.allclose(initial.c_e, r.model_config.ee_row_sum)
                assert np.all(np.count_nonzero(initial.w_eu, axis=0) == 6)
                assert np.all(initial.output_mask.sum(axis=1) == 6)
            else:
                for name in (
                    "recurrent_mask",
                    "input_weights",
                    "output_mask",
                    "acts",
                    "targets",
                    "spikes",
                ):
                    assert np.array_equal(getattr(initial, name), getattr(reference, name))
                assert np.allclose(
                    initial.weights,
                    reference.weights * r.model_config.recurrent_init_scale / SCALES[0],
                )
                assert np.all(np.count_nonzero(initial.input_weights, axis=0) == 6)
                assert np.all(initial.output_mask.sum(axis=0) == 6)
        checks.append(
            dict(
                plan=plan.request.id,
                path=path.relative_to(ROOT).as_posix(),
                targets=len(plan.targets),
                trials=len(_jobs(plan)),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )

seed_inventory = ROOT / "analyses/original-world-seeds.json"
previous_worlds = {int(seed, 16) for seed in json.loads(seed_inventory.read_text())["world_seeds"]}
assert previous_worlds and not (set(worlds.values()) & previous_worlds)
result = dict(
    status="prepared",
    plans=checks,
    total_trials=sum(check["trials"] for check in checks),
    worlds=len(worlds),
    independent_blocks_per_task=32,
    port_degree=6,
    initial_states_checked=len(initials) * len(SCALES) * len(POLICIES),
    paired_worlds=True,
    fresh_worlds=True,
    zero_scale_excluded=True,
    simulations_started=False,
)
result["source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
result["original_seed_inventory_sha256"] = hashlib.sha256(seed_inventory.read_bytes()).hexdigest()
(ROOT / "analyses/preparation.json").write_text(json.dumps(result, indent=2) + "\n")
index = ROOT / "workspace.toml"
value = tomllib.loads(index.read_text())
references = value.setdefault("references", [])
for check in checks:
    entry = dict(id=check["plan"], kind="plan", path=check["path"], sha256=check["sha256"])
    old = next((ref for ref in references if ref["id"] == entry["id"]), None)
    assert old is None or old == entry
    if old is None:
        references.append(entry)
for name in ("protocol", "sorn-source-review"):
    entry = dict(id=name, kind="note", path=f"notes/{name}.md")
    if not any(ref["id"] == name for ref in references):
        references.append(entry)
index.write_text(tomli_w.dumps(value))
print(json.dumps(result, indent=2))
