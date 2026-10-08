"""Author and analyse the declared study through standard BrainlessLab records.

Commands are deliberately separate: author, run, analyse, refine and report.
Refinement writes ordinary v4 plans; it never launches a simulation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import re
import subprocess
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import tomli_w
from brainlesslab import EvaluationSpec, NodeSpec, Plan, read_plan, resolve, write_plan
from brainlesslab.records import inspect_record, read_calibration
from brainlesslab.reports import init_report
from brainlesslab.workspaces import attach_record, read_workspace

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
TITLE = "Initial weight scale and homeostatic plasticity"
QUESTION = (
    "How does initial recurrent weight scale change the contributions of "
    "weight and target adaptation across tasks?"
)
SCALES = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
POLICIES = {
    "both-adapting": (1.0, 0.01),
    "targets-adapting": (0.0, 0.01),
    "weights-adapting": (1.0, 0.0),
    "both-frozen": (0.0, 0.0),
}
TASK_NAMES = {
    "tracking": "Tracking",
    "pong": "Pong",
    "cartpole_plank_easy": "CartPole",
    "delayed_cue": "Delayed cue",
}
COLOURS = ("#244c73", "#ba592c", "#547646", "#756287")
ANALYSIS_SEED = 2026100802
REPETITIONS = 5000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def index_reference(identity, kind, path, **relations):
    index = ROOT / "workspace.toml"
    value = tomllib.loads(index.read_text())
    references = value.setdefault("references", [])
    ref = {"id": identity, "kind": kind, "path": relative(path), **relations}
    previous = next((r for r in references if r["id"] == identity), None)
    if previous is not None and previous != ref:
        raise ValueError(f"reference identity already used: {identity}")
    if previous is None:
        references.append(ref)
        index.write_text(tomli_w.dumps(value))


def bases():
    return read_plan(ROOT / "analyses/core-presets.toml").targets[:4]


def expected_evaluation(task, smoke):
    return EvaluationSpec(
        blocks=2 if smoke else 8,
        trials_per_block=1 if smoke else 4,
        horizon=6 if smoke and task != "delayed_cue" else None,
        warmup=0,
        construction_scope="block",
        root_seed=2026100800 if smoke else 2026100801,
        seed_partition="initialisation-plasticity-smoke-v1"
        if smoke
        else "initialisation-plasticity-exploration-v1",
    )


def author_plan(base, scales, stage, smoke=False, verify=False):
    task = base.composition.task.kind
    targets = []
    for scale in scales:
        for policy, (weight_rate, target_rate) in POLICIES.items():
            parameters = {
                **base.composition.node.parameters,
                "recurrent_init_scale": float(scale),
                "lrate_wmat": weight_rate,
                "lrate_targ": target_rate,
            }
            comp = replace(base.composition, node=NodeSpec("falandays", parameters))
            if smoke:
                comp = replace(comp, count=4)
            targets.append(
                replace(
                    base,
                    id=f"s-{scale:.12g}-{policy}",
                    label=f"{policy}, scale {scale:.6g}",
                    composition=comp,
                    pairing_key=f"{task}-worlds",
                    construction_key=f"{task}-construction",
                    mechanism_key=f"{task}-mechanism",
                )
            )
    evaluation = expected_evaluation(task, smoke)
    plan = Plan(
        f"{task}-{stage}",
        tuple(targets),
        evaluation=evaluation,
        operation="sweep",
        question=QUESTION,
        version="1",
        diagnostic=smoke,
    )
    resolve(plan)
    path = ROOT / "plans" / f"{task}-{stage}.toml"
    if path.exists():
        if read_plan(path) != plan:
            raise ValueError(f"refusing to change an existing plan: {path}")
    elif verify:
        raise ValueError(f"missing retained refinement plan: {path}")
    else:
        write_plan(plan, path)
    if not verify:
        index_reference(plan.id, "plan", path)
    return path


def author(smoke):
    index = ROOT / "workspace.toml"
    value = tomllib.loads(index.read_text())
    value.update(
        question=QUESTION,
        authors=["Ben Gaskin"],
        tags=[
            "falandays",
            "initialisation",
            "plasticity",
            "diagnostic" if smoke else "exploratory",
        ],
    )
    index.write_text(tomli_w.dumps(value))
    for base in bases():
        print(relative(author_plan(base, (0.1, 1.0) if smoke else SCALES, "coarse", smoke)))
    for name in ("protocol.md", "source-map.md"):
        index_reference(name.removesuffix(".md"), "note", ROOT / "notes" / name)
    draft = ROOT / "reports" / ROOT.name
    if not draft.exists():
        init_report(ROOT, ROOT.name, title=TITLE)
    index_reference("report", "report", draft)


def calibration_for(plan, path):
    """Check reuse without initialising a numerical runtime or preparing worlds."""
    from brainlesslab.backend import runtime_fingerprint
    from brainlesslab.evaluation import calibration_signature

    architecture = {
        "arm64": "Arch.arm64",
        "aarch64": "Arch.arm64",
        "x86_64": "Arch.x64",
        "AMD64": "Arch.x64",
    }.get(platform.machine())
    if plan.diagnostic or not path.is_file() or architecture is None:
        return None
    expected = calibration_signature(
        resolve(plan).targets[0],
        plan,
        {
            "requested_backend": "cpu",
            "actual_arch": architecture,
            "runtime_fingerprint": runtime_fingerprint(),
        },
    )
    if any(c.signature.id == expected.id for c in read_calibration(path)):
        return path
    return None


def cli(*arguments):
    process = subprocess.run(
        [sys.executable, "-m", "brainlesslab", *map(str, arguments)],
        cwd=REPOSITORY,
        capture_output=True,
        text=True,
    )
    if process.stderr:
        print(process.stderr, file=sys.stderr, end="", flush=True)
    lines = [line for line in process.stdout.splitlines() if line.startswith("{")]
    if not lines:
        raise RuntimeError(process.stdout or process.stderr or "CLI produced no receipt")
    return process.returncode, json.loads(lines[-1])


def run(stage, task=None):
    for path in sorted((ROOT / "plans").glob(f"*-{stage}.toml")):
        plan = read_plan(path)
        kind = plan.targets[0].composition.task.kind
        if task and kind != task:
            continue
        previous = []
        for ref in read_workspace(ROOT).references:
            if ref.kind == "record":
                request = ROOT / ref.path / "request.toml"
                if not request.exists():
                    request = ROOT / ref.path / "submitted-plan.toml"
                if request.is_file() and read_plan(request) == plan:
                    previous.append(inspect_record(ROOT / ref.path))
        if previous:
            if any(r["status"] == "complete" for r in previous):
                print(json.dumps({"plan": plan.id, "status": "already-complete"}), flush=True)
                continue
            raise RuntimeError(
                f"{plan.id} has a previous failed attempt; inspect it before retrying"
            )
        calibration = REPOSITORY / "docs/python/qualification/calibrations" / f"cpu-{kind}.json"
        matching = calibration_for(plan, calibration)
        calibration_args = ["--calibration", matching] if matching else []
        print(
            json.dumps(
                {
                    "plan": plan.id,
                    "status": "starting",
                    "physical_calibration": "matched" if matching else "unavailable",
                }
            ),
            flush=True,
        )
        code, receipt = cli(
            "run",
            path,
            "--root",
            ROOT / "records",
            "--backend",
            "cpu",
            "--batch-size",
            128,
            "--memory-budget-mib",
            256,
            "--cpu-threads",
            1,
            "--input",
            f"study/study.py={ROOT / 'analyses/study.py'}",
            "--input",
            f"study/core-presets.toml={ROOT / 'analyses/core-presets.toml'}",
            "--input",
            f"study/protocol.md={ROOT / 'notes/protocol.md'}",
            *calibration_args,
        )
        record = Path(receipt["record"])
        inspection = inspect_record(record)
        if not inspection["checksums_valid"]:
            raise RuntimeError(f"invalid record: {record}")
        reference = attach_record(ROOT, record)
        note = ROOT / "notes" / f"attempt-{reference.id}.md"
        note.write_text(
            f"# {plan.id}\n\nRecord `{reference.id}` has status `{receipt['status']}`.\n\n"
            "The plan and original record retain the attempted scientific units.\n"
        )
        index_reference(f"attempt-{reference.id}", "note", note, followup_of=reference.id)
        print(json.dumps(receipt), flush=True)
        if code:
            raise RuntimeError(f"attempt preserved: {record}; inspect execution.log")


def selected_records(selection=None):
    if selection:
        refs = json.loads(Path(selection).read_text())["records"]
    else:
        refs = [
            {"id": r.id, "path": r.path, "sha256": r.sha256}
            for r in read_workspace(ROOT).references
            if r.kind == "record"
        ]
    records = []
    for ref in refs:
        path = ROOT / ref["path"]
        inspection = inspect_record(path)
        if not inspection["checksums_valid"] or sha(path / "record.toml") != ref["sha256"]:
            raise ValueError(f"record has changed: {ref['id']}")
        records.append((ref, path))
    return records


def validate_target(target, plan):
    """Accept only the fixed task preset with the three declared parameter axes."""
    base = next(b for b in bases() if b.composition.task.kind == target.composition.task.kind)
    expected = replace(base.composition, count=4) if plan.diagnostic else base.composition
    parameters = target.composition.node.parameters
    axes = {k: parameters[k] for k in ("recurrent_init_scale", "lrate_wmat", "lrate_targ")}
    expected = replace(expected, node=NodeSpec("falandays", {**expected.node.parameters, **axes}))
    if (
        target.composition != expected
        or target.controller != "reservoir"
        or target.interventions
        or target.pairing_key != f"{base.composition.task.kind}-worlds"
        or target.construction_key != f"{base.composition.task.kind}-construction"
        or target.mechanism_key != f"{base.composition.task.kind}-mechanism"
        or plan.numerics != read_plan(ROOT / "analyses/core-presets.toml").numerics
    ):
        raise ValueError("condition differs from the fixed scientific preset")


def cells(records):
    """Validate full cells and paired construction/world identities before inference."""
    gathered, seen, paired_worlds, paired_construction = {}, set(), {}, {}
    evaluation = None
    inputs = []
    for ref, path in records:
        plan = read_plan(path / "request.toml")
        task = plan.targets[0].composition.task.kind
        if plan.evaluation != expected_evaluation(task, plan.diagnostic):
            raise ValueError("record differs from the declared evaluation protocol")
        protocol = replace(plan.evaluation, horizon=None)
        if evaluation is not None and evaluation != protocol:
            raise ValueError("selected records have different evaluation protocols")
        evaluation = protocol
        if not (path / "trials.csv").exists():
            raise ValueError(
                f"attempt has no trial table: {ref['id']}; declare its treatment explicitly"
            )
        inputs.extend(
            [
                path / "record.toml",
                path / "request.toml",
                path / "resolved.toml",
                path / "trials.csv",
                path / "seeds.csv",
                path / "summary/summary.json",
            ]
        )
        with (path / "trials.csv").open() as stream:
            trials = list(csv.DictReader(stream))
        with (path / "seeds.csv").open() as stream:
            constructions = {
                (r["target_id"], int(r["block_id"]), int(r["trial_id"])): r["seed"]
                for r in csv.DictReader(stream)
                if r["stream"] == "construction"
            }
        summaries = {
            r["target_id"]: r
            for r in json.loads((path / "summary/summary.json").read_text())["summaries"]
        }
        for target in plan.targets:
            validate_target(target, plan)
            parameters = target.composition.node.parameters
            scale = float(parameters["recurrent_init_scale"])
            rates = (parameters["lrate_wmat"], parameters["lrate_targ"])
            policy = next(name for name, pair in POLICIES.items() if pair == rates)
            key = (task, scale, policy)
            if key in seen:
                raise ValueError(f"duplicate attempted cell; select attempts explicitly: {key}")
            seen.add(key)
            rows = [r for r in trials if r["target_id"] == target.id]
            expected = {
                (b, t) for b in range(evaluation.blocks) for t in range(evaluation.trials_per_block)
            }
            identities = {(int(r["block_id"]), int(r["trial_id"])) for r in rows}
            if identities != expected or len(rows) != len(expected):
                raise ValueError(f"missing or repeated trial identities: {key}")
            matrix = np.full((evaluation.blocks, evaluation.trials_per_block), np.nan)
            for row in rows:
                b, t = int(row["block_id"]), int(row["trial_id"])
                world_key, construction_key = (task, b, t), (task, b)
                seed = constructions[(target.id, b, t)]
                if paired_worlds.setdefault(world_key, row["world_seed"]) != row["world_seed"]:
                    raise ValueError(f"unpaired world: {key}, {b}, {t}")
                if paired_construction.setdefault(construction_key, seed) != seed:
                    raise ValueError(f"unpaired construction: {key}, {b}, {t}")
                if row["status"] == "completed" and row["raw"]:
                    matrix[b, t] = float(row["raw"])
            valid = bool(np.isfinite(matrix).all())
            block_means = matrix.mean(axis=1) if valid else np.full(evaluation.blocks, np.nan)
            summary = summaries[target.id]
            if valid and not math.isclose(
                float(block_means.mean()), summary["outcome"]["raw"], rel_tol=1e-12, abs_tol=1e-12
            ):
                raise ValueError("analysis and recorded raw means differ")
            gathered[key] = dict(
                task=task,
                scale=scale,
                policy=policy,
                blocks=block_means,
                rows=rows,
                summary=summary,
                record_id=ref["id"],
                stage=plan.id.rsplit("-", 1)[-1],
            )
    if evaluation is None:
        raise ValueError("no selected records")
    return gathered, evaluation, inputs


def refinement_intervals(scales, values, limit=2):
    """Rank positive intervals by crossings, extrema, change, log width, lower scale."""
    scales = np.asarray(scales, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        values.shape != (len(scales), 4)
        or not np.isfinite(scales).all()
        or np.any(scales < 0)
        or np.any(np.diff(scales) <= 0)
    ):
        raise ValueError("expected ascending scales and four condition means")
    primary = values[:, 1] - values[:, 0]
    extrema = set()
    for i in range(1, len(scales) - 1):
        if np.isfinite(values[i - 1 : i + 2]).all() and np.any(
            (values[i] - values[i - 1]) * (values[i + 1] - values[i]) < 0
        ):
            extrema.update((i - 1, i))
    ranked = []
    for i in range(len(scales) - 1):
        if scales[i] <= 0 or not np.isfinite(values[i : i + 2]).all():
            continue
        crossing = primary[i] * primary[i + 1] < 0
        priority = 0 if crossing else 1 if i in extrema else 2
        change = float(np.max(np.abs(values[i + 1] - values[i])))
        width = math.log(scales[i + 1] / scales[i])
        midpoint = float(math.sqrt(scales[i] * scales[i + 1]))
        if midpoint in scales:
            continue
        ranked.append(
            (
                priority,
                -change,
                -width,
                float(scales[i]),
                dict(
                    lower=float(scales[i]),
                    upper=float(scales[i + 1]),
                    scale=midpoint,
                    reason=(
                        "primary-contrast crossing",
                        "adjoining local extremum",
                        "largest adjacent change",
                    )[priority],
                    adjacent_change=change,
                ),
            )
        )
    return [r[-1] for r in sorted(ranked, key=lambda r: r[:4])[:limit]]


def artifact(path, **extra):
    return dict(path=relative(path), sha256=sha(path), **extra)


def receipt(identity, source, inputs, outputs, command, method, seeds):
    value = dict(
        format="brainlesslab-analysis",
        format_version=1,
        id=identity,
        command=command,
        environment=f"Python {platform.python_version()}; {platform.platform()}; "
        + "; ".join(
            f"{p} {importlib.metadata.version(p)}"
            for p in ("numpy", "matplotlib", "brainlesslab", "quadrants")
        ),
        seeds=seeds,
        method=method,
        independent_unit="construction block",
        status="completed",
        source=[artifact(p) for p in source],
        inputs=[
            artifact(p, selection="All declared units; failures remain unavailable")
            for p in dict.fromkeys(inputs)
        ],
        outputs=[artifact(p) for p in outputs],
    )
    path = ROOT / "analyses" / f"{identity}.toml"
    path.write_text(tomli_w.dumps(value))
    index_reference(identity, "analysis", path)
    return path


def source_snapshot(label):
    destination = ROOT / "analyses" / f"source-{label}.py"
    contents = Path(__file__).read_bytes()
    if destination.exists() and destination.read_bytes() != contents:
        raise ValueError(f"analysis source snapshot already exists: {destination}")
    if not destination.exists():
        destination.write_bytes(contents)
    return destination


def refine(round_number, selection=None, verify=False):
    if round_number not in (1, 2):
        raise ValueError("the declared study has two refinement rounds")
    label = f"refinement-{round_number}"
    if (ROOT / "analyses" / f"{label}.json").exists() and not verify:
        raise FileExistsError("this refinement decision already exists; execute its authored plans")
    selection_path = ROOT / "analyses" / f"selection-{label}.json"
    records = selected_records(selection)
    expected_stages = {"coarse"} | ({"refine1"} if round_number == 2 else set())
    for _, path in records:
        if read_plan(path / "request.toml").id.rsplit("-", 1)[-1] not in expected_stages:
            raise ValueError("refinement selection contains later-stage records")
    gathered, evaluation, inputs = cells(records)
    if evaluation.blocks != 8 or evaluation.trials_per_block != 4:
        raise ValueError("refinement requires the declared eight-by-four protocol")
    if verify and selection is None:
        raise ValueError("verification requires the retained input selection")
    if selection is None:
        save_json(selection_path, {"records": [r for r, _ in records]})
    else:
        selection_path = Path(selection).resolve()
    decisions, outputs = [], []
    for base in bases():
        task = base.composition.task.kind
        scales = sorted({s for k, s, _ in gathered if k == task})
        values = [
            [float(gathered[(task, s, p)]["blocks"].mean()) for p in POLICIES] for s in scales
        ]
        chosen = refinement_intervals(scales, values)
        decisions.extend(dict(task=task, round=round_number, **d) for d in chosen)
        if chosen:
            outputs.append(
                author_plan(
                    base, [d["scale"] for d in chosen], f"refine{round_number}", verify=verify
                )
            )
    output = ROOT / "analyses" / f"{label}.json"
    decision = {
        "round": round_number,
        "decisions": decisions,
        "independent_blocks": evaluation.blocks,
        "input_selection": relative(selection_path),
    }
    if verify:
        if json.loads(output.read_text()) != decision:
            raise ValueError("refinement decision differs from the retained original")
        print(json.dumps({"refinement": label, "matches": True}), flush=True)
        return
    save_json(output, decision)
    outputs.append(output)
    source = source_snapshot(label)
    receipt(
        label,
        [source, ROOT / "analyses/core-presets.toml"],
        [selection_path, *inputs],
        outputs,
        f"uv run --locked --extra reports python {relative(source)} refine "
        f"--round {round_number} --selection {relative(selection_path)} --verify",
        "Positive-scale geometric midpoints. Priority: primary frozen-weight contrast sign "
        "crossing; intervals adjoining strict local extrema; largest absolute adjacent "
        "condition change. Ties: change, log width, lower scale. Two new scales per task. "
        "Failed endpoints exclude an interval. Same eight wiring blocks and four reset trials.",
        [],
    )
    print(json.dumps({"decisions": decisions}), flush=True)


def interval(blocks, indices):
    if not np.isfinite(blocks).all():
        return None, None, None
    samples = blocks[indices].mean(axis=1)
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return float(blocks.mean()), float(lower), float(upper)


def write_csv(path, rows):
    keys = list(rows[0])
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def analyse(label, selection=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = selected_records(selection)
    gathered, evaluation, inputs = cells(records)
    snapshot = ROOT / "analyses" / f"selection-{label}.json"
    if selection is None:
        save_json(snapshot, {"records": [r for r, _ in records]})
    else:
        snapshot = Path(selection).resolve()
    draft = ROOT / "reports" / ROOT.name
    assets = draft / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    rng = np.random.Generator(np.random.Philox(ANALYSIS_SEED))
    indices = rng.integers(evaluation.blocks, size=(REPETITIONS, evaluation.blocks))
    outputs, results, views = [], [], []
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170}
    )
    for task, task_name in TASK_NAMES.items():
        scales = sorted({s for k, s, _ in gathered if k == task})
        if not scales:
            continue
        table, estimates, contrasts = [], {}, []
        key_name = gathered[(task, scales[0], next(iter(POLICIES)))]["summary"]["outcome"]["key"]
        for policy in POLICIES:
            estimates[policy] = []
            for scale in scales:
                cell = gathered[(task, scale, policy)]
                mean, lo, hi = interval(cell["blocks"], indices)
                estimates[policy].append((mean, lo, hi))
                outcome = cell["summary"]["outcome"]
                adjusted = cell["summary"].get("adjusted") or {}
                adjusted_interval = adjusted.get("interval") or (None, None)
                windows = [int(r["scoring_window"]) for r in cell["rows"]]
                table.append(
                    dict(
                        scale=scale,
                        condition=policy,
                        raw=mean,
                        raw_lower=lo,
                        raw_upper=hi,
                        normalised=outcome.get("normalised"),
                        normalised_lower=adjusted_interval[0],
                        normalised_upper=adjusted_interval[1],
                        calibration_id=outcome.get("calibration_id"),
                        invalid_denominator_draws=adjusted.get("invalid_denominator_draws", 0),
                        calibration_status=outcome["normalisation_status"],
                        outcome_key=key_name,
                        scoring_window_min=min(windows),
                        scoring_window_max=max(windows),
                        completed=cell["summary"]["completed_trials"],
                        failed=cell["summary"]["failed_trials"],
                        independent_blocks=evaluation.blocks,
                        stage=cell["stage"],
                        record=cell["record_id"],
                    )
                )
        fig, axis = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
        for (policy, values), colour in zip(estimates.items(), COLOURS, strict=True):
            data = np.array([[np.nan if v is None else v for v in row] for row in values])
            axis.plot(
                scales,
                data[:, 0],
                marker="o",
                markersize=4,
                color=colour,
                label=policy.replace("-", " "),
            )
            axis.fill_between(scales, data[:, 1], data[:, 2], color=colour, alpha=0.13)
        axis.set_xscale("symlog", linthresh=0.01)
        axis.set_xticks([0, 0.01, 0.1, 1, 3], ["0", "0.01", "0.1", "1", "3"])
        axis.set(
            xlabel="Initial recurrent weight multiplier",
            ylabel=key_name,
            title=f"{task_name}: {evaluation.blocks} wiring blocks "
            f"× {evaluation.trials_per_block} trials",
        )
        axis.grid(alpha=0.18)
        axis.legend(ncol=2, fontsize=8)
        curve_path = assets / f"{label}-{task}-curves.png"
        fig.savefig(curve_path)
        plt.close(fig)
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.0), sharex=True, layout="constrained")
        names = (
            "Frozen weights − both adapting",
            "Target adaptation effects",
            "Weight × target interaction",
        )
        contrast_series = {
            "frozen-weight": [],
            "targets-with-weights-on": [],
            "targets-with-weights-off": [],
            "interaction": [],
        }
        for scale in scales:
            q11, q01, q10, q00 = [gathered[(task, scale, p)]["blocks"] for p in POLICIES]
            for name, blocks in zip(
                contrast_series,
                (q01 - q11, q11 - q10, q01 - q00, q11 - q10 - q01 + q00),
                strict=True,
            ):
                mean, lo, hi = interval(blocks, indices)
                contrast_series[name].append((mean, lo, hi))
                contrasts.append(
                    dict(
                        scale=scale,
                        contrast=name,
                        estimate=mean,
                        lower=lo,
                        upper=hi,
                        outcome_key=key_name,
                        independent_blocks=evaluation.blocks,
                    )
                )
        for ax, title in zip(axes, names, strict=True):
            ax.axhline(0, color="#555555", linewidth=0.8)
            ax.set(ylabel=f"Difference in {key_name}", title=title)
            ax.grid(alpha=0.18)
        for name, ax_index, colour in (
            ("frozen-weight", 0, COLOURS[1]),
            ("targets-with-weights-on", 1, COLOURS[0]),
            ("targets-with-weights-off", 1, COLOURS[1]),
            ("interaction", 2, COLOURS[3]),
        ):
            data = np.array(
                [[np.nan if v is None else v for v in row] for row in contrast_series[name]]
            )
            axes[ax_index].plot(
                scales,
                data[:, 0],
                marker="o",
                markersize=4,
                color=colour,
                label=name.replace("-", " "),
            )
            axes[ax_index].fill_between(scales, data[:, 1], data[:, 2], color=colour, alpha=0.13)
        axes[1].legend(fontsize=8)
        axes[-1].set_xscale("symlog", linthresh=0.01)
        axes[-1].set_xticks([0, 0.01, 0.1, 1, 3], ["0", "0.01", "0.1", "1", "3"])
        axes[-1].set_xlabel("Initial recurrent weight multiplier")
        contrast_path = assets / f"{label}-{task}-contrasts.png"
        fig.savefig(contrast_path)
        plt.close(fig)
        table_path, contrast_table = (
            assets / f"{label}-{task}-{suffix}.csv" for suffix in ("outcomes", "contrasts")
        )
        write_csv(table_path, table)
        write_csv(contrast_table, contrasts)
        outputs.extend((curve_path, contrast_path, table_path, contrast_table))
        results.append(dict(task=task, cells=table, contrasts=contrasts))
        for suffix, asset in (
            ("curves", curve_path),
            ("contrasts", contrast_path),
            ("outcomes", table_path),
            ("contrast-table", contrast_table),
        ):
            views.append(
                dict(
                    id=f"{task.replace('_', '-')}-{suffix}",
                    kind="custom",
                    records=[r["id"] for r, _ in records],
                    asset=f"assets/{asset.name}",
                    analysis=f"analyses/analysis-{label}.toml",
                    caption=f"{task_name}: {suffix.replace('-', ' ')}. "
                    "Pointwise 95% block-bootstrap intervals; all sampled scales retained.",
                    alt=f"{task_name} {suffix.replace('-', ' ')} "
                    "across initial recurrent weight scales.",
                )
            )
    decisions = []
    for path in sorted((ROOT / "analyses").glob("refinement-[12].json")):
        decisions.extend(json.loads(path.read_text())["decisions"])
        refinement_receipt = path.with_suffix(".toml")
        inputs.extend((path, refinement_receipt))
        provenance = tomllib.loads(refinement_receipt.read_text())
        for category in ("source", "inputs", "outputs"):
            for entry in provenance[category]:
                dependency = ROOT / entry["path"]
                if sha(dependency) != entry["sha256"]:
                    raise ValueError(f"refinement dependency has changed: {entry['path']}")
                inputs.append(dependency)
    if decisions:
        history = assets / f"{label}-refinement-history.csv"
        write_csv(history, decisions)
        outputs.append(history)
        views.append(
            dict(
                id="refinement-history",
                kind="custom",
                records=[r["id"] for r, _ in records],
                asset=f"assets/{history.name}",
                analysis=f"analyses/analysis-{label}.toml",
                caption="Declared interval selections before each refinement ran.",
                alt="Added scales, their brackets and the recorded reasons for selection.",
            )
        )
    result_path = ROOT / "analyses" / f"results-{label}.json"
    save_json(
        result_path,
        {
            "tasks": results,
            "views": views,
            "blocks": evaluation.blocks,
            "trials_per_block": evaluation.trials_per_block,
            "records": [r for r, _ in records],
            "diagnostic": read_plan(records[0][1] / "request.toml").diagnostic,
        },
    )
    outputs.append(result_path)
    source = source_snapshot(f"analysis-{label}")
    receipt(
        f"analysis-{label}",
        [source, ROOT / "analyses/core-presets.toml"],
        [snapshot, *inputs],
        outputs,
        f"uv run --locked --extra reports python {relative(source)} analyse "
        f"--label {label} --selection {relative(snapshot)}",
        "Complete paired trial cells, averaged within construction blocks; 5000 shared "
        "Philox block-bootstrap resamples, percentile pointwise 95% intervals. Frozen-weight "
        "contrast Q01-Q11; target effects Q11-Q10 and Q01-Q00; interaction Q11-Q10-Q01+Q00. "
        "Any failed trial leaves its cell and dependent contrasts unavailable. Adaptive "
        "points use the same blocks; tasks keep native units. Normalised outcomes use the "
        "runner's matching calibration and independent calibration uncertainty.",
        [ANALYSIS_SEED],
    )
    print(
        json.dumps(
            {"analysis": relative(result_path), "records": len(records), "cells": len(gathered)}
        ),
        flush=True,
    )


def report(label):
    value = json.loads((ROOT / "analyses" / f"results-{label}.json").read_text())
    draft = ROOT / "reports" / ROOT.name
    if not (draft / "report.toml").exists():
        raise ValueError("initialise the report draft before analysing records")
    spec = tomllib.loads((draft / "report.toml").read_text())
    ids = [r["id"] for r in value["records"]]
    diagnostic = value["diagnostic"]
    spec.update(
        title=TITLE,
        description="A diagnostic check of the initialisation study workflow."
        if diagnostic
        else "An exploratory paired study of recurrent initialisation "
        "and two local adaptation loops across four tasks.",
        authors=["Ben Gaskin"],
        tags=[
            "falandays",
            "initialisation",
            "plasticity",
            "diagnostic" if diagnostic else "exploratory",
        ],
        records=ids,
        supplements=ids,
        selection="Every attempted diagnostic cell is retained; these records check the workflow."
        if diagnostic
        else "Every attempted scientific cell in the selected study records is retained. "
        "Workflow diagnostics use a separate workspace.",
        views=value["views"],
        notes=["notes/protocol.md", "notes/source-map.md"],
    )
    (draft / "report.toml").write_text(tomli_w.dumps(spec))
    article = (draft / "report.md").read_text()
    before, remainder = article.split("## Results\n", 1)
    _, after = remainder.split("## Interpretation\n", 1)
    sections = ["## Results\n", "All sampled cells and attempted units are retained.\n"]
    for task in value["tasks"]:
        kind = task["task"]
        sections.append(f"### {TASK_NAMES[kind]}\n")
        for suffix in ("curves", "contrasts", "outcomes", "contrast-table"):
            sections.append("{{view:" + kind.replace("_", "-") + "-" + suffix + "}}\n")
    if any(view["id"] == "refinement-history" for view in value["views"]):
        sections.extend(("### Refinement decisions\n", "{{view:refinement-history}}\n"))
    (draft / "report.md").write_text(before + "\n".join(sections) + "\n## Interpretation\n" + after)
    index_reference("report", "report", draft)
    print(json.dumps({"report": relative(draft)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("author")
    create.add_argument("--smoke", action="store_true")
    execute = commands.add_parser("run")
    execute.add_argument("--stage", required=True, choices=("coarse", "refine1", "refine2"))
    execute.add_argument("--task", choices=tuple(TASK_NAMES))
    analysis = commands.add_parser("analyse")
    analysis.add_argument("--label", required=True)
    analysis.add_argument("--selection", type=Path)
    refinement = commands.add_parser("refine")
    refinement.add_argument("--round", type=int, required=True)
    refinement.add_argument("--selection", type=Path)
    refinement.add_argument("--verify", action="store_true")
    presentation = commands.add_parser("report")
    presentation.add_argument("--label", required=True)
    args = parser.parse_args()
    if hasattr(args, "label") and not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", args.label):
        parser.error("analysis label must be a portable lowercase identifier")
    if args.command == "author":
        author(args.smoke)
    elif args.command == "run":
        run(args.stage, args.task)
    elif args.command == "analyse":
        analyse(args.label, args.selection)
    elif args.command == "refine":
        refine(args.round, args.selection, args.verify)
    else:
        report(args.label)


if __name__ == "__main__":
    main()
