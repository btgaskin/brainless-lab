"""Analyse all reviewed comparison cells and retain styled figures and provenance."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import tomllib
from pathlib import Path

import matplotlib
import numpy as np
import tomli_w
from brainlesslab import read_plan
from brainlesslab.records import inspect_record
from brainlesslab.report_style import COLOURS, chart_style, plot_interval, style_axis
from brainlesslab.workspaces import read_workspace

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "reports" / ROOT.name
POLICIES = ("both-adapting", "thresholds-adapting", "synapses-adapting", "both-frozen")
SEED = 2026101202


def artifact(path, **extra):
    return dict(
        path=str(path.relative_to(ROOT)),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        **extra,
    )


def interval(values, indices):
    if not np.isfinite(values).all():
        return (None, None, None)
    lo, hi = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
    return tuple(map(float, (values.mean(), lo, hi)))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assets = DRAFT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    refs = [r for r in read_workspace(ROOT).references if r.kind == "record"]
    assert len(refs) == 4, "Select exactly the four reviewed execution records"
    gathered, inputs, worlds, constructions = {}, [], {}, {}
    selected = []
    for ref in refs:
        path = ROOT / ref.path
        checked = inspect_record(path)
        assert checked["checksums_valid"] and checked["status"] == "complete", path
        assert artifact(path / "record.toml")["sha256"] == ref.sha256
        plan = read_plan(path / "request.toml")
        assert plan == read_plan(ROOT / "plans" / f"{plan.id}.toml")
        assert plan.evaluation.blocks == 32 and plan.evaluation.trials_per_block == 4
        model = plan.targets[0].composition.node.kind
        task = plan.targets[0].composition.task.kind
        selected.append(dict(id=ref.id, path=ref.path, sha256=ref.sha256))
        inputs += [
            path / name
            for name in (
                "record.toml",
                "request.toml",
                "resolved.toml",
                "trials.csv",
                "seeds.csv",
                "summary/summary.json",
            )
        ]
        with (path / "trials.csv").open() as stream:
            trials = list(csv.DictReader(stream))
        with (path / "seeds.csv").open() as stream:
            seeds = {
                (r["target_id"], int(r["block_id"]), int(r["trial_id"])): r["seed"]
                for r in csv.DictReader(stream)
                if r["stream"] == "construction"
            }
        summaries = {
            r["target_id"]: r
            for r in json.loads((path / "summary/summary.json").read_text())["summaries"]
        }
        for target in plan.targets:
            scale_text, policy = target.id[2:].split("-", 1)
            scale = float(scale_text)
            assert policy in POLICIES
            key = (model, task, scale, policy)
            assert key not in gathered
            rows = [r for r in trials if r["target_id"] == target.id]
            assert len(rows) == 128
            assert {(int(r["block_id"]), int(r["trial_id"])) for r in rows} == {
                (b, t) for b in range(32) for t in range(4)
            }
            values = np.full((32, 4), np.nan)
            for row in rows:
                b, t = int(row["block_id"]), int(row["trial_id"])
                assert worlds.setdefault((task, b, t), row["world_seed"]) == row["world_seed"]
                seed = seeds[(target.id, b, t)]
                assert constructions.setdefault((model, task, b), seed) == seed
                if row["status"] == "completed" and row["raw"]:
                    values[b, t] = float(row["raw"])
            summary = summaries[target.id]
            if np.isfinite(values).all():
                assert np.isclose(values.mean(), summary["outcome"]["raw"], rtol=1e-12, atol=1e-12)
            gathered[key] = (values.mean(axis=1), summary, rows, ref.id)
    selection = ROOT / "analyses/selection.json"
    selection.write_text(json.dumps(dict(records=selected), indent=2) + "\n")
    inputs.append(selection)
    rng = np.random.Generator(np.random.Philox(SEED))
    indices = rng.integers(32, size=(5000, 32))
    outcomes, contrasts, views, outputs = [], [], [], []
    for task in ("tracking", "pong"):
        scales = sorted({k[2] for k in gathered if k[1] == task})
        outcome_key = "track_score" if task == "tracking" else "hit_rate"
        with chart_style():
            figure, axes = plt.subplots(
                4, 2, figsize=(7.2, 10), sharex=True, sharey=True, layout="constrained"
            )
            for m, model in enumerate(("falandays", "sorn")):
                for p, policy in enumerate(POLICIES):
                    estimates = []
                    for scale in scales:
                        blocks, summary, rows, record = gathered[(model, task, scale, policy)]
                        estimate = interval(blocks, indices)
                        estimates.append(estimate)
                        outcome = summary["outcome"]
                        adjusted = summary.get("adjusted") or {}
                        normalised_interval = adjusted.get("interval") or (None, None)
                        outcomes.append(
                            dict(
                                model=model,
                                task=task,
                                scale=scale,
                                policy=policy,
                                raw=estimate[0],
                                raw_lower=estimate[1],
                                raw_upper=estimate[2],
                                normalised=outcome.get("normalised"),
                                normalised_lower=normalised_interval[0],
                                normalised_upper=normalised_interval[1],
                                outcome_key=outcome["key"],
                                calibration_id=outcome.get("calibration_id"),
                                calibration_status=outcome["normalisation_status"],
                                invalid_denominator_draws=adjusted.get(
                                    "invalid_denominator_draws", 0
                                ),
                                scoring_window_min=min(int(r["scoring_window"]) for r in rows),
                                scoring_window_max=max(int(r["scoring_window"]) for r in rows),
                                completed=summary["completed_trials"],
                                failed=summary["failed_trials"],
                                blocks=32,
                                record=record,
                            )
                        )
                    ax = axes[p, m]
                    plot_interval(ax, scales, estimates, colour=COLOURS[p])
                    style_axis(ax)
                    ax.set_xscale("log")
                    ax.set_xticks(scales, [f"{s:g}" for s in scales])
                    ax.set_title(
                        f"{model.upper() if model == 'sorn' else 'Falandays'}\n"
                        f"{policy.replace('-', ' ')}"
                    )
                    if m == 0:
                        ax.set_ylabel(outcome_key)
                    if p == 3:
                        ax.set_xlabel("Recurrent scale")
            figure.savefig(assets / f"{task}-curves.png")
            plt.close(figure)
            figure, axes = plt.subplots(3, 2, figsize=(7.2, 8.2), sharex=True, layout="constrained")
            for m, model in enumerate(("falandays", "sorn")):
                series = {
                    name: []
                    for name in (
                        "frozen-synapse-benefit",
                        "intrinsic-with-synapses",
                        "intrinsic-with-frozen-synapses",
                        "interaction",
                    )
                }
                for scale in scales:
                    a, b, c, d = [gathered[(model, task, scale, p)][0] for p in POLICIES]
                    for name, values in zip(
                        series, (b - a, a - c, b - d, a - c - b + d), strict=True
                    ):
                        estimate = interval(values, indices)
                        series[name].append(estimate)
                        contrasts.append(
                            dict(
                                model=model,
                                task=task,
                                scale=scale,
                                contrast=name,
                                raw=estimate[0],
                                lower=estimate[1],
                                upper=estimate[2],
                                outcome_key=outcome_key,
                            )
                        )
                for p, (names, title) in enumerate(
                    (
                        (("frozen-synapse-benefit",), "Frozen synapses − both adapting"),
                        (
                            ("intrinsic-with-synapses", "intrinsic-with-frozen-synapses"),
                            "Intrinsic adaptation effect",
                        ),
                        (("interaction",), "Synaptic × intrinsic interaction"),
                    )
                ):
                    ax = axes[p, m]
                    for i, name in enumerate(names):
                        label = (
                            "Synapses adapting"
                            if name == "intrinsic-with-synapses"
                            else "Synapses frozen"
                            if len(names) == 2
                            else ""
                        )
                        plot_interval(
                            ax,
                            scales,
                            series[name],
                            colour=COLOURS[i],
                            label=label,
                            marker="o" if i == 0 else "s",
                        )
                    style_axis(ax)
                    ax.axhline(0, color="#777777", linewidth=0.7)
                    ax.set_xscale("log")
                    ax.set_xticks(scales, [f"{s:g}" for s in scales])
                    ax.set_title(f"{'SORN' if model == 'sorn' else 'Falandays'}\n{title}")
                    if m == 0:
                        ax.set_ylabel(f"Difference in {outcome_key}")
                    if p == 2:
                        ax.set_xlabel("Recurrent scale")
                    if len(names) == 2:
                        ax.legend(fontsize=8)
            figure.savefig(assets / f"{task}-contrasts.png")
            plt.close(figure)
        for kind in ("contrasts", "curves"):
            asset = assets / f"{task}-{kind}.png"
            outputs.append(asset)
            views.append(
                dict(
                    id=f"{task}-{kind}",
                    kind="custom",
                    records=[r.id for r in refs],
                    asset=f"assets/{asset.name}",
                    analysis="analyses/analysis.toml",
                    caption=(
                        f"{task.capitalize()}: {kind}. Pointwise 95% block-bootstrap intervals, "
                        "32 independent wiring blocks × four trials. Logarithmic scale; "
                        "all sampled points retained. Falandays varies initial weights; "
                        "SORN varies the initial and maintained excitatory row-sum budget."
                    ),
                    alt=f"{task.capitalize()} {kind} for Falandays and SORN.",
                )
            )
    for name, rows in (("outcomes", outcomes), ("contrasts", contrasts)):
        path = assets / f"{name}.csv"
        write_csv(path, rows)
        outputs.append(path)
        views.append(
            dict(
                id=name,
                kind="custom",
                records=[r.id for r in refs],
                asset=f"assets/{name}.csv",
                analysis="analyses/analysis.toml",
                caption=f"Complete {name}; raw task units and pointwise intervals.",
                alt=f"Complete comparison {name}.",
            )
        )
    result = ROOT / "analyses/results.json"
    result.write_text(
        json.dumps(
            dict(
                outcomes=outcomes,
                contrasts=contrasts,
                blocks=32,
                trials=10240,
                bootstrap_seed=SEED,
                bootstrap_repetitions=5000,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    outputs.append(result)
    source = ROOT / "analyses/source-analysis.py"
    source.write_bytes(Path(__file__).read_bytes())
    style = ROOT / "analyses/source-report-style.py"
    import brainlesslab.report_style

    style.write_bytes(Path(brainlesslab.report_style.__file__).read_bytes())
    receipt = dict(
        format="brainlesslab-analysis",
        format_version=1,
        id="comparison-analysis",
        command=f"uv run python {Path(__file__).relative_to(ROOT.parents[2])}",
        environment=f"Python {platform.python_version()}; {platform.platform()}; "
        + "; ".join(
            f"{p} {importlib.metadata.version(p)}"
            for p in ("numpy", "matplotlib", "quadrants", "brainlesslab")
        ),
        seeds=[str(SEED)],
        method=(
            "Average four reset trials per wiring block; shared Philox block indices "
            "within task/model; 5,000 resamples; pointwise 95% percentile intervals. "
            "Retain recorded normalised estimates and their independent calibration "
            "uncertainty. Any failed trial makes its complete cell and dependent "
            "contrasts unavailable."
        ),
        independent_unit="construction block",
        status="completed",
        source=[artifact(source), artifact(style)],
        inputs=[artifact(p, selection="All declared cells and trials") for p in inputs],
        outputs=[artifact(p) for p in outputs],
    )
    (ROOT / "analyses/analysis.toml").write_text(tomli_w.dumps(receipt))
    config = dict(
        format="brainlesslab-report",
        format_version=1,
        id=ROOT.name,
        title="Recurrent scale and adaptation: Falandays and SORN",
        description=(
            "A paired exploratory comparison on Tracking and Pong with covered ports "
            "and 32 wiring blocks."
        ),
        authors=["Ben Gaskin"],
        tags=["falandays", "sorn", "plasticity", "exploratory"],
        records=[r.id for r in refs],
        supplements=[r.id for r in refs],
        selection="All four reviewed plans and every attempted cell.",
        notes=["notes/protocol.md", "notes/sorn-source-review.md"],
        views=views,
    )
    (DRAFT / "report.toml").write_text(tomli_w.dumps(config))
    index = ROOT / "workspace.toml"
    workspace = tomllib.loads(index.read_text())
    workspace["tags"] = [t for t in workspace["tags"] if t != "planned"] + ["exploratory"]
    references = workspace["references"]
    references[:] = [r for r in references if r["id"] not in ("comparison-analysis", "report")]
    references.extend(
        [
            dict(
                id="comparison-analysis",
                kind="analysis",
                **artifact(ROOT / "analyses/analysis.toml"),
            ),
            dict(id="report", kind="report", path=f"reports/{ROOT.name}"),
        ]
    )
    index.write_text(tomli_w.dumps(workspace))
    print(
        json.dumps(
            dict(
                cells=len(outcomes),
                contrasts=len(contrasts),
                completed=sum(r["completed"] for r in outcomes),
                failed=sum(r["failed"] for r in outcomes),
            )
        )
    )


if __name__ == "__main__":
    main()
