"""Restyle the recorded final estimates with the shared report chart conventions."""

import importlib.util
import json
import os
import tomllib
from pathlib import Path

import tomli_w

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


study = module("recorded_analysis", ROOT / "analyses/source-analysis-final.py")
style_source = ROOT / "analyses/source-report-style-v2.py"
style = module("recorded_style", style_source)
result_path = ROOT / "analyses/results-final.json"
results = json.loads(result_path.read_text())
draft = ROOT / "reports/initialisation-plasticity"
assets = draft / "assets"
outputs = []
outcomes = {"track_score": "Tracking score", "hit_rate": "Hit rate", "fitness": "Survival (world steps)", "recall_accuracy": "Recall accuracy"}
policies = list(study.POLICIES)
labels = ("Both adapting", "Targets adapting", "Weights adapting", "Both frozen")


def scale_axis(axis):
    axis.set_xscale("symlog", linthresh=.01)
    axis.set_xlim(-.0008, 3.4)
    axis.set_xticks([0, .01, .03, .1, .3, 1, 3], ["0", "0.01", "0.03", "0.1", "0.3", "1", "3"])
    axis.minorticks_off()
    style.style_axis(axis)


with style.chart_style():
    for task in results["tasks"]:
        name = study.TASK_NAMES[task["task"]]
        unit = outcomes[task["cells"][0]["outcome_key"]]
        fig, axes = plt.subplots(2, 2, figsize=(8, 6.7), sharex=True, sharey=True, layout="constrained")
        for axis, policy, label, colour in zip(axes.flat, policies, labels, style.COLOURS, strict=True):
            cells = sorted((cell for cell in task["cells"] if cell["condition"] == policy), key=lambda cell: cell["scale"])
            style.plot_interval(axis, [cell["scale"] for cell in cells], [(cell["raw"], cell["raw_lower"], cell["raw_upper"]) for cell in cells], colour=colour)
            scale_axis(axis)
            axis.set_title(label, loc="left", color=colour)
        fig.suptitle(f"{name} · task outcomes", fontsize=14, x=.08, ha="left")
        fig.supxlabel("Initial recurrent weight multiplier", fontsize=10)
        fig.supylabel(unit, fontsize=10)
        path = assets / f"styled-{task['task']}-curves.png"
        fig.savefig(path)
        plt.close(fig)
        outputs.append(path)
        fig, axes = plt.subplots(3, 1, figsize=(7.2, 8.8), sharex=True, layout="constrained")
        series = (("frozen-weight", 0, 1, ""), ("targets-with-weights-on", 1, 0, "Weights adapting"), ("targets-with-weights-off", 1, 1, "Weights frozen"), ("interaction", 2, 3, ""))
        for key, index, colour, label in series:
            cells = sorted((cell for cell in task["contrasts"] if cell["contrast"] == key), key=lambda cell: cell["scale"])
            style.plot_interval(axes[index], [cell["scale"] for cell in cells], [(cell["estimate"], cell["lower"], cell["upper"]) for cell in cells], colour=style.COLOURS[colour], label=label, marker="s" if key == "targets-with-weights-off" else "o")
        for axis, title in zip(axes, ("Frozen-weight advantage", "Target adaptation effect", "Weight × target interaction"), strict=True):
            scale_axis(axis)
            axis.axhline(0, color="#777777", linewidth=.8, linestyle="--", zorder=0)
            axis.set_title(title, loc="left")
        axes[1].legend(loc="upper left", bbox_to_anchor=(0, 1.02), ncol=2, fontsize=8)
        fig.suptitle(f"{name} · paired contrasts", fontsize=14, x=.08, ha="left")
        fig.supylabel(f"Difference in {unit.lower()}", fontsize=10)
        fig.supxlabel("Initial recurrent weight multiplier", fontsize=10)
        path = assets / f"styled-{task['task']}-contrasts.png"
        fig.savefig(path)
        plt.close(fig)
        outputs.append(path)

original_receipt = ROOT / "analyses/analysis-final.toml"
receipt = tomllib.loads(original_receipt.read_text())
inputs = [result_path, original_receipt, *[ROOT / item["path"] for item in receipt["inputs"]]]
study.receipt("chart-presentation-v2", [Path(__file__), style_source, ROOT / "analyses/source-analysis-final.py"], inputs, outputs, "uv run --locked --extra reports python analyses/present-charts.py", "Presentation of the exact retained final means and pointwise 95% intervals. Outcome panels share axes; all sampled scales remain visible. No estimates, endpoints or trial selections are changed. Lines connect sampled means without smoothing. The source analysis receipt retains the statistical procedure.", [])
spec_path = draft / "report.toml"
spec = tomllib.loads(spec_path.read_text())
for view in spec["views"]:
    if view["asset"].endswith(("-curves.png", "-contrasts.png")):
        view["asset"] = view["asset"].replace("assets/final-", "assets/styled-")
        view["analysis"] = "analyses/chart-presentation-v2.toml"
        task = next(task for task in results["tasks"] if view["id"].startswith(task["task"].replace("_", "-") + "-"))
        original = next(item for item in results["views"] if item["id"] == view["id"])
        view["caption"] = original["caption"]
        explanation = (
            f" Raw {task['cells'][0]['outcome_key']}; {results['blocks']} independent wiring blocks "
            f"× {results['trials_per_block']} trials per cell. Points show means; shaded bands and "
            "vertical lines show intervals. Zero is shown alongside a logarithmic scale."
        )
        if view["asset"].endswith("-curves.png"):
            explanation += " The outcome panels share axes."
        view["caption"] += explanation
spec_path.write_text(tomli_w.dumps(spec))
print(json.dumps({"figures": len(outputs), "estimates": "unchanged", "receipt": "analyses/chart-presentation-v2.toml"}))
