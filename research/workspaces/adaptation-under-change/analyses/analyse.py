"""Analyse all four adaptation-under-change records and generate styled figures and receipts."""

from __future__ import annotations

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
from brainlesslab.report_style import COLOURS, chart_style, style_axis
from brainlesslab.workspaces import read_workspace

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "reports" / ROOT.name
SEED = 520001
REPETITIONS = 5000
PLAN_IDS = (
    "reversal-single",
    "reversal-double",
    "tracking-interventions",
    "pong-interventions",
)
EXTRA_COLOURS = (*COLOURS, "#9b7e2f", "#5e6f7a")


def artifact(path: Path, **extra: object) -> dict[str, object]:
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        **extra,
    }


def bootstrap_ci(values: np.ndarray, indices: np.ndarray) -> tuple[float | None, float | None, float | None]:
    if not np.isfinite(values).all():
        return (None, None, None)
    draws = values[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975], method="linear")
    return (float(values.mean()), float(lo), float(hi))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_h_interval(
    axis: plt.Axes,
    y_positions: np.ndarray,
    estimates: list[tuple[float | None, float | None, float | None]],
    *,
    colour: str,
    marker: str = "o",
    label: str = "",
) -> None:
    means = np.array([np.nan if e[0] is None else e[0] for e in estimates], dtype=float)
    lows = np.array([np.nan if e[1] is None else e[1] for e in estimates], dtype=float)
    highs = np.array([np.nan if e[2] is None else e[2] for e in estimates], dtype=float)
    axis.hlines(y_positions, lows, highs, color=colour, linewidth=1.6, alpha=0.85)
    axis.plot(
        means,
        y_positions,
        linestyle="none",
        marker=marker,
        markersize=5.5,
        color=colour,
        label=label,
    )


def plot_v_interval(
    axis: plt.Axes,
    x_positions: np.ndarray,
    estimates: list[tuple[float | None, float | None, float | None]],
    *,
    colour: str,
    marker: str = "o",
    label: str = "",
) -> None:
    means = np.array([np.nan if e[0] is None else e[0] for e in estimates], dtype=float)
    lows = np.array([np.nan if e[1] is None else e[1] for e in estimates], dtype=float)
    highs = np.array([np.nan if e[2] is None else e[2] for e in estimates], dtype=float)
    axis.vlines(x_positions, lows, highs, color=colour, linewidth=1.6, alpha=0.85)
    axis.plot(
        x_positions,
        means,
        linestyle="none",
        marker=marker,
        markersize=5.5,
        color=colour,
        label=label,
    )


def main() -> None:
    assets = DRAFT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    ws = read_workspace(ROOT)
    refs_by_plan: dict[str, object] = {}
    for ref in ws.references:
        if ref.kind == "record":
            plan = read_plan(ROOT / ref.path / "request.toml")
            assert plan.id not in refs_by_plan, f"duplicate record for plan {plan.id}"
            refs_by_plan[plan.id] = ref
    assert set(refs_by_plan) == set(PLAN_IDS), f"expected plans {PLAN_IDS}, got {sorted(refs_by_plan)}"
    ordered_refs = [refs_by_plan[pid] for pid in PLAN_IDS]

    gathered: dict[tuple[str, str], dict[str, object]] = {}
    inputs: list[Path] = []
    selected: list[dict[str, object]] = []

    for ref in ordered_refs:
        path = ROOT / ref.path
        checked = inspect_record(path)
        assert checked["checksums_valid"] and checked["status"] == "complete", path
        assert artifact(path / "record.toml")["sha256"] == ref.sha256
        plan = read_plan(path / "request.toml")
        assert plan == read_plan(ROOT / "plans" / f"{plan.id}.toml")
        blocks = plan.evaluation.blocks
        trials_per_block = plan.evaluation.trials_per_block
        assert blocks == 16 and trials_per_block == 4

        selected.append({"id": ref.id, "plan_id": plan.id, "path": ref.path, "sha256": ref.sha256})
        inputs.extend(
            path / name
            for name in (
                "record.toml",
                "request.toml",
                "resolved.toml",
                "trials.csv",
                "seeds.csv",
                "summary/summary.json",
            )
        )
        with (path / "trials.csv").open(encoding="utf-8") as stream:
            trials = list(csv.DictReader(stream))
        with (path / "seeds.csv").open(encoding="utf-8") as stream:
            construction_seeds = {
                (r["target_id"], int(r["block_id"]), int(r["trial_id"])): r["seed"]
                for r in csv.DictReader(stream)
                if r["stream"] == "construction"
            }
        summaries = {
            r["target_id"]: r
            for r in json.loads((path / "summary/summary.json").read_text(encoding="utf-8"))["summaries"]
        }

        plan_worlds: dict[tuple[int, int], str] = {}
        plan_constructions: dict[tuple[str, int], str] = {}
        for target in plan.targets:
            rows = [r for r in trials if r["target_id"] == target.id]
            assert len(rows) == blocks * trials_per_block
            assert {(int(r["block_id"]), int(r["trial_id"])) for r in rows} == {
                (b, t) for b in range(blocks) for t in range(trials_per_block)
            }
            values = np.full((blocks, trials_per_block), np.nan, dtype=float)
            for row in rows:
                b, t = int(row["block_id"]), int(row["trial_id"])
                assert plan_worlds.setdefault((b, t), row["world_seed"]) == row["world_seed"]
                cseed = construction_seeds[(target.id, b, t)]
                assert (
                    plan_constructions.setdefault((target.construction_key, b), cseed) == cseed
                )
                if row["status"] == "completed" and row["raw"]:
                    values[b, t] = float(row["raw"])
            summary = summaries[target.id]
            if np.isfinite(values).all():
                assert np.isclose(values.mean(), summary["outcome"]["raw"], rtol=1e-12, atol=1e-12)
            gathered[(plan.id, target.id)] = {
                "plan_id": plan.id,
                "target": target,
                "block_means": values.mean(axis=1),
                "summary": summary,
                "rows": rows,
                "record": ref.id,
            }

    selection_path = ROOT / "analyses/selection.json"
    selection_path.write_text(json.dumps({"records": selected}, indent=2) + "\n", encoding="utf-8")
    inputs.append(selection_path)

    rng = np.random.Generator(np.random.Philox(SEED))
    indices = rng.integers(16, size=(REPETITIONS, 16))

    outcomes: list[dict[str, object]] = []
    for plan_id in PLAN_IDS:
        plan = read_plan(ROOT / "plans" / f"{plan_id}.toml")
        for target in plan.targets:
            entry = gathered[(plan_id, target.id)]
            block_means: np.ndarray = entry["block_means"]  # type: ignore[assignment]
            summary: dict = entry["summary"]  # type: ignore[assignment]
            rows: list[dict[str, str]] = entry["rows"]  # type: ignore[assignment]
            est = bootstrap_ci(block_means, indices)
            outcome = summary["outcome"]
            adjusted = summary.get("adjusted") or {}
            norm_interval = adjusted.get("interval") or (None, None)
            outcomes.append(
                {
                    "plan_id": plan_id,
                    "task": target.composition.task.kind,
                    "target_id": target.id,
                    "label": target.label,
                    "model": target.composition.node.kind,
                    "outcome_key": outcome["key"],
                    "raw": est[0],
                    "raw_lower": est[1],
                    "raw_upper": est[2],
                    "normalised": outcome.get("normalised"),
                    "normalised_lower": norm_interval[0],
                    "normalised_upper": norm_interval[1],
                    "calibration_id": outcome.get("calibration_id"),
                    "calibration_status": outcome["normalisation_status"],
                    "scoring_window": int(outcome["scoring_window"]),
                    "completed": summary["completed_trials"],
                    "failed": summary["failed_trials"],
                    "blocks": 16,
                    "record": entry["record"],
                }
            )

    contrasts: list[dict[str, object]] = []

    def add_contrast(
        *,
        group: str,
        plan_id: str,
        contrast_id: str,
        label: str,
        diff: np.ndarray,
        outcome_key: str,
    ) -> tuple[float | None, float | None, float | None]:
        est = bootstrap_ci(diff, indices)
        contrasts.append(
            {
                "group": group,
                "plan_id": plan_id,
                "contrast_id": contrast_id,
                "label": label,
                "outcome_key": outcome_key,
                "difference": est[0],
                "lower": est[1],
                "upper": est[2],
                "blocks": 16,
            }
        )
        return est

    def bm(plan_id: str, target_id: str) -> np.ndarray:
        return gathered[(plan_id, target_id)]["block_means"]  # type: ignore[return-value]

    # 1. Reversal contrasts
    reversal_contrasts_plot: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    for plan_id in ("reversal-single", "reversal-double"):
        reversal_contrasts_plot[plan_id] = {}
        for cid, clabel, a, b in (
            ("rstdp_minus_lif", "R-STDP − LIF (unsupervised)", "rstdp", "lif"),
            ("rstdp_minus_esn", "R-STDP − ESN (static)", "rstdp", "esn"),
            ("lif_minus_esn", "LIF (unsupervised) − ESN", "lif", "esn"),
            ("sorn_minus_esn", "SORN − ESN", "sorn", "esn"),
            ("falandays_minus_esn", "Falandays − ESN", "falandays", "esn"),
        ):
            est = add_contrast(
                group="reversal",
                plan_id=plan_id,
                contrast_id=cid,
                label=clabel,
                diff=bm(plan_id, a) - bm(plan_id, b),
                outcome_key="adaptation_accuracy",
            )
            reversal_contrasts_plot[plan_id][cid] = est

    # 2. Timed-freezing contrasts (Tracking & Pong)
    freeze_tracking_contrasts: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    for scale_label in ("s0.3", "s1.0"):
        freeze_tracking_contrasts[scale_label] = {}
        for cid, clabel, a, b in (
            (
                f"falandays_{scale_label}_freeze500_minus_adapting",
                f"Falandays {scale_label}: freeze t=500 − always adapting",
                f"falandays-{scale_label}-freeze-t500",
                f"falandays-{scale_label}-adapting",
            ),
            (
                f"falandays_{scale_label}_freeze500_minus_freeze1",
                f"Falandays {scale_label}: freeze t=500 − freeze t=1",
                f"falandays-{scale_label}-freeze-t500",
                f"falandays-{scale_label}-freeze-t1",
            ),
            (
                f"falandays_{scale_label}_freeze1_minus_adapting",
                f"Falandays {scale_label}: freeze t=1 − always adapting",
                f"falandays-{scale_label}-freeze-t1",
                f"falandays-{scale_label}-adapting",
            ),
        ):
            est = add_contrast(
                group="timed_freezing_tracking",
                plan_id="tracking-interventions",
                contrast_id=cid,
                label=clabel,
                diff=bm("tracking-interventions", a) - bm("tracking-interventions", b),
                outcome_key="track_score",
            )
            freeze_tracking_contrasts[scale_label][cid] = est

    freeze_pong_contrasts: dict[str, dict[str, tuple[float | None, float | None, float | None]]] = {}
    for model_key, display in (("falandays", "Falandays 0.3"), ("sorn", "SORN"), ("rstdp", "R-STDP")):
        freeze_pong_contrasts[model_key] = {}
        for cid, clabel, a, b in (
            (
                f"{model_key}_freeze1800_minus_intact",
                f"{display}: freeze t=1800 − intact",
                f"{model_key}-freeze-t1800",
                f"{model_key}-intact",
            ),
            (
                f"{model_key}_freeze1800_minus_freeze1",
                f"{display}: freeze t=1800 − freeze t=1",
                f"{model_key}-freeze-t1800",
                f"{model_key}-freeze-t1",
            ),
            (
                f"{model_key}_freeze1_minus_intact",
                f"{display}: freeze t=1 − intact",
                f"{model_key}-freeze-t1",
                f"{model_key}-intact",
            ),
        ):
            est = add_contrast(
                group="timed_freezing_pong",
                plan_id="pong-interventions",
                contrast_id=cid,
                label=clabel,
                diff=bm("pong-interventions", a) - bm("pong-interventions", b),
                outcome_key="hit_rate",
            )
            freeze_pong_contrasts[model_key][cid] = est

    # 3. Mid-trial lesion contrasts (Tracking & Pong)
    tracking_lesion_pairs = (
        ("falandays_s0.3_adapting", "Falandays 0.3 (adapting)", "falandays-s0.3-adapting", "falandays-s0.3-lesion-t1000"),
        ("falandays_s0.3_frozen", "Falandays 0.3 (frozen t=1)", "falandays-s0.3-freeze-t1", "falandays-s0.3-freeze-t1-lesion-t1000"),
        ("falandays_s1.0_adapting", "Falandays 1.0 (adapting)", "falandays-s1.0-adapting", "falandays-s1.0-lesion-t1000"),
        ("falandays_s1.0_frozen", "Falandays 1.0 (frozen t=1)", "falandays-s1.0-freeze-t1", "falandays-s1.0-freeze-t1-lesion-t1000"),
        ("sorn_adapting", "SORN (adapting)", "sorn-adapting", "sorn-lesion-t1000"),
        ("lif_plastic", "LIF (plastic)", "lif-plastic-intact", "lif-plastic-lesion-t1000"),
        ("lif_static", "LIF (static)", "lif-static-intact", "lif-static-lesion-t1000"),
        ("rstdp", "R-STDP", "rstdp-intact", "rstdp-lesion-t1000"),
        ("esn_static", "ESN (static)", "esn-intact", "esn-lesion-t1000"),
    )
    tracking_lesion_est: list[tuple[float | None, float | None, float | None]] = []
    for cid, clabel, intact_id, lesion_id in tracking_lesion_pairs:
        est = add_contrast(
            group="lesion_tracking",
            plan_id="tracking-interventions",
            contrast_id=f"{cid}_lesion_minus_intact",
            label=f"{clabel}: lesion t=1000 − intact",
            diff=bm("tracking-interventions", lesion_id) - bm("tracking-interventions", intact_id),
            outcome_key="track_score",
        )
        tracking_lesion_est.append(est)

    # Difference-in-differences: does synaptic plasticity buffer Falandays against lesion?
    for scale_label in ("s0.3", "s1.0"):
        adapt_drop = bm("tracking-interventions", f"falandays-{scale_label}-lesion-t1000") - bm(
            "tracking-interventions", f"falandays-{scale_label}-adapting"
        )
        frozen_drop = bm("tracking-interventions", f"falandays-{scale_label}-freeze-t1-lesion-t1000") - bm(
            "tracking-interventions", f"falandays-{scale_label}-freeze-t1"
        )
        add_contrast(
            group="lesion_buffering_tracking",
            plan_id="tracking-interventions",
            contrast_id=f"falandays_{scale_label}_adapting_minus_frozen_lesion_effect",
            label=f"Falandays {scale_label}: (lesion − intact) adapting − frozen",
            diff=adapt_drop - frozen_drop,
            outcome_key="track_score",
        )

    pong_lesion_pairs = (
        ("falandays_s0.3", "Falandays 0.3", "falandays-intact", "falandays-lesion-t3600"),
        ("sorn", "SORN", "sorn-intact", "sorn-lesion-t3600"),
        ("rstdp", "R-STDP", "rstdp-intact", "rstdp-lesion-t3600"),
        ("esn_static", "ESN (static)", "esn-intact", "esn-lesion-t3600"),
    )
    pong_lesion_est: list[tuple[float | None, float | None, float | None]] = []
    for cid, clabel, intact_id, lesion_id in pong_lesion_pairs:
        est = add_contrast(
            group="lesion_pong",
            plan_id="pong-interventions",
            contrast_id=f"{cid}_lesion_minus_intact",
            label=f"{clabel}: lesion t=3600 − intact",
            diff=bm("pong-interventions", lesion_id) - bm("pong-interventions", intact_id),
            outcome_key="hit_rate",
        )
        pong_lesion_est.append(est)

    # --- Figure 1: Reversal comparison ---
    with chart_style():
        fig, (ax_left, ax_right) = plt.subplots(
            1, 2, figsize=(9.4, 4.4), layout="constrained", gridspec_kw={"width_ratios": [1.08, 1.08]}
        )
        models = ("falandays", "sorn", "lif", "rstdp", "esn")
        model_labels = ("Falandays", "SORN", "LIF\n(STDP+IP)", "R-STDP\n(3-factor)", "ESN\n(static)")
        x = np.arange(len(models), dtype=float)
        single_vals = [bootstrap_ci(bm("reversal-single", m), indices) for m in models]
        double_vals = [bootstrap_ci(bm("reversal-double", m), indices) for m in models]
        plot_v_interval(ax_left, x - 0.14, single_vals, colour=COLOURS[0], marker="o", label="Single reversal (1×)")
        plot_v_interval(ax_left, x + 0.14, double_vals, colour=COLOURS[1], marker="s", label="Double reversal (2×)")
        ax_left.axhline(0.5, color="#777777", linestyle="--", linewidth=0.9, label="Analytic chance (0.50)")
        style_axis(ax_left)
        ax_left.set_xticks(x, model_labels)
        ax_left.set_ylim(0.35, 0.64)
        ax_left.set_ylabel("Post-reversal adaptation_accuracy")
        ax_left.set_title("Native accuracy (16 post-reversal rounds)")
        ax_left.legend(loc="upper right", fontsize=8)

        c_keys = (
            ("rstdp_minus_lif", "R-STDP − LIF"),
            ("rstdp_minus_esn", "R-STDP − ESN"),
            ("lif_minus_esn", "LIF − ESN"),
            ("sorn_minus_esn", "SORN − ESN"),
            ("falandays_minus_esn", "Falandays − ESN"),
        )
        y = np.arange(len(c_keys), dtype=float)
        s_contrasts = [reversal_contrasts_plot["reversal-single"][k] for k, _ in c_keys]
        d_contrasts = [reversal_contrasts_plot["reversal-double"][k] for k, _ in c_keys]
        plot_h_interval(ax_right, y + 0.14, s_contrasts, colour=COLOURS[0], marker="o", label="Single reversal")
        plot_h_interval(ax_right, y - 0.14, d_contrasts, colour=COLOURS[1], marker="s", label="Double reversal")
        ax_right.axvline(0.0, color="#777777", linewidth=0.8)
        ax_right.set_axisbelow(True)
        ax_right.grid(axis="x")
        ax_right.spines[["top", "right"]].set_visible(False)
        ax_right.set_yticks(y, [lbl for _, lbl in c_keys])
        ax_right.set_ylim(len(c_keys) - 0.45, -0.75)
        ax_right.set_xlabel("Paired difference in adaptation_accuracy")
        ax_right.set_title("Paired model contrasts (95% block CI)")
        ax_right.legend(loc="upper right", ncol=2, fontsize=8)
        fig.savefig(assets / "reversal-comparison.png")
        plt.close(fig)

    # --- Figure 2: Timed freezing ---
    with chart_style():
        fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.2), layout="constrained")

        # Top-left: Tracking Falandays native scores
        ax = axes[0, 0]
        x_t = np.array([0.0, 1.0])
        for offset, suffix, label, col, mk in (
            (-0.20, "adapting", "Always adapting", COLOURS[0], "o"),
            (0.00, "freeze-t500", "Freeze weights t=500", COLOURS[2], "s"),
            (0.20, "freeze-t1", "Freeze weights t=1", COLOURS[1], "^"),
        ):
            vals = [
                bootstrap_ci(bm("tracking-interventions", f"falandays-{s}-{suffix}"), indices)
                for s in ("s0.3", "s1.0")
            ]
            plot_v_interval(ax, x_t + offset, vals, colour=col, marker=mk, label=label)
        style_axis(ax)
        ax.set_xticks(x_t, ["Falandays\nscale 0.3", "Falandays\nscale 1.0"])
        ax.set_ylabel("Native track_score")
        ax.set_title("Tracking: timed weight freezing")
        ax.legend(loc="lower left", fontsize=8)

        # Top-right: Tracking paired freezing contrasts
        ax = axes[0, 1]
        y_tc = np.arange(4, dtype=float)
        tc_rows = (
            ("s0.3: t=500 − adapting", freeze_tracking_contrasts["s0.3"]["falandays_s0.3_freeze500_minus_adapting"], COLOURS[2], "s"),
            ("s0.3: t=500 − freeze t=1", freeze_tracking_contrasts["s0.3"]["falandays_s0.3_freeze500_minus_freeze1"], COLOURS[1], "^"),
            ("s1.0: t=500 − adapting", freeze_tracking_contrasts["s1.0"]["falandays_s1.0_freeze500_minus_adapting"], COLOURS[2], "s"),
            ("s1.0: t=500 − freeze t=1", freeze_tracking_contrasts["s1.0"]["falandays_s1.0_freeze500_minus_freeze1"], COLOURS[1], "^"),
        )
        for idx, (_, est, col, mk) in enumerate(tc_rows):
            plot_h_interval(ax, np.array([float(idx)]), [est], colour=col, marker=mk)
        ax.axvline(0.0, color="#777777", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y_tc, [r[0] for r in tc_rows])
        ax.invert_yaxis()
        ax.set_xlabel("Paired difference in track_score")
        ax.set_title("Tracking: paired freezing contrasts")

        # Bottom-left: Pong native hit_rate
        ax = axes[1, 0]
        x_p = np.array([0.0, 1.0, 2.0])
        for offset, suffix, label, col, mk in (
            (-0.20, "intact", "Always adapting", COLOURS[0], "o"),
            (0.00, "freeze-t1800", "Freeze weights t=1800", COLOURS[2], "s"),
            (0.20, "freeze-t1", "Freeze weights t=1", COLOURS[1], "^"),
        ):
            vals = [
                bootstrap_ci(bm("pong-interventions", f"{m}-{suffix}"), indices)
                for m in ("falandays", "sorn", "rstdp")
            ]
            plot_v_interval(ax, x_p + offset, vals, colour=col, marker=mk, label=label)
        style_axis(ax)
        ax.set_xticks(x_p, ["Falandays\nscale 0.3", "SORN\nbudget 1.0", "R-STDP\n(3-factor)"])
        ax.set_ylabel("Native hit_rate")
        ax.set_title("Pong: timed weight freezing")
        ax.legend(loc="upper right", fontsize=8)

        # Bottom-right: Pong paired freezing contrasts
        ax = axes[1, 1]
        pc_rows = (
            ("Falandays: t=1800 − intact", freeze_pong_contrasts["falandays"]["falandays_freeze1800_minus_intact"], COLOURS[2], "s"),
            ("Falandays: t=1800 − t=1", freeze_pong_contrasts["falandays"]["falandays_freeze1800_minus_freeze1"], COLOURS[1], "^"),
            ("SORN: t=1800 − intact", freeze_pong_contrasts["sorn"]["sorn_freeze1800_minus_intact"], COLOURS[2], "s"),
            ("SORN: t=1800 − t=1", freeze_pong_contrasts["sorn"]["sorn_freeze1800_minus_freeze1"], COLOURS[1], "^"),
            ("R-STDP: t=1800 − intact", freeze_pong_contrasts["rstdp"]["rstdp_freeze1800_minus_intact"], COLOURS[2], "s"),
            ("R-STDP: t=1800 − t=1", freeze_pong_contrasts["rstdp"]["rstdp_freeze1800_minus_freeze1"], COLOURS[1], "^"),
        )
        y_pc = np.arange(len(pc_rows), dtype=float)
        for idx, (_, est, col, mk) in enumerate(pc_rows):
            plot_h_interval(ax, np.array([float(idx)]), [est], colour=col, marker=mk)
        ax.axvline(0.0, color="#777777", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y_pc, [r[0] for r in pc_rows])
        ax.invert_yaxis()
        ax.set_xlabel("Paired difference in hit_rate")
        ax.set_title("Pong: paired freezing contrasts")

        fig.savefig(assets / "timed-freezing.png")
        plt.close(fig)

    # --- Figure 3: Mid-trial 25% node lesion recovery ---
    with chart_style():
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(9.6, 8.2),
            layout="constrained",
            gridspec_kw={"height_ratios": [1.85, 1.0]},
        )

        # Top-left: Tracking intact vs lesioned native track_score
        ax = axes[0, 0]
        y_tl = np.arange(len(tracking_lesion_pairs), dtype=float)
        intact_t = [bootstrap_ci(bm("tracking-interventions", row[2]), indices) for row in tracking_lesion_pairs]
        lesion_t = [bootstrap_ci(bm("tracking-interventions", row[3]), indices) for row in tracking_lesion_pairs]
        plot_h_interval(ax, y_tl - 0.14, intact_t, colour=COLOURS[0], marker="o", label="Intact")
        plot_h_interval(ax, y_tl + 0.14, lesion_t, colour=COLOURS[1], marker="s", label="25% lesion (t=1000)")
        ax.axvline(0.0, color="#999999", linestyle=":", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y_tl, [row[1] for row in tracking_lesion_pairs])
        ax.invert_yaxis()
        ax.set_xlabel("Native track_score")
        ax.set_title("Tracking: intact vs mid-trial lesion")
        ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=8)

        # Top-right: Tracking paired lesion - intact contrast
        ax = axes[0, 1]
        plot_h_interval(ax, y_tl, tracking_lesion_est, colour=COLOURS[3], marker="D")
        ax.axvline(0.0, color="#777777", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y_tl, ["" for _ in tracking_lesion_pairs])
        ax.invert_yaxis()
        ax.set_xlabel("Paired lesion − intact (track_score)")
        ax.set_title("Tracking: lesion impact (95% block CI)")

        # Bottom-left: Pong intact vs lesioned native hit_rate
        ax = axes[1, 0]
        y_pl = np.arange(len(pong_lesion_pairs), dtype=float)
        intact_p = [bootstrap_ci(bm("pong-interventions", row[2]), indices) for row in pong_lesion_pairs]
        lesion_p = [bootstrap_ci(bm("pong-interventions", row[3]), indices) for row in pong_lesion_pairs]
        plot_h_interval(ax, y_pl - 0.14, intact_p, colour=COLOURS[0], marker="o", label="Intact")
        plot_h_interval(ax, y_pl + 0.14, lesion_p, colour=COLOURS[1], marker="s", label="25% lesion (t=3600)")
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y_pl, [row[1] for row in pong_lesion_pairs])
        ax.set_ylim(len(pong_lesion_pairs) - 0.45, -0.80)
        ax.set_xlabel("Native hit_rate")
        ax.set_title("Pong: intact vs mid-trial lesion")
        ax.legend(loc="upper left", ncol=2, fontsize=8)

        # Bottom-right: Pong paired lesion - intact contrast
        ax = axes[1, 1]
        plot_h_interval(ax, y_pl, pong_lesion_est, colour=COLOURS[3], marker="D")
        ax.axvline(0.0, color="#777777", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.grid(axis="x")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(y_pl, ["" for _ in pong_lesion_pairs])
        ax.set_ylim(len(pong_lesion_pairs) - 0.45, -0.80)
        ax.set_xlabel("Paired lesion − intact (hit_rate)")
        ax.set_title("Pong: lesion impact (95% block CI)")

        fig.savefig(assets / "lesion-recovery.png")
        plt.close(fig)

    # Write CSVs and JSON
    outcomes_csv = assets / "outcomes.csv"
    contrasts_csv = assets / "contrasts.csv"
    write_csv(outcomes_csv, outcomes)
    write_csv(contrasts_csv, contrasts)

    results_json = ROOT / "analyses/results.json"
    results_json.write_text(
        json.dumps(
            {
                "outcomes": outcomes,
                "contrasts": contrasts,
                "blocks": 16,
                "trials_per_block": 4,
                "total_trials": sum(int(o["completed"]) + int(o["failed"]) for o in outcomes),
                "bootstrap_seed": SEED,
                "bootstrap_repetitions": REPETITIONS,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )

    outputs = [
        assets / "reversal-comparison.png",
        assets / "timed-freezing.png",
        assets / "lesion-recovery.png",
        outcomes_csv,
        contrasts_csv,
        results_json,
    ]

    # Retain exact source snapshots for receipt validation
    source_analysis = ROOT / "analyses/source-analysis.py"
    source_analysis.write_bytes(Path(__file__).read_bytes())
    import brainlesslab.report_style as report_style_mod

    source_style = ROOT / "analyses/source-report-style.py"
    source_style.write_bytes(Path(report_style_mod.__file__).read_bytes())

    receipt = {
        "format": "brainlesslab-analysis",
        "format_version": 1,
        "id": "adaptation-under-change-analysis",
        "command": f"uv run python {Path(__file__).relative_to(ROOT.parents[2])}",
        "environment": f"Python {platform.python_version()}; {platform.platform()}; "
        + "; ".join(
            f"{p} {importlib.metadata.version(p)}"
            for p in ("numpy", "matplotlib", "quadrants", "brainlesslab")
        ),
        "seeds": [str(SEED)],
        "method": (
            "Average four full-reset trials per independent wiring block (16 blocks per condition); "
            "shared Philox block resampling indices within each plan; 5,000 bootstrap draws; "
            "pointwise 95% percentile intervals. Retain analytic null-adjusted reversal accuracy "
            "and native Tracking and Pong task outcomes without unverified empirical calibration."
        ),
        "independent_unit": "construction block",
        "status": "completed",
        "source": [artifact(source_analysis), artifact(source_style)],
        "inputs": [artifact(p, selection="All declared targets and trials") for p in inputs],
        "outputs": [artifact(p) for p in outputs],
    }
    analysis_toml = ROOT / "analyses/analysis.toml"
    analysis_toml.write_text(tomli_w.dumps(receipt), encoding="utf-8")

    # Update workspace.toml with full metadata, plans, records, analysis, and report
    ws_path = ROOT / "workspace.toml"
    ws_data = tomllib.loads(ws_path.read_text(encoding="utf-8"))
    ws_data["question"] = (
        "When a task or network changes mid-trial through hidden rule reversals, "
        "timed weight freezing or structural node lesions, when does unsupervised "
        "local homeostasis help and when does three-factor reward modulation make a difference?"
    )
    ws_data["authors"] = ["Ben Gaskin"]
    ws_data["tags"] = [
        "adaptation",
        "reversal",
        "freezing",
        "lesion",
        "falandays",
        "sorn",
        "lif",
        "rstdp",
        "esn",
        "exploratory",
    ]
    existing_records = [r for r in ws_data.get("references", []) if r["kind"] == "record"]
    plan_refs = [
        {
            "id": pid,
            "kind": "plan",
            **artifact(ROOT / "plans" / f"{pid}.toml"),
        }
        for pid in PLAN_IDS
    ]
    ws_data["references"] = [
        *plan_refs,
        *existing_records,
        {
            "id": "adaptation-under-change-analysis",
            "kind": "analysis",
            **artifact(analysis_toml),
        },
        {
            "id": "report",
            "kind": "report",
            "path": f"reports/{ROOT.name}",
        },
    ]
    ws_path.write_text(tomli_w.dumps(ws_data), encoding="utf-8")

    print(
        json.dumps(
            {
                "outcomes": len(outcomes),
                "contrasts": len(contrasts),
                "completed_trials": sum(int(o["completed"]) for o in outcomes),
                "failed_trials": sum(int(o["failed"]) for o in outcomes),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
