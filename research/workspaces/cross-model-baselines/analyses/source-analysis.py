"""Analyse all four cross-model baseline tasks and generate styled figures and receipts."""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import tomllib
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import tomli_w
from brainlesslab import ExecutionSpec, decode_continuous, execute, read_plan
from brainlesslab.records import inspect_record
from brainlesslab.report_style import COLOURS, chart_style, plot_interval, style_axis
from brainlesslab.workspaces import read_workspace

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "reports" / ROOT.name

BOOTSTRAP_SEED = 2026120401
BOOTSTRAP_DRAWS = 5000
NARMA_SPLIT_SEED = 510301
NARMA_PERM_SEED = 510302
MC_SPLIT_SEED = 510401
MC_PERM_SEED = 510402

CONDITIONS: tuple[tuple[str, str, str, str], ...] = (
    ("falandays-adapting", "Falandays adapting", "falandays", "adapting"),
    ("falandays-frozen", "Falandays frozen", "falandays", "frozen"),
    ("sorn-adapting", "SORN adapting", "sorn", "adapting"),
    ("sorn-frozen", "SORN frozen", "sorn", "frozen"),
    ("esn-sr05", "ESN (sr = 0.5)", "esn", "sr05"),
    ("esn-sr09", "ESN (sr = 0.9)", "esn", "sr09"),
    ("lif-static", "LIF static", "lif", "static"),
    ("lif-plastic", "LIF plastic", "lif", "plastic"),
)
CONDITION_ORDER = tuple(c[0] for c in CONDITIONS)
CONDITION_LABEL = {c[0]: c[1] for c in CONDITIONS}
CONDITION_FAMILY = {c[0]: c[2] for c in CONDITIONS}
FAMILY_COLOUR = {
    "falandays": COLOURS[0],
    "sorn": COLOURS[1],
    "esn": COLOURS[2],
    "lif": COLOURS[3],
}
FAMILY_TITLE = {
    "falandays": "Falandays",
    "sorn": "SORN",
    "esn": "ESN",
    "lif": "LIF",
}
ADAPTING_TARGETS = {"falandays-adapting", "sorn-adapting", "lif-plastic", "esn-sr09"}

PAIRED_CONTRASTS: tuple[tuple[str, str, str], ...] = (
    ("falandays-adapting-vs-frozen", "falandays-adapting", "falandays-frozen"),
    ("sorn-adapting-vs-frozen", "sorn-adapting", "sorn-frozen"),
    ("esn-sr09-vs-sr05", "esn-sr09", "esn-sr05"),
    ("lif-plastic-vs-static", "lif-plastic", "lif-static"),
    ("falandays-adapting-vs-esn-sr09", "falandays-adapting", "esn-sr09"),
    ("sorn-adapting-vs-esn-sr09", "sorn-adapting", "esn-sr09"),
    ("sorn-adapting-vs-falandays-adapting", "sorn-adapting", "falandays-adapting"),
    ("lif-plastic-vs-esn-sr09", "lif-plastic", "esn-sr09"),
)


def artifact(path: Path, **extra: Any) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(ROOT)),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        **extra,
    }


def bootstrap_ci(values: np.ndarray, indices: np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("non-finite block values encountered in bootstrap")
    draws = arr[indices].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return (float(arr.mean()), float(lo), float(hi))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_horizontal_forest(
    ax: Any,
    y_positions: np.ndarray,
    rows: list[tuple[str, float, float, float]],
    *,
    null_band: tuple[float, float, float] | None = None,
    paired_nulls: list[tuple[float, float, float]] | None = None,
    xlabel: str,
    title: str,
    show_ylabels: bool,
    zero_line: bool = True,
) -> None:
    if null_band is not None:
        mean_n, lo_n, hi_n = null_band
        ax.axvspan(lo_n, hi_n, color="#8c8c88", alpha=0.18, linewidth=0, zorder=1)
        ax.axvline(
            mean_n,
            color="#666662",
            linestyle="--",
            linewidth=1.0,
            zorder=2,
            label="Random-action null",
        )
    if zero_line:
        ax.axvline(0.0, color="#a8a8a4", linestyle=":", linewidth=0.8, zorder=1)

    for idx, (tid, mean, lo, hi) in enumerate(rows):
        y = y_positions[idx]
        fam = CONDITION_FAMILY[tid]
        colour = FAMILY_COLOUR[fam]
        marker = "o" if tid in ADAPTING_TARGETS else "s"
        y_main = y - (0.14 if paired_nulls is not None else 0.0)
        ax.hlines(y_main, lo, hi, color=colour, linewidth=1.8, alpha=0.85, zorder=4)
        ax.plot(
            mean,
            y_main,
            marker=marker,
            markersize=5.8,
            color=colour,
            markeredgecolor="white",
            markeredgewidth=0.6,
            zorder=5,
        )
        if paired_nulls is not None:
            nm, nlo, nhi = paired_nulls[idx]
            y_null = y + 0.16
            ax.hlines(y_null, nlo, nhi, color="#7d7d79", linewidth=1.1, alpha=0.8, zorder=3)
            ax.plot(
                nm,
                y_null,
                marker=marker,
                markersize=4.3,
                color="white",
                markeredgecolor="#666662",
                markeredgewidth=0.9,
                zorder=4,
            )

    # Subtle family dividers
    for sep in (1.5, 3.5, 5.5):
        ax.axhline(sep, color="#e6e6e1", linewidth=0.7, zorder=0)

    style_axis(ax)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_yticks(y_positions)
    if show_ylabels:
        ax.set_yticklabels([CONDITION_LABEL[r[0]] for r in rows])
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title)


def main() -> None:
    assets = DRAFT / "assets"
    assets.mkdir(parents=True, exist_ok=True)

    ws = read_workspace(ROOT)
    record_refs = [r for r in ws.references if r.kind == "record"]
    assert len(record_refs) == 4, f"Expected 4 attached records, found {len(record_refs)}"

    inputs: list[Path] = []
    selected: list[dict[str, Any]] = []
    records_by_task: dict[str, dict[str, Any]] = {}

    for ref in record_refs:
        path = ROOT / ref.path
        checked = inspect_record(path)
        assert checked["checksums_valid"] and checked["status"] == "complete", path
        assert artifact(path / "record.toml")["sha256"] == ref.sha256
        plan = read_plan(path / "request.toml")
        submitted = read_plan(ROOT / "plans" / f"{plan.id}.toml")
        assert plan == submitted, f"Plan mismatch for {plan.id}"
        task_kind = plan.targets[0].composition.task.kind
        selected.append({"id": ref.id, "path": ref.path, "sha256": ref.sha256, "task": task_kind})
        record_files = [
            "record.toml",
            "request.toml",
            "resolved.toml",
            "trials.csv",
            "seeds.csv",
            "summary/summary.json",
        ]
        if (path / "calibration.json").is_file():
            record_files.append("calibration.json")
        inputs.extend(path / name for name in record_files)

        with (path / "trials.csv").open(encoding="utf-8") as stream:
            trials = list(csv.DictReader(stream))
        with (path / "seeds.csv").open(encoding="utf-8") as stream:
            construction_seeds = {
                (r["target_id"], int(r["block_id"]), int(r["trial_id"])): r["seed"]
                for r in csv.DictReader(stream)
                if r["stream"] == "construction"
            }
        summary_doc = json.loads((path / "summary/summary.json").read_text(encoding="utf-8"))
        summaries = {r["target_id"]: r for r in summary_doc["summaries"]}
        calibrations = (
            json.loads((path / "calibration.json").read_text(encoding="utf-8"))["calibrations"]
            if (path / "calibration.json").is_file()
            else []
        )
        records_by_task[task_kind] = {
            "ref": ref,
            "path": path,
            "plan": plan,
            "trials": trials,
            "construction_seeds": construction_seeds,
            "summaries": summaries,
            "calibrations": calibrations,
        }

    assert set(records_by_task) == {"tracking", "pong", "narma10", "linear_memory_capacity"}

    selection_path = ROOT / "analyses/selection.json"
    selection_path.write_text(
        json.dumps({"records": selected}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    inputs.append(selection_path)

    rng_cl = np.random.Generator(np.random.Philox(BOOTSTRAP_SEED))
    idx_16 = rng_cl.integers(16, size=(BOOTSTRAP_DRAWS, 16))
    rng_rc = np.random.Generator(np.random.Philox(BOOTSTRAP_SEED + 1))
    idx_8 = rng_rc.integers(8, size=(BOOTSTRAP_DRAWS, 8))

    closed_loop_rows: list[dict[str, Any]] = []
    closed_loop_blocks: dict[tuple[str, str], np.ndarray] = {}
    null_bands: dict[str, tuple[float, float, float]] = {}

    for task in ("tracking", "pong"):
        rec = records_by_task[task]
        plan = rec["plan"]
        assert plan.evaluation.blocks == 16 and plan.evaluation.trials_per_block == 4
        trials = rec["trials"]
        cseeds = rec["construction_seeds"]
        summaries = rec["summaries"]
        cal = rec["calibrations"][0]
        null_bands[task] = (
            float(cal["null_mean"]),
            float(cal["null_interval"][0]),
            float(cal["null_interval"][1]),
        )

        world_check: dict[tuple[int, int], str] = {}
        const_check: dict[tuple[str, int], str] = {}
        for tid in CONDITION_ORDER:
            rows = [r for r in trials if r["target_id"] == tid]
            assert len(rows) == 64
            values = np.full((16, 4), np.nan)
            fam = CONDITION_FAMILY[tid]
            for row in rows:
                b, t = int(row["block_id"]), int(row["trial_id"])
                assert row["status"] == "completed", row
                assert world_check.setdefault((b, t), row["world_seed"]) == row["world_seed"]
                seed = cseeds[(tid, b, t)]
                assert const_check.setdefault((fam, b), seed) == seed
                values[b, t] = float(row["raw"])
            block_means = values.mean(axis=1)
            summary = summaries[tid]
            assert np.isclose(block_means.mean(), summary["outcome"]["raw"], rtol=1e-12, atol=1e-12)
            mean, lo, hi = bootstrap_ci(block_means, idx_16)
            closed_loop_blocks[(task, tid)] = block_means
            outcome = summary["outcome"]
            adjusted = summary.get("adjusted") or {}
            norm_int = adjusted.get("interval") or (None, None)
            closed_loop_rows.append(
                {
                    "task": task,
                    "target_id": tid,
                    "label": CONDITION_LABEL[tid],
                    "family": fam,
                    "outcome_key": outcome["key"],
                    "raw_mean": mean,
                    "raw_ci_lower": lo,
                    "raw_ci_upper": hi,
                    "normalised_mean": outcome["normalised"],
                    "normalised_ci_lower": norm_int[0],
                    "normalised_ci_upper": norm_int[1],
                    "calibration_id": outcome["calibration_id"],
                    "calibration_status": outcome["normalisation_status"],
                    "invalid_denominator_draws": adjusted.get("invalid_denominator_draws", 0),
                    "null_mean": cal["null_mean"],
                    "null_ci_lower": cal["null_interval"][0],
                    "null_ci_upper": cal["null_interval"][1],
                    "blocks": 16,
                    "trials_per_block": 4,
                    "completed_trials": summary["completed_trials"],
                    "failed_trials": summary["failed_trials"],
                    "scoring_window": int(rows[0]["scoring_window"]),
                    "record": rec["ref"].id,
                }
            )

    # Offline continuous reservoir decoding for NARMA-10 and Linear Memory Capacity
    exe_rc = ExecutionSpec(
        backend="cpu",
        batch_size=32,
        cpu_threads=1,
        memory_budget_bytes=512 * 1024 * 1024,
        recording="rc_states",
        recording_budget_bytes=256 * 1024 * 1024,
    )
    dynamical_rows: list[dict[str, Any]] = []
    dynamical_blocks: dict[tuple[str, str], np.ndarray] = {}
    dynamical_null_blocks: dict[tuple[str, str], np.ndarray] = {}
    mc_per_lag_summary: dict[str, list[dict[str, float]]] = {}

    for task, split_seed, perm_seed in (
        ("narma10", NARMA_SPLIT_SEED, NARMA_PERM_SEED),
        ("linear_memory_capacity", MC_SPLIT_SEED, MC_PERM_SEED),
    ):
        rec = records_by_task[task]
        plan = rec["plan"]
        assert plan.evaluation.blocks == 8 and plan.evaluation.trials_per_block == 10
        res = execute(plan, exe_rc)

        # Verify bit-for-bit trial identity against attached portable record
        rec_trials = {
            (r["target_id"], int(r["block_id"]), int(r["trial_id"])): (
                r["world_seed"],
                r["wiring_id"],
                r["status"],
            )
            for r in rec["trials"]
        }
        assert len(res.trials) == len(rec_trials) == 8 * 8 * 10
        for trial in res.trials:
            key = (trial.target_id, trial.block_id, trial.trial_id)
            assert (trial.world_seed, trial.wiring_id, trial.status) == rec_trials[key]

        # Activity diagnostics from post-washout states
        activity_stats: dict[str, dict[str, float]] = {}
        for tid in CONDITION_ORDER:
            ctrials = [ct for ct in res.continuous_trials if ct.target_id == tid]
            start = ctrials[0].washout if task == "narma10" else max(ctrials[0].washout, ctrials[0].max_lag)
            stacked = np.concatenate([ct.states[start:] for ct in ctrials], axis=0)
            activity_stats[tid] = {
                "mean_activity": float(np.mean(stacked)),
                "std_activity": float(np.std(stacked)),
                "nonzero_fraction": float(np.mean(np.abs(stacked) > 0.0)),
            }

        decoded = decode_continuous(
            res.continuous_trials,
            fit_trials=4,
            val_trials=2,
            eval_trials=4,
            compute_null=True,
            split_seed=split_seed,
            permutation_seed=perm_seed,
            memory_budget_bytes=128 * 1024 * 1024,
        )
        by_target: dict[str, list[Any]] = {tid: [] for tid in CONDITION_ORDER}
        for item in decoded:
            by_target[item.target_id].append(item)

        for tid in CONDITION_ORDER:
            items = sorted(by_target[tid], key=lambda d: d.block_id)
            assert [d.block_id for d in items] == list(range(8))
            scores = np.array([d.score for d in items], dtype=np.float64)
            nulls = np.array([d.permutation_score for d in items], dtype=np.float64)
            excess = scores - nulls
            dynamical_blocks[(task, tid)] = scores
            dynamical_null_blocks[(task, tid)] = nulls
            s_mean, s_lo, s_hi = bootstrap_ci(scores, idx_8)
            n_mean, n_lo, n_hi = bootstrap_ci(nulls, idx_8)
            e_mean, e_lo, e_hi = bootstrap_ci(excess, idx_8)

            row: dict[str, Any] = {
                "task": task,
                "target_id": tid,
                "label": CONDITION_LABEL[tid],
                "family": CONDITION_FAMILY[tid],
                "metric_key": "one_minus_nrmse" if task == "narma10" else "memory_capacity",
                "score_mean": s_mean,
                "score_ci_lower": s_lo,
                "score_ci_upper": s_hi,
                "null_mean": n_mean,
                "null_ci_lower": n_lo,
                "null_ci_upper": n_hi,
                "excess_over_null_mean": e_mean,
                "excess_over_null_ci_lower": e_lo,
                "excess_over_null_ci_upper": e_hi,
                "nrmse_mean": float(np.mean([d.nrmse for d in items])) if task == "narma10" else "",
                "mean_activity": activity_stats[tid]["mean_activity"],
                "std_activity": activity_stats[tid]["std_activity"],
                "nonzero_state_fraction": activity_stats[tid]["nonzero_fraction"],
                "blocks": 8,
                "fit_trials": 4,
                "val_trials": 2,
                "eval_trials": 4,
                "washout": items[0].washout,
                "max_lag": items[0].max_lag if task == "linear_memory_capacity" else "",
                "record": rec["ref"].id,
            }
            dynamical_rows.append(row)

            if task == "linear_memory_capacity":
                lag_mat = np.array([d.per_lag_r2 for d in items], dtype=np.float64)  # (8, 24)
                assert lag_mat.shape == (8, 24)
                per_lag_entries = []
                for lag_i in range(24):
                    lm, llo, lhi = bootstrap_ci(lag_mat[:, lag_i], idx_8)
                    per_lag_entries.append(
                        {"lag": lag_i + 1, "r2_mean": lm, "r2_ci_lower": llo, "r2_ci_upper": lhi}
                    )
                mc_per_lag_summary[tid] = per_lag_entries

    # Paired contrasts across all four tasks
    contrast_rows: list[dict[str, Any]] = []
    for task in ("tracking", "pong", "narma10", "linear_memory_capacity"):
        is_cl = task in ("tracking", "pong")
        block_map = closed_loop_blocks if is_cl else dynamical_blocks
        indices = idx_16 if is_cl else idx_8
        blocks_n = 16 if is_cl else 8
        metric = (
            "track_score"
            if task == "tracking"
            else "hit_rate"
            if task == "pong"
            else "one_minus_nrmse"
            if task == "narma10"
            else "memory_capacity"
        )
        for cid, left_id, right_id in PAIRED_CONTRASTS:
            diff = block_map[(task, left_id)] - block_map[(task, right_id)]
            dm, dlo, dhi = bootstrap_ci(diff, indices)
            contrast_rows.append(
                {
                    "task": task,
                    "contrast_id": cid,
                    "left_target": left_id,
                    "right_target": right_id,
                    "metric_key": metric,
                    "diff_mean": dm,
                    "diff_ci_lower": dlo,
                    "diff_ci_upper": dhi,
                    "blocks": blocks_n,
                }
            )

    # --- Figure 1: Closed-loop physical control baselines ---
    y_pos = np.arange(len(CONDITION_ORDER), dtype=np.float64)
    cl_lookup = {(r["task"], r["target_id"]): r for r in closed_loop_rows}
    fig1_path = assets / "closed-loop-baselines.png"
    with chart_style():
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.3), sharey=True, layout="constrained")
        track_rows = [
            (
                tid,
                cl_lookup[("tracking", tid)]["raw_mean"],
                cl_lookup[("tracking", tid)]["raw_ci_lower"],
                cl_lookup[("tracking", tid)]["raw_ci_upper"],
            )
            for tid in CONDITION_ORDER
        ]
        pong_rows = [
            (
                tid,
                cl_lookup[("pong", tid)]["raw_mean"],
                cl_lookup[("pong", tid)]["raw_ci_lower"],
                cl_lookup[("pong", tid)]["raw_ci_upper"],
            )
            for tid in CONDITION_ORDER
        ]
        _plot_horizontal_forest(
            axes[0],
            y_pos,
            track_rows,
            null_band=null_bands["tracking"],
            xlabel="Raw track_score (2,000 ticks)",
            title="Tracking (16 blocks × 4 trials)",
            show_ylabels=True,
            zero_line=True,
        )
        _plot_horizontal_forest(
            axes[1],
            y_pos,
            pong_rows,
            null_band=null_bands["pong"],
            xlabel="Raw hit_rate (7,200 ticks)",
            title="Pong (16 blocks × 4 trials)",
            show_ylabels=False,
            zero_line=False,
        )
        axes[0].set_ylim(len(CONDITION_ORDER) - 0.45, -0.55)
        axes[0].legend(loc="lower right", fontsize=8)
        axes[1].legend(loc="lower right", fontsize=8)
        fig.savefig(fig1_path)
        plt.close(fig)

    # --- Figure 2: Offline-decoded dynamical capacity ---
    rc_lookup = {(r["task"], r["target_id"]): r for r in dynamical_rows}
    fig2_path = assets / "dynamical-capacity.png"
    with chart_style():
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.5), sharey=True, layout="constrained")
        narma_rows = [
            (
                tid,
                rc_lookup[("narma10", tid)]["score_mean"],
                rc_lookup[("narma10", tid)]["score_ci_lower"],
                rc_lookup[("narma10", tid)]["score_ci_upper"],
            )
            for tid in CONDITION_ORDER
        ]
        narma_nulls = [
            (
                rc_lookup[("narma10", tid)]["null_mean"],
                rc_lookup[("narma10", tid)]["null_ci_lower"],
                rc_lookup[("narma10", tid)]["null_ci_upper"],
            )
            for tid in CONDITION_ORDER
        ]
        mc_rows = [
            (
                tid,
                rc_lookup[("linear_memory_capacity", tid)]["score_mean"],
                rc_lookup[("linear_memory_capacity", tid)]["score_ci_lower"],
                rc_lookup[("linear_memory_capacity", tid)]["score_ci_upper"],
            )
            for tid in CONDITION_ORDER
        ]
        mc_nulls = [
            (
                rc_lookup[("linear_memory_capacity", tid)]["null_mean"],
                rc_lookup[("linear_memory_capacity", tid)]["null_ci_lower"],
                rc_lookup[("linear_memory_capacity", tid)]["null_ci_upper"],
            )
            for tid in CONDITION_ORDER
        ]
        _plot_horizontal_forest(
            axes[0],
            y_pos,
            narma_rows,
            paired_nulls=narma_nulls,
            xlabel="Offline decoded 1 − NRMSE",
            title="NARMA-10 (8 blocks; 4 fit / 2 val / 4 eval)",
            show_ylabels=True,
            zero_line=True,
        )
        _plot_horizontal_forest(
            axes[1],
            y_pos,
            mc_rows,
            paired_nulls=mc_nulls,
            xlabel="Linear memory capacity (sum r², lags 1–24)",
            title="Linear Memory Capacity (8 blocks)",
            show_ylabels=False,
            zero_line=True,
        )
        # Compact legend explaining solid vs hollow markers
        axes[1].plot([], [], marker="o", linestyle="none", color="#454545", label="Decoded evaluation")
        axes[1].plot(
            [],
            [],
            marker="o",
            linestyle="none",
            color="white",
            markeredgecolor="#666662",
            label="Shifted-target null",
        )
        axes[0].set_ylim(len(CONDITION_ORDER) - 0.45, -0.55)
        axes[1].legend(loc="lower right", fontsize=8)
        fig.savefig(fig2_path)
        plt.close(fig)

    # --- Figure 3: Per-lag memory decay curves (2x2 family panels) ---
    fig3_path = assets / "memory-capacity-curves.png"
    lags = np.arange(1, 25)
    family_pairs = (
        ("falandays", ("falandays-adapting", "falandays-frozen")),
        ("sorn", ("sorn-adapting", "sorn-frozen")),
        ("esn", ("esn-sr09", "esn-sr05")),
        ("lif", ("lif-plastic", "lif-static")),
    )
    with chart_style():
        fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.8), sharex=True, sharey=True, layout="constrained")
        for ax, (fam, pair) in zip(axes.flat, family_pairs, strict=True):
            for idx, tid in enumerate(pair):
                entries = mc_per_lag_summary[tid]
                vals = [(e["r2_mean"], e["r2_ci_lower"], e["r2_ci_upper"]) for e in entries]
                colour = FAMILY_COLOUR[fam] if idx == 0 else "#6b6b66"
                marker = "o" if idx == 0 else "s"
                plot_interval(ax, lags, vals, colour=colour, label=CONDITION_LABEL[tid], marker=marker)
            style_axis(ax)
            ax.set_xlim(1, 24)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
            ax.set_title(FAMILY_TITLE[fam])
            ax.legend(loc="upper right", fontsize=8)
        axes[1, 0].set_xlabel("Input delay lag k (ticks)")
        axes[1, 1].set_xlabel("Input delay lag k (ticks)")
        axes[0, 0].set_ylabel("Squared correlation r²(k)")
        axes[1, 0].set_ylabel("Squared correlation r²(k)")
        fig.savefig(fig3_path)
        plt.close(fig)

    # Write CSV tables
    cl_csv = assets / "closed-loop-outcomes.csv"
    rc_csv = assets / "dynamical-outcomes.csv"
    ct_csv = assets / "paired-contrasts.csv"
    write_csv(cl_csv, closed_loop_rows)
    write_csv(rc_csv, dynamical_rows)
    write_csv(ct_csv, contrast_rows)

    results_path = ROOT / "analyses/results.json"
    results_doc = {
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "narma_split_seed": NARMA_SPLIT_SEED,
        "narma_perm_seed": NARMA_PERM_SEED,
        "mc_split_seed": MC_SPLIT_SEED,
        "mc_perm_seed": MC_PERM_SEED,
        "null_bands": null_bands,
        "closed_loop_outcomes": closed_loop_rows,
        "dynamical_outcomes": dynamical_rows,
        "paired_contrasts": contrast_rows,
        "mc_per_lag": mc_per_lag_summary,
    }
    results_path.write_text(
        json.dumps(results_doc, indent=2, allow_nan=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    outputs = [fig1_path, fig2_path, fig3_path, cl_csv, rc_csv, ct_csv, results_path]

    # Capture analysis & chart-style sources
    source_analysis = ROOT / "analyses/source-analysis.py"
    source_analysis.write_bytes(Path(__file__).read_bytes())
    source_style = ROOT / "analyses/source-report-style.py"
    import brainlesslab.report_style as report_style_mod

    assert report_style_mod.__file__ is not None
    source_style.write_bytes(Path(report_style_mod.__file__).read_bytes())

    receipt = {
        "format": "brainlesslab-analysis",
        "format_version": 1,
        "id": "cross-model-analysis",
        "command": f"uv run python {Path(__file__).relative_to(ROOT.parents[2])}",
        "environment": (
            f"Python {platform.python_version()}; {platform.platform()}; "
            + "; ".join(
                f"{p} {importlib.metadata.version(p)}"
                for p in ("numpy", "matplotlib", "quadrants", "brainlesslab")
            )
        ),
        "seeds": [
            str(BOOTSTRAP_SEED),
            str(BOOTSTRAP_SEED + 1),
            str(NARMA_SPLIT_SEED),
            str(NARMA_PERM_SEED),
            str(MC_SPLIT_SEED),
            str(MC_PERM_SEED),
        ],
        "method": (
            "Closed-loop Tracking and Pong average four full-reset trials per independent "
            "wiring block (16 blocks) with shared Philox block-bootstrap indices (5,000 draws, "
            "pointwise 95% percentile intervals) and retain empirical 1,024-trajectory CPU64 "
            "calibration intervals. NARMA-10 and Linear Memory Capacity execute the exact "
            "submitted plans with rc_states recording on CPU64, verify trial-by-trial seed and "
            "wiring identity against the attached portable records, fit leakage-free offline "
            "continuous ridge decoders (4 fit / 2 validation / 4 evaluation whole trials per "
            "block across 8 independent wiring blocks) with shifted-target permutation nulls, "
            "and compute 5,000-draw Philox block-bootstrap pointwise 95% intervals."
        ),
        "independent_unit": "construction block",
        "status": "completed",
        "source": [artifact(source_analysis), artifact(source_style)],
        "inputs": [artifact(p, selection="All declared conditions and trials") for p in inputs],
        "outputs": [artifact(p) for p in outputs],
    }
    receipt_path = ROOT / "analyses/analysis.toml"
    receipt_path.write_text(tomli_w.dumps(receipt), encoding="utf-8")

    # Update workspace.toml with analysis and report references
    ws_path = ROOT / "workspace.toml"
    ws_doc = tomllib.loads(ws_path.read_text(encoding="utf-8"))
    refs_list = [
        r for r in ws_doc.get("references", []) if r.get("id") not in ("cross-model-analysis", "report")
    ]
    refs_list.extend(
        [
            {"id": "cross-model-analysis", "kind": "analysis", **artifact(receipt_path)},
            {"id": "report", "kind": "report", "path": f"reports/{ROOT.name}"},
        ]
    )
    ws_doc["references"] = refs_list
    ws_path.write_text(tomli_w.dumps(ws_doc), encoding="utf-8")

    # Print crisp summary to stdout
    print("\n=== CLOSED-LOOP OUTCOMES (16 blocks x 4 trials) ===")
    for r in closed_loop_rows:
        print(
            f"{r['task']:8s} | {r['target_id']:20s} | raw={r['raw_mean']:+.4f} "
            f"[{r['raw_ci_lower']:+.4f}, {r['raw_ci_upper']:+.4f}] | "
            f"norm={r['normalised_mean']:+.4f} [{r['normalised_ci_lower']:+.4f}, {r['normalised_ci_upper']:+.4f}]"
        )
    print("\n=== DYNAMICAL CAPACITY OUTCOMES (8 blocks; 4 fit / 2 val / 4 eval) ===")
    for r in dynamical_rows:
        print(
            f"{r['task']:22s} | {r['target_id']:20s} | score={r['score_mean']:+.4f} "
            f"[{r['score_ci_lower']:+.4f}, {r['score_ci_upper']:+.4f}] | "
            f"null={r['null_mean']:+.4f} [{r['null_ci_lower']:+.4f}, {r['null_ci_upper']:+.4f}] | "
            f"act_nz={r['nonzero_state_fraction']:.3f}"
        )
    print("\n=== KEY PAIRED CONTRASTS ===")
    for c in contrast_rows:
        print(
            f"{c['task']:22s} | {c['contrast_id']:36s} | diff={c['diff_mean']:+.4f} "
            f"[{c['diff_ci_lower']:+.4f}, {c['diff_ci_upper']:+.4f}]"
        )


if __name__ == "__main__":
    main()
