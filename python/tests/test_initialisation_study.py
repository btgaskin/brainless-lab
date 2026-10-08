"""Authoring and synthetic analysis checks; no numerical runtime or study execution."""

import importlib.util
import json
import math
import shutil
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from brainlesslab import read_plan, resolve
from brainlesslab.evaluation import _jobs, _summarise
from brainlesslab.models.falandays import construct
from brainlesslab.records import write_record
from brainlesslab.reports import build_report, check_report, export_report
from brainlesslab.results import EvaluationResult, TrialResult
from brainlesslab.specs import TaskOutcome
from brainlesslab.workspaces import attach_record, check_workspace, init_workspace

pytest.importorskip("matplotlib")
pytest.importorskip("markdown_it")

REPOSITORY = Path(__file__).resolve().parents[2]
WORKSPACE = REPOSITORY / "research/workspaces/initialisation-plasticity"
SOURCE = WORKSPACE / "analyses/study.py"


@pytest.fixture(autouse=True)
def forbid_simulations(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("authoring/analysis tests must not start simulations")

    monkeypatch.setattr("brainlesslab.evaluation.execute", forbidden)
    monkeypatch.setattr("brainlesslab.backend.initialise", forbidden)


@pytest.fixture
def study(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("initialisation_study", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    root = init_workspace(tmp_path / "synthetic", "synthetic")
    shutil.copy(WORKSPACE / "analyses/core-presets.toml", root / "analyses/core-presets.toml")
    for name in ("protocol.md", "source-map.md"):
        shutil.copy(WORKSPACE / "notes" / name, root / "notes" / name)
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "REPOSITORY", REPOSITORY)
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return module


def synthetic_record(study, path, *, fail_first=False, unpair=False):
    """Supply invented values solely to check identity, uncertainty and packaging."""
    plan = read_plan(path)
    resolved = resolve(plan)
    trials = []
    for i, job in enumerate(_jobs(resolved)):
        policy = list(study.POLICIES).index(
            next(p for p in study.POLICIES if job.resolved.target.id.endswith(p))
        )
        value = 0.1 * policy + 0.05 * job.block + 0.01 * job.trial
        failed = fail_first and i == 0
        world = f"{job.world_seed:064x}"
        if unpair and i == 0:
            world = "deliberately-unpaired-synthetic-world"
        outcome = TaskOutcome(
            job.resolved.outcome_key, None if failed else value, scoring_window=job.resolved.horizon
        )
        trials.append(
            TrialResult(
                job.resolved.target.id,
                job.resolved.target.composition.task.kind,
                job.block,
                job.trial,
                outcome,
                "failed" if failed else "completed",
                job.resolved.horizon,
                job.resolved.horizon * job.resolved.neural_frames,
                world,
                job.wiring_id,
                {"world": world, "construction": f"{job.construction_seed:064x}"},
            )
        )
    summaries = _summarise(resolved, trials, {t.id: None for t in plan.targets})
    result = EvaluationResult(
        resolved,
        tuple(trials),
        summaries,
        metadata={"evidence": "synthetic bookkeeping fixture; no simulation"},
    )
    record = write_record(result, study.ROOT / "records" / f"synthetic-{plan.id.replace('_', '-')}")
    ref = attach_record(study.ROOT, record)
    return ref, record


def test_authoring_is_idempotent_bounded_and_disjoint(study):
    study.author(False)
    first = {p.name: p.read_bytes() for p in (study.ROOT / "plans").glob("*.toml")}
    study.author(False)
    assert first == {p.name: p.read_bytes() for p in (study.ROOT / "plans").glob("*.toml")}
    assert check_workspace(study.ROOT)["valid"]
    assert list((study.ROOT / "records").iterdir()) == []
    plans = [read_plan(p) for p in (study.ROOT / "plans").glob("*.toml")]
    assert sum(len(_jobs(resolve(p))) for p in plans) == 3584
    assert all(p.evaluation.blocks == 8 and p.evaluation.trials_per_block == 4 for p in plans)
    scientific_worlds = {j.world_seed for p in plans for j in _jobs(resolve(p))}
    smoke = study.author_plan(study.bases()[0], (0.1, 1.0), "smoke-check", True)
    smoke_plan = read_plan(smoke)
    assert smoke_plan.diagnostic
    assert not scientific_worlds.intersection(j.world_seed for j in _jobs(resolve(smoke_plan)))


def test_all_task_initialisers_preserve_scaled_weights_and_pairing(study):
    for base in study.bases():
        path = study.author_plan(base, (0, 0.1, 1), "coarse")
        jobs = _jobs(resolve(read_plan(path)))
        selected = [j for j in jobs if j.block == 0 and j.trial == 0]
        assert len({j.world_seed for j in selected}) == 1
        assert len({j.construction_seed for j in selected}) == 1
        initials = [
            construct(
                j.resolved.model_config,
                base.composition.count,
                j.resolved.n_inputs,
                j.resolved.n_effectors,
                np.random.Generator(np.random.Philox(j.construction_seed)),
            )
            for j in selected
        ]
        unit = initials[-1]
        for job, initial in zip(selected, initials, strict=True):
            scale = job.resolved.model_config.recurrent_init_scale
            np.testing.assert_array_equal(initial.weights, unit.weights * scale)
            for name in ("recurrent_mask", "input_weights", "output_mask", "targets"):
                np.testing.assert_array_equal(getattr(initial, name), getattr(unit, name))
        refinement = study.author_plan(base, (0.2, 0.5), "refine1")
        coarse_keys = {(j.block, j.trial): j.world_seed for j in jobs}
        assert all(
            coarse_keys[(j.block, j.trial)] == j.world_seed
            for j in _jobs(resolve(read_plan(refinement)))
        )


def test_crossing_priority_over_larger_unrelated_changes(study):
    scales = [0.01, 0.1, 1]
    values = [[0, 0.1, 0, 0], [0, -0.1, 20, 0], [0, -0.2, 2000, 0]]
    result = study.refinement_intervals(scales, values)
    assert result[0]["reason"] == "primary-contrast crossing"
    assert result[0]["scale"] == pytest.approx(math.sqrt(0.01 * 0.1))


def test_nonmonotone_curve_is_refined_without_a_binary_search_assumption(study):
    scales = [0.01, 0.03, 0.1, 0.3, 1]
    values = np.repeat(np.array([[0], [1], [4], [2], [3]]), 4, axis=1)
    result = study.refinement_intervals(scales, values, limit=1)
    assert result[0]["reason"] == "adjoining local extremum"
    assert (result[0]["lower"], result[0]["upper"]) == (0.03, 0.1)


def test_flat_ties_zero_control_and_failed_endpoints(study):
    scales = [0, 0.01, 0.03, 0.1, 0.3, 1, 3]
    values = np.ones((7, 4))
    result = study.refinement_intervals(scales, values)
    assert result == study.refinement_intervals(scales, values)
    assert len(result) == 2 and all(r["lower"] > 0 for r in result)
    values[2:5] = np.nan
    result = study.refinement_intervals(scales, values)
    assert [(r["lower"], r["upper"]) for r in result] == [(1, 3)]
    with pytest.raises(ValueError, match="ascending"):
        study.refinement_intervals([1, 0.1], np.zeros((2, 4)))


def test_shared_block_bootstrap_keeps_pairing_and_signed_differences(study):
    rng = np.random.Generator(np.random.Philox(study.ANALYSIS_SEED))
    indices = rng.integers(8, size=(5000, 8))
    common = np.arange(8, dtype=float)
    estimate, lo, hi = study.interval((common - 0.25) - common, indices)
    assert (estimate, lo, hi) == (-0.25, -0.25, -0.25)
    assert study.interval(np.array([0, np.nan]), np.zeros((20, 2), dtype=int)) == (None, None, None)


def test_synthetic_failed_cell_is_retained_and_not_averaged_away(study):
    study.author(True)
    path = study.ROOT / "plans/tracking-coarse.toml"
    ref, record = synthetic_record(study, path, fail_first=True)
    gathered, evaluation, _ = study.cells([(dict(id=ref.id, path=ref.path), record)])
    assert evaluation.blocks == 2
    cell = gathered[("tracking", 0.1, "both-adapting")]
    assert np.isnan(cell["blocks"]).all()
    assert cell["summary"]["outcome"]["raw"] is None
    assert cell["summary"]["failed_trials"] == 1


def test_unpaired_synthetic_world_is_rejected(study):
    study.author(True)
    ref, record = synthetic_record(study, study.ROOT / "plans/tracking-coarse.toml", unpair=True)
    with pytest.raises(ValueError, match="unpaired world"):
        study.cells([(dict(id=ref.id, path=ref.path), record)])


def test_duplicate_attempts_and_changed_presets_are_rejected(study):
    study.author(True)
    ref, record = synthetic_record(study, study.ROOT / "plans/tracking-coarse.toml")
    item = (dict(id=ref.id, path=ref.path), record)
    with pytest.raises(ValueError, match="duplicate attempted cell"):
        study.cells([item, item])
    plan = read_plan(study.ROOT / "plans/tracking-coarse.toml")
    target = replace(
        plan.targets[0], composition=replace(plan.targets[0].composition, input_gain=2)
    )
    with pytest.raises(ValueError, match="fixed scientific preset"):
        study.validate_target(target, plan)


def test_refinement_receipt_replays_without_writes_or_simulations(study):
    study.author(False)
    for path in sorted((study.ROOT / "plans").glob("*.toml")):
        synthetic_record(study, path)
    study.refine(1)
    path = study.ROOT / "analyses/selection-refinement-1.json"
    before = {p: p.read_bytes() for p in study.ROOT.rglob("*") if p.is_file()}
    study.refine(1, path, verify=True)
    assert before == {p: p.read_bytes() for p in study.ROOT.rglob("*") if p.is_file()}
    decision = json.loads((study.ROOT / "analyses/refinement-1.json").read_text())
    assert len(decision["decisions"]) == 8
    assert (
        sum(
            len(_jobs(resolve(read_plan(p)))) for p in (study.ROOT / "plans").glob("*-refine1.toml")
        )
        == 1024
    )
    with pytest.raises(FileExistsError, match="already exists"):
        study.refine(1)
    study.analyse("coarse")
    receipt = tomllib.loads((study.ROOT / "analyses/analysis-coarse.toml").read_text())
    retained = {entry["path"] for entry in receipt["inputs"]}
    assert {
        "analyses/source-refinement-1.py",
        "analyses/selection-refinement-1.json",
        "plans/tracking-refine1.toml",
    } <= retained


def test_changed_evaluation_seed_partition_is_rejected(study):
    study.author(True)
    path = study.ROOT / "plans/tracking-coarse.toml"
    plan = read_plan(path)
    from brainlesslab import write_plan

    write_plan(replace(plan, evaluation=replace(plan.evaluation, root_seed=99)), path)
    ref, record = synthetic_record(study, path)
    with pytest.raises(ValueError, match="declared evaluation protocol"):
        study.cells([(dict(id=ref.id, path=ref.path), record)])


def test_synthetic_analysis_report_export_and_hash_tamper(study):
    study.author(True)
    draft = study.ROOT / "reports" / study.ROOT.name
    (draft / "report.md").write_text(
        "## Question\n\nSynthetic bookkeeping diagnostic.\n\n"
        "## Results\n\nPending fixtures.\n\n## Interpretation\n\n"
        "Invented values test the pipeline; no simulation occurred.\n"
    )
    for path in sorted((study.ROOT / "plans").glob("*.toml")):
        synthetic_record(study, path)
    study.analyse("synthetic")
    study.report("synthetic")
    checked = check_report(draft)
    assert checked["valid"], checked
    output = build_report(draft)
    assert "Synthetic bookkeeping diagnostic" in (output / "index.html").read_text()
    publication = export_report(draft, study.ROOT / "synthetic-export", revision=1)
    manifest = json.loads((publication / "release.json").read_text())
    assert not manifest["capabilities"]["rerun_verified"]
    path = study.ROOT / "analyses/selection-synthetic.json"
    path.write_text(path.read_text() + "\n")
    assert not check_report(draft)["valid"]


def test_helper_copies_match():
    smoke = REPOSITORY / "research/workspaces/initialisation-plasticity-smoke"
    assert SOURCE.read_bytes() == (smoke / "analyses/study.py").read_bytes()
