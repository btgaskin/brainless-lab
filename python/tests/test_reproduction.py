import json
import shutil
from dataclasses import FrozenInstanceError, replace

import pytest
from brainlesslab.calibration import analytic_calibration
from brainlesslab.plans import resolve
from brainlesslab.records import write_record
from brainlesslab.reproduction import compare_records, write_reproduction
from brainlesslab.specs import TaskOutcome
from test_records import result_fixture


def records(tmp_path, change=None):
    original = result_fixture()
    outcome = replace(original.trials[0].outcome, normalised=-0.25)
    original = replace(
        original,
        trials=(replace(original.trials[0], outcome=outcome),),
        summaries=(replace(original.summaries[0], outcome=outcome),),
    )
    replay = change(original) if change else original
    return (
        write_record(original, tmp_path / "original"),
        write_record(replay, tmp_path / "replay"),
    )


def test_matching_receipt_is_owned_json_and_does_not_execute(tmp_path, monkeypatch):
    original, replay = records(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("comparison executed scientific work")

    monkeypatch.setattr("brainlesslab.plans.resolve", forbidden)
    monkeypatch.setattr("brainlesslab.evaluation.execute", forbidden)
    receipt = compare_records(original, replay)
    assert receipt.matches and not receipt.discrepancies
    document = receipt.to_dict()
    assert document["format"] == "brainlesslab-reproduction"
    assert document["policy"] == {"atol": 0.0, "rtol": 0.0, "scope": "trial outcomes and summaries"}
    assert document["original"]["manifest_sha256"] != document["replay"]["manifest_sha256"]
    assert set(document["input_tables"]["original"]) == {
        "trials.csv",
        "seeds.csv",
        "resolved.toml",
        "summary/summary.json",
    }
    assert document == json.loads(json.dumps(document))
    with pytest.raises(FrozenInstanceError):
        receipt.matches = False
    with pytest.raises(TypeError):
        receipt.input_tables.original["trials.csv"] = "changed"
    document["policy"]["atol"] = 2
    assert receipt.policy.atol == 0


def test_signed_outcomes_require_declared_tolerance(tmp_path):
    def change(result):
        outcome = replace(result.trials[0].outcome, raw=1.0005, normalised=-0.2505)
        return replace(
            result,
            trials=(replace(result.trials[0], outcome=outcome),),
            summaries=(replace(result.summaries[0], outcome=outcome),),
        )

    original, replay = records(tmp_path, change)
    exact = compare_records(original, replay)
    assert not exact.matches
    assert any(d.field.endswith("normalised") for d in exact.discrepancies)
    assert compare_records(original, replay, atol=0.001).matches
    assert not compare_records(original, replay, atol=0.00001).matches


@pytest.mark.parametrize(
    "change,field",
    [
        (
            lambda r: replace(
                r, resolved=resolve(replace(r.resolved.request, question="Changed protocol"))
            ),
            "contract_hash",
        ),
        (
            lambda r: replace(r, trials=(replace(r.trials[0], seeds={"world": "different"}),)),
            "seeds",
        ),
        (lambda r: replace(r, trials=(replace(r.trials[0], wiring_id="different"),)), "seeds"),
        (
            lambda r: replace(
                r,
                calibrations=(
                    analytic_calibration(replace(r.calibrations[0].signature, action_cadence=2)),
                ),
            ),
            "calibrations",
        ),
    ],
)
def test_scientific_identity_seed_calibration_and_count_mismatches(tmp_path, change, field):
    original, replay = records(tmp_path, change)
    receipt = compare_records(original, replay, atol=100)
    assert not receipt.matches
    assert any(d.field == field for d in receipt.discrepancies)


def test_missing_raw_values_do_not_verify_completed_outcomes(tmp_path):
    result = result_fixture()
    outcome = TaskOutcome("recall_accuracy", None)
    result = replace(
        result,
        trials=(replace(result.trials[0], outcome=outcome),),
        summaries=(replace(result.summaries[0], outcome=outcome),),
    )
    original = write_record(result, tmp_path / "original")
    replay = write_record(result, tmp_path / "replay")
    receipt = compare_records(original, replay)
    assert not receipt.matches
    assert receipt.discrepancies[0].reason == "completed trials need recorded raw outcomes"


def test_declared_trial_coverage_and_actual_summary_counts_are_required(tmp_path):
    result = result_fixture()
    for index, inconsistent in enumerate(
        (
            replace(
                result,
                resolved=resolve(
                    replace(
                        result.resolved.request,
                        evaluation=replace(result.resolved.request.evaluation, blocks=2),
                    )
                ),
            ),
            replace(result, summaries=(replace(result.summaries[0], independent_blocks=2),)),
        )
    ):
        original = write_record(inconsistent, tmp_path / f"original-{index}")
        replay = write_record(inconsistent, tmp_path / f"replay-{index}")
        with pytest.raises(ValueError, match="coverage|declared protocol"):
            compare_records(original, replay)


def test_failed_or_modified_records_cannot_be_compared(tmp_path):
    original, replay = records(tmp_path)
    failed_result = result_fixture()
    failed_result = replace(
        failed_result, trials=(replace(failed_result.trials[0], status="failed"),)
    )
    failed = write_record(failed_result, tmp_path / "failed")
    with pytest.raises(ValueError, match="intact complete"):
        compare_records(original, failed)
    (replay / "trials.csv").write_text("changed")
    with pytest.raises(ValueError, match="intact complete"):
        compare_records(original, replay)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "0"])
def test_tolerances_are_explicit_finite_non_negative_numbers(tmp_path, value):
    with pytest.raises(ValueError, match="tolerances"):
        compare_records(tmp_path / "unused", tmp_path / "unused-too", atol=value)


def test_comparison_receipts_are_new_only_and_replay_is_distinct(tmp_path):
    original, replay = records(tmp_path)
    with pytest.raises(ValueError, match="separate execution"):
        compare_records(original, original)
    cloned = tmp_path / "cloned"
    shutil.copytree(original, cloned)
    with pytest.raises(ValueError, match="separate execution"):
        compare_records(original, cloned)
    path = write_reproduction(original, replay, tmp_path / "comparison.json")
    assert json.loads(path.read_text())["matches"]
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        write_reproduction(original, replay, path)
    assert path.read_bytes() == before


def test_runtime_placement_is_recorded_context_not_scientific_identity(tmp_path):
    original, replay = records(
        tmp_path, lambda r: replace(r, metadata={"requested_backend": "metal"})
    )
    assert compare_records(original, replay).matches
