import json

import pytest
from brainlesslab.captured_run import run_captured_record
from brainlesslab.records import begin_record, finalise_record, inspect_record
from brainlesslab.specs import ExecutionSpec


def test_prepared_and_interrupted_attempts_are_owned_and_finalise_once(tmp_path):
    submitted = b"# Exact bytes retained before parsing\ninvalid ["
    auxiliary = tmp_path / "observations.csv"
    auxiliary.write_bytes(b"unit,value\n1,5\n")
    reservation = begin_record(
        tmp_path / "attempt",
        submitted_plan=submitted,
        execution=ExecutionSpec(),
        inputs={"observations.csv": auxiliary},
    )
    prepared = inspect_record(reservation.path)
    assert prepared["lifecycle"] == "prepared" and prepared["status"] == "incomplete"
    assert prepared["capture_valid"] and prepared["checksums_valid"]
    assert (reservation.path / "submitted-plan.toml").read_bytes() == submitted
    inventory = json.loads((reservation.path / "inputs.json").read_text())
    retained = reservation.path / inventory["auxiliary"]["observations.csv"]
    assert retained.read_bytes() == auxiliary.read_bytes()
    finalise_record(reservation, error=KeyboardInterrupt())
    inspection = inspect_record(reservation.path)
    assert inspection["lifecycle"] == "interrupted" and inspection["status"] == "interrupted"
    assert inspection["checksums_valid"] and not inspection["complete"]
    with pytest.raises(ValueError, match="already finalised"):
        finalise_record(reservation, error=RuntimeError("retry"))


def test_capture_tampering_is_rejected_before_launch_and_after_finalisation(tmp_path):
    reservation = begin_record(
        tmp_path / "attempt", submitted_plan=b"invalid [", execution=ExecutionSpec()
    )
    path = reservation.path / "submitted-plan.toml"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed before launch"):
        run_captured_record(reservation)
    finalise_record(reservation, error=RuntimeError("tampering"))
    inspection = inspect_record(reservation.path)
    assert not inspection["checksums_valid"] and inspection["integrity"] == "corrupt"
    assert inspection["status"] == "failed" and not inspection["capture_valid"]


def test_missing_calibration_preserves_capture_failure(tmp_path):
    root = tmp_path / "attempt"
    with pytest.raises(ValueError, match="must exist"):
        begin_record(
            root,
            submitted_plan=b"bad [",
            execution=ExecutionSpec(),
            calibrations=(tmp_path / "missing",),
        )
    inspection = inspect_record(root)
    assert inspection["status"] == "failed" and inspection["checksums_valid"]
    assert inspection["manifest"]["error_type"] == "ValueError"
