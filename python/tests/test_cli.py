import json
import subprocess
import sys
from pathlib import Path

from brainlesslab.cli import main
from brainlesslab.plans import read_plan, resolve

PLANS = Path(__file__).resolve().parents[1] / "plans"


def test_help_does_not_import_or_initialise_quadrants():
    code = (
        "from brainlesslab.cli import main; import sys; "
        "assert 'quadrants' not in sys.modules; main(['--help'])"
    )
    run = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True, check=False)
    assert run.returncode == 0 and "check" in run.stdout and "[Quadrants]" not in run.stdout


def test_check_does_not_initialise_backend(capsys):
    assert main(["check", str(PLANS / "delayed-cue.toml")]) == 0
    output = capsys.readouterr().out
    # Model discovery may import Quadrants, but must not select an architecture.
    assert "Starting on arch" not in output
    assert '"contract_hash"' in output and '"recall_accuracy"' in output


def test_fresh_process_check_has_json_only_stdout():
    run = subprocess.run(
        [sys.executable, "-m", "brainlesslab", "check", str(PLANS / "delayed-cue.toml")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["contract_hash"]
    assert "Starting on arch" not in run.stderr


def test_all_checked_in_plans_validate():
    plans = list(PLANS.glob("*.toml"))
    assert len(plans) >= 6
    for path in plans:
        result = resolve(read_plan(path))
        assert result.targets and result.request.evidence == "exploratory"
        if result.request.operation == "calibrate":
            assert result.request.evaluation.blocks == 1024
            assert result.request.evaluation.trials_per_block == 1
            assert result.request.evaluation.seed_partition == "calibration"


def test_run_preflight_retains_failed_metal_attempt(tmp_path, capsys):
    root = tmp_path / "records"
    assert (
        main(["run", str(PLANS / "delayed-cue.toml"), "--root", str(root), "--backend", "metal"])
        == 1
    )
    from brainlesslab.records import inspect_record

    (record,) = root.iterdir()
    inspection = inspect_record(record)
    assert inspection["status"] == "failed" and inspection["capture_valid"]
    assert not (record / "trials.csv").exists()
    output = capsys.readouterr()
    assert "Float32" in output.err and json.loads(output.out)["record"] == str(record)


def test_execution_exception_creates_failed_reserved_record(tmp_path, monkeypatch, capsys):
    import brainlesslab.captured_run as captured

    def failed(*args, **kwargs):
        raise RuntimeError("injected execution failure")

    monkeypatch.setattr(captured, "run_captured_record", failed)
    root = tmp_path / "records"
    assert main(["run", str(PLANS / "delayed-cue.toml"), "--root", str(root)]) == 1
    records = list(root.iterdir())
    assert len(records) == 1
    assert (records[0] / "FAILED").exists() and not (records[0] / "DONE").exists()
    output = capsys.readouterr()
    assert json.loads(output.out)["status"] == "failed"
    assert "injected execution failure" in output.err


def test_malformed_plan_and_capture_failure_emit_terminal_receipts(tmp_path, capsys):
    for index, contents in enumerate((b"invalid toml [", None)):
        plan = tmp_path / f"bad-{index}.toml"
        if contents is not None:
            plan.write_bytes(contents)
        assert main(["run", str(plan), "--root", str(tmp_path / "records")]) == 1
        receipt = json.loads(capsys.readouterr().out)
        from brainlesslab.records import inspect_record

        inspection = inspect_record(receipt["record"])
        assert inspection["status"] == "failed" and inspection["finalised"]


def test_run_uses_captured_source_despite_ambient_modules_and_pythonpath(
    tmp_path, monkeypatch, capsys
):
    import types

    from brainlesslab.plans import profile, write_plan
    from brainlesslab.records import inspect_record
    from brainlesslab.specs import CompositionSpec, EvaluationSpec, TaskSpec

    module = types.ModuleType("brainlesslab.evaluation")

    def ambient_execute(*args, **kwargs):
        raise AssertionError("ambient execute must never run")

    module.execute = ambient_execute
    monkeypatch.setitem(sys.modules, "brainlesslab.evaluation", module)
    poison = tmp_path / "poison"
    package = poison / "brainlesslab"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('PYTHONPATH imported')")
    monkeypatch.setenv("PYTHONPATH", str(poison))
    monkeypatch.chdir(poison)
    plan = profile(
        CompositionSpec(
            count=4,
            task=TaskSpec("delayed_cue", {"cue_ticks": 2, "delays": (2,), "response_ticks": 2}),
        ),
        evaluation=EvaluationSpec(blocks=1, trials_per_block=2, horizon=6),
        id="capture-test",
    )
    path = tmp_path / "plan.toml"
    write_plan(plan, path)
    original = path.read_bytes()
    assert main(["run", str(path), "--root", str(tmp_path / "records")]) == 0
    receipt = json.loads(capsys.readouterr().out)
    record = Path(receipt["record"])
    assert (record / "submitted-plan.toml").read_bytes() == original
    inspection = inspect_record(record)
    assert inspection["manifest"]["format_version"] == 3
    assert inspection["capture_valid"] and inspection["complete"]
    runtime = json.loads((record / "environment/runtime.json").read_text())
    assert runtime["package_source"] == "captured"
    assert runtime["dependencies"]["quadrants"]


def test_inspect_reports_bad_record_without_execution(tmp_path, capsys):
    assert main(["inspect", str(tmp_path / "missing")]) == 1
    assert "record must be" in capsys.readouterr().err


def test_reproduction_cli_writes_matching_and_mismatch_receipts(tmp_path, capsys):
    from dataclasses import replace

    from brainlesslab.records import write_record
    from test_records import result_fixture

    result = result_fixture()
    original = write_record(result, tmp_path / "original")
    matching = write_record(result, tmp_path / "matching")
    changed = replace(
        result,
        summaries=(
            replace(result.summaries[0], outcome=replace(result.summaries[0].outcome, raw=0.5)),
        ),
    )
    differing = write_record(changed, tmp_path / "differing")
    capsys.readouterr()
    for replay, expected in ((matching, True), (differing, False)):
        path = tmp_path / f"{replay.name}-comparison.json"
        status = main(
            [
                "reproduce",
                "compare",
                str(original),
                str(replay),
                "--output",
                str(path),
                "--atol",
                "0",
                "--rtol",
                "0",
            ]
        )
        assert status == (0 if expected else 1)
        output = json.loads(capsys.readouterr().out)
        assert output == {
            "receipt": str(path),
            "matches": expected,
            "status": "matched" if expected else "mismatch",
        }
        assert json.loads(path.read_text())["matches"] is expected


def test_reproduction_cli_rejects_invalid_records_without_creating_receipt(tmp_path, capsys):
    path = tmp_path / "invalid-comparison.json"
    assert (
        main(
            [
                "reproduce",
                "compare",
                str(tmp_path / "missing-original"),
                str(tmp_path / "missing-replay"),
                "--output",
                str(path),
            ]
        )
        == 1
    )
    assert not path.exists()
    output = capsys.readouterr()
    assert not output.out and "record must be" in output.err
