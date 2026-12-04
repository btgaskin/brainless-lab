"""Check, execute and inspect the same versioned operation plans."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .plans import read_plan, resolve
from .records import begin_record, finalise_record, inspect_record
from .specs import ExecutionSpec, plain


def _parser():
    parser = argparse.ArgumentParser(
        prog="brainlesslab",
        description=(
            "Execute fresh Python v4 plans; inspect historical records without replaying them."
        ),
    )
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "check", help="validate and resolve a plan without initialising a backend"
    )
    check.add_argument("plan", type=Path)
    run = commands.add_parser("run", help="execute a plan and write one new checksummed record")
    run.add_argument("plan", type=Path)
    run.add_argument("--root", type=Path, default=Path("records"))
    run.add_argument("--backend", choices=("cpu", "metal", "cuda"), default="cpu")
    run.add_argument("--batch-size", type=int, default=32)
    run.add_argument("--memory-budget-mib", type=int, default=256)
    run.add_argument(
        "--recording",
        choices=("summary", "probe_events", "replay", "rc_states"),
        default="summary",
    )
    run.add_argument("--recording-budget-mib", type=int, default=32)
    run.add_argument("--cpu-threads", type=int, default=1)
    run.add_argument("--calibration", type=Path, action="append", default=[])
    run.add_argument(
        "--input",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="capture an auxiliary input and place it at NAME in the execution snapshot",
    )
    inspect = commands.add_parser(
        "inspect", help="read v1/v2/v3 record metadata and verify artifact checksums"
    )
    inspect.add_argument("record", type=Path)
    reproduce = commands.add_parser(
        "reproduce", help="compare a linked replay with an original run"
    )
    actions = reproduce.add_subparsers(dest="action", required=True)
    compare = actions.add_parser("compare", help="write a new outcome comparison receipt")
    compare.add_argument("original", type=Path)
    compare.add_argument("replay", type=Path)
    compare.add_argument("--output", type=Path, required=True)
    compare.add_argument("--atol", type=float, default=0)
    compare.add_argument("--rtol", type=float, default=0)
    workspace = commands.add_parser("workspace", help="maintain a research workspace")
    actions = workspace.add_subparsers(dest="action", required=True)
    create = actions.add_parser("init")
    create.add_argument("workspace", type=Path)
    create.add_argument("--id", required=True)
    create.add_argument("--title")
    for name in ("status", "check"):
        action = actions.add_parser(name)
        action.add_argument("workspace", type=Path)
        action.add_argument("--json", action="store_true")
    attach = actions.add_parser("attach")
    attach.add_argument("workspace", type=Path)
    attach.add_argument("--record", type=Path, required=True)
    report = commands.add_parser("report", help="build inert HTML reports and publication parts")
    actions = report.add_subparsers(dest="action", required=True)
    create = actions.add_parser("init")
    create.add_argument("workspace", type=Path)
    create.add_argument("--id", required=True)
    create.add_argument("--title")
    for name in ("build", "check", "export"):
        action = actions.add_parser(name)
        action.add_argument("draft", type=Path)
        if name == "check":
            action.add_argument("--json", action="store_true")
        elif name == "export":
            action.add_argument("--revision", required=True, type=int)
            action.add_argument("--output", required=True, type=Path)
            action.add_argument("--layout", choices=("v2", "v1"), default="v2")
            action.add_argument("--external-dir", type=Path, default=None)
            action.add_argument("--external-base-url", default=None)
            action.add_argument(
                "--external-storage",
                choices=("github-release", "r2", "zenodo"),
                default="github-release",
            )
    reconstitute = actions.add_parser(
        "reconstitute",
        help="re-execute declared v2 publication plans and compare pinned summaries",
    )
    reconstitute.add_argument("publication", type=Path)
    reconstitute.add_argument("--output", required=True, type=Path)
    reconstitute.add_argument("--verify-only", action="store_true")
    reconstitute.add_argument("--skip-analyses", action="store_true")
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    reservation = None
    destination = None
    try:
        if args.command == "reproduce":
            from .reproduction import write_reproduction

            with redirect_stdout(sys.stderr):
                receipt = write_reproduction(
                    args.original, args.replay, args.output, atol=args.atol, rtol=args.rtol
                )
            document = json.loads(receipt.read_text())
            matches = document["matches"]
            print(
                json.dumps(
                    {
                        "receipt": str(receipt),
                        "matches": matches,
                        "status": "matched" if matches else "mismatch",
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            return 0 if matches else 1
        if args.command == "workspace":
            from .workspaces import (
                attach_record,
                check_workspace,
                format_workspace_status,
                init_workspace,
                workspace_status,
            )

            if args.action == "init":
                output = {"workspace": str(init_workspace(args.workspace, args.id, args.title))}
            elif args.action == "attach":
                output = asdict(attach_record(args.workspace, args.record))
            elif args.action == "status":
                output = workspace_status(args.workspace)
                if not args.json:
                    print(format_workspace_status(output))
                    return 0
            else:
                with redirect_stdout(sys.stderr):
                    output = check_workspace(args.workspace)
            print(json.dumps(output, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0 if output.get("valid", True) else 1
        if args.command == "report":
            from .reports import (
                build_report,
                check_report,
                export_report,
                init_report,
                reconstitute_report,
            )

            with redirect_stdout(sys.stderr):
                if args.action == "init":
                    output = {"report": str(init_report(args.workspace, args.id, title=args.title))}
                elif args.action == "check":
                    output = check_report(args.draft)
                elif args.action == "build":
                    output = {"build": str(build_report(args.draft))}
                elif args.action == "reconstitute":
                    output = reconstitute_report(
                        args.publication,
                        args.output,
                        verify_only=args.verify_only,
                        run_analyses=not args.skip_analyses,
                    )
                else:
                    output = {
                        "publication": str(
                            export_report(
                                args.draft,
                                args.output,
                                revision=args.revision,
                                layout=args.layout,
                                external_dir=args.external_dir,
                                external_base_url=args.external_base_url,
                                external_storage=args.external_storage,
                            )
                        )
                    }
            print(json.dumps(output, ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0 if output.get("valid", True) and output.get("all_matched", True) else 1
        if args.command == "inspect":
            inspection = inspect_record(args.record)
            print(json.dumps(inspection, ensure_ascii=False, sort_keys=True))
            return 0 if inspection["complete"] else 1
        if args.command == "check":
            with redirect_stdout(sys.stderr):
                resolved = resolve(read_plan(args.plan))
            print(json.dumps(plain(resolved), ensure_ascii=False, sort_keys=True, allow_nan=False))
            return 0
        execution = ExecutionSpec(
            backend=args.backend,
            batch_size=args.batch_size,
            memory_budget_bytes=args.memory_budget_mib * 1024 * 1024,
            recording=args.recording,
            recording_budget_bytes=args.recording_budget_mib * 1024 * 1024,
            cpu_threads=args.cpu_threads,
        )
        identity = args.plan.stem
        if Path(identity).name != identity or identity in (".", "..") or "\\" in identity:
            raise ValueError("plan id must be a portable record-name component")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        destination = args.root / f"{identity}-{stamp}-{secrets.token_hex(4)}"
        auxiliary = {}
        for entry in args.input:
            name, separator, path = entry.partition("=")
            if not separator or not path or name in auxiliary:
                raise ValueError("--input requires unique NAME=PATH declarations")
            auxiliary[name] = Path(path)
        reservation = begin_record(
            destination,
            submitted_plan=args.plan,
            execution=execution,
            calibrations=args.calibration,
            inputs=auxiliary,
        )
        from .captured_run import run_captured_record

        run_captured_record(reservation)
        inspection = inspect_record(destination)
        status = inspection["status"]
        if status != "complete":
            message = inspection["manifest"].get("error_message", "execution failed")
            print(f"brainlesslab: {message}; see {destination / 'execution.log'}", file=sys.stderr)
        print(json.dumps({"record": str(destination), "status": status}, ensure_ascii=False))
        return 0 if status == "complete" else 130 if status == "interrupted" else 1
    except (Exception, KeyboardInterrupt) as error:
        if reservation is not None and (reservation.path / ".RESERVED").exists():
            finalise_record(reservation, error=error)
        if destination is not None and (destination / "record.toml").is_file():
            print(
                json.dumps(
                    {"record": str(destination), "status": inspect_record(destination)["status"]},
                    ensure_ascii=False,
                )
            )
        print(f"brainlesslab: {type(error).__name__}: {error}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1


if __name__ == "__main__":
    raise SystemExit(main())
