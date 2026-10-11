"""Trusted publication validation and catalogue generation; submitted code is data."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

from .reports import (
    RecordView,
    _analyses,
    _id,
    _json_bytes,
    _load,
    _owned,
    _path,
    _standalone,
    _validate,
    check_publication,
    read_report,
    render_article,
    replication_material_present,
)


def _archive(path: Path) -> dict[str, bytes]:
    # Called only after check_publication has bounded and verified archive entries.
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist() if name != "inventory.json"}


def _source_closure(payload: dict[str, bytes], prefix: str) -> None:
    """Validate a bounded source archive as inert bytes, including its lockfile."""
    source = json.loads(payload[prefix + "source.json"])
    contents = payload[prefix + "package-source.zip"]
    if (
        source.get("format") != "brainlesslab-source-bundle"
        or type(source.get("version")) is not int
        or source.get("version") != 1
        or hashlib.sha256(contents).hexdigest() != source.get("sha256")
    ):
        raise ValueError("source archive differs from its source receipt")
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if not isinstance(source.get("files"), list) or source["files"] != sorted(set(names)):
            raise ValueError("source receipt needs a canonical file inventory")
        if len(entries) > 10_000 or sum(entry.file_size for entry in entries) > 256 * 1024 * 1024:
            raise ValueError("source archive exceeds validation limits")
        if (
            len(set(names)) != len(names)
            or set(names) != set(source["files"])
            or set(names) != set(source["file_sha256"])
        ):
            raise ValueError("source archive inventory differs from receipt")
        required = {
            "pyproject.toml",
            "uv.lock",
            ".python-version",
            "python/src/brainlesslab/__init__.py",
        }
        if not required.issubset(names):
            raise ValueError("source archive lacks package reconstruction inputs")
        for entry in entries:
            _path(Path("/source-validation"), entry.filename)
            mode = entry.external_attr >> 16
            if entry.is_dir() or mode & 0o170000 not in (0, 0o100000):
                raise ValueError("source archive entries must be regular files")
            if (
                hashlib.sha256(archive.read(entry)).hexdigest()
                != source["file_sha256"][entry.filename]
            ):
                raise ValueError("source file differs from source receipt")
        if archive.read("uv.lock") != payload[prefix + "uv.lock"]:
            raise ValueError("retained dependency lock differs from source archive")


def verify_article(root: Path, release: dict) -> None:
    """Rebuild from retained data with trusted code, never an archived renderer."""
    required = {
        "core.zip",
        "article.json",
        "index.html",
        "authoring/report.toml",
        "authoring/report.md",
    }
    if not required.issubset(release["artefacts"]):
        raise ValueError("publication lacks required report parts")
    if type(release["revision"]) is not int or release["revision"] < 1:
        raise ValueError("publication revision must be positive")
    core = _archive(root / "core.zip")
    renderer_required = {
        "renderer/package-source.zip",
        "renderer/source.json",
        "renderer/environment.json",
        "renderer/uv.lock",
    }
    if not renderer_required.issubset(core):
        raise ValueError("publication lacks the renderer source closure")
    _source_closure(core, "renderer/")
    with tempfile.TemporaryDirectory(prefix="brainlesslab-validate-") as temporary:
        base = Path(temporary)
        workspace = base / "workspace"
        workspace.mkdir()
        for name, contents in core.items():
            if name.startswith("workspace/"):
                target = _path(workspace, name.removeprefix("workspace/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(contents)
        from .workspaces import read_workspace

        index = read_workspace(workspace)
        draft = workspace / "reports" / release["id"]
        draft.mkdir(parents=True, exist_ok=True)
        for name, contents in core.items():
            if name.startswith("report/"):
                target = _path(draft, name.removeprefix("report/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != contents:
                    raise ValueError("conflicting retained report source")
                target.write_bytes(contents)
        for name in ("report.toml", "report.md"):
            if (draft / name).read_bytes() != (root / "authoring" / name).read_bytes():
                raise ValueError("published authoring differs from retained core")
        inputs = json.loads(core.get("analysis-inputs.json", b"{}"))
        if inputs:
            if "analysis-data.zip" not in release["artefacts"]:
                raise ValueError("required original analysis inputs supplement is missing")
            supplement = _archive(root / "analysis-data.zip")
            if set(inputs) != set(supplement):
                raise ValueError("analysis supplement input inventory differs from core")
            for name, digest in inputs.items():
                if hashlib.sha256(supplement[name]).hexdigest() != digest or not name.startswith(
                    "workspace/"
                ):
                    raise ValueError("analysis input supplement differs from core declaration")
                target = _path(workspace, name.removeprefix("workspace/"))
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != supplement[name]:
                    raise ValueError("analysis supplement conflicts with retained source")
                target.write_bytes(supplement[name])
        spec = read_report(draft)
        if spec.id != release["id"]:
            raise ValueError("publication identity differs from report source")
        references = {ref.id: ref for ref in index.references if ref.kind == "record"}
        records = []
        rerun_available = True
        for identity in spec.records:
            if identity not in references:
                raise ValueError("selected run is absent from retained workspace inventory")
            prefix = f"runs/{identity}/"
            receipt = json.loads(core[prefix + "receipt.json"])
            manifest_bytes = core[prefix + "original-record.toml"]
            manifest = tomllib.loads(manifest_bytes.decode())
            digest = hashlib.sha256(manifest_bytes).hexdigest()
            if (
                receipt.get("format") != "brainlesslab-published-run"
                or receipt.get("format_version") != 1
            ):
                raise ValueError("unsupported compact run receipt")
            if (
                receipt["id"] != identity
                or manifest["id"] != identity
                or manifest["format_version"] != receipt["original_format"]
                or receipt["original_manifest_sha256"] != digest
                or references[identity].sha256 != digest
            ):
                raise ValueError("compact run identity does not match its original manifest")
            included, omitted = receipt["included"], receipt["omitted"]
            if set(included) & set(omitted) or included | omitted != manifest["artifact_sha256"]:
                raise ValueError("compact receipt is not a projection of the original inventory")
            rerun_available &= replication_material_present(manifest, set(included))
            source_prefix = prefix + "environment/"
            if all(
                source_prefix + name in core
                for name in ("package-source.zip", "source.json", "uv.lock")
            ):
                _source_closure(core, source_prefix)
            record_root = _path(workspace, references[identity].path)
            record_root.mkdir(parents=True, exist_ok=True)
            (record_root / "record.toml").write_bytes(manifest_bytes)
            for name, expected in included.items():
                contents = core[prefix + name]
                if hashlib.sha256(contents).hexdigest() != expected:
                    raise ValueError("retained run artefact differs from original inventory")
                target = _path(record_root, name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != contents:
                    raise ValueError("retained run conflicts with analysis inputs")
                target.write_bytes(contents)
            if identity in spec.supplements:
                name = f"run-data-{identity}.zip"
                if name not in release["artefacts"]:
                    raise ValueError("declared full run supplement is missing")
                supplement = _archive(root / name)
                expected = {"record/" + path for path in manifest["artifacts"]}
                expected.add("record/record.toml")
                if receipt["status"] == "complete":
                    expected.add("record/DONE")
                elif receipt["status"] in ("failed", "interrupted"):
                    expected.add("record/FAILED")
                if (
                    set(supplement) != expected
                    or supplement["record/record.toml"] != manifest_bytes
                ):
                    raise ValueError("full supplement differs from original record inventory")
                for path, digest in manifest["artifact_sha256"].items():
                    contents = supplement["record/" + path]
                    if hashlib.sha256(contents).hexdigest() != digest:
                        raise ValueError("full supplement artefact differs from original record")
                for path, contents in supplement.items():
                    target = _path(record_root, path.removeprefix("record/"))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if target.exists() and target.read_bytes() != contents:
                        raise ValueError("supplement conflicts with retained original artefact")
                    target.write_bytes(contents)
                from .records import inspect_record

                inspection = inspect_record(record_root)
                if not inspection["checksums_valid"] or inspection["status"] != receipt["status"]:
                    raise ValueError("full supplement fails original record inspection")
            summary = (
                _load(record_root / "summary/summary.json")
                if "summary/summary.json" in included
                else {"summaries": [], "contrasts": []}
            )
            resolved = (
                _load(record_root / "resolved.toml", toml=True)
                if "resolved.toml" in included
                else {}
            )
            records.append(
                RecordView(
                    identity,
                    record_root,
                    _owned(manifest),
                    _owned(summary),
                    _owned(resolved),
                    receipt["status"],
                )
            )
        record_views = _validate(draft, spec, tuple(records))
        analyses = _analyses(draft, spec)
        capability = release["capabilities"]
        if (
            capability["replication_material_present"] != rerun_available
            or capability["simulation_rerun_specified"] != rerun_available
            or capability["report_readable"] is not True
        ):
            raise ValueError("rerun capability differs from retained replication inputs")
        expected_originals = all(
            all(e.get("retained", True) for e in a["receipt"]["inputs"]) for a in analyses
        )
        if capability["original_analysis_inputs_retained"] != expected_originals:
            raise ValueError("analysis capability differs from retained inputs")
        from .reports import _reproductions, _rerun_verified

        comparisons = _reproductions(draft, spec, record_views)
        if capability["rerun_verified"] != _rerun_verified(spec, comparisons):
            raise ValueError("verified reproduction differs from retained comparison receipts")
        if capability.get("reanalysis_verified"):
            raise ValueError("verified reanalysis requires a supported comparison receipt")
        expected = render_article(
            draft, spec, record_views, renderer_version=release["renderer_version"]
        )
        if _json_bytes(expected) != (root / "article.json").read_bytes():
            raise ValueError("published article differs from trusted rendering")
        if _json_bytes(expected) != core["report/article.json"]:
            raise ValueError("retained article differs from trusted rendering")
        if _standalone(expected) != (root / "index.html").read_bytes():
            raise ValueError("standalone HTML differs from trusted rendering")


def catalogue(root: str | Path) -> dict:
    directory = Path(root)
    reports = []
    if directory.is_symlink():
        raise ValueError("report root cannot be a symlink")
    if directory.exists():
        for report in sorted(directory.iterdir()):
            if report.name in ("README.md", ".gitkeep"):
                continue
            if report.is_symlink() or not report.is_dir():
                raise ValueError("report catalogue accepts only report directories")
            _id(report.name)
            for revision in sorted(report.iterdir()):
                if (
                    revision.is_symlink()
                    or not revision.is_dir()
                    or not re.fullmatch(r"v[1-9][0-9]*", revision.name)
                ):
                    raise ValueError("report revisions must be real vNUMBER directories")
                inspection = check_publication(revision)
                if inspection["id"] != report.name or inspection["revision"] != int(
                    revision.name[1:]
                ):
                    raise ValueError("report directory differs from publication identity")
                article = _load(revision / "article.json")
                reports.append(
                    {
                        "id": inspection["id"],
                        "revision": inspection["revision"],
                        "directory": str(revision.resolve()),
                        "title": article["title"],
                        "description": article["description"],
                        "authors": article["authors"],
                        "tags": article["tags"],
                    }
                )
    return {"format": "brainlesslab-report-catalogue", "format_version": 1, "reports": reports}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "catalogue"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        output = catalogue(args.root)
        if args.command == "check":
            output = {"valid": True, "reports": len(output["reports"])}
        print(json.dumps(output, sort_keys=True, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as error:
        print(f"brainlesslab publications: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
