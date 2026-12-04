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
import urllib.error
import urllib.request
import zipfile
from collections.abc import Mapping
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from .reports import (
    MAX_TEXT,
    RecordView,
    _analyses,
    _id,
    _json_bytes,
    _load,
    _owned,
    _path,
    _publication_asset_path,
    _sha,
    _spec_bundle_path,
    _standalone,
    _strict,
    _validate,
    check_publication,
    read_report,
    render_article,
    render_article_with_assets,
    replication_material_present,
)

_SHA = re.compile(r"^[a-f0-9]{64}$")
_EXTERNAL_CHUNK_BYTES = 64 * 1024


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not isinstance(newurl, str) or not newurl.startswith("https://"):
            raise ValueError(f"refusing non-HTTPS redirect for external artefact: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def verify_external_artefacts(
    external_artefacts: Mapping[str, Mapping[str, Any]], *, timeout: float = 30.0
) -> None:
    """Download and verify pinned external archives over HTTPS with strict byte caps."""
    if not external_artefacts:
        return
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler)
    for name, entry in sorted(external_artefacts.items()):
        url = entry["url"]
        expected_bytes = entry["bytes"]
        expected_sha = entry["sha256"]
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ValueError(f"external artefact URL must use https://: {name}")
        if type(expected_bytes) is not int or expected_bytes <= 0:
            raise ValueError(f"invalid expected byte count for external artefact: {name}")
        if not isinstance(expected_sha, str) or not _SHA.fullmatch(expected_sha):
            raise ValueError(f"invalid expected SHA-256 for external artefact: {name}")
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "BrainlessLab-Publication-Verifier/2"},
            method="GET",
        )
        with opener.open(request, timeout=timeout) as response:
            final_url = response.geturl()
            if not isinstance(final_url, str) or not final_url.startswith("https://"):
                raise ValueError(f"external artefact resolved to non-HTTPS URL: {name}")
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError as error:
                    raise ValueError(
                        f"invalid Content-Length for external artefact {name}"
                    ) from error
                if declared > expected_bytes:
                    raise ValueError(
                        f"external artefact {name} exceeds declared byte size "
                        f"({declared} > {expected_bytes})"
                    )
            digest = hashlib.sha256()
            total = 0
            while True:
                chunk = response.read(_EXTERNAL_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
                if total > expected_bytes:
                    raise ValueError(
                        f"external artefact {name} exceeds declared byte size ({expected_bytes})"
                    )
                digest.update(chunk)
            if total != expected_bytes:
                raise ValueError(
                    f"external artefact {name} byte size mismatch: "
                    f"expected {expected_bytes}, got {total}"
                )
            actual_sha = digest.hexdigest()
            if actual_sha != expected_sha:
                raise ValueError(
                    f"external artefact {name} SHA-256 mismatch: "
                    f"expected {expected_sha}, got {actual_sha}"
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


def _verify_article_v1(root: Path, release: dict) -> None:
    """Rebuild v1 publication from retained archives with trusted code."""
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


def _validate_v2_analysis_receipt(root: Path, relpath: str, spec, draft: Path) -> dict:
    receipt = _load(_path(root, relpath), toml=True)
    _strict(
        receipt,
        {
            "format",
            "format_version",
            "id",
            "command",
            "environment",
            "seeds",
            "method",
            "independent_unit",
            "status",
            "source",
            "inputs",
            "outputs",
            "regeneration",
            "notes",
        },
        {
            "format",
            "format_version",
            "id",
            "command",
            "environment",
            "seeds",
            "method",
            "independent_unit",
            "status",
            "source",
            "inputs",
            "outputs",
        },
    )
    if receipt["format"] != "brainlesslab-analysis" or receipt["format_version"] != 1:
        raise ValueError("unsupported analysis receipt")
    _id(receipt["id"])
    for field in ("command", "environment", "method", "independent_unit"):
        if not isinstance(receipt[field], str) or not receipt[field].strip():
            raise ValueError(f"analysis {field} must be nonempty text")
    if not isinstance(receipt["seeds"], list):
        raise ValueError("analysis seeds must be a list")
    if receipt["status"] not in ("declared", "completed", "failed"):
        raise ValueError("unknown analysis execution status")
    for category in ("source", "inputs", "outputs"):
        if not isinstance(receipt[category], list):
            raise ValueError("analysis artefact categories must be lists")
        for entry in receipt[category]:
            _strict(
                entry,
                {"path", "sha256", "selection", "retained", "regeneration"},
                {"path", "sha256"},
            )
            if not _SHA.fullmatch(entry["sha256"]):
                raise ValueError("invalid analysis artefact hash")
            if "retained" in entry and type(entry["retained"]) is not bool:
                raise ValueError("retained must be a boolean")
            if category == "source" and entry.get("retained", True):
                bundled = _spec_bundle_path(entry["path"], "analyses")
                src_file = _path(root, bundled)
                if not src_file.is_file() or _sha(src_file) != entry["sha256"]:
                    raise ValueError(f"analysis source missing or changed: {bundled}")
            elif not entry.get("retained", True) and (
                category != "inputs" or not entry.get("regeneration")
            ):
                raise ValueError("omitted analysis inputs need an explicit regeneration procedure")
    for view in spec.views:
        if view.analysis and _spec_bundle_path(view.analysis, "analyses") == relpath and view.asset:
            asset_rel = _publication_asset_path(view.asset)
            asset_file = _path(root, asset_rel)
            if not asset_file.is_file():
                raise ValueError(f"missing publication view asset: {asset_rel}")
            asset_sha = _sha(asset_file)
            expected_ws_suffix = f"reports/{spec.id}/{view.asset}"
            if not any(
                (o["path"] == expected_ws_suffix or o["path"].endswith("/" + view.asset))
                and o["sha256"] == asset_sha
                for o in receipt["outputs"]
            ):
                raise ValueError("custom view is not bound to a declared analysis output")
    return receipt


def _verify_article_v2(root: Path, release: dict) -> None:
    """Verify v2 spec-bundle, plan resolution, assets and trusted renderer_version=3 article."""
    from .plans import read_plan, resolve
    from .workspaces import read_workspace

    required = {
        "article.json",
        "authoring/report.toml",
        "authoring/report.md",
        "spec-bundle/workspace.toml",
        "spec-bundle/workspace-readme.md",
        "spec-bundle/REPRODUCE.md",
    }
    if not required.issubset(release["artefacts"]):
        raise ValueError("v2 publication lacks required report or spec-bundle parts")
    with tempfile.TemporaryDirectory(prefix="brainlesslab-validate-v2-") as temporary:
        base = Path(temporary)
        workspace = base / "workspace"
        workspace.mkdir()
        (workspace / "workspace.toml").write_bytes(
            (root / "spec-bundle/workspace.toml").read_bytes()
        )
        (workspace / "README.md").write_bytes(
            (root / "spec-bundle/workspace-readme.md").read_bytes()
        )
        index = read_workspace(workspace)
        draft = workspace / "reports" / release["id"]
        draft.mkdir(parents=True, exist_ok=True)
        for name in ("report.toml", "report.md"):
            (draft / name).write_bytes((root / "authoring" / name).read_bytes())
        spec = read_report(draft)
        if spec.id != release["id"]:
            raise ValueError("publication identity differs from report source")
        if (
            spec.title != release["title"]
            or (spec.summary or spec.description) != release["summary"]
            or spec.tier != release["tier"]
            or spec.display_order != release["display_order"]
            or spec.further_work != release["further_work"]
            or spec.selection != release["selection"]
            or [{"id": r.id, "label": r.label, "note": r.note} for r in spec.related_reports]
            != release["related_reports"]
        ):
            raise ValueError("publication release metadata differs from authoring/report.toml")
        if not spec.records or not spec.selection.strip():
            raise ValueError("a report needs selected runs and a selection rationale")

        # Stage referenced custom/illustration view assets into virtual draft.
        for view in spec.views:
            if view.kind in ("custom", "illustration"):
                if not view.asset or not view.caption or not view.alt:
                    raise ValueError("custom views need asset, caption and alt text")
                pub_asset = _publication_asset_path(view.asset)
                if pub_asset not in release["artefacts"]:
                    raise ValueError(f"missing publication asset: {pub_asset}")
                dst = _path(draft, view.asset)
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((root / pub_asset).read_bytes())
            elif view.asset or view.analysis:
                raise ValueError("built-in views cannot override their result binding")

        # Validate declared notes exist in spec-bundle.
        for note in spec.notes:
            bundled = _spec_bundle_path(note, "notes")
            if bundled not in release["artefacts"]:
                raise ValueError(f"declared note missing from spec-bundle: {bundled}")
            note_file = _path(root, bundled)
            if (
                not note_file.is_file()
                or note_file.stat().st_size > MAX_TEXT
                or note_file.suffix != ".md"
            ):
                raise ValueError("retained notes must be bounded Markdown files")

        # Validate runs and resolve every submitted plan cleanly.
        references = {ref.id: ref for ref in index.references if ref.kind == "record"}
        records: list[RecordView] = []
        expected_plans: list[str] = []
        for identity in spec.records:
            if identity not in references:
                raise ValueError("selected run is absent from retained workspace inventory")
            prefix = f"spec-bundle/runs/{identity}/"
            required_run = {
                prefix + "original-record.toml",
                prefix + "submitted-plan.toml",
                prefix + "resolved.toml",
                prefix + "summary.json",
                prefix + "receipt.json",
            }
            if not required_run.issubset(release["artefacts"]):
                raise ValueError(f"run {identity} lacks required spec-bundle files")
            receipt = _load(root / (prefix + "receipt.json"))
            manifest_bytes = (root / (prefix + "original-record.toml")).read_bytes()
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
            plan_source = receipt.get("plan_source")
            if (
                plan_source not in ("submitted-plan.toml", "request.toml")
                or plan_source not in included
            ):
                raise ValueError("compact run receipt must declare plan_source in included")
            file_map = {
                plan_source: prefix + "submitted-plan.toml",
                "resolved.toml": prefix + "resolved.toml",
                "summary/summary.json": prefix + "summary.json",
            }
            if "calibration.json" in manifest["artifact_sha256"]:
                if (
                    "calibration.json" not in included
                    or (prefix + "calibration.json") not in release["artefacts"]
                ):
                    raise ValueError(
                        f"run {identity} calibration.json must be retained in spec-bundle"
                    )
                file_map["calibration.json"] = prefix + "calibration.json"
            for orig_name, rel in file_map.items():
                if _sha(root / rel) != included[orig_name]:
                    raise ValueError(
                        f"spec-bundle file differs from original record inventory: {rel}"
                    )

            # Verify submitted plan parses and resolves cleanly without simulation.
            resolve(read_plan(root / (prefix + "submitted-plan.toml")))
            expected_plans.append(prefix + "submitted-plan.toml")

            record_root = _path(workspace, references[identity].path)
            record_root.mkdir(parents=True, exist_ok=True)
            (record_root / "record.toml").write_bytes(manifest_bytes)
            summary = _load(root / (prefix + "summary.json"))
            resolved = _load(root / (prefix + "resolved.toml"), toml=True)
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

        if release["reconstitution"]["plans"] != expected_plans:
            raise ValueError("reconstitution plans differ from selected runs")

        known_ids = {r.id for r in records}
        for view in spec.views:
            if not set(view.records).issubset(known_ids):
                raise ValueError("view references a run outside the report selection")
        prose = (draft / "report.md").read_text(encoding="utf-8")
        referenced = re.findall(r"\{\{view:([^}]+)\}\}", prose)
        if any(v not in {view.id for view in spec.views} for v in referenced):
            raise ValueError("prose references an unknown view")

        # Validate analysis receipts and sources.
        analysis_receipts = []
        expected_analyses = []
        for apath in sorted({v.analysis for v in spec.views if v.analysis}):
            bundled = _spec_bundle_path(apath, "analyses")
            if bundled not in release["artefacts"]:
                raise ValueError(f"declared analysis receipt missing from spec-bundle: {bundled}")
            analysis_receipts.append(_validate_v2_analysis_receipt(root, bundled, spec, draft))
            expected_analyses.append(bundled)
        if release["reconstitution"]["analyses"] != expected_analyses:
            raise ValueError("reconstitution analyses differ from declared views")

        # Verify capabilities match derived reality.
        capability = release["capabilities"]
        det_specified = bool(records)
        ext_pinned = bool(release["external_artefacts"])
        has_inputs = any(receipt["inputs"] for receipt in analysis_receipts)
        declared_retained = all(
            all(e.get("retained", True) for e in receipt["inputs"]) for receipt in analysis_receipts
        )
        expected_originals = True if not has_inputs else (declared_retained and ext_pinned)
        expected_caps = {
            "report_readable": True,
            "replication_material_present": det_specified,
            "deterministic_reconstitution_specified": det_specified,
            "original_analysis_inputs_retained": expected_originals,
            "external_archives_pinned": ext_pinned,
            "simulation_rerun_specified": det_specified,
            "reanalysis_verified": False,
            "rerun_verified": False,
        }
        if capability != expected_caps:
            raise ValueError("v2 publication capabilities differ from retained material")

        expected_article, expected_assets = render_article_with_assets(
            draft, spec, tuple(records), renderer_version=3, comparisons=()
        )
        if "data:image/" in expected_article["body_html"]:
            raise ValueError("v2 article.json must not embed base64 images")
        if _json_bytes(expected_article) != (root / "article.json").read_bytes():
            raise ValueError("published article differs from trusted rendering")
        published_assets = {k for k in release["artefacts"] if k.startswith("assets/")}
        if published_assets != set(expected_assets):
            raise ValueError("published assets directory differs from rendered view assets")
        for relpath, expected_bytes in expected_assets.items():
            if (root / relpath).read_bytes() != expected_bytes:
                raise ValueError(f"published asset differs from trusted rendering: {relpath}")


def verify_article(root: Path, release: dict) -> None:
    """Rebuild from retained data with trusted code, never an archived renderer."""
    version = release.get("format_version")
    if version == 1:
        _verify_article_v1(root, release)
    elif version == 2:
        _verify_article_v2(root, release)
    else:
        raise ValueError("unsupported publication version")


def catalogue(root: str | Path, *, verify_external: bool = False) -> dict:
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
                inspection = check_publication(revision, verify_external=verify_external)
                if inspection["id"] != report.name or inspection["revision"] != int(
                    revision.name[1:]
                ):
                    raise ValueError("report directory differs from publication identity")
                release = _load(revision / "release.json")
                article = _load(revision / "article.json")
                reports.append(
                    {
                        "id": inspection["id"],
                        "revision": inspection["revision"],
                        "format_version": release["format_version"],
                        "renderer_version": release["renderer_version"],
                        "workspace": release["workspace"],
                        "directory": str(revision.resolve()),
                        "title": release.get("title", article["title"]),
                        "description": article["description"],
                        "summary": release.get("summary", article["description"]),
                        "authors": article["authors"],
                        "tags": article["tags"],
                        "tasks": article["tasks"],
                        "models": article["models"],
                        "operations": article["operations"],
                        "tier": release.get("tier", "flagship"),
                        "display_order": release.get("display_order", 100),
                        "related_reports": release.get("related_reports", []),
                        "further_work": release.get("further_work", ""),
                        "capabilities": release["capabilities"],
                        "reconstitution": release.get("reconstitution"),
                        "artefacts": release["artefacts"],
                        "external_artefacts": release.get("external_artefacts", {}),
                    }
                )
    return {"format": "brainlesslab-report-catalogue", "format_version": 1, "reports": reports}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "catalogue"))
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--verify-external",
        action="store_true",
        help="download and verify SHA-256 and byte counts of pinned external_artefacts over HTTPS",
    )
    args = parser.parse_args(argv)
    try:
        with redirect_stdout(sys.stderr):
            output = catalogue(args.root, verify_external=args.verify_external)
        if args.command == "check":
            output = {"valid": True, "reports": len(output["reports"])}
        print(json.dumps(output, sort_keys=True, ensure_ascii=False))
        return 0
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        zipfile.BadZipFile,
        urllib.error.URLError,
    ) as error:
        print(f"brainlesslab publications: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
