"""Inert report authoring, static rendering and bounded publication exports.

Report commands read recorded values. They never resolve archival plans or execute
simulation, custom analysis, source archives or author-supplied templates.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import math
import os
import re
import shutil
import tempfile
import tomllib
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

import tomli_w

from .records import inspect_record

PUBLICATION_LIMIT = 25 * 1024 * 1024
RENDERER_VERSION = 2
MAX_TEXT = 16 * 1024 * 1024
_ID = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_SHA = re.compile(r"^[a-f0-9]{64}$")


def _id(value: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("IDs must be lowercase kebab-case")
    return value


def _path(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("expected a portable relative path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError("path must stay inside its declared root")
    target = root
    for part in relative.parts:
        target = target / part
        if target.is_symlink():
            raise ValueError("symlinks are not accepted")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("path escapes its declared root")
    return target


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load(path: Path, *, toml=False):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_TEXT:
        raise ValueError(f"missing or oversized text file: {path.name}")
    text = path.read_text(encoding="utf-8")
    return (
        tomllib.loads(text)
        if toml
        else json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    )


def _plain(value):
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_plain(v) for v in value]
    return value


def _owned(value) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _owned(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_owned(v) for v in value)
    return value


def _json_bytes(value) -> bytes:
    return (
        json.dumps(_plain(value), sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()


def _strict(document: dict, allowed: set[str], required: set[str]) -> None:
    if set(document) - allowed or required - set(document):
        fields = sorted(set(document) - allowed | required - set(document))
        raise ValueError(f"unexpected or missing fields: {fields}")


@dataclass(frozen=True)
class RecordView:
    id: str
    root: Path
    manifest: Mapping
    summary: Mapping
    resolved: Mapping
    status: str


@dataclass(frozen=True)
class ViewSpec:
    id: str
    kind: str
    records: tuple[str, ...]
    targets: tuple[str, ...] = ()
    asset: str = ""
    analysis: str = ""
    caption: str = ""
    alt: str = ""
    axis: str = ""
    attribution: str = ""


@dataclass(frozen=True)
class ReportSpec:
    id: str
    title: str
    description: str
    authors: tuple[str, ...]
    tags: tuple[str, ...]
    records: tuple[str, ...]
    views: tuple[ViewSpec, ...]
    supplements: tuple[str, ...]
    selection: str
    reproductions: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()


def read_record_view(root: Path) -> RecordView:
    inspected = inspect_record(root)
    if not inspected["checksums_valid"]:
        raise ValueError(f"record integrity failed: {root.name}")
    manifest = inspected["manifest"]
    version = manifest["format_version"]
    if version not in (2, 3):
        raise ValueError(
            "report rendering supports Python records v2/v3; historical records stay separate"
        )
    summary_path = root / "summary/summary.json"
    summary = _load(summary_path) if summary_path.exists() else {"summaries": [], "contrasts": []}
    resolved_path = root / "resolved.toml"
    resolved = _load(resolved_path, toml=True) if resolved_path.exists() else {}
    if inspected["complete"]:
        needed = {
            "request.toml",
            "resolved.toml",
            "trials.csv",
            "seeds.csv",
            "summary/summary.json",
            "environment/source.json",
            "environment/package-source.zip",
            "environment/environment.json",
            "environment/uv.lock",
        }
        if not needed.issubset(set(manifest["artifacts"])):
            raise ValueError("complete record is missing required scientific artefacts")
    seen = set()
    for row in summary.get("summaries", []):
        target = row["target_id"]
        if target in seen:
            raise ValueError("duplicate summary target")
        seen.add(target)
        for count in ("completed_trials", "failed_trials", "independent_blocks"):
            if not isinstance(row[count], int) or row[count] < 0:
                raise ValueError("invalid summary sample count")
        for name in ("raw", "normalised"):
            value = row["outcome"].get(name)
            if value is not None and (
                not isinstance(value, (float, int)) or not math.isfinite(value)
            ):
                raise ValueError("outcomes must be finite or explicitly unavailable")
    return RecordView(
        manifest["id"],
        root,
        _owned(manifest),
        _owned(summary),
        _owned(resolved),
        inspected["status"],
    )


def _workspace(draft: Path) -> Path:
    root = draft.resolve().parent.parent
    if draft.parent.name != "reports" or not (root / "workspace.toml").is_file():
        raise ValueError("a report draft must be under WORKSPACE/reports/REPORT_ID")
    return root


def _records(draft: Path, spec: ReportSpec) -> tuple[RecordView, ...]:
    from .workspaces import read_workspace

    root = _workspace(draft)
    workspace = read_workspace(root)
    references = {r.id: r for r in workspace.references if r.kind == "record"}
    views = []
    for identity in spec.records:
        if identity not in references:
            raise ValueError(f"record is not attached to workspace: {identity}")
        ref = references[identity]
        record_root = _path(root, ref.path)
        if ref.sha256 != _sha(record_root / "record.toml"):
            raise ValueError(f"attached record manifest changed: {identity}")
        view = read_record_view(record_root)
        if view.id != identity:
            raise ValueError("attached identity differs from original record")
        views.append(view)
    return tuple(views)


def init_report(workspace: str | Path, identity: str, *, title: str | None = None) -> Path:
    from .workspaces import read_workspace

    root = Path(workspace)
    index = read_workspace(root)
    draft = root / "reports" / _id(identity)
    draft.mkdir(parents=True, exist_ok=False)
    runs = [r.id for r in index.references if r.kind == "record"]
    document = dict(
        format="brainlesslab-report",
        format_version=1,
        id=identity,
        title=title or identity.replace("-", " ").capitalize(),
        description="",
        authors=[],
        tags=[],
        records=runs,
        supplements=[],
        selection="All attached runs at report creation; update if selecting a subset.",
        views=[dict(id="outcomes", kind="outcome", records=runs)],
    )
    (draft / "report.toml").write_text(tomli_w.dumps(document))
    (draft / "report.md").write_text(
        "## Question\n\nDescribe the question and motivation.\n\n"
        "## Method\n\nDescribe the conditions and independent units.\n\n"
        "## Results\n\n{{view:outcomes}}\n\n## Interpretation\n\n"
        "Explain what you infer and what remains uncertain.\n\n"
        "## Next steps\n\nDescribe the next investigation.\n",
        encoding="utf-8",
    )
    (draft / "assets").mkdir()
    return draft


def read_report(draft: str | Path) -> ReportSpec:
    root = Path(draft)
    document = _load(_path(root, "report.toml"), toml=True)
    _strict(
        document,
        {
            "format",
            "format_version",
            "id",
            "title",
            "description",
            "authors",
            "tags",
            "records",
            "views",
            "supplements",
            "selection",
            "reproductions",
            "notes",
        },
        {"format", "format_version", "id", "title", "records"},
    )
    if (
        document["format"] != "brainlesslab-report"
        or type(document["format_version"]) is not int
        or document["format_version"] != 1
    ):
        raise ValueError("unsupported report format")
    for name in ("title", "description", "selection"):
        if not isinstance(document.get(name, ""), str):
            raise ValueError(f"report {name} must be text")
    if not document["title"].strip():
        raise ValueError("report title cannot be empty")
    views = []
    for row in document.get("views", []):
        _strict(
            row,
            {
                "id",
                "kind",
                "records",
                "targets",
                "asset",
                "analysis",
                "caption",
                "alt",
                "axis",
                "attribution",
            },
            {"id", "kind"},
        )
        if row["kind"] not in (
            "outcome",
            "interval",
            "contrast",
            "sweep",
            "custom",
            "illustration",
        ):
            raise ValueError("unsupported view kind")
        for name in ("asset", "analysis", "caption", "alt", "axis", "attribution"):
            if not isinstance(row.get(name, ""), str):
                raise ValueError(f"view {name} must be text")
        for name in ("records", "targets"):
            values = row.get(name, [])
            if (
                not isinstance(values, list)
                or any(not isinstance(v, str) or not v for v in values)
                or len(values) != len(set(values))
            ):
                raise ValueError(f"view {name} must be a unique list of identities")
        views.append(
            ViewSpec(
                _id(row["id"]),
                row["kind"],
                tuple(row.get("records", [])),
                tuple(row.get("targets", [])),
                row.get("asset", ""),
                row.get("analysis", ""),
                row.get("caption", ""),
                row.get("alt", ""),
                row.get("axis", ""),
                row.get("attribution", ""),
            )
        )
    if len({v.id for v in views}) != len(views):
        raise ValueError("view IDs must be unique")
    for key in ("records", "authors", "tags", "supplements", "reproductions", "notes"):
        values = document.get(key, [])
        if (
            not isinstance(values, list)
            or any(not isinstance(v, str) or not v for v in values)
            or len(values) != len(set(values))
        ):
            raise ValueError(f"{key} must be a unique list of nonempty strings")
    for tag in document.get("tags", []):
        _id(tag)
    return ReportSpec(
        _id(document["id"]),
        document["title"],
        document.get("description", ""),
        tuple(document.get("authors", [])),
        tuple(document.get("tags", [])),
        tuple(document["records"]),
        tuple(views),
        tuple(document.get("supplements", [])),
        document.get("selection", ""),
        tuple(document.get("reproductions", [])),
        tuple(document.get("notes", [])),
    )


def _asset(draft: Path, name: str) -> tuple[bytes, str]:
    path = _path(draft, name)
    if path.stat().st_size > PUBLICATION_LIMIT:
        raise ValueError("asset exceeds publication limit")
    suffix = path.suffix.lower()
    if suffix not in (".png", ".webp", ".jpg", ".jpeg", ".csv"):
        raise ValueError("custom assets must be raster images or CSV tables")
    data = path.read_bytes()
    if suffix == ".csv":
        rows = list(csv.reader(io.StringIO(data.decode())))
        if len(rows) > 10001 or any(len(r) > 128 for r in rows):
            raise ValueError("CSV exceeds row or column limit")
        if not rows:
            raise ValueError("empty CSV")
        return data, "csv"
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.width * image.height > 25_000_000 or image.format not in ("PNG", "WEBP", "JPEG"):
            raise ValueError("image exceeds pixel limit or has unsupported content")
        image.verify()
    return data, {
        ".png": "image/png",
        ".webp": "image/webp",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }[suffix]


def _analyses(draft: Path, spec: ReportSpec) -> tuple[dict, ...]:
    workspace = _workspace(draft)
    receipts = []
    for name in sorted({v.analysis for v in spec.views if v.analysis}):
        path = _path(workspace, name)
        receipt = _load(path, toml=True)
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
            raise ValueError("analysis seeds must be a list; empty for deterministic work")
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
                file = _path(workspace, entry["path"])
                if entry.get("retained", True):
                    if not file.is_file() or _sha(file) != entry["sha256"]:
                        raise ValueError(f"analysis dependency missing or changed: {entry['path']}")
                elif category != "inputs" or not entry.get("regeneration"):
                    raise ValueError(
                        "omitted analysis inputs need an explicit regeneration procedure"
                    )
        for view in spec.views:
            if view.analysis == name and view.asset:
                asset = _path(draft, view.asset)
                if not any(
                    _path(workspace, o["path"]).resolve() == asset.resolve()
                    and o["sha256"] == _sha(asset)
                    for o in receipt["outputs"]
                ):
                    raise ValueError("custom view is not bound to a declared analysis output")
        receipts.append({"path": name, "receipt": receipt})
    return tuple(receipts)


def _reproductions(
    draft: Path, spec: ReportSpec, records: tuple[RecordView, ...]
) -> tuple[dict, ...]:
    """Recompute authored comparison receipts from retained intact records."""
    from .reproduction import compare_records

    known = {record.id: record for record in records}
    receipts = []
    pairs = set()
    for name in spec.reproductions:
        receipt = _load(_path(_workspace(draft), name))
        if (
            receipt.get("format") != "brainlesslab-reproduction"
            or receipt.get("format_version") != 1
        ):
            raise ValueError("unsupported reproduction receipt")
        original, replay = receipt["original"]["id"], receipt["replay"]["id"]
        if original == replay or not {original, replay}.issubset(known):
            raise ValueError("comparison must link two distinct selected records")
        if not {original, replay}.issubset(spec.supplements):
            raise ValueError("comparison requires full original and replay run supplements")
        if (original, replay) in pairs:
            raise ValueError("duplicate reproduction comparison")
        pairs.add((original, replay))
        expected = compare_records(
            known[original].root,
            known[replay].root,
            atol=receipt["policy"]["atol"],
            rtol=receipt["policy"]["rtol"],
        ).to_dict()
        if _json_bytes(receipt) != _json_bytes(expected):
            raise ValueError("reproduction receipt differs from retained record comparison")
        receipts.append(receipt)
    graph: dict[str, set[str]] = {}
    for original, replay in pairs:
        graph.setdefault(original, set()).add(replay)
    pending = dict((node, set(children)) for node, children in graph.items())
    while pending:
        leaves = {node for node, children in pending.items() if not children.intersection(pending)}
        if not leaves:
            raise ValueError("reproduction relationships cannot contain cycles")
        for node in leaves:
            del pending[node]
    return tuple(receipts)


def _rerun_verified(spec: ReportSpec, receipts: tuple[dict, ...]) -> bool:
    replay_ids = {receipt["replay"]["id"] for receipt in receipts}
    originating = set(spec.records) - replay_ids
    matching = {receipt["original"]["id"] for receipt in receipts if receipt["matches"]}
    return (
        bool(originating) and originating.issubset(matching) and all(r["matches"] for r in receipts)
    )


def _validate(
    draft: Path,
    spec: ReportSpec,
    records: tuple[RecordView, ...] | None = None,
) -> tuple[RecordView, ...]:
    records = _records(draft, spec) if records is None else records
    known = {r.id for r in records}
    for view in spec.views:
        if not set(view.records).issubset(known):
            raise ValueError("view references a run outside the report selection")
        if view.kind in ("custom", "illustration"):
            if not view.asset or not view.caption or not view.alt:
                raise ValueError("custom views need asset, caption and alt text")
            _asset(draft, view.asset)
            if view.kind == "custom" and not view.analysis:
                raise ValueError("data views require an analysis receipt")
            if view.kind == "illustration" and (
                view.analysis or not view.attribution or _asset(draft, view.asset)[1] == "csv"
            ):
                raise ValueError(
                    "illustrations need raster content and attribution, without analysis"
                )
        elif view.asset or view.analysis:
            raise ValueError("built-in views cannot override their result binding")
    for name in spec.supplements:
        if name not in known:
            raise ValueError("supplements must name selected run IDs")
    _analyses(draft, spec)
    _reproductions(draft, spec, records)
    for name in spec.notes:
        path = _path(_workspace(draft), name)
        if not path.is_file() or path.stat().st_size > MAX_TEXT or path.suffix != ".md":
            raise ValueError("retained notes must be bounded Markdown files")
    prose = _path(draft, "report.md")
    if not prose.is_file() or prose.stat().st_size > MAX_TEXT:
        raise ValueError("missing or oversized report prose")
    referenced = re.findall(r"\{\{view:([^}]+)\}\}", prose.read_text())
    if any(v not in {view.id for view in spec.views} for v in referenced):
        raise ValueError("prose references an unknown view")
    if not spec.records or not spec.selection.strip():
        raise ValueError("a report needs selected runs and a selection rationale")
    return records


def _number(value) -> str:
    return "Unavailable" if value is None else f"{value:.6g}"


def _table(headers, rows) -> str:
    return (
        "<div class='table-wrap' tabindex='0' role='region' aria-label='Report table'>"
        "<table><thead><tr>"
        + "".join(f"<th scope='col'>{html.escape(str(h))}</th>" for h in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def _view(
    draft: Path,
    view: ViewSpec,
    records: tuple[RecordView, ...],
    renderer_version: int = RENDERER_VERSION,
) -> str:
    if renderer_version == 1:
        return _render_view(draft, view, records, renderer_version)
    from .report_style import chart_style

    with chart_style():
        return _render_view(draft, view, records, renderer_version)


def _render_view(
    draft: Path, view: ViewSpec, records: tuple[RecordView, ...], renderer_version: int
) -> str:
    import base64

    chosen = [r for r in records if r.id in view.records]
    rows = [
        (r, s)
        for r in chosen
        for s in r.summary.get("summaries", ())
        if not view.targets or s["target_id"] in view.targets
    ]
    if view.targets and set(view.targets) - {s["target_id"] for _, s in rows}:
        raise ValueError("view references an unknown target")
    if view.kind in ("custom", "illustration"):
        data, mime = _asset(draft, view.asset)
        if mime == "csv":
            values = list(csv.reader(io.StringIO(data.decode())))
            content = _table(values[0], values[1:])
        else:
            encoded = base64.b64encode(data).decode()
            if renderer_version == 1:
                content = (
                    f'<img loading="lazy" alt="{html.escape(view.alt, quote=True)}" '
                    f'src="data:{mime};base64,{encoded}">'
                )
            else:
                from PIL import Image

                with Image.open(io.BytesIO(data)) as image:
                    width, height = image.size
                content = (
                    f'<img loading="lazy" decoding="async" width="{width}" height="{height}" '
                    f'alt="{html.escape(view.alt, quote=True)}" src="data:{mime};base64,{encoded}">'
                )
    elif view.kind == "outcome":
        content = _table(
            (
                "Run",
                "Condition",
                "Outcome",
                "Raw",
                "Adjusted",
                "Completed",
                "Failed",
                "Blocks",
                "Unit",
            ),
            [
                (
                    r.id,
                    s["target_id"],
                    s["outcome"]["key"],
                    _number(s["outcome"].get("raw")),
                    _number(s["outcome"].get("normalised")),
                    s["completed_trials"],
                    s["failed_trials"],
                    s["independent_blocks"],
                    s["independent_unit"],
                )
                for r, s in rows
            ],
        )
    elif view.kind == "contrast":
        contrasts = [(r.id, c) for r in chosen for c in r.summary.get("contrasts", ())]
        content = _table(
            ("Run", "Recorded paired contrast"),
            [(r, json.dumps(_plain(c), sort_keys=True)) for r, c in contrasts],
        )
    else:
        if "MPLCONFIGDIR" not in os.environ:
            cache = _path(draft, ".cache/matplotlib")
            cache.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(cache.resolve())
        if "XDG_CACHE_HOME" not in os.environ:
            cache_home = _path(draft, ".cache")
            cache_home.mkdir(parents=True, exist_ok=True)
            os.environ["XDG_CACHE_HOME"] = str(cache_home.resolve())
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        if len({s["outcome"]["key"] for _, s in rows}) > 1:
            raise ValueError("a plot cannot combine different outcome units")
        figure = Figure(figsize=(7, 3.5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots()
        for index, (record, summary) in enumerate(rows):
            value = summary["outcome"].get("raw")
            if value is None:
                continue
            x = index
            if view.kind == "sweep":
                if not view.axis:
                    raise ValueError("sweep views need a declared numeric composition axis")
                target = next(
                    t
                    for t in record.resolved["request"]["targets"]
                    if t["id"] == summary["target_id"]
                )
                axis_value = target["composition"]
                for part in view.axis.split("."):
                    axis_value = axis_value[part]
                if not isinstance(axis_value, (int, float)) or isinstance(axis_value, bool):
                    raise ValueError("sweep axis must be numeric")
                x = axis_value
            interval = summary.get("raw_interval")
            axes.plot([x], [value], "o", color="#252525")
            if interval:
                axes.vlines(x, interval[0], interval[1], color="#252525", linewidth=1)
        if view.kind == "interval":
            axes.set_xticks(
                range(len(rows)), [s["target_id"] for _, s in rows], rotation=25, ha="right"
            )
        else:
            axes.set_xlabel(view.axis)
        axes.set_ylabel(rows[0][1]["outcome"]["key"] if rows else "Outcome unavailable")
        axes.spines[["top", "right"]].set_visible(False)
        if renderer_version == 2:
            from .report_style import style_axis

            style_axis(axes)
        buffer = io.BytesIO()
        figure.savefig(
            buffer,
            format="png",
            dpi=130,
            metadata={"Software": f"BrainlessLab reports v{renderer_version}"},
        )
        alt = html.escape(view.alt or view.kind + " plot", quote=True)
        encoded = base64.b64encode(buffer.getvalue()).decode()
        content = f'<img alt="{alt}" src="data:image/png;base64,{encoded}">'
        if renderer_version == 2:
            from PIL import Image

            with Image.open(io.BytesIO(buffer.getvalue())) as image:
                width, height = image.size
            content = (
                f'<img loading="lazy" decoding="async" width="{width}" height="{height}" '
                f'alt="{alt}" src="data:image/png;base64,{encoded}">'
            )
    caption = html.escape(" ".join(filter(None, (view.caption, view.attribution))))
    return f'<figure id="view-{view.id}">{content}<figcaption>{caption}</figcaption></figure>'


STYLE = """
body{margin:0;background:#faf9f6;color:#242424;font:17px/1.65 system-ui,sans-serif}
main{max-width:900px;margin:auto;padding:clamp(22px,5vw,65px)}h1,h2,h3{line-height:1.2}
h1{font-family:Georgia,serif;font-size:clamp(2rem,6vw,3.4rem);font-weight:400}
h2{margin-top:2em}a{color:inherit;text-decoration:underline;text-underline-offset:.18em}
img{max-width:100%;height:auto}figure{margin:1.8em 0}figcaption,.meta{font-size:.85em;color:#555}
.table-wrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.85em}
.table-wrap:focus-visible{outline:2px solid #555;outline-offset:3px}
th,td{text-align:left;padding:.6em;border-bottom:1px solid #d8d6d0;vertical-align:top}
pre{overflow-x:auto;padding:1em;background:#eeede9;font-size:.8em}code{overflow-wrap:anywhere}
details{border-top:1px solid #d8d6d0;margin-top:2em;padding-top:1em}
@media print{body{background:white}main{padding:0}details>*{display:block}}
"""


STYLE_V2 = """
*{box-sizing:border-box}html{scroll-padding-top:2rem}body{margin:0;background:#f8f8f6;color:#262626;
font:16px/1.75 -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif}
main{max-width:940px;margin:auto;padding:clamp(20px,5vw,64px)}header{margin-bottom:2rem}
h1,h2,h3{font-family:Georgia,serif;line-height:1.22;font-weight:500;letter-spacing:-.015em}
h1{font-size:clamp(2rem,5vw,3rem);max-width:24ch}h2{font-size:1.8rem;margin:2.5rem 0 1rem;
border-top:1px solid #dfdfdc;padding-top:1.2rem}h3{font-size:1.35rem;margin-top:2rem}
p{max-width:75ch}a{color:inherit;text-underline-offset:.2em}a:focus-visible,summary:focus-visible{
outline:2px solid #275d82;outline-offset:4px}
img{display:block;width:100%;height:auto;background:white}figure{margin:2rem 0;break-inside:avoid}
figcaption,.meta{font-size:.8rem;line-height:1.6;color:#5d5d5d}
figcaption{margin-top:.65rem}.report-contents{border-block:1px solid #dfdfdc;padding:1rem 0}
.report-contents ol{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.4rem 1.5rem;
padding-left:1.3rem;font-size:.85rem}.report-contents strong{font-size:.85rem;font-weight:600}
.table-wrap{overflow-x:auto;max-width:100%;border:1px solid #dfdfdc;margin:1.5rem 0}
.table-wrap:focus-visible{outline:2px solid #275d82;outline-offset:3px}
table{border-collapse:collapse;width:100%;font-size:.8rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.65rem .8rem;border-bottom:1px solid #dfdfdc;vertical-align:top}
th{background:#efefec;font-size:.75rem}pre{overflow-x:auto;padding:1rem;background:#efefec;
font-size:.8rem}code{overflow-wrap:anywhere}details{border-top:1px solid #dfdfdc;
margin-top:2rem;padding-top:1rem}summary{cursor:pointer;font-weight:600}
@media(max-width:40rem){.report-contents ol{grid-template-columns:1fr}h2{font-size:1.6rem}}
@media print{body{background:white}main{padding:0}.report-contents{display:none}
.table-wrap{overflow:visible}details>*{display:block}}
"""


def render_article(
    draft: Path,
    spec: ReportSpec,
    records: tuple[RecordView, ...],
    *,
    renderer_version: int = RENDERER_VERSION,
) -> dict:
    from markdown_it import MarkdownIt

    if type(renderer_version) is not int or renderer_version not in (1, 2):
        raise ValueError("unsupported renderer version")
    parser = MarkdownIt("js-default").enable("table")
    prose = (draft / "report.md").read_text()
    # Process view placeholders separately; author HTML remains disabled.
    parts = re.split(r"(\{\{view:[^}]+\}\})", prose)
    rendered = []
    for part in parts:
        match = re.fullmatch(r"\{\{view:([^}]+)\}\}", part)
        if match:
            rendered.append(
                _view(
                    draft,
                    next(v for v in spec.views if v.id == match[1]),
                    records,
                    renderer_version,
                )
            )
        else:
            tokens = parser.parse(part)
            for token in tokens:
                for child in token.children or []:
                    if child.type == "image":
                        raise ValueError("use a declared custom view for images")
                    if child.type == "link_open":
                        href = str(child.attrGet("href") or "")
                        if not (href.startswith(("https://", "http://", "#"))):
                            raise ValueError("links must be web references or local anchors")
            rendered.append(parser.renderer.render(tokens, parser.options, {}))
    inventory = _table(
        ("Run", "Execution", "Format", "Manifest SHA-256"),
        [
            (r.id, r.status, r.manifest["format_version"], _sha(r.root / "record.toml"))
            for r in records
        ],
    )
    body = (
        "".join(rendered)
        + "<details data-pagefind-ignore><summary>Runs and selection</summary><p>"
        + html.escape(spec.selection)
        + "</p>"
        + inventory
        + "</details>"
    )
    comparisons = _reproductions(draft, spec, records)
    if comparisons:
        body += "<details data-pagefind-ignore><summary>Reproduction comparisons</summary>"
        body += (
            "<p>Comparison scope: trial outcomes and summaries. Each replay is a linked check.</p>"
        )
        body += (
            _table(
                ("Original", "Replay", "Absolute tolerance", "Relative tolerance", "Matches"),
                [
                    (
                        r["original"]["id"],
                        r["replay"]["id"],
                        r["policy"]["atol"],
                        r["policy"]["rtol"],
                        r["matches"],
                    )
                    for r in comparisons
                ],
            )
            + "</details>"
        )
    tasks = sorted({s["task"] for r in records for s in r.summary.get("summaries", ())})
    models = sorted(
        {
            t["composition"]["node"]["kind"]
            for r in records
            for t in r.resolved.get("request", {}).get("targets", ())
        }
    )
    if renderer_version == 2:
        section = 0

        def heading(match):
            nonlocal section
            section += 1
            return f'<h2 id="report-section-{section}">{match[1]}</h2>'

        body = re.sub(r"<h2>(.*?)</h2>", heading, body)
    return dict(
        format="brainlesslab-article",
        format_version=1,
        renderer_version=renderer_version,
        id=spec.id,
        title=spec.title,
        description=spec.description,
        authors=spec.authors,
        tags=spec.tags,
        tasks=tasks,
        models=models,
        operations=sorted({r.manifest["kind"] for r in records}),
        analysis_count=len({v.analysis for v in spec.views if v.analysis}),
        body_html=body,
    )


def _standalone(article: dict) -> bytes:
    from jinja2 import Environment

    if article["renderer_version"] == 2:
        sections = re.findall(r'<h2 id="([^"]+)">(.*?)</h2>', article["body_html"])
        navigation = "".join(
            f'<li><a href="#{identity}">{title}</a></li>' for identity, title in sections
        )
        template = Environment(autoescape=True).from_string(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            "<title>{{ title }} — BrainlessLab</title><style>{{ style|safe }}</style></head>"
            '<body><main><header><p class="meta">BrainlessLab experiment report</p>'
            '<h1>{{ title }}</h1><p>{{ description }}</p><p class="meta">{{ authors }}</p>'
            '</header>{% if navigation %}<nav class="report-contents" aria-label="Report sections">'
            "<strong>In this report</strong><ol>{{ navigation|safe }}</ol></nav>{% endif %}"
            "{{ body|safe }}</main></body></html>"
        )
        return template.render(
            title=article["title"],
            description=article["description"],
            authors=", ".join(article["authors"]),
            style=STYLE_V2,
            navigation=navigation,
            body=article["body_html"],
        ).encode()
    template = Environment(autoescape=True).from_string(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>{{ title }} — BrainlessLab</title><style>{{ style|safe }}</style>"
        '<main><header><p class="meta">BrainlessLab experiment report</p>'
        '<h1>{{ title }}</h1><p>{{ description }}</p><p class="meta">{{ authors }}</p>'
        "</header>{{ body|safe }}</main></html>"
    )
    return template.render(
        title=article["title"],
        description=article["description"],
        authors=", ".join(article["authors"]),
        style=STYLE,
        body=article["body_html"],
    ).encode()


def _zip(path: Path, payload: dict[str, bytes]) -> None:
    inventory = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(payload.items())}
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in sorted((payload | {"inventory.json": _json_bytes(inventory)}).items()):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data)


def _core(
    draft: Path, spec: ReportSpec, records: tuple[RecordView, ...], article: dict
) -> tuple[dict[str, bytes], dict, dict[str, bytes]]:
    workspace = _workspace(draft)
    payload = {
        "report/report.toml": (draft / "report.toml").read_bytes(),
        "report/report.md": (draft / "report.md").read_bytes(),
        "report/article.json": _json_bytes(article),
        "workspace/workspace.toml": (workspace / "workspace.toml").read_bytes(),
        "workspace/README.md": (workspace / "README.md").read_bytes(),
        "renderer/reports.py": Path(__file__).read_bytes(),
    }
    from importlib.resources import files

    from .records import _source_bundle

    package_root = Path(__file__).resolve().parents[3]
    for name in ("pyproject.toml", "uv.lock"):
        local = package_root / name
        payload[f"renderer/{name}"] = (
            local.read_bytes()
            if local.is_file()
            else files("brainlesslab").joinpath("_resources", name).read_bytes()
        )
    payload["renderer/environment.json"] = _json_bytes(_report_environment())
    with tempfile.TemporaryDirectory(prefix="report-renderer-") as temporary:
        renderer = Path(temporary)
        _source_bundle(renderer)
        for path in renderer.iterdir():
            payload["renderer/" + path.name] = path.read_bytes()
    for name in (*spec.notes, *spec.reproductions):
        payload["workspace/" + name] = _path(workspace, name).read_bytes()
    retained_originals = all(
        all(e.get("retained", True) for e in a["receipt"]["inputs"]) for a in _analyses(draft, spec)
    )
    rerun_available = True
    receipts = []
    for record in records:
        prefix = f"runs/{record.id}/"
        included, omitted = {}, {}
        for name in record.manifest["artifacts"]:
            path = _path(record.root, name)
            keep = name in (
                "request.toml",
                "submitted-plan.toml",
                "resolved.toml",
                "calibration.json",
                "summary/summary.json",
                "attempt.toml",
                "seeds.csv",
                "execution.json",
                "inputs.json",
                "REPRODUCE.md",
                "reproduce.py",
            ) or name.startswith(("environment/", "inputs/"))
            (included if keep else omitted)[name] = record.manifest["artifact_sha256"][name]
            if keep:
                payload[prefix + name] = path.read_bytes()
        payload[prefix + "original-record.toml"] = (record.root / "record.toml").read_bytes()
        if not replication_material_present(record.manifest, set(included)):
            rerun_available = False
        receipt = dict(
            format="brainlesslab-published-run",
            format_version=1,
            id=record.id,
            original_format=record.manifest["format_version"],
            original_manifest_sha256=_sha(record.root / "record.toml"),
            status=record.status,
            included=included,
            omitted=omitted,
            summary_source="summary/summary.json",
            source_capture=(
                "before_resolution"
                if record.manifest["format_version"] == 3
                else "after_execution; identity of loaded code not attested"
            ),
            retention_reason=(
                "Core retains replication settings and summaries; "
                "bulk run data is a separate supplement."
            ),
            regeneration=(
                "Use the captured source, submitted/request plan, execution settings "
                "and calibration inputs. See REPRODUCE.md."
            ),
            limitations=(
                "Omitted bytes are not verified by this projection; "
                "trial-level audit requires a run-data supplement."
            ),
        )
        # Retain compact identities and exclusion reasons even when full trial values are omitted.
        trials = record.root / "trials.csv"
        if trials.is_file():
            with trials.open() as stream:
                unit_rows = []
                for index, row in enumerate(csv.DictReader(stream)):
                    if index >= 1_000_000:
                        raise ValueError("trial identity ledger exceeds limit")
                    unit_rows.append(
                        {
                            k: row.get(k, "")
                            for k in ("target_id", "block_id", "trial_id", "status", "error")
                        }
                    )
            payload[prefix + "units.json"] = _json_bytes(unit_rows)
        payload[prefix + "receipt.json"] = _json_bytes(receipt)
        receipts.append(receipt)
    for view in spec.views:
        if view.asset:
            payload["report/" + view.asset] = _path(draft, view.asset).read_bytes()
    analysis_inputs = {}
    for analysis in _analyses(draft, spec):
        payload["workspace/" + analysis["path"]] = _path(workspace, analysis["path"]).read_bytes()
        for category in ("source", "inputs", "outputs"):
            for entry in analysis["receipt"][category]:
                if entry.get("retained", True):
                    destination = analysis_inputs if category == "inputs" else payload
                    destination["workspace/" + entry["path"]] = _path(
                        workspace, entry["path"]
                    ).read_bytes()
    if analysis_inputs:
        payload["analysis-inputs.json"] = _json_bytes(
            {name: hashlib.sha256(data).hexdigest() for name, data in analysis_inputs.items()}
        )
    payload["REPRODUCE.md"] = (
        b"# Reproduction\n\nThese archives preserve declared inputs; "
        b"they do not prove a rerun has succeeded.\n\n"
        b"For each runs/ID, verify inventory.json, inspect receipt.json and original-record.toml. "
        b"Extract environment/package-source.zip into a new directory. "
        b"Install its locked dependencies with "
        b"`uv sync --locked`. Use the recorded Python version and backend. "
        b"For v3 runs execute `uv run python PATH_TO_RUN/reproduce.py --root NEW_RECORD_DIRECTORY` "
        b"from the extracted project; the helper retains every ExecutionSpec option and input. "
        b"For v2 runs use `uv run brainlesslab run PATH_TO_REQUEST --root new-records` "
        b"with the recorded execution flags and calibration inputs. "
        b"request.toml is canonical; submitted-plan.toml retains original bytes where available. "
        b"Review environment/environment.json and any preflight receipt for exact settings.\n\n"
        b"A new run is a reproduction attempt, not an additional independent sample. "
        b"Declare tolerances and retain a comparison receipt before describing it as verified. "
        b"Cross-backend bit-exactness is not promised.\n\n"
        b"Analysis receipts list retained input hashes or regeneration procedures. "
        b"Omitted original arrays cannot be checked by regenerating new arrays. "
        b"Custom analysis commands run manually in a separate trusted environment.\n"
    )
    capabilities = dict(
        report_readable=True,
        replication_material_present=rerun_available,
        original_analysis_inputs_retained=retained_originals,
        simulation_rerun_specified=rerun_available,
        reanalysis_verified=False,
        rerun_verified=_rerun_verified(spec, _reproductions(draft, spec, records)),
    )
    return payload, capabilities, analysis_inputs


def replication_material_present(manifest: Mapping, retained: set[str]) -> bool:
    required = {
        "request.toml",
        "resolved.toml",
        "seeds.csv",
        "environment/source.json",
        "environment/package-source.zip",
        "environment/uv.lock",
        "environment/environment.json",
    }
    if manifest["format_version"] == 3:
        required |= {
            "submitted-plan.toml",
            "execution.json",
            "inputs.json",
            "reproduce.py",
            "environment/runtime.json",
        }
        required |= {
            name for name in manifest.get("captured_sha256", {}) if name.startswith("inputs/")
        }
    if "calibration.json" in manifest["artifacts"]:
        required.add("calibration.json")
    return required.issubset(retained)


def _report_environment() -> dict:
    import importlib.metadata
    import platform

    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        renderer_version=RENDERER_VERSION,
        dependencies={
            name: importlib.metadata.version(name)
            for name in ("matplotlib", "markdown-it-py", "jinja2")
        },
    )


def build_report(draft: str | Path) -> Path:
    root = Path(draft)
    spec = read_report(root)
    records = _validate(root, spec)
    article = render_article(root, spec, records)
    with tempfile.TemporaryDirectory(prefix="report-", dir=root) as temporary:
        build = Path(temporary)
        (build / "index.html").write_bytes(_standalone(article))
        (build / "article.json").write_bytes(_json_bytes(article))
        payload, capabilities, analysis_inputs = _core(root, spec, records, article)
        _zip(build / "core.zip", payload)
        if analysis_inputs:
            _zip(build / "analysis-data.zip", analysis_inputs)
        for identity in spec.supplements:
            record = next(r for r in records if r.id == identity)
            original = {
                name: _path(record.root, name).read_bytes() for name in record.manifest["artifacts"]
            }
            original["record.toml"] = (record.root / "record.toml").read_bytes()
            for marker in ("DONE", "FAILED"):
                if (record.root / marker).is_file():
                    original[marker] = (record.root / marker).read_bytes()
            _zip(
                build / f"run-data-{identity}.zip", {"record/" + k: v for k, v in original.items()}
            )
        release = dict(
            format="brainlesslab-publication",
            format_version=1,
            renderer_version=RENDERER_VERSION,
            id=spec.id,
            revision=0,
            workspace=_workspace(root).name,
            capabilities=capabilities,
            selection=spec.selection,
            artefacts={
                p.name: {"sha256": _sha(p), "bytes": p.stat().st_size}
                for p in sorted(build.iterdir())
            },
        )
        (build / "release.json").write_bytes(_json_bytes(release))
        destination = root / "build"
        if destination.is_symlink():
            raise ValueError("build directory cannot be a symlink")
        if destination.exists():
            # Only the generated directory is replaced.
            if not (destination / "release.json").is_file():
                raise ValueError("refusing to replace an unrecognised build directory")
            shutil.rmtree(destination)
        os.replace(build, destination)
    return destination


def check_report(draft: str | Path) -> dict:
    root = Path(draft)
    try:
        spec = read_report(root)
        records = _validate(root, spec)
        render_article(root, spec, records)
        return dict(
            format="brainlesslab-report-check",
            format_version=1,
            valid=True,
            id=spec.id,
            runs=len(records),
            issues=[],
            scientific_acceptance="not_assessed",
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        return dict(
            format="brainlesslab-report-check", format_version=1, valid=False, issues=[str(error)]
        )


def export_report(draft: str | Path, destination: str | Path, *, revision: int) -> Path:
    if not isinstance(revision, int) or revision < 1:
        raise ValueError("publication revision must be a positive integer")
    target = Path(destination)
    if target.exists() or target.is_symlink():
        raise FileExistsError("published revisions cannot be overwritten")
    source = build_report(draft)
    with tempfile.TemporaryDirectory(prefix="publication-") as temporary:
        staging = Path(temporary)
        for path in source.iterdir():
            shutil.copyfile(path, staging / path.name)
        authoring = staging / "authoring"
        authoring.mkdir()
        for name in ("report.toml", "report.md"):
            shutil.copyfile(Path(draft) / name, authoring / name)
        release = _load(staging / "release.json")
        release["revision"] = revision
        release["artefacts"] = {
            p.relative_to(staging).as_posix(): {"sha256": _sha(p), "bytes": p.stat().st_size}
            for p in sorted(staging.rglob("*"))
            if p.is_file() and p.name != "release.json"
        }
        (staging / "release.json").write_bytes(_json_bytes(release))
        sizes = {
            p.relative_to(staging).as_posix(): p.stat().st_size
            for p in staging.rglob("*")
            if p.is_file()
        }
        if sum(sizes.values()) > PUBLICATION_LIMIT:
            breakdown = json.dumps(sizes, sort_keys=True)
            raise ValueError(
                f"report revision exceeds 25 MiB; total={sum(sizes.values())}; files={breakdown}"
            )
        check_publication(staging)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary_target = Path(tempfile.mkdtemp(prefix=".publication-", dir=target.parent))
        try:
            shutil.copytree(staging, temporary_target, dirs_exist_ok=True)
            os.rename(temporary_target, target)
        finally:
            if temporary_target.exists():
                shutil.rmtree(temporary_target)
    return target


def check_publication(root: str | Path) -> dict:
    directory = Path(root)
    release = _load(_path(directory, "release.json"))
    _strict(
        release,
        {
            "format",
            "format_version",
            "renderer_version",
            "id",
            "revision",
            "workspace",
            "capabilities",
            "selection",
            "artefacts",
        },
        {
            "format",
            "format_version",
            "renderer_version",
            "id",
            "revision",
            "workspace",
            "capabilities",
            "selection",
            "artefacts",
        },
    )
    capability_fields = {
        "report_readable",
        "replication_material_present",
        "original_analysis_inputs_retained",
        "simulation_rerun_specified",
        "reanalysis_verified",
        "rerun_verified",
    }
    if (
        not isinstance(release["capabilities"], dict)
        or set(release["capabilities"]) != capability_fields
        or any(type(v) is not bool for v in release["capabilities"].values())
    ):
        raise ValueError("publication capabilities must use the declared boolean fields")
    if (
        release.get("format") != "brainlesslab-publication"
        or release.get("format_version") != 1
        or type(release.get("renderer_version")) is not int
        or release.get("renderer_version") not in (1, 2)
    ):
        raise ValueError("unsupported publication or renderer version")
    _id(release["id"])
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if any(p.is_symlink() for p in directory.rglob("*")) or actual != set(release["artefacts"]) | {
        "release.json"
    }:
        raise ValueError("publication inventory mismatch")
    if sum(p.stat().st_size for p in directory.rglob("*") if p.is_file()) > PUBLICATION_LIMIT:
        raise ValueError("publication exceeds 25 MiB")
    for name, item in release["artefacts"].items():
        path = _path(directory, name)
        if _sha(path) != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"publication artefact changed: {name}")
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                entries = archive.infolist()
                if len(entries) > 10000 or sum(e.file_size for e in entries) > 256 * 1024 * 1024:
                    raise ValueError("archive exceeds inspection limits")
                if len({e.filename for e in entries}) != len(entries):
                    raise ValueError("duplicate archive paths")
                for entry in entries:
                    _path(directory, entry.filename)
                    if entry.is_dir() or (entry.external_attr >> 16) & 0o170000 == 0o120000:
                        raise ValueError("archive directories or symlinks are unsupported")
                inventory = json.loads(archive.read("inventory.json"))
                if set(inventory) != {e.filename for e in entries} - {"inventory.json"}:
                    raise ValueError("archive inventory mismatch")
                for member, digest in inventory.items():
                    if hashlib.sha256(archive.read(member)).hexdigest() != digest:
                        raise ValueError("archive payload changed")
    from .publications import verify_article

    verify_article(directory, release)
    return dict(
        format="brainlesslab-publication-check",
        format_version=1,
        valid=True,
        id=release["id"],
        revision=release["revision"],
    )
