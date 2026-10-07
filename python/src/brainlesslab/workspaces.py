"""Small, portable research indexes; bookkeeping never executes a simulation."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import tomli_w

FORMAT = "brainlesslab-workspace"
FORMAT_VERSION = 1
_DIRECTORIES = ("plans", "records", "analyses", "notes", "reports")
_KINDS = frozenset(("plan", "record", "analysis", "note", "report"))
_RELATIONS = ("followup_of", "uses_calibration", "reproduces")
_ID = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}\Z")
_REFERENCE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,255}\Z")
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_MAX_INDEX_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class WorkspaceReference:
    id: str
    kind: str
    path: str
    sha256: str | None = None
    followup_of: str | None = None
    uses_calibration: str | None = None
    reproduces: str | None = None


@dataclass(frozen=True)
class Workspace:
    id: str
    title: str
    question: str = ""
    authors: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    references: tuple[WorkspaceReference, ...] = ()
    records_directory: str = "records"


def _identity(value: object, description: str) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError(f"{description} must be a portable lower-case ID (maximum 128 characters)")
    return value


def _text(value: object, description: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{description} must be text")
    return value


def _reference_identity(value: object) -> str:
    if not isinstance(value, str) or not _REFERENCE_ID.fullmatch(value):
        raise ValueError("reference ID must be a portable identifier (maximum 256 characters)")
    return value


def _strings(value: object, description: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError(f"{description} must be an array of text")
    return tuple(value)


def _relative(name: object) -> PurePosixPath:
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("workspace paths must be portable relative paths")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in name.split("/")):
        raise ValueError("workspace path must not escape its directory")
    return path


def _root(root: str | Path) -> Path:
    path = Path(root)
    if path.is_symlink() or not path.is_dir():
        raise ValueError("workspace must be a real directory")
    return path


def workspace_path(root: str | Path, name: str) -> Path:
    """Resolve an indexed path without following symlinks or escaping the workspace."""
    base = _root(root)
    path = base
    for part in _relative(name).parts:
        path /= part
        if path.is_symlink():
            raise ValueError(f"workspace paths cannot contain symlinks: {name}")
    if not path.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"workspace path escapes its directory: {name}")
    return path


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _document(workspace: Workspace) -> dict:
    references = []
    for ref in workspace.references:
        entry = {"id": ref.id, "kind": ref.kind, "path": ref.path}
        for key in ("sha256", *_RELATIONS):
            value = getattr(ref, key)
            if value is not None:
                entry[key] = value
        references.append(entry)
    return {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "id": workspace.id,
        "title": workspace.title,
        "question": workspace.question,
        "authors": list(workspace.authors),
        "tags": list(workspace.tags),
        "records_directory": workspace.records_directory,
        "references": references,
    }


def _write(root: Path, workspace: Workspace) -> None:
    destination = workspace_path(root, "workspace.toml")
    contents = tomli_w.dumps(_document(workspace))
    if len(contents.encode("utf-8")) > _MAX_INDEX_BYTES:
        raise ValueError("workspace index exceeds 2 MiB; split oversized indexes")
    descriptor, name = tempfile.mkstemp(prefix=".workspace-", suffix=".toml", dir=root)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(contents)
            stream.flush()
            os.fsync(stream.fileno())
        # Check again before replacing an existing index.
        workspace_path(root, "workspace.toml")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def init_workspace(root: str | Path, id: str, title: str | None = None) -> Path:
    """Create an empty workspace at root, refusing to overwrite existing material."""
    id = _identity(id, "workspace ID")
    title = id if title is None else _text(title, "workspace title")
    path = Path(root)
    if path.is_symlink():
        raise ValueError("workspace must not be a symlink")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError("workspace destination must be absent or an empty directory")
    path.mkdir(parents=True, exist_ok=True)
    for name in _DIRECTORIES:
        (path / name).mkdir()
    (path / "README.md").write_text(
        f"# {title}\n\n## Question\n\nDescribe the scientific question.\n\n"
        "## Interpretation\n\nRecord what the current evidence supports and its limits.\n\n"
        "## Next action\n\nRecord the next independent action.\n",
        encoding="utf-8",
    )
    (path / ".gitignore").write_text("/records/\n/reports/*/build/\n", encoding="utf-8")
    _write(path, Workspace(id=id, title=title))
    return path


def read_workspace(root: str | Path) -> Workspace:
    """Read a strictly versioned index into owned immutable values."""
    path = workspace_path(root, "workspace.toml")
    if path.stat().st_size > _MAX_INDEX_BYTES:
        raise ValueError("workspace index exceeds 2 MiB; split oversized indexes")
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    allowed = {
        "format",
        "format_version",
        "id",
        "title",
        "question",
        "authors",
        "tags",
        "references",
        "records_directory",
    }
    if data.keys() - allowed:
        raise ValueError(f"unknown workspace fields: {', '.join(sorted(data.keys() - allowed))}")
    if (
        data.get("format") != FORMAT
        or type(data.get("format_version")) is not int
        or data.get("format_version") != FORMAT_VERSION
    ):
        raise ValueError("unsupported workspace format; expected brainlesslab-workspace version 1")
    refs = data.get("references", [])
    if not isinstance(refs, list):
        raise ValueError("workspace references must be an array of tables")
    references = []
    identities = set()
    paths = set()
    for entry in refs:
        if not isinstance(entry, dict) or entry.keys() - {
            "id",
            "kind",
            "path",
            "sha256",
            *_RELATIONS,
        }:
            raise ValueError("workspace reference has unsupported fields")
        identity = _reference_identity(entry.get("id"))
        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in _KINDS:
            raise ValueError(f"unsupported workspace reference kind: {kind}")
        relative = _relative(entry.get("path")).as_posix()
        if identity in identities or relative in paths:
            raise ValueError("workspace reference IDs and paths must be unique")
        identities.add(identity)
        paths.add(relative)
        checksum = entry.get("sha256")
        if checksum is not None and (
            not isinstance(checksum, str) or not _HASH.fullmatch(checksum)
        ):
            raise ValueError("workspace reference checksum must be SHA-256 hexadecimal")
        if kind == "record" and checksum is None:
            raise ValueError("record references require their original manifest SHA-256")
        relations = {}
        for name in _RELATIONS:
            if entry.get(name) is not None:
                relations[name] = _reference_identity(entry[name])
        references.append(WorkspaceReference(identity, kind, relative, checksum, **relations))
    records_directory = _relative(data.get("records_directory", "records")).as_posix()
    for ref in references:
        if ref.kind == "record" and (
            ref.path == records_directory
            or not PurePosixPath(ref.path).is_relative_to(records_directory)
        ):
            raise ValueError("record references must be inside the declared records directory")
    return Workspace(
        id=_identity(data.get("id"), "workspace ID"),
        title=_text(data.get("title"), "workspace title"),
        question=_text(data.get("question", ""), "workspace question"),
        authors=_strings(data.get("authors", []), "workspace authors"),
        tags=_strings(data.get("tags", []), "workspace tags"),
        references=tuple(references),
        records_directory=records_directory,
    )


def attach_record(root: str | Path, record: str | Path) -> WorkspaceReference:
    """Attach a verified local record without copying outcomes or changing lifecycle."""
    from dataclasses import replace

    from .records import inspect_record

    base = _root(root)
    workspace = read_workspace(base)
    requested = Path(record)
    if not requested.is_absolute():
        # CLI paths may be cwd-relative; index-style paths are workspace-relative.
        requested = requested if requested.exists() else base / requested
    try:
        relative = requested.absolute().relative_to(base.absolute()).as_posix()
    except ValueError as error:
        raise ValueError(
            "record must be inside the workspace's declared records directory"
        ) from error
    directory = workspace_path(base, relative)
    records_directory = workspace_path(base, workspace.records_directory)
    if directory == records_directory or not directory.is_relative_to(records_directory):
        raise ValueError("record must be inside the workspace's declared records directory")
    inspected = inspect_record(directory)
    if (directory / ".RESERVED").exists():
        raise ValueError("attempt is not finalised; keep it visible in status before attaching")
    if not inspected["checksums_valid"]:
        raise ValueError(
            "record has invalid checksums; preserve and investigate it before attachment"
        )
    identity = _reference_identity(inspected["manifest"].get("id"))
    checksum = _sha(workspace_path(base, f"{relative}/record.toml"))
    reference = WorkspaceReference(identity, "record", relative, checksum)
    for existing in workspace.references:
        if existing.id == identity or existing.path == relative:
            if (
                existing.id == identity
                and existing.kind == "record"
                and existing.sha256 == checksum
            ):
                if existing.path == relative:
                    return existing
            raise ValueError(f"conflicting workspace identity or provenance: {identity}")
    _write(base, replace(workspace, references=(*workspace.references, reference)))
    return reference


def _reference_state(root: Path, reference: WorkspaceReference, *, verify: bool) -> dict:
    state = {
        "id": reference.id,
        "kind": reference.kind,
        "path": reference.path,
        "status": "present",
        "valid": True,
    }
    try:
        path = workspace_path(root, reference.path)
        if not path.exists():
            raise ValueError("referenced path is missing")
        hashed = (
            workspace_path(root, f"{reference.path}/record.toml")
            if reference.kind == "record"
            else path
        )
        if reference.sha256 is not None:
            if not hashed.is_file() or _sha(hashed) != reference.sha256:
                raise ValueError("referenced manifest or file hash changed")
        if reference.kind == "record":
            if verify:
                from .records import inspect_record

                inspected = inspect_record(path)
                state["status"] = inspected["status"]
                if inspected["manifest"].get("id") != reference.id:
                    raise ValueError("record manifest identity does not match its reference")
                if not inspected["checksums_valid"]:
                    raise ValueError("record artifact checksums or inventory are invalid")
            else:
                # Status remains inexpensive: deep artifact verification belongs to check.
                if workspace_path(root, f"{reference.path}/FAILED").is_file():
                    state["status"] = "failed"
                elif workspace_path(root, f"{reference.path}/DONE").is_file():
                    state["status"] = "complete"
                else:
                    state["status"] = "incomplete"
        elif reference.kind == "plan" and verify:
            from .plans import read_plan, resolve

            resolve(read_plan(path))
    except (OSError, ValueError, TypeError, KeyError) as error:
        state["valid"] = False
        state["issue"] = str(error)
    return state


def _unattached(root: Path, workspace: Workspace) -> list[dict]:
    attached = {ref.path for ref in workspace.references if ref.kind == "record"}
    directory = workspace_path(root, workspace.records_directory)
    if not directory.is_dir():
        return []
    attempts = []
    for child in sorted(directory.iterdir(), key=lambda path: path.name):
        relative = f"{workspace.records_directory}/{child.name}"
        if relative in attached or (not child.is_symlink() and not child.is_dir()):
            continue
        state = (
            "unresolved"
            if child.is_symlink()
            else "failed"
            if (child / "FAILED").is_file()
            else "incomplete"
        )
        if (
            not child.is_symlink()
            and (child / "DONE").is_file()
            and not (child / "FAILED").exists()
        ):
            state = "complete"
        attempts.append({"path": relative, "status": state, "attached": False})
    return attempts


def check_workspace(root: str | Path) -> dict:
    """Verify references and all authored plan files without running submitted code."""
    base = _root(root)
    workspace = read_workspace(base)
    issues = []
    identities = {ref.id for ref in workspace.references}
    for ref in workspace.references:
        state = _reference_state(base, ref, verify=True)
        if not state["valid"]:
            issues.append({"path": ref.path, "issue": state["issue"]})
        for name in _RELATIONS:
            relation = getattr(ref, name)
            if relation is not None and relation not in identities:
                issues.append({"path": ref.path, "issue": f"unresolved {name}: {relation}"})
    from .plans import read_plan, resolve

    plans = workspace_path(base, "plans")
    if plans.is_dir():
        for path in sorted(plans.rglob("*.toml")):
            relative = path.relative_to(base).as_posix()
            try:
                resolve(read_plan(workspace_path(base, relative)))
            except (OSError, ValueError, TypeError, KeyError) as error:
                issues.append({"path": relative, "issue": f"invalid plan: {error}"})
    return {
        "format": "brainlesslab-workspace-check",
        "format_version": 1,
        "id": workspace.id,
        "valid": not issues,
        "issues": issues,
        "unattached_count": len(_unattached(base, workspace)),
    }


def _readme_summary(root: Path) -> dict:
    path = workspace_path(root, "README.md")
    if not path.is_file():
        return {"path": "README.md", "synopsis": "", "truncated": False, "sections": {}}
    with path.open("rb") as stream:
        contents = stream.read(4097)
    synopsis = contents[:4096].decode("utf-8", errors="replace")
    sections = {}
    current = None
    for line in synopsis.splitlines():
        if line.startswith("## "):
            current = line[3:].strip().lower()
            if current in ("question", "interpretation", "next action"):
                sections[current] = []
        elif current in sections:
            sections[current].append(line)
    return {
        "path": "README.md",
        "synopsis": synopsis,
        "truncated": len(contents) > 4096,
        "sections": {key: "\n".join(value).strip()[:1024] for key, value in sections.items()},
    }


def workspace_status(root: str | Path, limit: int = 20) -> dict:
    """Return a bounded status view; checksum validation is an explicit check command."""
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
        raise ValueError("workspace status limit must be between 1 and 100")
    base = _root(root)
    workspace = read_workspace(base)
    states = [_reference_state(base, ref, verify=False) for ref in workspace.references]
    identities = {ref.id for ref in workspace.references}
    unresolved = [state for state in states if not state["valid"]]
    for ref in workspace.references:
        for name in _RELATIONS:
            relation = getattr(ref, name)
            if relation is not None and relation not in identities:
                unresolved.append(
                    {"id": ref.id, "path": ref.path, "issue": f"unresolved {name}: {relation}"}
                )
    attempts = _unattached(base, workspace)
    # Index append order is the recent-work order, independent of filesystem mtimes.
    recent = list(reversed(states))[:limit]
    readme = _readme_summary(base)
    question = workspace.question or readme["sections"].get("question", "")
    return {
        "format": "brainlesslab-workspace-status",
        "format_version": 1,
        "id": workspace.id,
        "title": workspace.title,
        "question": question[:1024],
        "question_truncated": len(question) > 1024,
        "interpretation": readme["sections"].get("interpretation", ""),
        "next_action": readme["sections"].get("next action", ""),
        "readme": readme,
        "verification": "manifest hashes only; use workspace check",
        "counts": {
            kind: sum(ref.kind == kind for ref in workspace.references) for kind in sorted(_KINDS)
        },
        "recent": recent,
        "recent_truncated": len(states) > limit,
        "unresolved": unresolved[:limit],
        "unresolved_count": len(unresolved),
        "unresolved_truncated": len(unresolved) > limit,
        "unattached": attempts[:limit],
        "unattached_count": len(attempts),
        "unattached_truncated": len(attempts) > limit,
    }


def format_workspace_status(status: dict) -> str:
    """Render the bounded JSON status in plain terminal text."""
    lines = [
        f"{status['id']}: {status['title']}",
        f"Question: {status['question'] or '(see README.md)'}",
        f"Interpretation: {status['interpretation'] or '(see README.md)'}",
        f"Next action: {status['next_action'] or '(see README.md)'}",
        f"Authored interpretation and next action: {status['readme']['path']}",
        "Counts: " + ", ".join(f"{kind}={count}" for kind, count in status["counts"].items()),
        f"Unresolved references: {status['unresolved_count']}",
        f"Unattached attempts: {status['unattached_count']}",
    ]
    for state in status["recent"]:
        lines.append(
            f"  {state['kind']} {state['id']}: {state['status']} ({state['path']})"
            + (f" — {state['issue']}" if not state["valid"] else "")
        )
    if status["recent_truncated"]:
        lines.append("Recent work truncated; consult workspace.toml for all references.")
    lines.append(f"Verification: {status['verification']}")
    return "\n".join(lines)
