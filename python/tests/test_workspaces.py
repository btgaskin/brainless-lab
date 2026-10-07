import hashlib
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
import tomli_w
from brainlesslab.workspaces import (
    attach_record,
    check_workspace,
    format_workspace_status,
    init_workspace,
    read_workspace,
    workspace_status,
)


def record_fixture(workspace, identity="attempt-1", status="complete"):
    path = workspace / "records" / identity
    path.mkdir()
    payload = b"original outcome\n"
    (path / "summary.json").write_bytes(payload)
    manifest = {
        "format": "brainlesslab-record",
        "format_version": 2,
        "id": identity,
        "artifacts": ["summary.json"],
        "artifact_sha256": {"summary.json": hashlib.sha256(payload).hexdigest()},
    }
    (path / "record.toml").write_text(tomli_w.dumps(manifest))
    if status == "complete":
        (path / "DONE").write_text("complete\n")
    elif status == "failed":
        (path / "FAILED").write_text("failed\n")
    return path


def set_references(workspace, references, **options):
    import tomllib

    index = workspace / "workspace.toml"
    data = tomllib.loads(index.read_text())
    data["references"] = references
    data.update(options)
    index.write_text(tomli_w.dumps(data))


def test_init_owns_values_and_preserves_existing_material(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study", "Cue study")
    value = read_workspace(workspace)
    assert value.id == "cue-study"
    assert value.title == "Cue study"
    assert value.references == ()
    with pytest.raises(FrozenInstanceError):
        value.title = "changed"
    with pytest.raises(FileExistsError):
        init_workspace(workspace, "replacement")
    assert {p.name for p in workspace.iterdir()} == {
        "workspace.toml",
        ".gitignore",
        "README.md",
        "records",
        "plans",
        "analyses",
        "notes",
        "reports",
    }
    assert check_workspace(workspace)["valid"]


def test_status_includes_bounded_authored_interpretation_and_next_action(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    (workspace / "README.md").write_text(
        "# Cue\n\n## Question\n\nDoes the cue persist?\n\n"
        "## Interpretation\n\nExploratory evidence only.\n\n"
        "## Next action\n\nAdd independent trials.\n"
    )
    status = workspace_status(workspace)
    assert status["question"] == "Does the cue persist?"
    assert status["interpretation"] == "Exploratory evidence only."
    assert status["next_action"] == "Add independent trials."
    assert "Add independent trials." in format_workspace_status(status)


@pytest.mark.parametrize("status", ["complete", "failed", "incomplete"])
def test_attach_is_idempotent_and_preserves_attempt_status(tmp_path, status):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    record = record_fixture(workspace, status=status)
    before = {p.name: p.read_bytes() for p in record.iterdir()}
    reference = attach_record(workspace, record)
    index = (workspace / "workspace.toml").read_bytes()
    assert attach_record(workspace, "records/attempt-1") == reference
    assert (workspace / "workspace.toml").read_bytes() == index
    assert {p.name: p.read_bytes() for p in record.iterdir()} == before
    assert workspace_status(workspace)["recent"][0]["status"] == status
    assert check_workspace(workspace)["valid"]


def test_record_checksum_and_identity_conflicts_remain_visible(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    record = record_fixture(workspace)
    attach_record(workspace, record)
    (record / "summary.json").write_text("changed result")
    assert not check_workspace(workspace)["valid"]
    with pytest.raises(ValueError, match="invalid checksums"):
        attach_record(workspace, record)
    assert workspace_status(workspace)["verification"].startswith("manifest hashes only")
    # The unchanged manifest cannot certify altered output in the inexpensive status view.
    (record / "summary.json").write_text("original outcome\n")
    duplicate = record_fixture(workspace, "attempt-2")
    index = duplicate / "record.toml"
    index.write_text(index.read_text().replace('id = "attempt-2"', 'id = "attempt-1"'))
    with pytest.raises(ValueError, match="conflicting"):
        attach_record(workspace, duplicate)
    assert workspace_status(workspace)["unattached_count"] == 1


def test_mutated_manifest_is_unresolved_without_reading_large_outputs(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    record = record_fixture(workspace)
    attach_record(workspace, record)
    with (record / "record.toml").open("a") as stream:
        stream.write("\n# changed\n")
    status = workspace_status(workspace)
    assert status["unresolved_count"] == 1
    assert "hash changed" in status["unresolved"][0]["issue"]


def test_status_bounds_every_list_and_readme_and_detects_attempts(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    (workspace / "README.md").write_text("authored " * 1000)
    refs = [{"id": f"note-{i}", "kind": "note", "path": f"notes/{i}.md"} for i in range(25)]
    set_references(workspace, refs)
    for i in range(25):
        (workspace / "records" / f"attempt-{i:02}").mkdir()
    status = workspace_status(workspace)
    assert len(status["recent"]) == len(status["unresolved"]) == len(status["unattached"]) == 20
    assert status["recent"][0]["id"] == "note-24"
    assert status["unattached"][0]["path"] == "records/attempt-00"
    assert status["unresolved_count"] == status["unattached_count"] == 25
    assert status["readme"]["truncated"]
    assert "truncated" in format_workspace_status(status)
    with pytest.raises(ValueError, match="between 1 and 100"):
        workspace_status(workspace, 101)


@pytest.mark.parametrize(
    "unsafe", ["../outside", "/absolute", "notes/../outside", "notes\\bad", "notes//bad"]
)
def test_rejects_nonportable_reference_paths(tmp_path, unsafe):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    set_references(workspace, [{"id": "note", "kind": "note", "path": unsafe}])
    with pytest.raises(ValueError, match="path"):
        read_workspace(workspace)


def test_symlinks_and_external_records_are_rejected(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    external = init_workspace(tmp_path / "outside", "outside")
    record = record_fixture(external)
    with pytest.raises(ValueError, match="inside"):
        attach_record(workspace, record)
    (workspace / "records" / "linked").symlink_to(record, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        attach_record(workspace, workspace / "records" / "linked")
    assert workspace_status(workspace)["unattached"][0]["status"] == "unresolved"
    (workspace / "notes" / "link.md").symlink_to(external / "README.md")
    set_references(workspace, [{"id": "note", "kind": "note", "path": "notes/link.md"}])
    assert not check_workspace(workspace)["valid"]


def test_check_preflights_authored_plans_and_unresolved_relationships(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    plan = Path(__file__).parents[1] / "plans" / "delayed-cue.toml"
    (workspace / "plans" / "cue.toml").write_bytes(plan.read_bytes())
    assert check_workspace(workspace)["valid"]
    (workspace / "plans" / "cue.toml").write_text('format = "bad"\n')
    (workspace / "notes" / "next.md").write_text("follow up")
    set_references(
        workspace,
        [{"id": "next", "kind": "note", "path": "notes/next.md", "followup_of": "missing"}],
    )
    result = check_workspace(workspace)
    assert not result["valid"]
    assert len(result["issues"]) == 2
    assert any("invalid plan" in issue["issue"] for issue in result["issues"])
    assert workspace_status(workspace)["unresolved_count"] == 1


def test_reader_rejects_unknown_versions_and_duplicate_identities(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    set_references(workspace, [], format_version=2)
    with pytest.raises(ValueError, match="unsupported workspace format"):
        read_workspace(workspace)
    set_references(
        workspace,
        [
            {"id": "same", "kind": "note", "path": "notes/a.md"},
            {"id": "same", "kind": "note", "path": "notes/b.md"},
        ],
        format_version=1,
    )
    with pytest.raises(ValueError, match="unique"):
        read_workspace(workspace)


def test_manual_record_reference_requires_hash_and_containment(tmp_path):
    workspace = init_workspace(tmp_path / "study", "cue-study")
    set_references(workspace, [{"id": "attempt", "kind": "record", "path": "records/attempt"}])
    with pytest.raises(ValueError, match="original manifest SHA-256"):
        read_workspace(workspace)
    set_references(
        workspace,
        [{"id": "attempt", "kind": "record", "path": "notes/attempt", "sha256": "0" * 64}],
    )
    with pytest.raises(ValueError, match="declared records directory"):
        read_workspace(workspace)
