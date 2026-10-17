import hashlib
import json
import sys
import zipfile
from dataclasses import replace

import pytest
import tomli_w
from brainlesslab.records import write_record
from brainlesslab.reports import (
    build_report,
    check_publication,
    check_report,
    export_report,
    init_report,
    read_record_view,
)
from brainlesslab.workspaces import attach_record, init_workspace

pytest.importorskip("matplotlib")
pytest.importorskip("markdown_it")


@pytest.fixture
def draft(tmp_path, monkeypatch):
    from test_records import result_fixture

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    workspace = init_workspace(tmp_path / "study", "study")
    result = result_fixture()
    outcome = replace(result.summaries[0].outcome, normalised=-0.25)
    result = replace(result, summaries=(replace(result.summaries[0], outcome=outcome),))
    record = write_record(result, workspace / "records" / "sample-run")
    attach_record(workspace, record)
    return init_report(workspace, "sample-report")


def amend(draft, **updates):
    import tomllib

    path = draft / "report.toml"
    value = tomllib.loads(path.read_text()) | updates
    path.write_text(tomli_w.dumps(value))


def rehash(publication, archive=None, contents=None):
    """Model a submission whose ordinary inventories are self-consistent."""
    from brainlesslab.reports import _zip

    if archive:
        (publication / archive).unlink()
        _zip(publication / archive, contents)
    release = json.loads((publication / "release.json").read_text())
    release["artefacts"] = {
        p.relative_to(publication).as_posix(): {
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "bytes": p.stat().st_size,
        }
        for p in publication.rglob("*")
        if p.is_file() and p.name != "release.json"
    }
    (publication / "release.json").write_text(json.dumps(release))


def archive_contents(path):
    with zipfile.ZipFile(path) as archive:
        return {name: archive.read(name) for name in archive.namelist() if name != "inventory.json"}


def test_nested_renderer_archive_is_verified(draft, tmp_path):
    publication = export_report(draft, tmp_path / "published", revision=1)
    contents = archive_contents(publication / "core.zip")
    contents["renderer/package-source.zip"] = b"not a source archive"
    rehash(publication, "core.zip", contents)
    with pytest.raises(ValueError, match="source receipt"):
        check_publication(publication)


def test_removed_replication_inputs_cannot_retain_readiness(draft, tmp_path):
    publication = export_report(draft, tmp_path / "published", revision=1)
    contents = archive_contents(publication / "core.zip")
    prefix = "runs/sample-run/"
    receipt = json.loads(contents[prefix + "receipt.json"])
    name = "environment/package-source.zip"
    receipt["omitted"][name] = receipt["included"].pop(name)
    del contents[prefix + name]
    contents[prefix + "receipt.json"] = json.dumps(receipt).encode()
    rehash(publication, "core.zip", contents)
    with pytest.raises(ValueError, match="replication inputs"):
        check_publication(publication)


def test_full_supplement_cannot_be_removed_or_changed(draft, tmp_path):
    amend(draft, supplements=["sample-run"])
    publication = export_report(draft, tmp_path / "published", revision=1)
    path = publication / "run-data-sample-run.zip"
    original = path.read_bytes()
    path.unlink()
    rehash(publication)
    with pytest.raises(ValueError, match="supplement is missing"):
        check_publication(publication)
    path.write_bytes(original)
    contents = archive_contents(path)
    contents["record/trials.csv"] += b"\n"
    rehash(publication, path.name, contents)
    with pytest.raises(ValueError, match="differs from original record"):
        check_publication(publication)


def test_retained_notes_and_comparison_are_validated(draft, tmp_path):
    from brainlesslab.reproduction import write_reproduction
    from test_records import result_fixture

    workspace = draft.parents[1]
    result = result_fixture()
    outcome = replace(result.summaries[0].outcome, normalised=-0.25)
    result = replace(result, summaries=(replace(result.summaries[0], outcome=outcome),))
    replay = write_record(result, workspace / "records/sample-replay")
    attach_record(workspace, replay)
    receipt = workspace / "analyses/comparison.json"
    write_reproduction(workspace / "records/sample-run", replay, receipt)
    note = workspace / "notes/followup.md"
    note.write_text("# Follow-up\nThis replay checks outcome agreement only.\n")
    amend(
        draft,
        records=["sample-run", "sample-replay"],
        supplements=["sample-run", "sample-replay"],
        reproductions=["analyses/comparison.json"],
        notes=["notes/followup.md"],
    )
    publication = export_report(draft, tmp_path / "published", revision=1)
    assert json.loads((publication / "release.json").read_text())["capabilities"]["rerun_verified"]
    contents = archive_contents(publication / "core.zip")
    assert contents["workspace/notes/followup.md"] == note.read_bytes()
    assert "Reproduction comparisons" in (publication / "index.html").read_text()
    changed = json.loads(receipt.read_text())
    changed["matches"] = False
    receipt.write_text(json.dumps(changed))
    assert not check_report(draft)["valid"]
    write_reproduction(
        replay, workspace / "records/sample-run", workspace / "analyses/reverse.json"
    )
    receipt.write_bytes(contents["workspace/analyses/comparison.json"])
    amend(draft, reproductions=["analyses/comparison.json", "analyses/reverse.json"])
    with pytest.raises(ValueError, match="cycles"):
        build_report(draft)


def test_render_and_export_without_execution(draft, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("report tried to execute numerical work")

    monkeypatch.setattr("brainlesslab.evaluation.execute", forbidden)
    monkeypatch.setattr("brainlesslab.plans.resolve", forbidden)
    assert check_report(draft)["valid"]
    build = build_report(draft)
    page = (build / "index.html").read_text()
    assert "-0.25" in page and "recall_accuracy" in page
    assert "<script" not in page and "<iframe" not in page
    publication = export_report(draft, tmp_path / "published", revision=1)
    assert check_publication(publication)["valid"]
    with zipfile.ZipFile(publication / "core.zip") as archive:
        names = archive.namelist()
        assert "runs/sample-run/seeds.csv" in names
        assert "runs/sample-run/trials.csv" not in names
        receipt = json.loads(archive.read("runs/sample-run/receipt.json"))
        assert receipt["format"] == "brainlesslab-published-run"
        assert receipt["omitted"]["trials.csv"]
    with pytest.raises(FileExistsError):
        export_report(draft, publication, revision=2)


def test_original_record_is_owned_and_not_changed(draft):
    root = draft.parents[1] / "records/sample-run"
    before = (root / "record.toml").read_bytes()
    view = read_record_view(root)
    with pytest.raises(TypeError):
        view.summary["summaries"][0]["outcome"]["raw"] = 2
    build_report(draft)
    assert (root / "record.toml").read_bytes() == before


def test_complete_record_tamper_is_rejected(draft):
    (draft.parents[1] / "records/sample-run/summary/summary.json").write_text("{}")
    assert not check_report(draft)["valid"]


def test_static_plot_embeds_image(draft):
    amend(draft, views=[dict(id="outcomes", kind="interval", records=["sample-run"])])
    build = build_report(draft)
    page = (build / "index.html").read_text()
    assert "data:image/png;base64," in page
    assert 'decoding="async"' in page and 'width="' in page and 'height="' in page


def test_renderer_versions_keep_old_publications_verifiable(draft, tmp_path):
    from brainlesslab.reports import _json_bytes, _standalone, read_report, render_article

    (draft / "report.md").write_text(
        "## Question\n\nA paired study.\n\n## Results\n\n{{view:outcomes}}"
    )
    spec = read_report(draft)
    records = (read_record_view(draft.parents[1] / "records/sample-run"),)
    legacy = render_article(draft, spec, records, renderer_version=1)
    current = render_article(draft, spec, records)
    assert "<h2>Question</h2>" in legacy["body_html"]
    assert 'id="report-section-1"' in current["body_html"]
    assert 'aria-label="Report sections"' not in _standalone(legacy).decode()
    assert 'aria-label="Report sections"' in _standalone(current).decode()
    publication = export_report(draft, tmp_path / "legacy", revision=1)
    (publication / "article.json").write_bytes(_json_bytes(legacy))
    (publication / "index.html").write_bytes(_standalone(legacy))
    contents = archive_contents(publication / "core.zip")
    contents["report/article.json"] = _json_bytes(legacy)
    release = json.loads((publication / "release.json").read_text())
    release["renderer_version"] = 1
    (publication / "release.json").write_text(json.dumps(release))
    rehash(publication, "core.zip", contents)
    assert check_publication(publication)["valid"]
    release = json.loads((publication / "release.json").read_text())
    release["renderer_version"] = 3
    (publication / "release.json").write_text(json.dumps(release))
    with pytest.raises(ValueError, match="unsupported publication or renderer"):
        check_publication(publication)


def test_raw_html_inert_and_remote_images_refused(draft):
    (draft / "report.md").write_text("<script>alert(1)</script>\n\n{{view:outcomes}}")
    assert "<script>" not in (build_report(draft) / "index.html").read_text()
    (draft / "report.md").write_text("![remote](https://example.com/image.png)")
    with pytest.raises(ValueError, match="declared custom view"):
        build_report(draft)


def test_invalid_view_bindings_rejected(draft):
    amend(draft, views=[dict(id="outcomes", kind="outcome", records=["unrelated"])])
    assert not check_report(draft)["valid"]


def test_custom_analysis_inert_and_retained_inputs_checked(draft, tmp_path, monkeypatch):
    workspace = draft.parents[1]
    source = workspace / "analyses/analysis.py"
    source.write_text(f"raise RuntimeError('must never run {tmp_path}')")
    inputs = workspace / "analyses/input.csv"
    inputs.write_text("condition,score\na,0.2\n")
    output = draft / "assets/table.csv"
    output.write_text("condition,estimate\na,0.2\n")

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = dict(
        format="brainlesslab-analysis",
        format_version=1,
        id="custom-analysis",
        command=f"{sys.executable} analyses/analysis.py",
        environment="recorded test environment",
        seeds=[],
        method="Example table transformation",
        independent_unit="block",
        status="declared",
        source=[dict(path="analyses/analysis.py", sha256=digest(source))],
        inputs=[dict(path="analyses/input.csv", sha256=digest(inputs))],
        outputs=[dict(path="reports/sample-report/assets/table.csv", sha256=digest(output))],
    )
    path = workspace / "analyses/receipt.toml"
    path.write_text(tomli_w.dumps(receipt))
    amend(
        draft,
        views=[
            dict(
                id="outcomes",
                kind="custom",
                asset="assets/table.csv",
                analysis="analyses/receipt.toml",
                caption="An example table",
                alt="Example table",
            )
        ],
    )
    assert check_report(draft)["valid"]
    build_report(draft)
    # Exercise a temporary-directory alias on every platform (as /var on macOS).
    import tempfile

    temporary = tmp_path / "temporary-real"
    temporary.mkdir()
    alias = tmp_path / "temporary-alias"
    alias.symlink_to(temporary, target_is_directory=True)
    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "tempdir", str(alias))
        export_report(draft, tmp_path / "custom-export", revision=1)
    inputs.unlink()
    assert not check_report(draft)["valid"]
    receipt["inputs"][0].update(
        retained=False,
        regeneration="Run the captured simulation and repeat the table transformation",
    )
    path.write_text(tomli_w.dumps(receipt))
    build = build_report(draft)
    assert not json.loads((build / "release.json").read_text())["capabilities"][
        "original_analysis_inputs_retained"
    ]


def test_supplement_preserves_original_bytes(draft):
    amend(draft, supplements=["sample-run"])
    build = build_report(draft)
    root = draft.parents[1] / "records/sample-run"
    with zipfile.ZipFile(build / "run-data-sample-run.zip") as archive:
        assert archive.read("record/trials.csv") == (root / "trials.csv").read_bytes()
        assert archive.read("record/record.toml") == (root / "record.toml").read_bytes()
        archive.extractall(build / "supplement-check")
    from brainlesslab.records import inspect_record

    assert inspect_record(build / "supplement-check/record")["complete"]


def test_cap_is_complete_revision_not_individual_archives(draft, tmp_path, monkeypatch):
    monkeypatch.setattr("brainlesslab.reports.PUBLICATION_LIMIT", 256)
    with pytest.raises(ValueError, match="25 MiB"):
        export_report(draft, tmp_path / "too-large", revision=1)
    assert not (tmp_path / "too-large").exists()


def test_publication_tamper_rejected(draft, tmp_path):
    published = export_report(draft, tmp_path / "published", revision=1)
    (published / "index.html").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        check_publication(published)
