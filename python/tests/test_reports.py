import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from dataclasses import replace

import pytest
import tomli_w
from brainlesslab.publications import _HttpsOnlyRedirectHandler, catalogue
from brainlesslab.records import write_record
from brainlesslab.reports import (
    build_report,
    check_publication,
    check_report,
    export_report,
    init_report,
    read_record_view,
    reconstitute_report,
    render_standalone_html,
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


def _tiny_png_bytes() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (8, 6), color=(39, 93, 130)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Format v1 read-only compatibility tests
# ---------------------------------------------------------------------------


def test_nested_renderer_archive_is_verified(draft, tmp_path):
    publication = export_report(draft, tmp_path / "published", revision=1, layout="v1")
    contents = archive_contents(publication / "core.zip")
    contents["renderer/package-source.zip"] = b"not a source archive"
    rehash(publication, "core.zip", contents)
    with pytest.raises(ValueError, match="source receipt"):
        check_publication(publication)


def test_removed_replication_inputs_cannot_retain_readiness(draft, tmp_path):
    publication = export_report(draft, tmp_path / "published", revision=1, layout="v1")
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
    publication = export_report(draft, tmp_path / "published", revision=1, layout="v1")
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
    publication = export_report(draft, tmp_path / "published", revision=1, layout="v1")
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
        build_report(draft, layout="v1")


def test_render_and_export_without_execution(draft, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("report tried to execute numerical work")

    monkeypatch.setattr("brainlesslab.evaluation.execute", forbidden)
    monkeypatch.setattr("brainlesslab.plans.resolve", forbidden)
    assert check_report(draft)["valid"]
    build = build_report(draft, layout="v1")
    page = (build / "index.html").read_text()
    assert "-0.25" in page and "recall_accuracy" in page
    assert "<script" not in page and "<iframe" not in page
    publication = export_report(draft, tmp_path / "published", revision=1, layout="v1")
    assert check_publication(publication)["valid"]
    with zipfile.ZipFile(publication / "core.zip") as archive:
        names = archive.namelist()
        assert "runs/sample-run/seeds.csv" in names
        assert "runs/sample-run/trials.csv" not in names
        receipt = json.loads(archive.read("runs/sample-run/receipt.json"))
        assert receipt["format"] == "brainlesslab-published-run"
        assert receipt["omitted"]["trials.csv"]
    with pytest.raises(FileExistsError):
        export_report(draft, publication, revision=2, layout="v1")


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
    current = render_article(draft, spec, records, renderer_version=2)
    assert "<h2>Question</h2>" in legacy["body_html"]
    assert 'id="report-section-1"' in current["body_html"]
    assert 'aria-label="Report sections"' not in _standalone(legacy).decode()
    assert 'aria-label="Report sections"' in _standalone(current).decode()
    publication = export_report(draft, tmp_path / "legacy", revision=1, layout="v1")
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
        export_report(draft, tmp_path / "custom-export", revision=1, layout="v1")
    inputs.unlink()
    assert not check_report(draft)["valid"]
    receipt["inputs"][0].update(
        retained=False,
        regeneration="Run the captured simulation and repeat the table transformation",
    )
    path.write_text(tomli_w.dumps(receipt))
    build = build_report(draft, layout="v1")
    assert not json.loads((build / "release.json").read_text())["capabilities"][
        "original_analysis_inputs_retained"
    ]


def test_supplement_preserves_original_bytes(draft):
    amend(draft, supplements=["sample-run"])
    build = build_report(draft, layout="v1")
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
        export_report(draft, tmp_path / "too-large", revision=1, layout="v1")
    assert not (tmp_path / "too-large").exists()


def test_publication_tamper_rejected(draft, tmp_path):
    published = export_report(draft, tmp_path / "published", revision=1, layout="v1")
    (published / "index.html").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        check_publication(published)


# ---------------------------------------------------------------------------
# Format v2, standalone HTML, external HTTPS verification & reconstitution
# ---------------------------------------------------------------------------


def test_v2_export_verification_catalogue_and_standalone_html(draft, tmp_path, monkeypatch):
    def forbidden_execute(*args, **kwargs):
        raise AssertionError("report validation must not execute simulations")

    monkeypatch.setattr("brainlesslab.evaluation.execute", forbidden_execute)

    workspace = draft.parents[1]
    note = workspace / "notes/design.md"
    note.write_text("# Design\nShared delayed-cue check.\n", encoding="utf-8")
    png_path = draft / "assets/custom-plot.png"
    png_path.write_bytes(_tiny_png_bytes())
    source = workspace / "analyses/make_plot.py"
    source.write_text("print('inert script')\n", encoding="utf-8")
    analysis_input = workspace / "analyses/selection.json"
    analysis_input.write_text('{"selected": ["sample-run"]}\n', encoding="utf-8")

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    receipt = dict(
        format="brainlesslab-analysis",
        format_version=1,
        id="plot-analysis",
        command="uv run python analyses/make_plot.py",
        environment="test environment",
        seeds=[],
        method="Custom raster plot fixture",
        independent_unit="block",
        status="completed",
        source=[dict(path="analyses/make_plot.py", sha256=sha(source))],
        inputs=[dict(path="analyses/selection.json", sha256=sha(analysis_input))],
        outputs=[dict(path="reports/sample-report/assets/custom-plot.png", sha256=sha(png_path))],
    )
    (workspace / "analyses/plot.toml").write_text(tomli_w.dumps(receipt), encoding="utf-8")

    amend(
        draft,
        description="Short description",
        summary="Crisp v2 summary for the catalogue.",
        tier="flagship",
        display_order=2,
        further_work="Add a timed freezing follow-up.",
        related_reports=[
            dict(id="background-sweep", label="Background sweep", note="Earlier exploratory work.")
        ],
        notes=["notes/design.md"],
        views=[
            dict(id="outcomes", kind="interval", records=["sample-run"], caption="Interval view"),
            dict(
                id="custom-plot",
                kind="custom",
                records=["sample-run"],
                asset="assets/custom-plot.png",
                analysis="analyses/plot.toml",
                caption="Custom figure",
                alt="Custom plot alt",
            ),
        ],
    )
    (draft / "report.md").write_text(
        "## Question\n\nCheck v2 export.\n\n"
        "## Results\n\n{{view:outcomes}}\n\n{{view:custom-plot}}\n",
        encoding="utf-8",
    )

    reports_root = tmp_path / "reports"
    publication = export_report(draft, reports_root / "sample-report" / "v1", revision=1)
    assert check_publication(publication)["valid"]

    release = json.loads((publication / "release.json").read_text(encoding="utf-8"))
    assert release["format"] == "brainlesslab-publication"
    assert release["format_version"] == 2
    assert release["renderer_version"] == 3
    assert release["tier"] == "flagship"
    assert release["display_order"] == 2
    assert release["summary"] == "Crisp v2 summary for the catalogue."
    assert release["further_work"] == "Add a timed freezing follow-up."
    assert release["related_reports"] == [
        {"id": "background-sweep", "label": "Background sweep", "note": "Earlier exploratory work."}
    ]
    assert release["capabilities"] == {
        "report_readable": True,
        "replication_material_present": True,
        "deterministic_reconstitution_specified": True,
        "original_analysis_inputs_retained": False,
        "external_archives_pinned": False,
        "simulation_rerun_specified": True,
        "reanalysis_verified": False,
        "rerun_verified": False,
    }
    assert release["external_artefacts"] == {}
    assert release["reconstitution"]["plans"] == ["spec-bundle/runs/sample-run/submitted-plan.toml"]
    assert release["reconstitution"]["analyses"] == ["spec-bundle/analyses/plot.toml"]

    # No bulky zip, index.html, seeds.csv, trials.csv, uv.lock or package-source.zip locally.
    artefact_keys = set(release["artefacts"])
    assert not any(k.endswith(".zip") for k in artefact_keys)
    assert "index.html" not in artefact_keys
    assert not any(k.endswith(("seeds.csv", "trials.csv", "uv.lock")) for k in artefact_keys)
    assert "assets/view-outcomes.png" in artefact_keys
    assert "assets/custom-plot.png" in artefact_keys
    assert "spec-bundle/notes/design.md" in artefact_keys
    assert "spec-bundle/analyses/make_plot.py" in artefact_keys

    # article.json references assets/ rather than inline base64.
    article = json.loads((publication / "article.json").read_text(encoding="utf-8"))
    assert article["renderer_version"] == 3
    assert "data:image/" not in article["body_html"]
    assert 'src="assets/view-outcomes.png"' in article["body_html"]
    assert 'src="assets/custom-plot.png"' in article["body_html"]

    # render_standalone_html inlines assets as base64 on demand.
    standalone = render_standalone_html(publication)
    assert "data:image/png;base64," in standalone
    assert 'src="assets/' not in standalone
    assert 'aria-label="Report sections"' in standalone
    assert "<script" not in standalone

    # Catalogue exposes complete v2 metadata.
    cat = catalogue(reports_root)
    assert len(cat["reports"]) == 1
    entry = cat["reports"][0]
    assert entry["format_version"] == 2
    assert entry["tier"] == "flagship"
    assert entry["display_order"] == 2
    assert entry["summary"] == "Crisp v2 summary for the catalogue."
    assert entry["related_reports"] == release["related_reports"]
    assert entry["further_work"] == "Add a timed freezing follow-up."
    assert entry["reconstitution"] == release["reconstitution"]
    assert entry["external_artefacts"] == {}
    assert "article.json" in entry["artefacts"]

    # Tampering with an asset or injecting a .zip fails verification.
    (publication / "assets/custom-plot.png").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed"):
        check_publication(publication)
    (publication / "assets/custom-plot.png").write_bytes(png_path.read_bytes())

    extra_zip = publication / "extra.zip"
    extra_zip.write_bytes(b"PK\x05\x06" + b"\x00" * 18)
    rehash(publication)
    with pytest.raises(ValueError, match="zip archives are forbidden"):
        check_publication(publication)


def test_v2_local_size_limit_and_report_table_metadata(draft, tmp_path, monkeypatch):
    amend(draft, report=dict(tier="background", display_order=9, further_work="More blocks"))
    publication = export_report(draft, tmp_path / "bg", revision=1)
    release = json.loads((publication / "release.json").read_text(encoding="utf-8"))
    assert release["tier"] == "background"
    assert release["display_order"] == 9
    assert release["further_work"] == "More blocks"

    monkeypatch.setattr("brainlesslab.reports.LOCAL_PUBLICATION_LIMIT", 256)
    with pytest.raises(ValueError, match="5 MiB local v2 limit"):
        export_report(draft, tmp_path / "too-big-v2", revision=2)
    assert not (tmp_path / "too-big-v2").exists()


def test_v2_external_archive_and_mocked_https_verification(draft, tmp_path, monkeypatch):
    external_dir = tmp_path / "external"
    publication = export_report(
        draft,
        tmp_path / "pub-ext",
        revision=2,
        external_dir=external_dir,
        external_base_url="https://releases.example.org/reports",
        external_storage="github-release",
    )
    archive_path = external_dir / "sample-report-v2-replication-data.zip"
    assert archive_path.is_file()
    archive_bytes = archive_path.read_bytes()
    with zipfile.ZipFile(archive_path) as zf:
        names = set(zf.namelist())
        assert "records/sample-run/trials.csv" in names
        assert "records/sample-run/seeds.csv" in names
        assert "inventory.json" in names

    release = json.loads((publication / "release.json").read_text(encoding="utf-8"))
    ext = release["external_artefacts"]["replication-data.zip"]
    assert ext["bytes"] == len(archive_bytes)
    assert ext["sha256"] == hashlib.sha256(archive_bytes).hexdigest()
    assert (
        ext["url"] == "https://releases.example.org/reports/sample-report-v2-replication-data.zip"
    )
    assert ext["storage"] == "github-release"
    assert release["capabilities"]["external_archives_pinned"] is True

    class _FakeResponse:
        def __init__(self, payload: bytes, url: str, content_length: int | None = None):
            self._stream = io.BytesIO(payload)
            self._url = url
            self.headers = (
                {"Content-Length": str(content_length)} if content_length is not None else {}
            )

        def geturl(self) -> str:
            return self._url

        def read(self, size: int = -1) -> bytes:
            return self._stream.read(size)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeOpener:
        def __init__(self, response):
            self._response = response

        def open(self, request, timeout=30.0):
            return self._response

    # 1. Exact bytes + SHA-256 passes.
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args, **kwargs: _FakeOpener(
            _FakeResponse(archive_bytes, ext["url"], len(archive_bytes))
        ),
    )
    assert check_publication(publication, verify_external=True)["valid"]

    # 2. Corrupted bytes (same size, wrong SHA-256) fails.
    bad_bytes = bytes([archive_bytes[0] ^ 0xFF]) + archive_bytes[1:]
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args, **kwargs: _FakeOpener(_FakeResponse(bad_bytes, ext["url"], len(bad_bytes))),
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        check_publication(publication, verify_external=True)

    # 3. Oversized streaming payload fails immediately.
    oversized = archive_bytes + b"extra-bytes"
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args, **kwargs: _FakeOpener(_FakeResponse(oversized, ext["url"])),
    )
    with pytest.raises(ValueError, match="exceeds declared byte size"):
        check_publication(publication, verify_external=True)

    # 4. Oversized Content-Length header fails before streaming.
    monkeypatch.setattr(
        urllib.request,
        "build_opener",
        lambda *args, **kwargs: _FakeOpener(
            _FakeResponse(b"", ext["url"], len(archive_bytes) + 10)
        ),
    )
    with pytest.raises(ValueError, match="exceeds declared byte size"):
        check_publication(publication, verify_external=True)

    # 5. HTTP downgrade redirect is refused.
    handler = _HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://releases.example.org/a")
    with pytest.raises(ValueError, match="non-HTTPS redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://releases.example.org/a")


def test_reconstitute_report_deterministic_roundtrip(tmp_path, monkeypatch):
    from brainlesslab.evaluation import execute
    from brainlesslab.plans import profile
    from brainlesslab.specs import (
        CompositionSpec,
        EvaluationSpec,
        ExecutionSpec,
        NodeSpec,
        NumericalPolicy,
        TaskSpec,
    )

    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    workspace = init_workspace(tmp_path / "delayed-study", "delayed-study")
    composition = CompositionSpec(
        node=NodeSpec("falandays", {"learn_on": True}),
        count=16,
        task=TaskSpec(
            "delayed_cue",
            {"cue_ticks": 2, "delays": (4,), "response_ticks": 2, "cue_mode": "transient"},
        ),
    )
    plan = profile(
        composition,
        evaluation=EvaluationSpec(blocks=2, trials_per_block=1, root_seed=17),
        numerics=NumericalPolicy(dtype="float64"),
    )
    result = execute(plan, ExecutionSpec(backend="cpu", batch_size=4, cpu_threads=1))
    record_path = write_record(result, workspace / "records/delayed-cue-run")
    attach_record(workspace, record_path)
    report_draft = init_report(workspace, "delayed-cue-study")
    publication = export_report(
        report_draft, tmp_path / "published/delayed-cue-study/v1", revision=1
    )

    # Verify-only resolves plans without running simulations.
    verify_dir = tmp_path / "reconstitute-verify"
    verify_receipt = reconstitute_report(publication, verify_dir, verify_only=True)
    assert verify_receipt["mode"] == "verify_only"
    assert verify_receipt["all_matched"] is True
    assert not (verify_dir / "records").exists()
    assert (verify_dir / "reconstitution-receipt.json").is_file()

    # Full deterministic reconstitution matches pinned summaries exactly.
    exec_dir = tmp_path / "reconstitute-exec"
    exec_receipt = reconstitute_report(publication, exec_dir)
    assert exec_receipt["mode"] == "execute"
    assert exec_receipt["all_matched"] is True
    assert len(exec_receipt["runs"]) == 1
    assert exec_receipt["runs"][0]["matches"] is True
    assert exec_receipt["runs"][0]["discrepancies"] == []
    assert (exec_dir / "records/delayed-cue-run/summary/summary.json").is_file()
    assert (exec_dir / "reconstitution-receipt.json").is_file()


def test_cli_accepts_cuda_backend_and_report_reconstitute():
    from brainlesslab.cli import _parser

    parser = _parser()
    run_args = parser.parse_args(["run", "plan.toml", "--backend", "cuda"])
    assert run_args.backend == "cuda"

    reconstitute_args = parser.parse_args(
        [
            "report",
            "reconstitute",
            "research/reports/demo/v1",
            "--output",
            "out",
            "--verify-only",
            "--skip-analyses",
        ]
    )
    assert reconstitute_args.command == "report"
    assert reconstitute_args.action == "reconstitute"
    assert reconstitute_args.verify_only is True
    assert reconstitute_args.skip_analyses is True

    export_args = parser.parse_args(
        [
            "report",
            "export",
            "draft",
            "--revision",
            "1",
            "--output",
            "out",
            "--external-dir",
            "ext",
            "--external-base-url",
            "https://example.org/files",
            "--external-storage",
            "r2",
        ]
    )
    assert export_args.layout == "v2"
    assert export_args.external_storage == "r2"
