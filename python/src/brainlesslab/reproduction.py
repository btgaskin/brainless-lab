"""Compare preserved execution records without running simulations or analyses.

A matching receipt verifies the declared comparison scope. It does not make the
replay independent evidence or promote a scientific claim.
"""

from __future__ import annotations

import csv
import json
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .records import _json, _portable_mapping, _sha, inspect_record, read_calibration


@dataclass(frozen=True)
class RecordIdentity:
    id: str
    manifest_sha256: str


@dataclass(frozen=True)
class ComparisonPolicy:
    atol: float = 0.0
    rtol: float = 0.0
    scope: str = "trial outcomes and summaries"

    def __post_init__(self):
        for name in ("atol", "rtol"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("comparison tolerances must be finite non-negative numbers")
            if not math.isfinite(value) or value < 0:
                raise ValueError("comparison tolerances must be finite non-negative numbers")
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True)
class Discrepancy:
    field: str
    original: str
    replay: str
    reason: str


@dataclass(frozen=True)
class ComparedInputs:
    original: Mapping[str, str]
    replay: Mapping[str, str]

    def __post_init__(self):
        object.__setattr__(self, "original", MappingProxyType(dict(self.original)))
        object.__setattr__(self, "replay", MappingProxyType(dict(self.replay)))


@dataclass(frozen=True)
class ReproductionReceipt:
    original: RecordIdentity
    replay: RecordIdentity
    policy: ComparisonPolicy
    matches: bool
    discrepancies: tuple[Discrepancy, ...]
    input_tables: ComparedInputs
    source_sha256: ComparedInputs
    format: str = "brainlesslab-reproduction"
    format_version: int = 1

    def to_dict(self) -> dict:
        """Return an owned JSON-compatible document, without mutable receipt aliases."""
        return _portable_mapping(self)


@dataclass(frozen=True)
class _Record:
    identity: RecordIdentity
    root: Path
    manifest: dict
    resolved: dict
    trials: dict
    seeds: tuple
    summary: dict
    calibrations: dict


def _table(path: Path, key_fields: tuple[str, ...]) -> dict:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(key_fields).issubset(reader.fieldnames):
            raise ValueError("record comparison requires a keyed scientific table")
        rows = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("record comparison tables contain malformed rows")
            key = tuple(row[name] for name in key_fields)
            if key in rows:
                raise ValueError("record comparison tables contain duplicate identities")
            rows[key] = dict(row)
        return rows


def _read(root: str | Path) -> _Record:
    path = Path(root).resolve()
    # inspect_record rejects symlinks and verifies every preserved artifact.
    inspection = inspect_record(root)
    manifest = inspection["manifest"]
    if not inspection["complete"] or manifest["format_version"] not in (2, 3):
        raise ValueError("reproduction comparison requires intact complete Python v2/v3 records")
    required = {
        "trials.csv",
        "seeds.csv",
        "resolved.toml",
        "summary/summary.json",
        "environment/package-source.zip",
        "environment/source.json",
    }
    if not required.issubset(manifest["artifacts"]) or not manifest.get("contract_hash"):
        raise ValueError("record lacks scientific comparison inputs")
    with (path / "resolved.toml").open("rb") as stream:
        resolved = tomllib.load(stream)
    trials = _table(path / "trials.csv", ("target_id", "block_id", "trial_id"))
    try:
        evaluation = resolved["request"]["evaluation"]
        blocks, per_block = evaluation["blocks"], evaluation["trials_per_block"]
        targets = [target["id"] for target in resolved["request"]["targets"]]
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (blocks, per_block)
        ):
            raise ValueError("declared trial counts must be positive integers")
        if (
            not targets
            or len(set(targets)) != len(targets)
            or any(not isinstance(target, str) or not target for target in targets)
        ):
            raise ValueError("declared targets require unique non-empty identities")
        if blocks * per_block * len(targets) > 1_000_000:
            raise ValueError("record comparison exceeds one million declared trials")
        expected_trials = {
            (target, str(block), str(trial))
            for target in targets
            for block in range(blocks)
            for trial in range(per_block)
        }
    except (KeyError, TypeError) as error:
        raise ValueError("record comparison requires a declared trial protocol") from error
    if set(trials) != expected_trials:
        raise ValueError("trial identities do not cover the declared protocol")
    seeds = _table(path / "seeds.csv", ("target_id", "block_id", "trial_id", "stream"))
    summary = json.loads((path / "summary/summary.json").read_text())
    calibrations = (
        {
            record.id: _portable_mapping(record)
            for record in read_calibration(path / "calibration.json")
        }
        if (path / "calibration.json").is_file()
        else {}
    )
    if not trials or any(row.get("status") != "completed" for row in trials.values()):
        raise ValueError("reproduction comparison requires completed trial outcomes")
    seed_trials = {key[:3] for key in seeds}
    world_trials = {key[:3] for key in seeds if key[3] == "world"}
    if seed_trials != set(trials) or world_trials != set(trials):
        raise ValueError("reproduction comparison requires complete trial seed coverage")
    summaries = _summary_rows(summary)
    if set(summaries) != {key[0] for key in trials}:
        raise ValueError("reproduction comparison requires complete summary target coverage")
    for target, summary_row in summaries.items():
        target_trials = {key: row for key, row in trials.items() if key[0] == target}
        counts = {
            "completed_trials": len(target_trials),
            "failed_trials": 0,
            "independent_blocks": len({key[1] for key in target_trials}),
        }
        if any(summary_row[field] != count for field, count in counts.items()):
            raise ValueError("summary sample counts disagree with recorded trial coverage")
    return _Record(
        RecordIdentity(manifest["id"], _sha(path / "record.toml")),
        path,
        manifest,
        resolved,
        trials,
        tuple(sorted((key, tuple(sorted(row.items()))) for key, row in seeds.items())),
        summary,
        calibrations,
    )


def _display(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _difference(discrepancies, field, left, right, reason="values differ"):
    discrepancies.append(Discrepancy(field, _display(left), _display(right), reason))


def _number(value: str, field: str) -> float | None:
    if value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be numeric or explicitly missing") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite or explicitly missing")
    return number


def _compare_value(left, right, field, policy, discrepancies):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            _difference(discrepancies, field, sorted(left), sorted(right), "fields differ")
        for name in sorted(set(left) & set(right)):
            _compare_value(left[name], right[name], f"{field}.{name}", policy, discrepancies)
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            _difference(discrepancies, field, len(left), len(right), "lengths differ")
        for index, (a, b) in enumerate(zip(left, right, strict=False)):
            _compare_value(a, b, f"{field}[{index}]", policy, discrepancies)
    elif isinstance(left, float) or isinstance(right, float):
        if (
            isinstance(left, bool)
            or isinstance(right, bool)
            or not isinstance(left, (int, float))
            or not isinstance(right, (int, float))
        ):
            _difference(discrepancies, field, left, right)
        elif not math.isfinite(left) or not math.isfinite(right):
            raise ValueError(
                "comparison summaries require finite values or explicit missing values"
            )
        elif not math.isclose(left, right, abs_tol=policy.atol, rel_tol=policy.rtol):
            _difference(discrepancies, field, left, right, "outside declared tolerance")
    elif type(left) is not type(right) or left != right:
        _difference(discrepancies, field, left, right)


def _summary_rows(summary: dict) -> dict:
    result = {}
    for row in summary.get("summaries", []):
        if not {
            "target_id",
            "task",
            "outcome",
            "completed_trials",
            "failed_trials",
            "independent_blocks",
            "independent_unit",
            "raw_interval",
        }.issubset(row):
            raise ValueError("record comparison summary is missing required scientific fields")
        key = row["target_id"]
        if key in result:
            raise ValueError("record comparison requires unique summary target identities")
        for count in ("completed_trials", "failed_trials", "independent_blocks"):
            value = row[count]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("record comparison summary counts must be non-negative integers")
        result[key] = row
    return result


def compare_records(original, replay, *, atol=0, rtol=0) -> ReproductionReceipt:
    """Compare original and replay outcomes using explicit ``math.isclose`` tolerances.

    Counts, identities, seeds, calibration policy and the resolved scientific
    protocol require exact equality. Runtime costs and backend placement are
    retained provenance rather than outcome comparison fields.
    """
    policy = ComparisonPolicy(atol, rtol)
    left, right = _read(original), _read(replay)
    if left.root == right.root or left.identity == right.identity:
        raise ValueError("a reproduction must refer to a separate execution record")
    discrepancies = []
    for field, a, b in (
        ("contract_hash", left.manifest["contract_hash"], right.manifest["contract_hash"]),
        ("resolved", left.resolved, right.resolved),
        ("seeds", left.seeds, right.seeds),
        ("calibrations", left.calibrations, right.calibrations),
    ):
        if a != b:
            _difference(discrepancies, field, a, b, "scientific policy or identity differs")
    if set(left.trials) != set(right.trials):
        _difference(discrepancies, "trial identities", sorted(left.trials), sorted(right.trials))
    exact = (
        "task",
        "status",
        "key",
        "scoring_window",
        "calibration_id",
        "normalisation_status",
        "world_seed",
        "wiring_id",
        "completed_ticks",
        "neural_frames",
    )
    for key in sorted(set(left.trials) & set(right.trials)):
        a, b = left.trials[key], right.trials[key]
        name = "trials." + "/".join(key)
        for field in exact:
            if field not in a or field not in b:
                raise ValueError(f"comparison trial is missing {field}")
            if a[field] != b[field]:
                _difference(discrepancies, f"{name}.{field}", a[field], b[field])
        for field in ("raw", "normalised"):
            va, vb = _number(a[field], field), _number(b[field], field)
            if field == "raw" and (va is None or vb is None):
                _difference(
                    discrepancies,
                    f"{name}.{field}",
                    va,
                    vb,
                    "completed trials need recorded raw outcomes",
                )
            else:
                _compare_value(va, vb, f"{name}.{field}", policy, discrepancies)
    _compare_value(
        _summary_rows(left.summary),
        _summary_rows(right.summary),
        "summaries",
        policy,
        discrepancies,
    )
    _compare_value(
        left.summary.get("contrasts", []),
        right.summary.get("contrasts", []),
        "contrasts",
        policy,
        discrepancies,
    )
    # Revalidate after reading to detect changed input bytes during comparison.
    for record in (left, right):
        if (
            _sha(record.root / "record.toml") != record.identity.manifest_sha256
            or not inspect_record(record.root)["complete"]
        ):
            raise ValueError("record changed during reproduction comparison")
    table_names = ("trials.csv", "seeds.csv", "resolved.toml", "summary/summary.json")
    source_names = ("environment/package-source.zip", "environment/source.json")
    return ReproductionReceipt(
        left.identity,
        right.identity,
        policy,
        not discrepancies,
        tuple(discrepancies),
        ComparedInputs(
            {name: left.manifest["artifact_sha256"][name] for name in table_names},
            {name: right.manifest["artifact_sha256"][name] for name in table_names},
        ),
        ComparedInputs(
            {name: left.manifest["artifact_sha256"][name] for name in source_names},
            {name: right.manifest["artifact_sha256"][name] for name in source_names},
        ),
    )


def write_reproduction(original, replay, destination, *, atol=0, rtol=0) -> Path:
    """Write a new comparison receipt; never overwrite an earlier comparison."""
    path = Path(destination)
    receipt = compare_records(original, replay, atol=atol, rtol=rtol)
    path.parent.mkdir(parents=True, exist_ok=True)
    _json(path, receipt)
    return path
