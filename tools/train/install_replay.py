"""Install only a replay model that passed the recorded one-shot holdout."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

import model_reference

ROOT = Path(__file__).resolve().parents[2]
QUALIFICATION = ROOT / "tools/qualification"
GOLDEN_STRIDE = model_reference.FINGERPRINT_LEN + model_reference.CATEGORY_COUNT
SEARCH_MODES = ("spelling", "words", "context")
INJECTION_CATEGORIES = ("sql_injection", "markup_injection", "path_traversal",
                        "command_injection", "template_injection", "header_injection")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def report_counts(report: dict) -> tuple[dict[str, int], dict[str, int]]:
    fixed = next((row for row in report["models"][0]["cohorts"]
                  if row["name"] == "fixed" and row["seed"] == 271), None)
    if fixed is None:
        raise ValueError("qualification fixed cohort is missing")
    rows = [row for row in fixed["attack_search"] if row["mode"] in SEARCH_MODES]
    expected = {(mode, category) for mode in SEARCH_MODES for category in INJECTION_CATEGORIES}
    if (len(rows) != len(expected)
            or {(row["mode"], row["category"]) for row in rows} != expected
            or any(row["total"] != 32 or not 0 <= row["initially_flagged"] <= 32
                   or not 0 <= row["fully_unflagged"] <= row["initially_flagged"] for row in rows)):
        raise ValueError("qualification attack-search rows are incomplete or inconsistent")
    escapes = {mode: sum(row["total"] - row["initially_flagged"] + row["fully_unflagged"]
                         for row in rows if row["mode"] == mode) for mode in SEARCH_MODES}
    benign = fixed["benign_search"]
    benign_counts = {"anchors": benign["total"], "initially_flagged": benign["initially_flagged"],
                     "newly_flagged_by_search": benign["induced_flagged"]}
    return escapes, benign_counts


def verify_gate(qualified: dict, baseline: dict, candidate: dict) -> None:
    before, benign_before = report_counts(baseline)
    after, benign_after = report_counts(candidate)
    base_total, after_total = sum(before.values()), sum(after.values())
    reduction = math.ceil(base_total / 10)
    passed = after_total <= base_total - reduction and all(after[mode] <= before[mode]
                                                          for mode in SEARCH_MODES)
    if (not passed or qualified["passed"] is not True
            or qualified["baseline_by_mode"] != before or qualified["candidate_by_mode"] != after
            or qualified["baseline_effective_escapes"] != base_total
            or qualified["candidate_effective_escapes"] != after_total
            or qualified["required_reduction"] != reduction
            or qualified["baseline_benign"] != benign_before
            or qualified["candidate_benign"] != benign_after):
        raise ValueError("qualification aggregate does not match its detailed reports or gate")


def verified_artifacts(name: str, run: Path) -> tuple[bytes, bytes]:
    frozen_path = QUALIFICATION / "candidates.json"
    frozen = read_json(frozen_path)
    source = read_json(QUALIFICATION / "replay_inputs.json")
    qualification = read_json(QUALIFICATION / "results/qualification.json")
    record = next((row for row in frozen["models"] if row["name"] == name), None)
    qualified = next((row for row in qualification["models"] if row["name"] == name), None)
    if record is None or qualified is None or record["qualification_status"] != "pending_holdout":
        raise ValueError(f"{name} has no eligible frozen qualification")
    if (qualification["schema_version"] != 1 or qualification["overlap_count"] != 0
            or qualification["candidate_manifest_sha256"] != sha(frozen_path.read_bytes())
            or qualification["qualification_source_sha256"] != sha((QUALIFICATION / "cases.py").read_bytes())
            or not qualified["passed"] or not record["synthetic_test_guardrail"]
            or qualified["candidate_sha256"] != record["candidate_sha256"]
            or qualified["baseline_sha256"] != record["baseline_sha256"]):
        raise ValueError(f"{name} qualification does not match the frozen model")
    reports = {}
    for kind, digest in (("baseline", qualified["baseline_report_sha256"]),
                         ("candidate", qualified["candidate_report_sha256"])):
        path = QUALIFICATION / "results" / f"{name}-{kind}.json"
        if sha(path.read_bytes()) != digest:
            raise ValueError(f"{name} qualification report digest changed")
        report = read_json(path)
        expected_model = record["baseline_sha256"] if kind == "baseline" else record["candidate_sha256"]
        if (report["suite"] != "replay_qualification_v1" or report["schema_version"] != 2
                or len(report["models"]) != 1 or report["models"][0]["model_sha256"] != expected_model
                or report["models"][0]["thresholds"] != [qualified["threshold"]] * 8):
            raise ValueError(f"{name} qualification report model differs")
        reports[kind] = report
    verify_gate(qualified, reports["baseline"], reports["candidate"])

    run = run.resolve(strict=True)
    if (run / "complete").read_bytes() != b"complete\n":
        raise ValueError("replay run is incomplete")
    work = run.parent.parent
    manifest_path = work / "source-manifest.json"
    if sha(manifest_path.read_bytes()) != frozen["source_manifest_sha256"]:
        raise ValueError("replay source manifest differs from frozen input")
    report = read_json(run / "replay-report.json")
    if (report["schema_version"] != 1 or len(report["models"]) != 1
            or report["models"][0]["name"] != name
            or report["models"][0]["selected_sha256"] != record["candidate_sha256"]
            or report["models"][0]["golden"]["sha256"] != record["golden_sha256"]
            or report["models"][0]["test_guardrail"] is not True
            or report["source_sha256"] != source["source_sha256"]
            or report["binaries_sha256"] != source["binaries_sha256"]
            or report["recipe"]["corpora"] != source["corpora_sha256"]
            or report["recipe"]["sources"] != read_json(manifest_path)):
        raise ValueError(f"{name} replay report differs from frozen inputs")
    model_bytes = (run / "selected" / f"{name}.s2fp").read_bytes()
    golden_bytes = (run / "selected" / f"{name}.golden").read_bytes()
    if sha(model_bytes) != record["candidate_sha256"] or sha(golden_bytes) != record["golden_sha256"]:
        raise ValueError(f"{name} replay artifacts differ from frozen digests")
    model = model_reference.parse_model(model_bytes)
    if len(golden_bytes) == 0 or len(golden_bytes) % GOLDEN_STRIDE:
        raise ValueError(f"{name} golden vectors have invalid length")
    for offset in range(0, len(golden_bytes), GOLDEN_STRIDE):
        row = golden_bytes[offset:offset + GOLDEN_STRIDE]
        if model_reference.infer(model, row[:model_reference.FINGERPRINT_LEN]) != row[model_reference.FINGERPRINT_LEN:]:
            raise ValueError(f"{name} golden vector differs from model")
    return model_bytes, golden_bytes


def install(name: str, run: Path, models_dir: Path = ROOT / "models") -> None:
    model_bytes, golden_bytes = verified_artifacts(name, run)
    staged = []
    backups = {}
    replaced = []
    preserve_backups = set()
    try:
        for suffix, data in ((".s2fp", model_bytes), (".golden", golden_bytes)):
            destination = models_dir / f"{name}{suffix}"
            old_bytes = destination.read_bytes()
            with tempfile.NamedTemporaryFile(prefix=f".{name}-backup-", dir=models_dir,
                                             delete=False) as backup:
                backup.write(old_bytes)
                backups[destination] = Path(backup.name)
            with tempfile.NamedTemporaryFile(prefix=f".{name}-replay-", dir=models_dir,
                                             delete=False) as file:
                file.write(data)
                staged.append((Path(file.name), destination))
        try:
            for source, destination in staged:
                os.replace(source, destination)
                replaced.append(destination)
        except OSError as original_error:
            rollback_errors = []
            for destination in reversed(replaced):
                try:
                    os.replace(backups[destination], destination)
                except OSError as error:
                    preserve_backups.add(backups[destination])
                    rollback_errors.append((destination, error))
            if rollback_errors:
                retained = ", ".join(str(backups[destination]) for destination, _error in rollback_errors)
                raise RuntimeError(f"{name} installation rollback failed; original model backup retained at {retained}") from original_error
            raise
    finally:
        for source, _destination in staged:
            source.unlink(missing_ok=True)
        for backup in backups.values():
            if backup not in preserve_backups:
                backup.unlink(missing_ok=True)
