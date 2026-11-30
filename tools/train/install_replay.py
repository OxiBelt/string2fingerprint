"""Install only a replay model that passed the recorded one-shot holdout."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import model_reference

ROOT = Path(__file__).resolve().parents[2]
QUALIFICATION = ROOT / "tools/qualification"
GOLDEN_STRIDE = model_reference.FINGERPRINT_LEN + model_reference.CATEGORY_COUNT


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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
    try:
        for suffix, data in ((".s2fp", model_bytes), (".golden", golden_bytes)):
            with tempfile.NamedTemporaryFile(prefix=f".{name}-replay-", dir=models_dir,
                                             delete=False) as file:
                file.write(data)
                staged.append((Path(file.name), models_dir / f"{name}{suffix}"))
        for source, destination in staged:
            os.replace(source, destination)
    finally:
        for source, _destination in staged:
            source.unlink(missing_ok=True)
