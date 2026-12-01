#!/usr/bin/env python3
"""Compare local and minikube replay outputs without printing sample data."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

PRESETS = {"default", "compact", "large", "strict"}
BINARIES = {"train", "replay_mine", "robustness_probe", "fingerprint_corpus", "model_info"}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def latest_report(work: Path) -> dict:
    if work.is_symlink():
        raise ValueError("work path must not be a symlink")
    work_root = work.resolve(strict=True)
    if (work / "replay-report.json").is_file():
        run = work
    else:
        if (work / "runs").is_symlink():
            raise ValueError("runs directory must not be a symlink")
        runs = sorted(work.glob("runs/run-*"))
        if not runs:
            raise ValueError(f"no replay run under {work}")
        run = runs[-1]
    if run.is_symlink() or not (run.resolve(strict=True) == work_root or
                                work_root in run.resolve(strict=True).parents):
        raise ValueError("replay run escapes work directory")
    marker = run / "complete"
    report_path = run / "replay-report.json"
    if marker.is_symlink() or report_path.is_symlink():
        raise ValueError("replay metadata must not be symlinks")
    if marker.read_bytes() != b"complete\n":
        raise ValueError(f"replay run is incomplete under {work}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report.get("schema_version") != 1 or not isinstance(report.get("recipe"), dict)
            or not isinstance(report.get("source_sha256"), str)
            or not SHA256.fullmatch(report["source_sha256"])
            or not isinstance(report.get("models"), list) or not report["models"]):
        raise ValueError("invalid or empty replay report")
    binary_hashes = report.get("binaries_sha256")
    allowed_binaries = (BINARIES,) if "base_lineage" in report else (BINARIES, BINARIES - {"model_info"})
    if (not isinstance(binary_hashes, dict) or set(binary_hashes) not in allowed_binaries
            or any(not isinstance(value, str) or not SHA256.fullmatch(value)
                   for value in binary_hashes.values())):
        raise ValueError("replay executable digests are missing or invalid")
    names = [model.get("name") for model in report["models"] if isinstance(model, dict)]
    if len(names) != len(report["models"]) or len(names) != len(set(names)) or not set(names) <= PRESETS:
        raise ValueError("invalid preset set in replay report")
    run_root = run.resolve()
    for model in report["models"]:
        name = model["name"]
        if (model.get("selected_path") != f"selected/{name}.s2fp"
                or not isinstance(model.get("selected_sha256"), str)
                or not SHA256.fullmatch(model["selected_sha256"])):
            raise ValueError("invalid selected model path or digest")
        path = run / model["selected_path"]
        if path.is_symlink() or run_root not in path.resolve(strict=True).parents:
            raise ValueError("selected model escapes run directory")
        if not 0 < path.stat().st_size <= 4 * 1024 * 1024:
            raise ValueError("selected model has invalid size")
        if hashlib.sha256(path.read_bytes()).hexdigest() != model["selected_sha256"]:
            raise ValueError(f"selected model digest mismatch under {work}")
        golden = model["golden"]
        if (golden.get("path") != f"selected/{name}.golden"
                or not isinstance(golden.get("sha256"), str)
                or not SHA256.fullmatch(golden["sha256"])):
            raise ValueError("invalid golden path or digest")
        golden_path = run / golden["path"]
        if golden_path.is_symlink() or run_root not in golden_path.resolve(strict=True).parents:
            raise ValueError("golden vector escapes run directory")
        if golden_path.stat().st_size == 0 or golden_path.stat().st_size % (3072 + 8):
            raise ValueError("golden vector has invalid size")
        if hashlib.sha256(golden_path.read_bytes()).hexdigest() != golden["sha256"]:
            raise ValueError(f"golden digest mismatch under {work}")
    return report


def summary(report: dict) -> dict:
    def tuning(value: dict) -> dict:
        digest = value["measurement_sha256"]
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ValueError("invalid tuning measurement digest")
        return {"effective_escapes": value["effective_escapes"], "by_mode": value["by_mode"],
                "measurement_sha256": digest}

    result = {
        "schema_version": report["schema_version"],
        "source_sha256": report["source_sha256"],
        "recipe": report["recipe"],
        "models": [
            {
                "name": model["name"],
                "base_sha256": model["base_sha256"],
                "selected_sha256": model["selected_sha256"],
                "golden_sha256": model["golden"]["sha256"],
                "base_validation": model["base_validation"],
                "base_tuning": tuning(model["base_tuning"]),
                "selected_validation": model["selected_validation"],
                "selected_tuning": tuning(model["selected_tuning"]),
                "test": model["test"],
                "test_guardrail": model["test_guardrail"],
            }
            for model in report["models"]
        ],
    }
    if "base_lineage" in report:
        result["base_lineage"] = report["base_lineage"]
    return result


def validate_local_sources(local: list[dict]) -> None:
    if any(item["recipe"] != local[0]["recipe"] for item in local[1:]):
        raise ValueError("local runs used different source inputs")
    if any(item["source_sha256"] != local[0]["source_sha256"] for item in local[1:]):
        raise ValueError("local runs used different source code")
    if any(item.get("base_lineage") != local[0].get("base_lineage") for item in local[1:]):
        raise ValueError("local runs used different replay baseline digests")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("minikube", type=Path)
    parser.add_argument("--additional-local", action="append", type=Path, default=[],
                        help="another completed local preset run")
    args = parser.parse_args()
    local_reports = [latest_report(path) for path in [args.local, *args.additional_local]]
    cluster_report = latest_report(args.minikube)
    local = [summary(report) for report in local_reports]
    right = summary(cluster_report)
    validate_local_sources(local)
    local_binary_hashes = [report["binaries_sha256"] for report in local_reports]
    if any(item != local_binary_hashes[0] for item in local_binary_hashes[1:]):
        raise ValueError("local runs used different executables")
    cluster_binary_hashes = cluster_report["binaries_sha256"]
    models = {}
    for item in local:
        for model in item["models"]:
            if model["name"] in models:
                raise ValueError("duplicate local preset report")
            models[model["name"]] = model
    if set(models) != {model["name"] for model in right["models"]}:
        raise ValueError("local and minikube preset sets differ")
    left = {**local[0], "models": [models[model["name"]] for model in right["models"]]}
    print(f"local aggregate_sha256={digest(left)}")
    print(f"minikube aggregate_sha256={digest(right)}")
    print(f"local_executables_sha256={digest(local_binary_hashes[0])}")
    print(f"minikube_executables_sha256={digest(cluster_binary_hashes)}")
    if left != right:
        print("comparison: mismatch")
        return 1
    print("comparison: equal (models, golden vectors, and aggregate metrics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
