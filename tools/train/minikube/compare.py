#!/usr/bin/env python3
"""Compare local and minikube replay outputs without printing sample data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def latest_report(work: Path) -> dict:
    if (work / "replay-report.json").is_file():
        run = work
    else:
        runs = sorted(work.glob("runs/run-*"))
        if not runs:
            raise ValueError(f"no replay run under {work}")
        run = runs[-1]
    if (run / "complete").read_bytes() != b"complete\n":
        raise ValueError(f"replay run is incomplete under {work}")
    report_path = run / "replay-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for model in report["models"]:
        if hashlib.sha256((run / model["selected_path"]).read_bytes()).hexdigest() != model["selected_sha256"]:
            raise ValueError(f"selected model digest mismatch under {work}")
        golden = model["golden"]
        if hashlib.sha256((run / golden["path"]).read_bytes()).hexdigest() != golden["sha256"]:
            raise ValueError(f"golden digest mismatch under {work}")
    return report


def summary(report: dict) -> dict:
    def tuning(value: dict) -> dict:
        return {"effective_escapes": value["effective_escapes"], "by_mode": value["by_mode"]}

    return {
        "schema_version": report["schema_version"],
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("minikube", type=Path)
    parser.add_argument("--additional-local", action="append", type=Path, default=[],
                        help="another completed local preset run")
    args = parser.parse_args()
    local = [summary(latest_report(path)) for path in [args.local, *args.additional_local]]
    right = summary(latest_report(args.minikube))
    if any(item["recipe"] != local[0]["recipe"] for item in local[1:]):
        raise ValueError("local runs used different source inputs")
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
    if left != right:
        print("comparison: mismatch")
        return 1
    print("comparison: equal (models, golden vectors, and aggregate metrics)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
