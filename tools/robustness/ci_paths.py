#!/usr/bin/env python3
"""Classify a PR test merge without trusting path text as shell code."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
EVALUATOR = {
    "tools/robustness/cases.py", "tools/robustness/adaptive.py",
    "tools/robustness/search.py", "tools/robustness/run.py",
    "examples/robustness_probe.rs", "src/evasion.rs",
}
CORE = {"Cargo.toml", "Cargo.lock", "rust-toolchain.toml"}
REPLAY_EXAMPLES = {"examples/train.rs", "examples/replay_mine.rs",
                   "examples/fingerprint_corpus.rs", "examples/robustness_probe.rs"}


def classify(paths: set[str]) -> dict[str, bool]:
    """Return the expensive jobs needed for a changed-path set."""
    def embedded(path: str) -> bool:
        return path.startswith("models/") and not path.startswith("models/candidates/")

    def training(path: str) -> bool:
        return path.startswith("tools/train/") and not path.endswith(".md")

    def robustness(path: str) -> bool:
        return (path.startswith("tools/robustness/") and
                (path.endswith(".py") or path.startswith("tools/robustness/baselines/")))

    measure = any(path.startswith("src/") or path.startswith("models/") or
                  path.startswith("tests/data/") or training(path) or
                  robustness(path) or path in CORE | EVALUATOR |
                  {"tests/robustness_collision.rs", ".github/workflows/robustness.yml"}
                  for path in paths)
    overlap = any(path in {"tools/robustness/cases.py", "tools/robustness/overlap.py",
                           "tools/train/models.json"} or
                  (path.startswith("tools/train/") and path.endswith(".py")) or
                  path.startswith("tests/data/") or embedded(path)
                  for path in paths)
    replay = any(path.startswith("src/") or embedded(path) or
                 path.startswith("tests/data/") or training(path) or
                 path in CORE | REPLAY_EXAMPLES | EVALUATOR |
                 {".github/workflows/robustness.yml", ".github/workflows/replay.yml",
                  "tools/robustness/compare.py", "tools/robustness/ci_gate.py",
                  "tools/robustness/ci_replay.py"} or
                 path.startswith("tools/robustness/baselines/replay-")
                 for path in paths)
    return {"measure": measure, "overlap": overlap, "replay": replay}


def changed_paths() -> set[str]:
    parents = subprocess.run(["git", "rev-list", "--parents", "-n", "1", "HEAD"],
                             cwd=ROOT, check=True, capture_output=True).stdout.split()
    if len(parents) != 3:
        raise ValueError("PR checkout must contain both test-merge parents")
    data = subprocess.run(["git", "diff", "--name-only", "-z", "HEAD^1", "HEAD^2", "--"],
                          cwd=ROOT, check=True, capture_output=True).stdout
    return {os.fsdecode(path) for path in data.split(b"\0") if path}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--github-output", type=Path)
    args = parser.parse_args()
    result = classify(changed_paths())
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as stream:
            for name, enabled in result.items():
                stream.write(f"{name}={str(enabled).lower()}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
