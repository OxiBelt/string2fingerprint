#!/usr/bin/env python3
"""Audit exact-byte isolation of the frozen replay qualification cases."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(ROOT / "tools/train"))
import cases
import dataset
import replay

FIXED_SEED = 271
ROTATING_SEED = 202649


def old_cases():
    path = ROOT / "tools/robustness/cases.py"
    spec = importlib.util.spec_from_file_location("old_robustness_cases", path)
    if spec is None or spec.loader is None:
        raise ValueError("current robustness cases are unavailable")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def external_payloads(replay_work: Path, manifest: dict) -> list[bytes] | None:
    path = replay_work / "external-retained.bin"
    if manifest["external"] is None:
        if path.exists():
            raise ValueError("unexpected external corpus in replay work")
        return None
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["external"]["sha256"]:
        raise ValueError("external corpus digest differs from source manifest")
    return [payload for _mask, payload in replay.records(data, max_bytes=512)]


def verified_buffers(replay_work: Path, name: str, candidate_sha: str,
                     run_spec: dict, source_sha: str,
                     binaries_sha: dict[str, str]) -> dict[str, bytes]:
    if set(run_spec["round_buffers_sha256"]) != {"round-1", "round-2", "round-3"}:
        raise ValueError("replay buffer manifest does not cover every round")
    for run in sorted((replay_work / "runs").glob("run-*")):
        if not (run / "replay-report.json").is_file() or not (run / "complete").is_file():
            continue
        if (run / "complete").read_bytes() != b"complete\n":
            continue
        report = json.loads((run / "replay-report.json").read_text())
        if (report.get("source_sha256") != source_sha
                or report.get("binaries_sha256") != binaries_sha):
            continue
        if not any(row["name"] == name and row["selected_sha256"] == candidate_sha
                   for row in report["models"]):
            continue
        model_file = run / "selected" / f"{name}.s2fp"
        if not model_file.is_file() or hashlib.sha256(model_file.read_bytes()).hexdigest() != candidate_sha:
            continue
        buffers = {}
        for round_name, digest in run_spec["round_buffers_sha256"].items():
            path = run / "mined" / name / round_name / "buffer.bin"
            if not path.is_file():
                break
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                break
            buffers[round_name] = data
        if len(buffers) == 3:
            return buffers
    raise ValueError(f"{name} completed replay run or buffers are missing or changed")


def audit(replay_work: Path) -> dict:
    challenge = {case.payload for seed in (FIXED_SEED, ROTATING_SEED)
                 for case in cases.generate("full", seed)}
    if not challenge:
        raise ValueError("qualification suite is empty")
    overlaps = []
    counts = {}

    def scan(source: str, rows) -> None:
        count = 0
        for index, payload in enumerate(rows):
            if payload in challenge:
                overlaps.append({"source": source, "index": index})
            count += 1
        counts[source] = count

    config = json.loads((ROOT / "tools/train/models.json").read_text())
    for name, split in config["data"]["splits"].items():
        scan(name, (payload for payload, _mask in dataset.compose(
            split["seed"], split["count"], config["data"]["join_rate"])))
        if counts[name] != split["count"]:
            raise ValueError(f"{name} split count changed")
    scan("development_attacks", (line.split(b"\t", 1)[-1]
        for line in (ROOT / "tests/data/attacks.tsv").read_bytes().splitlines()))
    scan("development_benign", (ROOT / "tests/data/benign.txt").read_bytes().splitlines())
    older = old_cases()
    for name, seed in (("old_fixed", 17), ("old_rotating_2026_W48", 202648)):
        scan(name, (case.payload for case in older.generate("full", seed)))

    manifest_path = replay_work / "source-manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    frozen = json.loads((HERE / "candidates.json").read_text())
    replay_inputs_path = HERE / "replay_inputs.json"
    expected = json.loads(replay_inputs_path.read_text())
    if (manifest_sha != frozen["source_manifest_sha256"]
            or manifest_sha != expected["source_manifest_sha256"]):
        raise ValueError("replay source manifest differs from frozen inputs")
    eligible = {row["name"]: row["candidate_sha256"] for row in frozen["models"]
                if row["qualification_status"] == "pending_holdout"}
    if set(expected["eligible_replay_runs"]) != set(eligible):
        raise ValueError("eligible replay run set differs from frozen candidates")
    for index, batch in enumerate(manifest["batches"]):
        path = replay_work / batch["path"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != batch["sha256"]:
            raise ValueError("replay source batch digest changed")
        scan(f"replay_source_{index}", (payload for _mask, payload in replay.records(data, max_bytes=256)))
    for name in ("clean", "val", "test"):
        path = replay_work / f"{name}.bin"
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected["corpora_sha256"][name]:
            raise ValueError(f"{name} corpus digest differs from frozen inputs")
        if name == "clean":
            scan(name, (payload for _mask, payload in replay.records(data)))
    external = external_payloads(replay_work, manifest)
    if external is not None:
        scan("external-retained", external)

    for name, candidate_sha in eligible.items():
        run_spec = expected["eligible_replay_runs"][name]
        if run_spec["candidate_sha256"] != candidate_sha:
            raise ValueError(f"{name} replay input manifest differs from candidate freeze")
        buffers = verified_buffers(replay_work, name, candidate_sha,
                                   run_spec, expected["source_sha256"],
                                   expected["binaries_sha256"])
        for round_name, data in sorted(buffers.items()):
            scan(f"replay_{name}_{round_name}",
                 (payload for _mask, payload in replay.records(data, max_bytes=512)))
    return {"schema_version": 1, "qualification_source_sha256": hashlib.sha256(
        (HERE / "cases.py").read_bytes()).hexdigest(),
        "replay_source_manifest_sha256": manifest_sha,
        "replay_inputs_sha256": hashlib.sha256(replay_inputs_path.read_bytes()).hexdigest(),
        "seeds": {"fixed": FIXED_SEED, "rotating": ROTATING_SEED},
        "unique_qualification_payloads": len(challenge), "source_counts": counts,
        "overlap_count": len(overlaps), "overlaps": overlaps}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replay-work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        out = args.out.resolve()
        if out == ROOT or ROOT in out.parents:
            raise ValueError("--out must be outside the checkout")
        result = audit(args.replay_work)
        out.mkdir(parents=True, exist_ok=True)
        (out / "overlap.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    except (OSError, ValueError, KeyError) as error:
        print(f"qualification overlap: {error}", file=sys.stderr)
        return 1
    print(f"qualification overlap: checked {sum(result['source_counts'].values())} records; "
          f"{result['overlap_count']} exact matches")
    return int(result["overlap_count"] != 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
