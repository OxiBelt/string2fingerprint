#!/usr/bin/env python3
"""Mine and replay model-guided training failures for embedded presets.

This command writes candidates and aggregate reports outside the checkout. It
does not install models: promotion requires the separate final holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import subprocess
import sys
import tomllib
from pathlib import Path

import dataset
import install_replay
import model_reference
import replay_sources

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRESETS = {"default": 128, "compact": 128, "large": 128, "strict": 192}
CATEGORIES = (
    "malformed", "obfuscation", "sql_injection", "markup_injection",
    "path_traversal", "command_injection", "template_injection", "header_injection",
)
MASKS = {name: 1 << index for index, name in enumerate(CATEGORIES)}
RECORD = struct.Struct("<IB")
BASELINES = HERE / "baselines"
TUNING_WEEK = "2026-W48"


def evaluation_payloads(work: Path) -> set[bytes]:
    excluded = {payload for name in ("val", "test")
                for _mask, payload in records((work / f"{name}.bin").read_bytes())}
    for name, suffix in (("attacks", ".tsv"), ("benign", ".txt")):
        for line in (ROOT / "tests/data" / f"{name}{suffix}").read_bytes().splitlines():
            excluded.add(line.split(b"\t", 1)[-1] if name == "attacks" else line)
    sys.path.insert(0, str(ROOT / "tools/robustness"))
    import cases  # local independent suite, used for tuning in this recipe
    for seed in (17, 202648):
        excluded.update(case.payload for case in cases.generate("full", seed))
    return excluded


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_sha256() -> str:
    """Identify the code and fixed inputs that determine replay results."""
    sources = [ROOT / name for name in ("Cargo.toml", "Cargo.lock", "rust-toolchain.toml",
        "tools/train/models.json", "tests/data/attacks.tsv", "tests/data/benign.txt")]
    sources += sorted((ROOT / "src").rglob("*.rs"))
    sources += [ROOT / "examples" / f"{name}.rs" for name in
                ("train", "replay_mine", "robustness_probe", "fingerprint_corpus", "model_info")]
    sources += [HERE / f"{name}.py" for name in
                ("adversarial", "attacks", "benign", "corpus", "dataset", "formats",
                 "obfuscation", "replay", "replay_sources", "model_reference")]
    sources += sorted((HERE / "baselines").glob("*.s2fp"))
    sources += [ROOT / "tools/robustness" / f"{name}.py" for name in
                ("adaptive", "cases", "run", "search")]
    digest = hashlib.sha256()
    for path in sorted(sources):
        digest.update(str(path.relative_to(ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run(command: list[str], *, stdout=None) -> subprocess.CompletedProcess:
    result = subprocess.run(command, cwd=ROOT, stdout=stdout or subprocess.PIPE,
                            stderr=subprocess.PIPE, check=False)
    if result.returncode:
        # Tools report fixed error kinds and aggregate progress, never samples.
        message = result.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"{Path(command[0]).name} failed ({result.returncode}): {message}")
    return result


def binaries(path: Path | None) -> Path:
    if path is not None:
        path = path.resolve(strict=True)
        for name in ("train", "replay_mine", "robustness_probe", "fingerprint_corpus", "model_info"):
            if not (path / name).is_file():
                raise ValueError(f"missing binary {name} in --binaries")
        return path
    metadata = json.loads(run(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"]).stdout)
    run(["cargo", "build", "--release", "--locked", "--features", "train,evasion",
         "--example", "train", "--example", "replay_mine", "--example", "robustness_probe",
         "--example", "fingerprint_corpus", "--example", "model_info"])
    return Path(metadata["target_directory"]) / "release" / "examples"


def restated_baselines(work: Path, tools: Path) -> dict[str, dict[str, str]]:
    """Verify frozen model bytes and restate run-local copies for this library."""
    manifest = json.loads((BASELINES / "manifest.json").read_text())
    frozen_models = {}
    for name in PRESETS:
        frozen = BASELINES / f"{name}.s2fp"
        frozen_digest = sha256(frozen.read_bytes())
        if frozen_digest != manifest["models"][name]:
            raise ValueError(f"frozen base model {name} digest mismatch")
        frozen_models[name] = (frozen, frozen_digest)
    version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
    requirement = f"^{version}"
    active_dir = work / "active-bases"
    active_dir.mkdir()
    lineage = {}
    for name in PRESETS:
        frozen, frozen_digest = frozen_models[name]
        active = active_dir / f"{name}.s2fp"
        run([str(tools / "model_info"), "--library-requirement", requirement,
             "--out", str(active), str(frozen)])
        lineage[name] = {"frozen_sha256": frozen_digest,
                         "active_sha256": sha256(active.read_bytes()),
                         "library_requirement": requirement}
    return lineage


def iter_records(data: bytes, *, max_bytes: int = 65536,
                 max_records: int = 1_000_000):
    offset = 0
    count = 0
    while offset < len(data):
        if count == max_records:
            raise ValueError("corpus record count exceeds limit")
        if offset + RECORD.size > len(data):
            raise ValueError("truncated corpus header")
        length, mask = RECORD.unpack_from(data, offset)
        offset += RECORD.size
        if length > max_bytes or offset + length > len(data):
            raise ValueError("truncated or oversized corpus record")
        yield mask, data[offset:offset + length]
        offset += length
        count += 1


def records(data: bytes, *, max_bytes: int = 65536,
            max_records: int = 1_000_000) -> list[tuple[int, bytes]]:
    return list(iter_records(data, max_bytes=max_bytes, max_records=max_records))


def read_external_bytes(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(replay_sources.MAX_EXTERNAL_BYTES + 1)
    if len(data) > replay_sources.MAX_EXTERNAL_BYTES:
        raise ValueError("external source exceeds size limit")
    return data


def encode(rows: list[tuple[int, bytes]]) -> bytes:
    return b"".join(RECORD.pack(len(payload), mask) + payload for mask, payload in rows)


def corpus_digest(rows) -> str:
    digest = hashlib.sha256()
    for payload, mask in rows:
        digest.update(RECORD.pack(len(payload), mask & 0xFF))
        digest.update(payload)
    return digest.hexdigest()


def prepare(work: Path, smoke: bool, external_corpus: Path | None,
            external_manifest: Path | None, prepared: bool) -> dict:
    settings = ({"seed": 11, "count": 10000, "rounds": 1, "anchors_per_category": 4,
                 "clean": 512, "val": 128, "test": 128, "budget": 32}
                if smoke else
                {"seed": 11, "count": 300000, "rounds": 3, "anchors_per_category": 2048,
                 "clean": 100000, "val": 60000, "test": 60000, "budget": 2000})
    manifest_path = work / "source-manifest.json"
    if prepared:
        manifest = json.loads(manifest_path.read_text())
        if manifest["synthetic"]["seed"] != settings["seed"] or manifest["synthetic"]["count"] != settings["count"]:
            raise ValueError("prepared source settings differ")
        if sum(row["count"] for row in manifest["batches"]) != 6 * settings["rounds"] * settings["anchors_per_category"]:
            raise ValueError("prepared source batch counts differ")
        for row in manifest["batches"]:
            if sha256((work / row["path"]).read_bytes()) != row["sha256"]:
                raise ValueError("prepared source digest mismatch")
        for name in ("clean", "val", "test"):
            if not (work / f"{name}.bin").is_file():
                raise ValueError(f"prepared {name} corpus is missing")
        for name, seed in (("val", 2), ("test", 3)):
            expected_digest = corpus_digest(dataset.compose(seed, settings[name], 0.35))
            if sha256((work / f"{name}.bin").read_bytes()) != expected_digest:
                raise ValueError(f"prepared {name} corpus differs from its deterministic split")
        if manifest["external"] is None and (work / "external-retained.bin").exists():
            raise ValueError("prepared work contains an undeclared external corpus")
        if manifest["external"] is not None:
            if sha256(read_external_bytes(work / "external-retained.bin")) != manifest["external"]["sha256"]:
                raise ValueError("prepared external source digest mismatch")
        excluded = evaluation_payloads(work)
        clean_expected = corpus_digest((payload, mask)
            for payload, mask in dataset.compose(1, settings["clean"], 0.35)
            if payload not in excluded)
        if sha256((work / "clean.bin").read_bytes()) != clean_expected:
            raise ValueError("prepared clean corpus differs from its deterministic split")
        if any(payload in excluded for row in manifest["batches"]
               for _mask, payload in records((work / row["path"]).read_bytes())):
            raise ValueError("prepared source overlaps evaluation data")
        if any(payload in excluded for _mask, payload in records((work / "clean.bin").read_bytes())):
            raise ValueError("prepared clean corpus overlaps evaluation data")
        if manifest["external"] is not None and any(
                payload in excluded for _mask, payload in iter_records(
                    read_external_bytes(work / "external-retained.bin"), max_bytes=512,
                    max_records=replay_sources.MAX_EXTERNAL_RECORDS)):
            raise ValueError("prepared external source overlaps evaluation data")
    else:
        if any(work.iterdir()):
            raise ValueError("--work must be empty without --prepared")
        for name, seed in (("val", 2), ("test", 3)):
            dataset.corpus.write_corpus(str(work / f"{name}.bin"),
                                        dataset.compose(seed, settings[name], 0.35))
        excluded = evaluation_payloads(work)
        clean = [(payload, mask) for payload, mask in dataset.compose(1, settings["clean"], 0.35)
                 if payload not in excluded]
        dataset.corpus.write_corpus(str(work / "clean.bin"), clean)
        external_bytes = None
        if external_corpus is not None:
            external_bytes = read_external_bytes(external_corpus)
            if any(payload in excluded for _mask, payload in iter_records(
                    external_bytes, max_bytes=512,
                    max_records=replay_sources.MAX_EXTERNAL_RECORDS)):
                raise ValueError("external source overlaps evaluation data")
        manifest = replay_sources.prepare_sources(
            work, seed=settings["seed"], count=settings["count"],
            rounds=settings["rounds"], anchors_per_category=settings["anchors_per_category"],
            external_corpus=external_corpus, external_manifest=external_manifest,
            excluded_payloads=excluded,
        )
        if external_bytes is not None:
            if sha256(external_bytes) != manifest["external"]["sha256"]:
                raise ValueError("external source changed during preparation")
            (work / "external-retained.bin").write_bytes(external_bytes)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return {"settings": settings, "sources": manifest,
            "corpora": {name: sha256((work / f"{name}.bin").read_bytes())
                        for name in ("clean", "val", "test")}}


def thresholds(work: Path, name: str) -> Path:
    path = work / f"{name}.thresholds"
    path.write_bytes(struct.pack("<8H", *([PRESETS[name]] * 8)))
    return path


def score_corpus(probe: Path, model: Path, threshold_file: Path, corpus: Path) -> tuple[dict, list[bool]]:
    rows = records(corpus.read_bytes())
    result = run([str(probe), "--corpus", str(corpus), "--model", str(model),
                  "--thresholds", str(threshold_file), "--mode", "score"])
    lines = result.stdout.decode("ascii").splitlines()
    if len(lines) != len(rows):
        raise ValueError("probe score count differs from corpus")
    threshold = int.from_bytes(threshold_file.read_bytes()[:2], "little")
    positives = [0] * 8
    found = [0] * 8
    benign = 0
    benign_flags = 0
    missed = []
    for index, (line, (label, _payload)) in enumerate(zip(lines, rows)):
        fields = line.split("\t")
        if len(fields) != 5 or int(fields[0]) != index or int(fields[1]) != label:
            raise ValueError("probe score row differs from corpus")
        scores = [int(value) for value in fields[2].split(",")]
        if len(scores) != 8 or any(not 0 <= score <= 255 for score in scores):
            raise ValueError("probe returned invalid scores")
        flagged = sum(1 << bit for bit, score in enumerate(scores) if score >= threshold)
        if flagged != int(fields[3]):
            raise ValueError("probe flags disagree with scores")
        if label == 0:
            benign += 1
            benign_flags += int(flagged != 0)
        for bit in range(8):
            if label & (1 << bit):
                positives[bit] += 1
                found[bit] += int(scores[bit] >= threshold)
        missed.append(bool(label and not flagged & label))
    return {"samples": len(rows), "benign": benign,
            "benign_any_fpr": benign_flags / benign if benign else None,
            "recall": {name: found[bit] / positives[bit] if positives[bit] else None
                       for bit, name in enumerate(CATEGORIES)},
            "positives": dict(zip(CATEGORIES, positives))}, missed


def within_guardrail(candidate: dict, base: dict) -> bool:
    if candidate["benign_any_fpr"] is None or base["benign_any_fpr"] is None:
        return False
    if candidate["benign_any_fpr"] > base["benign_any_fpr"] + 0.002:
        return False
    return all(candidate["recall"][name] is None or base["recall"][name] is None
               or candidate["recall"][name] >= base["recall"][name] - 0.02
               for name in CATEGORIES)


def tuning_report(probe: Path, model: Path, threshold_file: Path, output: Path, smoke: bool) -> dict:
    command = [sys.executable, "-B", str(ROOT / "tools/robustness/run.py"),
               "--profile", "smoke" if smoke else "full", "--out", str(output),
               "--probe", str(probe), "--model", str(model), "--thresholds", str(threshold_file)]
    if not smoke:
        command.extend(["--week", TUNING_WEEK])
    run(command)
    report = json.loads((output / "report.json").read_text())
    measurement = {key: value for key, value in report.items() if key != "source"}
    cohorts = report["models"][0]["cohorts"]
    by_mode = {}
    for mode in ("spelling", "words", "context"):
        by_mode[mode] = sum(row["total"] - row["initially_flagged"] + row["fully_unflagged"]
                            for cohort in cohorts for row in cohort["attack_search"] if row["mode"] == mode)
    return {"effective_escapes": sum(by_mode.values()), "by_mode": by_mode,
            "report_sha256": sha256((output / "report.json").read_bytes()),
            "measurement_sha256": sha256(json.dumps(measurement, sort_keys=True,
                separators=(",", ":")).encode("utf-8"))}


def source_batches(manifest: dict, round_number: int, category: str) -> list[dict]:
    return [row for row in manifest["batches"] if row["round"] == round_number and row["category"] == category]


def add_failure(buffer: dict[bytes, int], mask: int, payload: bytes,
                excluded: set[bytes], summary: dict) -> bool:
    if payload in excluded:
        summary["overlap_rejected"] += 1
        return False
    if payload in buffer:
        if buffer[payload] != mask:
            summary["conflicts"] += 1
        return False
    buffer[payload] = mask
    summary["added"] += 1
    return True


def mine_round(work: Path, result_root: Path, tools: Path, model: Path, threshold_file: Path, source: dict,
               name: str, round_number: int, budget: int, current: dict[bytes, int],
               excluded: set[bytes]) -> tuple[dict[bytes, int], dict]:
    root = result_root / "mined" / name / f"round-{round_number}"
    root.mkdir(parents=True, exist_ok=True)
    new = dict(current)
    summary = {"round": round_number, "groups": [], "added": 0, "conflicts": 0,
               "overlap_rejected": 0}
    threshold = PRESETS[name]
    for category in CATEGORIES[2:]:
        batches = source_batches(source, round_number, category)
        originals = []
        for batch in batches:
            originals.extend(records((work / batch["path"]).read_bytes(), max_bytes=256))
        missed = []
        for batch in batches:
            corpus = work / batch["path"]
            _metrics, missed_flags = score_corpus(tools / "robustness_probe", model, threshold_file, corpus)
            for (mask, payload), is_missed in zip(records(corpus.read_bytes(), max_bytes=256), missed_flags):
                if is_missed:
                    missed.append((mask, payload))
        for mask, payload in missed[:256]:
            add_failure(new, mask, payload, excluded, summary)
        source_payloads = {payload for _mask, payload in originals}
        for mode in ("spelling", "words", "context"):
            quota = 256
            for batch in batches:
                if mode == "context" and batch["carrier"] == "other":
                    continue
                stem = f"{category}-{mode}-{batch['carrier']}"
                out_dir = root / stem
                output = out_dir / "replay.bin"
                stats = out_dir / "stats.json"
                seed_bytes = f"{sha256(model.read_bytes())}:{round_number}:{stem}:{batch['sha256']}".encode("ascii")
                seed = int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "little")
                run([str(tools / "replay_mine"), "--corpus", str(work / batch["path"]),
                     "--model", str(model), "--threshold", str(threshold),
                     "--category", category, "--mode", mode, "--carrier", batch["carrier"],
                     "--seed", str(seed), "--budget", str(budget),
                     "--out-dir", str(out_dir)])
                if (out_dir / "complete").read_bytes() != b"complete\n":
                    raise ValueError("miner output is incomplete")
                counters = json.loads(stats.read_text())
                rows = records(output.read_bytes(), max_bytes=512)
                if counters["written"] != len(rows):
                    raise ValueError("miner record count differs from output")
                summary["groups"].append({"category": category, "mode": mode, "carrier": batch["carrier"],
                                           "source_sha256": batch["sha256"], "output_sha256": sha256(output.read_bytes()),
                                           **counters})
                for mask, payload in rows:
                    if quota == 0:
                        break
                    if payload in source_payloads:
                        continue
                    if add_failure(new, mask, payload, excluded, summary):
                        quota -= 1
    if len(new) > 20000:
        raise ValueError("replay buffer exceeds its 20,000-record limit")
    return new, summary


def train_candidate(work: Path, result_root: Path, tools: Path, base: Path, name: str, round_number: int,
                    weight: int, originals: list[Path], replay: Path) -> Path:
    candidate = result_root / "candidates" / f"{name}-r{round_number}-w{weight}.s2fp"
    candidate.parent.mkdir(parents=True, exist_ok=True)
    command = [str(tools / "train"), "--base", str(base), "--corpus", str(work / "clean.bin")]
    if (work / "external-retained.bin").is_file():
        command.extend(["--corpus", str(work / "external-retained.bin")])
    command.extend(["--weight", "0.1"])
    for source in originals:
        command.extend(["--corpus", str(source)])
    command.extend(["--weight", str(weight), "--corpus", str(replay),
                    "--test-corpus", str(work / "val.bin"), "--out", str(candidate),
                    "--epochs", "6", "--quantized-epochs", "6", "--batch-size", "64",
                    "--learning-rate", "0.0002", "--weight-decay", "0", "--input-dropout", "0", "--seed", "1"])
    if name == "strict":
        command.extend(["--benign-weight", "4"])
    result = run(command)
    candidate.with_suffix(".log").write_bytes(result.stderr)
    return candidate


def golden_vectors(work: Path, result_root: Path, tools: Path, model: Path, name: str) -> dict:
    feature_path = result_root / "test.x"
    run([str(tools / "fingerprint_corpus"), str(work / "test.bin"),
         str(feature_path), str(result_root / "test.y")])
    features = feature_path.read_bytes()
    if len(features) % model_reference.FINGERPRINT_LEN:
        raise ValueError("test feature file has a partial row")
    count = len(features) // model_reference.FINGERPRINT_LEN
    if count < 64:
        raise ValueError("test feature file has fewer than 64 rows")
    rows = sorted(random.Random(1).sample(range(count), 64))
    selected = b"".join(features[index * model_reference.FINGERPRINT_LEN:
                                  (index + 1) * model_reference.FINGERPRINT_LEN]
                        for index in rows)
    path = result_root / "selected" / f"{name}.golden"
    path.write_bytes(model_reference.generate_golden(model_reference.parse_model(model.read_bytes()), selected))
    return {"path": str(path.relative_to(result_root)), "sha256": sha256(path.read_bytes()), "rows": rows}


def select_model(work: Path, result_root: Path, tools: Path, source: dict, name: str, settings: dict, smoke: bool,
                 base: Path, lineage: dict[str, str]) -> dict:
    threshold_file = thresholds(result_root, name)
    base_val, _ = score_corpus(tools / "robustness_probe", base, threshold_file, work / "val.bin")
    baseline_tuning = tuning_report(tools / "robustness_probe", base, threshold_file,
                                    result_root / "tuning" / name / "base", smoke)
    selected = base
    selected_val = base_val
    selected_tuning = baseline_tuning
    buffer: dict[bytes, int] = {}
    trials = []
    excluded = evaluation_payloads(work)
    for round_number in range(1, settings["rounds"] + 1):
        buffer, mining = mine_round(work, result_root, tools, selected, threshold_file, source, name,
                                     round_number, settings["budget"], buffer, excluded)
        replay = result_root / "mined" / name / f"round-{round_number}" / "buffer.bin"
        replay.write_bytes(encode([(mask, payload) for payload, mask in buffer.items()]))
        originals = [work / batch["path"] for batch in source["batches"] if batch["round"] <= round_number]
        candidates = []
        for weight in (1, 2):
            candidate = train_candidate(work, result_root, tools, selected, name, round_number, weight, originals, replay)
            val, _ = score_corpus(tools / "robustness_probe", candidate, threshold_file, work / "val.bin")
            trial = {"round": round_number, "weight": weight, "sha256": sha256(candidate.read_bytes()),
                     "path": str(candidate.relative_to(result_root)), "validation": val,
                     "guardrail": within_guardrail(val, base_val)}
            if trial["guardrail"]:
                tuning = tuning_report(tools / "robustness_probe", candidate, threshold_file,
                                       result_root / "tuning" / name / f"round-{round_number}-weight-{weight}", smoke)
                trial["tuning"] = tuning
                candidates.append((candidate, val, tuning, trial))
            trials.append(trial)
        if candidates:
            candidate, val, tuning, _ = min(candidates,
                key=lambda entry: (entry[2]["effective_escapes"], entry[1]["benign_any_fpr"], entry[3]["weight"]))
            if (tuning["effective_escapes"], val["benign_any_fpr"]) < (selected_tuning["effective_escapes"], selected_val["benign_any_fpr"]):
                selected, selected_val, selected_tuning = candidate, val, tuning
        mining["buffer_records"] = len(buffer)
        trials.append({"mining": mining})
    output = result_root / "selected" / f"{name}.s2fp"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(selected.read_bytes())
    golden = golden_vectors(work, result_root, tools, output, name)
    test, _ = score_corpus(tools / "robustness_probe", output, threshold_file, work / "test.bin")
    return {"name": name, "base_sha256": sha256(base.read_bytes()), "base_lineage": lineage,
            "selected_sha256": sha256(output.read_bytes()),
            "selected_path": str(output.relative_to(result_root)), "base_validation": base_val,
            "base_tuning": baseline_tuning, "selected_validation": selected_val,
            "selected_tuning": selected_tuning, "test": test,
            "test_guardrail": within_guardrail(test, score_corpus(tools / "robustness_probe", base, threshold_file, work / "test.bin")[0]),
            "golden": golden, "trials": trials}


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, help="new directory outside the repository")
    parser.add_argument("--only", nargs="+", choices=PRESETS)
    parser.add_argument("--install", action="store_true", help="install one recorded qualified candidate")
    parser.add_argument("--from-run", type=Path, help="completed frozen replay run for --install")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--prepared", action="store_true", help="verify and reuse pre-generated corpora")
    parser.add_argument("--binaries", type=Path, help="directory with release example executables")
    parser.add_argument("--external-corpus", type=Path)
    parser.add_argument("--external-manifest", type=Path)
    args = parser.parse_args(argv)
    if args.install:
        if (args.work is not None or args.smoke or args.prepared or args.binaries is not None
                or args.external_corpus is not None or args.external_manifest is not None
                or args.from_run is None or args.only is None or len(args.only) != 1):
            parser.error("--install needs --from-run and --only NAME; omit training options")
        try:
            install_replay.install(args.only[0], args.from_run)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            print(f"replay install: {error}", file=sys.stderr)
            return 1
        print(f"installed models/{args.only[0]}.s2fp and .golden", file=sys.stderr)
        return 0
    if args.work is None or args.from_run is not None:
        parser.error("training needs --work and does not use --from-run")
    work = args.work.resolve()
    if work == ROOT or ROOT in work.parents:
        parser.error("--work must be outside the repository")
    if (args.external_corpus is None) != (args.external_manifest is None):
        parser.error("--external-corpus and --external-manifest must be supplied together")
    if args.prepared and args.external_corpus is not None:
        parser.error("external sources are already recorded in prepared inputs")
    work.mkdir(parents=True, exist_ok=True)
    try:
        tools = binaries(args.binaries)
        prepared = prepare(work, args.smoke, args.external_corpus, args.external_manifest, args.prepared)
        runs = work / "runs"
        runs.mkdir(exist_ok=True)
        for attempt in range(1, 1000):
            result_root = runs / f"run-{attempt:03d}"
            try:
                result_root.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise ValueError("too many replay attempts in work directory")
        lineage = restated_baselines(result_root, tools)
        report = {"schema_version": 1, "recipe": prepared,
                  "source_sha256": source_sha256(),
                  "binaries_sha256": {name: sha256((tools / name).read_bytes()) for name in
                    ("train", "replay_mine", "robustness_probe", "fingerprint_corpus", "model_info")},
                  "base_lineage": lineage, "models": []}
        for name in dict.fromkeys(args.only or PRESETS):
            print(f"replay: training {name}", file=sys.stderr, flush=True)
            result = select_model(work, result_root, tools, prepared["sources"], name, prepared["settings"], args.smoke,
                                  result_root / "active-bases" / f"{name}.s2fp", lineage[name])
            report["models"].append(result)
            print(f"replay: {name} selected {result['selected_sha256']}", file=sys.stderr, flush=True)
        (result_root / "replay-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        (result_root / "complete").write_text("complete\n")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"replay: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
