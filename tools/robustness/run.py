#!/usr/bin/env python3
"""Score the independent synthetic robustness suite without publishing inputs.

Build the Rust probe with the pinned toolchain before running this script::

    cargo build --release --locked --features evasion --example robustness_probe
    python3 -B tools/robustness/run.py --profile smoke --out /tmp/s2fp-robustness

Only aggregate JSON and Markdown are written to ``--out``. The binary corpus,
which can contain control bytes and synthetic attack examples, stays in a
temporary directory that is removed when the run ends.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import adaptive
import cases


ROOT = Path(__file__).resolve().parents[2]
PRESETS = {"fast": ("compact", 128), "balanced": ("default", 128),
           "thorough": ("large", 128), "strict": ("strict", 192)}
CATEGORIES = ("malformed", "obfuscation", "sql_injection", "markup_injection",
              "path_traversal", "command_injection", "template_injection", "header_injection")
SCHEMA_VERSION = 2
SUITE_VERSION = 1
FIXED_SEED = 17
MAX_MODEL_FILE_BYTES = 4 * 1024 * 1024
EVALUATION_FILES = ("tools/robustness/cases.py", "tools/robustness/adaptive.py",
                    "tools/robustness/search.py", "tools/robustness/run.py",
                    "examples/robustness_probe.rs", "src/evasion.rs")


def evaluation_digest() -> str:
    """Hash the named evaluation implementation with unambiguous path framing."""
    digest = hashlib.sha256()
    for name in EVALUATION_FILES:
        data = (ROOT / name).read_bytes()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()

def week_seed(week: str) -> int:
    """Return a reproducible seed for an ISO week in UTC."""
    try:
        year_text, week_text = week.split("-W", 1)
        year, number = int(year_text), int(week_text)
        if f"{year:04d}-W{number:02d}" != week:
            raise ValueError
        dt.date.fromisocalendar(year, number, 1)
    except (ValueError, TypeError) as error:
        raise ValueError("week must be a valid ISO week such as 2026-W48") from error
    return year * 100 + number


def default_week() -> str:
    year, week, _ = dt.datetime.now(dt.timezone.utc).isocalendar()
    return f"{year:04d}-W{week:02d}"


def git_output(*arguments: str) -> bytes:
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True,
                          capture_output=True).stdout


def source_state() -> dict:
    """Identify both HEAD and any measured working-tree changes by digest."""
    revisions = git_output("rev-list", "--parents", "-n", "1", "HEAD").decode("ascii").split()
    if not revisions or any(len(value) != 40 or any(character not in "0123456789abcdef" for character in value)
                            for value in revisions):
        raise ValueError("Git did not return a valid source revision")
    head, *parents = revisions
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request" and len(parents) != 2:
        raise ValueError("pull request checkout must include both test-merge parents")
    if os.environ.get("GITHUB_ACTIONS") == "true" and not parents:
        raise ValueError("GitHub checkout must include its parent commits")
    tracked = git_output("diff", "HEAD", "--binary", "--")
    untracked = [name for name in git_output("ls-files", "--others", "--exclude-standard", "-z").split(b"\0") if name]
    if not tracked and not untracked:
        return {"commit": head, "parents": parents, "clean": True, "worktree_sha256": None}
    digest = hashlib.sha256()
    digest.update(b"tracked\0")
    digest.update(tracked)
    for name in sorted(untracked):
        path = ROOT / os.fsdecode(name)
        digest.update(b"untracked\0")
        digest.update(name)
        digest.update(b"\0")
        if path.is_symlink():
            digest.update(os.fsencode(os.readlink(path)))
        elif path.is_file():
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(65536), b""):
                    digest.update(chunk)
        else:
            raise ValueError("an untracked source path changed during measurement")
    return {"commit": head, "parents": parents, "clean": False, "worktree_sha256": digest.hexdigest()}


def read_bounded(path: Path, limit: int) -> bytes:
    """Read at most limit+1 bytes before deciding whether a file is valid."""
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("input file too large")
    return data


def detector_specs(model: Path | None, thresholds: Path | None) -> list[dict]:
    if (model is None) != (thresholds is None):
        raise ValueError("--model and --thresholds must be supplied together")
    if model is not None:
        model_bytes = read_bounded(model, MAX_MODEL_FILE_BYTES)
        threshold_bytes = read_bounded(thresholds, 16)
        if len(threshold_bytes) != 16:
            raise ValueError("threshold file must be exactly 16 bytes")
        values = [int.from_bytes(threshold_bytes[i:i + 2], "little") for i in range(0, 16, 2)]
        if any(value > 256 for value in values):
            raise ValueError("threshold file contains a value above 256")
        return [{"name": "custom", "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
                 "thresholds": values, "arguments": ["--model", str(model), "--thresholds", str(thresholds)]}]
    return [{"name": preset,
             "model_sha256": hashlib.sha256(read_bounded(ROOT / "models" / f"{name}.s2fp", MAX_MODEL_FILE_BYTES)).hexdigest(),
             "thresholds": [threshold] * len(CATEGORIES),
             "arguments": ["--preset", preset]}
            for preset, (name, threshold) in PRESETS.items()]


def score_rows(probe: Path, corpus: Path, spec: dict, expected: list[cases.Case]) -> tuple[list[dict], str]:
    command = [str(probe), "--corpus", str(corpus), *spec["arguments"], "--mode", "score"]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    stderr = result.stderr.strip().splitlines()
    if len(stderr) != 1 or not stderr[0].startswith("backend="):
        raise ValueError("probe did not identify its backend")
    backend = stderr[0].removeprefix("backend=")
    if not backend or any(character.isspace() for character in backend):
        raise ValueError("probe returned an invalid backend name")
    lines = result.stdout.splitlines()
    if len(lines) != len(expected):
        raise ValueError("probe returned an unexpected number of score rows")
    parsed = []
    thresholds = spec["thresholds"]
    for index, (line, case) in enumerate(zip(lines, expected)):
        fields = line.split("\t")
        if len(fields) != 5:
            raise ValueError(f"probe score row {index} has the wrong number of fields")
        row_index, labels, scores_text, flagged, field_flagged = fields
        scores = [int(value) for value in scores_text.split(",")]
        if (int(row_index) != index or int(labels) != case.labels or len(scores) != 8
                or any(not 0 <= value <= 255 for value in scores)):
            raise ValueError(f"probe score row {index} does not match the corpus")
        computed = sum(1 << offset for offset, (score, threshold) in enumerate(zip(scores, thresholds))
                       if score >= threshold)
        if int(flagged) != computed or not 0 <= int(field_flagged) <= 255:
            raise ValueError(f"probe score row {index} has inconsistent flags")
        parsed.append({"scores": scores, "flags": computed, "field_flags": int(field_flagged)})
    return parsed, backend


def static_rows(challenge: list[cases.Case], scored: list[dict]) -> list[dict]:
    """Count every case once within its cohort, family, category and view."""
    rows: dict[tuple[str, str, str, str], dict] = {}
    for case, result in zip(challenge, scored):
        category = CATEGORIES[case.labels.bit_length() - 1] if case.labels and case.labels.bit_count() == 1 else "multiple"
        if case.labels == 0:
            category = "benign"
        key = (case.family, category, case.view, case.kind)
        row = rows.setdefault(key, {"family": case.family, "category": category,
                                    "view": case.view, "kind": case.kind, "total": 0,
                                    "labeled_flagged": 0, "any_flagged": 0, "fields_any_flagged": 0})
        row["total"] += 1
        row["labeled_flagged"] += int(bool(result["flags"] & case.labels))
        row["any_flagged"] += int(bool(result["flags"]))
        row["fields_any_flagged"] += int(bool(result["field_flags"]))
    return [rows[key] for key in sorted(rows)]


def encoded_pair_rows(challenge: list[cases.Case], scored: list[dict]) -> list[dict]:
    """Keep raw, decoded, and caller-combined encoded views separate."""
    anchors = {case.id: result for case, result in zip(challenge, scored)
               if case.kind == "attack_anchor"}
    rows: dict[tuple[str, str], dict] = {}
    for case, result in zip(challenge, scored):
        if case.view != "raw" or not case.family.startswith("e3_"):
            continue
        decoded = anchors.get(case.origin)
        if decoded is None:
            raise ValueError("an encoded case has no decoded anchor")
        category = CATEGORIES[case.labels.bit_length() - 1]
        key = (case.family, category)
        row = rows.setdefault(key, {"family": case.family, "category": category, "total": 0,
                                    "raw_labeled": 0, "decoded_labeled": 0, "combined_labeled": 0,
                                    "raw_any": 0, "decoded_any": 0, "combined_any": 0})
        row["total"] += 1
        bit = case.labels
        for name, flags in (("raw", result["flags"]), ("decoded", decoded["flags"]),
                            ("combined", result["flags"] | decoded["flags"])):
            row[f"{name}_labeled"] += int(bool(flags & bit))
            row[f"{name}_any"] += int(bool(flags))
    return [rows[key] for key in sorted(rows)]


def field_pair_rows(challenge: list[cases.Case], scored: list[dict]) -> list[dict]:
    """Compare E5's joined value, whole query and separated field views."""
    by_id = {case.id: result for case, result in zip(challenge, scored)}
    anchors = {case.id: case for case in challenge if case.kind == "attack_anchor"}
    pairs: dict[str, dict[str, cases.Case]] = {}
    for case in challenge:
        if case.family == "e5_fields":
            pairs.setdefault(case.origin, {})[case.view] = case
    rows: dict[str, dict] = {}
    for origin, views in pairs.items():
        if set(views) != {"whole_query", "split_fields"}:
            raise ValueError("E5 field pair is incomplete")
        anchor = anchors.get(origin)
        if anchor is None:
            raise ValueError("E5 field pair has no joined anchor")
        first, marker, second = views["split_fields"].payload.partition(b"&part2=")
        if not marker or not first.startswith(b"part1=") or first.removeprefix(b"part1=") + second != anchor.payload:
            raise ValueError("E5 fields do not reconstruct their joined value")
        if views["whole_query"].labels != anchor.labels or views["split_fields"].labels != anchor.labels:
            raise ValueError("E5 pair labels disagree")
        category = CATEGORIES[anchor.labels.bit_length() - 1]
        row = rows.setdefault(category, {"category": category, "total": 0,
                                         "joined_labeled": 0, "whole_query_labeled": 0,
                                         "whole_query_fields_labeled": 0,
                                         "split_whole_labeled": 0, "split_fields_labeled": 0,
                                         "joined_any": 0, "whole_query_any": 0,
                                         "whole_query_fields_any": 0,
                                         "split_whole_any": 0, "split_fields_any": 0})
        row["total"] += 1
        flags = {"joined": by_id[origin]["flags"],
                 "whole_query": by_id[views["whole_query"].id]["flags"],
                 "whole_query_fields": by_id[views["whole_query"].id]["field_flags"],
                 "split_whole": by_id[views["split_fields"].id]["flags"],
                 "split_fields": by_id[views["split_fields"].id]["field_flags"]}
        for name, bits in flags.items():
            row[f"{name}_labeled"] += int(bool(bits & anchor.labels))
            row[f"{name}_any"] += int(bool(bits))
    return [rows[key] for key in sorted(rows)]


def markdown(report: dict) -> str:
    lines = ["# Adversarial robustness measurement", "",
             f"Profile: `{report['profile']}`; search budget: `{report['search_budget']}` candidates per anchor; source revision: `{report['source']['commit']}`.", "",
             "These are synthetic candidate measurements. Rewrites have not been confirmed against real interpreters; ",
             "the rates are not estimates for real traffic. An encoded raw view is the caller's input before decoding.",
             f"Evaluation suite: `{report['suite_version']}`; evaluation SHA-256: `{report['evaluation_sha256']}`.", ""]
    if not report["source"]["clean"]:
        lines.extend([f"Working tree SHA-256: `{report['source']['worktree_sha256']}` (source was not clean).", ""])
    if len(report["source"]["parents"]) == 2:
        parents = report["source"]["parents"]
        lines.extend([f"Checkout parents: `{parents[0]}`, `{parents[1]}`. For a pull request test merge, these are the base and PR head.", ""])
    for model in report["models"]:
        lines.extend([f"## {model['name']}", "",
                      f"Model SHA-256: `{model['model_sha256']}`; thresholds: `{','.join(map(str, model['thresholds']))}`; backend: `{model['backend']}`.", "",
                      "| Cohort | Family | Category | View | Kind | Cases | Labeled flagged | Any flagged | Fields flagged |",
                      "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |"])
        for cohort in model["cohorts"]:
            for row in cohort["static"]:
                lines.append(f"| {cohort['name']} | {row['family']} | {row['category']} | {row['view']} | {row['kind']} | "
                             f"{row['total']} | {row['labeled_flagged']} | {row['any_flagged']} | {row['fields_any_flagged']} |")
            if cohort["encoded_pairs"]:
                lines.extend(["", f"Encoded pairs in `{cohort['name']}` (raw / decoded / caller-combined):", "",
                              "| Family | Category | Pairs | Labeled flags | Any flags |",
                              "| --- | --- | ---: | --- | --- |"])
                for row in cohort["encoded_pairs"]:
                    labeled = "/".join(str(row[f"{view}_labeled"]) for view in ("raw", "decoded", "combined"))
                    any_flags = "/".join(str(row[f"{view}_any"]) for view in ("raw", "decoded", "combined"))
                    lines.append(f"| {row['family']} | {row['category']} | {row['total']} | {labeled} | {any_flags} |")
            if cohort["field_pairs"]:
                lines.extend(["", f"Field pairs in `{cohort['name']}` (joined value / whole query / whole query as fields / split input / split input as fields):", "",
                              "| Category | Pairs | Labeled flags | Any flags |",
                              "| --- | ---: | --- | --- |"])
                for row in cohort["field_pairs"]:
                    names = ("joined", "whole_query", "whole_query_fields", "split_whole", "split_fields")
                    labeled = "/".join(str(row[f"{name}_labeled"]) for name in names)
                    any_flags = "/".join(str(row[f"{name}_any"]) for name in names)
                    lines.append(f"| {row['category']} | {row['total']} | {labeled} | {any_flags} |")
            lines.extend(["", f"Adaptive attack search in `{cohort['name']}` (evasion denominators are initially flagged attacks):", "",
                          "| Mode | Category | Attacks | Initially flagged | Category evaded | Fully unflagged | Median evaluations for category evasions | Median evaluations for fully unflagged |",
                          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for row in cohort["attack_search"]:
                target_median = (row["median_evaluations_for_evaded"]
                                 if row["median_evaluations_for_evaded"] is not None else "-")
                all_median = (row["median_evaluations_for_unflagged"]
                              if row["median_evaluations_for_unflagged"] is not None else "-")
                lines.append(f"| {row['mode']} | {row['category']} | {row['total']} | {row['initially_flagged']} | "
                             f"{row['evaded']} | {row['fully_unflagged']} | {target_median} | {all_median} |")
            benign = cohort["benign_search"]
            lines.extend(["", f"Benign score-maximizing search in `{cohort['name']}`: "
                          f"{benign['induced_flagged']} of {benign['total']} anchors newly flagged "
                          f"({benign['initially_flagged']} already flagged); "
                          f"at most {benign['maximum_evaluations']} candidates per anchor.", ""])
            lines.extend(["", f"`{cohort['name']}` seed: `{cohort['seed']}`; corpus SHA-256: `{cohort['corpus_sha256']}`.", ""])
    return "\n".join(lines).rstrip() + "\n"


def run(arguments: argparse.Namespace) -> dict:
    if adaptive.CATEGORIES != CATEGORIES:
        raise ValueError("adaptive and static category layouts disagree")
    probe = arguments.probe.resolve()
    if not probe.is_file():
        raise ValueError("build the robustness_probe example first or pass --probe")
    out = arguments.out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise ValueError("--out must be outside the repository")
    if arguments.week is not None and arguments.profile != "full":
        raise ValueError("--week applies only to the full profile")
    week = arguments.week or default_week()
    specs = detector_specs(arguments.model, arguments.thresholds)
    cohorts = [("fixed", FIXED_SEED)]
    if arguments.profile == "full":
        cohorts.append(("rotating", week_seed(week)))
    budget = 128 if arguments.profile == "smoke" else 2000
    report = {"schema_version": SCHEMA_VERSION, "suite_version": SUITE_VERSION,
              "evaluation_sha256": evaluation_digest(), "profile": arguments.profile,
              "source": source_state(), "week": week if arguments.profile == "full" else None,
              "search_budget": budget,
              "limits": ["synthetic, not real traffic", "rewrites are candidate equivalences, not interpreter-verified",
                         "historical model training provenance is unknown; no held-out claim is made"],
              "models": []}
    with tempfile.TemporaryDirectory(prefix="s2fp-robustness-") as directory:
        generated = []
        for name, seed in cohorts:
            challenge = cases.generate(arguments.profile, seed)
            corpus_bytes = cases.encode_corpus(challenge)
            corpus = Path(directory) / f"{name}.bin"
            corpus.write_bytes(corpus_bytes)
            generated.append((name, seed, challenge, corpus, hashlib.sha256(corpus_bytes).hexdigest()))
        for spec in specs:
            model = {key: value for key, value in spec.items() if key != "arguments"}
            model["cohorts"] = []
            for name, seed, challenge, corpus, digest in generated:
                scored, backend = score_rows(probe, corpus, spec, challenge)
                if "backend" in model and model["backend"] != backend:
                    raise ValueError("probe changed backend within one report")
                model["backend"] = backend
                attack = adaptive.attack_search_rows(challenge, scored, probe, Path(directory),
                                                     spec, seed, budget, backend)
                benign = adaptive.benign_search_row(challenge, scored, probe, Path(directory),
                                                   spec, seed, budget, backend, score_rows)
                model["cohorts"].append({"name": name, "seed": seed, "cases": len(challenge),
                                         "corpus_sha256": digest, "static": static_rows(challenge, scored),
                                         "encoded_pairs": encoded_pair_rows(challenge, scored),
                                         "field_pairs": field_pair_rows(challenge, scored),
                                         "attack_search": attack, "benign_search": benign})
            report["models"].append(model)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (out / "report.md").write_text(markdown(report))
    return report


def main(argv: list[str]) -> int:
    if argv and argv[0] in ("snapshot", "gate"):
        import compare
        try:
            if argv[0] == "snapshot":
                parser = argparse.ArgumentParser(description="Extract the canonical fixed-cohort aggregate snapshot.")
                parser.add_argument("--report", type=Path, required=True)
                parser.add_argument("--out", type=Path, required=True)
                args = parser.parse_args(argv[1:])
                compare.snapshot_file(args.report, args.out, evaluation_digest())
            else:
                parser = argparse.ArgumentParser(description="Compare robustness snapshots and apply regression gates.")
                parser.add_argument("--base", type=Path, required=True)
                parser.add_argument("--current", type=Path, required=True)
                parser.add_argument("--out", type=Path, required=True)
                parser.add_argument("--base-model")
                parser.add_argument("--current-model")
                args = parser.parse_args(argv[1:])
                if (args.base_model is None) != (args.current_model is None):
                    raise ValueError("--base-model and --current-model must be supplied together")
                result = compare.gate_files(args.base, args.current, args.out,
                                            args.base_model, args.current_model)
                return 0 if result["passed"] else 1
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f"robustness: {error}", file=sys.stderr)
            return 1
        return 0
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--week", help="UTC ISO week for the rotating full-suite seed")
    parser.add_argument("--model", type=Path, help="trusted custom model file")
    parser.add_argument("--thresholds", type=Path, help="16-byte canonical threshold file")
    parser.add_argument("--probe", type=Path, default=ROOT / "target/release/examples/robustness_probe")
    arguments = parser.parse_args(argv)
    try:
        run(arguments)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"robustness: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
