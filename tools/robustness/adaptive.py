"""Adaptive attack and benign probes for the robustness report."""

from __future__ import annotations

import statistics
import subprocess
from pathlib import Path
from typing import Callable

import cases
import search

CATEGORIES = ("malformed", "obfuscation", "sql_injection", "markup_injection",
              "path_traversal", "command_injection", "template_injection", "header_injection")
SEARCH_MODES = {"spelling": (), "words": ("--dilute",),
                "context": ("--dilute", "--context"),
                "fields": ("--dilute", "--context", "--fields")}

def evade_rows(probe: Path, corpus: Path, spec: dict, expected: list[cases.Case],
               budget: int, seed: int, mode: str) -> tuple[list[dict], str]:
    command = [str(probe), "--corpus", str(corpus), *spec["arguments"], "--mode", "evade",
               "--budget", str(budget), "--seed", str(seed), *SEARCH_MODES[mode]]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    stderr = result.stderr.strip().splitlines()
    if len(stderr) != 1 or not stderr[0].startswith("backend="):
        raise ValueError("probe did not identify its backend")
    backend = stderr[0].removeprefix("backend=")
    lines = result.stdout.splitlines()
    if len(lines) != len(expected):
        raise ValueError("probe returned an unexpected number of evasion rows")
    parsed = []
    for index, (line, case) in enumerate(zip(lines, expected)):
        values = [int(value) for value in line.split("\t")]
        if len(values) != 9 or values[0] != index or values[1] != case.labels:
            raise ValueError(f"probe evasion row {index} does not match the corpus")
        _, _, initial, target, all_final, target_evals, all_evals, initial_margin, final_margin = values
        if (case.kind != "attack_anchor" and mode != "fields") or case.labels.bit_count() != 1 or case.labels < 4:
            raise ValueError("evasion corpus contains an ineligible case")
        if (any(not 0 <= flags <= 255 for flags in (initial, target, all_final))
                or any(not 0 <= evaluations <= budget for evaluations in (target_evals, all_evals))
                or final_margin > initial_margin):
            raise ValueError(f"probe evasion row {index} has invalid results")
        parsed.append({"initial": initial, "target": target, "all_final": all_final,
                       "target_evaluations": target_evals, "all_evaluations": all_evals})
    return parsed, backend


def attack_search_rows(challenge: list[cases.Case], scored: list[dict], probe: Path,
                       directory: Path, spec: dict, seed: int, budget: int,
                       backend: str) -> list[dict]:
    by_id = {case.id: result for case, result in zip(challenge, scored)}
    rows = []
    for mode in SEARCH_MODES:
        if mode == "fields":
            selected = [case for case in challenge if case.family == "e5_fields"
                        and case.view == "whole_query" and case.labels.bit_count() == 1]
        else:
            selected = [case for case in challenge if case.kind == "attack_anchor"
                        and case.labels.bit_count() == 1 and case.labels >= 4]
        corpus = directory / f"search-{mode}.bin"
        corpus.write_bytes(cases.encode_corpus(selected))
        outcomes, actual_backend = evade_rows(probe, corpus, spec, selected, budget, seed, mode)
        if actual_backend != backend:
            raise ValueError("probe changed backend within one report")
        grouped: dict[str, dict] = {}
        for case, outcome in zip(selected, outcomes):
            category = CATEGORIES[case.labels.bit_length() - 1]
            row = grouped.setdefault(category, {"mode": mode, "category": category, "total": 0,
                                                "initially_flagged": 0, "evaded": 0,
                                                "fully_unflagged": 0, "target_evaluations": [],
                                                "all_evaluations": []})
            row["total"] += 1
            expected_initial = by_id[case.id]["field_flags" if mode == "fields" else "flags"]
            if outcome["initial"] != expected_initial:
                raise ValueError("search initial flags disagree with static scoring")
            if outcome["initial"] & case.labels:
                row["initially_flagged"] += 1
                if not outcome["target"] & case.labels:
                    row["evaded"] += 1
                    row["target_evaluations"].append(outcome["target_evaluations"])
                if outcome["all_final"] == 0:
                    row["fully_unflagged"] += 1
                    row["all_evaluations"].append(outcome["all_evaluations"])
        for row in grouped.values():
            target_evaluations = row.pop("target_evaluations")
            all_evaluations = row.pop("all_evaluations")
            row["median_evaluations_for_evaded"] = (
                statistics.median_low(target_evaluations) if target_evaluations else None
            )
            row["median_evaluations_for_unflagged"] = (
                statistics.median_low(all_evaluations) if all_evaluations else None
            )
            rows.append(row)
    return sorted(rows, key=lambda row: (row["mode"], row["category"]))


def benign_search_row(challenge: list[cases.Case], scored: list[dict], probe: Path,
                      directory: Path, spec: dict, seed: int, budget: int, backend: str,
                      score_rows_fn: Callable) -> dict:
    anchors = [(case.id, case.payload, result["scores"], result["flags"])
               for case, result in zip(challenge, scored) if case.kind == "benign_anchor"]

    def score_batch(payloads: list[bytes]) -> list[tuple[list[int], int]]:
        batch = [cases.Case(str(index), "benign_context", "benign_variant", 0,
                            payload, str(index), "whole") for index, payload in enumerate(payloads)]
        corpus = directory / "benign-search.bin"
        corpus.write_bytes(cases.encode_corpus(batch))
        rows, actual_backend = score_rows_fn(probe, corpus, spec, batch)
        if actual_backend != backend:
            raise ValueError("probe changed backend within one report")
        return [(row["scores"], row["flags"]) for row in rows]

    outcomes = search.maximize_benign(anchors, spec["thresholds"], budget, seed, score_batch)
    evaluations = [outcome["evaluations"] for outcome in outcomes]
    induced = [outcome for outcome in outcomes if outcome["initial_flags"] == 0 and outcome["final_flags"] != 0]
    return {"total": len(outcomes), "initially_flagged": sum(bool(outcome["initial_flags"]) for outcome in outcomes),
            "finally_flagged": sum(bool(outcome["final_flags"]) for outcome in outcomes),
            "induced_flagged": len(induced),
            "induced_by_category": {name: sum(bool(outcome["final_flags"] & (1 << index)) for outcome in induced)
                                    for index, name in enumerate(CATEGORIES)},
            "median_evaluations": statistics.median_low(evaluations) if evaluations else None,
            "maximum_evaluations": max(evaluations, default=0)}
