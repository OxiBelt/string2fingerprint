"""Canonical fixed-cohort snapshots and conservative regression gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import adaptive
import run


SNAPSHOT_SCHEMA = 1
MODES = tuple(adaptive.SEARCH_MODES)
ATTACK_CATEGORIES = tuple(adaptive.CATEGORIES[2:])
HEX = set("0123456789abcdef")
MAX_JSON_BYTES = 16 * 1024 * 1024


def _read_json(path: Path):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("report exceeds 16 MiB")
    return json.loads(raw)


def _integer(value, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {label}")
    return value


def _sha256(value, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in HEX for c in value):
        raise ValueError(f"invalid {label}")
    return value


def _unique_rows(rows, keys, label):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"missing {label} rows")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or any(not isinstance(row.get(key), str) for key in keys):
            raise ValueError(f"malformed {label} row")
        identity = tuple(row[key] for key in keys)
        if identity in result:
            raise ValueError(f"duplicate {label} row")
        result[identity] = row
    return result


def _validate_static(rows, cases):
    indexed = _unique_rows(rows, ("family", "category", "view", "kind"), "static")
    total = 0
    for row in indexed.values():
        if set(row) != {"family", "category", "view", "kind", "total", "labeled_flagged",
                        "any_flagged", "fields_any_flagged"}:
            raise ValueError("malformed static row shape")
        row_total = _integer(row.get("total"), "static total", 1)
        labeled = _integer(row.get("labeled_flagged"), "static labeled count")
        any_flagged = _integer(row.get("any_flagged"), "static any count")
        fields = _integer(row.get("fields_any_flagged"), "static fields count")
        if max(labeled, any_flagged, fields) > row_total:
            raise ValueError("static count exceeds row total")
        if row["category"] not in (*run.CATEGORIES, "multiple", "benign"):
            raise ValueError("unknown static category")
        total += row_total
    if total != cases:
        raise ValueError("static row totals do not equal cohort cases")
    return indexed


def _validate_attack(rows, budget, field_categories):
    indexed = _unique_rows(rows, ("mode", "category"), "attack-search")
    expected = {(mode, category) for mode in MODES
                for category in (field_categories if mode == "fields" else ATTACK_CATEGORIES)}
    if set(indexed) != expected:
        raise ValueError("attack-search rows are incomplete or unexpected")
    for (mode, _), row in indexed.items():
        if set(row) != {"mode", "category", "total", "initially_flagged", "evaded", "fully_unflagged",
                        "median_evaluations_for_evaded", "median_evaluations_for_unflagged"}:
            raise ValueError("malformed attack-search row shape")
        total = _integer(row.get("total"), "attack total", 1)
        initially = _integer(row.get("initially_flagged"), "initially flagged")
        evaded = _integer(row.get("evaded"), "evaded")
        fully = _integer(row.get("fully_unflagged"), "fully unflagged")
        if max(initially, evaded, fully) > total or max(evaded, fully) > initially:
            raise ValueError("attack-search count exceeds its denominator")
        for key in ("median_evaluations_for_evaded", "median_evaluations_for_unflagged"):
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or value < 0 or value > budget):
                raise ValueError("invalid attack-search median")
    return indexed


def _validate_pairs(rows, keys, counters, label):
    if not isinstance(rows, list):
        raise ValueError(f"missing {label} rows")
    if not rows:
        return []
    indexed = _unique_rows(rows, keys, label)
    for row in indexed.values():
        if set(row) != set(keys) | {"total"} | set(counters):
            raise ValueError(f"malformed {label} row shape")
        total = _integer(row.get("total"), f"{label} total", 1)
        for name in counters:
            count = _integer(row.get(name), f"{label} {name}")
            if count > total:
                raise ValueError(f"{label} count exceeds row total")
    return [indexed[key] for key in sorted(indexed)]


def _validate_benign(row, budget):
    if not isinstance(row, dict):
        raise ValueError("missing benign-search row")
    if set(row) != {"total", "initially_flagged", "finally_flagged", "induced_flagged",
                    "induced_by_category", "median_evaluations", "maximum_evaluations"}:
        raise ValueError("malformed benign-search row shape")
    total = _integer(row.get("total"), "benign total", 1)
    initially = _integer(row.get("initially_flagged"), "benign initially flagged")
    finally_flagged = _integer(row.get("finally_flagged"), "benign finally flagged")
    induced = _integer(row.get("induced_flagged"), "benign induced")
    maximum = _integer(row.get("maximum_evaluations"), "benign evaluation maximum")
    if (max(initially, finally_flagged, induced) > total or maximum > budget
            or finally_flagged != initially + induced):
        raise ValueError("benign-search count exceeds its bound")
    by_category = row.get("induced_by_category")
    if not isinstance(by_category, dict) or set(by_category) != set(run.CATEGORIES):
        raise ValueError("benign category counts are incomplete")
    for value in by_category.values():
        if _integer(value, "benign category count") > total:
            raise ValueError("benign category count exceeds total")
    median = row.get("median_evaluations")
    if median is not None and (type(median) not in (int, float) or median < 0 or median > budget):
        raise ValueError("invalid benign-search median")
    return row


def _expected_cohort(profile: str, seed: int):
    challenge = run.cases.generate(profile, seed)
    corpus_hash = hashlib.sha256(run.cases.encode_corpus(challenge)).hexdigest()
    static_totals = {}
    attack_totals = {}
    encoded_totals = {}
    field_totals = {}
    for case in challenge:
        category = (run.CATEGORIES[case.labels.bit_length() - 1]
                    if case.labels and case.labels.bit_count() == 1 else "multiple")
        if case.labels == 0:
            category = "benign"
        identity = (case.family, category, case.view, case.kind)
        static_totals[identity] = static_totals.get(identity, 0) + 1
        if case.view == "raw" and case.family.startswith("e3_"):
            pair = (case.family, run.CATEGORIES[case.labels.bit_length() - 1])
            encoded_totals[pair] = encoded_totals.get(pair, 0) + 1
        if case.family == "e5_fields" and case.view == "whole_query" and case.labels.bit_count() == 1:
            field_category = run.CATEGORIES[case.labels.bit_length() - 1]
            field_totals[field_category] = field_totals.get(field_category, 0) + 1
    for mode in MODES:
        selected = (case for case in challenge
                    if ((case.family == "e5_fields" and case.view == "whole_query"
                         and case.labels.bit_count() == 1) if mode == "fields"
                        else (case.kind == "attack_anchor" and case.labels.bit_count() == 1 and case.labels >= 4)))
        for case in selected:
            category = run.CATEGORIES[case.labels.bit_length() - 1]
            key = (mode, category)
            attack_totals[key] = attack_totals.get(key, 0) + 1
    return {"challenge": challenge, "corpus_sha256": corpus_hash, "static": static_totals,
            "attack": attack_totals, "encoded": encoded_totals, "field": field_totals}


def extract_snapshot(report: dict, current_digest: str) -> dict:
    """Validate a complete report and retain only canonical fixed-cohort metrics."""
    if not isinstance(report, dict) or report.get("schema_version") != 2:
        raise ValueError("unsupported or malformed report schema")
    if set(report) != {"schema_version", "suite_version", "evaluation_sha256", "profile", "source",
                       "week", "search_budget", "limits", "models"}:
        raise ValueError("malformed report shape")
    if report.get("suite_version") != run.SUITE_VERSION:
        raise ValueError("unsupported robustness suite version")
    evaluation = _sha256(report.get("evaluation_sha256"), "evaluation digest")
    if evaluation != current_digest:
        raise ValueError("report evaluation digest does not match this checkout")
    profile = report.get("profile")
    if profile not in ("smoke", "full"):
        raise ValueError("invalid report profile")
    if profile == "smoke" and report.get("week") is not None:
        raise ValueError("smoke report has an unexpected week")
    if profile == "full":
        week = report.get("week")
        try:
            if not isinstance(week, str) or run.week_seed(week) < 0:
                raise ValueError
        except ValueError as error:
            raise ValueError("full report has an invalid week") from error
    source = report.get("source")
    if not isinstance(source, dict) or set(source) != {"commit", "parents", "clean", "worktree_sha256"}:
        raise ValueError("malformed report source identity")
    if (not isinstance(source["commit"], str) or len(source["commit"]) != 40
            or any(c not in HEX for c in source["commit"])):
        raise ValueError("invalid source commit")
    parents = source["parents"]
    if (not isinstance(parents, list) or len(parents) not in (0, 1, 2)
            or any(not isinstance(p, str) or len(p) != 40 or any(c not in HEX for c in p) for p in parents)):
        raise ValueError("invalid source parents")
    if type(source["clean"]) is not bool:
        raise ValueError("invalid source cleanliness")
    if source["clean"]:
        if source["worktree_sha256"] is not None:
            raise ValueError("clean source has a worktree digest")
    else:
        _sha256(source["worktree_sha256"], "worktree digest")
    if not isinstance(report.get("limits"), list) or any(not isinstance(value, str) for value in report["limits"]):
        raise ValueError("malformed report limits")
    budget = 128 if profile == "smoke" else 2000
    if report.get("search_budget") != budget:
        raise ValueError("profile and search budget disagree")
    cohorts = {"fixed"} if profile == "smoke" else {"fixed", "rotating"}
    models = report.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("report has no models")
    names = set()
    canonical_models = []
    fixed_identity = None
    cohort_identities = {}
    for model in models:
        if not isinstance(model, dict):
            raise ValueError("malformed model entry")
        if set(model) != {"name", "model_sha256", "thresholds", "backend", "cohorts"}:
            raise ValueError("malformed model shape")
        name = model.get("name")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("missing or duplicate model name")
        names.add(name)
        model_hash = _sha256(model.get("model_sha256"), "model digest")
        thresholds = model.get("thresholds")
        if (not isinstance(thresholds, list) or len(thresholds) != len(run.CATEGORIES)
                or any(type(value) is not int or not 0 <= value <= 256 for value in thresholds)):
            raise ValueError("malformed model thresholds")
        if not isinstance(model.get("backend"), str) or not model["backend"]:
            raise ValueError("invalid model backend")
        model_cohorts = model.get("cohorts")
        if not isinstance(model_cohorts, list) or {c.get("name") for c in model_cohorts if isinstance(c, dict)} != cohorts or len(model_cohorts) != len(cohorts):
            raise ValueError("model cohorts are missing or unexpected")
        fixed = next(c for c in model_cohorts if c.get("name") == "fixed")
        seed = _integer(fixed.get("seed"), "fixed seed")
        if seed != run.FIXED_SEED:
            raise ValueError("unexpected fixed-cohort seed")
        corpus_hash = _sha256(fixed.get("corpus_sha256"), "fixed corpus digest")
        identity = (seed, corpus_hash, _integer(fixed.get("cases"), "fixed case count", 1))
        if fixed_identity is None:
            fixed_identity = identity
        elif identity != fixed_identity:
            raise ValueError("models do not share the same fixed cohort")
        for cohort in model_cohorts:
            if not isinstance(cohort, dict) or set(cohort) != {"name", "seed", "cases", "corpus_sha256", "static",
                                                                  "encoded_pairs", "field_pairs", "attack_search",
                                                                  "benign_search"}:
                raise ValueError("malformed cohort shape")
            cohort_seed = _integer(cohort.get("seed"), "cohort seed")
            _sha256(cohort.get("corpus_sha256"), "cohort corpus digest")
            case_count = _integer(cohort.get("cases"), "cohort cases", 1)
            cohort_identity = (cohort_seed, cohort["corpus_sha256"], case_count)
            expected = _expected_cohort(profile, cohort_seed)
            if (cohort_identity != (cohort_seed, expected["corpus_sha256"], len(expected["challenge"]))):
                raise ValueError("cohort seed, corpus, or case count does not match the suite")
            if cohort["name"] == "fixed" and cohort_identity != identity:
                raise ValueError("malformed fixed cohort")
            if cohort["name"] == "rotating" and cohort_seed != run.week_seed(report["week"]):
                raise ValueError("rotating seed does not match report week")
            if cohort["name"] in cohort_identities and cohort_identities[cohort["name"]] != cohort_identity:
                raise ValueError("models do not share the same cohort data")
            cohort_identities[cohort["name"]] = cohort_identity
            static_index = _validate_static(cohort.get("static"), case_count)
            if {key: row["total"] for key, row in static_index.items()} != expected["static"]:
                raise ValueError("static rows are missing or have unexpected totals")
            field_categories = {key[1] for key in static_index
                                if key[0] == "e5_fields" and key[2] == "whole_query"
                                and key[3] == "attack_variant"}
            if not field_categories:
                raise ValueError("fixed cohort has no E5 whole-query categories")
            attack = _validate_attack(cohort.get("attack_search"), budget, field_categories)
            if {key: row["total"] for key, row in attack.items()} != expected["attack"]:
                raise ValueError("attack-search rows are missing or have unexpected totals")
            benign = _validate_benign(cohort.get("benign_search"), budget)
            encoded_rows = _validate_pairs(cohort.get("encoded_pairs"), ("family", "category"),
                            [f"{view}_{metric}" for view in ("raw", "decoded", "combined")
                             for metric in ("labeled", "any")], "encoded-pair")
            if {(row["family"], row["category"]): row["total"] for row in encoded_rows} != expected["encoded"]:
                raise ValueError("encoded-pair rows are missing or have unexpected totals")
            field_rows = _validate_pairs(cohort.get("field_pairs"), ("category",),
                            [f"{view}_{metric}" for view in ("joined", "whole_query", "whole_query_fields",
                                                               "split_whole", "split_fields")
                             for metric in ("labeled", "any")], "field-pair")
            if {row["category"]: row["total"] for row in field_rows} != expected["field"]:
                raise ValueError("field-pair rows are missing or have unexpected totals")
            if cohort["name"] == "rotating":
                continue
            static_rows = cohort["static"]
            static_metrics = [{key: row[key] for key in ("family", "category", "view", "kind", "total",
                                                         "labeled_flagged", "any_flagged", "fields_any_flagged")}
                              for row in sorted(static_rows, key=lambda r: tuple(r[k] for k in
                                  ("family", "category", "view", "kind")))]
            attack_metrics = [{key: row[key] for key in ("mode", "category", "total", "initially_flagged",
                                                          "evaded", "fully_unflagged")}
                              for _, row in sorted(attack.items())]
            encoded_rows = _validate_pairs(cohort.get("encoded_pairs"), ("family", "category"),
                                           [f"{view}_{metric}" for view in ("raw", "decoded", "combined")
                                            for metric in ("labeled", "any")], "encoded-pair")
            field_rows = _validate_pairs(cohort.get("field_pairs"), ("category",),
                                         [f"{view}_{metric}" for view in ("joined", "whole_query", "whole_query_fields",
                                                                            "split_whole", "split_fields")
                                          for metric in ("labeled", "any")], "field-pair")
            benign_metrics = {key: benign[key] for key in ("total", "initially_flagged", "finally_flagged",
                                                           "induced_flagged", "induced_by_category", "maximum_evaluations")}
            canonical_models.append({"name": name, "model_sha256": model_hash,
                                     "thresholds": thresholds,
                                     "metrics": {"static": static_metrics, "attack_search": attack_metrics,
                                                 "benign_search": benign_metrics,
                                                 "encoded_pairs": encoded_rows, "field_pairs": field_rows}})
    if fixed_identity is None:
        raise ValueError("missing fixed cohort")
    return {"snapshot_schema_version": SNAPSHOT_SCHEMA, "schema_version": 2,
            "suite_version": report["suite_version"], "evaluation_sha256": evaluation,
            "profile": profile, "search_budget": budget, "seed": fixed_identity[0],
            "corpus_sha256": fixed_identity[1], "cases": fixed_identity[2],
            "models": sorted(canonical_models, key=lambda model: model["name"])}


def snapshot_file(report_path: Path, out_path: Path, current_digest: str) -> dict:
    report = _read_json(report_path)
    snapshot = extract_snapshot(report, current_digest)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(snapshot, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return snapshot


def _validate_snapshot(data):
    if (not isinstance(data, dict) or data.get("snapshot_schema_version") != SNAPSHOT_SCHEMA
            or data.get("schema_version") != 2 or type(data.get("suite_version")) is not int
            or not 1 <= data["suite_version"] <= run.SUITE_VERSION):
        raise ValueError("unsupported or malformed snapshot schema")
    if set(data) != {"snapshot_schema_version", "schema_version", "suite_version", "evaluation_sha256",
                     "profile", "search_budget", "seed", "corpus_sha256", "cases", "models"}:
        raise ValueError("malformed snapshot shape")
    _sha256(data.get("evaluation_sha256"), "evaluation digest")
    _sha256(data.get("corpus_sha256"), "corpus digest")
    if data.get("profile") not in ("smoke", "full"):
        raise ValueError("invalid snapshot profile")
    expected_budget = 128 if data["profile"] == "smoke" else 2000
    if data.get("search_budget") != expected_budget or data.get("seed") != run.FIXED_SEED:
        raise ValueError("snapshot profile, budget, or seed mismatch")
    _integer(data.get("cases"), "snapshot case count", 1)
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("snapshot has no models")
    names = set()
    for model in models:
        if (not isinstance(model, dict) or not isinstance(model.get("name"), str)
                or not model["name"] or model["name"] in names):
            raise ValueError("malformed or duplicate snapshot model")
        if set(model) != {"name", "model_sha256", "thresholds", "metrics"}:
            raise ValueError("malformed snapshot model shape")
        names.add(model["name"])
        _sha256(model.get("model_sha256"), "model digest")
        thresholds = model.get("thresholds")
        if (not isinstance(thresholds, list) or len(thresholds) != len(run.CATEGORIES)
                or any(type(value) is not int or not 0 <= value <= 256 for value in thresholds)):
            raise ValueError("malformed snapshot thresholds")
        metrics = model.get("metrics")
        if not isinstance(metrics, dict) or not all(key in metrics for key in
                ("static", "attack_search", "benign_search", "encoded_pairs", "field_pairs")):
            raise ValueError("snapshot metrics are incomplete")
        if set(metrics) != {"static", "attack_search", "benign_search", "encoded_pairs", "field_pairs"}:
            raise ValueError("malformed snapshot metric shape")
        static_index = _validate_static(metrics["static"], data["cases"])
        field_categories = {key[1] for key in static_index
                            if key[0] == "e5_fields" and key[2] == "whole_query" and key[3] == "attack_variant"}
        if not field_categories:
            raise ValueError("snapshot has no E5 whole-query categories")
        attacks = _unique_rows(metrics["attack_search"], ("mode", "category"), "snapshot attack-search")
        expected_attacks = {(mode, category) for mode in MODES
                            for category in (field_categories if mode == "fields" else ATTACK_CATEGORIES)}
        if set(attacks) != expected_attacks:
            raise ValueError("snapshot attack-search rows are incomplete")
        for row in attacks.values():
            if set(row) != {"mode", "category", "total", "initially_flagged", "evaded", "fully_unflagged"}:
                raise ValueError("malformed snapshot attack row shape")
            total = _integer(row.get("total"), "snapshot attack total", 1)
            initially = _integer(row.get("initially_flagged"), "snapshot initially flagged")
            evaded = _integer(row.get("evaded"), "snapshot evaded")
            fully = _integer(row.get("fully_unflagged"), "snapshot fully unflagged")
            if max(initially, evaded, fully) > total or max(evaded, fully) > initially:
                raise ValueError("snapshot attack count exceeds its denominator")
        benign_row = metrics["benign_search"]
        if not isinstance(benign_row, dict):
            raise ValueError("snapshot benign metrics are malformed")
        if set(benign_row) != {"total", "initially_flagged", "finally_flagged", "induced_flagged",
                              "induced_by_category", "maximum_evaluations"}:
            raise ValueError("malformed snapshot benign shape")
        for key in ("total", "initially_flagged", "finally_flagged", "induced_flagged", "maximum_evaluations"):
            _integer(benign_row.get(key), f"snapshot benign {key}", 1 if key == "total" else 0)
        if (benign_row["maximum_evaluations"] > expected_budget
                or max(benign_row["initially_flagged"], benign_row["finally_flagged"],
                       benign_row["induced_flagged"]) > benign_row["total"]
                or benign_row["finally_flagged"] != benign_row["initially_flagged"] + benign_row["induced_flagged"]):
            raise ValueError("snapshot benign counts violate their bounds")
        categories = benign_row.get("induced_by_category")
        if not isinstance(categories, dict) or set(categories) != set(run.CATEGORIES):
            raise ValueError("snapshot benign category counts are incomplete")
        for value in categories.values():
            _integer(value, "snapshot benign category count")
        expected = _expected_cohort(data["profile"], data["seed"])
        if (data["corpus_sha256"] != expected["corpus_sha256"]
                or data["cases"] != len(expected["challenge"])
                or {key: row["total"] for key, row in static_index.items()} != expected["static"]
                or {key: row["total"] for key, row in attacks.items()} != expected["attack"]):
            raise ValueError("snapshot fixed-cohort rows or corpus do not match the suite")
        encoded = _validate_pairs(metrics["encoded_pairs"], ("family", "category"),
                        [f"{view}_{metric}" for view in ("raw", "decoded", "combined")
                         for metric in ("labeled", "any")], "snapshot encoded-pair")
        fields = _validate_pairs(metrics["field_pairs"], ("category",),
                        [f"{view}_{metric}" for view in ("joined", "whole_query", "whole_query_fields",
                                                          "split_whole", "split_fields")
                         for metric in ("labeled", "any")], "snapshot field-pair")
        if ({(row["family"], row["category"]): row["total"] for row in encoded} != expected["encoded"]
                or {row["category"]: row["total"] for row in fields} != expected["field"]):
            raise ValueError("snapshot paired-row totals do not match the suite")
    return data


def _metrics(model):
    rows = model["metrics"]["attack_search"]
    per_mode = {}
    per_category_mode = {}
    for row in rows:
        count = row["total"] - row["initially_flagged"] + row["fully_unflagged"]
        per_mode[row["mode"]] = per_mode.get(row["mode"], 0) + count
        per_category_mode[f"{row['category']}/{row['mode']}"] = count
    static_loss = {}
    static_fields_loss = {}
    benign_static = 0
    for row in model["metrics"]["static"]:
        if row["category"] == "benign":
            benign_static += row["any_flagged"]
        elif row["view"] != "raw":
            static_loss[row["category"]] = static_loss.get(row["category"], 0) + row["total"] - row["labeled_flagged"]
            static_fields_loss[row["category"]] = (static_fields_loss.get(row["category"], 0)
                                                   + row["total"] - row["fields_any_flagged"])
    paired_loss = {}
    for row in model["metrics"]["encoded_pairs"]:
        # The deployment contract combines raw and decoded flags. Raw alone
        # remains descriptive, but a loss of combined protection is gated.
        for metric in ("combined_labeled", "combined_any"):
            paired_loss[f"E3/{row['family']}/{row['category']}/{metric}"] = row["total"] - row[metric]
    for row in model["metrics"]["field_pairs"]:
        # A caller may score the joined value, whole query, or its fields.
        for view in ("joined", "whole_query", "whole_query_fields", "split_whole", "split_fields"):
            for suffix in ("labeled", "any"):
                metric = f"{view}_{suffix}"
                paired_loss[f"E5/{row['category']}/{metric}"] = row["total"] - row[metric]
    benign = model["metrics"]["benign_search"]["finally_flagged"]
    return {"E": sum(per_mode.values()), "E_mode_category": per_category_mode,
            "E_mode": per_mode, "B": benign, "static_loss": static_loss,
            "static_fields_loss": static_fields_loss, "paired_loss": paired_loss,
            "static_benign": benign_static}


def compare(base, current, base_name=None, current_name=None):
    base, current = _validate_snapshot(base), _validate_snapshot(current)
    for key in ("schema_version", "suite_version", "evaluation_sha256", "profile", "seed",
                "corpus_sha256", "search_budget", "cases"):
        if base[key] != current[key]:
            raise ValueError(f"base/current snapshot {key} mismatch")
    base_models = {model["name"]: model for model in base["models"]}
    current_models = {model["name"]: model for model in current["models"]}
    if (base_name is None) != (current_name is None):
        raise ValueError("model mapping requires both names")
    if base_name is not None:
        pairs = [(base_name, current_name)]
    else:
        if base_models.keys() != current_models.keys():
            raise ValueError("base/current model-name sets differ; specify a model mapping")
        pairs = [(name, name) for name in sorted(base_models)]
    limits = {"smoke": (2, 1), "full": (4, 2)}
    aggregate_e_cap, benign_cap = limits[base["profile"]]
    category_cap = 1 if base["profile"] == "smoke" else 2
    results = []
    for old_name, new_name in pairs:
        if old_name not in base_models or new_name not in current_models:
            raise ValueError("mapped model is missing from a snapshot")
        old_model, new_model = base_models[old_name], current_models[new_name]
        old, new = _metrics(old_model), _metrics(new_model)
        delta_e, delta_b = new["E"] - old["E"], new["B"] - old["B"]
        requirements = []
        if delta_e > aggregate_e_cap:
            requirements.append(f"aggregate E increase {delta_e} exceeds {aggregate_e_cap}")
        category_keys = old["E_mode_category"].keys() | new["E_mode_category"].keys()
        for key in sorted(category_keys):
            delta = new["E_mode_category"].get(key, 0) - old["E_mode_category"].get(key, 0)
            if delta > category_cap:
                requirements.append(f"E increase for {key} is {delta}, exceeds {category_cap}")
        static_categories = old["static_loss"].keys() | new["static_loss"].keys()
        for category in sorted(static_categories):
            delta = new["static_loss"].get(category, 0) - old["static_loss"].get(category, 0)
            if delta > category_cap:
                requirements.append(f"static {category} labeled loss increase {delta}, exceeds {category_cap}")
        for category in sorted(old["static_fields_loss"].keys() | new["static_fields_loss"].keys()):
            delta = new["static_fields_loss"].get(category, 0) - old["static_fields_loss"].get(category, 0)
            if delta > category_cap:
                requirements.append(f"static {category} fields loss increase {delta}, exceeds {category_cap}")
        for key in sorted(old["paired_loss"].keys() | new["paired_loss"].keys()):
            delta = new["paired_loss"].get(key, 0) - old["paired_loss"].get(key, 0)
            if delta > category_cap:
                requirements.append(f"paired {key} loss increase {delta}, exceeds {category_cap}")
        if delta_b > benign_cap:
            requirements.append(f"benign-search B increase {delta_b} exceeds {benign_cap}")
        static_benign_delta = new["static_benign"] - old["static_benign"]
        if static_benign_delta > benign_cap:
            requirements.append(f"static benign any-flag increase {static_benign_delta} exceeds {benign_cap}")
        attack_worsened = (delta_e > 0 or any(new["E_mode_category"].get(key, 0) > value
                                              for key, value in old["E_mode_category"].items())
                           or any(new["static_loss"].get(key, 0) > value
                                  for key, value in old["static_loss"].items())
                           or any(new["static_fields_loss"].get(key, 0) > value
                                  for key, value in old["static_fields_loss"].items())
                           or any(new["paired_loss"].get(key, 0) > value
                                  for key, value in old["paired_loss"].items()))
        benign_worsened = delta_b > 0 or static_benign_delta > 0
        if attack_worsened:
            required = max(1, math.ceil(old["B"] * 0.10))
            if old["B"] - new["B"] < required:
                requirements.append(f"attack-side worsening requires B decline of at least {required}")
        if benign_worsened:
            required = max(1, math.ceil(old["E"] * 0.10))
            if old["E"] - new["E"] < required:
                requirements.append(f"benign-side worsening requires E decline of at least {required}")
        results.append({"base_model": old_name, "current_model": new_name,
                        "base_model_sha256": old_model["model_sha256"],
                        "current_model_sha256": new_model["model_sha256"],
                        "base_thresholds": old_model.get("thresholds"),
                        "current_thresholds": new_model.get("thresholds"),
                        "base_metrics": old, "current_metrics": new,
                        "passed": not requirements, "failures": requirements})
    return {"schema_version": 1, "profile": base["profile"], "suite_version": base["suite_version"],
            "evaluation_sha256": base["evaluation_sha256"], "passed": all(r["passed"] for r in results),
            "models": results}


def _markdown(result):
    lines = ["# Robustness regression gate", "", f"Profile: `{result['profile']}`; result: **{'PASS' if result['passed'] else 'FAIL'}**.", "",
             "| Base model | Current model | E base → current | B base → current | Result |",
             "| --- | --- | ---: | ---: | --- |"]
    for model in result["models"]:
        e0, e1 = model["base_metrics"]["E"], model["current_metrics"]["E"]
        b0, b1 = model["base_metrics"]["B"], model["current_metrics"]["B"]
        lines.append(f"| {model['base_model']} | {model['current_model']} | {e0} → {e1} | {b0} → {b1} | {'PASS' if model['passed'] else 'FAIL'} |")
        lines.extend(f"  - {failure}" for failure in model["failures"])
    lines.extend(["", "The report contains aggregate counts only. No case payloads or per-case outcomes are included.", ""])
    return "\n".join(lines)


def gate_files(base_path, current_path, out_dir, base_name=None, current_name=None):
    base = _read_json(base_path)
    current = _read_json(current_path)
    result = compare(base, current, base_name, current_name)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (out_dir / "comparison.md").write_text(_markdown(result), encoding="utf-8")
    return result


def main(argv=None):
    """CLI for canonical snapshot extraction and aggregate regression gating."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    snapshot_parser = commands.add_parser("snapshot", help="extract the canonical fixed-cohort snapshot")
    snapshot_parser.add_argument("--report", type=Path, required=True)
    snapshot_parser.add_argument("--out", type=Path, required=True)
    gate_parser = commands.add_parser("gate", help="compare two snapshots and apply regression limits")
    gate_parser.add_argument("--base", type=Path, required=True)
    gate_parser.add_argument("--current", type=Path, required=True)
    gate_parser.add_argument("--out", type=Path, required=True)
    gate_parser.add_argument("--base-model")
    gate_parser.add_argument("--current-model")
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "snapshot":
            snapshot_file(arguments.report, arguments.out, run.evaluation_digest())
            return 0
        if (arguments.base_model is None) != (arguments.current_model is None):
            raise ValueError("--base-model and --current-model must be supplied together")
        result = gate_files(arguments.base, arguments.current, arguments.out,
                            arguments.base_model, arguments.current_model)
        return 0 if result["passed"] else 1
    except (OSError, ValueError) as error:
        print(f"robustness: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
