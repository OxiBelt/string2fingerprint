#!/usr/bin/env python3
"""Build a payload-free trend from trusted-main aggregate robustness reports.

Run metadata can be injected by a trusted fetcher as ``report['run']``, or
supplied in a ``.json.meta`` sidecar bound to the exact report bytes. A sidecar
uses run_id, branch, status, one of completed_at or run_updated_at,
source_commit and report_sha256.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any

MAX_REPORT_BYTES = 2 * 1024 * 1024
MAX_METADATA_BYTES = 4096
MAX_PRIOR_REPORTS = 20
HEX = re.compile(r"^[0-9a-f]{64}$")
MODEL_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


def _read(path: Path, limit: int = MAX_REPORT_BYTES) -> dict[str, Any]:
    return _parse_json(_read_bytes(path, limit))


def _parse_json(raw: bytes) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("malformed report JSON") from exc
    if not isinstance(value, dict):
        raise ValueError("report must be a JSON object")
    return value


def _nonnegative_int(value: Any, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"invalid {label}")
    return value


def _week(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-W\d{2}", value):
        raise ValueError("invalid ISO week")
    year, number = map(int, value.split("-W"))
    try:
        dt.date.fromisocalendar(year, number, 1)
    except ValueError as exc:
        raise ValueError("invalid ISO week") from exc
    return value


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def _row(row: Any, keys: tuple[str, ...], label: str) -> int:
    if not isinstance(row, dict):
        raise ValueError(f"invalid {label} row")
    total = _nonnegative_int(row.get("total"), f"{label} total", 1)
    for key in keys:
        if _nonnegative_int(row.get(key), f"{label} {key}") > total:
            raise ValueError(f"{label} count exceeds total")
    return total


def _validate_cohort(cohort: Any, week: str) -> tuple[str, int, str, int]:
    if not isinstance(cohort, dict) or cohort.get("name") not in ("fixed", "rotating"):
        raise ValueError("invalid cohort")
    name = cohort["name"]
    seed = _nonnegative_int(cohort.get("seed"), "cohort seed")
    expected_seed = 17 if name == "fixed" else int(week[:4]) * 100 + int(week[-2:])
    if seed != expected_seed:
        raise ValueError("cohort seed disagrees with week")
    corpus_hash = _sha256(cohort.get("corpus_sha256"), "corpus hash")
    cases = _nonnegative_int(cohort.get("cases"), "cohort cases", 1)
    static = cohort.get("static")
    if not isinstance(static, list) or not static:
        raise ValueError("missing static counts")
    if sum(_row(r, ("labeled_flagged", "any_flagged", "fields_any_flagged"), "static") for r in static) != cases:
        raise ValueError("static counts disagree with cohort cases")
    attack = cohort.get("attack_search")
    if not isinstance(attack, list) or not attack:
        raise ValueError("missing attack counts")
    for r in attack:
        _row(r, ("initially_flagged", "evaded", "fully_unflagged"), "attack")
        if max(r["evaded"], r["fully_unflagged"]) > r["initially_flagged"]:
            raise ValueError("evasion exceeds initially flagged")
    _row(cohort.get("benign_search"), ("initially_flagged", "finally_flagged", "induced_flagged"), "benign")
    for field, views in (("encoded_pairs", ("raw", "decoded", "combined")),
                         ("field_pairs", ("joined", "whole_query", "whole_query_fields", "split_whole", "split_fields"))):
        rows = cohort.get(field)
        if not isinstance(rows, list):
            raise ValueError(f"missing {field}")
        for r in rows:
            _row(r, tuple(f"{view}_{suffix}" for view in views for suffix in ("labeled", "any")), field)
    return name, seed, corpus_hash, cases


def validate(report: dict[str, Any], *, allow_old: bool = False) -> bool:
    if not isinstance(report, dict):
        raise ValueError("report must be an object")
    schema = report.get("schema_version")
    if schema == 1 and allow_old:
        return False
    if schema != 2:
        raise ValueError("incompatible report schema")
    _nonnegative_int(report.get("suite_version"), "suite_version", 1)
    _sha256(report.get("evaluation_sha256"), "evaluation_sha256")
    if report.get("profile") != "full" or report.get("search_budget") != 2000:
        raise ValueError("trend requires full profile and budget")
    week = _week(report.get("week"))
    source = report.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("commit"), str) or not re.fullmatch(r"[0-9a-f]{40}", source["commit"]):
        raise ValueError("invalid source commit")
    if source.get("clean") is not True:
        raise ValueError("main report source must be clean")
    models = report.get("models")
    if not isinstance(models, list) or not models:
        raise ValueError("missing models")
    names: set[str] = set()
    shared_cohorts: dict[str, tuple[str, int, str, int]] | None = None
    for model in models:
        if not isinstance(model, dict) or not isinstance(model.get("name"), str) or not MODEL_NAME.fullmatch(model["name"]) or model["name"] in names:
            raise ValueError("invalid or duplicate model")
        names.add(model["name"])
        _sha256(model.get("model_sha256"), "model digest")
        thresholds = model.get("thresholds")
        if not isinstance(thresholds, list) or len(thresholds) != 8 or any(type(x) is not int or not 0 <= x <= 256 for x in thresholds):
            raise ValueError("invalid thresholds")
        cohorts = model.get("cohorts")
        if not isinstance(cohorts, list) or len(cohorts) != 2:
            raise ValueError("missing fixed or rotating cohort")
        identities: dict[str, tuple[str, int, str, int]] = {}
        for cohort in cohorts:
            identity = _validate_cohort(cohort, week)
            if identity[0] in identities:
                raise ValueError("duplicate cohort")
            identities[identity[0]] = identity
        if set(identities) != {"fixed", "rotating"}:
            raise ValueError("missing fixed or rotating cohort")
        if shared_cohorts is None:
            shared_cohorts = identities
        elif identities != shared_cohorts:
            raise ValueError("models disagree on cohort identity")
    return True


def _metadata(report: dict[str, Any], meta: dict[str, Any] | None) -> tuple[str, dt.datetime, str]:
    if (not isinstance(meta, dict) or meta.get("branch") != "main" or
            meta.get("status") != "completed"):
        raise ValueError("report is not from a completed main run")
    if "source_commit" in meta and meta["source_commit"] != report["source"]["commit"]:
        raise ValueError("metadata source commit disagrees with report")
    run_id = meta.get("run_id", meta.get("id"))
    if type(run_id) is int:
        run_id = str(run_id)
    if not isinstance(run_id, str) or not re.fullmatch(r"[1-9][0-9]{0,19}", run_id):
        raise ValueError("invalid run id")
    timestamp_fields = [key for key in ("completed_at", "run_updated_at") if key in meta]
    if len(timestamp_fields) != 1:
        raise ValueError("metadata must contain exactly one run timestamp")
    try:
        timestamp = meta[timestamp_fields[0]]
        if not isinstance(timestamp, str):
            raise ValueError("timestamp must be a string")
        instant = dt.datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
        if instant.tzinfo is None:
            raise ValueError("timezone required")
        instant = instant.astimezone(dt.timezone.utc)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError("invalid run timestamp") from exc
    iso = instant.isocalendar()
    week = f"{iso.year:04d}-W{iso.week:02d}"
    if week != report["week"] or ("week" in meta and meta["week"] != week):
        raise ValueError("report week disagrees with completion week")
    return week, instant, run_id


def _read_metadata(path: Path, report_raw: bytes | None = None) -> dict[str, Any]:
    # The bound applies to both inputs; the sidecar binds trusted run metadata
    # to these exact artifact bytes rather than to a filename alone.
    raw = _read_bytes(path, MAX_REPORT_BYTES) if report_raw is None else report_raw
    meta = _read(Path(str(path) + ".meta"), MAX_METADATA_BYTES)
    if meta.get("report_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("metadata report digest disagrees with artifact")
    return meta


def _read_bytes(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"input exceeds {limit} bytes")
    return raw


def _counts(cohort: dict[str, Any]) -> dict[str, dict[str, int]]:
    # E is the compare.py loss: initially missed attacks plus fully unflagged
    # searches. B is benign anchors flagged after the search.
    attack = cohort["attack_search"]
    benign = cohort["benign_search"]
    return {"E": {"count": sum(row["total"] - row["initially_flagged"] + row["fully_unflagged"] for row in attack),
                  "denominator": sum(row["total"] for row in attack)},
            "B": {"count": benign["finally_flagged"], "denominator": benign["total"]}}


def build(current: dict[str, Any], prior: list[dict[str, Any]],
          current_metadata: dict[str, Any] | None = None,
          prior_metadata: list[dict[str, Any] | None] | None = None) -> dict[str, Any]:
    validate(current)
    if current_metadata is None:
        current_metadata = current.get("run")
    if prior_metadata is None:
        prior_metadata = [report.get("run") for report in prior]
    if len(prior) != len(prior_metadata) or len(prior) > MAX_PRIOR_REPORTS:
        raise ValueError("historical report and metadata selection disagree")
    current_week, current_time, current_id = _metadata(current, current_metadata)
    selected: dict[str, tuple[dt.datetime, str, dict[str, Any]]] = {}
    seen_ids = {current_id}
    skipped_schema1 = 0
    incompatible = 0
    for report, meta in zip(prior, prior_metadata):
        try:
            compatible = validate(report, allow_old=True)
        except ValueError:
            incompatible += 1
            continue
        if not compatible:
            skipped_schema1 += 1
            continue
        try:
            week, timestamp, run_id = _metadata(report, meta)
        except ValueError:
            incompatible += 1
            continue
        if run_id in seen_ids:
            raise ValueError("duplicate historical run selection")
        seen_ids.add(run_id)
        previous = selected.get(week)
        if previous is None or (timestamp, int(run_id)) > (previous[0], int(previous[1])):
            selected[week] = (timestamp, run_id, report)
    # Emit the 13 most recent ISO weeks ending with the current report's week.
    year, week_number = map(int, current_week.split("-W"))
    end = dt.date.fromisocalendar(year, week_number, 1)
    weeks = [(end - dt.timedelta(weeks=offset)).isocalendar() for offset in range(12, -1, -1)]
    week_names = [f"{item.year:04d}-W{item.week:02d}" for item in weeks]
    previous = selected.get(current_week)
    if previous is None or (current_time, int(current_id)) > (previous[0], int(previous[1])):
        selected[current_week] = (current_time, current_id, current)
    selected = {week: value for week, value in selected.items() if week in week_names}
    versions: dict[str, Any] = {}
    suite_keys = sorted({(r["suite_version"], r["evaluation_sha256"]) for _, _, r in selected.values()})
    version_counts: dict[int, int] = {}
    for version, _digest in suite_keys:
        version_counts[version] = version_counts.get(version, 0) + 1
    for version, digest in suite_keys:
        key = str(version) if version_counts[version] == 1 else f"{version}@{digest}"
        version_reports = {week: report for week, (_, _, report) in selected.items()
                           if report["suite_version"] == version and report["evaluation_sha256"] == digest}
        cohort_rows = {}
        for cohort in ("fixed", "rotating"):
            rows = []
            for week in week_names:
                report = version_reports.get(week)
                model_rows = []
                if report:
                    for model in report["models"]:
                        cohort_data = next(item for item in model["cohorts"] if item["name"] == cohort)
                        model_rows.append({"id": model["name"], "model_sha256": model["model_sha256"],
                                           "thresholds": model["thresholds"],
                                           "seed": cohort_data["seed"], "corpus_sha256": cohort_data["corpus_sha256"],
                                           "cases": cohort_data["cases"], **_counts(cohort_data)})
                rows.append({"week": week, "present": report is not None,
                             "models": model_rows})
            cohort_rows[cohort] = rows
        versions[key] = {"suite_version": version, "evaluation_sha256": digest, "cohorts": cohort_rows}
    return {"schema_version": 1, "weeks": week_names, "suite_versions": versions,
            "skipped_schema1": skipped_schema1, "incompatible_reports": incompatible}


def render(trend: dict[str, Any]) -> str:
    lines = ["# Robustness trend", "",
             "Synthetic aggregate counts. E is initially missed attacks plus fully unflagged searches. B is benign anchors flagged after search.",
             "Fixed and rotating cohorts are reported separately; denominators are per model and cohort.", ""]
    lines += [f"Historical schema 1 skipped: {trend['skipped_schema1']}; incompatible reports: {trend['incompatible_reports']}.", ""]
    for version, suite in trend["suite_versions"].items():
        lines += [f"## Suite `{version}`", "", f"Evaluation SHA-256: `{suite['evaluation_sha256']}`.", ""]
        for cohort, rows in suite["cohorts"].items():
            lines += [f"### {cohort.title()} cohort", "", "| ISO week | Model | Cases | E | B |", "|---|---|---:|---:|---:|"]
            for row in rows:
                if not row["present"]:
                    lines.append(f"| {row['week']} | missing | — | — | — |")
                for model in row["models"]:
                    lines.append(f"| {row['week']} | {model['id']} (`{model['model_sha256'][:12]}`) | {model['cases']} | "
                                 f"{model['E']['count']}/{model['E']['denominator']} | "
                                 f"{model['B']['count']}/{model['B']['denominator']} |")
            lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("current", type=Path)
    parser.add_argument("prior_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args(argv)
    files = sorted(args.prior_dir.glob("*.json"))
    if len(files) > MAX_PRIOR_REPORTS:
        raise ValueError("too many prior reports")
    paths = [args.current, *files]
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("duplicate report file selection")
    current_raw = _read_bytes(args.current, MAX_REPORT_BYTES)
    current = _parse_json(current_raw)
    current_meta = current.get("run") if "run" in current else _read_metadata(args.current, current_raw)
    prior_raw = [_read_bytes(path, MAX_REPORT_BYTES) for path in files]
    prior = [_parse_json(raw) for raw in prior_raw]
    prior_meta = [None if report.get("schema_version") == 1 else
                  report["run"] if "run" in report else _read_metadata(path, raw)
                  for path, raw, report in zip(files, prior_raw, prior)]
    result = build(current, prior, current_meta, prior_meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "trend.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "trend.md").write_text(render(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
