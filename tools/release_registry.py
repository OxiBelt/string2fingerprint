"""Check crates.io's official sparse index for safe, idempotent publishing."""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request

INDEX_URL = "https://index.crates.io/st/ri/string2fingerprint"
MAX_INDEX_BYTES = 4 * 1024 * 1024


def entries() -> list[dict[str, object]]:
    request = urllib.request.Request(INDEX_URL, headers={"User-Agent": "string2fingerprint-release"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            if response.status != 200 or response.geturl() != INDEX_URL:
                raise RuntimeError("unexpected response from crates.io index")
            data = response.read(MAX_INDEX_BYTES + 1)
    except urllib.error.HTTPError as error:
        if error.code == 404 and error.geturl() == INDEX_URL:
            return []
        raise
    if not data or len(data) > MAX_INDEX_BYTES:
        raise RuntimeError("crates.io index is empty or exceeds the response limit")
    items = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    if any(not isinstance(item, dict) or item.get("name") != "string2fingerprint"
           or not isinstance(item.get("vers"), str) or type(item.get("yanked")) is not bool
           or not isinstance(item.get("cksum"), str) or not re.fullmatch(r"[0-9a-f]{64}", item["cksum"])
           for item in items):
        raise RuntimeError("crates.io index returned invalid entries")
    return items


def find(version: str) -> dict[str, object] | None:
    matches = [item for item in entries() if item["vers"] == version]
    if len(matches) > 1:
        raise RuntimeError("crates.io index returned multiple entries for the same version")
    return matches[0] if matches else None


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in {"check", "verify"}:
        print("usage: release_registry.py check|verify VERSION SHA256", file=sys.stderr)
        return 2
    action, version, digest = sys.argv[1:]
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        print("invalid expected archive digest", file=sys.stderr)
        return 2
    try:
        if action == "check":
            item = find(version)
            if item is None:
                print("publish=true")
            elif item.get("yanked") is True or item.get("cksum") != digest:
                raise RuntimeError("existing crates.io version is yanked or has a different archive checksum")
            else:
                print("publish=false")
            return 0
        for attempt in range(8):
            item = find(version)
            if item is not None:
                if item.get("yanked") is True or item.get("cksum") != digest:
                    raise RuntimeError("published crates.io version checksum or yank state does not match")
                return 0
            time.sleep(min(2**attempt, 30))
        raise RuntimeError("published version did not appear in the official crates.io index")
    except (OSError, UnicodeError, json.JSONDecodeError, RuntimeError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
