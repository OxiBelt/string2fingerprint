#!/usr/bin/env python3
"""Check that minikube loaded the exact local replay image content."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def verify(local: dict, node: dict, expected_local_id: str) -> str:
    image = node["info"]["imageSpec"]
    if local["Id"] != expected_local_id:
        raise ValueError("local image tag changed after build")
    if local["RootFS"]["Layers"] != image["rootfs"]["diff_ids"]:
        raise ValueError("minikube image root filesystem differs from local build")
    for field in ("User", "Entrypoint", "WorkingDir", "Env"):
        if local["Config"][field] != image["config"][field]:
            raise ValueError(f"minikube image {field} differs from local build")
    image_id = node["status"]["id"]
    if not isinstance(image_id, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image_id):
        raise ValueError("minikube image ID is invalid")
    return image_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("local", type=Path)
    parser.add_argument("node", type=Path)
    parser.add_argument("expected_local_id")
    args = parser.parse_args()
    local = json.loads(args.local.read_text())[0]
    node = json.loads(args.node.read_text())
    print(verify(local, node, args.expected_local_id))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
