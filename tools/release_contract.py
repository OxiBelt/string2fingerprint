"""Validate tag, manifest, changelog, and archive inputs for a release."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STABLE = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\Z")
BETA = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)-beta\.[1-9][0-9]*\Z")


def release_section(version: str, changelog: str) -> tuple[str, bool]:
    if not (STABLE.fullmatch(version) or BETA.fullmatch(version)):
        raise ValueError(f"unsupported release version: {version}")
    expected = f"## {version}"
    lines = changelog.replace("\r\n", "\n").splitlines()
    matches = [index for index, line in enumerate(lines) if line == expected]
    if len(matches) != 1:
        raise ValueError(f"CHANGELOG.md must contain exactly one {expected!r} heading")
    start = matches[0] + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    body = "\n".join(lines[start:end]).strip("\n")
    if not body.strip():
        raise ValueError(f"changelog section {expected!r} is empty")
    if len(body.encode("utf-8")) >= 32 * 1024:
        raise ValueError("changelog section exceeds the 32 KiB release-notes limit")
    return body + "\n", "-beta." in version


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def validate(version: str, revision: str) -> tuple[str, bool]:
    if not (STABLE.fullmatch(version) or BETA.fullmatch(version)):
        raise ValueError("unsupported release version")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("release event must identify a full Git object SHA")
    tag = f"refs/tags/{version}"
    if (os.environ.get("GITHUB_REPOSITORY") != "OxiBelt/string2fingerprint"
            or os.environ.get("GITHUB_REF") != tag):
        raise ValueError("release must run in the canonical repository from the exact tag ref")
    commit = git("rev-parse", f"{tag}^{{commit}}")
    if git("rev-parse", "HEAD") != commit or git("rev-parse", f"{revision}^{{commit}}") != commit:
        raise ValueError("tag commit, checkout, and release event revision differ")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "refs/remotes/origin/main"],
                   cwd=ROOT, check=True)
    manifest = tomllib.loads((ROOT / "Cargo.toml").read_text())
    package = manifest["package"]
    if package.get("name") != "string2fingerprint" or package.get("version") != version:
        raise ValueError("tag version or package name does not match Cargo.toml")
    if package.get("publish") != ["crates-io"]:
        raise ValueError('Cargo.toml must explicitly set publish = ["crates-io"]')
    body, prerelease = release_section(version, (ROOT / "CHANGELOG.md").read_text())
    return body, prerelease


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("version")
    parser.add_argument("revision")
    parser.add_argument("--body-output", type=Path, required=True)
    parser.add_argument("--digest-output", type=Path, required=True)
    parser.add_argument("--target-dir", type=Path, required=True)
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    try:
        body, _ = validate(args.version, args.revision)
        args.body_output.write_text(body)
        command = ["cargo", "package", "--locked", "--registry", "crates-io", "--all-features",
                   "--target-dir", str(args.target_dir)]
        if args.no_verify:
            command.append("--no-verify")
        subprocess.run(command, cwd=ROOT, check=True)
        archive = args.target_dir / "package" / f"string2fingerprint-{args.version}.crate"
        if archive.stat().st_size > 10_000_000:
            raise ValueError("crate archive exceeds the crates.io size limit")
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        args.digest_output.write_text(digest + "\n")
        print(digest)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
