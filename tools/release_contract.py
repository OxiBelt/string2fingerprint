"""Check the development version and stage a crate from an exact release tag."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tomllib
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "train"))
from model_reference import parse_model

NAME = "string2fingerprint"
DEV = "0.0.0-dev"
LOCKFILES = ("Cargo.lock", "tests/downstream/Cargo.lock", "fuzz/Cargo.lock")
MODELS = tuple(f"models/{name}.s2fp" for name in ("compact", "default", "large", "strict"))
METADATA = ("Cargo.toml", *LOCKFILES)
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


def git(*args: str, root: Path | None = None) -> str:
    return subprocess.check_output(["git", *args], cwd=root or ROOT, text=True).strip()


def own_package(lockfile: str) -> dict:
    packages = [item for item in tomllib.loads(lockfile).get("package", [])
                if item.get("name") == NAME and "source" not in item]
    if len(packages) != 1:
        raise ValueError(f"expected exactly one local {NAME} package")
    return packages[0]


def check_metadata(read, version: str, publish: bool | list[str]) -> None:
    for path in METADATA:
        try:
            content = read(path)
            if path == "Cargo.toml":
                package = tomllib.loads(content)["package"]
                actual = package.get("publish")
                if package.get("name") != NAME or actual != publish or type(actual) is not type(publish):
                    raise ValueError(f"expected package {NAME} and publish = {publish!r}")
            else:
                package = own_package(content)
            if package.get("version") != version:
                raise ValueError(f"expected {NAME} version {version}")
        except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
            raise ValueError(f"{path}: {error}") from error


def check_dev(revision: str, base: str | None = None) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("development check requires a full commit SHA")
    commits = [git("rev-parse", f"{revision}^{{commit}}")]
    if base is not None:
        if not re.fullmatch(r"[0-9a-f]{40}", base):
            raise ValueError("development check requires a full base commit SHA")
        subprocess.run(["git", "merge-base", "--is-ancestor", base, revision], cwd=ROOT, check=True)
        commits.extend(sha for sha in git("rev-list", f"{base}..{revision}").splitlines()
                       if sha != revision)
    for commit in commits:
        try:
            check_metadata(lambda path: git("show", f"{commit}:{path}"), DEV, False)
        except ValueError as error:
            raise ValueError(f"{commit}: {error}") from error


def validate(version: str, revision: str, *, local: bool = False) -> tuple[str, bool]:
    if not (STABLE.fullmatch(version) or BETA.fullmatch(version)):
        raise ValueError("unsupported release version")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("release event must identify a full Git object SHA")
    tag = f"refs/tags/{version}"
    if local:
        if git("remote", "get-url", "origin") not in {
            "https://github.com/OxiBelt/string2fingerprint.git",
            "https://github.com/OxiBelt/string2fingerprint",
            "git@github.com:OxiBelt/string2fingerprint.git",
        }:
            raise ValueError("local staging requires the canonical origin")
    elif (os.environ.get("GITHUB_REPOSITORY") != "OxiBelt/string2fingerprint"
          or os.environ.get("GITHUB_REF") != tag):
        raise ValueError("release must run in the canonical repository from the exact tag ref")
    commit = git("rev-parse", f"{tag}^{{commit}}")
    if git("rev-parse", "HEAD") != commit or git("rev-parse", f"{revision}^{{commit}}") != commit:
        raise ValueError("tag commit, checkout, and release event revision differ")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, "refs/remotes/origin/main"],
                   cwd=ROOT, check=True)
    check_dev(commit)
    return release_section(version, git("show", f"{commit}:CHANGELOG.md"))


def patch_metadata(stage: Path, version: str) -> None:
    for path in METADATA:
        file = stage / path
        sections = re.split(r"(?m)(?=^\[\[?package\]\]?$)", file.read_text())
        matches = [i for i, section in enumerate(sections)
                   if section.startswith("[package]\n") or
                   (section.startswith("[[package]]\n") and f'name = "{NAME}"\n' in section
                    and not re.search(r"(?m)^source\s*=", section))]
        if len(matches) != 1:
            raise ValueError(f"{path}: cannot locate the local package section")
        index = matches[0]
        old = sections[index]
        new, versions = re.subn(r'^version = "0\.0\.0-dev"$', f'version = "{version}"',
                                old, flags=re.M)
        if path == "Cargo.toml":
            new, publish = re.subn(r"^publish = false$", 'publish = ["crates-io"]', new, flags=re.M)
            if publish != 1:
                raise ValueError(f"{path}: cannot locate publish = false")
        if versions != 1:
            raise ValueError(f"{path}: cannot locate the development version")
        sections[index] = new
        file.write_text("".join(sections))
    check_metadata(lambda path: (stage / path).read_text(), version, ["crates-io"])


def check_model(original: bytes, staged: bytes, version: str) -> None:
    model = parse_model(original)
    if parse_model(staged) != replace(model, library_requirement=f"={version}"):
        raise ValueError("staged model must change only its library requirement")


def check_stage(stage: Path) -> None:
    changed = set(git("diff", "--name-only", "--no-renames", "HEAD", "--", root=stage).splitlines())
    if (changed != set((*METADATA, *MODELS))
            or git("diff", "--cached", "--name-only", root=stage)
            or git("ls-files", "--others", root=stage)):
        raise ValueError("unexpected changes in release worktree")


def stage_release(stage: Path, target: Path, version: str, overlay: Path | None) -> None:
    if (stage.exists() or stage.is_relative_to(ROOT)
            or target.is_relative_to(ROOT) or target.is_relative_to(stage)):
        raise ValueError("use a fresh stage and an external target directory outside both checkouts")
    git("worktree", "add", "--detach", str(stage), "HEAD")
    patch_metadata(stage, version)
    if overlay is None:
        subprocess.run(["cargo", "build", "--locked", "--target-dir", str(target), "--example",
                        "model_info"], cwd=stage, check=True)
    elif {path.name for path in overlay.iterdir()} != {Path(path).name for path in MODELS}:
        raise ValueError("model artifact does not contain exactly the four staged models")
    for path in MODELS:
        original = (stage / path).read_bytes()
        model = stage / path
        if overlay is None:
            subprocess.run([str(target / "debug" / "examples" / "model_info"),
                            "--library-requirement", f"={version}", "--out", str(model),
                            str(model)], cwd=stage, check=True)
        else:
            model.write_bytes((overlay / model.name).read_bytes())
        staged = model.read_bytes()
        check_model(original, staged, version)
        print(f"{path}: {hashlib.sha256(original).hexdigest()} -> {hashlib.sha256(staged).hexdigest()}")
    check_stage(stage)


def verify_archive(archive: Path, stage: Path, version: str) -> str:
    if archive.stat().st_size > 10_000_000:
        raise ValueError("crate archive exceeds the crates.io size limit")
    with tarfile.open(archive, "r:gz") as package:
        def read(path: str) -> bytes:
            member = package.extractfile(f"{NAME}-{version}/{path}")
            if member is None:
                raise ValueError(f"archive member is not a file: {path}")
            with member:
                return member.read()

        manifest = tomllib.loads(read("Cargo.toml").decode())["package"]
        if manifest.get("name") != NAME or manifest.get("version") != version:
            raise ValueError("archive manifest does not identify the staged release")
        if own_package(read("Cargo.lock").decode()).get("version") != version:
            raise ValueError("archive lockfile does not identify the staged release")
        vcs = json.loads(read(".cargo_vcs_info.json"))
        if (vcs.get("git") != {"sha1": git("rev-parse", "HEAD", root=stage), "dirty": True}
                or vcs.get("path_in_vcs") != ""):
            raise ValueError("archive provenance does not identify the staged checkout")
        for path in MODELS:
            for member in (path, path.removesuffix(".s2fp") + ".golden"):
                if read(member) != (stage / member).read_bytes():
                    raise ValueError(f"archive contains unexpected {member} bytes")
    with archive.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    dev = commands.add_parser("check-dev")
    dev.add_argument("revision")
    dev.add_argument("--base")
    stage_parser = commands.add_parser("stage")
    stage_parser.add_argument("version")
    stage_parser.add_argument("revision")
    stage_parser.add_argument("--body-output", type=Path, required=True)
    stage_parser.add_argument("--digest-output", type=Path, required=True)
    stage_parser.add_argument("--target-dir", type=Path, required=True)
    stage_parser.add_argument("--stage-dir", type=Path, required=True)
    stage_parser.add_argument("--overlay", type=Path)
    stage_parser.add_argument("--local", action="store_true", help="validate canonical local origin")
    args = parser.parse_args()
    try:
        if args.command == "check-dev":
            check_dev(args.revision, args.base)
            return 0
        body, _ = validate(args.version, args.revision, local=args.local)
        stage, target = args.stage_dir.resolve(), args.target_dir.resolve()
        stage_release(stage, target, args.version, args.overlay)
        command = ["cargo", "package", "--allow-dirty", "--locked", "--registry", "crates-io",
                   "--all-features", "--target-dir", str(target)]
        if args.overlay is not None:
            command.append("--no-verify")
        subprocess.run(command, cwd=stage, check=True)
        archive = target / "package" / f"{NAME}-{args.version}.crate"
        if args.overlay is None:
            subprocess.run(["cargo", "test", "--locked", "--all-features", "--target-dir",
                            str(target)], cwd=stage, check=True)
        check_stage(stage)
        digest = verify_archive(archive, stage, args.version)
        args.body_output.write_text(body)
        args.digest_output.write_text(digest + "\n")
        print(digest)
    except (OSError, ValueError, KeyError, tarfile.TarError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
