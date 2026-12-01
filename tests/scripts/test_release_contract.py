import importlib.util
import os
import subprocess
import tempfile
import urllib.error
import unittest
from pathlib import Path
from unittest.mock import patch

MODULE_PATH = Path(__file__).parents[2] / "tools" / "release_contract.py"
SPEC = importlib.util.spec_from_file_location("release_contract", MODULE_PATH)
release_contract = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(release_contract)
REGISTRY_SPEC = importlib.util.spec_from_file_location(
    "release_registry", MODULE_PATH.with_name("release_registry.py")
)
release_registry = importlib.util.module_from_spec(REGISTRY_SPEC)
REGISTRY_SPEC.loader.exec_module(release_registry)


class ReleaseSectionTests(unittest.TestCase):
    def test_stable_section_and_crlf_normalization(self):
        body, prerelease = release_contract.release_section(
            "1.2.3", "## Unreleased\r\n\r\n## 1.2.3\r\n\r\n- Stable\r\n"
        )
        self.assertEqual(body, "- Stable\n")
        self.assertFalse(prerelease)

    def test_beta_section(self):
        body, prerelease = release_contract.release_section(
            "1.2.3-beta.1", "## 1.2.3-beta.1\n\n- Beta\n"
        )
        self.assertEqual(body, "- Beta\n")
        self.assertTrue(prerelease)

    def test_rejects_ambiguous_or_empty_sections(self):
        for version, changelog in (
            ("01.2.3", "## 01.2.3\n- invalid\n"),
            ("1.2.3", "## 1.2.3\n- one\n## 1.2.3\n- two\n"),
            ("1.2.3", "## 1.2.3\n\n## Unreleased\n"),
        ):
            with self.subTest(version=version, changelog=changelog):
                with self.assertRaises(ValueError):
                    release_contract.release_section(version, changelog)

    def test_rejects_unexpected_event_ref(self):
        with patch.dict(os.environ, {"GITHUB_REPOSITORY": "OxiBelt/string2fingerprint",
                                     "GITHUB_REF": "refs/heads/main"}):
            with self.assertRaisesRegex(ValueError, "exact tag ref"):
                release_contract.validate("1.2.3", "a" * 40)

    def test_rejects_wrong_event_commit(self):
        with patch.dict(os.environ, {"GITHUB_REPOSITORY": "OxiBelt/string2fingerprint",
                                     "GITHUB_REF": "refs/tags/1.2.3"}), \
                patch.object(release_contract, "git", side_effect=["b" * 40, "b" * 40, "a" * 40]):
            with self.assertRaisesRegex(ValueError, "event revision differ"):
                release_contract.validate("1.2.3", "a" * 40)


class DevelopmentVersionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(release_contract, "ROOT", self.root))
        self.git("init", "-q")
        self.git("config", "user.name", "Fixture")
        self.git("config", "user.email", "fixture@example.invalid")
        self.manifest = '[package]\nname = "string2fingerprint"\nversion = "0.0.0-dev"\npublish = false\n'
        self.lock = 'version = 4\n\n[[package]]\nname = "string2fingerprint"\nversion = "0.0.0-dev"\n'
        (self.root / "Cargo.toml").write_text(self.manifest)
        for name in release_contract.LOCKFILES:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(self.lock)
        (self.root / "models").mkdir()
        for name in release_contract.MODELS:
            (self.root / name).write_bytes(b"development")
            (self.root / name).with_suffix(".golden").write_bytes(b"golden")
        self.base = self.commit()

    def git(self, *args):
        return subprocess.check_output(["git", *args], cwd=self.root, text=True).strip()

    def commit(self):
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        return self.git("rev-parse", "HEAD")

    def test_bump_and_revert_is_rejected_in_incoming_history(self):
        manifest = self.root / "Cargo.toml"
        manifest.write_text(self.manifest.replace("0.0.0-dev", "0.1.0"))
        bumped = self.commit()
        manifest.write_text(self.manifest)
        restored = self.commit()
        release_contract.check_dev(restored)
        with self.assertRaisesRegex(ValueError, f"{bumped}: Cargo.toml"):
            release_contract.check_dev(restored, self.base)

    def test_rejects_each_stale_lock_and_publishable_manifest(self):
        for path in release_contract.LOCKFILES:
            with self.subTest(path=path):
                file = self.root / path
                file.write_text(self.lock.replace("0.0.0-dev", "0.1.0"))
                with self.assertRaisesRegex(ValueError, path):
                    release_contract.check_dev(self.commit())
                file.write_text(self.lock)
        (self.root / "Cargo.toml").write_text(self.manifest.replace("false", '["crates-io"]'))
        with self.assertRaisesRegex(ValueError, "Cargo.toml.*publish"):
            release_contract.check_dev(self.commit())

    def test_stage_changes_only_the_local_package_version(self):
        registry = '\n[[package]]\nname = "string2fingerprint"\nversion = "0.0.0-dev"\nsource = "registry+fixture"\n'
        for path in release_contract.LOCKFILES:
            (self.root / path).write_text(self.lock + registry)
        release_contract.patch_metadata(self.root, "0.1.0-beta.1")
        for path in release_contract.LOCKFILES:
            self.assertEqual((self.root / path).read_text(),
                             self.lock.replace("0.0.0-dev", "0.1.0-beta.1") + registry)

    def test_stage_rejects_an_extra_file_or_modified_golden(self):
        release_contract.patch_metadata(self.root, "0.1.0")
        for name in release_contract.MODELS:
            (self.root / name).write_bytes(b"release")
        release_contract.check_stage(self.root)
        golden = self.root / "models/compact.golden"
        golden.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "unexpected changes"):
            release_contract.check_stage(self.root)
        golden.write_bytes(b"golden")
        (self.root / "extra").write_text("fixture")
        with self.assertRaisesRegex(ValueError, "unexpected changes"):
            release_contract.check_stage(self.root)


class ReleaseModelTests(unittest.TestCase):
    def test_rejects_wrong_model_and_wrong_requirement(self):
        models = MODULE_PATH.parents[1] / "models"
        original = (models / "compact.s2fp").read_bytes()
        wrong_model = (models / "large.s2fp").read_bytes()
        for data in (original, wrong_model):
            with self.assertRaisesRegex(ValueError, "only its library requirement"):
                release_contract.check_model(original, data, "0.1.0")


class RegistryTests(unittest.TestCase):
    def test_only_official_404_means_absent_crate(self):
        for url, status in ((release_registry.INDEX_URL, 404), (release_registry.INDEX_URL, 503),
                            ("https://example.org/index", 404)):
            error = urllib.error.HTTPError(url, status, "index error", {}, None)
            with self.subTest(url=url, status=status), \
                    patch.object(release_registry.urllib.request, "urlopen", side_effect=error):
                if status == 404 and url == release_registry.INDEX_URL:
                    self.assertEqual(release_registry.entries(), [])
                else:
                    with self.assertRaises(urllib.error.HTTPError):
                        release_registry.entries()

    def test_duplicate_version_is_ambiguous(self):
        with patch.object(release_registry, "entries", return_value=[{"vers": "1.2.3"}] * 2):
            with self.assertRaisesRegex(RuntimeError, "multiple entries"):
                release_registry.find("1.2.3")


if __name__ == "__main__":
    unittest.main()
