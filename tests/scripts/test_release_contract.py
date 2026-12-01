import importlib.util
import os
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
