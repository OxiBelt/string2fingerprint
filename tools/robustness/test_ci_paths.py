"""Changed-path checks that keep the required PR job present and meaningful."""

import unittest

import ci_paths


class ClassifyTest(unittest.TestCase):
    def test_documentation_only_skips_expensive_jobs(self):
        self.assertEqual(ci_paths.classify({"README.md", "docs/design.md"}),
                         {"measure": False, "overlap": False, "replay": False})

    def test_candidate_does_not_retrain_or_reaudit(self):
        self.assertEqual(ci_paths.classify({"models/candidates/manifest.json",
                                            "models/candidates/fast.s2fp"}),
                         {"measure": True, "overlap": False, "replay": False})

    def test_data_and_evaluator_change_are_fully_checked(self):
        for path in ("tools/robustness/cases.py", "tools/train/dataset.py",
                     "tests/data/attacks.tsv", "models/default.s2fp"):
            with self.subTest(path=path):
                self.assertEqual(ci_paths.classify({path}),
                                 {"measure": True, "overlap": True, "replay": True})

    def test_baseline_and_comparator_change_trigger_measurement(self):
        self.assertTrue(ci_paths.classify({"tools/robustness/baselines/shipped-smoke.json"})["measure"])
        self.assertTrue(ci_paths.classify({"tools/robustness/compare.py"})["measure"])
        self.assertTrue(ci_paths.classify({"tools/robustness/compare.py"})["replay"])
        self.assertTrue(ci_paths.classify({"tools/robustness/ci_replay.py"})["replay"])
        self.assertTrue(ci_paths.classify({"tools/robustness/baselines/replay-smoke-x86_64.json"})["replay"])


if __name__ == "__main__":
    unittest.main()
