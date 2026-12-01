"""Focused replay orchestration regressions."""

from __future__ import annotations

import struct
import tempfile
import unittest
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import replay


class ReplayTests(unittest.TestCase):
    def test_active_baselines_are_hash_checked_then_restated_as_run_local_copies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baselines = root / "baselines"
            baselines.mkdir()
            manifest = {"models": {}}
            for name in replay.PRESETS:
                data = f"frozen-{name}".encode()
                (baselines / f"{name}.s2fp").write_bytes(data)
                manifest["models"][name] = replay.sha256(data)
            (baselines / "manifest.json").write_text(__import__("json").dumps(manifest))
            (root / "Cargo.toml").write_text('[package]\nversion = "0.2.0-dev"\n')
            work = root / "work"
            work.mkdir()

            def restamp(command, **_kwargs):
                shutil.copyfile(command[-1], command[command.index("--out") + 1])
                return SimpleNamespace(stderr=b"")

            with (mock.patch.object(replay, "BASELINES", baselines),
                  mock.patch.object(replay, "ROOT", root),
                  mock.patch.object(replay, "run", side_effect=restamp) as command_run):
                lineage = replay.restated_baselines(work, root / "bin")
            self.assertEqual(set(lineage), set(replay.PRESETS))
            for name in replay.PRESETS:
                self.assertEqual(lineage[name]["library_requirement"], "^0.2.0-dev")
                self.assertEqual(lineage[name]["frozen_sha256"], manifest["models"][name])
                self.assertEqual(lineage[name]["active_sha256"], manifest["models"][name])
                self.assertEqual((baselines / f"{name}.s2fp").read_bytes(), f"frozen-{name}".encode())
            self.assertEqual(command_run.call_count, 4)

    def test_active_baseline_restating_rejects_frozen_hash_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baselines = root / "baselines"
            baselines.mkdir()
            for name in replay.PRESETS:
                (baselines / f"{name}.s2fp").write_bytes(name.encode())
            (baselines / "manifest.json").write_text('{"models": {"default": "wrong"}}')
            with (mock.patch.object(replay, "BASELINES", baselines),
                  mock.patch.object(replay, "ROOT", root),
                  mock.patch.object(replay, "run") as command_run):
                with self.assertRaisesRegex(ValueError, "frozen base model default digest mismatch"):
                    replay.restated_baselines(root / "work", root / "bin")
            command_run.assert_not_called()

    def test_prebuilt_binary_directory_is_resolved_before_hash_and_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("train", "replay_mine", "robustness_probe", "fingerprint_corpus", "model_info"):
                (root / name).write_bytes(b"example")
            relative = Path(os.path.relpath(root, Path.cwd()))
            self.assertEqual(replay.binaries(relative), root.resolve())

    def test_prepared_inputs_reject_tampered_splits_and_undeclared_external(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            replay.prepare(work, True, None, None, False)
            external = work / "external-retained.bin"
            external.write_bytes(replay.encode([(0, b"unexpected")]))
            with self.assertRaisesRegex(ValueError, "undeclared external"):
                replay.prepare(work, True, None, None, True)
            external.unlink()
            for name in ("val", "clean"):
                path = work / f"{name}.bin"
                original = path.read_bytes()
                path.write_bytes(original[:-1] + bytes((original[-1] ^ 1,)))
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"prepared {name} corpus differs"):
                    replay.prepare(work, True, None, None, True)
                path.write_bytes(original)

    def test_corpus_records_reject_truncation_and_oversize(self):
        self.assertEqual(replay.records(struct.pack("<IB", 3, 4) + b"abc"), [(4, b"abc")])
        for data in (b"\x01", struct.pack("<IB", 3, 4) + b"ab", struct.pack("<IB", 65537, 4)):
            with self.subTest(data=data[:5]), self.assertRaises(ValueError):
                replay.records(data)
        tiny = replay.encode([(4, b"ab")] * 3)
        with self.assertRaisesRegex(ValueError, "record count exceeds"):
            list(replay.iter_records(tiny, max_records=2))

    def test_score_parser_checks_flags_and_preserves_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "cases.bin"
            corpus.write_bytes(replay.encode([(4, b"attack"), (0, b"benign")]))
            thresholds = root / "thresholds"
            thresholds.write_bytes(struct.pack("<8H", *([128] * 8)))
            output = b"0\t4\t0,0,200,0,0,0,0,0\t4\t4\n1\t0\t0,0,0,0,0,0,0,0\t0\t0\n"
            with mock.patch.object(replay, "run", return_value=SimpleNamespace(stdout=output)):
                metrics, missed = replay.score_corpus(root / "probe", root / "model", thresholds, corpus)
            self.assertEqual(metrics["recall"]["sql_injection"], 1.0)
            self.assertEqual(metrics["benign_any_fpr"], 0.0)
            self.assertEqual(missed, [False, False])
            corrupt = output.replace(b"\t4\t4\n", b"\t0\t4\n", 1)
            with mock.patch.object(replay, "run", return_value=SimpleNamespace(stdout=corrupt)):
                with self.assertRaisesRegex(ValueError, "flags disagree"):
                    replay.score_corpus(root / "probe", root / "model", thresholds, corpus)

    def test_guardrail_blocks_benign_and_category_recall_regressions(self):
        base = {"benign_any_fpr": 0.01, "recall": {name: 0.9 for name in replay.CATEGORIES}}
        candidate = {"benign_any_fpr": 0.011, "recall": dict(base["recall"])}
        self.assertTrue(replay.within_guardrail(candidate, base))
        candidate["benign_any_fpr"] = 0.013
        self.assertFalse(replay.within_guardrail(candidate, base))
        candidate["benign_any_fpr"] = 0.011
        candidate["recall"]["sql_injection"] = 0.87
        self.assertFalse(replay.within_guardrail(candidate, base))

    def test_rewritten_evaluation_payload_never_enters_replay(self):
        buffer = {}
        summary = {"added": 0, "conflicts": 0, "overlap_rejected": 0}
        excluded = {b"held-out rewrite"}
        self.assertFalse(replay.add_failure(buffer, 4, b"held-out rewrite", excluded, summary))
        self.assertEqual(buffer, {})
        self.assertEqual(summary["overlap_rejected"], 1)
        self.assertTrue(replay.add_failure(buffer, 4, b"training rewrite", excluded, summary))
        self.assertFalse(replay.add_failure(buffer, 8, b"training rewrite", excluded, summary))
        self.assertEqual(buffer, {b"training rewrite": 4})
        self.assertEqual(summary["conflicts"], 1)

    def test_training_passes_external_and_all_anchor_batches_with_their_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            (work / "external-retained.bin").write_bytes(b"")
            originals = [work / "a.bin", work / "b.bin"]
            result = work / "run"
            with mock.patch.object(replay, "run", return_value=SimpleNamespace(stderr=b"")) as command_run:
                replay.train_candidate(work, result, work / "bin", work / "base.s2fp", "default", 1, 2,
                                       originals, work / "replay.bin")
            command = command_run.call_args.args[0]
            expected = ["--corpus", str(work / "clean.bin"), "--corpus", str(work / "external-retained.bin"),
                        "--weight", "0.1", "--corpus", str(originals[0]), "--corpus", str(originals[1]),
                        "--weight", "2", "--corpus", str(work / "replay.bin")]
            start = command.index("--corpus")
            self.assertEqual(command[start:start + len(expected)], expected)

    def test_external_snapshot_must_match_validated_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            work = root / "work"
            work.mkdir()
            external = root / "external.bin"
            external.write_bytes(replay.encode([(0, b"reviewed benign")]))
            manifest = root / "external.json"
            manifest.write_text("{}")
            fake_source = {"batches": [], "synthetic": {"seed": 11, "count": 10000},
                           "external": {"sha256": "0" * 64}}
            with (mock.patch.object(replay.dataset, "compose", return_value=iter(())),
                  mock.patch.object(replay, "evaluation_payloads", return_value=set()),
                  mock.patch.object(replay.replay_sources, "prepare_sources", return_value=fake_source)):
                with self.assertRaisesRegex(ValueError, "changed during preparation"):
                    replay.prepare(work, True, external, manifest, False)
            self.assertFalse((work / "external-retained.bin").exists())


if __name__ == "__main__":
    unittest.main()
