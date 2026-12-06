"""CPU-only regressions for the approved PASS 2 findings."""
import copy
import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import test_pilot_integrity as fixture

ocr = fixture.ocr
binding = fixture.binding
ROOT = Path(__file__).resolve().parents[1]


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        asset = os.environ.get("G3_RELEASE_FOR_TESTS")
        if not asset:
            self.skipTest("requires the locally restored reference files")
        self.rows = ocr.read_csv(Path(asset) / "results/reference_v2/predictions.csv")

    def test_split_and_route_contract(self):
        ocr.validate_reference(self.rows)
        first = self.rows[0]
        other = next(r for r in self.rows if r["split"] != first["split"])
        for key in ("id", "sha256"):
            rows = copy.deepcopy(self.rows)
            for row in rows:
                if row["id"] == other["id"]:
                    row[key] = first[key]
            with self.subTest(key=key), self.assertRaises(ValueError):
                ocr.validate_reference(rows)
        blank = next(i for i, r in enumerate(self.rows) if r["called"] == "1")
        for field in ("called", "hybrid"):
            rows = copy.deepcopy(self.rows)
            rows[0][field], rows[blank][field] = rows[blank][field], rows[0][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                ocr.validate_reference(rows)

    def test_modified_coherent_reference_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.csv"
            self.rows[0]["gold"] += "changed"
            fixture.reference.table(path, self.rows)
            with self.assertRaisesRegex(ValueError, "reference"):
                ocr.read_csv(path)

    def test_ocr_decision_reasons(self):
        for a, ca, b, cb, reason in [
            ("", 0, "", 0, "no_text"), ("A", 95, "A", 95, "too_short"),
            ("cat", 85, "", 0, "disagreement"), ("cat", 84, "CAT", 99, "low_confidence"),
            ("cat", 85, "CAT", 85, "accepted"),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(ocr.consensus_reason(a, ca, b, cb), reason)
        im = Mock()
        with patch.object(ocr.Image, "open") as image:
            image.return_value.__enter__.return_value = im
            values = ocr.candidates(Path("x"), Mock(), Mock(return_value=(None, [])), Mock(), Mock())
            self.assertEqual([v[-1] for v in values.values()], ["no_bars"] * 2)
            lengths = Mock()
            lengths.tolist.return_value = [5, 5, 2, 2]
            values = ocr.candidates(Path("x"), Mock(return_value=lengths),
                                    Mock(return_value=("v_bar", list(range(4)))), Mock(), Mock())
            self.assertEqual([v[-1] for v in values.values()], ["length_tie"] * 2)


class BindingTests(unittest.TestCase):
    def test_finalize_published_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stack, model, guard = fixture.RunAccountingTests().binding_env(root)
            with stack:
                with patch.object(binding.RunState, "finish", side_effect=KeyboardInterrupt()), self.assertRaises(KeyboardInterrupt):
                    binding.main()
                dest = root / "results/e7/synthetic"
                summary = dest / "summary.json"
                initial = summary.read_bytes()
                summary.write_text("{}")
                with self.assertRaises(ValueError):
                    binding.main()
                self.assertEqual(summary.read_text(), "{}")
                summary.write_bytes(initial)
                protocol_path = dest / "protocol.json"
                protocol = json.loads(protocol_path.read_text())
                protocol["script_sha256"] = binding.PREVIOUS_BINDING_SCRIPT
                protocol.pop("inference_runtime")
                fixture.write_json(protocol_path, protocol)
                model.reset_mock()
                guard.reset_mock()
                with patch.object(binding, "verified_manifest", side_effect=AssertionError("no new inference")):
                    binding.main()
                model.assert_not_called()
                guard.assert_not_called()
                self.assertEqual(summary.read_bytes(), initial)
                self.assertEqual(json.loads((dest / "run_state.json").read_text())["status"], "complete")

    def test_actual_assets_and_runtime_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stack, model, _ = fixture.RunAccountingTests().binding_env(root)
            with stack:
                model.side_effect = RuntimeError("pause")
                with self.assertRaises(RuntimeError):
                    binding.main()
                model.reset_mock()
                with patch.object(binding, "inference_runtime", return_value={"transformers": "changed"}):
                    with self.assertRaisesRegex(ValueError, "protocol"):
                        binding.main()
                asset = root / "work/models/student/config.json"
                asset.write_bytes(b"b")
                with self.assertRaisesRegex(ValueError, "config.json"):
                    binding.main()
                model.assert_not_called()

    def test_lfs_digest_and_unlisted_processor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "student"
            weights.mkdir()
            model = weights / "model.safetensors"
            model.write_bytes(b"abc")
            pinned = root / "pinned.json"
            manifest = [{"rfilename": model.name, "size": 3, "lfs": {"sha256": hashlib.sha256(b"abc").hexdigest()}}]
            fixture.write_json(pinned, manifest)
            local = weights / "source_manifest.json"
            local.write_bytes(pinned.read_bytes())
            self.assertEqual(binding.verified_manifest(weights, pinned), hashlib.sha256(local.read_bytes()).hexdigest())
            model.write_bytes(b"xyz")
            with self.assertRaisesRegex(ValueError, "checksum"):
                binding.verified_manifest(weights, pinned)
            model.write_bytes(b"abc")
            (weights / "processor_config.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unlisted"):
                binding.verified_manifest(weights, pinned)


class RepositoryTests(unittest.TestCase):
    def test_restored_assets_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True)
            (repo / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
            cmd = ["git", "-c", f"core.excludesFile={os.devnull}", "check-ignore", "--no-index", "-q"]
            for name in ("work/chartqa/test/png/example.png", "work/models/teacher/model.safetensors",
                         "reference_kit/evidence/example.zip", "runtime/ocr/bin/tesseract", ".venv-cpu/bin/python"):
                self.assertEqual(subprocess.run([*cmd, name], cwd=repo).returncode, 0, name)
            summary = "results/reference_v2/summary.json"
            self.assertEqual(subprocess.run([*cmd, summary], cwd=repo).returncode, 1, summary)

    def test_index_matches_reference_units(self):
        index = (ROOT / "RESULTS_INDEX.md").read_text()
        data = json.loads((ROOT / "results/reference_v2/summary.json").read_text())
        for cohort in ("archived_97", "corrected_96"):
            for method in ("ocr", "hybrid"):
                row = data[cohort]
                self.assertIn(f"| {cohort} | {method} | {row['correct'][method]}/{row['questions']} | "
                              f"{row['both_correct'][method]}/{row['charts']} |", index)
