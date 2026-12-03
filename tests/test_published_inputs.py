from pathlib import Path
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from study import questions
from verify_results import main as verify_scorecards


class PublishedInputs(unittest.TestCase):
    def test_scorecards(self):
        self.assertEqual(verify_scorecards(), dict(chartqa_cohort_question_rows=386,
                         publisher_paired_questions=86, font_permutation_charts=144, retention_fits=21,
                         reader_family_rows=144))

    def test_distributed_questions_match_every_registered_digest(self):
        with patch.dict(os.environ, G3_QUESTION_BANK=""):
            for key, expected in questions._pins().items():
                self.assertEqual(hashlib.sha256(questions.resolve(key).encode()).hexdigest(), expected)

    def test_registered_wording_is_checked(self):
        key = "g3q:test"
        value = "test-item"
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "fixture.json"
            path.write_text(json.dumps({key: value}))
            pins = {key: hashlib.sha256(value.encode()).hexdigest()}
            with patch.object(questions, "_pins", return_value=pins), patch.dict(os.environ, G3_QUESTION_BANK=str(path)):
                questions._registered_items.cache_clear()
                self.assertEqual(questions.resolve(key), value)
                path.write_text(json.dumps({key: "changed"}))
                questions._registered_items.cache_clear()
                with self.assertRaisesRegex(ValueError, "fingerprint"):
                    questions.resolve(key)
        self.assertEqual(questions.resolve("caller-item"), "caller-item")

    def test_scorecard_rejects_a_call_moved_between_cohorts(self):
        import verify_results as results
        rows = results.load_rows("chartqa_scores.csv")
        row = next(r for r in rows if r["cohort"] == "corrected_96" and r["called"] == "1")
        row["called"] = "0"
        report = json.loads((results.DATA / "summary.json").read_text())
        with patch.object(results, "load_rows", return_value=rows):
            with self.assertRaisesRegex(ValueError, "call assignment"):
                results.chartqa(report)

    def test_commands_work_outside_the_checkout(self):
        import subprocess
        root = Path(__file__).resolve().parents[1]
        env = os.environ.copy()
        env.pop("G3_ASSET_ROOT", None)
        with tempfile.TemporaryDirectory() as root_dir:
            def command(*args):
                return subprocess.run([str(root / "g3"), *args], cwd=root_dir, env=env,
                                      capture_output=True, text=True)
            score = command("scorecards")
            self.assertEqual(score.returncode, 0, score.stderr)
            self.assertEqual(json.loads(score.stdout)["retention_fits"], 21)
            plan = command("study", "p3", "plan", "--template")
            self.assertEqual(plan.returncode, 0, plan.stderr)
            self.assertIn(str(root / "assets"), plan.stdout)
            env["G3_ASSET_ROOT"] = root_dir
            unavailable = command("verify")
            self.assertEqual(unavailable.returncode, 2)
            self.assertIn("G3_ASSET_ROOT", unavailable.stderr)
