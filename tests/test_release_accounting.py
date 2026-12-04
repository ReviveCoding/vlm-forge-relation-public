import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from release_accounting import Journal, training_donors, record_selection, record_targets, summarize_journal


class AccountingTests(unittest.TestCase):
    def test_interrupted_timed_block_flushes_partial_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            journal = Journal(Path(tmp) / "ledger.jsonl")
            with self.assertRaises(KeyboardInterrupt):
                with journal.timed_block("arm", 2):
                    with journal.attempt("student_update", original="p"):
                        raise KeyboardInterrupt()
            rows = [json.loads(s) for s in journal.path.read_text().splitlines()]
            self.assertEqual([(r["event"], r["status"]) for r in rows], [
                ("training_block","started"), ("student_update","started"),
                ("student_update","failed"), ("training_block","failed")])
            self.assertEqual(rows[-1]["error"], "KeyboardInterrupt")

    def test_donors_never_select_reserved_first_source(self):
        rows = [dict(id=k, values=[2, 3, 4, 5]) for k in ("final", "train")]
        roles = {"final": "final_confirmation", "train": "retention_train"}
        self.assertEqual(list(training_donors(rows, roles)), [(1, rows[1])])
        with self.assertRaises(ValueError):
            list(training_donors(rows, {"final": "final_confirmation"}))

    def test_attempts_selection_and_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "events.jsonl"
            journal = Journal(log)
            keys = list("abcd")
            journal.write("inventory", queries=keys, already_recorded=[], validation_run=False)
            with self.assertRaises(TimeoutError):
                with journal.attempt("teacher_batch", queries=keys, validation=[False]*4):
                    raise TimeoutError()
            with journal.attempt("teacher_batch", queries=keys, validation=[True]*4):
                pass
            record_selection(journal, "arm", 0, list("abcdefgh"), {1,5}, rng_seed=[7])
            with journal.attempt("student_update", arm="arm", original="b"):
                journal.write("teacher_cache_used", arm="arm", original="b")
            rows = [json.loads(s) for s in log.read_text().splitlines()]
            batches = [r for r in rows if r["event"] == "teacher_batch"]
            self.assertEqual([r["status"] for r in batches], ["started","failed","started","completed"])
            self.assertEqual(len({r["attempt"] for r in batches}), 2)
            self.assertEqual(sum("seconds" in r for r in batches), 2)
            assignment = next(r for r in rows if r["event"] == "selection")
            self.assertEqual(assignment["inclusion_probability"], [0.25]*8)
            self.assertEqual(assignment["selected"], ["b","f"])
            self.assertEqual(sum(r["event"]=="student_update" and r["status"]=="completed" for r in rows), 1)
            self.assertEqual(sum(r["event"]=="teacher_cache_used" for r in rows), 1)
            totals = summarize_journal(log)
            self.assertEqual(totals["teacher_queries"]["planned"], 4)
            self.assertEqual(totals["teacher_queries"]["completed_unique"], 4)
            self.assertEqual(totals["query_attempts"], 8)
            self.assertEqual(totals["repeat_query_attempts"], 4)
            self.assertEqual(totals["attempts"]["teacher_batch"], {"failed":1,"completed":1})

    def test_teacher_target_dispositions(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "responses.jsonl"
            rows = [dict(image_id="parent", query_id=q, code=c) for q,c in
                    (("identity",0),("identity_repeat",0),("alternate",1))]
            source.write_text("".join(json.dumps(r)+"\n" for r in rows))
            journal = Journal(Path(tmp) / "ledger.jsonl")
            record_targets(journal, {"parent"}, [source])
            events = [json.loads(s) for s in journal.path.read_text().splitlines()]
            self.assertEqual([e["disposition"] for e in events], ["training_target","repeat_check","unused_for_training"])

    def test_rebuilding_response_summary_is_atomic_and_idempotent(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            journal = Journal(root / "teacher_targets.jsonl")
            journal.write("inventory", queries=["q"])
            sources = []
            for name in ("e4", "e5"):
                source = root / name / "rows.jsonl"
                source.parent.mkdir()
                source.write_text(json.dumps(dict(image_id="i", query_id="q", code=0))+"\n")
                sources.append(source)
            with patch("os.fsync", wraps=__import__("os").fsync) as fsync:
                record_targets(journal, {"i"}, sources)
                self.assertLessEqual(fsync.call_count, 2)
            original = journal.path.read_bytes()
            record_targets(journal, {"i"}, sources)
            self.assertEqual(journal.path.read_bytes(), original)
            self.assertEqual(summarize_journal(journal.path)["response_dispositions"], {"training_target": 2})
            sources[-1].write_text("{")
            with self.assertRaises(ValueError):
                record_targets(journal, {"i"}, sources)
            self.assertEqual(journal.path.read_bytes(), original)
