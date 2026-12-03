"""Offline contract regressions. No publisher bytes, GPU, real OCR, optimizer step or model loader."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from study import core, publisher, reading, statistics, validation, workflow
from study.fixture import atlas, row
import study_cli
import test_reference_integrity


class OfflineReferenceTests(test_reference_integrity.ReferenceTests):
    def setUp(self):
        self.rows = []
        for i in range(96):
            for t in core.TASKS:
                blank = t == "min" and i < 14
                self.rows.append(
                    dict(
                        id=str(i),
                        sha256=str(i),
                        split="test" if i < 48 else "validation",
                        task=t,
                        ocr="" if blank else "ocr",
                        called=str(int(blank)),
                        hybrid="q" if blank else "ocr",
                        qwen="q",
                        gold="gold",
                    )
                )


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_partial_crash_and_identity(self):
        run = core.Run(self.folder / "x")
        one = Mock(return_value={"answer": "X"})
        with run.open({"asset": "a"}):
            run.case(["one"], one)
            with self.assertRaises(KeyboardInterrupt):
                run.case(["two"], Mock(side_effect=KeyboardInterrupt))
            with (run.path / "attempts.jsonl").open("ab") as f:
                f.write(b'{"event":"partial"')
        with self.assertRaises(ValueError), run.open({"asset": "b"}):
            pass
        with run.open({"asset": "a"}):
            self.assertEqual(run.case(["one"], one), {"answer": "X"})
            self.assertEqual(run.case(["two"], lambda: {"n": 2}), {"n": 2})
            self.assertTrue(list(run.path.glob("unknown-*.json")))
            with (
                patch.object(run, "state", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                run.publish({"x": 3})
        with run.open({"asset": "a"}):
            run.publish({"x": 3})
        self.assertEqual(core.read(run.path / "run_state.json")["status"], "complete")
        one.assert_called_once()
        with (
            patch.dict(os.environ, G3_CODE_ROOT=str(self.folder)),
            self.assertRaisesRegex(ValueError, "code root"),
        ):
            core.provenance(self.folder, {}, self.folder)

    def test_actual_process_entry_without_real_inputs(self):
        import subprocess

        cmd = [str(core.ROOT / "g3")]
        env = {
            "PATH": "/usr/bin:/bin",
            "G3_CPU_PYTHON": sys.executable,
            "G3_ASSET_ROOT": str(self.folder / "sealed"),
        }
        for opt in ([], ["-O"]):
            command = [sys.executable, *opt, "-B", str(core.ROOT / "scripts/study_cli.py")] if opt else cmd
            data = json.loads(
                subprocess.check_output([*command, "preflight", "--package", "all", "--fixture"], env=env)
            )
            self.assertEqual(len(data["packages"]), 7)
            self.assertIsNone(data["experimental_results"])
            self.assertEqual(sum(data["adapter_calls"].values()) + data["protected_writes"], 0)
        p = study_cli.parser()
        for k, actions in workflow.ACTIONS.items():
            for action in actions:
                args = [
                    "study",
                    k,
                    action,
                    "--job",
                    "missing.json",
                    "--asset-root",
                    "/missing",
                    "--run",
                    "new",
                    "--output",
                    str(self.folder),
                ]
                self.assertTrue(p.parse_args(args + ["--execute"]).execute)
                self.assertFalse(study_cli.main(args)["job_opened"])

    def test_real_cli_journal_republication(self):
        label = self.folder / "input.json"
        core.pin(label, atlas())
        spec = self.folder / "job.json"
        core.pin(
            spec,
            dict(
                version=1,
                package="p0",
                action="inventory",
                config={},
                asset_id="fake",
                render_id="r",
                policy_id="p",
                inputs=dict(
                    inventory=dict(path=str(label), role="development", sha256=core.file_hash(label))
                ),
            ),
        )
        args = [
            "study",
            "p0",
            "inventory",
            "--job",
            str(spec),
            "--output",
            str(self.folder),
            "--run",
            "x",
            "--asset-root",
            str(self.folder / "assets"),
            "--execute",
        ]
        with (
            patch("study.core.commit", return_value="fake"),
            patch("study_cli.provenance", return_value={"asset": "fake"}),
        ):
            with (
                patch.object(core.Run, "publish", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                study_cli.main(args)
            with patch.object(study_cli, "execute", side_effect=AssertionError):
                study_cli.main(args)
            self.assertTrue(study_cli.main(args)["resumed_published"])
            original = label.read_bytes()
            label.write_text("{}")
            with self.assertRaisesRegex(ValueError, "consumed input changed"):
                study_cli.main(args)
            label.write_bytes(original)
            (self.folder / "x/questions.json").write_text("[2]")
            with self.assertRaises(ValueError):
                study_cli.main(args)

    def test_state_write_option_and_read_only_root(self):
        self.assertRaises(ValueError, core.safe_output, self.folder, core.ROOT / "results", "new")
        states = []
        for quiet, count in ((False, 2), (True, 1)):
            run = core.Run(self.folder / str(quiet), quiet)
            with (
                run.open({"fixture": True}),
                patch("study.core.atomic_json", wraps=core.atomic_json) as write,
            ):
                for _ in range(2):
                    run.state({"id": "fake", "status": "incomplete"})
                self.assertEqual(write.call_count, count)
            states.append((run.path / "run_state.json").read_bytes())
        self.assertEqual(*states)


class Enrollment(unittest.TestCase):
    def setUp(self):
        self.c = dict(
            row(0),
            wave="prospective",
            language="en",
            standalone=True,
            labeled=True,
            common_scale=True,
            magnitudes=[1, 3, 2, 4],
        )

    def test_round_robin_conflicts_and_denominators(self):
        def one(i, **changes):
            return self.c | row(i) | {"wave": "prospective"} | changes

        inputs = [
            one(1),
            one(2, original_sha="o1"),
            one(3, series="sealed"),
            one(4, magnitudes=[0, 1, 2, 3]),
            one(5, accessible=False),
        ]
        data = publisher.enroll(inputs, [], ["sealed"])
        self.assertEqual(data["counts"], dict(admitted=1, excluded=2, deferred=2))
        self.assertEqual(data["received"], 5)
        self.assertEqual(publisher.enroll(inputs[::-1], data["ledger"], ["sealed"]), data)
        self.assertRaises(
            ValueError, publisher.enroll, [one(1, parent="different")], data["ledger"], ["sealed"]
        )
        self.assertRaises(
            ValueError,
            publisher.enroll,
            [],
            [row(1), dict(row(2), series=row(1)["series"], wave="prospective")],
            [],
        )
        bad = atlas()
        bad["slots"][0]["source"] = "23"
        self.assertRaises(ValueError, workflow.inventory, bad)

    def test_blind_queue_pair_and_provisional(self):
        rows = [
            dict(
                id=i,
                task="max",
                series="S",
                orientation="h",
                length_bin=1,
                image=i,
                image_sha=i,
                crop=[1, 2, 3, 4],
                **flags,
            )
            for i, flags in [("a", {"suffix": True, "missed_wrong": True}), ("b", {"correct_control": True})]
        ]
        q = publisher.annotation_queue(rows)
        self.assertEqual(len(q["blind"]), 2)
        self.assertTrue(all("suffix" not in r for r in q["blind"]))
        one = dict(
            id="a",
            task="max",
            reader="R",
            text="cat",
            visibility="partial",
            crop_visibility="full",
            slot=0,
            uncertain=[1],
        )
        self.assertRaises(ValueError, publisher.adjudicate, q["blind"], [one, one], [])
        judged = publisher.adjudicate(q["blind"], [one, dict(one, reader="T")], [])
        self.assertEqual([r["state"] for r in judged], ["agreed", "provisional"])
        scores = publisher.visible_scores(
            judged,
            [dict(id="a", task="max", answer="cat")],
            [
                dict(id=i, task="max", text="catalog", categories=["cat", "dog", "two", "more"], slot=0)
                for i in ("a", "b")
            ],
        )
        self.assertEqual((scores["registered"], scores["readable"]), (2, 1))
        self.assertTrue(scores["rows"][0]["visible_correct"])
        self.assertFalse(scores["rows"][0]["source_correct"])
        pairs = [
            dict(id="a", task=t, original_sha="q", condition=c)
            for c in ("initial", "font")
            for t in core.TASKS
        ]
        self.assertEqual(len(publisher.pair_renders(pairs)), 2)
        self.assertRaises(ValueError, publisher.pair_renders, pairs[:-1])


class OCR(unittest.TestCase):
    def test_handdrawn_and_failure_states(self):
        from PIL import Image, ImageDraw

        im = Image.new("RGB", (96, 100), "white")
        draw = ImageDraw.Draw(im)
        boxes = [(8 + i * 20, 50 - v, 16 + i * 20, 50) for i, v in enumerate((20, 8, 18, 10))]
        for x, y, X, Y in boxes:
            draw.rectangle((x, y, X, Y), fill="blue")
            draw.rectangle((x - 3, 53, x + 2, 58), fill="black")
        e = Mock()
        e.regions.return_value = ("v_bar", boxes)
        e.word_regions.return_value = []
        e.frozen.return_value = ("ab", "ab")
        e.reread.return_value = ("AC", 85, "ac", 85)
        a = reading.read_image(im, e, "incumbent")
        b = reading.read_image(im, e, "reread")
        self.assertEqual([r["final"] for r in a], ["ab", "ab"])
        self.assertEqual([r["final"] for r in b], ["AC", "AC"])
        self.assertEqual(a[0]["bounds"], b[0]["bounds"])
        self.assertEqual(reading.table_answers(a[0]["table"], ("text", list("ABCD"))), ["A", "B"])
        for arm in reading.ARMS[1:6]:
            c = reading.read_image(im, e, arm)
            self.assertEqual([r["slot"] for r in c], [0, 1])
            for i, r in enumerate(c[0]["table"]):
                _, limits = list(reading.windows(im.size, boxes, "v_bar"))[i]
                self.assertTrue(
                    all(r["bounds"][k] >= limits[k] for k in (0, 1))
                    and all(r["bounds"][k] <= limits[k] for k in (2, 3))
                )
        e.frozen.side_effect = OSError("failed")
        self.assertEqual(reading.read_image(im, e)[0]["status"], "ocr_failure")
        e.regions.return_value = (None, [])
        e.alternate.return_value = ("v_bar", boxes)
        self.assertEqual(reading.read_image(im, e)[0]["status"], "no_four_boxes")
        self.assertEqual(reading.read_image(im, e, "geometry")[0]["slot"], 0)

    def test_numeric_units_and_suffix(self):
        lengths = [10, 10, 4, 6]
        n = [(10.1, "m"), (10.0, "m"), (4.0, "m"), (6.0, "m")]
        self.assertEqual(reading.extrema(lengths), [-1, 2])
        self.assertEqual(reading.extrema(lengths, n, [10.3, 10.0, 4.0, 6.0]), [0, 2])
        self.assertEqual(reading.extrema(lengths, n), [-1, 2])
        self.assertEqual(reading.extrema(lengths, [n[1], n[0], *n[2:]], [10.3, 10.0, 4.0, 6.0]), [-1, 2])
        for invalid in ([n[2], *n[1:]], [None, *n[1:]], [(10.1, "%"), *n[1:]]):
            self.assertEqual(reading.extrema(lengths, invalid)[0], -1)
        self.assertEqual(reading.keep_suffix("category one", "category", "one"), "category one")
        self.assertEqual(validation.transcription_error("tion", "option"), "missing_prefix")
        self.assertEqual(validation.transcription_error("G0", "Go"), "character_confusion")
        self.assertEqual(
            validation.region_coverage([1, 0, 3, 2], [[0, 0, 2, 2]], [[2, 0, 3, 2]]),
            dict(retained=0.5, foreign_pixels=2),
        )
        self.assertRaises(ValueError, reading.calibration, [{"series": "s"}], [{"series": "s"}])

    def test_shared_bytes_and_error(self):
        from PIL import Image
        from ocr_pilot import prepare_line
        from study.adapters import Reader

        e = Reader.__new__(Reader)
        e.costs = statistics.Costs(lambda: 0)
        outputs = []
        for share in (False, True):
            e.prepare = Mock(wraps=prepare_line)
            e.read = Mock(return_value=("A1", 87))
            outputs.append(e.reread(Image.new("L", (7, 6), 0), False, share))
            self.assertEqual(e.prepare.call_count, 1 if share else 2)
            self.assertEqual(e.read.call_args_list[0].args[0], e.read.call_args_list[1].args[0])
            e.read.side_effect = OSError
            self.assertRaises(OSError, e.reread, Image.new("L", (7, 6), 0), False, share)
        self.assertEqual(*outputs)
