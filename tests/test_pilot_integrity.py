"""Synthetic boundary tests; no datasets, OCR executable, or GPU required."""
import copy
from contextlib import ExitStack, nullcontext
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
# The prepared checkout has no Pillow. Image operations are mocked in these tests.
try:
    import PIL
except ImportError:
    pil = types.ModuleType("PIL")
    pil.Image = Mock()
    pil.ImageDraw = Mock()
    pil.ImageOps = Mock()
    sys.modules["PIL"] = pil

import binding_pilot as binding
import ocr_pilot as ocr
import reference_v2 as reference


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def synthetic_image(case):
    return Mock(size=(352, 352), tobytes=Mock(return_value=json.dumps(case).encode()))


class DecoderTests(unittest.TestCase):
    def test_rejects_invalid_scores(self):
        valid = [[1, 0, 0, 0], [3, 2.5, 0, 0]]
        bad = [[], valid[:1], valid + [valid[0]], [[0]*3, [0]*4],
               [[0]*5, [0]*4], None, [None, [0]*4]]
        for value in (float("nan"), float("inf"), -float("inf"), "1", None, True):
            matrix = copy.deepcopy(valid)
            matrix[0][0] = value
            bad.append(matrix)
        for logits in bad:
            with self.subTest(logits=logits), self.assertRaises(ValueError):
                binding.decode(logits)

    def test_exhaustive_finite_optimality_and_ties(self):
        for flat in itertools.product((-1, 0, 1), repeat=8):
            logits = [flat[:4], flat[4:]]
            raw = [max(range(4), key=row.__getitem__) for row in logits]
            expected = raw if raw[0] != raw[1] else list(max(
                binding.ORDERED_SLOTS, key=lambda ij: logits[0][ij[0]] + logits[1][ij[1]]))
            actual_raw, actual = binding.decode(logits)
            self.assertEqual((actual_raw, actual), (raw, expected))
            self.assertNotEqual(*actual)
            self.assertEqual(logits[0][actual[0]] + logits[1][actual[1]], max(
                logits[0][i] + logits[1][j] for i, j in binding.ORDERED_SLOTS))
        self.assertEqual(binding.decode([[0]*4, [0]*4]), ([0, 0], [0, 1]))

    def test_checkpoint_identity(self):
        case = next(binding.cases(1))
        image = Mock()
        image.tobytes.return_value = b"synthetic RGB"
        row = json.loads(json.dumps({**case, "logits": [[0]*4, [0]*4],
                                    "rgb_sha256": hashlib.sha256(image.tobytes()).hexdigest()}))
        with patch.object(binding, "render", return_value=image):
            binding.validate_checkpoint(row, case)
            for key in (*case, "rgb_sha256", "logits"):
                broken = copy.deepcopy(row)
                broken[key] = None
                with self.subTest(key=key), self.assertRaises(ValueError):
                    binding.validate_checkpoint(broken, case)
            for family in (False, 0.0):
                with self.subTest(family=family), self.assertRaises(ValueError):
                    binding.validate_checkpoint({**row, "family": family}, case)


class OCRTests(unittest.TestCase):
    def test_subprocess_and_tsv_failures(self):
        gray = Mock()
        gray.getbbox.return_value = (0, 0, 3, 3)
        gray.crop.return_value = gray
        gray.point.return_value = gray
        gray.resize.return_value = gray
        gray.width = gray.height = 3
        errors = [subprocess.TimeoutExpired("tesseract", 30),
                  subprocess.CalledProcessError(1, "tesseract")]
        with patch.object(ocr.ImageOps, "autocontrast", return_value=gray), patch.object(
                ocr.ImageOps, "expand", return_value=gray):
            for error in errors:
                with patch.object(ocr.subprocess, "run", side_effect=error), self.assertRaises(type(error)):
                    ocr.read_line(Mock(), 7)
            for output in (b"bad\n", b"level\ttext\tconf\n5\tword\tbad\n", b"\xff"):
                with self.subTest(output=output), patch.object(ocr.subprocess, "run", return_value=Mock(stdout=output)):
                    with self.assertRaises((ValueError, UnicodeDecodeError)):
                        ocr.read_line(Mock(), 7)
            output = b"level\ttext\tconf\n5\tHello\t90\n5\tworld\t80\n"
            with patch.object(ocr.subprocess, "run", return_value=Mock(stdout=output)):
                self.assertEqual(ocr.read_line(Mock(), 7), ("Hello world", 85.0))

    def test_image_read_failure(self):
        with patch.object(ocr.Image, "open", side_effect=OSError("synthetic image error")):
            with self.assertRaises(OSError):
                ocr.candidates(Path("unused"), Mock(), Mock(), Mock(), Mock())


class RunAccountingTests(unittest.TestCase):
    def assert_inventory(self, destination, charts, completed, failed=0, deferred=0):
        state = json.loads((destination / "run_state.json").read_text())
        self.assertEqual(state["kind"], "pilot_diagnostics_v1")
        self.assertEqual(state["expected"], {"charts": charts, "questions": 2 * charts})
        expected = dict(completed=completed, failed=failed, deferred=deferred,
                        pending=charts-completed-failed-deferred)
        self.assertEqual(state["counts"], {k: {"charts": n, "questions": 2*n} for k, n in expected.items()})
        self.assertEqual(len({r["id"] for r in state["cases"]}), charts)
        self.assertEqual(state["status"], "complete" if completed == charts else "incomplete")
        if completed != charts:
            self.assertFalse((destination / "summary.json").exists())
        return state

    def binding_env(self, root, families=1):
        stack = ExitStack()
        stack.enter_context(patch.dict(os.environ, G3_ASSET_ROOT=str(root)))
        write_json(root / "work/reference/G3_E6/data/training.json", dict(revision="synthetic", prompt="tallest"))
        manifest = [{"rfilename": "config.json", "size": 1,
                     "blobId": hashlib.sha1(b"blob 1\0a").hexdigest()}]
        write_json(root / "work/models/student/source_manifest.json", manifest)
        (root / "work/models/student/config.json").write_bytes(b"a")
        write_json(root / "work/reference/G3_E6/data/training_source/weight_manifest.json", manifest)
        stack.enter_context(patch.object(binding, "inference_runtime", return_value={"runtime": "synthetic"}))
        processor = MagicMock()
        processor.tokenizer.encode.side_effect = lambda letter, **kwargs: [ord(letter)-33]
        model = MagicMock()
        model.return_value.logits.__getitem__.return_value.float.return_value.cpu.return_value.tolist.return_value = [1, 0, 0, 0]
        transformers = types.SimpleNamespace(
            AutoProcessor=Mock(from_pretrained=Mock(return_value=processor)),
            Qwen3VLForConditionalGeneration=Mock(from_pretrained=Mock(return_value=Mock(eval=Mock(return_value=model)))))
        torch = types.SimpleNamespace(set_num_threads=Mock(), bfloat16="synthetic", inference_mode=nullcontext)
        stack.enter_context(patch.dict(sys.modules, torch=torch, transformers=transformers))
        stack.enter_context(patch.object(binding, "ROOT", root))
        stack.enter_context(patch.object(binding, "render", side_effect=synthetic_image))
        guard = stack.enter_context(patch.object(binding, "guard", return_value=(99999, 30)))
        stack.enter_context(patch.object(sys, "argv", ["binding", "--run", "synthetic", "--families", str(families)]))
        stack.enter_context(patch("builtins.print"))
        return stack, model, guard

    def test_binding_failure_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stack, model, guard = self.binding_env(root)
            with stack:
                reply = model.return_value
                model.side_effect = [reply]*6 + [RuntimeError("synthetic inference error")]
                with self.assertRaises(RuntimeError):
                    binding.main()
                dest = root / "results/e7/synthetic"
                self.assert_inventory(dest, 96, 3, failed=1)
                completed = {p: p.read_bytes() for p in (dest / "cases").iterdir()}
                model.side_effect = None
                model.reset_mock()
                binding.main()
                self.assertEqual(model.call_count, 2 * (96-3))
                self.assert_inventory(dest, 96, 96)
                self.assertTrue(all(p.read_bytes() == content for p, content in completed.items()))
                summary = json.loads((dest / "summary.json").read_text())
                rows = [json.loads(p.read_text()) for p in sorted((dest / "cases").iterdir())]
                self.assertEqual(summary, binding.summarize(rows))
                before = {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()}
                with self.assertRaises(FileExistsError):
                    binding.main()
                self.assertTrue(all(p.read_bytes() == content for p, content in before.items()))

    def test_binding_full_inventory_interruption_and_resource_deferral(self):
        for error in (KeyboardInterrupt(), RuntimeError("synthetic")):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                stack, model, guard = self.binding_env(root, families=12)
                with stack:
                    model.side_effect = [model.return_value]*6 + [error]
                    with self.assertRaises(type(error)):
                        binding.main()
                    state = self.assert_inventory(root / "results/e7/synthetic", 1152, 3,
                                                  failed=int(isinstance(error, Exception)))
                    self.assertEqual(state["run_error"], type(error).__name__)
        for readings, completed in (([(5000, 30)], 0), ([(99999, 30), (99999, 30), (500, 30)], 8)):
            with self.subTest(completed=completed), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                stack, model, guard = self.binding_env(root)
                with stack:
                    guard.side_effect = readings
                    with self.assertRaises(RuntimeError):
                        binding.main()
                    self.assert_inventory(root / "results/e7/synthetic", 96, completed, deferred=96-completed)

    def test_binding_rejects_bad_resume_without_repair(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stack, model, guard = self.binding_env(root)
            with stack:
                model.side_effect = [model.return_value]*6 + [RuntimeError("synthetic")]
                with self.assertRaises(RuntimeError):
                    binding.main()
                dest = root / "results/e7/synthetic"
                path = sorted((dest / "cases").iterdir())[0]
                row = json.loads(path.read_text())
                row["family"] = 99
                write_json(path, row)
                content = path.read_bytes()
                guard.reset_mock()
                with self.assertRaises(ValueError):
                    binding.main()
                self.assertEqual(path.read_bytes(), content)
                guard.assert_not_called()
                self.assert_inventory(dest, 96, 0, failed=1)

    def ocr_env(self, root):
        stack = ExitStack()
        pairs = [(root / f"{i}.png", [dict(id=str(i), split="test", task=task, gold="old",
                  ocr="old", hybrid="qwen" if i*2+j < 14 else "old", qwen="qwen",
                  called=str(int(i*2+j < 14))) for j, task in enumerate(ocr.TASKS)]) for i in range(96)]
        path = root / "results/reference_v2/predictions.csv"
        path.parent.mkdir(parents=True)
        path.write_text("synthetic reference identity")
        stack.enter_context(patch.object(ocr, "plan", return_value=(pairs, ["synthetic"], "synthetic")))
        reader = types.SimpleNamespace(geometry=Mock(), regions=Mock(), label_crops=Mock())
        stack.enter_context(patch.dict(sys.modules, reader=reader, ocr_repair=types.SimpleNamespace(first_block=Mock())))
        stack.enter_context(patch.object(sys, "path", sys.path.copy()))
        stack.enter_context(patch.object(sys, "argv", ["ocr", "--root", str(root), "--run", "synthetic"]))
        no_bars = {task: ("", -1, "", 0, "", 0, "no_bars") for task in ocr.TASKS}
        candidate = stack.enter_context(patch.object(ocr, "candidates", return_value=no_bars))
        stack.enter_context(patch("builtins.print"))
        return stack, candidate

    def test_ocr_failure_progress_and_success_policy(self):
        errors = [subprocess.TimeoutExpired("tesseract", 30), subprocess.CalledProcessError(1, "tesseract"),
                  UnicodeDecodeError("utf8", b"\xff", 0, 1, "synthetic"), ValueError("TSV"),
                  OSError("image"), KeyboardInterrupt()]
        for error in errors:
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                stack, candidate = self.ocr_env(root)
                with stack:
                    candidate.side_effect = [candidate.return_value] * 3 + [error]
                    with self.assertRaises(type(error)):
                        ocr.main()
                    dest = root / "results/e7/synthetic"
                    self.assert_inventory(dest, 96, 3, failed=int(isinstance(error, Exception)))
                    files = {p: p.read_bytes() for p in (dest / "cases").iterdir()}
                    self.assertEqual(len(files), 3)
                    self.assertEqual(sum(len(json.loads(content)) for content in files.values()), 6)
                    with self.assertRaises(FileExistsError):
                        ocr.main()
                    self.assertTrue(all(p.read_bytes() == content for p, content in files.items()))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            stack, candidate = self.ocr_env(root)
            with stack:
                candidate.return_value = {task: ("new", 0, "new", 90, "new", 90, "accepted") for task in ocr.TASKS}
                ocr.main()
                dest = root / "results/e7/synthetic"
                self.assert_inventory(dest, 96, 96)
                rows = [row for p in sorted((dest / "cases").iterdir()) for row in json.loads(p.read_text())]
                self.assertEqual(sum(r["called"] for r in rows), 14)
                self.assertTrue(all(r["candidate_hybrid"] == ("qwen" if r["called"] else "new") for r in rows))
                report = json.loads((dest / "summary.json").read_text())
                self.assertEqual(report["all"], ocr.summarize(rows))
                expected = root / "expected.csv"
                reference.table(expected, rows)
                self.assertEqual((dest / "predictions.csv").read_bytes(), expected.read_bytes())

    def test_ocr_csv_publication_failure_retains_diagnostics(self):
        for error in (OSError("synthetic CSV failure"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                stack, candidate = self.ocr_env(root)
                writerows = ocr.csv.DictWriter.writerows

                def fail_during_csv(writer, rows):
                    writerows(writer, rows[:5])
                    self.assertFalse((root / "results/e7/synthetic/predictions.csv").exists())
                    raise error

                with stack, patch.object(ocr.csv.DictWriter, "writerows", fail_during_csv):
                    with self.assertRaises(type(error)):
                        ocr.main()
                dest = root / "results/e7/synthetic"
                self.assertFalse((dest / "predictions.csv").exists())
                self.assertFalse((dest / "summary.json").exists())
                self.assertTrue((dest / "protocol.json").is_file())
                state = json.loads((dest / "run_state.json").read_text())
                self.assertEqual(state["status"], "incomplete")
                self.assertEqual(state["run_error"], type(error).__name__)
                self.assertEqual(state["expected"], {"charts": 96, "questions": 192})
                self.assertEqual(state["counts"]["completed"], state["expected"])
                self.assertEqual(len(state["cases"]), 96)
                self.assertTrue(all(case["state"] == "completed" for case in state["cases"]))
                checkpoints = sorted((dest / "cases").iterdir())
                self.assertEqual(len(checkpoints), 96)
                self.assertEqual(sum(len(json.loads(p.read_text())) for p in checkpoints), 192)
                self.assertEqual(list(dest.glob(".predictions-*.csv")), [])

    def test_ocr_csv_publication_refuses_existing_final(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            rows = [dict(id=str(i), answer="prior") for i in range(192)]
            reference.table(path, rows)
            prior = path.read_bytes()
            with self.assertRaises(FileExistsError):
                ocr.publish_predictions(path, [dict(row, answer="new") for row in rows])
            self.assertEqual(path.read_bytes(), prior)
            path.unlink()
            with self.assertRaises(ValueError):
                ocr.publish_predictions(path, rows[:-1])
            self.assertFalse(path.exists())
            self.assertEqual(list(path.parent.glob(".predictions-*.csv")), [])


class ProvenanceTests(unittest.TestCase):
    def test_ocr_plan_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = b"synthetic image identity"
            model = b"synthetic OCR model identity"
            digest = hashlib.sha256(image).hexdigest()
            model_hash = hashlib.sha256(model).hexdigest()
            rows = [dict(id=str(i), split="test", task=task, sha256=digest, called=str(int(i*2+j < 14)),
                         ocr="" if i*2+j < 14 else "ocr", hybrid="qwen" if i*2+j < 14 else "ocr", qwen="qwen")
                    for i in range(96) for j, task in enumerate(ocr.TASKS)]
            def read_bytes(path):
                return model if path.name == "eng.traineddata" else image
            with patch.object(ocr, "read_csv", return_value=rows) as csv_mock, patch.object(
                    Path, "read_bytes", read_bytes), patch.object(Path, "read_text", return_value=json.dumps(
                        {"english_model_sha": model_hash})) as json_mock, patch.dict(
                    ocr.os.environ, TESSDATA_PREFIX=str(root)), patch.object(
                    ocr.subprocess, "run", return_value=Mock(stdout="synthetic tesseract\n")):
                cases, version, actual_hash = ocr.plan(root)
                self.assertEqual(len(cases), 96)
                self.assertEqual(version, ["synthetic tesseract"])
                self.assertEqual(actual_hash, model_hash)
                variants = [rows[:-2]]
                for key, value in (("task", "min"), ("called", "0"), ("sha256", "wrong")):
                    variant = copy.deepcopy(rows)
                    variant[0][key] = value
                    variants.append(variant)
                for variant in variants:
                    csv_mock.return_value = variant
                    with self.subTest(row=variant[0], size=len(variant)), self.assertRaises(ValueError):
                        ocr.plan(root)
                csv_mock.return_value = rows
                json_mock.return_value = json.dumps({"english_model_sha": "wrong"})
                with self.assertRaisesRegex(ValueError, "English data differs"):
                    ocr.plan(root)

    def test_reference_boundary_checks(self):
        keys = [reference.SIGNED, reference.SUGAR] + [str(i) for i in range(95)]
        cohort = [dict(id=key, orientation="v_bar", category=list("ABCD"), slot_to_table=list(range(4)),
                       max_category="C" if key == reference.SUGAR else "D", min_category="A", sha="synthetic")
                  for key in keys]
        legacy = [dict(id=key, results={"frozen": {"position": [3, 0]}}) for key in keys]
        annotations = {key: dict(type="v_bar", models=[dict(
            bboxes=[dict(x=i, w=1) for i in range(4)],
            y=["-1" if key == reference.SIGNED else "1", "2", "3", "4"])]) for key in keys}
        valid_row = dict(id=reference.SIGNED, task="max", split="test", gold="D", called="False", cpu="D", qwen="D")
        for fault in ("units", "orientation", "cohort", "split", "gold", "routing_flag", "routing_blank"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                current_annotations = copy.deepcopy(annotations)
                current_cohort = copy.deepcopy(cohort)
                current_legacy = copy.deepcopy(legacy)
                row = valid_row.copy()
                if fault == "units":
                    current_annotations[reference.SIGNED]["models"][0]["y"][0] = "-1 kg"
                elif fault == "orientation":
                    current_cohort[0]["orientation"] = "h_bar"
                elif fault == "cohort":
                    current_legacy.pop()
                elif fault in ("split", "gold"):
                    row[fault] = "wrong"
                elif fault == "routing_flag":
                    row["called"] = "invalid"
                else:
                    row["cpu"] = ""
                predictions = root / "reference/G3_E5_Experiments/results/fallback_predictions.csv"
                predictions.parent.mkdir(parents=True)
                reference.table(predictions, [row])
                def read(path):
                    if path.name == "legacy_reader.json":
                        return current_legacy
                    if path.name == "external_cohort.json":
                        return [] if path.parent.name == "validation" else current_cohort
                    return current_annotations[path.stem]
                # Rejections occur before numeric archive access; no NumPy implementation is used.
                with patch.dict(sys.modules, numpy=types.ModuleType("numpy")), patch.object(reference, "read", side_effect=read):
                    with self.assertRaises(ValueError):
                        reference.build(root, root / "unused-output")
                self.assertFalse((root / "unused-output").exists())

    def test_reference_score_pairing_and_valid_output(self):
        rows = [dict(id="synthetic", task=task, called=int(task == "max"),
                     ocr_correct=1, hybrid_correct=1, qwen_correct=0) for task in reference.TASKS]
        self.assertEqual(reference.score(rows), dict(charts=1, questions=2,
            correct=dict(ocr=2, hybrid=2, qwen=0), both_correct=dict(ocr=1, hybrid=1, qwen=0),
            calls=1, charts_with_calls=1))
        with self.assertRaises(ValueError):
            reference.score(rows[:1])


if __name__ == "__main__":
    unittest.main()
