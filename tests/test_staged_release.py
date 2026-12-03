"""Integration checks on a local restored kit. No inference, rendering study or downloads."""
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import staged_release
from release_accounting import summarize_journal


@unittest.skipUnless(os.getenv("G3_RELEASE_FOR_TESTS"), "set G3_RELEASE_FOR_TESTS to a restored G3 workspace")
class ReleaseIntegrationTests(unittest.TestCase):
    def setUp(self):
        workspace = Path(os.environ["G3_RELEASE_FOR_TESTS"]).resolve()
        self.kit = workspace / "reference_kit"
        self.ref = workspace / "work/reference"
        self.e34 = self.ref / "G3_E3_E4_Reproducible_Evidence"
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.tmp = Path(self.scratch.name)
        self.env = {**os.environ, "PYTHONPATH": str(staged_release.SCRIPTS), "PYTHONDONTWRITEBYTECODE": "1"}

    def test_drivers_and_all_source_diffs(self):
        for name, args in (("reproduce.py", ["cpu", "--help"]), ("gpu.py", ["--help"])):
            subprocess.run([sys.executable, "-B", str(Path(staged_release.__file__)), str(self.kit / name), *args],
                           check=True, capture_output=True, env=self.env, timeout=10)
        e5, e6 = self.ref / "G3_E5_Experiments/src", self.ref / "G3_E6/code"
        # Real fresh-run directories also live beneath the repository's .git.
        subprocess.run(["git", "init", "-q", self.tmp], check=True)
        for n, (source, name, files) in enumerate([
            (self.e34, "atlas", ["design.py"]),
            (self.e34, "teacher", ["teacher_infer.py", "recheck_teacher.py"]),
            (e5, "student_e5", ["qwen_lora.py"]), (e6, "student_e6", ["qwen_factorial.py"]),
            (e5, "ocr", ["reader.py", "ocr_repair.py"]), (e6 / "frozen", "ocr", ["reader.py", "ocr_repair.py"]),
        ]):
            dest = self.tmp / str(n)
            dest.mkdir()
            for member in files:
                shutil.copyfile(source / member, dest / member)
            staged_release.apply_patch(dest, name)
            for member in files:
                self.assertNotEqual((source / member).read_bytes(), (dest / member).read_bytes())
                compile((dest / member).read_bytes(), member, "exec")

    def test_teacher_collector_records_a_failed_forward(self):
        import numpy as np
        from PIL import Image
        for name in ("teacher_infer.py", "recheck_teacher.py"):
            shutil.copyfile(self.e34 / name, self.tmp / name)
        staged_release.apply_patch(self.tmp, "teacher")
        spec = importlib.util.spec_from_file_location("collector", self.tmp / "teacher_infer.py")
        collector = importlib.util.module_from_spec(spec)
        torch, transformers = MagicMock(), MagicMock()
        torch.inference_mode = nullcontext
        torch.__version__ = transformers.__version__ = "synthetic"
        with patch.dict(sys.modules, torch=torch, transformers=transformers):
            spec.loader.exec_module(collector)
        processor = transformers.AutoProcessor.from_pretrained.return_value
        processor.tokenizer.encode.side_effect = lambda c, **kw: [ord(c) - ord("A")]
        processor.return_value.to.return_value = {"attention_mask":np.ones((4, 1))}
        model = transformers.Qwen3VLForConditionalGeneration.from_pretrained.return_value.eval.return_value
        model.side_effect = TimeoutError("injected")
        for name in ("atlas", "base"):
            Image.new("RGB", (2,2)).save(self.tmp / (name + ".png"))
        queries = [dict(query_id=str(i), image_id="source", prompt="p", code=0,
                        prompt_sha=hashlib.sha256(b"p").hexdigest()) for i in range(4)]
        (self.tmp / "source_manifest.json").write_text("[]")
        (self.tmp / "design.json").write_text(json.dumps(
            dict(queries=queries, images=[dict(image_id="source", rgb_sha="synthetic")])))
        out = self.tmp / "collection"
        argv = ["teacher", "--inputs", str(self.tmp), "--weights", str(self.tmp),
                "--output", str(out), "--device", "cpu"]
        with patch.object(sys, "argv", argv), patch.object(collector, "image_for", return_value=Image.new("RGB", (2,2))):
            with self.assertRaises(TimeoutError):
                collector.main()
        totals = summarize_journal(out / "teacher_attempts.jsonl")
        self.assertEqual(totals["attempts"]["teacher_batch"], {"failed":1})
        self.assertEqual(totals["forward_attempts"], 1)
        self.assertEqual(totals["query_attempts"], 4)
        self.assertEqual(totals["teacher_queries"]["outstanding"], 4)

    def test_only_atlas_matches_archived_pixels(self):
        from PIL import Image
        code = self.tmp / "e34"
        code.mkdir()
        staged_release.stage_e34(self.e34, code)
        out = self.tmp / "outputs"
        # Stop at the boundary before any challenge generation or teacher reads.
        snippet = """
from pathlib import Path
from unittest.mock import patch
import design
class AtlasComplete(Exception): pass
original = Path.read_text
def stop(path, *args, **kwargs):
    if path.name == 'teacher_cache.json': raise AtlasComplete
    return original(path, *args, **kwargs)
with patch.object(Path, 'read_text', stop):
    try: design.make()
    except AtlasComplete: pass
    else: raise AssertionError('Atlas boundary not reached')
"""
        subprocess.run([sys.executable, "-B", "-c", snippet], cwd=code, check=True, timeout=15,
                       env={**self.env, "G3_PILOT": str(self.ref/"G3_Relation_Pilot"), "G3_OUTPUT": str(out)})
        lineage = json.loads((out / "atlas_lineage.json").read_text())
        self.assertEqual(len({(r["slot"],r["value"]) for r in lineage["slots"]}), 92)
        self.assertLessEqual({r["role"] for r in lineage["slots"]}, {"student_train","retention_train"})
        for name in ("base.png","atlas.png"):
            with Image.open(out/name) as a, Image.open(self.e34/"evidence"/name) as b:
                self.assertEqual((a.size, a.tobytes()), (b.size,b.tobytes()))

    def test_ocr_timeout_then_success_on_same_crop(self):
        source = self.ref / "G3_E6/code/frozen"
        for name in ("core.py", "reader.py", "ocr_repair.py"):
            shutil.copyfile(source / name, self.tmp / name)
        staged_release.apply_patch(self.tmp, "ocr")
        snippet = """
import json, subprocess
from pathlib import Path
from unittest.mock import patch, Mock
from PIL import Image
from reader import read_name
from ocr_repair import scan
crop = Image.new('L',(20,20),0)
error = subprocess.TimeoutExpired('synthetic',1)
with patch('subprocess.run',side_effect=[error,Mock(stdout=b'label')]) as call:
    assert read_name(crop,False) == '' and read_name(crop,False) == 'label'
    assert call.call_count == 2
with patch('subprocess.run',side_effect=error):
    assert scan(crop,0) == ('',-100.)
rows = list(map(json.loads,Path('errors.jsonl').read_text().splitlines()))
assert [r['error'] for r in rows] == ['TimeoutExpired','TimeoutExpired']
assert [r['reader'] for r in rows] == ['read_name','scan']
"""
        subprocess.run([sys.executable, "-B", "-c", snippet], cwd=self.tmp, check=True, timeout=10,
                       env={**self.env, "G3_OCR_EVENTS":str(self.tmp/"errors.jsonl")})
