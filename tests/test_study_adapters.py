"""Exercise real boundary code with pinned miniature files and fake responses."""

import copy
import os
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from study import core, teacher, render, workflow, learning, panels, adapters
from test_study_mechanisms import questions


class TeacherHandoff(unittest.TestCase):
    def test_released_collector_schema(self):
        def save(path, obj, lines=False):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in obj) if lines else json.dumps(obj))

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ref = root / "ref"
            run = root / "col"
            originals = [str(i) for i in range(32)]

            def resp(i, name):
                return dict(
                    query_id=name + str(i),
                    image_id=str(i),
                    code=int(i >= 32 or name == "e5"),
                    rgb_sha=str(i),
                    prompt_sha="p",
                    abcd_mass=0.75,
                    letter_logits=[1.0, 0.0, 0.0, 0.0],
                    unrestricted_top_token=32,
                )

            e4 = [resp(i, "e4") for i in range(384)]
            e5 = [resp(i, "e5") for i in range(192)]
            e5 += [dict(r, query_id=r["query_id"] + "_repeat") for r in e5[::24]]
            ev = ref / "G3_E3_E4_Reproducible_Evidence/evidence"
            save(ev / "teacher_logits_raw.jsonl", e4[::-1], True)
            save(ev / "design.json", dict(queries=e4))
            save(ref / "G3_E5_Experiments/results/teacher/teacher_logits.jsonl", e5, True)
            study = dict(order=originals, train={i: [0, [1.0, 0.0, 0.0, 0.0], 0.3] for i in originals})
            save(ref / "G3_E5_Experiments/protocol/qwen_lora_design.json", study)
            copies = [r for s in (0, 144, 380) for r in e4[s : s + 4]]
            for name, rows in zip(("e4", "e5", "validation"), (e4, e5, copies)):
                save(run / teacher.FILES[name], rows, True)
            save(run / "student_training_design.json", study)
            save(
                run / "reproduction_comparison.json",
                {
                    k: dict(queries=len(v), equal_top1=len(v), maximum_absolute_logit_difference=0.0)
                    for k, v in (("e4", e4), ("e5", e5))
                },
            )
            save(
                run / "repeat_e4/teacher_recheck.json",
                dict(
                    queries_repeated=12,
                    rows=[
                        dict(query_id=r["query_id"], max_abs_logit_error=0.0, mass_error=0.0, top1_match=True)
                        for r in copies
                    ],
                ),
            )
            data = teacher.legacy_handoff(ref, run, create=True)
            self.assertEqual(len(data["dispositions"]), 596)
            self.assertEqual(teacher.legacy_handoff(ref, run)["counts"], data["counts"])
            changed = copy.deepcopy(e4)
            changed[0]["letter_logits"][1] = 0.5
            save(run / teacher.FILES["e4"], changed, True)
            with self.assertRaisesRegex(ValueError, "changed"):
                teacher.legacy_handoff(ref, run)
            save(run / teacher.FILES["e4"], e4[:32], True)
            with self.assertRaises(ValueError):
                teacher.legacy_handoff(ref, run)
            (run / "collection_freeze.json").unlink()
            with self.assertRaises(ValueError):
                teacher.legacy_handoff(ref, run)


class RuntimeAdapters(unittest.TestCase):
    def test_svg_font_and_clipped_margin(self):
        font = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            svg = root / "fixture.svg"
            svg.write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="42" height="15"><rect x="3" y="1" width="5" height="6"/><text x="14" y="11" font-family="DejaVu Sans">A</text></svg>'
            )
            row = dict(
                svg=str(svg),
                original_sha=core.file_hash(svg),
                viewport=[42, 15],
                revision="fixture",
                edge_checks=[dict(box=[0, 0, 11, 12], minimum=2)],
                fonts=[
                    dict(
                        path=str(font),
                        sha256=core.file_hash(font),
                        family="DejaVu Sans",
                        requested="DejaVu Sans",
                        **{"class": "publisher"},
                    )
                ],
            )
            out = root / "render.png"
            receipt = render.render_asset(row, out)
            self.assertEqual(receipt["left_margins"], [3])
            self.assertEqual(receipt["fonts"][0]["sha256"], core.file_hash(font))
            bad = dict(row, edge_checks=[dict(box=[3, 0, 11, 12], minimum=1)])
            with self.assertRaisesRegex(ValueError, "clipped"):
                render.render_asset(bad, root / "bad.png")
            row.update(raster=str(out), original_sha=core.file_hash(out))
            self.assertEqual(render.render_asset(row, root / "raster.png")["pixel_sha"], receipt["pixel_sha"])

    def test_model_union_through_dispatch(self):
        from test_study_mechanisms import publisher_inventory

        registry, rows = publisher_inventory()

        class Input:
            refs = {"questions": {}, "registry": {}}

            def __call__(self, name, *roles):
                return registry if name == "registry" else rows

        backend = Mock()
        backend.costs.events = []
        backend.predict.return_value = "label"
        ctx = dict(
            model_digest="m",
            processor_digest="p",
            prompts=dict(max="big", min="small"),
            zoom="full",
            batch="single",
            decode={"method": "greedy", "max_new_tokens": 24},
        )
        with tempfile.TemporaryDirectory() as d:
            run = core.Run(Path(d) / "p3")
            with run.open({"test": True}):
                io = dict(device=lambda spec: {"uuid": "simulated"}, model=lambda spec: backend)
                result = workflow.execute(
                    "p3",
                    "infer",
                    dict(
                        contexts={"default": ctx},
                        hardware={},
                        model=dict(model_digest="m", processor_digest="p"),
                    ),
                    Input(),
                    run,
                    Path(d),
                    io,
                )
                self.assertEqual(len(result["questions"]), 200 * len(result["demand"]))
                self.assertEqual(result["attempts_this_invocation"], backend.predict.call_count)
                self.assertGreater(sum(result["demand"].values()), backend.predict.call_count)
                rows.pop()
                with self.assertRaises(ValueError):
                    workflow.execute("p3", "infer", {}, Input(), run, Path(d), {})

    def test_qwen_evaluation_with_explicit_fake_features(self):
        import torch
        from PIL import Image, ImageDraw

        backend = Mock()
        backend.scores.return_value = (torch.eye(4).repeat(2, 1)[:6], None)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "pixel.png"
            im = Image.new("RGB", (40, 40), "white")
            draw = ImageDraw.Draw(im)
            for i, h in enumerate((16, 4, 11, 8)):
                draw.rectangle((2 + 10 * i, 22 - h, 6 + 10 * i, 22), fill="blue")
                draw.rectangle((3 + 10 * i, 29, 5 + 10 * i, 33), fill="black")
            im.save(path)
            blind = [dict(id="p", view=0, image=str(path), image_sha=core.file_hash(path))]
            keys = [
                dict(
                    id="p",
                    role="development",
                    family="dev",
                    views=[dict(slots=[0, 1], mapping=[0, 1, 2, 3], image_sha=blind[0]["image_sha"])],
                )
            ]
            result = panels.evaluate(backend, blind, keys, dict(arm="native", alphabet="permutation"))
            self.assertEqual(result["paired_counts"]["direct"]["complete"], 1)
            self.assertIn("gold_slot_diagnostic", result["paired_counts"])
            self.assertIsNotNone(result["uncalibrated_nll"])
            for decoder in ("direct", "slot_head", "structured"):
                sealed = panels.sealed_predictions(
                    backend,
                    [dict(blind[0], group="final")],
                    dict(
                        arm="native",
                        alphabet="permutation",
                        decoder=decoder,
                        prompts=panels.binding.PROMPTS,
                    ),
                )
                self.assertEqual(
                    [q["prediction"] for q in sealed],
                    [q["prediction"] for q in result["questions"] if q["arm"] == decoder],
                )
            self.assertRaises(
                ValueError,
                panels.evaluate,
                backend,
                [dict(blind[0], gold=[0, 1])],
                keys,
                dict(arm="native", alphabet="permutation"),
            )

    def test_teacher_grad_and_camera_free_device_check(self):
        import torch

        ext = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4).requires_grad_()
        y = torch.tensor([[0, 3], [1, 0]])
        losses = [
            learning.teacher_loss(
                torch, ext, y, m, {"p": [0.9, 0.05, 0.03, 0.02]}, [1, 2, 3, 0], 4.0, 0.1, False
            )
            for m in ("hard", "smooth", "remap", "teacher")
        ]
        losses[-1].backward()
        self.assertGreater(ext.grad.abs().sum().item(), 0)
        self.assertGreater(len({round(x.item(), 5) for x in losses}), 2)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "queue.json"
            core.pin(p, {"observed_at": "2000-01-01T00:00:00+00:00", "available": True, "jobs": []})
            with (
                patch("subprocess.check_output", side_effect=AssertionError),
                self.assertRaisesRegex(ValueError, "queue"),
            ):
                adapters.device_status(dict(queue_receipt=str(p)))


class StudentEntry(unittest.TestCase):
    def test_resume_on_tensor_fork_stops_before_optimization(self):
        import torch
        from PIL import Image

        nn = torch.nn

        class BeforeUpdate(Exception):
            pass

        class Tiny:
            device = "cpu"
            model_digest = "fixture_model"
            processor_digest = "fixture_processor"

            def __init__(self):
                self.torch = torch
                self.model = nn.Module()
                layers = nn.ModuleList([nn.Module()])
                self.model.model = nn.Module()
                self.model.model.language_model = nn.Module()
                self.model.model.language_model.layers = layers
                layers[0].self_attn = nn.Module()
                for name in ("q_proj", "v_proj"):
                    setattr(layers[0].self_attn, name, nn.Linear(4, 4, bias=False))

            def scores(self, img, prompts, features=False):
                x = torch.ones(len(prompts), 4)
                a = self.model.model.language_model.layers[0].self_attn
                z = a.q_proj(x) + a.v_proj(x)
                return z, z if features else None

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            im = root / "one.png"
            Image.new("RGB", (2, 2), "white").save(im)
            view = dict(image=str(im), image_sha=core.file_hash(im), slots=[3, 0], mapping=[0, 1, 2, 3])
            parents = [
                dict(
                    id=str(i),
                    family="s",
                    role="training",
                    parent=str(i),
                    permutation=[1, 2, 3, 0],
                    views=[view, dict(view, mapping=[1, 2, 3, 0])],
                )
                for i in range(32)
            ]
            cfg = dict(arm="B", lr=0.0002, seed=17)
            run = core.Run(root / "init")
            with run.open({"id": "init"}):
                initial = learning.train(Tiny(), parents, dict(cfg, initialize_only=True), run)
            self.assertEqual(initial["updates"], 0)

            # Production calculates the real differentiable objective on toy logits. Intercept before backward/update.
            def inspect(loss, *a, **kw):
                self.assertTrue(loss.requires_grad)
                self.assertTrue(torch.isfinite(loss))
                raise BeforeUpdate

            for arm in ("D", "E", "P5"):
                more = (
                    dict(
                        fork=initial["selected_checkpoint"],
                        target="hard",
                        allocation="none",
                        smoothing=0.1,
                        temperature=4.0,
                        relation=False,
                    )
                    if arm == "P5"
                    else {}
                )
                run = core.Run(root / arm)
                with (
                    run.open({"id": arm}),
                    patch.object(torch.Tensor, "backward", inspect),
                    patch.object(torch.optim.AdamW, "step", side_effect=AssertionError) as step,
                ):
                    with self.assertRaises(BeforeUpdate):
                        learning.train(Tiny(), parents, dict(cfg, arm=arm, **more), run)
                    step.assert_not_called()
                    self.assertFalse((run.path / "step-01.pt").exists())
                    self.assertEqual(core.jsonl(run.path / "student_events.jsonl")[-1]["status"], "failed")


class GatedOutputs(unittest.TestCase):
    def test_final_fake_roster_reads_key_only_after_prediction_publication(self):
        from study import statistics
        from PIL import Image
        from unittest.mock import patch
        import os

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "ocr"
            exe.write_bytes(b"fake")
            lang = root / "eng.traineddata"
            lang.write_bytes(b"fake lang")
            img = Image.new("RGB", (48, 40), "white")
            from test_study_mechanisms import publisher_inventory
            from study import routing

            registry, observations = publisher_inventory()
            development = routing.registered_plan(registry, observations)
            reg = [
                dict(
                    id="i",
                    parent="i",
                    role="final",
                    group="new",
                    image_sha="digest",
                    views=[0],
                    readable=True,
                )
            ]
            pixels = [
                dict(
                    id="i",
                    role="final",
                    parent="i",
                    series="new",
                    wave="final",
                    orientation="v_bar",
                    image="fixture",
                    image_sha="digest",
                )
            ]
            from study.render import pixel_hash
            pixels[0]["pixel_sha"] = reg[0]["pixel_sha"] = pixel_hash(img)
            reg.append(
                dict(
                    id="missing",
                    parent="no-pixels",
                    role="final",
                    group="new",
                    views=[0],
                    image_sha=None,
                    readable=False,
                )
            )
            for row in reg:
                row.update(original_sha="final-origin-" + row["id"], semantic_id="final-source-" + row["id"])
            sealed = dict(
                registry=reg,
                images=pixels,
                development_series=sorted({r["group"] for r in registry}),
                reserved_series=["new"],
            )
            gold = [
                dict(id=r["id"], task=t, view=0, answer="ab", image_sha=r["image_sha"])
                for r in reg
                for t in core.TASKS
            ]
            engine = Mock()
            engine.costs = statistics.Costs(lambda: 0)
            engine.release_digest = {"released": "frozen"}
            engine.regions.return_value = (
                "v_bar",
                [(2 + i * 10, 20 - v, 8 + i * 10, 20) for i, v in enumerate((10, 5, 14, 7))],
            )
            engine.frozen.return_value = ("ab", "ab")
            spec = dict(
                ocr_sha256=core.file_hash(exe),
                eng_sha256=core.file_hash(lang),
                reader_digest=core.digest(engine.release_digest),
                reader_arm="incumbent",
                context=dict(
                    prompts=dict(max="high", min="low"),
                    model_digest="m",
                    processor_digest="p",
                    zoom="full",
                    batch="single",
                    decode=dict(method="greedy", max_new_tokens=12),
                ),
                model=dict(model_digest="m", processor_digest="p"),
            )
            run = core.Run(root / "run")
            policy = dict(
                candidate="deskew",
                comparator="blank",
                endpoint="both_source",
                normalization="NFKC_casefold_alnum",
                visibility="all_admitted",
                strata=["group"],
                seed=20261127,
                cap=0.05,
                claim_order=["deskew"],
                cohort_sha256=core.digest(sealed),
                key_sha256=core.digest(gold),
                development_sha256=core.digest(development),
                execution_sha256=core.digest(spec),
            )

            class Input:
                refs = {
                    "sealed": {"sha256": core.digest(sealed)},
                    "development_gate": {"sha256": core.digest(development)},
                    "scoring_key": {"sha256": core.digest(gold)},
                }

                def __call__(self, name, *roles):
                    if name == "lock":
                        return statistics.final_lock(policy)
                    if name == "sealed":
                        return sealed
                    if name == "development_gate":
                        return development
                    if name == "scoring_key":
                        if not (run.path / "final-predictions.json").exists():
                            raise AssertionError("early scoring lookup")
                        return gold
                    raise KeyError(name)

            with (
                patch.dict(os.environ, G3_OCR_EXECUTABLE=str(exe), TESSDATA_PREFIX=tmp),
                run.open({"fixture": "final"}),
            ):
                for _ in range(2):
                    result = workflow.execute(
                        "p6",
                        "confirm",
                        dict(policy=policy, execution=spec),
                        Input(),
                        run,
                        root,
                        dict(image=lambda r: img, reader=lambda *a: engine),
                    )
                    self.assertEqual(result["overall"]["cells"]["both"], 1)
                    self.assertEqual(result["overall"]["cells"]["neither"], 1)
                    self.assertEqual(result["overall"]["primary_accuracy"]["deskew"]["rate"], 0.5)
                    self.assertEqual(result["overall"]["statuses"]["unavailable"], 4)
                    self.assertFalse(result["confirmed"])
                    self.assertEqual(result["actual_extra"], 0)
                self.assertEqual(engine.frozen.call_count, 4)
                reg[0]["pixel_sha"] = registry[0]["pixel_sha"]
                policy["cohort_sha256"] = Input.refs["sealed"]["sha256"] = core.digest(sealed)
                with self.assertRaisesRegex(ValueError, "final lineage"):
                    workflow.execute("p6", "confirm", dict(policy=policy, execution=spec), Input(), run, root, {})
                reg[0]["pixel_sha"] = pixel_hash(img)
                reg[0]["parent"] = registry[0]["parent"]
                policy["cohort_sha256"] = Input.refs["sealed"]["sha256"] = core.digest(sealed)
                with self.assertRaisesRegex(ValueError, "final lineage"):
                    workflow.execute(
                        "p6", "confirm", dict(policy=policy, execution=spec), Input(), run, root, {}
                    )

    def test_templates_and_batch_reuse(self):
        from study.templates import recipe
        from study import routing

        for pkg, actions in workflow.ACTIONS.items():
            for action in actions:
                payload = recipe(pkg, action, Path("/missing"))
                self.assertEqual((payload["package"], payload["action"]), (pkg, action))
        r = questions(1)
        ctx = dict(
            zoom="full",
            batch="both",
            decode={},
            model_digest="m",
            processor_digest="p",
            prompts=dict(max="a", min="b"),
        )
        batch = Mock(return_value={"a": "X", "b": "Y"})
        with tempfile.TemporaryDirectory() as tmp:
            run = core.Run(Path(tmp) / "run")
            with run.open({"batch": "fake"}):
                result = routing.infer_union(
                    r,
                    {"both": [("0", "max"), ("0", "min")]},
                    {"both": ctx},
                    Mock(side_effect=AssertionError),
                    run,
                    clock=lambda: 0,
                    predict_batch=batch,
                )
            batch.assert_called_once()
            self.assertEqual([q["response"] for q in result["questions"]], ["X", "Y"])
            self.assertEqual(result["attempts_this_invocation"], 1)
        failed = routing.decisions([dict(r[0], final="", status="ocr_failure"), r[1]])
        self.assertEqual(failed["failed"], [("0", "max")])
        self.assertFalse(failed["mandatory"])


@unittest.skipUnless(os.getenv("G3_RELEASE_FOR_TESTS"), "requires the restored reference implementation")
class ReleaseReader(unittest.TestCase):
    def test_two_release_reader_counters_only_use_stub_subprocess(self):
        from PIL import Image
        from study.statistics import Costs
        import os

        with patch.dict(os.environ):
            asset = Path(os.environ["G3_RELEASE_FOR_TESTS"])
            before = list(sys.path)
            first = adapters.Reader(asset, "fixture-executable", Costs(lambda: 0))
            second = adapters.Reader(asset, "fixture-executable", Costs(lambda: 0))
            self.assertEqual(sys.path, before)
            im = Image.new("L", (6, 6), 0)
            with patch("subprocess.run", return_value=Mock(stdout=b"cat")) as invoke:
                self.assertEqual(first.frozen(im, False), ("cat", "cat"))
                self.assertEqual(len(first.costs.events), 1)
                self.assertEqual(second.costs.events, [])
                self.assertEqual(second.frozen(im, False), ("cat", "cat"))
                self.assertEqual(invoke.call_count, 2)
                self.assertEqual(invoke.call_args.args[0][0], "fixture-executable")


@unittest.skipUnless(os.getenv("G3_RELEASE_FOR_TESTS"), "requires the restored reference implementation")
class PartialCollector(unittest.TestCase):
    def test_restart_past_validation_without_second_physical_attempt(self):
        from study.collector import run_collection
        from contextlib import chdir
        import os, shutil, types

        source = (
            Path(os.environ["G3_RELEASE_FOR_TESTS"])
            / "work/reference/G3_E3_E4_Reproducible_Evidence"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root / "reference"
            out = root / "output"
            weights = root / "weights"
            e4 = ref / "e4"
            e5 = ref / "e5/src"
            for path in [out, weights, e4 / "evidence", e5]:
                path.mkdir(parents=True)
            for name in ("teacher_infer.py", "recheck_teacher.py"):
                shutil.copyfile(source / name, e4 / name)
            for path in [
                weights / "source_manifest.json",
                e4 / "evidence/design.json",
                e5 / "score_qwen_teacher.py",
                e5 / "teacher_inputs.py",
            ]:
                path.write_text("{}")
            calls = []

            def fake(python, cwd, script, *args):
                tag = {
                    "teacher_infer.py": "e4",
                    "recheck_teacher.py": "validation",
                    "score_qwen_teacher.py": "e5",
                }[Path(script).name]
                calls.append(tag)
                result = out / teacher.FILES[tag]
                result.parent.mkdir(parents=True, exist_ok=True)
                if tag == "e5" and calls.count("e5") == 1:
                    result.write_bytes(b'{"i":0}\n{"i"')
                    raise KeyboardInterrupt
                if tag == "e5":
                    self.assertEqual(result.read_bytes(), b'{"i":0}\n')
                result.write_text('{"i":0}\n{"i":1}\n')
                if tag == "validation":
                    core.pin(out / "repeat_e4/teacher_recheck.json", {"simulated": True})

            gpu = types.SimpleNamespace(
                execute=fake,
                make_student_targets=lambda *a: {"train": {}},
                compare_teacher=lambda *a: {"fake": True},
                E34="e4",
                E5="e5",
            )
            with patch.dict(sys.modules, gpu=gpu):
                for i in range(2):
                    stage = root / str(i)
                    stage.mkdir()
                    with chdir(stage):
                        if i:
                            run_collection(ref, out, weights)
                        else:
                            with self.assertRaises(KeyboardInterrupt):
                                run_collection(ref, out, weights)
            self.assertEqual(calls, ["e4", "validation", "e5", "e5"])
            self.assertEqual(len(list((out / "teacher_e5/scored").glob("*.unknown.json"))), 1)
            self.assertEqual(core.read(out / "collector-state/run_state.json")["status"], "complete")
