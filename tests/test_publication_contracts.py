"""Offline audit reproductions, shared decision paths and immutable output checks."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from PIL import Image, PngImagePlugin
from study import core, final, publisher, reading, render, routing, statistics, templates, workflow
from test_study_review import Inputs
from test_study_mechanisms import publisher_inventory


class Publisher(TestCase):
    def test_selected_rgb_and_original_native_bytes(self):
        with TemporaryDirectory() as tmp:

            def raster(name, color, meta):
                path = Path(tmp) / (name + ".png")
                tags = PngImagePlugin.PngInfo()
                tags.add_text("comment", meta)
                Image.new("RGB", (8, 6), color).save(path, pnginfo=tags)
                return str(path)

            def intake(name, path, modality):
                return dict(
                    id=name,
                    parent=name,
                    series=name,
                    wave="prospective",
                    status="admitted",
                    orientation="h_bar",
                    modality=modality,
                    original=path,
                    original_sha=core.file_hash(path),
                    semantic_id=name,
                    pixel_sha=core.digest(name),
                    revision="1",
                    viewport=[8, 6],
                )

            svg = Path(tmp) / "a.svg"
            svg.write_text("<svg/>")
            base = intake("svg", str(svg), ".svg")
            old, font = raster("old", "blue", "a"), raster("font", "red", "b")
            native = raster("native", "green", "c")
            clone = raster("clone", "green", "d")
            ledger = [
                base,
                intake("native", native, ".png"),
                intake("clone", clone, ".png"),
                dict(base, id="missing", parent="missing", original_sha="missing"),
            ]

            def receipt(path, condition):
                with Image.open(path) as im:
                    return dict(
                        id="svg",
                        original_sha=base["original_sha"],
                        status="rendered",
                        condition=condition,
                        image=path,
                        image_sha=core.file_hash(path),
                        pixel_sha=render.pixel_hash(im),
                        viewport=list(im.size),
                        fonts=[dict(sha256="a" * 64, requested="locked", resolved="locked")],
                        renderer="fixture",
                        revision="1",
                    )

            renders = [receipt(old, "initial"), receipt(font, "font")]
            default = templates.recipe("p1", "manifest", tmp)["config"]["condition"]
            data = publisher.inference_manifest(ledger, renders, default)
            self.assertEqual(data["inference"][0]["image"], font)
            self.assertEqual(data["registry"][0]["pixel_sha"], renders[1]["pixel_sha"])
            self.assertEqual(data["inference"][1]["image"], native)
            self.assertEqual(data["registry"][2]["duplicate_of"], "native")
            self.assertEqual(data["registry"][3]["status"], "unavailable")
            self.assertEqual(data["registered"], 4)
            self.assertEqual(core.file_hash(native) == core.file_hash(clone), False)
            initial_clone = intake("old-copy", raster("old-copy", "blue", "new metadata"), ".png")
            linked = publisher.inference_manifest([base, initial_clone], renders)
            self.assertEqual(linked["registered"], 2)
            self.assertEqual(linked["registry"][0]["initial_pixel_sha"], renders[0]["pixel_sha"])
            self.assertEqual(linked["registry"][0]["initial_image_sha"], renders[0]["image_sha"])
            self.assertEqual(linked["registry"][1]["duplicate_of"], base["id"])
            initial = publisher.inference_manifest([base], renders, "initial")
            self.assertEqual(initial["inference"][0]["image"], old)
            bad = deepcopy(renders)
            bad[1]["pixel_sha"] = core.digest("wrong")
            with self.assertRaises(ValueError):
                publisher.inference_manifest([base], bad, "publisher-font")
            incomplete = deepcopy(renders)
            del incomplete[1]["pixel_sha"]
            with self.assertRaisesRegex(ValueError, "pixel"):
                publisher.inference_manifest([base], incomplete)
            svg.write_text("<svg><!-- changed source --></svg>")
            with self.assertRaisesRegex(ValueError, "original"):
                publisher.inference_manifest([base], renders)

            paired = [
                dict(id="svg", original_sha=base["original_sha"], task=t, condition=c)
                for t in core.TASKS
                for c in ("initial", "publisher-font")
            ]
            self.assertEqual(len(publisher.pair_renders(paired)), 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                publisher.pair_renders(paired + [dict(paired[1], condition="font")])

            # Recruitment may reject duplicates before admission. Already frozen entries keep both questions.
            elig = [
                dict(
                    r,
                    status="candidate",
                    language="en",
                    standalone=True,
                    common_scale=True,
                    labeled=True,
                    accessible=True,
                    magnitudes=[1, 4, 2, 3],
                )
                for r in ledger[1:3]
            ]
            fresh = intake("fresh", raster("fresh", "yellow", "e"), ".png")
            elig.append(dict(elig[0], **fresh))
            enrolled = publisher.enroll(elig, [], [])
            self.assertEqual(enrolled["counts"], {"admitted": 2, "excluded": 1})
            available = [r for r in data["inference"] if r["image"]]
            rows = [
                dict(r, task=t, zero="label", final="label", status="text")
                for r in available
                for t in core.TASKS
            ]
            self.assertEqual(len(routing.inventory(rows)), 4)
            foreign = [
                dict(
                    q,
                    id="foreign",
                    parent="foreign",
                    image_sha=core.file_hash(clone),
                    original_sha=core.file_hash(clone),
                )
                for q in rows
                if q["id"] == "native"
            ]
            with self.assertRaisesRegex(ValueError, "duplicate"):
                routing.inventory(rows + foreign)
            self.assertTrue(
                final.source_aliases(data["registry"][1])
                & final.source_aliases(
                    dict(
                        id="other",
                        parent="independent",
                        semantic_id="other",
                        original_sha=core.file_hash(clone),
                        pixel_sha=data["registry"][1]["pixel_sha"],
                    )
                )
            )

    def test_native_render_preserves_transparent_rgb_and_jpeg_bytes(self):
        with TemporaryDirectory() as tmp:
            for mode, ext, color in (("RGBA", "png", (3, 8, 12, 0)), ("RGB", "jpg", (9, 25, 40))):
                source = Path(tmp) / ("source." + ext)
                target = Path(tmp) / ("render." + ext)
                Image.new(mode, (7, 3), color).save(source)
                receipt = render.render_asset(
                    dict(
                        raster=str(source),
                        original_sha=core.file_hash(source),
                        revision="test",
                        viewport=[7, 3],
                    ),
                    target,
                )
                with Image.open(source) as image:
                    self.assertEqual(receipt["pixel_sha"], render.pixel_hash(image))
                self.assertEqual(receipt["image_sha"], core.file_hash(source))
                self.assertEqual(target.read_bytes(), source.read_bytes())


def region(series):
    return dict(
        id=series,
        parent="p" + series,
        series=series,
        original_sha=core.digest(["source", series]),
        pixel_sha=core.digest(["rgb", series]),
        image_sha=core.digest(series),
        box=[2, 2, 5, 5],
        truth=[2, 2, 5, 5],
        limits=[0, 0, 9, 9],
        glyph=2,
    )


class Fitted(TestCase):
    def test_read_blocks_training_alias_before_ocr(self):
        correction = reading.calibration([region("T")] * 8, [region("S")])
        for row in (
            region("S"),
            dict(region("U"), parent="pS"),
            dict(region("U"), parent="S"),
            dict(region("U"), siblings=["T"]),
            dict(region("U"), pixel_sha=region("T")["pixel_sha"]),
        ):
            with self.subTest(row=row["id"]), self.assertRaisesRegex(ValueError, "overlap"):
                workflow.execute(
                    "p2",
                    "read",
                    dict(arm="fitted"),
                    Inputs(correction=correction, images=[dict(row, role="heldout_development")]),
                    None,
                    Path("/no-ocr"),
                    {},
                )


class Sealed(TestCase):
    def test_publisher_policy_names_and_synthetic_entry(self):
        policy = templates.recipe("p6", "lock", "/unused")["config"]["policy"]
        for key in ("development_sha256", "cohort_sha256", "execution_sha256", "key_sha256"):
            policy[key] = "a" * 64
        for name in ("horizontal", "actions"):
            policy.update(candidate=name, claim_order=[name], routing_sha256="c" * 64)
            self.assertEqual(statistics.final_lock(policy)["policy"], policy)
        self.assertIn("synthetic-confirm", workflow.ACTIONS["p6"])


class FittedComparison(TestCase):
    def test_verified_read_cli_and_both_compare_inputs(self):
        import os
        import study_cli
        from study import validation

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "out"
            lang = root / "eng.traineddata"
            lang.write_bytes(b"test")
            engine = Mock(release_digest={"test": "1"})
            engine.costs = statistics.Costs()
            reader_cfg = dict(
                reader_digest=core.digest(engine.release_digest),
                ocr_sha256=core.file_hash(lang),
                eng_sha256=core.file_hash(lang),
                arm="fitted",
            )
            def sample(series):
                image = Image.new("RGB", (8, 6), "#" + core.digest(series)[:6])
                path = root / (series + ".png")
                if not path.exists():
                    image.save(path)
                return dict(
                    region(series),
                    image=str(path),
                    image_sha=core.file_hash(path),
                    original_sha=core.file_hash(path),
                    pixel_sha=render.pixel_hash(image),
                )

            fit = reading.calibration([sample("T")] * 8, [sample("S")])

            def run_read(series, source, correction=fit, diagnostic=False, role="heldout_development"):
                blind = dict(
                    id=series,
                    series=series,
                    role=role,
                    wave="development",
                    orientation="h_bar",
                    image=source["image"],
                    **{k: source[k] for k in ("parent", "image_sha", "pixel_sha", "original_sha")},
                )
                name = "read-" + core.digest([blind, correction, diagnostic])[:9]
                job = templates.recipe("p2", "read", root)
                job["config"] = dict(reader_cfg, diagnostic_only=diagnostic)
                for label, role, data in (
                    ("images", "blind", [blind]),
                    ("correction", "calibration", correction),
                ):
                    path = root / (name + label + ".json")
                    core.pin(path, data)
                    job["inputs"][label] = dict(path=str(path), role=role, sha256=core.file_hash(path))
                path = root / (name + ".json")
                core.pin(path, job)
                rows = [dict(task=t, status="text", zero="A", final="A") for t in core.TASKS]
                with (
                    patch.dict(workflow.BOUNDARIES, reader=lambda *args: engine),
                    patch.object(reading, "read_image", return_value=rows),
                    patch.dict(os.environ, G3_OCR_EXECUTABLE=str(lang), TESSDATA_PREFIX=tmp),
                    patch("study.core.commit", return_value=job["asset_id"]),
                    patch("study_cli.provenance", return_value={}),
                ):
                    study_cli.main(
                        [
                            "study",
                            "p2",
                            "read",
                            "--job",
                            str(path),
                            "--asset-root",
                            str(root / "asset"),
                            "--run",
                            name,
                            "--output",
                            str(run_dir),
                            "--execute",
                        ]
                    )
                return core.read(run_dir / name / "operation.json")

            legacy = dict(method="deterministic", padding=0.25)
            with self.assertRaisesRegex(ValueError, "overlap"):
                run_read("S", sample("S"))
            with self.assertRaisesRegex(ValueError, "receipt"):
                run_read("U", sample("U"), legacy)
            # S is re-encoded and presented with U's unrelated declared pixel digest.
            duplicate = root / "renamed.png"
            info = PngImagePlugin.PngInfo()
            info.add_text("comment", "different encoding")
            with Image.open(sample("S")["image"]) as im:
                im.save(duplicate, pnginfo=info)
            reused = dict(
                sample("U"),
                image=str(duplicate),
                image_sha=core.file_hash(duplicate),
                original_sha=core.file_hash(duplicate),
            )
            with self.assertRaisesRegex(ValueError, "RGB"):
                run_read("U", reused)
            historical = run_read("S", sample("S"), legacy, True)
            self.assertTrue(historical["questions"][0]["diagnostic_only"])
            refs, aggregated = {}, {}
            cfg = dict(arms=["incumbent", "fitted"], alternative_arms=["fixed"])
            for series, prefix in (("D", ""), ("U", "heldout_")):
                source = sample(series)
                role = "heldout_development" if prefix else "development"
                fit_read = run_read(series, source, role=role)
                reg = [
                    dict(
                        {k: source[k] for k in ("id", "parent", "image_sha", "original_sha", "pixel_sha")},
                        group=series,
                        role=role,
                        views=[0],
                    )
                ]
                key = [
                    dict(id=series, task=t, view=0, image_sha=source["image_sha"], answer="A")
                    for t in core.TASKS
                ]
                refs[prefix + "registry"], refs[prefix + "scoring_key"] = reg, key
                observations = []
                for arm in cfg["arms"] if prefix else cfg["arms"] + ["fixed"]:
                    qs = [
                        dict(q, role=role, arm=arm, prediction="A" if arm == "fitted" else "B")
                        for q in fit_read["questions"]
                    ]
                    cost = [
                        dict(
                            stage="chart_ocr",
                            chart=series,
                            image_sha=source["image_sha"],
                            reader_arm=arm,
                            status="completed",
                            seconds=1.0,
                        )
                    ]
                    refs[prefix + "reader_" + arm] = dict(questions=qs, cost_events=cost, correction=fit)
                    observations.extend(validation.score_questions(reg, qs, key, [arm]))
                    if not prefix:
                        aggregated["cost_" + arm] = cost
                aggregated[prefix + "comparison"] = dict(
                    arms=cfg["arms"], registry=reg, correction=fit, observations=observations
                )

            def compare(inputs):
                return workflow.execute("p2", "compare", cfg, Inputs(**inputs), None, None)

            for variant in (refs, aggregated):
                self.assertTrue(compare(variant)["advance"])
            conflicting = deepcopy(aggregated)
            conflicting["heldout_comparison"]["registry"][0].update(group="S", series="U")
            self.assertFalse(compare(conflicting)["advance"])
            refs["heldout_reader_fitted"]["correction"] = reading.calibration([sample("T")] * 8, [sample("Z")])
            self.assertFalse(compare(refs)["advance"])
            for change in (
                dict(group="S"),
                dict(parent="pT"),
                dict(siblings=["pS"]),
                dict(initial_pixel_sha=sample("S")["pixel_sha"]),
            ):
                changed = deepcopy(aggregated)
                changed["heldout_comparison"]["registry"][0].update(change)
                result = compare(changed)
                self.assertFalse(result["advance"])
                self.assertIn("overlap", str(result["hold_reasons"]))
            for change in ("missing", "old", "swapped", "diagnostic"):
                changed = deepcopy(aggregated)
                held = changed["heldout_comparison"]
                if change == "missing":
                    held.pop("correction")
                elif change == "old":
                    held["correction"] = legacy
                elif change == "swapped":
                    held["correction"]["padding"] = 0.75
                else:
                    for q in held["observations"]:
                        q["diagnostic_only"] = True
                self.assertFalse(compare(changed)["advance"])


class PublisherFinal(TestCase):
    def test_development_and_confirm_make_the_same_calls(self):
        import os

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            lang = root / "eng.traineddata"
            lang.write_bytes(b"fixture")
            h = core.file_hash(lang)
            engine = Mock(release_digest={"fixture": "reader"}, costs=statistics.Costs())
            reader = dict(
                arm="incumbent",
                reader_digest=core.digest(engine.release_digest),
                ocr_sha256=h,
                eng_sha256=h,
                implementation=routing.code_identity(),
                padding=0.25,
                share_preprocessing=False,
            )
            alternate = dict(reader, arm="reread")
            ctx = dict(
                model_digest=h,
                processor_digest=h,
                prompts=dict(max="maximum", min="minimum"),
                zoom="full",
                batch="single",
                decode=dict(method="greedy", max_new_tokens=12),
            )
            model_cfg = dict(model_digest=h, processor_digest=h)
            execution = dict(
                model=model_cfg,
                hardware={},
                context=ctx,
                reader_arm="incumbent",
                **{k: reader[k] for k in ("reader_digest", "ocr_sha256", "eng_sha256")},
            )

            def observations(i, arm):
                qs = []
                for task in core.TASKS:
                    blank = (i in (7, 11) and task == "min") or (i in (9, 13) and task == "max")
                    deskew = i in (1, 2, 3, 5, 6) and task == "max"
                    text = "" if blank else "label"
                    alt = arm == "reread" and i == 0 and task == "max"
                    qs.append(
                        dict(
                            task=task,
                            status="empty_text" if blank else "text",
                            zero="old" if deskew else text,
                            final="alternate" if alt else text,
                            slot=1,
                            bounds=[0, 0, 1, 1],
                            table=[],
                        )
                    )
                return qs

            def development(prefix, n, sparse=False):
                reg, qs = publisher_inventory(n)
                for r in reg:
                    i = int(r["id"])
                    r.update(
                        id=prefix + str(i),
                        condition="publisher-font",
                        pixel_sha=core.digest([prefix, i]),
                        image_sha=core.digest(["file", prefix, i]),
                    )
                base, other = [], []
                for q in qs:
                    i, task = int(q["id"]), q["task"]
                    meta = dict(
                        q,
                        id=reg[i]["id"],
                        pixel_sha=reg[i]["pixel_sha"],
                        image_sha=reg[i]["image_sha"],
                        orientation="h_bar" if i % 4 == 0 else "v_bar",
                        condition="publisher-font",
                    )
                    for rows, arm in ((base, reader), (other, alternate)):
                        data = next(v for v in observations(i, arm["arm"]) if v["task"] == task)
                        rows.append(dict(meta, **data, reader_spec=arm))
                strata = routing.action_strata(base)
                actions = [
                    dict(
                        id=r["id"],
                        role="development",
                        action=a,
                        stratum=strata[r["id"]],
                        both_correct=strata[r["id"]] == "h_bar/stable/stable" and a == "both",
                        full_counterfactual=True,
                    )
                    for r in reg
                    for a in routing.ACTIONS
                ]
                return workflow.execute(
                    "p3",
                    "plan",
                    dict(contexts=dict(default=ctx)),
                    Inputs(
                        registry=reg,
                        questions=base,
                        horizontal_observations=other,
                        action_observations=actions[:4] if sparse else actions,
                    ),
                    None,
                    None,
                )

            selection = development("dev-", 100)["plan"]
            expected = development("final-", 43)
            self.assertEqual((expected["plan"]["budget"], selection["budget"]), (4, 10))
            self.assertEqual(set(expected["fitted"]["actions"].values()), set(routing.ACTIONS))
            colors, reg, views, key = {}, [], [], []
            for i in range(43):
                ident = "final-" + str(i)
                im = Image.new("RGB", (2, 2), (i, 0, 0))
                path = root / (ident + ".png")
                im.save(path)
                colors[ident] = im
                view = dict(
                    id=ident,
                    parent=ident,
                    series="new" + str(i % 3),
                    role="final",
                    wave="final",
                    orientation="h_bar" if i % 4 == 0 else "v_bar",
                    condition="publisher-font",
                    image=str(path),
                    original_sha=core.file_hash(path),
                    image_sha=core.file_hash(path),
                    pixel_sha=render.pixel_hash(im),
                )
                views.append(view)
                reg.append(
                    dict(
                        id=ident,
                        parent=ident,
                        role="final",
                        wave="final",
                        group=view["series"],
                        views=[0],
                        semantic_id=ident,
                        **{k: view[k] for k in ("condition", "original_sha", "image_sha", "pixel_sha")},
                    )
                )
                key.extend(
                    dict(id=ident, view=0, task=t, image_sha=view["image_sha"], answer="label")
                    for t in core.TASKS
                )
            sealed = dict(
                registry=reg,
                images=views,
                reserved_series=sorted({r["group"] for r in reg}),
                development_series=sorted({r["group"] for r in selection["lineage"]}),
            )
            for variant in ("horizontal", "actions", "deskew", "paired", "sparse-actions"):
                name = variant
                if variant == "sparse-actions":
                    name = "actions"
                    selection = development("dev-", 100, sparse=True)["plan"]
                    expected = development("final-", 43, sparse=True)
                    self.assertEqual(expected["fitted"]["method"], "fixed_deskew")
                with self.subTest(candidate=variant):
                    policy = dict(
                        candidate=name,
                        comparator="blank",
                        endpoint="both_source",
                        normalization="NFKC_casefold_alnum",
                        visibility="all_admitted",
                        strata=["group"],
                        cap=0.05,
                        seed=20261127,
                        claim_order=[name],
                        cohort_sha256=core.digest(sealed),
                        key_sha256=core.digest(key),
                        execution_sha256=core.digest(execution),
                        development_sha256=core.digest(selection),
                        routing_sha256=core.digest(selection["policy"]),
                    )
                    cfg = dict(policy=policy, execution=execution)
                    lock = workflow.execute(
                        "p6", "lock", cfg, Inputs(development_gate=selection), None, None
                    )["lock"]
                    run = core.Run(root / variant)

                    class OrderedInputs(Inputs):
                        def __call__(self, name, *roles):
                            if (
                                name == "scoring_key"
                                and not (run.path / "final-predictions.json").is_file()
                            ):
                                raise AssertionError("early answer access")
                            return super().__call__(name, *roles)

                    inputs = OrderedInputs(
                        lock=lock, sealed=sealed, development_gate=selection, scoring_key=key
                    )
                    io = dict(
                        image=lambda r: colors[r["id"]],
                        reader=lambda *args: engine,
                        model=lambda spec: Mock(predict=Mock(return_value="label")),
                        device=lambda h: {},
                    )
                    with (
                        patch.dict(os.environ, G3_OCR_EXECUTABLE=str(lang), TESSDATA_PREFIX=tmp),
                        patch.object(
                            reading,
                            "read_image",
                            side_effect=lambda im, eng, arm, *args: observations(
                                im.getpixel((0, 0))[0], arm
                            ),
                        ),
                        run.open({"case": name}),
                    ):
                        result = workflow.execute("p6", "confirm", cfg, inputs, run, root, io)
                    decisions = result["routing"]
                    self.assertEqual(decisions["decisions"][name], expected["plan"]["demand"][name])
                    self.assertEqual(decisions["mandatory"], expected["plan"]["mandatory"])
                    self.assertEqual(result["actual_extra"], len(expected["plan"]["extras"][name]))
                    if name == "actions":
                        self.assertEqual(decisions["allocation"]["actions"], expected["fitted"]["actions"])
                    if name == "horizontal":
                        self.assertIn(("final-0", "max"), decisions["extras"][name])
                        self.assertNotIn(("final-0", "max"), expected["plan"]["extras"]["deskew"])
                    for what in ("policy", "render", "estimates"):
                        bad = deepcopy(cfg)
                        tampered = deepcopy(selection)
                        if what == "policy":
                            bad["execution"]["context"]["decode"]["max_new_tokens"] += 1
                        elif what == "render":
                            bad["policy"]["cohort_sha256"] = "0" * 64
                        else:
                            tampered["policy"]["estimates"] = {"tampered": {}}
                        spy = OrderedInputs(
                            lock=lock, sealed=sealed, development_gate=tampered, scoring_key=key
                        )
                        with self.assertRaises(ValueError):
                            workflow.execute("p6", "confirm", bad, spy, run, root, {})
                        self.assertNotIn("sealed", spy.calls)
                        self.assertNotIn("scoring_key", spy.calls)


class IndependentPanels(TestCase):
    def setUp(self):
        import tempfile

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.rows, self.images, self.key = [], [], []
        self.history = []
        for i in range(24):
            for view in range(2):
                self.history.append(
                    dict(
                        id=f"dev-{i}",
                        parent=f"prior-{i}",
                        source=f"source-{i}",
                        view=view,
                        group=f"fresh-17-{i}",
                        role="heldout_development",
                        seed=17,
                        generator_sha=core.digest("dev-gen"),
                        font_sha=core.digest("dev-font"),
                        image_sha=core.digest(["file", i, view]),
                        pixel_sha=core.digest(["pixel", i, view]),
                    )
                )
        self.history = [
            dict(self.history[0], role=role, group=role) for role in ("training", "calibration")
        ] + self.history
        for i in range(4):
            for view in range(2):
                ident = "pair" + str(i)
                im = Image.new("RGB", (4, 3), (10 + i, view, 5))
                path = self.root / (ident + str(view) + ".png")
                im.save(path)
                image = dict(
                    id=ident, view=view, image_sha=core.file_hash(path), pixel_sha=render.pixel_hash(im)
                )
                self.rows.append(
                    dict(
                        image,
                        parent="p" + ident,
                        group="new" + str(i % 2),
                        seed=79,
                        source="s" + ident,
                        generator_sha=core.digest("new-gen"),
                        font_sha=core.digest("new-font"),
                        role="final",
                    )
                )
                self.images.append(dict(image, image=str(path)))
                for t in core.TASKS:
                    self.key.append(
                        dict(
                            id=ident,
                            view=view,
                            task=t,
                            image_sha=image["image_sha"],
                            format="four_choice",
                            answer=view,
                        )
                    )
        job = templates.recipe("p6", "synthetic-confirm", self.root)
        self.cfg = job["config"]
        self.cfg["policy"].update(sealed_sha256=core.digest(self.images), key_sha256=core.digest(self.key))
        checkpoint = self.root / "fake-checkpoint"
        checkpoint.write_bytes(b"frozen dummy")
        self.checkpoint = checkpoint
        for spec in self.cfg["execution"]["seeds"]["17"].values():
            spec["model"].update(model_digest=core.digest("m"), processor_digest=core.digest("p"))
            if spec.get("checkpoint"):
                spec["checkpoint"] = dict(path=str(checkpoint), sha256=core.file_hash(checkpoint))
        self.cfg["execution"]["seeds"]["37"] = deepcopy(self.cfg["execution"]["seeds"]["17"])
        # Distinct fitted bytes per seed.
        cp = self.root / "fake-37"
        cp.write_bytes(b"seed37")
        self.cfg["execution"]["seeds"]["37"]["candidate"]["checkpoint"] = dict(
            path=str(cp), sha256=core.file_hash(cp)
        )
        self.inputs = dict(roster=self.rows, history=self.history)

    def lock(self, values=None):
        spy = Inputs(**(self.inputs if values is None else values))
        result = workflow.execute("p6", "synthetic-lock", self.cfg, spy, None, None, {})
        self.assertEqual(set(spy.calls), {"history", "roster"})
        return result["lock"]

    def test_blind_publication_four_answers_and_resume(self):
        from study import contracts, adapters

        run = core.Run(self.root / "run")
        lock = self.lock()

        class Ordered(Inputs):
            def __call__(self, name, *roles):
                if name == "scoring_key":
                    frozen = core.read(run.path / "final-predictions.json")
                    if len(frozen) != 64 or any("correct" in q for q in frozen):
                        raise AssertionError("early or contaminated prediction freeze")
                return super().__call__(name, *roles)

        data = Ordered(**self.inputs, lock=lock, sealed=self.images, scoring_key=self.key)

        def predict(runtime, rows, cfg):
            qs = []
            for r in rows:
                for t in core.TASKS:
                    number = int(r["id"][-1])
                    candidate = cfg["decoder"] == "slot_head"
                    answer = r["view"]
                    if t == "min" and r["view"] == 1:
                        if candidate and number == 2:
                            continue
                        if number in ((1,) if candidate else (0, 2)):
                            answer = 3
                    qs.append(
                        dict(
                            id=r["id"],
                            view=r["view"],
                            task=t,
                            image_sha=r["image_sha"],
                            prediction=answer,
                            status="completed",
                            evaluation=dict(
                                arm=cfg["arm"],
                                model=cfg["model"]["model_digest"],
                                processor=cfg["model"]["processor_digest"],
                                checkpoint=(cfg.get("checkpoint") or {}).get("sha256"),
                                seed=cfg["seed"] if cfg.get("checkpoint") else None,
                                step=32 if cfg.get("checkpoint") else None,
                            ),
                        )
                    )
            return qs

        io = dict(
            image=adapters.image_file,
            device=Mock(return_value={}),
            model=Mock(return_value=Mock()),
            sealed_predict=Mock(side_effect=predict),
        )
        with run.open({"fixture": "synthetic"}):
            for _ in range(2):
                result = workflow.execute("p6", "synthetic-confirm", self.cfg, data, run, self.root, io)
                summary = contracts.publish(run, "p6", "synthetic-confirm", result, {}, True)
                contracts.verify(run.path, summary)
                for seed, stats in result["seeds"].items():
                    self.assertEqual(stats["registered"], 4)
                    self.assertEqual(stats["primary_accuracy"][seed + "/candidate"]["correct"], 2)
                    self.assertEqual(stats["statuses"]["unavailable"], 1)
                    self.assertEqual(stats["cells"], dict(both=1, neither=1, repair=1, regression=1))
                    self.assertEqual(len(stats["ci"]), 2)
                self.assertFalse(result["confirmed"])
                self.assertEqual(result["registered"], 4)
        self.assertEqual(io["sealed_predict"].call_count, 4)

    def test_leakage_and_identity_fail_before_answers(self):
        for field in (
            "parent",
            "id",
            "source",
            "group",
            "generator_sha",
            "font_sha",
            "pixel_sha",
            "image_sha",
        ):
            rows = deepcopy(self.rows)
            rows[0][field] = self.history[0][field]
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.lock(dict(self.inputs, roster=rows))
        for change in (
            dict(role="development"),
            dict(answer=1),
            dict(group="fresh-37-23"),
            dict(pixel_sha=self.rows[-1]["pixel_sha"]),
        ):
            rows = deepcopy(self.rows)
            rows[0].update(change)
            with self.assertRaises(ValueError):
                self.lock(dict(self.inputs, roster=rows))
        with self.assertRaisesRegex(ValueError, "24 development"):
            self.lock(dict(self.inputs, history=self.history[:-2]))
        frozen = self.lock()
        values = dict(self.inputs, lock=frozen, sealed=self.images, scoring_key=self.key)
        spy = Inputs(**values)
        spy.refs["scoring_key"]["key"] = ["another"]
        with self.assertRaisesRegex(ValueError, "lock"):
            workflow.execute("p6", "synthetic-confirm", self.cfg, spy, None, None, {})
        self.assertNotIn("sealed", spy.calls)
        changed = Inputs(**dict(values, scoring_key=[]))
        with self.assertRaisesRegex(ValueError, "key"):
            workflow.execute("p6", "synthetic-confirm", self.cfg, changed, None, None, {})
        self.assertNotIn("sealed", changed.calls)
        self.checkpoint.write_bytes(b"different bytes")
        clean = Inputs(**values)
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            workflow.execute("p6", "synthetic-confirm", self.cfg, clean, None, None, {})
        self.assertNotIn("sealed", clean.calls)
        self.assertNotIn("scoring_key", clean.calls)
