"""Design review regressions with hand-written records, fake responses and temporary artifacts."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from study import binding, contracts, core, final, panels, publisher, reading, routing, statistics
from study import teacher, templates, validation, workflow
from test_study_mechanisms import publisher_inventory


class Inputs:
    def __init__(self, **values):
        self.values = values
        self.refs = {k: {"sha256": core.digest(v)} for k, v in values.items()}
        self.calls = []

    def __call__(self, name, *roles):
        self.calls.append(name)
        return self.values[name]


class Publication(TestCase):
    def test_owned_checkpoint_bytes_verified_after_publication(self):
        with TemporaryDirectory() as tmp:
            run = core.Run(Path(tmp))
            with run.open({"package": "fixture"}):
                f = run.path / "weights.bin"
                f.write_bytes(b"hand-written checkpoint surrogate")
                cp = dict(path=str(f), sha256=core.file_hash(f))
                summary = contracts.publish(
                    run, "p4", "initialize", dict(training=dict(selected_checkpoint=cp)), {}, True
                )
                contracts.verify(run.path, summary)
                f.write_bytes(b"corrupted")
                with self.assertRaisesRegex(ValueError, "payload differs"):
                    contracts.verify(run.path, summary)


class Review(TestCase):
    def setUp(self):
        self.queue = [dict(id="i", task="min", image_sha="px")]
        self.one = dict(
            id="i",
            task="min",
            reader="r1",
            text="A-X",
            uncertain=[],
            slot=1,
            visibility="full",
            crop_visibility="full",
        )
        self.two = dict(self.one, reader="r2", text="AY")
        self.gold = [dict(id="i", task="min", text="A-X", categories=["AB", "A-X", "AY", "AD"], slot=1)]

    def test_open_disagreement_and_provisional_cannot_open_key(self):
        for records in ([self.one], [self.one, self.two]):
            review = publisher.adjudicate(self.queue, records, [])
            data = Inputs(queue=self.queue, adjudicated=review, scoring_key=self.gold)
            with self.assertRaisesRegex(ValueError, "close blind"):
                workflow.execute("p1", "score", {"close_provisional": True}, data, None, None)
            self.assertEqual(data.calls, ["adjudicated", "queue"])

    def test_closed_unreadable_and_stale_failed_prediction(self):
        closure = dict(id="i", task="min", disposition="unresolved", reason="conflicting last glyph")
        review = publisher.adjudicate(self.queue, [self.one, self.two], [closure])
        publisher.closed_reviews(self.queue, review)
        stale = dict(id="i", task="min", status="failed", prediction="A-X", image_sha="px")
        result = publisher.visible_scores(review, [stale], self.gold)
        self.assertEqual((result["registered"], result["readable"]), (1, 0))
        self.assertFalse(result["rows"][0]["category_correct"] or result["rows"][0]["source_correct"])
        pending = publisher.adjudicate(
            self.queue, [self.one], [dict(closure, disposition="reader_unavailable")]
        )
        self.assertEqual(pending[0]["state"], "closed_provisional")
        forged = deepcopy(review)
        forged[0]["records"][1]["reader"] = "r1"
        with self.assertRaises(ValueError):
            publisher.closed_reviews(self.queue, forged)

    def test_unavailable_chart_remains_in_p1_p2_p3(self):
        ledger = [
            dict(
                id=str(i),
                parent=str(i),
                series="G",
                orientation="h_bar",
                status="admitted",
                wave="prospective",
            )
            for i in range(2)
        ]
        data = publisher.inference_manifest(ledger, [], "font")
        rows = workflow.question_rows(data["inference"], None, "incumbent", {}, None, {})
        plan = routing.registered_plan(data["registry"], rows)
        self.assertEqual(len(plan["failed"]), 4)
        self.assertEqual(plan["mandatory"], [])
        self.assertEqual(len(plan["lineage"]), 2)
        self.assertFalse(plan["gate"]["waves"])

    def test_unicode_exact_copy_and_canonical_category_are_separate(self):
        review = publisher.adjudicate(self.queue, [self.one, dict(self.one, reader="r2")], [])
        publisher.closed_reviews(self.queue, review)
        q = publisher.visible_scores(review, [dict(id="i", task="min", answer="ax")], self.gold)["rows"][0]
        self.assertTrue(q["visible_correct"] and q["category_correct"] and q["source_correct"])
        self.assertFalse(q["visible_verbatim"] or q["source_verbatim"])

    def test_deferred_origin_can_fill_missing_hash_without_changing_existing_identity(self):
        fixture = dict(
            id="origin",
            parent="p",
            wave="prospective",
            series="s",
            original_sha="x",
            pixel_sha=None,
            semantic_id="t",
            accessible=True,
            language="en",
            standalone=True,
            common_scale=True,
            labeled=True,
            magnitudes=[1, 2, 3, 4],
        )
        first = publisher.enroll([fixture], [], [])
        self.assertEqual(first["counts"], {"deferred": 1})
        admitted = publisher.enroll([dict(fixture, pixel_sha="p1", reconsider=True)], first["ledger"], [])
        self.assertEqual(admitted["counts"], {"admitted": 1})
        self.assertEqual(admitted["ledger"][0]["prior_dispositions"], [["deferred", "missing_lineage"]])
        with self.assertRaisesRegex(ValueError, "identity changed"):
            publisher.enroll([dict(fixture, reconsider=True, original_sha="other")], first["ledger"], [])


class ReaderAndRouting(TestCase):
    def test_heldout_effect_and_observed_alternative_cost(self):
        arms = ["incumbent", "signed"]

        def inputs(id_, group, role, alternatives):
            qs = [
                dict(id=id_, task=t, view=0, arm=a, status="completed", correct=a != "incumbent")
                for t in core.TASKS
                for a in [*arms, *alternatives]
            ]
            return dict(
                registry=[dict(id=id_, group=group, parent=id_, role=role, image_sha=id_,
                               pixel_sha="rgb-" + id_, original_sha="file-" + id_, views=[0])],
                arms=arms,
                observations=qs,
            )

        dev = inputs("a", "old", "development", ["fixed"])
        held = inputs("b", "new", "heldout_development", [])

        def measured(arm, seconds):
            return [
                dict(
                    stage="chart_ocr",
                    chart="a",
                    image_sha="a",
                    reader_arm=arm,
                    status="completed",
                    seconds=seconds,
                )
            ]

        costs = {a: measured(a, v) for a, v in zip([*arms, "fixed"], [2, 1, 3])}

        def score(change):
            return validation.reader_comparison(dev, held, change, ["fixed"])

        self.assertTrue(score(costs)["advance"])
        self.assertFalse(score(dict(costs, fixed=measured("fixed", 0.5)))["advance"])
        self.assertFalse(score({})["advance"])
        source = held["registry"][0]
        for alias in (
            dict(image_sha="a"),
            dict(pixel_sha="rgb-a"),
            dict(original_sha="file-a"),
            dict(initial_image_sha="file-a"),
            dict(initial_pixel_sha="rgb-a"),
            dict(siblings=["a"]),
            dict(family_ids=["old"]),
        ):
            with self.subTest(alias=alias):
                held["registry"][0] = dict(source, **alias)
                result = score(costs)
                self.assertFalse(result["advance"])
                self.assertIn("evaluation source overlap", result["hold_reasons"])
        held["registry"][0] = dict(source, pixel_sha=None)
        self.assertFalse(score(costs)["advance"])
        held["registry"][0] = source
        held["registry"][0]["group"] = "old"
        with self.assertRaisesRegex(ValueError, "overlap"):
            score(costs)

    def test_sequential_bounds_cannot_cross_incumbent(self):
        box, limits, target = (10, 10, 20, 20), (0, 0, 30, 30), (6, 8, 23, 25)
        grown = reading.adjust(box, limits, target, 4, "asymmetric", 0.25)
        bounded = reading.adjust(box, limits, target, 4, "bounded", 0.25, (14, 9, 21, 21))
        self.assertEqual(bounded, (10, 8, 22, 22))
        self.assertLess(grown[0], bounded[0])
        self.assertGreater(reading.adjust(box, limits, (14, 9, 21, 21), 4, "signed", 0.25)[0], box[0])

    def test_wrong_wave_foreign_parent_and_context_rejected_before_device(self):
        registry, rows = publisher_inventory()
        data = Inputs(registry=registry, questions=rows)
        ctx = templates.recipe("p3", "infer", "/absent")["config"]
        ctx["contexts"]["random"] = dict(ctx["contexts"]["default"], zoom="crop")
        never = Mock(side_effect=AssertionError)
        with self.assertRaisesRegex(ValueError, "identical"):
            workflow.execute("p3", "infer", ctx, data, None, None, {"device": never})
        never.assert_not_called()
        rows[0]["parent"] = "another"
        with self.assertRaises(ValueError):
            routing.registered_plan(registry, rows)
        registry[0]["role"] = rows[0]["role"] = "final"
        with self.assertRaises(ValueError):
            routing.registered_plan(registry, rows)

    def test_randomized_training_requires_all_action_probabilities(self):
        rows = [
            dict(
                id=str(i),
                role="development",
                action=a,
                stratum="s",
                randomized=True,
                predeclared=True,
                probability=0.25,
                both_correct=a == "both",
            )
            for i, a in enumerate(routing.ACTIONS)
        ]
        with self.assertRaisesRegex(ValueError, "exploration support"):
            routing.fit_actions(rows, minimum=1)
        valid = [dict(r, action_probabilities=dict.fromkeys(routing.ACTIONS, 0.25)) for r in rows]
        self.assertEqual(routing.fit_actions(valid, minimum=1)["s"]["both"], 1)


def binding_evidence(seed):
    reg = [dict(id="pair", group="g", views=[0, 1], kind="relabel", role="heldout_development")]

    def outputs(arm):
        ident = dict(arm=arm, seed=seed, checkpoint=f"{arm}-{seed}", step=32, model="2b", processor="p")
        good = arm == "C"
        qs = [
            dict(
                id="pair",
                view=v,
                task=t,
                arm="direct",
                status="completed",
                correct=good,
                evaluation=ident,
                image_sha=str(v),
                alphabet="permutation",
            )
            for t in core.TASKS
            for v in (0, 1)
        ]
        ret = [
            dict(
                id=str(i),
                task=t,
                evaluation=ident,
                status="completed",
                image_sha=str(i),
                correct=True,
                alphabet="four_choice",
            )
            for i in range(59)
            for t in core.TASKS
        ]
        return qs, ret

    b, rb = outputs("B")
    c, rc = outputs("C")
    return [reg, b, c, rb, rc, dict(base="direct", candidate="direct"), seed]


class LearningEvidence(TestCase):
    def test_p4_checks_the_registered_retention_rows_at_evidence_and_advance(self):
        expected = core.digest(sorted((str(i), task, str(i)) for i in range(59) for task in core.TASKS))
        io = dict(retention_roster=lambda asset: expected)

        def evidence(seed, change=None):
            registry, b, c, rb, rc, decoders, _ = binding_evidence(seed)
            if change:
                change(rb, rc)
            inputs = Inputs(registry=registry, base_questions=b, candidate_questions=c,
                            base_retention=rb, candidate_retention=list(reversed(rc)))
            return workflow.execute("p4", "evidence", dict(seed=seed, decoders=decoders), inputs, None, None, io)

        def advance(seeds):
            return workflow.execute("p4", "advance", {}, Inputs(seeds=seeds), None, None, io)

        seeds = {str(seed): evidence(seed) for seed in (17, 37)}
        self.assertEqual(advance(seeds), {"advance": True})

        def substitute_both(base, candidate):
            for row in [*base, *candidate]:
                if row["id"] == "0":
                    row["image_sha"] = "different-image"

        with self.assertRaisesRegex(ValueError, "registered retention roster"):
            evidence(17, substitute_both)
        rewrites = (
            (lambda row: row.update(image_sha="different-image"), "retention_roster_unverified"),
            (lambda row: row.pop("image_sha"), "retention_roster_unverified"),
            (lambda row: row.update(candidate=1), "retention_outcomes_unverified"),
            (lambda row: row.update(candidate=False), "retention_gain_differs"),
        )
        for change, reason in rewrites:
            with self.subTest(reason=reason):
                copy = deepcopy(seeds)
                change(copy["37"]["retention"][0])
                self.assertEqual(advance(copy), dict(advance=False, reason=reason))

    def test_seed_checkpoint_and_comparison_population(self):
        a, b = [validation.binding_gain(*binding_evidence(s)) for s in (17, 37)]
        self.assertTrue(binding.promote({"17": a, "37": b}))
        self.assertFalse(binding.promote({"17": a, "37": a}))
        self.assertFalse(binding.promote({"17": a, "37": dict(b, evidence_population="other")}))
        for index, value in ((1, []), (6, 37)):
            args = binding_evidence(17)
            args[index] = value
            with self.assertRaises(ValueError):
                validation.binding_gain(*args)
        args = binding_evidence(17)
        args[1].pop()
        with self.assertRaisesRegex(ValueError, "missing registered"):
            validation.binding_gain(*args)

    def test_open_prompt_transcribes_actual_strings_and_four_slots(self):
        from PIL import Image

        backend = Mock(model_digest="native", processor_digest="processor")
        backend.generate.return_value = ["pear", "lime", "fig", "lime", "pear", "plum"]
        chart = dict(
            id="i",
            family="g",
            role="development",
            kind="open",
            views=[dict(image_sha="image", slots=[2, 1], mapping=["fig", "lime", "pear", "plum"])],
        )
        with patch("study.panels.image_file", return_value=Image.new("RGB", (20, 20))):
            res = panels.evaluate(
                backend,
                [dict(id="i", view=0, image_sha="image")],
                [chart],
                dict(arm="native", alphabet="open", max_new_tokens=8),
            )
        self.assertEqual((res["slot_correct"], res["slot_denominator"]), (4, 4))
        self.assertEqual(res["paired_counts"]["open"]["complete"], 1)
        self.assertNotIn("A, B", "".join(backend.generate.call_args.args[1]))
        backend.scores.assert_not_called()

    def test_block_target_consumption_matches_selection(self):
        parents = [dict(id=str(i)) for i in range(32)]
        alloc = teacher.assign(parents, "uniform", 17)
        selected = {r["id"] for r in alloc if r["selected"]}
        hist = []
        for i, p in enumerate(parents):
            target = ["c", p["id"]] if p["id"] in selected else None
            hist.append(
                dict(
                    id=p["id"],
                    step=i + 1,
                    target_id=target,
                    consumed_queries=[target] if target else [],
                    disposition="reused",
                    target_digest="a" * 64,
                )
            )
        rec = dict(
            seed=17,
            updates=32,
            order=[p["id"] for p in parents],
            origin_cursor=0,
            loss=dict(allocation="uniform", target="teacher"),
            allocation=alloc,
            history=hist,
        )
        collection = {
            "targets": {
                row["id"]: dict(collection="c", query_id=row["id"], response_digest="a" * 64)
                for row in parents
            }
        }
        collection["collection_digest"] = core.digest(collection)
        rec["loss"]["collection_digest"] = collection["collection_digest"]
        self.assertEqual(validation.verify_training_evidence(rec, collection)["unique_targets"], 8)
        idx = next(i for i, r in enumerate(hist) if r["target_id"])
        for changed in (dict(origin_cursor=1), dict(allocation=alloc[:-1])):
            with self.assertRaises(ValueError):
                validation.verify_training_evidence(dict(rec, **changed), collection)
        hist[idx]["target_digest"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "verified teacher response"):
            validation.verify_training_evidence(rec, collection)
        hist[idx]["target_id"] = None
        with self.assertRaisesRegex(ValueError, "selected and consumed"):
            validation.verify_training_evidence(rec, collection)

    def test_probe_cannot_stand_in_for_gated_utility_run(self):
        data = Inputs(parents=[])
        with self.assertRaisesRegex(ValueError, "full teacher intervention"):
            workflow.execute(
                "p5", "probe", dict(target="teacher", allocation="utility"), data, None, None, {}
            )
        self.assertEqual(data.calls, ["parents"])


class FinalGate(TestCase):
    def test_lock_rejects_unsupported_settings_and_false_development_waves(self):
        reg, qs = publisher_inventory()
        plan = routing.registered_plan(reg, qs)
        data = Inputs(development_gate=plan)
        policy = templates.recipe("p6", "lock", "/absent")["config"]["policy"]
        policy.update(
            development_sha256=core.digest(plan),
            cohort_sha256="a" * 64,
            key_sha256="b" * 64,
            execution_sha256="c" * 64,
        )
        policy["input_keys"] = {}
        self.assertEqual(len(final.development_identity(data, policy)), 100)
        with self.assertRaisesRegex(ValueError, "selector"):
            final.development_identity(data, dict(policy, input_keys={"development_gate": ["alternate"]}))
        lock = workflow.execute("p6", "lock", dict(policy=policy), data, None, None)
        self.assertEqual(lock["lock"]["sha256"], core.digest(policy))
        for changes in (
            dict(strata=["unknown"]),
            dict(visibility="readable_only"),
            dict(cohort_sha256="x" * 64),
        ):
            with self.assertRaises(ValueError):
                statistics.final_lock(dict(policy, **changes))
        plan["lineage"][0]["wave"] = "final"
        with self.assertRaisesRegex(ValueError, "split development source|gate closed"):
            final.development_identity(
                Inputs(development_gate=plan), dict(policy, development_sha256=core.digest(plan))
            )


class IntegratedComparisons(TestCase):
    def test_reader_job_uses_its_own_observations_and_durations(self):
        def cohort(i, role):
            return [dict(id=i, parent=i, group=i, role=role, views=[0], image_sha=i,
                         pixel_sha="rgb-" + i, original_sha="file-" + i, readable=True)]

        def key(i):
            return [dict(id=i, task=t, view=0, image_sha=i, answer="A") for t in core.TASKS]

        def reader(i, arm, answer, seconds):
            return dict(
                questions=[
                    dict(id=i, image_sha=i, task=t, arm=arm, prediction=answer, status="text")
                    for t in core.TASKS
                ],
                cost_events=[
                    dict(
                        chart=i,
                        image_sha=i,
                        stage="chart_ocr",
                        reader_arm=arm,
                        status="completed",
                        seconds=seconds,
                    )
                ],
            )

        data = Inputs(
            registry=cohort("a", "development"),
            scoring_key=key("a"),
            heldout_registry=cohort("b", "heldout_development"),
            heldout_scoring_key=key("b"),
            reader_incumbent=reader("a", "incumbent", "Z", 2),
            reader_signed=reader("a", "signed", "A", 2),
            reader_fixed=reader("a", "fixed", "A", 3),
            heldout_reader_incumbent=reader("b", "incumbent", "Z", 2),
            heldout_reader_signed=reader("b", "signed", "A", 2),
        )
        cfg = dict(arms=["incumbent", "signed"], alternative_arms=["fixed"])
        result = workflow.execute("p2", "compare", cfg, data, None, None)
        self.assertTrue(result["advance"])
        data.values["reader_fixed"]["cost_events"][0]["seconds"] = 1
        self.assertFalse(
            workflow.execute("p2", "compare", dict(cfg, cost=0, heldout_gains=[1]), data, None, None)[
                "advance"
            ]
        )

    def test_equal_budget_can_use_a_bundle_skipped_at_full_cap(self):
        from test_study_mechanisms import questions

        rows = questions(40)
        for q in rows:
            q.update(zero="x", final="x")
        ids = sorted(["0", "1", "2"], key=lambda i: core.digest([20261127, "paired", i]))
        for q in rows:
            if q["id"] in ids and q["task"] == "max":
                q["zero"] = "y"
            if q["id"] == ids[-1] and q["task"] == "min":
                q["final"] = ""
        plan = routing.decisions(rows)
        self.assertEqual(len(plan["extras"]["paired"]), 4)
        self.assertEqual(len(plan["extras"]["paired_equal"]), 3)
        self.assertEqual(len(plan["extras"]["single_equal"]), 3)

    def test_interrupted_cost_trial_uses_a_fresh_balanced_sequence(self):
        from itertools import count
        import os
        from study import timing

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "ocr"
            exe.write_bytes(b"fixture binary identity")
            lang = root / "eng.traineddata"
            lang.write_bytes(b"fixture language identity")
            run = core.Run(root / "run")
            clock = count().__next__
            engine = Mock(release_digest={"reader": "fixture"})
            engine.costs = statistics.Costs(clock)
            arms = {"baseline": dict(reader="incumbent", share_preprocessing=False, suppress_writes=False)}
            cfg = dict(
                arms=arms,
                seed=17,
                ocr_sha256=core.file_hash(exe),
                eng_sha256=core.file_hash(lang),
                reader_digest=core.digest(engine.release_digest),
                baseline="baseline",
            )
            qs = [dict(task=t, final="A", status="text") for t in core.TASKS]
            io = {"reader": lambda *a: engine, "image": Mock(return_value=None)}
            with (
                run.open({"fixture": "cost"}),
                patch.dict(os.environ, G3_OCR_EXECUTABLE=str(exe), TESSDATA_PREFIX=tmp),
            ):
                rows = [dict(id="i", role="development")]
                with (
                    patch("study.reading.read_image", side_effect=KeyboardInterrupt),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    timing.benchmark(rows, cfg, root, run, io, clock)
                with patch("study.reading.read_image", return_value=qs) as fake:
                    result = timing.benchmark(rows, cfg, root, run, io, clock)
                    again = timing.benchmark(rows, cfg, root, run, io, clock)
                self.assertEqual(fake.call_count, 6)
                self.assertEqual(result["unrecorded_partial_attempts"], "unknown")
                self.assertEqual(len(result["superseded_trials"]), 1)
                self.assertEqual(again["trial"], result["trial"])
                self.assertEqual(result["completed_charts"], {"baseline": 6})


class CalibrationAndAttribution(TestCase):
    def test_calibrate_only_after_all_matched_trials(self):
        from study import learning

        def trial(bound, correct):
            return dict(
                roles=["calibration"],
                evaluation=dict(
                    arm="E", model="2b", processor="p", seed=17, step=32, checkpoint="trial" + str(bound)
                ),
                structural_setting=[1.0, bound],
                questions=[
                    dict(id="i", view=0, task=t, image_sha="px", group="c", arm="structured")
                    for t in core.TASKS
                ],
                paired_counts=dict(structured=dict(complete=correct)),
                structured_slot_correct=correct * 4,
            )

        a, b = trial(0, 0), trial(0.25, 1)
        grid = dict(scales=[1.0], bounds=[0, 0.25], tuning_budget=2)
        data = Inputs(structure_grid=grid, trial_0=a, trial_1=b)
        self.assertEqual(workflow.execute("p4", "calibrate", {}, data, None, None)["bound"], 0.25)
        for invalid in ([a], [a, dict(b, roles=["heldout_development"])], [a, dict(b, questions=[])]):
            with self.assertRaises(ValueError):
                learning.select_structure_trials(invalid, grid)

    def test_diagnosis_keeps_failed_charts_and_deduplicates_questions(self):
        f = dict(id="i", table=[], status="no_four_boxes")
        regions = [dict(slot=i, text="a", length=v, bounds=[0, 0, 4, 4]) for i, v in enumerate([2, 4, 6, 8])]
        records = [dict(id="r", table=regions, task=t, image_sha="p") for t in core.TASKS]
        key = dict(text=["ba", "a", "a", "a"], image_sha="p")
        r = validation.diagnose_reader([f, *records], dict(i={}, r=key), "text")["diagnostic"]
        self.assertEqual(len(r), 2)
        self.assertEqual(r[0]["reason"], "bar_detection")
        self.assertEqual(r[1]["slots"][0]["earliest_evidence"], "unknown")
        self.assertEqual(r[1]["slots"][0]["transcription_error"], "missing_prefix")
        key["annotations"] = [dict(target=[[0, 0, 8, 4]], foreign=[])] * 4
        self.assertEqual(
            validation.diagnose_reader(records, dict(r=key), "text")["diagnostic"][0]["slots"][0][
                "earliest_evidence"
            ],
            "crop_truncation",
        )

    def test_conditional_arms_use_diagnostic_role_and_actual_mechanism(self):
        familiar = dict(
            roles=["development"],
            alphabet="permutation",
            geometry_roles=["familiar"],
            evaluation=dict(arm="native"),
            paired_counts=dict(
                slot_head=dict(evaluated_pairs=2, correspondence_errors=1),
                image_table=dict(registered=4, complete=4),
            ),
        )
        independent = dict(
            familiar,
            roles=["heldout_development"],
            geometry_roles=["heldout"],
            paired_counts=dict(image_table=dict(registered=2, complete=1)),
        )
        self.assertTrue(binding.conditional_arm("D", binding.condition_from_diagnostics("D", familiar)))
        self.assertTrue(
            binding.conditional_arm("E", binding.condition_from_diagnostics("E", familiar, independent))
        )
        with self.assertRaises(ValueError):
            binding.condition_from_diagnostics("E", familiar, dict(independent, roles=["final"]))

    def test_probe_value_requires_both_checkpoints_and_the_same_complete_fork(self):
        order = [str(i) for i in range(32)]
        source = {
            "targets": {
                i: dict(collection="collection", query_id=i, response_digest=core.digest(i)) for i in order
            }
        }
        source.update(collection_id="demo", dispositions=[], repeats=[])
        source["collection_digest"] = core.digest(source)

        def branch(name):
            use = name == "teacher"
            history = []
            for step, i in enumerate(order, 1):
                target = ["collection", i] if use else None
                history.append(
                    dict(
                        id=i,
                        family="train",
                        step=step,
                        target_id=target,
                        consumed_queries=[target] if use else [],
                        target_digest=core.digest(i),
                        disposition="reused" if use else None,
                    )
                )
            cfg = dict(
                allocation="full" if use else "none",
                target=name,
                relation=False,
                lr=0.1,
                smoothing=0.1,
                temperature=4,
                collection_digest=source["collection_digest"],
            )
            return dict(
                fork=dict(sha256="f"),
                fork_record=dict(mode="exact_fork", cursor=0),
                identity="matched",
                selected_checkpoint=dict(sha256=name),
                origin_cursor=0,
                order=order,
                seed=17,
                updates=32,
                loss=cfg,
                allocation=teacher.assign([dict(id=i) for i in order], cfg["allocation"], 17),
                history=history,
            )

        hard, changed = branch("hard"), branch("teacher")
        reg = [dict(id="I", views=[0, 1], group="independent", role="heldout_development")]
        qs = [
            dict(
                id="I",
                view=v,
                arm=a,
                task=t,
                status="completed",
                correct=a == "teacher",
                image_sha="view" + str(v),
                evaluation={"checkpoint": a},
            )
            for a in ("hard", "teacher")
            for v in (0, 1)
            for t in core.TASKS
        ]
        ret = [
            dict(
                id=str(i),
                task=t,
                image_sha="ret-" + str(i),
                hard=False,
                teacher=False,
                teacher_checkpoint="teacher",
                hard_checkpoint="hard",
            )
            for i in range(59)
            for t in core.TASKS
        ]

        def value():
            return validation.probe_value(hard, changed, reg, qs, ret, "synthetic", source)

        self.assertEqual(value()["paired_gain"], 1)
        obs = list(qs)
        retained = deepcopy(ret)
        refs = dict(
            teacher_handoff=source,
            registry=reg,
            observations=obs,
            retention=retained,
            hard_receipt=hard,
            teacher_receipt=changed,
        )
        for control in ("smooth", "remap"):
            refs[control + "_receipt"] = branch(control)
            obs.extend(
                dict(q, arm=control, evaluation={"checkpoint": control}) for q in qs if q["arm"] == "hard"
            )
            for r in retained:
                r.update({control: False, control + "_checkpoint": control})
        roster = core.digest(sorted((r["id"], r["task"], r["image_sha"]) for r in retained))
        boundaries = dict(retention_roster=lambda asset: roster)
        all_controls = workflow.execute(
            "p5", "value", dict(kind="synthetic"), Inputs(**refs), None, None, boundaries
        )
        self.assertEqual(set(all_controls["comparisons"]), {"hard", "smooth", "remap"})
        self.assertEqual(all_controls["comparisons"]["smooth"]["paired_gain"], 1)
        self.assertTrue(all_controls["advance"])
        for q in obs:
            if q["arm"] == "remap":
                q["correct"] = True
        tied = workflow.execute(
            "p5", "value", dict(kind="synthetic"), Inputs(**refs), None, None, boundaries
        )
        self.assertFalse(tied["advance"])
        self.assertIn("remap", tied["reasons"])
        base_refs = deepcopy(refs)
        incomplete = dict(refs)
        del incomplete["retention"]
        missing_retention = workflow.execute(
            "p5", "value", dict(kind="synthetic"), Inputs(**incomplete), None, None, boundaries
        )
        self.assertFalse(missing_retention["advance"])
        self.assertEqual(set(missing_retention["reasons"]), set(validation.CONTROLS))
        partial = dict(refs, retention=retained[:-1])
        short_roster = workflow.execute(
            "p5", "value", dict(kind="synthetic"), Inputs(**partial), None, None, boundaries
        )
        self.assertFalse(short_roster["advance"])
        self.assertEqual(set(short_roster["reasons"]), set(validation.CONTROLS))
        mismatched = deepcopy(refs)
        next(q for q in mismatched["observations"] if q["arm"] == "smooth")["image_sha"] = "substituted"
        wrong_view = workflow.execute(
            "p5", "value", dict(kind="synthetic"), Inputs(**mismatched), None, None, boundaries
        )
        self.assertFalse(wrong_view["advance"])
        self.assertIn("view pixels", str(wrong_view["reasons"]["smooth"]))
        thresholds = dict(hard=4, smooth=6, remap=5, teacher=5)
        ten = dict(base_refs, registry=[dict(reg[0], id=str(i)) for i in range(10)])
        ten["observations"] = [
            dict(q, id=str(i), image_sha=core.digest([i, q["view"]]), correct=i < thresholds[q["arm"]])
            for i in range(10)
            for q in base_refs["observations"]
        ]

        def decide(data):
            return workflow.execute(
                "p5", "value", dict(kind="synthetic"), Inputs(**data), None, None, boundaries
            )

        incomplete = dict(ten, observations=list(ten["observations"]))
        incomplete["observations"].pop(next(i for i, r in enumerate(incomplete["observations"]) if r["arm"] == "smooth"))
        self.assertEqual(set(decide(incomplete)["reasons"]), {"smooth"})
        counter = decide(ten)
        self.assertEqual(
            [counter["comparisons"][a]["paired_gain"] for a in validation.CONTROLS], [0.1, -0.1, 0]
        )
        self.assertEqual(set(counter["reasons"]), {"smooth", "remap"})
        for q in ten["observations"]:
            if q["arm"] != "teacher":
                q["correct"] = int(q["id"]) < 4
        passed = deepcopy(decide(ten))
        ten["retention"][0]["smooth"] = True
        harmed = decide(ten)
        self.assertEqual(harmed["reasons"], {"smooth": ["retention_regression"]})
        del ten["remap_receipt"]
        missing = decide(ten)
        self.assertIn("remap", missing["reasons"])
        forged = deepcopy(passed)
        forged["comparisons"]["remap"]["paired_gain"] = 0.99
        raw_source = {k: v for k, v in source.items() if k != "collection_digest"}

        def train(ev, device):
            cfg = dict(
                target="teacher",
                allocation="uniform",
                fork={"sha256": "f"},
                seed=17,
                arm="P5",
                hardware={},
                model={},
                collection="stub",
                collection_digest=source["collection_digest"],
            )
            parents = [dict(id=i, family="train") for i in order]
            with TemporaryDirectory() as tmp:
                run = core.Run(Path(tmp))
                return workflow.execute(
                    "p5",
                    "train",
                    cfg,
                    Inputs(parents=parents, probe_evidence=ev),
                    run,
                    Path(tmp),
                    dict(
                        boundaries,
                        legacy_teacher=lambda *a: raw_source,
                        device=device,
                        model=lambda *a: Mock(),
                        train=lambda *a: {},
                    ),
                )

        for ev in (counter, tied, harmed, forged, missing, missing_retention, short_roster, wrong_view):
            device = Mock(side_effect=AssertionError("premature device"))
            with self.assertRaises(ValueError):
                train(ev, device)
            device.assert_not_called()
        device = Mock(return_value={"uuid": "fixture", "name": "fake"})
        self.assertEqual(train(passed, device)["training"]["probe_value_sha256"], core.digest(passed))
        device.assert_called_once()
        registry, base_q, cand_q, base_r, cand_r, decoders, _ = binding_evidence(17)
        for q in base_r + cand_r:
            q["image_sha"] = "ret-" + q["id"]

        def allocation(mode, checkpoint):
            cfg = dict(changed["loss"], allocation=mode)
            parents = [dict(id=i, margin=int(i), label_margin=int(i)) for i in order]
            selected = teacher.assign(parents, mode, 17)
            included = {r["id"] for r in selected if r["selected"]}
            history = [
                r if r["id"] in included else dict(r, target_id=None, consumed_queries=[])
                for r in changed["history"]
            ]
            return dict(
                changed,
                loss=cfg,
                allocation=selected,
                history=history,
                probe_value_sha256=core.digest(passed),
                selected_checkpoint={"sha256": checkpoint},
            )

        alloc_inputs = dict(
            probe_evidence=passed,
            teacher_handoff=source,
            registry=registry,
            base_receipt=allocation("uniform", "B-17"),
            candidate_receipt=allocation("state", "C-17"),
            base_questions=base_q,
            candidate_questions=cand_q,
            base_retention=base_r,
            candidate_retention=cand_r,
            costs={"base": 1, "candidate": 1},
            nll={"base": 1, "candidate": 1},
        )

        def advance():
            return workflow.execute(
                "p5",
                "advance",
                dict(cost_ratio_cap=1, decoders=decoders),
                Inputs(**alloc_inputs),
                None,
                None,
                boundaries,
            )

        self.assertEqual(advance()["decision"], "advance")
        alloc_inputs["costs"]["candidate"] = 2
        self.assertEqual(advance()["decision"], "hold")
        alloc_inputs["candidate_receipt"]["probe_value_sha256"] = "substitute"
        with self.assertRaisesRegex(ValueError, "different probe evidence"):
            advance()
        qs[0]["evaluation"]["checkpoint"] = "different"
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            value()
        qs[0]["evaluation"]["checkpoint"] = "hard"
        hard["fork_record"]["mode"] = changed["fork_record"]["mode"] = "restart_from_initial"
        with self.assertRaisesRegex(ValueError, "fork"):
            value()

    def test_runtime_receipt_validates_without_importing_gpu(self):
        import gpu_check

        gpu_check.validate(gpu_check.EXPECTED, "12.8", (3, 10, 12), True)
        for args in (({}, "12.8", (3, 10, 12), True), (gpu_check.EXPECTED, "12.8", (3, 10, 12), False)):
            with self.assertRaises(ValueError):
                gpu_check.validate(*args)

    def test_empty_normalized_text_cannot_score_or_count_as_answered(self):
        r = [dict(id="i", views=[0])]
        truth = [dict(id="i", task=t, view=0, image_sha="p", answer="-") for t in core.TASKS]
        pred = [
            dict(id="i", task=t, arm="a", status="completed", image_sha="p", prediction=x)
            for t, x in zip(core.TASKS, ["", "!"])
        ]
        scored = validation.score_questions(r, pred, truth, ["a"])
        self.assertEqual(scored[0]["status"], "unanswered")
        self.assertFalse(any(q["correct"] for q in scored))

    def test_mixed_panel_selects_registered_role_before_inference(self):
        keys = [
            dict(id=i, role=role, views=[{"view": 0}])
            for i, role in (("a", "training"), ("b", "development"))
        ]
        blind = [dict(id=q["id"], view=0) for q in keys]
        self.assertEqual(panels.for_role(blind, keys, "development"), ([blind[1]], [keys[1]]))
        for bad in ([dict(keys[0], role="final"), keys[1]], keys[:-1]):
            with self.assertRaises(ValueError):
                panels.for_role(blind, bad, "development")

    def test_training_roster_counts_letter_and_slot_exposure(self):
        from study import rosters

        parents = []
        for i in range(64):
            s = i % 4
            views = [
                dict(
                    view=v,
                    image_sha=f"p{i}v{v}",
                    slots=[s, (s + 1) % 4],
                    mapping=[(j + i // 4 + v) % 4 for j in range(4)],
                )
                for v in range(2)
            ]
            parents.append(
                dict(id=str(i), parent=str(i), family=str(s), role="training", kind="relabel", views=views)
            )
        chosen = rosters.select(parents, 17)
        self.assertEqual(chosen, rosters.select(parents[::-1], 17))
        self.assertEqual(len(chosen["parents"]), 32)
        self.assertEqual(set(chosen["exposures"].values()), {16})
        self.assertEqual(
            set(chosen["unused"]) | {p["id"] for p in chosen["parents"]}, {p["id"] for p in parents}
        )

    def test_default_e7_training_roles_balance_metadata_without_rendering(self):
        from study import rosters

        roles = templates.recipe("p4", "panel", "/absent")["config"]["family_roles"]
        rows = []
        for c in binding.panel_cases("development", 20261127):
            labels = list(c["mapping"])
            alt = [[1, 0, 3, 2][i] for i in labels]
            if labels > alt:
                continue
            i = c["id"]
            family = str(c["family"])
            rows.append(
                dict(
                    id=i,
                    parent=i,
                    family=family,
                    role=roles[family],
                    kind="relabel",
                    views=[
                        dict(mapping=v, slots=c["slots"], image_sha=f"{i}-{n}")
                        for n, v in enumerate((labels, alt))
                    ],
                )
            )
        result = rosters.select(rows, 20261127)
        self.assertEqual((len(rows), len(result["parents"])), (576, 32))
        self.assertTrue(result["exactly_balanced"], result["exposures"])

    def test_legacy_entry_resolves_assets_with_an_argv_only_interpreter(self):
        import subprocess

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            recorder = root / "record-arguments"
            recorder.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            recorder.chmod(0o700)
            asset = root / "absent-assets"
            env = dict(
                PATH="/usr/bin:/bin",
                HOME=tmp,
                G3_ASSET_ROOT=str(asset),
                G3_GPU_PYTHON=str(recorder),
                G3_CPU_PYTHON=str(recorder),
            )
            for action, option, expected in (
                ("baseline", "--work", asset / "work"),
                ("gpu-smoke", "--weights", asset / "work/models/student"),
            ):
                argv = subprocess.check_output(
                    [str(core.ROOT / "g3"), action], env=env, text=True
                ).splitlines()
                self.assertEqual(argv[argv.index(option) + 1], str(expected))
                self.assertFalse(asset.exists())
