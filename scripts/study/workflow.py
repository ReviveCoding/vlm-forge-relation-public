"""Study operations. Inputs are read by name and role at the individual stage boundary."""

from pathlib import Path
import subprocess
from . import publisher, reading, routing, binding, teacher, statistics as stats
from .core import settings, TASKS, digest, require, unique, pin, file_hash
from . import adapters, learning, panels, reconcile, render, validation, rosters, retention

ACTIONS = {
    "p0": ("inventory", "handoff"),
    "p1": ("reconcile", "enroll", "render", "manifest", "queue", "adjudicate", "score"),
    "p2": ("calibrate", "read", "diagnose", "compare"),
    "p3": ("plan", "infer", "oracle"),
    "p4": (
        "panel",
        "roster",
        "calibrate",
        "temperature",
        "diagnose",
        "retention",
        "initialize",
        "train",
        "evidence",
        "advance",
    ),
    "p5": ("roster", "collect", "probe", "value", "allocate", "train", "advance"),
    "p6": ("score", "analyze", "plan", "lock", "confirm", "cost", "synthetic-lock", "synthetic-confirm"),
}
BOUNDARIES = {
    "image": adapters.image_file,
    "reader": adapters.Reader,
    "device": adapters.measured_admission,
    "model": adapters.Qwen,
    "source": adapters.collect_source,
    "render": render.render_asset,
    "collect_teacher": adapters.collect_teacher,
    "legacy_teacher": teacher.legacy_handoff,
    "panel": panels.prepare,
    "train": learning.train,
    "evaluate": panels.evaluate,
    "sealed_predict": panels.sealed_predictions,
    "retention_roster": retention.roster_digest,
}


class Inputs:
    def __init__(self, job):
        self.refs = job.get("inputs", {})
        self.used = {}

    def verify_consumed(self, used):
        for name, sha in used.items():
            ref = self.refs[name]
            require(ref["sha256"] == sha, "consumed input reference differs")
            # A completed final receipt can be inspected without reopening either sealed input.
            if ref["role"] not in ("final", "final_score"):
                require(file_hash(Path(ref["path"])) == sha, "consumed input changed: " + name)

    def __call__(self, name, *roles):
        spec = self.refs[name]
        require(spec["role"] in roles, "input role mismatch: " + name)
        path = Path(spec["path"])
        import hashlib, json

        if path.suffix == ".jsonl":
            from io import TextIOWrapper
            from tempfile import SpooledTemporaryFile

            with SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as snapshot:
                sha = hashlib.sha256()
                with path.open("rb") as source:
                    while chunk := source.read(256 * 1024):
                        sha.update(chunk)
                        snapshot.write(chunk)
                require(sha.hexdigest() == spec["sha256"], "input digest mismatch: " + name)
                self.used[name] = spec["sha256"]
                snapshot.seek(0)
                # Match bytes.splitlines for LF, CRLF and CR while passing unchanged
                # record bytes to json.loads for its per-record encoding detection.
                with TextIOWrapper(snapshot, encoding="latin-1", newline=None) as records:
                    result = [json.loads(line.removesuffix("\n").encode("latin-1")) for line in records]
        else:
            payload = path.read_bytes()
            require(hashlib.sha256(payload).hexdigest() == spec["sha256"], "input digest mismatch: " + name)
            self.used[name] = spec["sha256"]
            result = json.loads(payload)
        for part in spec.get("key", []):
            result = result[part]
        return result


def inventory(data):
    from release_accounting import training_donors

    rows = data["parents"]
    roles = data["roles"]
    donors = {r["id"]: r for _, r in training_donors(rows, roles)}
    slots = unique(data["slots"], lambda r: (r["slot"], r["value"]))
    require(
        set(slots) == {(i, v) for i in range(4) for v in range(2, 25)}
        and all(
            r["source"] in donors
            and roles[r["source"]] == r["role"]
            and r["slot"] in range(4)
            and donors[r["source"]]["values"][r["slot"]] == r["value"]
            for r in slots.values()
        ),
        "invalid 92-slot atlas lineage",
    )
    by_parent = {}
    by_sha = {}
    tasks = set()
    siblings = {}
    for q in data["questions"]:
        require(
            by_parent.setdefault(q["parent"], q["split"]) == q["split"]
            and by_sha.setdefault(q["sha"], q["split"]) == q["split"],
            "parent/image crosses split",
        )
        require(
            siblings.setdefault(q["id"], (q["parent"], q["split"], q["sha"]))
            == (q["parent"], q["split"], q["sha"]),
            "question pair changes parent/split/pixels",
        )
        require(q["called"] == (not q["ocr"].strip()), "blank routing mismatch")
        tasks.add((q["id"], q["task"]))
    require(
        len(tasks) == len(data["questions"]) == 2 * len({k for k, _ in tasks})
        and all(t in TASKS for _, t in tasks),
        "invalid question siblings",
    )
    return dict(atlas_slots=len(slots), questions=len(tasks), parents=len(rows), train_sources=sorted(donors))


def compare(data):
    registered = data["registry"]
    arms = data["arms"]
    observations = data["observations"]
    result = stats.paired(
        registered,
        observations,
        arms,
        data.get("kind", "real"),
        data.get("seed", 20261127),
        data.get("draws", 2000),
    )
    subsets = {}
    for field in (
        "orientation",
        "wave",
        "modality",
        "platform",
        "group",
        "string_role",
        "geometry_role",
        "gap",
        "font_style",
        "max_position",
        "min_position",
    ):
        for val in {r[field] for r in registered if field in r}:
            selected = [r for r in registered if r.get(field) == val]
            ids = {r["id"] for r in selected}
            subsets[f"{field}/{val}"] = stats.paired(
                selected,
                [r for r in observations if r["id"] in ids],
                arms,
                data.get("kind", "real"),
                data.get("seed", 20261127),
                data.get("draws", 2000),
            )
    subset = [r for r in registered if r["group"] != "Go Developer Survey"]
    ids = {r["id"] for r in subset}
    subsets["without_Go"] = stats.paired(
        subset,
        [r for r in observations if r["id"] in ids],
        arms,
        data.get("kind", "real"),
        data.get("seed", 20261127),
        data.get("draws", 2000),
    )
    return dict(overall=result, subsets=subsets)


def question_rows(
    cohort,
    engine,
    arm,
    cfg,
    run,
    io,
    allowed_roles=("development", "prospective", "calibration", "heldout_development"),
):
    out = []
    for r in cohort:
        require(
            set(r)
            <= {
                "id",
                "parent",
                "series",
                "wave",
                "role",
                "image",
                "image_sha",
                "orientation",
                "action_stratum",
                "availability",
                "semantic_id",
                "pixel_sha",
                "original_sha",
                "initial_image_sha",
                "initial_pixel_sha",
                "siblings",
                "family_ids",
                "condition",
            }
            and r["role"] in allowed_roles,
            "non-blind or unregistered image",
        )

        def one():
            try:
                with engine.costs.stage("image_decode"):
                    image = io["image"](r)
                with engine.costs.stage(
                    "chart_ocr", chart=r["id"], image_sha=r["image_sha"], reader_arm=arm
                ) as timed:
                    observed = reading.read_image(
                        image,
                        engine,
                        arm,
                        cfg.get("padding", 0.25),
                        cfg.get("share_preprocessing", False),
                        cfg.get("fitted"),
                    )
                for q in observed:
                    q["chart_ocr_seconds_shared"] = timed["seconds"]
                    q["timing_group"] = r["id"]
                return observed
            except (ValueError, OSError, RuntimeError) as exc:
                if (
                    isinstance(exc, adapters.ImageIdentityError)
                    and arm == "fitted"
                    and not cfg.get("diagnostic_only")
                ):
                    raise
                return [
                    dict(
                        task=t,
                        slot=-1,
                        orientation=None,
                        bounds=None,
                        zero="",
                        final="",
                        table=[],
                        status="chart_failure",
                        error=type(exc).__name__,
                    )
                    for t in TASKS
                ]

        if r.get("availability") == "unavailable":
            require(r.get("image") is None, "inconsistent unavailable render")
            rows = [
                dict(task=t, slot=-1, bounds=None, zero="", final="", table=[], status="unavailable")
                for t in TASKS
            ]
        else:

            def measured():
                before = len(engine.costs.events)
                observed = one()
                return dict(rows=observed, events=engine.costs.events[before:])

            before = len(engine.costs.events)
            entry = run.case(
                [
                    "image",
                    r["id"],
                    r["image_sha"],
                    arm,
                    cfg.get("padding", 0.25),
                    cfg.get("share_preprocessing", False),
                    digest(cfg.get("fitted")),
                ],
                measured,
            )
            engine.costs.events[before:] = entry["events"]
            rows = entry["rows"]
        for q in rows:
            out.append(
                dict(r)
                | q
                | dict(
                    orientation=r.get("orientation") or q.get("orientation"),
                    reader_orientation=q.get("orientation"),
                    arm=arm,
                    prediction=q["final"],
                    route_reason="reader_failed"
                    if q["status"] in ("ocr_failure", "chart_failure")
                    else "blank"
                    if not q["final"].strip()
                    else "keep",
                )
            )
    return out


def execute(package, action, cfg, inputs, run, asset, io=None):
    io = BOUNDARIES if io is None else io
    get = inputs
    if package in ("p1", "p3"):
        require(
            cfg.get("seed", settings()["seed"]) == settings()["seed"], "registered publisher seed differs"
        )

    def dev(name):
        return get(name, "development", "calibration")

    def training(name):
        return get(name, "training")

    def model(spec=None):
        spec = cfg if spec is None else spec
        hw = io["device"](spec["hardware"])
        from release_accounting import Journal

        Journal(run.path / "hardware.jsonl").write("admitted", **hw)
        backend = io["model"](adapters.student_spec(asset, spec["model"]))
        backend.costs.journal = Journal(run.path / "physical_stages.jsonl")
        return backend

    def handoff():
        return io["legacy_teacher"](asset / "work/reference", Path(cfg["collection"]))

    if package == "p0":
        if action == "handoff":
            collection = handoff()
            return dict(collection, collection_digest=digest(collection))
        data = dev("inventory") if "inventory" in inputs.refs else rosters.release_inventory(asset)
        return dict(inventory(data), reference_checksums=data.get("checksums"), lineage=data["slots"])
    if package == "p1":
        if action == "reconcile":
            import os

            engine = io["reader"](asset, os.environ.get("G3_OCR_EXECUTABLE", "tesseract"))
            return reconcile.history(cfg["historical_directory"], engine)
        if action == "enroll":
            previous = (
                dev("ledger") if "ledger" in inputs.refs else reconcile.exposed(cfg["historical_directory"])
            )
            previous = publisher.continue_ledger(run.path, previous, cfg.get("campaign", "publisher-100-v1"))
            require(
                sum(r["status"] == "admitted" and r["wave"] == "exposed" for r in previous)
                == settings()["publisher"]["exposed"]
                and all(
                    r["wave"] in ("exposed", "prospective") for r in previous if r["status"] == "admitted"
                )
                and sum(r["status"] == "admitted" for r in previous)
                >= max(43, cfg.get("previous_admitted", 43)),
                "missing prior enrollment",
            )
            excluded = get("historical_aliases", "intake") if "historical_aliases" in inputs.refs else []
            return publisher.enroll(
                get("candidates", "intake"), previous, cfg["reserved_series"], historical_aliases=excluded
            )
        if action == "render":
            rows = get("assets", "intake")
            directory = run.path / "images"
            directory.mkdir(exist_ok=True)

            def raster(r):
                spec = dict(r)
                if spec.get("url"):
                    spec[spec["format"]] = io["source"](spec, directory)
                suffix = ".png"
                if spec.get("raster") and (
                    Path(spec["raster"]).suffix.lower() in (".jpg", ".jpeg")
                    or str(spec.get("modality", "")).lstrip(".").lower() in ("jpg", "jpeg", "image/jpeg")
                ):
                    suffix = ".jpg"
                dest = directory / (digest([r["id"], r["condition"]]) + suffix)
                return io["render"](spec, dest)

            out = []
            for r in rows:
                try:
                    out.append(
                        dict(
                            id=r["id"],
                            condition=r["condition"],
                            status="rendered",
                            **run.case(["raster", r["id"], r["condition"]], lambda: raster(r)),
                        )
                    )
                except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
                    out.append(
                        dict(id=r["id"], condition=r["condition"], status="unavailable", reason=str(exc))
                    )
            return dict(renders=out)
        if action == "manifest":
            ledger = dev("ledger")
            renders = dev("renders")
            if cfg.get("historical_directory") and any(r["wave"] == "exposed" for r in ledger):
                archive = unique(
                    reconcile.exposed(cfg["historical_directory"], cfg["historical_font_manifest_sha256"]),
                    lambda r: r["id"],
                )
                enriched = []
                for r in ledger:
                    if r["wave"] == "exposed" and r["status"] == "admitted":
                        prior = archive.get(r["id"])
                        require(
                            prior
                            and all(
                                prior[k] == r[k]
                                for k in ("original_sha", "image_sha", "parent", "pixel_sha")
                            ),
                            "historical intake differs",
                        )
                        r = dict(prior, **r)
                    enriched.append(r)
                ledger = enriched
            return publisher.inference_manifest(ledger, renders, cfg["condition"])
        if action == "queue":
            return publisher.annotation_queue(dev("review_candidates"))
        if action == "adjudicate":
            return dict(
                adjudicated=publisher.adjudicate(
                    get("queue", "blind"), get("readers", "blind"), get("decisions", "blind")
                )
            )
        annotations = get("adjudicated", "blind")
        publisher.closed_reviews(get("queue", "blind"), annotations)
        return publisher.visible_scores(
            annotations,
            get("predictions", "predictions"),
            get("scoring_key", "score"),
            dev("registry") if "registry" in inputs.refs else None,
        )
    if package == "p2":
        if action == "calibrate":
            return reading.calibration(
                training("regions_train"),
                get("regions_calibration", "calibration"),
                inputs={
                    role: {k: inputs.refs[name].get(k, []) for k in ("sha256", "key")}
                    for role, name in (
                        ("training", "regions_train"),
                        ("calibration", "regions_calibration"),
                    )
                },
            )
        if action == "read":
            import os

            cohort = get("images", "blind")
            correction = None
            if cfg["arm"] == "fitted":
                require("correction" in inputs.refs, "missing fitted calibration receipt")
                correction = get("correction", "calibration")
                if not cfg.get("diagnostic_only"):
                    reading.verify_correction(correction, cohort)
                cfg = dict(cfg, fitted=correction)
            exe = Path(os.environ.get("G3_OCR_EXECUTABLE", asset / "runtime/ocr/bin/tesseract"))
            require(
                file_hash(exe) == cfg["ocr_sha256"]
                and file_hash(Path(os.environ["TESSDATA_PREFIX"]) / "eng.traineddata") == cfg["eng_sha256"],
                "OCR installation mismatch",
            )
            engine = io["reader"](asset, exe)
            from release_accounting import Journal

            engine.costs.journal = Journal(run.path / "physical_stages.jsonl")
            require(digest(engine.release_digest) == cfg["reader_digest"], "released reader source differs")
            out = question_rows(cohort, engine, cfg["arm"], cfg, run, io)
            reader_spec = {k: cfg.get(k) for k in ("arm", "reader_digest", "ocr_sha256", "eng_sha256")}
            reader_spec.update(
                padding=cfg.get("padding", 0.25), share_preprocessing=cfg.get("share_preprocessing", False)
            )
            reader_spec["implementation"] = routing.code_identity()
            if correction is not None:
                reader_spec["correction_sha256"] = correction.get("receipt_sha256")
            for q in out:
                q["reader_spec"] = reader_spec
                if correction is not None:
                    q.update(
                        correction_sha256=correction.get("receipt_sha256"),
                        diagnostic_only=bool(cfg.get("diagnostic_only")),
                    )
            return dict(questions=out, cost_events=engine.costs.events, correction=correction)
        if action == "diagnose":
            rows = dev("tables")
            columns = dev("verified_columns")
            return validation.diagnose_reader(rows, columns, cfg["column"])
        alternatives = cfg.get("alternative_arms", [])
        if "comparison" in inputs.refs:
            data = dev("comparison")
            require(data["arms"] == cfg.get("arms", data["arms"]), "different preaggregated reader policies")
            cost = {
                a: dev("cost_" + a) for a in [*data["arms"], *alternatives] if "cost_" + a in inputs.refs
            }
            held = dev("heldout_comparison") if "heldout_comparison" in inputs.refs else None
        else:

            def assemble(prefix, others):
                arms = cfg["arms"]
                registry = dev(prefix + "registry")
                key = get(prefix + "scoring_key", "score")
                observations, costs = [], {}
                correction = None
                for a in [*arms, *others]:
                    receipt = dev(prefix + "reader_" + a)
                    qs = receipt["questions"]
                    require(all(r["arm"] == a for r in qs), "reader receipt arm mismatch")
                    if a == "fitted":
                        correction = receipt.get("correction")
                    observations.extend(validation.score_questions(registry, qs, key, [a]))
                    costs[a] = receipt["cost_events"]
                return dict(
                    registry=registry, arms=arms, observations=observations, correction=correction
                ), costs

            data, cost = assemble("", alternatives)
            held = assemble("heldout_", [])[0] if "heldout_registry" in inputs.refs else None
        evidence = validation.reader_comparison(data, held, cost, alternatives)
        return dict(
            compare(dict(data, observations=[r for r in data["observations"] if r["arm"] in data["arms"]])),
            **evidence,
        )
    if package == "p3":
        rows = get("questions", "blind", "predictions")
        require(
            not any(set(r) & {"gold", "correct", "expected", "answers"} for r in rows),
            "answers in routing inventory",
        )
        alternate_reader = None
        crop_rule = cfg.get("horizontal_crop", "same_bounds")
        if "horizontal_observations" in inputs.refs:
            alternate = get("horizontal_observations", "predictions")
            alternate_reader = routing.reader_identity(alternate)
            rows = routing.horizontal_reread(rows, alternate, crop_rule)
        else:
            rows = [dict(r, horizontal_signal=False) for r in rows]
        plan = routing.registered_plan(dev("registry"), rows)
        if action == "oracle":
            truth = dev("oracle_outcomes")
            estimates = {i: {a: float(v) for a, v in ys.items()} for i, ys in truth.items()}
            return dict(
                diagnostic_only=True,
                allocation=routing.allocate(
                    [dict(r, action_stratum=r["id"]) for r in rows], plan, estimates
                ),
            )
        estimates = {}
        if "action_observations" in inputs.refs:
            observations = dev("action_observations")
            strata = routing.action_strata(rows)
            require(
                all(strata.get(r["id"]) == r["stratum"] for r in observations),
                "unregistered action observation stratum",
            )
            estimates = routing.fit_actions(observations)
        fitted = routing.apply_actions(rows, plan, estimates)
        conditions = {r.get("condition") for r in rows}
        plan["policy"] = dict(
            version=1,
            reader=routing.reader_identity(rows),
            horizontal_reader=alternate_reader,
            horizontal_crop=crop_rule,
            signal="same_slot_normalized_disagreement",
            estimates=estimates,
            stratum="orientation/max_state/min_state",
            fallback="fixed_deskew",
            implementation=routing.code_identity(),
            condition=conditions.pop() if len(conditions) == 1 else None,
            seed=settings()["seed"],
            cap=settings()["routing"]["cap_fraction"],
            contexts=cfg.get("contexts"),
            inputs={
                k: {f: v.get(f, []) for f in ("sha256", "key")}
                for k, v in inputs.refs.items()
                if k in ("registry", "questions", "horizontal_observations", "action_observations")
            },
        )
        if action == "plan":
            return dict(plan=plan, fitted=fitted)
        require(all(v for k, v in plan["gate"].items() if k != "device"), "2B admission gate closed")
        demands = dict(plan["demand"], actions=fitted["questions"])
        contexts = routing.contexts_for(demands, cfg["contexts"], cfg["model"])
        pin(run.path / "routing-freeze.json", dict(plan=plan, allocation=fitted, contexts=contexts))
        backend = model()
        results = routing.infer_union(
            rows,
            demands,
            contexts,
            backend.predict,
            run,
            predict_batch=backend.predict_answers,
        )
        result_rows = results["questions"]
        source = routing.inventory(rows)
        non_companion_keys = set(plan["flags"]) | set(plan["mandatory"])
        for q in result_rows:
            raw = source[q["id"], q["task"]]
            q.update(
                {
                    k: raw.get(k)
                    for k in (
                        "image_sha",
                        "series",
                        "orientation",
                        "wave",
                        "zero",
                        "final",
                        "slot",
                        "bounds",
                    )
                }
            )
            q["companion"] = (
                q["arm"] in ("paired", "paired_equal", "random_paired")
                and q["called"]
                and (q["id"], q["task"]) not in non_companion_keys
            )
            q["reader_status"] = raw["status"]
            q["route_reason"] = (
                "reader_failed"
                if raw["status"] in ("ocr_failure", "chart_failure")
                else "mandatory_blank"
                if not raw["final"].strip()
                else q["arm"]
                if q["called"]
                else "keep"
            )
        return dict(results, plan=plan, cost_events=backend.costs.events)
    if package == "p4":
        if action == "roster":
            return rosters.select(
                training("panel_keys"),
                cfg.get("selection_seed", 20261127),
                cfg.get("selection_policy", "balanced"),
            )
        if action == "panel":
            return io["panel"](
                cfg["panel"], cfg["family_roles"], cfg["seed"], run, cfg["intervention"], cfg.get("bank")
            )
        if action == "retention":
            return retention.evaluate(model(), retention.inventory(asset), cfg)
        if action == "temperature":
            return stats.temperature_fit(get("logits", "calibration"), cfg["temperatures"])
        if action == "calibrate":
            if "structure_grid" in inputs.refs:
                grid = get("structure_grid", "calibration")
                trials = [get("trial_" + str(i), "calibration") for i in range(grid["tuning_budget"])]
                return learning.select_structure_trials(trials, grid)
            return learning.tune_structure(
                get("labels", "calibration"), cfg["scales"], cfg["bounds"], cfg["tuning_budget"]
            )
        if action == "evidence":
            result = validation.binding_gain(
                dev("registry"),
                dev("base_questions"),
                dev("candidate_questions"),
                dev("base_retention"),
                dev("candidate_retention"),
                cfg["decoders"],
                cfg["seed"],
            )
            require(
                retention.matches_roster(result["retention"], io["retention_roster"](asset)),
                "P4 evidence differs from the registered retention roster",
            )
            return result
        if action == "advance":
            seeds = dev("seeds") if "seeds" in inputs.refs else {k: dev("seed" + k) for k in ("17", "37")}
            if not binding.promote(seeds):
                return dict(advance=False)
            registered = io["retention_roster"](asset)
            for result in seeds.values():
                rows = result.get("retention")
                if not retention.matches_roster(rows, registered):
                    return dict(advance=False, reason="retention_roster_unverified")
                if not all(type(row.get(key)) is bool for row in rows for key in ("base", "candidate")):
                    return dict(advance=False, reason="retention_outcomes_unverified")
                gain = sum(int(row["candidate"]) - int(row["base"]) for row in rows)
                if gain != result["retention_gain"]:
                    return dict(advance=False, reason="retention_gain_differs")
            return dict(advance=True)
        if action == "diagnose":
            blind = get("images", "blind")
            key = get("scoring_key", "score")
            if "evaluation_role" in cfg:
                blind, key = panels.for_role(blind, key, cfg["evaluation_role"])
            if "temperature_receipt" in inputs.refs:
                cfg = dict(cfg, temperature_receipt=get("temperature_receipt", "calibration"))
            return io["evaluate"](model(), blind, key, cfg, run)
        rows = training("parents")
        learning.partitions(rows)
        require(cfg["arm"] in binding.ARMS and not cfg.get("collection"), "invalid teacher-free arm")
        if action == "train" and cfg["arm"] in ("D", "E", "zero_residual", "zero_structure"):
            require(
                binding.conditional_arm(
                    cfg["arm"],
                    binding.condition_from_diagnostics(
                        cfg["arm"],
                        dev("familiar_diagnostic"),
                        None if cfg["arm"] == "D" else dev("heldout_diagnostic"),
                        cfg.get("correspondence_decoder", "slot_head"),
                    ),
                ),
                "conditional binding arm gate closed",
            )
        if cfg["arm"] in ("E", "zero_residual", "zero_structure", "structure"):
            if "structure_grid" in inputs.refs:
                grid = get("structure_grid", "calibration")
                require(
                    (cfg["scale"], cfg["bound"])
                    in learning.structure_grid(grid["scales"], grid["bounds"], grid["tuning_budget"]),
                    "unregistered structural trial",
                )
            else:
                calibration = get("structure_calibration", "calibration")
                require(
                    not set(calibration["families"]) & {r["family"] for r in rows},
                    "calibration intersects training",
                )
                cfg = dict(cfg, bound=calibration["bound"], scale=calibration["scale"])
        return dict(
            training=io["train"](model(), rows, dict(cfg, initialize_only=action == "initialize"), run)
        )
    if package == "p5":
        if action == "roster":
            return rosters.historical(asset)
        if action == "collect":
            hw = io["device"](cfg["hardware"])
            pin(run.path / "teacher-device.json", dict(uuid=hw["uuid"], name=hw["name"]))
            return io["collect_teacher"](
                asset, run.path / "collection", Path(cfg["model_path"]), Path(cfg["model_manifest"])
            )
        if action == "value":
            controls = validation.CONTROLS
            branches = (*controls, "teacher")
            combined = "observations" in inputs.refs
            missing = {
                a: [
                    a + tail
                    for tail in (("_receipt",) if combined else ("_receipt", "_questions", "_retention"))
                    if a + tail not in inputs.refs
                ]
                for a in branches
            }
            shared = ["registry", "teacher_handoff"]
            if combined:
                shared.append("retention")
            for a in controls:
                missing[a].extend(name for name in shared if name not in inputs.refs)
            if any(missing.values()):
                return dict(
                    policy=validation.PROBE_POLICY,
                    advance=False,
                    reasons={a: items for a, items in missing.items() if items},
                )
            receipts = {a: dev(a + "_receipt") for a in branches}
            registry = dev("registry")
            collection = training("teacher_handoff")
            if "observations" in inputs.refs:
                observed, retained = dev("observations"), dev("retention")
            else:
                observed, ret = [], {}
                for a in branches:
                    observed.extend(
                        dict(r, arm=a) for r in dev(a + "_questions") if r["arm"] == cfg["decoder"]
                    )
                    ret[a] = unique(dev(a + "_retention"), lambda r: (r["id"], r["task"]))
                    require(
                        all(
                            type(q["correct"]) is bool and (not q["correct"] or q["status"] == "completed")
                            for q in ret[a].values()
                        ),
                        "invalid retention outcomes: " + a,
                    )
                mismatched = {
                    a: ["mismatched retention pairs"]
                    for a in controls
                    if ret[a].keys() != ret["teacher"].keys()
                    or any(ret[a][k]["image_sha"] != ret["teacher"][k]["image_sha"] for k in ret[a])
                }
                if mismatched:
                    return dict(policy=validation.PROBE_POLICY, advance=False, reasons=mismatched)
                retained = [
                    dict(
                        id=k[0],
                        task=k[1],
                        image_sha=ret["teacher"][k]["image_sha"],
                        **{a: ret[a][k]["correct"] for a in ret},
                        **{a + "_checkpoint": ret[a][k]["evaluation"]["checkpoint"] for a in ret},
                    )
                    for k in ret["teacher"]
                ]
            return validation.teacher_value(
                dict(
                    receipts=receipts,
                    registry=registry,
                    observations=observed,
                    retention=retained,
                    kind=cfg["kind"],
                ),
                collection,
                io["retention_roster"](asset),
            )
        if action == "advance":
            a, b = dev("base_receipt"), dev("candidate_receipt")
            require(
                a["seed"] == b["seed"]
                and a["identity"] == b["identity"]
                and a["fork_record"] == b["fork_record"],
                "unmatched allocation runs",
            )
            require(
                a["fork_record"]["mode"] == "exact_fork"
                and a["order"] == b["order"]
                and a["loss"]["allocation"] in ("state", "uniform", "utility")
                and b["loss"]["allocation"] in ("state", "uniform", "utility")
                and (a["loss"]["allocation"], a["loss"]["relation"])
                != (b["loss"]["allocation"], b["loss"]["relation"]),
                "unmatched or identical allocation comparison",
            )
            collection = training("teacher_handoff")
            ev = dev("probe_evidence")
            registered_retention = io["retention_roster"](asset)
            validation.verify_teacher_value(
                ev, collection, registered_retention, a["fork"]["sha256"], a["seed"]
            )
            require(
                a["fork"] == b["fork"] and all(r.get("probe_value_sha256") == digest(ev) for r in (a, b)),
                "allocation branches used different probe evidence",
            )
            base_usage = validation.verify_training_evidence(a, collection)
            candidate_usage = validation.verify_training_evidence(b, collection)
            base_retention, candidate_retention = dev("base_retention"), dev("candidate_retention")
            require(
                all(
                    digest(sorted((r["id"], r["task"], r["image_sha"]) for r in rows))
                    == registered_retention
                    for rows in (base_retention, candidate_retention)
                ),
                "allocation retention roster differs",
            )
            gain = validation.binding_gain(
                dev("registry"),
                dev("base_questions"),
                dev("candidate_questions"),
                base_retention,
                candidate_retention,
                cfg["decoders"],
                a["seed"],
            )
            require(
                all(
                    gain["evaluations"][k]["checkpoint"] == r["selected_checkpoint"]["sha256"]
                    for k, r in (("base", a), ("candidate", b))
                ),
                "training and scoring checkpoints differ",
            )
            costs = dev("costs")
            nll = dev("nll")
            require(
                costs["base"] > 0 and costs["candidate"] > 0 and cfg["cost_ratio_cap"] > 0,
                "missing paired costs",
            )
            decision = teacher.advance(
                gain["heldout_paired_gain"],
                gain["retention_gain"],
                base_usage["unique_targets"] == candidate_usage["unique_targets"] == 8,
                costs["candidate"] / costs["base"] <= cfg["cost_ratio_cap"],
                nll["base"] - nll["candidate"],
            )
            return dict(
                decision=decision,
                gain=gain,
                base_usage=base_usage,
                candidate_usage=candidate_usage,
                costs=costs,
            )
        if action == "allocate":
            rows = training("parents")
            order = learning.matched_order(rows, cfg["seed"])
            return dict(allocation=teacher.assign(order, cfg["allocation"], cfg["seed"]))
        rows = training("parents")
        require(cfg["target"] in ("hard", "smooth", "remap", "teacher"), "unregistered training target")
        if action == "probe":
            require(
                not cfg.get("factorial")
                and cfg["allocation"] == ("full" if cfg["target"] == "teacher" else "none"),
                "probe requires a full teacher intervention or a teacher-free control",
            )
        elif cfg["target"] == "teacher":
            require(
                cfg["allocation"] in ("uniform", "state", "utility", "full"),
                "teacher branch has zero allocation",
            )
        else:
            require(cfg["allocation"] == "none", "teacher-free branch must have zero allocation")
        collection = handoff() if cfg["target"] == "teacher" else None
        if cfg["target"] == "teacher":
            require(cfg["collection_digest"] == digest(collection), "wrong completed teacher collection")
            pin(
                run.path / "teacher-link.json",
                dict(collection_id=collection["collection_id"], digest=digest(collection)),
            )
            require(
                set(collection["targets"]) == {r["id"] for r in rows},
                "training originals differ from collection",
            )
        if action == "train":
            require("probe_evidence" in inputs.refs, "missing teacher probe evidence for train")
            ev = dev("probe_evidence")
            verified = (
                dict(collection, collection_digest=digest(collection))
                if collection
                else training("teacher_handoff")
            )
            validation.verify_teacher_value(
                ev, verified, io["retention_roster"](asset), cfg["fork"]["sha256"], cfg["seed"]
            )
            require(
                not set(ev["families"]) & {r["family"] for r in rows}, "probe training families overlap"
            )
            if cfg["allocation"] == "utility":
                rows = [dict(r, utility=ev["utility"][r["utility_stratum"]]) for r in rows]
        if cfg.get("factorial"):
            evidence = dev("factorial_evidence")
            require(
                evidence["relation_paired_gain"] > 0
                and evidence["allocation_paired_gain"] > 0
                and evidence["retention_delta"] >= 0,
                "factorial mechanisms have not passed development gates",
            )
        require(
            cfg.get("fork") and cfg["arm"] == "P5",
            "teacher intervention requires a common verified checkpoint",
        )
        result = io["train"](model(), rows, cfg, run, collection)
        if action == "train":
            result["probe_value_sha256"] = digest(ev)
        return dict(
            training=result,
            collection_dispositions=collection["dispositions"] if collection else [],
            repeat_consistency=collection["repeats"] if collection else [],
        )
    if action == "plan":
        return stats.planning(**cfg["scenario"])
    if action in ("synthetic-lock", "synthetic-confirm"):
        from . import sealed_panels

        if action == "synthetic-lock":
            return sealed_panels.lock(cfg, inputs)
        return sealed_panels.confirm(cfg, inputs, run, io, model)
    if action == "lock":
        policy = cfg["policy"]
        from .final import locked_routing

        lock = stats.final_lock(policy)
        locked_routing(inputs, policy, cfg.get("execution"))
        return dict(lock=lock)
    if action == "confirm":
        from .final import confirm

        return confirm(cfg, inputs, run, asset, io, model)
    if action == "score":
        registry = dev("registry")
        rows = validation.score_questions(
            registry, get("predictions", "predictions"), get("scoring_key", "score"), cfg["arms"]
        )
        res = compare(dict(registry=registry, arms=cfg["arms"], observations=rows, kind=cfg["kind"]))
        companions = {
            (r["id"], r["view"], r["task"]) for r in rows if r["arm"] == cfg["arms"][1] and r.get("companion")
        }
        return dict(
            observations=rows,
            companion_cells=stats.cells(
                [r for r in res["overall"]["questions"] if (r["id"], r["view"], r["task"]) in companions]
            ),
            **res,
        )
    if action == "cost":
        from .timing import benchmark

        if "routing_plan" in inputs.refs:
            cfg = dict(cfg, routing_plan=dev("routing_plan"))
        return benchmark(get("images", "blind"), cfg, asset, run, io)
    data = dev("comparison")
    result = compare(data)
    if "by_seed" in data:
        result["seeds"] = {s: compare(r) for s, r in data["by_seed"].items()}
    if "pvalues" in data:
        result["holm"] = stats.holm(data["pvalues"])
    return result
