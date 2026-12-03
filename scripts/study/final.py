"""One locked publisher comparison. Unseal images only after all prospective identities match."""

from pathlib import Path
import os
from . import routing, statistics, validation, reading, render
from .core import require, digest, pin, file_hash, unique, TASKS, settings
from collections import Counter


def source_aliases(row):
    require(
        row.get("original_sha") and row.get("semantic_id") and row.get("parent"), "missing source lineage"
    )
    from .publisher import source_aliases as aliases

    return aliases(row)


def development_identity(inputs, policy, *, with_plan=False):
    require(
        inputs.refs["development_gate"]["sha256"] == policy["development_sha256"],
        "different development plan",
    )
    require(
        inputs.refs["development_gate"].get("key", [])
        == policy.get("input_keys", {}).get("development_gate", []),
        "different development plan selector",
    )
    plan = inputs("development_gate", "development")
    lineage = unique(plan["lineage"], lambda r: r["id"])
    seen = set()
    family_waves = {}
    for row in lineage.values():
        aliases = source_aliases(row)
        require(
            (not row.get("image_sha") or row.get("pixel_sha"))
            and not row.get("duplicate_of")
            and not seen.intersection(aliases)
            and all(
                family_waves.setdefault(f, row["wave"]) == row["wave"]
                for f in [row["group"], *row.get("family_ids", [])]
            ),
            "duplicate or split development source",
        )
        seen.update(aliases)
    flags = list(map(tuple, plan["flags"]))
    require(
        len(flags) == len(set(flags)) and all(i in lineage and t in TASKS for i, t in flags),
        "invalid development signal inventory",
    )
    counts = Counter(r["wave"] for r in lineage.values())
    limits = settings()["publisher"]
    families = {r["group"] for r in lineage.values()}
    gate = routing.admission(
        len(lineage), len(families), len(flags), len({lineage[i]["group"] for i, _ in flags}), False
    )
    require(
        counts == {w: limits[w] for w in ("exposed", "prospective")}
        and all(v for k, v in gate.items() if k != "device")
        and all(plan["gate"].get(k) is True for k in (*[k for k in gate if k != "device"], "waves")),
        "publisher development gate closed",
    )
    return (lineage, plan) if with_plan else lineage


def locked_routing(inputs, policy, execution):
    lineage, plan = development_identity(inputs, policy, with_plan=True)
    candidate = policy["candidate"]
    if candidate not in ("horizontal", "actions"):
        return lineage, None
    spec = plan.get("policy")
    require(
        spec
        and digest(spec) == policy["routing_sha256"]
        and execution
        and digest(execution) == policy["execution_sha256"]
        and spec["seed"] == policy["seed"]
        and spec["cap"] == policy["cap"]
        and spec["implementation"] == routing.code_identity()
        and spec["condition"] in ("initial", "publisher-font")
        and all(r.get("condition") == spec["condition"] for r in lineage.values())
        and spec["fallback"] == "fixed_deskew"
        and spec["stratum"] == "orientation/max_state/min_state"
        and spec["signal"] == "same_slot_normalized_disagreement"
        and spec["horizontal_crop"] in ("same_bounds", "reader_bounds"),
        "locked routing policy differs",
    )
    require(
        set(spec["inputs"])
        >= {
            "registry",
            "questions",
            "horizontal_observations" if candidate == "horizontal" else "action_observations",
        },
        "missing registered routing evidence",
    )
    readers = [spec["reader"]]
    if candidate == "horizontal":
        readers.append(spec["horizontal_reader"])
        require(readers[0] != readers[1], "horizontal reread needs an independent reader")
    for reader in readers:
        require(
            reader
            and reader["arm"] in reading.ARMS
            and reader["implementation"] == spec["implementation"]
            and all(reader[k] == execution[k] for k in ("reader_digest", "ocr_sha256", "eng_sha256")),
            "different locked reader",
        )
        if reader["arm"] == "fitted":
            require(
                reading.verify_correction(
                    execution.get("corrections", {}).get(reader["correction_sha256"]),
                    list(lineage.values()),
                )
                == reader["correction_sha256"],
                "changed final calibration",
            )
    require(
        execution["reader_arm"] == readers[0]["arm"]
        and all(
            execution.get(k, default) == readers[0][k]
            for k, default in (("padding", 0.25), ("share_preprocessing", False))
        ),
        "changed primary reader settings",
    )
    contexts = final_contexts(policy, execution)
    require(
        spec["contexts"]
        and all(
            contexts[a] == spec["contexts"].get(a, spec["contexts"].get("default"))
            for a in (candidate, policy["comparator"])
        ),
        "changed locked model/processor/prompt/decode context",
    )
    if candidate == "actions":
        require(
            isinstance(spec["estimates"], dict)
            and all(
                set(scores) == set(routing.ACTIONS)
                and all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in scores.values())
                for scores in spec["estimates"].values()
            ),
            "invalid action estimates",
        )
    return lineage, spec


def final_contexts(policy, execution):
    arms = {"blank", "deskew", "random", policy["comparator"], policy["candidate"]}
    contexts = execution.get("contexts") or {"default": execution["context"]}
    return routing.contexts_for(arms, contexts, execution["model"])


def confirm(cfg, inputs, run, asset, io, model):
    from .workflow import question_rows, compare

    lock = inputs("lock", "lock")
    policy = cfg["policy"]
    require(
        lock == statistics.final_lock(policy)
        and all(
            inputs.refs[name].get("key", []) == policy.get("input_keys", {}).get(name, [])
            for name in ("sealed", "scoring_key")
        )
        and inputs.refs["sealed"]["sha256"] == policy["cohort_sha256"]
        and policy["execution_sha256"] == digest(cfg["execution"])
        and inputs.refs["scoring_key"]["sha256"] == policy["key_sha256"],
        "final policy, execution, scoring key or sealed roster differs",
    )
    spec = cfg["execution"]
    arms = [policy["comparator"], policy["candidate"]]
    require(
        policy["normalization"] == "NFKC_casefold_alnum"
        and policy["endpoint"] == "both_source"
        and policy["cap"] == 0.05
        and policy["seed"] == 20261127
        and policy["claim_order"] == [policy["candidate"]],
        "incompatible primary endpoint or policy",
    )
    contexts = final_contexts(policy, spec)
    require(
        spec["reader_arm"] in reading.ARMS,
        "unsupported locked reader",
    )
    development, selected = locked_routing(inputs, policy, spec)
    dev_series = {r["group"] for r in development.values()}
    used_sources = set().union(*(source_aliases(r) for r in development.values()))
    dev_families = dev_series | {f for r in development.values() for f in r.get("family_ids", [])}
    dev_pixels = {r["image_sha"] for r in development.values() if r["image_sha"]}
    sealed = inputs("sealed", "final")
    registry = sealed["registry"]
    indexed = unique(registry, lambda r: r["id"])
    images = unique(sealed["images"], lambda r: r["id"])
    require(
        registry
        and images.keys() <= indexed.keys()
        and not development.keys() & indexed.keys()
        and set(sealed["development_series"]) == dev_series
        and not dev_series.intersection(sealed["reserved_series"]),
        "final cohort overlaps development",
    )
    require(len({r["parent"] for r in registry}) == len(registry), "duplicate final parent")
    for i, row in indexed.items():
        require(
            row["role"] == "final"
            and (not row.get("image_sha") or row.get("pixel_sha"))
            and (not selected or row.get("condition") == selected["condition"])
            and row["views"] == [0]
            and row["group"] in sealed["reserved_series"]
            and row["parent"]
            and not used_sources.intersection(source_aliases(row))
            and not dev_families.intersection([row["group"], *row.get("family_ids", [])])
            and row.get("image_sha") not in dev_pixels,
            "unregistered final lineage",
        )
        used_sources.update(source_aliases(row))
        has_image_row = i in images
        if not has_image_row:
            images[i] = dict(
                id=i,
                parent=row["parent"],
                series=row["group"],
                role="final",
                wave="final",
                orientation=row.get("orientation"),
                image=None,
                image_sha=row.get("image_sha"),
                pixel_sha=row.get("pixel_sha"),
                original_sha=row["original_sha"],
                condition=row.get("condition"),
                availability="unavailable",
            )
        img = images[i]
        require(
            img["series"] == row["group"]
            and img["wave"] == img["role"] == "final"
            and img["parent"] == row["parent"]
            and img["image_sha"] not in dev_pixels
            and img["image_sha"] == row.get("image_sha")
            and img.get("pixel_sha") == row.get("pixel_sha")
            and (not selected or not has_image_row or img.get("condition") == selected["condition"]),
            "sealed roster mismatch",
        )
    readers = [selected["reader"]] if selected else []
    if policy["candidate"] == "horizontal":
        readers.append(selected["horizontal_reader"])
    for reader in readers:
        if reader and reader["arm"] == "fitted":
            reading.verify_correction(spec["corrections"][reader["correction_sha256"]], registry)
    if not selected and spec["reader_arm"] == "fitted":
        reading.verify_correction(spec.get("fitted"), registry)
    exe = Path(os.environ["G3_OCR_EXECUTABLE"])
    require(
        file_hash(exe) == spec["ocr_sha256"]
        and file_hash(Path(os.environ["TESSDATA_PREFIX"]) / "eng.traineddata") == spec["eng_sha256"],
        "final OCR identity differs",
    )

    def open_reader():
        engine = io["reader"](asset, exe)
        require(digest(engine.release_digest) == spec["reader_digest"], "final reader differs")
        return engine

    primary_engine = open_reader()
    alternate_engine = open_reader() if policy["candidate"] == "horizontal" else None

    for i, img in images.items():
        if img.get("image"):
            try:
                decoded = io["image"](img)
            except FileNotFoundError:
                images[i] = dict(img, image=None, availability="unavailable")
                continue
            require(
                render.pixel_hash(decoded) == indexed[i]["pixel_sha"],
                "sealed decoded pixels differ from registered render",
            )

    def read_locked(reader, engine):
        config = dict(spec)
        if reader:
            config.update(reader)
            if reader["arm"] == "fitted":
                config["fitted"] = spec["corrections"][reader["correction_sha256"]]
        return question_rows(
            list(images.values()),
            engine,
            config.get("arm", spec["reader_arm"]),
            config,
            run,
            io,
            allowed_roles=("final",),
        )

    rows = read_locked(selected["reader"] if selected else None, primary_engine)
    if policy["candidate"] == "horizontal":
        alternate = read_locked(selected["horizontal_reader"], alternate_engine)
        rows = routing.horizontal_reread(rows, alternate, selected["horizontal_crop"])
    routing_plan = routing.decisions(rows, policy["seed"])
    allocation = None
    if policy["candidate"] == "actions":
        allocation = routing.apply_actions(rows, routing_plan, selected["estimates"])
    demand = {a: routing_plan["demand"][a] for a in arms}
    decisions = dict(
        decisions=demand,
        mandatory=routing_plan["mandatory"],
        budget=routing_plan["budget"],
        extras={a: routing_plan["extras"][a] for a in arms},
        allocation=allocation,
        policy=lock["sha256"],
    )
    pin(run.path / "final-decisions.json", decisions)

    def collect():
        backend = model(spec) if any(demand.values()) else None

        def predict(r, context):
            require(backend is not None, "unregistered inference request")
            return backend.predict(r, context)

        return routing.infer_union(
            rows,
            demand,
            {a: contexts[a] for a in arms},
            predict,
            run,
            predict_batch=backend.predict_answers if backend else None,
        )

    response = run.case(["final-union", lock["sha256"]], collect)
    sha = {r["id"]: r["image_sha"] for r in rows}
    for q in response["questions"]:
        q["image_sha"] = sha[q["id"]]
    pin(run.path / "final-predictions.json", response)
    observed = validation.score_questions(
        registry, response["questions"], inputs("scoring_key", "final_score"), arms
    )
    result = compare(dict(registry=registry, observations=observed, arms=arms))
    extra = len(routing_plan["extras"][arms[1]])
    return dict(
        result,
        questions=response["questions"],
        actual_extra=extra,
        routing=decisions,
        model_accounting=response["demand"],
        confirmed=statistics.confirm(
            lock, policy, inputs.refs["sealed"]["sha256"], result["overall"], extra, len(rows)
        ),
    )
