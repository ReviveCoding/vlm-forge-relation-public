"""Confirm a preregistered two-view P4 comparison using blind, independently issued view IDs."""

import re
from . import binding, render, statistics, validation
from .core import ROOT, TASKS, digest, file_hash, pin, require, unique

FIELDS = {
    "id",
    "parent",
    "source",
    "group",
    "role",
    "seed",
    "generator_sha",
    "font_sha",
    "view",
    "image_sha",
    "pixel_sha",
}
PARTITIONS = ("group", "generator_sha", "font_sha")
ENDPOINT = "all_four_extrema_correct"


def sha(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def selector(ref):
    return dict(sha256=ref["sha256"], key=ref.get("key", []))


def roster(inputs):
    rows = inputs("roster", "blind")
    names = sorted(k for k in inputs.refs if k == "history" or k.startswith("history_"))
    history = [r for k in names for r in inputs(k, "development")]
    require(
        rows
        and history
        and all(
            set(r) == FIELDS
            and type(r["seed"]) is int
            and all(r.get(k) for k in ("id", "group", "parent", "source"))
            and all(sha(r[k]) for k in ("image_sha", "pixel_sha", "generator_sha", "font_sha"))
            for r in rows + history
        ),
        "incomplete or unblinded panel lineage",
    )
    require(
        all(
            r["role"] in ("training", "calibration", "development", "heldout_development") for r in history
        ),
        "invalid panel development history",
    )
    require(
        {"training", "calibration", "heldout_development"} <= {r["role"] for r in history},
        "missing training, calibration or selection history",
    )
    # The 24-family panel historically called independent was held-out development.
    families = {r["group"] for r in history if r["role"] == "heldout_development"}
    require(
        any({f"fresh-{seed}-{i}" for i in range(24)} <= families for seed in {r["seed"] for r in history}),
        "missing 24 development families",
    )
    prior = {k: {r[k] for r in history} for k in (*PARTITIONS, "image_sha", "pixel_sha")}
    origins = {r[k] for k in ("id", "source", "parent") for r in history}
    indexed = unique(rows, lambda r: (r["id"], r["view"]))
    parents, sources, used = {}, {}, set()
    registry = {}
    for (i, v), r in indexed.items():
        require(
            r["role"] == "final"
            and type(v) is int
            and v in (0, 1)
            and not re.fullmatch(r"e7-\d+|fresh--?\d+-(?:[0-9]|1[0-9]|2[0-3])", r["group"])
            and not origins.intersection((i, r["parent"], r["source"]))
            and all(r[k] not in prior[k] for k in prior),
            "sealed pair overlaps development or role",
        )
        require(
            parents.setdefault(r["parent"], i) == sources.setdefault(r["source"], i) == i
            and not {r["image_sha"], r["pixel_sha"]}.intersection(used),
            "duplicate sealed pair or pixels",
        )
        used.update((r["image_sha"], r["pixel_sha"]))
        unit = {
            k: r[k]
            for k in ("id", "parent", "source", "group", "seed", "generator_sha", "font_sha", "role")
        }
        unit["views"] = [0, 1]
        require(registry.setdefault(i, unit) == unit, "view changed pair identity")
    require(len(indexed) == 2 * len(registry), "missing issued view")
    return rows, list(registry.values()), {k: selector(inputs.refs[k]) for k in ["roster", *names]}


def lock(cfg, inputs):
    policy, execution = cfg["policy"], cfg["execution"]
    require(
        policy.get("endpoint") == ENDPOINT
        and policy.get("scoring") == "four_choice"
        and sha(policy.get("key_sha256"))
        and sha(policy.get("sealed_sha256"))
        and set(policy.get("input_keys", {})) == {"sealed", "scoring_key"}
        and all(
            isinstance(v, list) and all(type(k) in (str, int) for k in v)
            for v in policy["input_keys"].values()
        )
        and type(policy.get("bootstrap_seed")) is int,
        "incomplete sealed panel policy",
    )
    seeds = execution["seeds"]
    require(seeds and set(seeds) <= {"17", "37"}, "invalid fitted evaluation seeds")
    checkpoint_seeds = {}
    for seed, arms in seeds.items():
        require(
            set(arms) == {"base", "candidate"} and arms["base"] != arms["candidate"],
            "missing distinct panel comparison",
        )
        for spec in arms.values():
            require(
                spec["arm"] in (*binding.ARMS, "P5", "native")
                and spec["alphabet"] in ("four_choice", "permutation")
                and spec["decoder"]
                in (
                    "direct",
                    "slot_head",
                    "structured",
                    "image_table",
                    "position_pixel",
                    *(("distinct", "distinct_pixel") if spec["alphabet"] == "permutation" else ()),
                )
                and len(spec["prompts"]) == 2
                and all(isinstance(p, str) and p for p in spec["prompts"])
                and spec["prompts"][0] != spec["prompts"][1]
                and all(sha(spec["model"].get(k)) for k in ("model_digest", "processor_digest")),
                "unregistered sealed model, decoder or prompts",
            )
            if spec["arm"] in ("E", "structure", "zero_structure", "zero_residual"):
                from math import isfinite

                require(
                    all(
                        isinstance(spec.get(k), (int, float)) and isfinite(spec[k]) and spec[k] >= 0
                        for k in ("scale", "bound")
                    ),
                    "missing structural decoder settings",
                )
            checkpoint = spec.get("checkpoint")
            if checkpoint:
                require(
                    checkpoint_seeds.setdefault(checkpoint["sha256"], seed) == seed,
                    "same fitted checkpoint under two seeds",
                )
            require(
                (spec["arm"] == "native" and checkpoint is None)
                or (
                    spec["arm"] != "native"
                    and checkpoint
                    and sha(checkpoint["sha256"])
                    and checkpoint.get("path")
                    and spec.get("checkpoint_identity")
                    and spec.get("checkpoint_step", 32) == 32
                ),
                "missing sealed checkpoint",
            )
    rows, registry, refs = roster(inputs)
    manifest = dict(
        policy=policy,
        execution_sha256=digest(execution),
        refs=refs,
        roster_sha256=digest(rows),
        implementation=digest(
            [
                file_hash(ROOT / "scripts" / name)
                for name in (
                    "binding_pilot.py",
                    "study/binding.py",
                    "study/panels.py",
                    "study/sealed_panels.py",
                    "study/validation.py",
                    "study/statistics.py",
                )
            ]
        ),
        pairs=len(registry),
    )
    return dict(lock=dict(manifest=manifest, sha256=digest(manifest)))


def confirm(cfg, inputs, run, io, model):
    frozen = inputs("lock", "lock")
    policy, seeds = cfg["policy"], cfg["execution"]["seeds"]
    require(
        frozen == lock(cfg, inputs)["lock"]
        and all(
            selector(inputs.refs[k]) == dict(sha256=policy[field], key=policy["input_keys"][k])
            for k, field in (("sealed", "sealed_sha256"), ("scoring_key", "key_sha256"))
        ),
        "changed synthetic lock, sealed input or evaluation key",
    )
    for arms in seeds.values():
        for spec in arms.values():
            checkpoint = spec.get("checkpoint")
            if checkpoint:
                require(file_hash(checkpoint["path"]) == checkpoint["sha256"], "changed sealed checkpoint")
    rows = inputs("roster", "blind")
    issued = unique(rows, lambda r: (r["id"], r["view"]))
    registry = [
        dict(id=r["id"], parent=r["parent"], group=r["group"], views=[0, 1]) for r in rows if r["view"] == 0
    ]
    assets = unique(inputs("sealed", "final"), lambda r: (r["id"], r["view"]))
    require(set(assets) <= set(issued), "unregistered sealed view")
    blind = []
    for key, r in assets.items():
        require(
            set(r) == {"id", "view", "image", "image_sha", "pixel_sha"}
            and all(r[k] == issued[key][k] for k in ("image_sha", "pixel_sha")),
            "changed sealed render",
        )
        try:
            im = io["image"](r)
        except FileNotFoundError:
            continue
        require(render.pixel_hash(im) == r["pixel_sha"], "changed sealed decoded pixels")
        blind.append(dict(r, group=issued[key]["group"]))
    observations = []
    for seed, arms in sorted(seeds.items()):
        for arm, spec in arms.items():

            def predict():
                if not blind:
                    return []
                return io["sealed_predict"](model(spec), blind, dict(spec, seed=int(seed)))

            answers = run.case(["sealed-panel", frozen["sha256"], seed, arm], predict)
            observed = unique(answers, lambda q: (q["id"], q["view"], q["task"]))
            expected = dict(
                arm=spec["arm"],
                model=spec["model"]["model_digest"],
                processor=spec["model"]["processor_digest"],
                checkpoint=(spec.get("checkpoint") or {}).get("sha256"),
                seed=int(seed) if spec.get("checkpoint") else None,
                step=32 if spec.get("checkpoint") else None,
            )
            require(
                all(q.get("evaluation") == expected for q in answers), "unbound sealed model predictions"
            )
            require(
                all(
                    (i, v) in assets and t in TASKS and q["image_sha"] == issued[i, v]["image_sha"]
                    for (i, v, t), q in observed.items()
                ),
                "prediction outside issued roster",
            )
            for (i, v), r in issued.items():
                for task in TASKS:
                    q = observed.get(
                        (i, v, task),
                        dict(
                            id=i,
                            view=v,
                            task=task,
                            image_sha=r["image_sha"],
                            prediction=None,
                            status="unavailable",
                        ),
                    )
                    observations.append(dict(q, seed=int(seed), arm=f"{seed}/{arm}"))
    pin(run.path / "final-predictions.json", observations)
    truth = inputs("scoring_key", "final_score")
    require(
        all(
            (q["id"], q["view"]) in issued
            and q["image_sha"] == issued[q["id"], q["view"]]["image_sha"]
            and q.get("format") == "four_choice"
            and type(q.get("answer")) is int
            and q["answer"] in range(4)
            for q in truth
        ),
        "scoring key differs from issued view",
    )
    results = {}
    for seed in seeds:
        arms = [f"{seed}/{a}" for a in ("base", "candidate")]
        scored = validation.score_questions(registry, observations, truth, arms)
        results[seed] = statistics.paired(
            registry, scored, arms, "synthetic", seed=policy["bootstrap_seed"]
        )
    return dict(
        registered=len(registry),
        registry=registry,
        questions=observations,
        seeds=results,
        confirmed=all(r["ci"] and r["ci"][0] > 0 for r in results.values()),
    )
