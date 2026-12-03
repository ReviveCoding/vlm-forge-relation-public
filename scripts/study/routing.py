"""Pre-answer decisions and budget-matched controls for the native 2B model."""

from collections import Counter, defaultdict

from .core import TASKS, digest, normalized, require, unique, settings

ACTIONS = {"keep": (), "max": ("max",), "min": ("min",), "both": TASKS}


def cap(n):
    require(isinstance(n, int) and n >= 0, "invalid denominator")
    from fractions import Fraction

    return int(n * Fraction(str(settings()["routing"]["cap_fraction"])))


def question_key(r):
    return r["id"], r["task"]


def inventory(rows):
    index = unique(rows, question_key)
    charts = {i for i, _ in index}
    require(set(index) == {(i, t) for i in charts for t in TASKS}, "incomplete question inventory")
    from .publisher import source_aliases

    seen = set()
    for i in charts:
        row = index[i, "max"]
        aliases = source_aliases(row)
        if row["image_sha"] is None:
            require(row.get("status") == "unavailable", "missing registered image")
        else:
            require(not seen.intersection(aliases), "duplicate pixels or source in registered charts")
            seen.update(aliases)
    for i in charts:
        a, b = index[i, "max"], index[i, "min"]
        require(
            all(
                a.get(k) == b.get(k)
                for k in (
                    "orientation",
                    "series",
                    "wave",
                    "image_sha",
                    "role",
                    "parent",
                    "action_stratum",
                    "pixel_sha",
                    "original_sha",
                    "condition",
                    "initial_image_sha",
                    "initial_pixel_sha",
                )
            ),
            "mismatched chart siblings",
        )
    return index


def action_strata(rows):
    indexed = inventory(rows)
    strata = {}
    for i, t in indexed:
        if t != "max":
            continue
        states = []
        for task in TASKS:
            r = indexed[i, task]
            states.append(
                "failed"
                if r.get("status") in ("unavailable", "chart_failure", "ocr_failure")
                else "blank"
                if not r["final"].strip()
                else "disagreement"
                if normalized(r["zero"]) != normalized(r["final"])
                else "stable"
            )
        strata[i] = "/".join([indexed[i, t].get("orientation") or "unknown", *states])
    return strata


def development_cohort(registry, rows):
    questions = inventory(rows)
    roster = unique(registry, lambda r: r["id"])
    require(set(roster) == {i for i, _ in questions}, "question inventory differs from admitted registry")
    lineage = []
    series = {}
    parents = set()
    for i, r in sorted(roster.items()):
        q = questions[i, "max"]
        require(
            r["views"] == [0]
            and r["wave"] in ("exposed", "prospective")
            and r["role"] == ("development" if r["wave"] == "exposed" else "prospective")
            and r["parent"]
            and r["group"]
            and r["parent"] not in parents
            and series.setdefault(r["group"], r["wave"]) == r["wave"]
            and all(q[k] == r[k] for k in ("parent", "wave", "role", "image_sha"))
            and q["series"] == r["group"]
            and q.get("pixel_sha") == r.get("pixel_sha"),
            "nondevelopment or mismatched registered lineage",
        )
        parents.add(r["parent"])
        lineage.append(
            {
                k: r[k]
                for k in (
                    "id",
                    "parent",
                    "group",
                    "image_sha",
                    "wave",
                    "original_sha",
                    "semantic_id",
                    "pixel_sha",
                    "condition",
                    "status",
                    "initial_image_sha",
                    "initial_pixel_sha",
                    "duplicate_of",
                    "siblings",
                    "family_ids",
                )
                if k in r
            }
        )
    return lineage


def horizontal_reread(rows, alternate, crop_rule):
    require(crop_rule in ("same_bounds", "reader_bounds"), "unsupported horizontal crop rule")
    other = inventory(alternate)
    require(other.keys() == inventory(rows).keys(), "unmatched horizontal reread")
    out = []
    for r in rows:
        q = other[question_key(r)]
        require(
            all(r.get(k) == q.get(k) for k in ("parent", "image_sha", "pixel_sha", "condition")),
            "different horizontal reread source",
        )
        signal = (
            r["orientation"] == "h_bar"
            and r["status"] == q["status"] == "text"
            and r["slot"] >= 0
            and r["slot"] == q["slot"]
            and (crop_rule == "reader_bounds" or r["bounds"] == q["bounds"])
            and normalized(q["final"]) != normalized(r["final"])
        )
        out.append(dict(r, horizontal_signal=signal))
    return out


def code_identity():
    from .core import ROOT, file_hash

    names = ("study/reading.py", "study/routing.py", "study/adapters.py", "ocr_pilot.py")
    return digest([settings()["ocr"], [file_hash(ROOT / "scripts" / n) for n in names]])


def reader_identity(rows):
    identity = rows[0].get("reader_spec")
    require(
        all(r.get("reader_spec") == identity and not r.get("diagnostic_only") for r in rows),
        "mixed reader policies or diagnostic reread",
    )
    return identity


def apply_actions(rows, plan, estimates):
    strata = action_strata(rows)
    plan["action_strata"] = strata
    fitted = allocate([dict(r, action_stratum=strata[r["id"]]) for r in rows], plan, estimates)
    selected = set(map(tuple, fitted["questions"]))
    plan["demand"]["actions"] = sorted(selected)
    plan["extras"]["actions"] = sorted(selected - set(map(tuple, plan["mandatory"])))
    fitted["actions"] = {
        i: next(a for a, tasks in ACTIONS.items() if set(tasks) == {t for t in TASKS if (i, t) in selected})
        for i in strata
    }
    return fitted


def registered_plan(registry, rows):
    lineage = development_cohort(registry, rows)
    result = decisions(rows)
    counts = Counter(r["wave"] for r in lineage)
    limits = settings()["publisher"]
    require(
        all(counts[w] <= limits[w] for w in ("exposed", "prospective")),
        "publisher wave exceeds registration",
    )
    result["gate"]["waves"] = all(counts[w] == limits[w] for w in ("exposed", "prospective"))
    if any(r.get("duplicate_of") for r in lineage):
        result["gate"]["independent_sources"] = False
    result["lineage"] = lineage
    result["ready"] = all(result["gate"].values())
    return result


def contexts_for(demands, contexts, model):
    require(set(contexts) <= {"default", *demands}, "unknown inference arm")
    resolved = {a: contexts.get(a, contexts["default"]) for a in demands}
    primary = [resolved[a] for a in ("blank", "deskew", "random")]
    require(
        all(c == primary[0] for c in primary)
        and primary[0]["zoom"] == "full"
        and primary[0]["batch"] == "single",
        "registered policies require identical full-image contexts",
    )
    for c in resolved.values():
        require(
            c["model_digest"] == model["model_digest"]
            and c["processor_digest"] == model["processor_digest"]
            and c["zoom"] in ("full", "crop")
            and c["batch"] in ("single", "both")
            and set(c["prompts"]) == set(TASKS)
            and len(set(c["prompts"].values())) == 2
            and all(isinstance(v, str) and v.strip() for v in c["prompts"].values())
            and c["decode"]["method"] == "greedy"
            and c["decode"]["max_new_tokens"] > 0,
            "unsupported or mismatched inference context",
        )
    return resolved


def admission(charts, series, flags, signal_series, device):
    config = settings()
    return dict(
        charts=charts >= config["publisher"]["target"],
        series=series >= config["publisher"]["min_series"],
        signals=flags >= config["routing"]["min_flags"],
        signal_series=signal_series >= config["routing"]["min_signal_series"],
        device=device,
    )


def decisions(rows, seed=20261127, device=False):
    index = inventory(rows)
    failed = {
        k for k, r in index.items() if r.get("status") in ("chart_failure", "ocr_failure", "unavailable")
    }
    mandatory = {k for k, r in index.items() if k not in failed and not r["final"].strip()}
    eligible = set(index) - mandatory - failed
    signals = {
        k
        for k in eligible
        if index[k].get("status", "text") == "text"
        and normalized(index[k]["zero"]) != normalized(index[k]["final"])
    }

    def stratum(k):
        r = index[k]
        return (r["orientation"], r["wave"])

    def ordered(keys, arm):
        return sorted(keys, key=lambda k: digest([seed, arm, k]))

    budget = cap(len(index))
    targeted = ordered(signals, "single")[:budget]
    random_q = []
    for s, n in sorted(Counter(stratum(k) for k in targeted).items()):
        random_q += ordered([k for k in eligible if stratum(k) == s], "random")[:n]
    horizontal = ordered(
        [
            k
            for k in eligible
            if index[k]["orientation"] == "h_bar" and index[k].get("horizontal_signal", False)
        ],
        "horizontal",
    )[:budget]

    def bundles(chart_ids, arm):
        spent = set()
        sizes = []
        for i in ordered(chart_ids, arm):
            extra = {(i, t) for t in TASKS} & eligible
            if extra and len(spent) + len(extra) <= budget:
                spent.update(extra)
                sizes.append((stratum(next(iter(extra))), len(extra)))
        return spent, sizes

    charts = {k[0] for k in index}
    paired, sizes = bundles({k[0] for k in signals}, "paired")
    random_pair = set()
    for (s, n), count in Counter(sizes).items():
        choices = [
            i for i in charts if stratum((i, "max")) == s and sum((i, t) in eligible for t in TASKS) == n
        ]
        for i in ordered(choices, "random_bundle")[:count]:
            random_pair.update({(i, t) for t in TASKS} & eligible)
    common = min(budget, len(targeted))
    # Bundles are indivisible; find the largest attainable common realized demand.
    parts = [{(i, t) for t in TASKS} & eligible for i in ordered({k[0] for k in signals}, "paired")]
    attainable = {0: set()}
    for part in parts:
        for n, used in list(attainable.items()):
            if n + len(part) <= common:
                attainable.setdefault(n + len(part), used | part)
    common = max(attainable)
    extras = {
        "blank": set(),
        "deskew": set(targeted),
        "random": set(random_q),
        "paired": paired,
        "random_paired": random_pair,
        "horizontal": set(horizontal),
        "single_equal": set(targeted[:common]),
        "paired_equal": attainable[common],
    }
    require(len(random_q) == len(targeted) and len(random_pair) == len(paired), "unmatched controls")
    reasons = admission(
        len(charts),
        len({r["series"] for r in rows}),
        len(signals),
        len({index[k]["series"] for k in signals}),
        device,
    )
    return dict(
        failed=sorted(failed),
        mandatory=sorted(mandatory),
        flags=sorted(signals),
        budget=budget,
        gate=reasons,
        ready=all(reasons.values()),
        extras={a: sorted(s) for a, s in extras.items()},
        demand={a: sorted(mandatory | s) for a, s in extras.items()},
    )


def fit_actions(development, minimum=2):
    """Inverse-inclusion weighted estimates for frozen pixel-derived strata."""
    groups = defaultdict(list)
    unique(development, lambda r: (r["id"], r["action"]))
    for r in development:
        require(r["role"] == "development" and r["action"] in ACTIONS, "unfit action observation")
        require(
            r.get("full_counterfactual") or r.get("randomized") and r.get("predeclared"),
            "unidentified action",
        )
        if r.get("full_counterfactual"):
            p = 1
        else:
            probabilities = r.get("action_probabilities", {})
            require(
                set(probabilities) == set(ACTIONS)
                and all(0 < v <= 1 for v in probabilities.values())
                and abs(sum(probabilities.values()) - 1) <= 1e-8
                and probabilities[r["action"]] == r["probability"],
                "missing prespecified exploration support",
            )
            p = probabilities[r["action"]]
        require(0 < p <= 1 and type(r["both_correct"]) is bool, "invalid observation")
        groups[r["stratum"], r["action"]].append((r["both_correct"], 1 / p))
    full = defaultdict(set)
    for r in development:
        if r.get("full_counterfactual"):
            full[r["id"]].add(r["action"])
    require(
        all(actions == set(ACTIONS) for actions in full.values()), "counterfactual inventory lacks actions"
    )
    result = {}
    for s, _ in groups.copy():
        if all(len(groups[s, a]) >= minimum for a in ACTIONS):
            result[s] = {
                a: sum(y * w for y, w in groups[s, a]) / sum(w for _, w in groups[s, a]) for a in ACTIONS
            }
    return result


def allocate(rows, plan, estimates):
    mandatory = set(map(tuple, plan["mandatory"]))
    failed = set(map(tuple, plan.get("failed", [])))
    index = inventory(rows)
    charts = sorted({i for i, _ in index})
    if not all(index[i, "max"].get("action_stratum") in estimates for i in charts):
        return dict(method="fixed_deskew", questions=plan["demand"]["deskew"])
    dp = {0: (0.0, ())}
    for i in charts:
        scores = estimates[index[i, "max"]["action_stratum"]]
        needed = {t for t in TASKS if (i, t) in mandatory}
        incumbent = next(a for a, t in ACTIONS.items() if set(t) == needed)
        updated = {}
        for used, (gain, choices) in dp.items():
            for a, tasks in ACTIONS.items():
                if any((i, t) in failed for t in tasks):
                    continue
                if not needed <= set(tasks):
                    continue
                n = used + len(set(tasks) - needed)
                if n > plan["budget"]:
                    continue
                g = gain + scores[a] - scores[incumbent]
                if n not in updated or g > updated[n][0]:
                    updated[n] = (g, choices + (a,))
        dp = updated
    best = max(dp, key=lambda n: (dp[n][0], -n))
    return dict(
        method="estimated",
        questions=[(i, t) for i, a in zip(charts, dp[best][1]) for t in ACTIONS[a]],
        estimated_gain=dp[best][0],
    )


def infer_union(rows, demands, contexts, predict, run, clock=None, predict_batch=None):
    import time

    clock = clock or time.perf_counter
    index = inventory(rows)
    physical = {}
    attempts = 0
    reuse = 0
    output = []
    for arm, questions in demands.items():
        selected = set(map(tuple, questions))
        require(selected <= index.keys(), "unknown demand")
        for k, r in index.items():
            answer = r["final"]
            state = (
                r["status"] if r.get("status") in ("chart_failure", "ocr_failure", "unavailable") else "kept"
            )
            response = None
            seconds = None
            key = None
            if k in selected:
                ctx = contexts[arm]
                identity = dict(
                    image=r["image_sha"],
                    task=k[1],
                    prompt=ctx["prompts"][k[1]],
                    model=ctx["model_digest"],
                    processor=ctx["processor_digest"],
                    zoom=ctx["zoom"],
                    batch=ctx["batch"],
                    decode=ctx["decode"],
                )
                if ctx["zoom"] == "crop":
                    identity["bounds"] = r["bounds"]
                if ctx["batch"] == "both":
                    identity["batch_prompts"] = [ctx["prompts"][t] for t in TASKS]
                joint = ctx["batch"] == "both" and predict_batch is not None
                key = digest({f: v for f, v in identity.items() if not joint or f not in ("task", "prompt")})
                if key not in physical:

                    def invoke():
                        nonlocal attempts
                        attempts += 1
                        start = clock()
                        try:
                            if joint:
                                values = predict_batch(r, identity)
                                require(
                                    set(values) == set(identity["batch_prompts"]), "incomplete batched answer"
                                )
                                return dict(status="answered", responses=values, seconds=clock() - start)
                            value = predict(r, identity)
                            return dict(
                                status="answered" if value and value.strip() else "abstained",
                                response=value,
                                seconds=clock() - start,
                            )
                        except (RuntimeError, TimeoutError, OSError) as exc:
                            return dict(
                                status="timeout" if isinstance(exc, TimeoutError) else "failed",
                                error=type(exc).__name__,
                                response=None,
                                seconds=clock() - start,
                            )

                    physical[key] = run.case(["2B", key], invoke)
                else:
                    reuse += 1
                result = physical[key]
                seconds = result["seconds"]
                state = result["status"]
                response = (
                    result["responses"][identity["prompt"]] if "responses" in result else result["response"]
                )
                answer = response or ""
                if state == "answered" and not answer.strip():
                    state = "abstained"
            output.append(
                dict(
                    id=k[0],
                    task=k[1],
                    arm=arm,
                    called=k in selected,
                    status=state,
                    response=response,
                    prediction=answer,
                    seconds=seconds,
                    physical_key=key,
                )
            )
    return dict(
        questions=output,
        demand={a: len(q) for a, q in demands.items()},
        unique_contexts=len(physical),
        attempts_this_invocation=attempts,
        union_reuses=reuse,
        persisted_hits=len(physical) - attempts,
        failed=sum(v["status"] in ("failed", "timeout") for v in physical.values()),
        physical_receipts=physical,
    )
