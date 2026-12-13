"""Scoring and post-freeze joins, independent of the routing and image-only readers."""

from collections import defaultdict
from .core import require, unique, normalized, TASKS, digest
from .statistics import paired


def score_questions(registry, predictions, key, arms):
    truth = unique(key, lambda r: (r["id"], r["view"], r["task"]))
    units = unique(registry, lambda r: r["id"])
    require(
        set(truth) == {(i, v, t) for i, r in units.items() for v in r["views"] for t in TASKS},
        "scoring key differs from admitted cohort",
    )
    observed = []
    unique(predictions, lambda r: (r["id"], r.get("view", 0), r["task"], r["arm"]))
    for r in predictions:
        if r["arm"] not in arms:
            continue
        k = r["id"], r.get("view", 0), r["task"]
        require(
            k in truth
            and (
                truth[k]["image_sha"] == r["image_sha"]
                or (r["status"] == "unavailable" and r["image_sha"] is None)
            ),
            "prediction key/image differs",
        )
        answer = r.get("prediction")
        ok = (
            r.get("status") in ("kept", "answered", "text", "completed")
            and answer is not None
            and bool(str(answer).strip())
        )
        if "format" in truth[k] and truth[k]["format"] == "four_choice":
            equals = type(answer) is int and answer == truth[k]["answer"]
        else:
            equals = (
                ok
                and bool(normalized(str(answer)))
                and normalized(str(answer)) == normalized(str(truth[k]["answer"]))
            )
        provenance = {}
        if r["arm"] == "fitted":
            from .reading import fit_source

            try:
                source = digest(fit_source(r))
            except ValueError:
                source = None
            provenance = dict(
                source_role=r.get("role"),
                correction_sha256=r.get("correction_sha256"),
                source_sha256=source,
                diagnostic_only=r.get("diagnostic_only", False),
            )
        observed.append(
            dict(
                **provenance,
                id=k[0],
                view=k[1],
                task=k[2],
                arm=r["arm"],
                status="completed"
                if ok
                else "unanswered"
                if r.get("status") in ("kept", "answered", "text", "completed")
                else r.get("status", "pending"),
                correct=bool(ok and equals),
                called=r.get("called", False),
                companion=r.get("companion", False),
            )
        )
    return observed


def complete_inventory(registry, observations, arms):
    required = {(r["id"], v, t, a) for r in registry for v in r["views"] for t in TASKS for a in arms}
    observed = unique(observations, lambda r: (r["id"], r["view"], r["task"], r["arm"]))
    require(required and required == observed.keys(), "missing registered arm, question or paired view")
    require(
        all(
            isinstance(r.get("status"), str)
            and type(r.get("correct")) is bool
            and (not r["correct"] or r["status"] == "completed")
            for r in observations
        ),
        "inconsistent observation status",
    )


def reader_comparison(development, heldout, costs, alternatives):
    from math import isfinite
    from .reading import promote

    arms = development["arms"]
    require(
        len(arms) == 2 and len(set(arms + alternatives)) == 2 + len(alternatives),
        "unmatched reader policies",
    )
    reg = development["registry"]
    require(
        reg and all(r["role"] == "development" for r in reg), "reader selection requires development series"
    )
    all_arms = arms + alternatives
    complete_inventory(reg, development["observations"], all_arms)
    selected = [r for r in development["observations"] if r["arm"] in arms]
    inc = paired(reg, selected, arms)
    held_gains = {}
    if heldout is not None:
        other = heldout["registry"]
        require(
            heldout["arms"] == arms
            and all(r["role"] == "heldout_development" for r in other)
            and all(not {r[k] for r in reg} & {r[k] for r in other} for k in ("id", "parent", "group")),
            "reader development and held-out cohorts overlap",
        )
        complete_inventory(other, heldout["observations"], arms)
        grouped = paired(other, heldout["observations"], arms)["groups"]
        held_gains = {g: r["delta"] for g, r in grouped.items()}
    measured = {}
    pixels = {r["id"]: r["image_sha"] for r in reg}
    ids = pixels.keys()
    for arm, events in costs.items():
        require(arm in all_arms, "unregistered reader timing arm")
        indexed = unique([e for e in events if e["stage"] == "chart_ocr"], lambda e: e["chart"])
        if indexed.keys() == ids and all(
            e["status"] == "completed"
            and isfinite(e["seconds"])
            and e["seconds"] > 0
            and e.get("reader_arm") == arm
            and e.get("image_sha") == pixels[e["chart"]]
            for e in indexed.values()
        ):
            measured[arm] = sum(e["seconds"] for e in indexed.values()) / len(ids)
    sufficient = bool(alternatives and all(a in measured for a in all_arms))
    competitors = []
    if sufficient:
        for arm in alternatives:
            pair = [arms[0], arm]
            qs = [r for r in development["observations"] if r["arm"] in pair]
            competitors.append((paired(reg, qs, pair)["delta"], measured[arm]))
    reasons = []
    if heldout is not None:
        from .reading import fit_source, fit_aliases

        # Renaming a source or re-encoding its pixels cannot create a new cohort.
        try:
            require(
                fit_aliases([fit_source(r) for r in reg]).isdisjoint(
                    fit_aliases([fit_source(r) for r in other])
                ),
                "evaluation source overlap",
            )
        except (KeyError, TypeError, ValueError) as exc:
            reasons.append(str(exc))
    if "fitted" in all_arms:
        from .reading import verify_correction, fit_source

        try:
            receipt_id = verify_correction(development.get("correction"), reg)
            if heldout:
                verify_correction(development["correction"], heldout["registry"])
            for data in (development, heldout):
                if not data:
                    continue
                fitted = [r for r in data["observations"] if r["arm"] == "fitted"]
                if fitted:
                    require(
                        verify_correction(data.get("correction"), data["registry"]) == receipt_id,
                        "different fitted reader calibration",
                    )
                    sources = {r["id"]: (digest(fit_source(r)), r["role"]) for r in data["registry"]}
                    require(
                        all(
                            r.get("correction_sha256") == receipt_id
                            and not r.get("diagnostic_only")
                            and (r.get("source_sha256"), r.get("source_role")) == sources[r["id"]]
                            for r in fitted
                        ),
                        "unbound fitted observation or diagnostic reread",
                    )
        except (KeyError, TypeError, ValueError) as exc:
            reasons.append(str(exc))
    return dict(
        hold_reasons=reasons,
        heldout_gains=held_gains,
        seconds_per_chart=measured,
        advance=bool(
            not reasons
            and sufficient
            and promote(inc["delta"], held_gains.values(), measured[arms[1]], competitors)
        ),
    )


def probe_value(hard, changed, registry, observations, retention, mode, collection, control="hard"):
    require(control in ("hard", "smooth", "remap"), "unregistered teacher-free probe")
    require(
        hard["fork"]["sha256"] == changed["fork"]["sha256"]
        and hard["identity"] == changed["identity"]
        and hard["order"] == changed["order"]
        and hard["seed"] == changed["seed"]
        and hard["loss"]["target"] == control
        and changed["loss"]["target"] == "teacher"
        and hard["fork_record"] == changed["fork_record"]
        and hard["fork_record"]["mode"] == "exact_fork"
        and hard["updates"] == changed["updates"] == 32,
        "unmatched teacher probe forks",
    )
    for key in ("relation", "lr", "temperature", "smoothing"):
        require(hard["loss"][key] == changed["loss"][key], "different teacher probe conditions")
    h, c = verify_training_evidence(hard), verify_training_evidence(changed, collection)
    require(h["unique_targets"] == 0 and c["unique_targets"] == 32, "unmatched full-target probe")
    complete_inventory(registry, observations, [control, "teacher"])
    pixels = {}
    for row in observations:
        key = (row["id"], row["view"])
        require(
            row.get("image_sha") and pixels.setdefault(key, row["image_sha"]) == row["image_sha"],
            "different probe view pixels",
        )
    for arm, receipt in ((control, hard), ("teacher", changed)):
        expected = receipt["selected_checkpoint"]["sha256"]
        require(
            all(
                r.get("evaluation", {}).get("checkpoint") == expected
                for r in observations
                if r["arm"] == arm
            )
            and all(r.get(arm + "_checkpoint") == expected for r in retention),
            "probe outcomes do not belong to compared checkpoints",
        )
    families = {r["group"] for r in registry}
    require(
        registry
        and all(r["role"] in ("development", "heldout_development") for r in registry)
        and not families & {r["family"] for r in changed["history"]},
        "training and probe families intersect",
    )
    result = paired(registry, observations, [control, "teacher"], mode)
    require(
        len(retention) == 118
        and len(unique(retention, lambda r: (r["id"], r["task"]))) == 118
        and {t: sum(r["task"] == t for r in retention) for t in TASKS} == dict.fromkeys(TASKS, 59)
        and len({r["id"] for r in retention}) == 59
        and all(type(r[a]) is bool for a in (control, "teacher") for r in retention),
        "incomplete retention inventory",
    )
    retain = sum(int(r["teacher"]) - int(r[control]) for r in retention)
    by_id = {r["id"]: r for r in registry}
    groups = defaultdict(list)
    for r in result["units"]:
        groups[by_id[r["id"]].get("utility_stratum", "overall")].append(r["delta"])
    return dict(
        control=control,
        checkpoints={
            control: hard["selected_checkpoint"]["sha256"],
            "teacher": changed["selected_checkpoint"]["sha256"],
        },
        denominator=result["registered"],
        repairs=result["cells"]["repair"],
        regressions=result["cells"]["regression"],
        retention_correct={a: sum(r[a] for r in retention) for a in (control, "teacher")},
        retention_n=len(retention),
        paired_gain=result["delta"],
        families=sorted(families),
        retention_delta=retain,
        retention=retention,
        utility={k: sum(v) / len(v) for k, v in groups.items()},
        comparison=result,
        source_fork=hard["fork"]["sha256"],
        seed=hard["seed"],
    )


PROBE_POLICY = "teacher-v2-all-three-paired-retention118"
CONTROLS = ("hard", "smooth", "remap")


def teacher_value(evidence, collection, retention_digest):
    branches = (*CONTROLS, "teacher")
    receipts, reg = evidence["receipts"], evidence["registry"]
    observed, retained = evidence["observations"], evidence["retention"]
    missing = set(branches) - {r["arm"] for r in observed}
    if missing:
        return dict(
            policy=PROBE_POLICY,
            advance=False,
            reasons={a: ["missing observations"] for a in sorted(missing)},
        )
    require(
        set(receipts) == set(branches) == {r["arm"] for r in observed} and evidence["kind"] == "synthetic",
        "unregistered teacher probe controls or paired endpoint",
    )
    if not all(r.get("id") is not None and r.get("task") in TASKS and r.get("image_sha") for r in retained) or (
        digest(sorted((r["id"], r["task"], r["image_sha"]) for r in retained)) != retention_digest
    ):
        return dict(
            policy=PROBE_POLICY,
            advance=False,
            reasons={a: ["different historical retention population"] for a in CONTROLS},
        )
    comparisons, reasons = {}, {}
    for a in CONTROLS:
        try:
            comparisons[a] = probe_value(
                receipts[a],
                receipts["teacher"],
                reg,
                [r for r in observed if r["arm"] in (a, "teacher")],
                retained,
                "synthetic",
                collection,
                a,
            )
        except (KeyError, ValueError) as exc:
            reasons[a] = [str(exc)]
    if reasons:
        return dict(policy=PROBE_POLICY, advance=False, reasons=reasons, comparisons=comparisons)
    for a, result in comparisons.items():
        failed = []
        if result["paired_gain"] <= 0:
            failed.append("no_strict_paired_gain")
        if result["retention_delta"] < 0:
            failed.append("retention_regression")
        if failed:
            reasons[a] = failed
    pixels = {(r["id"], r["view"]): r["image_sha"] for r in observed if r["arm"] == "teacher"}
    return dict(
        comparisons["hard"],
        comparisons=comparisons,
        policy=PROBE_POLICY,
        evidence=evidence,
        evidence_sha256=digest(evidence),
        collection_sha256=collection["collection_digest"],
        population_sha256=digest([reg, sorted(pixels.items()), retention_digest]),
        advance=not reasons,
        reasons=reasons,
    )


def verify_teacher_value(value, collection, retention_digest, fork, seed):
    require(
        value.get("policy") == PROBE_POLICY
        and value.get("evidence")
        and value.get("evidence_sha256") == digest(value["evidence"]),
        "missing or changed probe evidence",
    )
    replay = teacher_value(value["evidence"], collection, retention_digest)
    require(
        digest(replay) == digest(value) and replay["source_fork"] == fork and replay["seed"] == seed,
        "different probe evidence, fork or seed",
    )
    require(replay["advance"], "teacher utility gate closed: " + ", ".join(replay["reasons"]))
    return replay


def verify_training_evidence(result, collection=None):
    require(result["seed"] in (17, 37) and result["updates"] == 32, "incomplete fitted branch")
    order = result["order"]
    cursor = result["origin_cursor"]
    require(len(order) == len(set(order)) == 32 and 0 <= cursor < 32, "wrong training order")
    order = order[cursor:] + order[:cursor]
    alloc = unique(result["allocation"], lambda r: r["id"])
    cfg = result["loss"]
    count = {"full": 8, "uniform": 2, "utility": 2, "state": 2, "none": 0}[cfg["allocation"]]
    hist = result["history"]
    require(len(hist) == 32 and set(alloc) == set(order), "incomplete target accounting")
    targets = []
    target_rows = {}
    if cfg["target"] == "teacher":
        require(
            collection
            and collection.get("collection_digest") == cfg["collection_digest"]
            and digest({k: v for k, v in collection.items() if k != "collection_digest"})
            == cfg["collection_digest"],
            "receipt does not match the F13 handoff",
        )
        target_rows = collection["targets"]
        require(set(target_rows) == set(order), "teacher handoff uses different parents")
    for j, row in enumerate(hist):
        a = alloc[order[j]]
        require(
            row["id"] == order[j]
            and row["step"] == j + 1
            and a["block"] == j // 8
            and a["selected"] == (a["rank"] < count),
            "training cursor or allocation differs",
        )
        used = cfg["target"] == "teacher" and a["selected"]
        require(bool(row["target_id"]) == used, "selected and consumed targets differ")
        if used:
            target = row["target_id"]
            require(
                len(target) == 2
                and all(target)
                and row["consumed_queries"] == [target]
                and row["disposition"] == "reused"
                and len(row["target_digest"]) == 64,
                "unlinked consumed target",
            )
            source = target_rows[row["id"]]
            require(
                target == [source["collection"], source["query_id"]]
                and row["target_digest"] == source["response_digest"],
                "training target differs from verified teacher response",
            )
            targets.append(tuple(target))
    require(
        all(sorted(a["rank"] for a in alloc.values() if a["block"] == b) == list(range(8)) for b in range(4))
        and len(set(targets)) == len(targets),
        "unmatched per-block teacher budget",
    )
    return dict(used_targets=targets, consumptions=len(targets), unique_targets=len(set(targets)))


def transcription_error(before, after):
    a, b = normalized(before), normalized(after)
    if a == b:
        return "match"
    if a and b.endswith(a):
        return "missing_prefix"
    if a and len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1:
        return "character_confusion"
    return "full_label_mismatch"


def region_coverage(box, truth, foreign):
    def area(b):
        return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    def overlap(a, b):
        return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])

    target = sum(map(area, truth))
    return dict(
        retained=sum(overlap(box, b) for b in truth) / target if target else None,
        foreign_pixels=sum(overlap(box, b) for b in foreign),
    )


def diagnose_reader(rows, columns, column):
    from .reading import extrema, table_answers

    charts = defaultdict(list)
    for row in rows:
        charts[row["id"]].append(row)
    require(set(charts) == set(columns), "verified columns and reader inventory differ")
    output = []
    for ident, group in charts.items():
        key = columns[ident]
        table = group[0]["table"]
        require(
            all(q["table"] == table and q.get("image_sha") == group[0].get("image_sha") for q in group),
            "different tables or pixels in one reader comparison",
        )
        if key.get("image_sha"):
            require(key["image_sha"] == group[0]["image_sha"], "verified regions use different pixels")
        if not table:
            states = {q["status"] for q in group}
            require(
                states <= {"no_four_boxes", "chart_failure", "unavailable"}, "unexpected missing slot table"
            )
            output.append(
                dict(
                    id=ident,
                    image_only=["", ""],
                    one_column=None,
                    slots=[],
                    reason="bar_detection" if states == {"no_four_boxes"} else "unavailable",
                    statuses=sorted(states),
                )
            )
            continue
        substituted = table_answers(table, (column, key[column]))
        regions = []
        for cell in table:
            i = cell["slot"]
            item = dict(slot=i)
            if "text" in key:
                item["transcription_error"] = transcription_error(cell["text"], key["text"][i])
            if "annotations" in key:
                ann = key["annotations"][i]
                item.update(region_coverage(cell["bounds"], ann["target"], ann["foreign"]))
            if key.get("render_clipped_slots") and i in key["render_clipped_slots"]:
                reason = "rendering"
            elif item.get("retained") is not None and item["retained"] < 1:
                reason = "crop_truncation"
            elif item.get("foreign_pixels", 0):
                reason = "foreign_text_in_crop"
            elif cell.get("status") == "ocr_failure":
                reason = "ocr_failure"
            elif item.get("transcription_error") == "match":
                reason = "match"
            elif item.get("retained") == 1 and item.get("transcription_error"):
                reason = "character_recognition"
            else:
                reason = "unknown"
            item["earliest_evidence"] = reason
            regions.append(item)
        slots = extrema([r["length"] for r in table])
        output.append(
            dict(
                id=ident,
                image_only=table_answers(table),
                one_column=substituted,
                slots=regions,
                extrema=[
                    dict(task=t, slot=i, reason="pixel_tie" if i < 0 else regions[i]["earliest_evidence"])
                    for t, i in zip(TASKS, slots)
                ],
            )
        )
    return dict(diagnostic=output)


def binding_gain(registry, base, candidate, ret_base, ret_candidate, arm, seed):
    """Join paired development outputs and all registered retention responses for one matched seed."""
    require(
        registry and all(r["role"] == "heldout_development" and len(r["views"]) == 2 for r in registry),
        "missing independent paired geometry",
    )
    require(
        seed in (17, 37) and all(a not in ("gold_slot_diagnostic", "open") for a in arm.values()),
        "unregistered student seed or diagnostic decoder",
    )
    identities = {}
    observations = []
    pixels = {}
    for tag, rows, retained in (("base", base, ret_base), ("candidate", candidate, ret_candidate)):
        selected = [r for r in rows if r["arm"] == arm[tag]]
        require(selected and retained, "missing fitted evaluation evidence")
        identity = selected[0].get("evaluation")
        require(
            identity
            and all(r.get("evaluation") == identity for r in [*selected, *retained])
            and all(r.get("alphabet") in ("four_choice", "permutation") for r in selected)
            and all(r.get("alphabet") == "four_choice" for r in retained)
            and identity["model"]
            and identity["processor"],
            "mixed or unbound evaluation identity",
        )
        require(
            (tag == "base" and identity["arm"] == "native" and identity["checkpoint"] is None)
            or (identity["seed"] == seed and identity["step"] == 32 and identity["checkpoint"]),
            "evaluation checkpoint does not match evidence seed",
        )
        identities[tag] = identity
        for r in selected:
            k = r["id"], r["view"]
            require(pixels.setdefault(k, r["image_sha"]) == r["image_sha"], "development pixels differ")
        observations.extend(dict(r, arm=tag) for r in rows if r["arm"] == arm[tag])
    owners = {}
    require(
        all(sha and owners.setdefault(sha, i) == i for (i, _), sha in pixels.items()),
        "same development pixels counted under multiple parents",
    )
    complete_inventory(registry, observations, ["base", "candidate"])
    require(
        all(identities["base"][k] == identities["candidate"][k] for k in ("model", "processor")),
        "unmatched student backbone",
    )
    result = paired(registry, observations, ["base", "candidate"], "synthetic", seed=seed)
    changed = {r["id"] for r in registry if r["kind"] == "relabel"}
    changed_rows = [r for r in result["units"] if r["id"] in changed]
    require(changed_rows, "missing counterfactual relabel pairs")
    r0 = unique(ret_base, lambda r: (r["id"], r["task"]))
    r1 = unique(ret_candidate, lambda r: (r["id"], r["task"]))
    require(
        len(r0) == 118
        and r0.keys() == r1.keys()
        and all(t in TASKS and all((i, task) in r0 for task in TASKS) for i, t in r0)
        and all(r0[k]["image_sha"] == r1[k]["image_sha"] for k in r0)
        and all(
            type(r["correct"]) is bool and (not r["correct"] or r["status"] == "completed")
            for r in [*ret_base, *ret_candidate]
        ),
        "mismatched four-choice retention cohort",
    )
    events = [
        dict(id=i, task=t, image_sha=r0[i, t]["image_sha"], base=r0[i, t]["correct"], candidate=r1[i, t]["correct"])
        for i, t in sorted(r0)
    ]
    return dict(
        seed=seed,
        heldout_paired_gain=result["delta"],
        candidate_checkpoint=identities["candidate"]["checkpoint"],
        comparison_arms={tag: [identities[tag]["arm"], arm[tag]] for tag in identities},
        evidence_population=digest(
            [
                sorted(registry, key=lambda r: r["id"]),
                sorted(pixels.items()),
                [(k, r0[k]["image_sha"]) for k in sorted(r0)],
            ]
        ),
        evaluations=identities,
        changed_labels_gain=sum(r["delta"] for r in changed_rows) / len(changed_rows),
        retention_n=len(events),
        retention_gain=sum(int(r["candidate"]) - int(r["base"]) for r in events),
        retention=events,
        comparison=result,
    )
