"""Publisher enrollment and double-blind transcription. No OCR or model import."""

from collections import Counter, defaultdict
from itertools import zip_longest
from math import isfinite
from pathlib import Path

from .core import TASKS, digest, normalized, require, unique, file_hash, read

IDENTITIES = ("parent", "original_sha", "pixel_sha", "semantic_id")
ROLES = {"exposed", "prospective", "final"}


def native_raster(row):
    source = row.get("original") or row.get("raster")
    formats = {str(row.get("modality", "")).lower().lstrip("."), str(row.get("format", "")).lower()}
    if source:
        formats.add(Path(source).suffix.lower().lstrip("."))
    return bool(row.get("raster") or formats & {"png", "jpg", "jpeg", "raster", "image/png", "image/jpeg"})


def consistent_origin(prior, current):
    def preserved(field):
        old = prior.get(field)
        return current.get(field) == old or (prior["status"] == "deferred" and not old)

    return all(preserved(k) for k in (*IDENTITIES, "series", "wave")) and all(
        set(prior.get(k, [])) <= set(current.get(k, [])) for k in ("family_ids", "siblings")
    )


def enroll(candidates, previous, reserved, seed=20261127, target=100, historical_aliases=()):
    """Admit unseen observations only. Prior receipts, including deferrals, remain in the ledger."""
    prior = list(previous)
    accepted = [r for r in prior if r["status"] == "admitted"]
    old = unique(prior, lambda r: r["id"])
    series_roles = {}
    seen = set()
    excluded_prior = {tuple(item) for item in historical_aliases}

    def aliases(r):
        return {(k, r[k]) for k in IDENTITIES} | {("parent", v) for v in r.get("siblings", [])}

    lineage_roles = {}

    def families(r):
        return {("series", r["series"])} | {("family", v) for v in r.get("family_ids", [])}

    def register(r):
        keys = aliases(r)
        require(r["wave"] in ROLES and not seen.intersection(keys), "duplicate admitted lineage")
        require(series_roles.setdefault(r["series"], r["wave"]) == r["wave"], "series crosses roles")
        require((r["series"] in reserved) == (r["wave"] == "final"), "final series reservation mismatch")
        for family in families(r):
            require(lineage_roles.setdefault(family, r["wave"]) == r["wave"], "origin family crosses split")
        seen.update(keys)

    for r in accepted:
        register(r)
    require(len(accepted) <= target, "prior admissions exceed target")
    retries = {}
    buckets = defaultdict(list)
    candidates = unique(candidates, lambda r: r["id"])
    for r in candidates.values():
        # New native admissions can be deduplicated before consuming the 57 prospective places.
        source = r.get("original") or r.get("raster")
        if r.get("accessible") and source and native_raster(r):
            if Path(source).is_file():
                from .adapters import image_file
                from .render import pixel_hash

                rgb = pixel_hash(image_file(dict(image=source, image_sha=r["original_sha"])))
                r = dict(r, pixel_sha=rgb)
            else:
                r = dict(r, accessible=False)

        require(
            not ({"gold", "answers", "ocr", "expected", "source_text"} & r.keys()),
            "recruitment requires blind metadata",
        )
        if r["id"] in old:
            require(
                consistent_origin(old[r["id"]], r),
                "candidate identity changed",
            )
            if old[r["id"]]["status"] != "deferred" or not r.get("reconsider"):
                continue
            retries[r["id"]] = old[r["id"]]
        buckets[r["series"]].append(r)
    order = sorted(buckets, key=lambda k: digest([seed, k]))
    queues = [sorted(buckets[k], key=lambda r: digest([seed, r["id"]])) for k in order]
    ledger = [r for r in prior if r["id"] not in retries]
    for turn in zip_longest(*queues):
        for r in filter(None, turn):
            reason = "eligible"
            status = "admitted"
            if r["series"] in reserved or r["wave"] == "final":
                status, reason = "deferred", "reserved_series"
            elif not r["accessible"]:
                status, reason = "deferred", "source_unavailable"
            elif r["wave"] != "prospective":
                status, reason = "excluded", "unexpected_wave"
            elif not all(r.get(k) for k in IDENTITIES) or not r.get("series"):
                status, reason = "deferred", "missing_lineage"
            elif aliases(r) & (seen | excluded_prior) or any(
                lineage_roles.get(f, r["wave"]) != r["wave"] for f in families(r)
            ):
                status, reason = "excluded", "duplicate_or_sibling_crossing"
            elif not (
                r["language"] == "en"
                and r["standalone"]
                and r["common_scale"]
                and r["labeled"]
                and len(r["magnitudes"]) == 4
                and all(isfinite(v) and v > 0 for v in r["magnitudes"])
                and all(r["magnitudes"].count(f(r["magnitudes"])) == 1 for f in (min, max))
            ):
                status, reason = "excluded", "figure_criteria"
            elif len(accepted) >= target:
                status, reason = "deferred", "capacity"
            else:
                register(r)
                accepted.append(r)
            record = dict(r, status=status, reason=reason)
            if r["id"] in retries:
                old_row = retries[r["id"]]
                record["prior_dispositions"] = [
                    *old_row.get("prior_dispositions", []),
                    [old_row["status"], old_row["reason"]],
                ]
            ledger.append(record)
    return dict(
        ledger=ledger,
        admitted=[r["id"] for r in accepted],
        counts=dict(Counter(r["status"] for r in ledger)),
        accessible=sum(bool(r.get("accessible")) for r in ledger),
        received=len(ledger),
    )


def pair_renders(rows):
    cases = defaultdict(dict)
    for r in rows:
        key = r["id"], r["task"]
        # Historical comparison consumers use the short key even for current receipts.
        condition = "font" if render_condition(r["condition"]) == "publisher-font" else "initial"
        require(r["task"] in TASKS and condition not in cases[key], "duplicate render/task")
        cases[key][condition] = r
    for chart, _ in cases:
        for t in TASKS:
            require(set(cases.get((chart, t), {})) == {"initial", "font"}, "missing paired render")
            left, right = cases[chart, t].values()
            require(left["original_sha"] == right["original_sha"], "changed original across render arms")
    return cases


def annotation_queue(rows, seed=20261127):
    index = unique(rows, lambda r: (r["id"], r["task"]))
    reasons = defaultdict(set)
    for k, r in index.items():
        reasons[k].update(x for x in ("suffix", "font_regression", "missed_wrong", "blank") if r.get(x))
    controls = [r for r in rows if r.get("correct_control")]
    matches_log = []
    for k in sorted(k for k in index if reasons[k]):
        r = index[k]
        matches = [
            v
            for v in controls
            if (v["series"], v["orientation"], v["length_bin"])
            == (r["series"], r["orientation"], r["length_bin"])
            and not reasons[v["id"], v["task"]]
        ]
        if matches:
            c = min(matches, key=lambda v: digest([seed, k, v["id"], v["task"]]))
            reasons[c["id"], c["task"]].add("matched_control")
        matches_log.append(
            dict(
                id=k[0],
                task=k[1],
                control=[c["id"], c["task"]] if matches else None,
                status="matched" if matches else "no_unused_matched_control",
            )
        )
    selected = [(k, sorted(why)) for k, why in reasons.items() if why]
    return dict(
        blind=[
            {field: index[k][field] for field in ("id", "task", "image", "image_sha", "crop")}
            for k, _ in selected
        ],
        audit=[dict(id=k[0], task=k[1], reasons=w) for k, w in selected],
        control_matches=matches_log,
    )


def adjudicate(queue, submissions, decisions):
    keys = unique(queue, lambda r: (r["id"], r["task"]))
    reports = defaultdict(list)
    for r in submissions:
        k = r["id"], r["task"]
        require(
            k in keys
            and isinstance(r["reader"], str)
            and r["reader"].strip()
            and r["reader"] not in [a["reader"] for a in reports[k]],
            "unexpected or repeated reader",
        )
        require(
            r["visibility"] in ("full", "partial", "unreadable")
            and r["crop_visibility"] in ("full", "partial", "unreadable")
            and "uncertain" in r
            and "text" in r
            and r["slot"] in (-1, 0, 1, 2, 3),
            "incomplete transcription",
        )
        reports[k].append(r)
    adjudicators = unique(decisions, lambda r: (r["id"], r["task"]))
    require(adjudicators.keys() <= keys.keys(), "unmatched adjudication")
    out = []
    for k in keys:
        records = reports[k]
        require(len(records) <= 2, "expected two independent readers")
        fields = ("text", "slot", "visibility", "crop_visibility", "uncertain")
        selected = records[0] if records else {}
        state = "provisional"
        closure = adjudicators.get(k, {})
        if closure.get("disposition") in ("unresolved", "reader_unavailable"):
            require(
                isinstance(closure.get("reason"), str) and closure["reason"].strip(),
                "blind closure requires a reason",
            )
            if closure["disposition"] == "unresolved":
                require(
                    len(records) == 2 and any(records[0][f] != records[1][f] for f in fields),
                    "unresolved closure needs two disagreeing readers",
                )
                state = "closed_unresolved"
            else:
                require(len(records) < 2, "both independent reports already exist")
                state = "closed_provisional"
            selected = closure
        elif len(records) == 2:
            if all(records[0][f] == records[1][f] for f in fields):
                state = "agreed"
            elif k in adjudicators:
                selected = adjudicators[k]
                require(
                    bool(selected.get("reason")) and all(f in selected for f in fields),
                    "missing adjudication",
                )
                state = "adjudicated"
            else:
                state = "unresolved"
                selected = dict(
                    selected,
                    reason="independent transcriptions disagree",
                    disputed=[f for f in fields if records[0][f] != records[1][f]],
                )
        require(
            k not in adjudicators or state in ("adjudicated", "closed_unresolved", "closed_provisional"),
            "unexpected adjudication",
        )
        if state == "adjudicated":
            require(
                selected["visibility"] in ("full", "partial", "unreadable")
                and selected["crop_visibility"] in ("full", "partial", "unreadable")
                and selected["slot"] in (-1, 0, 1, 2, 3)
                and isinstance(selected["text"], str),
                "invalid adjudicated transcription",
            )
        out.append(
            dict(
                id=k[0],
                task=k[1],
                image_sha=keys[k]["image_sha"],
                state=state,
                records=records,
                decision=selected,
            )
        )
    return out


def closed_reviews(queue, annotations):
    """Replay the two blind reports and any adjudication before the scoring key can be opened."""
    records = [record for row in annotations for record in row["records"]]
    decisions = [
        row["decision"]
        for row in annotations
        if row["state"] in ("adjudicated", "closed_provisional", "closed_unresolved")
    ]
    expected = adjudicate(queue, records, decisions)
    keys = lambda row: (row["id"], row["task"])
    require(
        expected
        and unique(annotations, keys) == unique(expected, keys)
        and all(
            row["state"] in ("agreed", "adjudicated", "closed_unresolved", "closed_provisional")
            for row in expected
        ),
        "close blind adjudication before opening source key",
    )


def visible_scores(adjudicated, predictions, source_key, registry=None):
    indexed = unique(adjudicated, lambda r: (r["id"], r["task"]))
    gold = unique(source_key, lambda r: (r["id"], r["task"]))
    expected = (
        set(indexed)
        if registry is None
        else {(i, t) for i in unique(registry, lambda r: r["id"]) for t in TASKS}
    )
    require(
        expected == set(gold) and indexed.keys() <= expected, "source key differs from registered population"
    )
    preds = unique(predictions, lambda r: (r["id"], r["task"]))
    out = []
    require(preds.keys() <= expected, "unexpected prediction")
    for k in sorted(expected):
        row = indexed.get(k, dict(state="not_reviewed", decision={}))
        record = preds.get(k, {})
        answer = record.get("answer", record.get("prediction", "")) or ""
        status = record.get("status", "completed" if record else "pending")
        if status not in ("completed", "answered", "kept", "text"):
            answer = ""
        if row.get("image_sha") and record.get("image_sha"):
            require(
                row["image_sha"] == record["image_sha"], "blind review and prediction use different pixels"
            )
        resolved = row["state"] in ("agreed", "adjudicated") and row["decision"]["visibility"] != "unreadable"
        categories = gold[k]["categories"]
        hits = [
            i for i, c in enumerate(categories) if normalized(c) == normalized(answer) and normalized(answer)
        ]
        out.append(
            dict(
                id=k[0],
                task=k[1],
                state=row["state"],
                status=status,
                answerable=resolved,
                source_correct=bool(normalized(answer) and normalized(answer) == normalized(gold[k]["text"])),
                source_verbatim=bool(answer and answer == gold[k]["text"]),
                visible_verbatim=bool(resolved and answer and answer == row["decision"]["text"]),
                visible_correct=bool(
                    resolved
                    and normalized(answer)
                    and normalized(answer) == normalized(row["decision"]["text"])
                ),
                category_correct=len(hits) == 1 and hits[0] == gold[k]["slot"],
                ambiguous=len(hits) != 1,
            )
        )
    readable = [r for r in out if r["answerable"]]

    def endpoint(rows, field):
        return dict(
            correct=sum(r[field] for r in rows),
            denominator=len(rows),
            rate=sum(r[field] for r in rows) / len(rows) if rows else None,
        )

    return dict(
        rows=out,
        registered=len(out),
        readable=len(readable),
        coverage=len(readable) / len(out) if out else None,
        source=endpoint(out, "source_correct"),
        category=endpoint(out, "category_correct"),
        visible_all=endpoint(out, "visible_correct"),
        visible_readable=endpoint(readable, "visible_correct"),
    )


def render_condition(name):
    require(name in ("initial", "font", "publisher-font"), "unknown publisher render condition")
    return "publisher-font" if name == "font" else name


def source_aliases(row):
    aliases = set()
    for kind, fields in (
        ("file", ("original_sha", "image_sha", "initial_image_sha", "duplicate_image_sha")),
        ("pixels", ("pixel_sha", "initial_pixel_sha", "duplicate_pixel_sha")),
        ("parent", ("parent",)),
        ("semantic", ("semantic_id",)),
    ):
        aliases.update((kind, row[k]) for k in fields if row.get(k))
    return aliases | {("parent", p) for p in row.get("siblings", [])}


def selected_image(row, receipt, condition):
    from .adapters import image_file
    from .render import pixel_hash

    native = native_raster(row)
    if native and (condition == "publisher-font" or not row.get("image_sha") and not receipt):
        source = row.get("original") or row.get("raster") or (receipt or {}).get("original")
        if (not source or not Path(source).is_file()) and receipt and receipt.get("image_sha") == row["original_sha"]:
            source = receipt["image"]
        if not source and row.get("image_sha") == row.get("original_sha"):
            source = row.get("image")
        if not source or not Path(source).is_file():
            return None, "missing_native_original"
        selected = dict(image=source, image_sha=row["original_sha"])
    else:
        selected = receipt
        if not selected and condition == "initial" and row.get("image_sha"):
            selected = row
        if not selected and condition == "publisher-font" and row.get("archived_render_manifest"):
            spec = row["archived_render_manifest"]
            require(file_hash(spec["path"]) == spec["sha256"], "archived render manifest changed")
            archive = read(spec["path"])
            old = unique(archive["inputs"], lambda x: x["id"]).get(row["id"])
            if old:
                require(
                    old["original_image_sha256"] == row["image_sha"] and archive["fonts"],
                    "archived font render differs from initial",
                )
                initial = image_file(row)
                selected = dict(
                    image=str(Path(spec["path"]).parent / "inputs" / (row["id"] + ".png")),
                    image_sha=old["image_sha256"],
                    original_sha=row["original_sha"],
                    revision=row["revision"],
                    fonts=archive["fonts"],
                    viewport=list(initial.size),
                    renderer="archived-font",
                    status="rendered",
                )
        if not selected or selected.get("status") not in ("rendered", "admitted"):
            return None, (selected or {}).get("reason", "missing_" + condition + "_render")
        require(selected.get("original_sha") == row["original_sha"], "render belongs to another original")
        original = row.get("original") or row.get("svg") or selected.get("original")
        if not native and original:
            if not Path(original).is_file():
                return None, "missing_svg_original"
            require(file_hash(original) == row["original_sha"], "publisher SVG original digest differs")
        if condition == "publisher-font":
            if receipt:
                require(receipt.get("pixel_sha"), "missing publisher render pixel digest")
            require(
                selected.get("revision")
                and selected.get("viewport")
                and selected.get("renderer")
                and selected.get("fonts")
                and all(f.get("sha256") for f in selected["fonts"])
                and selected["revision"] == row.get("revision", selected["revision"])
                and selected["viewport"] == row.get("viewport", selected["viewport"])
                and (
                    not row.get("fonts")
                    or [f["sha256"] for f in selected["fonts"]] == [f["sha256"] for f in row["fonts"]]
                ),
                "unverified publisher font/viewport",
            )
    if not Path(selected["image"]).is_file():
        return None, "missing_selected_image"
    im = image_file(selected)
    px = pixel_hash(im)
    require(
        selected.get("pixel_sha", px) == px and selected.get("viewport", list(im.size)) == list(im.size),
        "selected pixels/viewport differ from render receipt",
    )
    return dict(image=selected["image"], image_sha=selected["image_sha"], pixel_sha=px), None


def inference_manifest(ledger, renders, condition="publisher-font"):
    condition = render_condition(condition)
    images = unique(renders, lambda r: (r["id"], render_condition(r["condition"])))
    accepted = [r for r in ledger if r["status"] == "admitted"]
    require(
        not {i for i, c in images if c == condition} - {r["id"] for r in accepted},
        "render for non-admitted chart",
    )
    blind, registry, cohort = [], [], []
    owners = {}
    for r in accepted:
        selected, reason = selected_image(r, images.get((r["id"], condition)), condition)
        initial = None
        if condition == "initial":
            initial = selected
        elif (r["id"], "initial") in images or (r.get("image") and r.get("image_sha")):
            initial, _ = selected_image(r, images.get((r["id"], "initial")), "initial")
        elif native_raster(r):
            initial = selected
        if initial and r.get("image_sha"):
            require(initial["image_sha"] == r["image_sha"], "initial render differs from registered image")
        role = "development" if r["wave"] == "exposed" else r["wave"]
        record = dict(
            id=r["id"],
            parent=r["parent"],
            group=r["series"],
            wave=r["wave"],
            role=role,
            views=[0],
            original_sha=r.get("original_sha"),
            semantic_id=r.get("semantic_id"),
            initial_pixel_sha=initial["pixel_sha"] if initial else r.get("pixel_sha"),
            initial_image_sha=initial["image_sha"] if initial else r.get("image_sha"),
            condition=condition,
            siblings=r.get("siblings", []),
            family_ids=r.get("family_ids", []),
            platform=r.get("platform"),
            orientation=r["orientation"],
            modality=r.get("modality"),
            readable=False,
        )
        hashes = (
            dict(image_sha=None, pixel_sha=None)
            if not selected
            else {k: selected[k] for k in ("image_sha", "pixel_sha")}
        )
        aliases = source_aliases(dict(record, **hashes))
        overlap = sorted(aliases & owners.keys())
        if overlap:
            record.update(
                duplicate_of=owners[overlap[0]],
                conflicting_aliases=overlap,
                duplicate_pixel_sha=hashes["pixel_sha"],
                duplicate_image_sha=hashes["image_sha"],
            )
            selected, reason = None, "duplicate_registered_source"
        for alias in aliases:
            owners.setdefault(alias, r["id"])
        chosen = selected or dict(image=None, image_sha=None, pixel_sha=None)
        common = dict(
            id=r["id"],
            role=role,
            parent=r["parent"],
            series=r["series"],
            wave=r["wave"],
            orientation=r["orientation"],
            original_sha=r.get("original_sha"),
            semantic_id=r.get("semantic_id"),
            condition=condition,
            siblings=record["siblings"],
            family_ids=record["family_ids"],
            initial_pixel_sha=record["initial_pixel_sha"],
            initial_image_sha=record["initial_image_sha"],
        )
        blind.append(dict(common, **chosen, availability="unavailable" if reason else "ready"))
        record.update(
            image_sha=chosen["image_sha"],
            pixel_sha=chosen["pixel_sha"],
            status="unavailable" if reason else "ready",
            reason=reason,
        )
        registry.append(record)
        cohort.append(
            dict(
                r,
                initial_image=initial["image"] if initial else r.get("image"),
                **{
                    k: record[k]
                    for k in (
                        "condition",
                        "initial_pixel_sha",
                        "initial_image_sha",
                        "image_sha",
                        "pixel_sha",
                    )
                },
                image=chosen["image"],
                availability=record["status"],
                selection_reason=reason,
                duplicate_of=record.get("duplicate_of"),
            )
        )
    return dict(
        registry=registry, inference=blind, cohort=cohort, received=len(ledger), registered=len(accepted)
    )


def continue_ledger(current, previous, campaign):
    """Find completed enrollments in the campaign output directory and reject a diverging history."""
    from . import contracts
    from .core import read

    candidates = [previous]
    for protocol in current.parent.glob("*/protocol.json"):
        directory = protocol.parent
        if directory == current:
            continue
        ident = read(protocol)
        if (ident.get("package"), ident.get("action")) != ("p1", "enroll"):
            continue
        if ident["config"].get("campaign", "publisher-100-v1") != campaign:
            continue
        summary = directory / "summary.json"
        require(summary.exists(), f"resume incomplete enrollment at {directory}")
        contracts.verify(directory, read(summary))
        candidates.append(read(directory / "operation.json")["ledger"])

    def extends(later, earlier):
        index = unique(later, lambda r: r["id"])
        for old in earlier:
            current = index.get(old["id"])
            if current == old:
                continue
            if not current or old["status"] != "deferred":
                return False
            if not consistent_origin(old, current):
                return False
            prefix = [*old.get("prior_dispositions", []), [old["status"], old["reason"]]]
            if current.get("prior_dispositions", [])[: len(prefix)] != prefix:
                return False
        return True

    for latest in candidates:
        if all(extends(latest, snapshot) for snapshot in candidates):
            return latest
    raise ValueError("divergent publisher ledgers")
