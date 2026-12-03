"""Image-only reading arms. Source keys and verified table columns enter diagnostic scoring separately."""

from math import isfinite
from statistics import median
import subprocess

from .core import TASKS, normalized, require, settings, digest

ARMS = ("incumbent", "fixed", "asymmetric", "shrink", "bounded", "signed", "reread", "geometry", "fitted")


def windows(size, boxes, direction):
    w, h = size
    vertical = direction == "v_bar"
    centre = [(b[0] + b[2]) / 2 if vertical else (b[1] + b[3]) / 2 for b in boxes]
    step = median(b - a for a, b in zip(centre, centre[1:]))
    edges = [
        max(0, centre[0] - 0.52 * step),
        *[(a + b) / 2 for a, b in zip(centre, centre[1:])],
        min(w if vertical else h, centre[-1] + 0.52 * step),
    ]
    base = median(b[3] if vertical else b[0] for b in boxes)
    for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
        lower = lo if i else 0
        upper = hi if i < 3 else (w if vertical else h)
        if vertical:
            box = (lo, base + 1, hi, min(h, base + h * 0.21))
            bounds = (lower, base + 1, upper, h)
        else:
            box = (max(0, base - w * 0.36), lo, base - 1, hi)
            bounds = (0, lower, base - 1, upper)
        yield tuple(map(round, box)), tuple(map(round, bounds))


def adjust(box, limits, target, glyph, arm, padding, correction=None):
    require(arm in ARMS and padding in settings()["ocr"]["padding"] and glyph >= 1, "unsupported crop policy")
    require(
        all(limits[k] <= box[k] for k in (0, 1)) and all(box[k] <= limits[k] for k in (2, 3)),
        "crop outside slot",
    )
    if arm in ("incumbent", "reread", "geometry"):
        return box
    out = []
    for i, edge in enumerate(box):
        sign = (-1, -1, 1, 1)[i]
        delta = (target[i] - edge) * sign
        grow = min(glyph, max(0, delta) + padding * glyph) if delta >= -1 else 0
        trim = max(-glyph, min(0, delta - padding * glyph))
        if arm == "fixed":
            move = padding * glyph
        elif arm == "asymmetric":
            move = grow
        elif arm == "shrink":
            move = trim
        elif arm == "bounded":
            observed = (correction[i] - edge) * sign if correction is not None else delta
            move = max(0, min(grow, observed + padding * glyph))
        else:
            move = min(
                glyph * settings()["ocr"]["asymmetric_cap"],
                max(-glyph * settings()["ocr"]["asymmetric_cap"], delta + padding * glyph),
            )
        x = round(edge + sign * move)
        out.append(max(limits[i], x) if sign < 0 else min(limits[i], x))
    return tuple(out) if out[2] > out[0] and out[3] > out[1] else box


def ink_target(image, box, limits, words=()):
    import numpy as np
    from scipy import ndimage

    if limits[0] >= limits[2] or limits[1] >= limits[3]:
        return box, 1
    mask = np.asarray(image.crop(limits).convert("L")) < 165
    labels, _ = ndimage.label(mask)
    parts = []
    for sl in ndimage.find_objects(labels):
        if sl is None:
            continue
        y, x = sl
        b = (limits[0] + x.start, limits[1] + y.start, limits[0] + x.stop, limits[1] + y.stop)
        if 2 <= y.stop - y.start <= max(8, (limits[3] - limits[1]) * 0.8) and 1 <= x.stop - x.start <= max(
            8, (limits[2] - limits[0]) * 0.6
        ):
            parts.append(b)
    # Whole word boxes can recover a separated prefix. Never cross a neighbor's midpoint.
    parts.extend(
        w
        for w in words
        if w[0] >= limits[0] and w[1] >= limits[1] and w[2] <= limits[2] and w[3] <= limits[3]
    )
    inside = [b for b in parts if b[0] < box[2] and b[2] > box[0] and b[1] < box[3] and b[3] > box[1]]
    if not inside:
        return box, 1
    height = median(b[3] - b[1] for b in inside)
    # Select the line nearest the center of the incumbent band, allowing connected adjacent glyphs.
    center = median((b[1] + b[3]) / 2 for b in inside)
    candidates = [
        b
        for b in parts
        if abs((b[1] + b[3]) / 2 - center) <= height and b[0] <= box[2] + height and b[2] >= box[0] - height
    ]
    if not candidates:
        return box, height
    return (
        min(b[0] for b in candidates),
        min(b[1] for b in candidates),
        max(b[2] for b in candidates),
        max(b[3] for b in candidates),
    ), height


def fit_source(row):
    series = row.get("series", row.get("group"))
    require(row.get("group", series) == series, "conflicting fitted source series and group")
    require(
        series
        and all(row.get(k) for k in ("id", "parent", "original_sha"))
        and (
            row.get("image_sha")
            and row.get("pixel_sha")
            or row.get("status") == "unavailable"
            or row.get("availability") == "unavailable"
        ),
        "missing fitted source provenance",
    )
    return dict(
        series=series,
        **{
            k: row.get(k)
            for k in (
                "id",
                "parent",
                "original_sha",
                "image_sha",
                "pixel_sha",
                "initial_image_sha",
                "initial_pixel_sha",
                "semantic_id",
            )
        },
        siblings=sorted(row.get("siblings", [])),
        family_ids=sorted(row.get("family_ids", [])),
    )


def fit_aliases(rows):
    from .publisher import source_aliases

    # A derivative can refer to an earlier chart ID in its parent or siblings field.
    return {
        alias
        for r in rows
        for alias in source_aliases(r)
        | {("parent", r["id"]), ("series", r["series"])}
        | {("series", f) for f in r["family_ids"]}
    }


def verify_correction(receipt, evaluation):
    require(
        isinstance(receipt, dict)
        and receipt.get("version") == 1
        and receipt.get("receipt_sha256")
        == digest({k: v for k, v in receipt.items() if k != "receipt_sha256"}),
        "missing or changed fitted calibration receipt",
    )
    sources = receipt.get("sources", {})
    require(set(sources) == {"training", "calibration"}, "missing fitted source roles")
    require(
        receipt.get("method") in ("fitted", "deterministic")
        and receipt.get("padding") in settings()["ocr"]["padding"],
        "unsupported fitted parameters",
    )
    if receipt["method"] == "fitted":
        require(
            all(sources[k].get("charts") for k in sources)
            and len(receipt.get("offsets", [])) == 4
            and all(isfinite(v) for v in receipt["offsets"]),
            "missing fitted chart provenance",
        )
    used = set()
    for role, spec in sources.items():
        require(
            spec.get("rows_sha256") and spec.get("input", {}).get("sha256") and spec.get("role") == role,
            "missing calibration input digest",
        )
        aliases = fit_aliases([fit_source(r) for r in spec["charts"]])
        require(not used.intersection(aliases), "training/calibration source overlap")
        used.update(aliases)
    require(
        not used.intersection(fit_aliases([fit_source(r) for r in evaluation])),
        "fitted reader source overlap",
    )
    return receipt["receipt_sha256"]


def calibration(train, calibration, min_labels=8, inputs=None):
    sources = {}
    for role, rows in (("training", train), ("calibration", calibration)):
        require(all(r.get("role", role) == role for r in rows), "wrong calibration input role")
        charts = {digest(source): source for source in map(fit_source, rows)}
        sources[role] = dict(
            role=role,
            rows_sha256=digest(rows),
            charts=[charts[k] for k in sorted(charts)],
            input=inputs[role] if inputs else dict(sha256=digest(rows), key=[]),
        )
    fit = _fit_offsets(train, calibration, min_labels)
    receipt = dict(fit, version=1, sources=sources)
    receipt["receipt_sha256"] = digest(receipt)
    verify_correction(receipt, [])
    return receipt


def _fit_offsets(train, calibration, min_labels):
    if len(train) < min_labels or not calibration:
        return dict(method="deterministic", padding=0.25)
    # Estimate four signed edge offsets in glyph units from independently labelled training regions.
    offsets = [median((r["truth"][i] - r["box"][i]) / r["glyph"] for r in train) for i in range(4)]

    def error(pad):
        total = 0
        for r in calibration:
            target = [v + d * r["glyph"] for v, d in zip(r["box"], offsets)]
            predicted = adjust(r["box"], r["limits"], target, r["glyph"], "signed", pad)
            total += sum(abs(a - b) for a, b in zip(predicted, r["truth"]))
        return total

    return dict(method="fitted", offsets=offsets, padding=min((0.25, 0.5), key=error))


def extrema(lengths, numeric=None, independent=None):
    require(len(lengths) == 4 and all(isfinite(x) and x > 0 for x in lengths), "invalid bar endpoints")
    slots = []
    for f in (max, min):
        extreme = f(lengths)
        slot = lengths.index(extreme) if lengths.count(extreme) == 1 else -1
        if slot < 0 and numeric and len(numeric) == 4 and all(n is not None for n in numeric):
            vals = [n[0] for n in numeric]
            # Values must corroborate length order AND a zero-origin linear scale within pixel resolution.
            if len({n[1] for n in numeric}) == 1 and all(isfinite(v) and v > 0 for v in vals):
                scale = median(l / v for l, v in zip(lengths, vals))
                consistent = all(abs(v * scale - l) <= 1.1 for v, l in zip(vals, lengths))
                ranks = all(
                    (a - b) * (x - y) >= 0 for a, x in zip(lengths, vals) for b, y in zip(lengths, vals)
                )
                if consistent and ranks and vals.count(f(vals)) == 1:
                    index = vals.index(f(vals))
                    tied = [j for j, l in enumerate(lengths) if l == extreme]
                    if (
                        independent is not None
                        and len(independent) == 4
                        and all(isfinite(x) for x in independent)
                    ):
                        supporting = [independent[j] for j in tied]
                        if (
                            lengths[index] == extreme
                            and independent[index] == f(supporting)
                            and supporting.count(f(supporting)) == 1
                        ):
                            slot = index
        slots.append(slot)
    return slots


def table_answers(table, verified=None):
    require(len(table) == 4 and [r["slot"] for r in table] == list(range(4)), "invalid slot table")
    data = [dict(r) for r in table]
    if verified is not None:
        key, values = verified
        require(key in ("length", "text") and len(values) == 4, "one diagnostic column required")
        for r, v in zip(data, values):
            r[key] = v
    slots = extrema([r["length"] for r in data])
    return [data[i]["text"] if i >= 0 else "" for i in slots]


def keep_suffix(original, candidate, evidence):
    suffix = normalized(evidence)
    if suffix and normalized(original).endswith(suffix) and not normalized(candidate).endswith(suffix):
        return original
    return candidate


def read_image(image, engine, arm="incumbent", padding=0.25, shared=False, fitted=None):
    require(arm in ARMS, "unknown OCR arm")
    orientation, boxes = engine.regions(image)
    if len(boxes) != 4 and arm == "geometry":
        orientation, boxes = engine.alternate(image)
    if len(boxes) != 4:
        return [
            dict(
                task=t,
                slot=-1,
                orientation=orientation,
                bounds=None,
                zero="",
                final="",
                status="no_four_boxes",
                table=[],
            )
            for t in TASKS
        ]
    vertical = orientation == "v_bar"
    lengths = [int(b[3] - b[1] if vertical else b[2] - b[0]) for b in boxes]
    numeric = None
    if arm == "geometry" and len(set(lengths)) < 4:
        try:
            numeric = engine.numeric(image, boxes, vertical)
        except (subprocess.SubprocessError, OSError, ValueError):
            numeric = None
    evidence = engine.endpoints(image, boxes, vertical) if numeric is not None else None
    slots = extrema(lengths, numeric, evidence)
    words = ()
    if arm in ("asymmetric", "bounded", "shrink", "signed"):
        try:
            words = engine.word_regions(image)
        except (subprocess.SubprocessError, OSError):
            words = ()
    table = []
    for i, (box, limits) in enumerate(windows(image.size, boxes, orientation)):
        bound = box
        if arm not in ("incumbent", "reread", "geometry"):
            target, glyph = ink_target(image, box, limits, words)
            effective = arm
            if arm == "fitted":
                require(fitted is not None, "missing calibration receipt")
                effective = "signed" if fitted["method"] == "fitted" else "fixed"
                padding = fitted["padding"]
                if effective == "signed":
                    target = [a + d * glyph for a, d in zip(box, fitted["offsets"])]
            correction = None
            if effective == "bounded":
                expanded = adjust(box, limits, target, glyph, "asymmetric", padding)
                correction, _ = ink_target(image, expanded, limits)
            bound = adjust(box, limits, target, glyph, effective, padding, correction)
        if bound[2] <= bound[0] or bound[3] <= bound[1]:
            table.append(
                dict(
                    slot=i,
                    length=lengths[i],
                    text="",
                    zero="",
                    bounds=bound,
                    status="empty_text",
                    reread="empty_region",
                )
            )
            continue
        crop = image.crop(bound).convert("L")
        try:
            zero, final = engine.frozen(crop, vertical)
            reread = None
            if arm == "reread":
                a, ca, b, cb = engine.reread(crop, vertical, shared)
                from ocr_pilot import consensus_reason

                reread = consensus_reason(a, ca, b, cb)
                if reread == "accepted":
                    final = a
            if bound != box and arm in ("bounded", "signed", "fitted"):
                _, prior = engine.frozen(image.crop(box).convert("L"), vertical)
                # An independent fragment on the retained right side is evidence of a printed suffix.
                suffix = (
                    engine.suffix(image.crop(box).convert("L"))
                    if len(normalized(final)) < len(normalized(prior))
                    else ""
                )
                final = keep_suffix(prior, final, suffix)
            state = "text" if final.strip() else "empty_text"
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            zero = final = ""
            state = "ocr_failure"
            reread = type(exc).__name__
        table.append(
            dict(
                slot=i,
                length=lengths[i],
                endpoint_length=evidence[i] if evidence is not None else None,
                geometry_tie=lengths.count(lengths[i]) > 1,
                text=final,
                zero=zero,
                bounds=bound,
                status=state,
                reread=reread,
            )
        )
    return [
        dict(
            task=t,
            slot=i,
            orientation=orientation,
            bounds=table[i]["bounds"] if i >= 0 else None,
            zero=table[i]["zero"] if i >= 0 else "",
            final=table[i]["text"] if i >= 0 else "",
            status=table[i]["status"] if i >= 0 else "pixel_tie",
            table=table,
        )
        for t, i in zip(TASKS, slots)
    ]


def promote(gain, heldout_gains, cost, competitors):
    return (
        gain > 0
        and any(g > 0 for g in heldout_gains)
        and cost is not None
        and not any(g >= gain and c <= cost and (g > gain or c < cost) for g, c in competitors)
    )
