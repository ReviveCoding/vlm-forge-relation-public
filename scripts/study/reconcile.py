"""Adapters for the historical 43-chart wave, used only during authorized future work."""

from pathlib import Path
from .core import TASKS, normalized, require, digest, file_hash, jsonl, read, unique
from .publisher import annotation_queue, pair_renders


def exposed(directory, font_manifest_sha=None):
    root = Path(directory)
    freeze = read(root / "freeze.json")
    for f in ("protocol", "cohort", "blind"):
        require(file_hash(root / (f + ".json")) == freeze[f + "_sha256"], "historical cohort pin mismatch")
    output = []
    for r in read(root / "cohort.json"):
        origin = [r["publisher_repo"], r["source_path"]]
        output.append(
            dict(
                id=r["id"],
                parent=digest(origin),
                semantic_id=digest(origin),
                original_sha=r["sha256"],
                pixel_sha=r["pixel_sha256"],
                series=r["series"],
                topic=r["series"],
                platform=r["publisher_repo"],
                wave="exposed",
                role="development",
                orientation=r["direction"],
                modality=Path(r["original"]).suffix,
                accessible=True,
                status="admitted",
                reason="previously_frozen",
                image=str(root / r["image"]),
                image_sha=r["image_sha256"],
                publication=r["publication"],
            )
        )
        if font_manifest_sha:
            manifest = root / "font-check/render-manifest.json"
            output[-1].update(
                original=str(root / r["original"]),
                revision=r["revision"],
                archived_render_manifest=dict(path=str(manifest), sha256=font_manifest_sha)
                if manifest.is_file()
                else None,
            )
    require(len(unique(output, lambda r: r["id"])) == 43, "historical exposed wave mismatch")
    return output


def history(directory, region_reader=None):
    root = Path(directory)
    co = {r["id"]: r for r in exposed(root)}
    manifest = read(root / "font-check/render-manifest.json")
    font_images = unique(manifest["inputs"], lambda r: r["id"])
    require(
        all(i in co and co[i]["image_sha"] == x["original_image_sha256"] for i, x in font_images.items()),
        "font pair input identity differs",
    )
    paired = []
    initial = jsonl(root / "scored.jsonl")
    font = jsonl(root / "font-check/scored.jsonl")
    for name, rows in (("initial", initial), ("font", font)):
        for r in rows:
            c = co[r["id"]]
            paired.append(dict(r, condition=name, original_sha=c["original_sha"]))
    pairs = pair_renders(paired)
    chart = {i: {n: all(pairs[i, t][n]["correct"] for t in TASKS) for n in ("initial", "font")} for i in co}
    q = []
    suffix_repaired = 0
    for (i, t), r in pairs.items():
        a, b = r["initial"], r["font"]
        c = co[i]
        expected = normalized(a["expected"])
        require(expected == normalized(b["expected"]), "historical scoring key differs")
        token = normalized(a["final"])
        suffix = bool(token and not a["correct"] and expected.endswith(token))
        suffix_repaired += int(suffix and b["correct"])
        image = Path(c["image"])
        alternate = root / "font-check" / image.relative_to(root)
        require(file_hash(image) == c["image_sha"], "initial rendered bytes changed")
        if i in font_images:
            require(
                file_hash(alternate) == font_images[i]["image_sha256"],
                "prescribed font rendered bytes changed",
            )
            image = alternate
        bounds = b.get("bounds", b.get("crop"))
        q.append(
            dict(
                id=i,
                task=t,
                series=c["series"],
                orientation=c["orientation"],
                length_bin=len(expected) // 5,
                image=str(image),
                image_sha=file_hash(image),
                crop=bounds,
                suffix=suffix,
                font_regression=a["correct"] and not b["correct"],
                missed_wrong=bool(b["final"].strip() and not b["correct"] and not b["extra"]),
                blank=not b["final"].strip(),
                correct_control=b["correct"],
            )
        )
    numbers = dict(
        initial=[sum(r["correct"] for r in initial), sum(v["initial"] for v in chart.values())],
        font=[sum(r["correct"] for r in font), sum(v["font"] for v in chart.values())],
        question_changes=[
            sum(not v["initial"]["correct"] and v["font"]["correct"] for v in pairs.values()),
            sum(v["initial"]["correct"] and not v["font"]["correct"] for v in pairs.values()),
        ],
        chart_changes=[
            sum(not v["initial"] and v["font"] for v in chart.values()),
            sum(v["initial"] and not v["font"] for v in chart.values()),
        ],
    )
    require(
        numbers == dict(initial=[59, 24], font=[66, 28], question_changes=[9, 2], chart_changes=[6, 2]),
        "historical paired audit mismatch",
    )
    counts = {x: sum(r[x] for r in q) for x in ("suffix", "font_regression", "missed_wrong", "blank")}
    require(
        counts == dict(suffix=8, font_regression=2, missed_wrong=9, blank=7) and suffix_repaired == 7,
        "historical strata mismatch",
    )
    queue = annotation_queue(q)
    if region_reader is not None:
        from .adapters import image_file
        from .reading import windows, extrema

        cache = {}
        for item in queue["blind"]:
            if item["id"] not in cache:
                im = image_file(item)
                direction, boxes = region_reader.regions(im)
                if len(boxes) == 4:
                    slots = extrema([b[3] - b[1] if direction == "v_bar" else b[2] - b[0] for b in boxes])
                    bounds = list(windows(im.size, boxes, direction))
                    cache[item["id"]] = {t: bounds[s][0] if s >= 0 else None for t, s in zip(TASKS, slots)}
                else:
                    cache[item["id"]] = dict.fromkeys(TASKS)
            item["crop"] = cache[item["id"]][item["task"]]
    margins = read(root / "font-check/summary.json")["source_edge_checks"]
    require(
        len(margins) == 2
        and all(m["before_left_ink_x"] <= 1 and m["after_left_ink_x"] >= 8 for m in margins.values()),
        "historical left edge checks disagree",
    )
    return dict(
        historical=numbers,
        counts=counts,
        suffix_repaired=suffix_repaired,
        fonts=manifest["fonts"],
        left_edges=margins,
        exposed=43,
        intake_records=read(root / "freeze.json")["intake_records"],
        **queue,
    )
