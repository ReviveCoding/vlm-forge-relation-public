"""Frozen rosters for panel training and the historical 32 teacher-compatible student originals."""

from hashlib import sha256
from pathlib import Path
from .core import require, file_hash, digest, read, unique
from .learning import partitions


def select(rows, seed, policy="balanced"):
    rows = list(partitions(rows).values())
    eligible = [
        r for r in rows if r["role"] == "training" and r["kind"] == "relabel" and len(r["views"]) == 2
    ]
    require(len(eligible) >= 32, "fewer than 32 registered paired originals")
    # A seed shared by both student seeds fixes the parent sample across arms and seeds.
    ordered = sorted(eligible, key=lambda r: digest([seed, r["parent"]]))
    from collections import Counter

    require(policy in ("balanced", "legacy_hash"), "unknown training roster policy")

    def exposures(row):
        counts = Counter()
        for view in row["views"]:
            labels, slots = view["mapping"], view["slots"]
            require(
                sorted(labels) == list(range(4))
                and len(slots) == len(set(slots)) == 2
                and all(s in range(4) for s in slots),
                "invalid slot supervision",
            )
            for slot, letter in enumerate(labels):
                counts[f"slot{slot}_letter{letter}"] += 1
            for task, slot in zip(("max", "min"), slots):
                counts[f"{task}_position{slot}"] += 1
                counts[f"{task}_letter{labels[slot]}"] += 1
        return counts

    features = {r["id"]: exposures(r) for r in ordered}

    def sample(order):
        counts = Counter()
        chosen = []
        remaining = order.copy()
        for _ in range(32):
            row = (
                remaining[0]
                if policy == "legacy_hash"
                else min(
                    remaining,
                    key=lambda r: sum(2 * counts[k] * v + v * v for k, v in features[r["id"]].items()),
                )
            )
            counts.update(features[row["id"]])
            remaining.remove(row)
            chosen.append(row)
        return sum(v * v for v in counts.values()), chosen, remaining, counts

    score, chosen, remaining, counts = sample(ordered)
    # Look for complementary pairs on the same physical geometry. Four views then
    # expose every printed letter once at every slot, including the two extrema.
    target = 32 * 16**2
    if policy == "balanced" and score > target:
        from collections import defaultdict

        bins = [f"slot{s}_letter{v}" for s in range(4) for v in range(4)]
        waiting = defaultdict(list)
        pairs = []
        for row in ordered:
            signature = tuple(features[row["id"]][k] for k in bins)
            if max(signature) > 1:
                continue
            position = tuple(tuple(v["slots"]) for v in row["views"])
            complement = waiting[position, tuple(1 - v for v in signature)]
            if complement:
                other = complement.pop()
                pairs.append(([other, row], features[other["id"]] + features[row["id"]]))
            else:
                waiting[position, signature].append(row)
        if len(pairs) >= 16:
            balanced = []
            hits = Counter()
            positions = Counter()
            for _ in range(16):
                pair = min(
                    pairs,
                    key=lambda p: (
                        positions[tuple(p[0][0]["views"][0]["slots"])],
                        sum(2 * hits[k] * v + v * v for k, v in p[1].items()),
                    ),
                )
                positions[tuple(pair[0][0]["views"][0]["slots"])] += 1
                balanced.extend(pair[0])
                hits.update(pair[1])
                pairs.remove(pair)
            pair_score = sum(v * v for v in hits.values())
            if pair_score < score:
                score, chosen, counts = pair_score, balanced, hits
                selected = {r["id"] for r in chosen}
                remaining = [r for r in ordered if r["id"] not in selected]
    return dict(
        parents=chosen,
        unused=[r["id"] for r in remaining],
        policy=policy,
        exactly_balanced=score == target,
        squared_imbalance=score - target,
        exposures=dict(counts),
        family_roles={r["family"]: r["role"] for r in rows},
    )


def historical(asset):
    from PIL import Image
    import numpy as np

    data = asset / "work/reference/G3_E6/data"
    # Historical generator stores the physical template id and the generated original id separately.
    training = read(data / "training.json")
    source = read(data / "training_source/design.json")
    records = unique(source["images"], lambda r: r["image_id"])
    output = []
    for u in training["order"]:
        ident = u["original"]
        base = ident.removesuffix("_label")
        r = records[base]
        require(r["role"] == "teacher_train", "nontraining source in student roster")
        mapping = list(range(4))
        if ident != base:
            rng = np.random.default_rng(
                int(sha256((r["parent"] + "label20261126").encode()).hexdigest()[:12], 16) + r["rotation"]
            )
            m = rng.permutation(4)
            if (m == np.arange(4)).all():
                m = np.roll(m, 1)
            mapping = m.tolist()
        values = r["values"]
        ext = [values.index(f(values)) for f in (max, min)]
        require(
            all(values.count(f(values)) == 1 for f in (max, min)) and mapping[ext[0]] == u["y"],
            "historical labels changed",
        )
        perm = [(i + u["offset"]) % 4 for i in range(4)]
        views = []
        for index, key in enumerate((u["views"][0], u["views"][2])):
            v = training["pictures"][key]
            path = data / "training_images" / v["file"]
            with Image.open(path) as im:
                require(
                    sha256(im.convert("RGB").tobytes()).hexdigest() == v["rgb_sha"],
                    "historical pixel identity differs",
                )
            views.append(
                dict(
                    view=index,
                    image=str(path),
                    image_sha=file_hash(path),
                    slots=ext,
                    mapping=mapping if index == 0 else [perm[i] for i in mapping],
                )
            )
        output.append(
            dict(
                id=ident,
                parent=ident,
                ancestor=r["parent"],
                family="legacy-" + str(r["parent"]),
                role="training",
                views=views,
                permutation=perm,
                label_margin=u["label_margin"],
                utility_stratum="masked" if r["mask"] else "visible",
            )
        )
    require(len(output) == 32, "historical parent count mismatch")
    return dict(
        parents=output,
        prompts=[training["prompt"], training["prompt"].replace("tallest", "shortest")],
        lr=training["lr"],
        source_sha256=file_hash(data / "training.json"),
        parents_sha256=digest(output),
    )


def release_inventory(asset):
    import csv, json, numpy as np
    from release_accounting import training_donors
    from ocr_pilot import read_csv
    from .core import ROOT

    root = asset / "work/reference/G3_Relation_Pilot"
    with np.load(root / "data/chart_sources.npz", allow_pickle=False) as archive:
        parents = json.loads(archive["rows"].tobytes())
    with (root / "results/parent_assignments.csv").open(newline="") as f:
        roles = {r["id"]: r["role"] for r in csv.DictReader(f)}
    slots = {}
    for _, r in training_donors(parents, roles):
        for s, v in enumerate(r["values"]):
            slots.setdefault((s, v), dict(slot=s, value=v, source=r["id"], role=roles[r["id"]]))
    ref = asset / "results/reference_v2"
    checks = {}
    for line in (ref / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        require(Path(name).name == name and file_hash(ref / name) == expected, "corrected reference differs")
        checks[name] = expected
    require(len(checks) == 4, "reference checksum inventory differs")
    questions = [
        dict(
            id=r["id"],
            parent=r["id"],
            sha=r["sha256"],
            split=r["split"],
            task=r["task"],
            called=r["called"] == "1",
            ocr=r["ocr"],
        )
        for r in read_csv(ref / "predictions.csv")
    ]
    return dict(
        parents=parents, roles=roles, slots=list(slots.values()), questions=questions, checksums=checks
    )
