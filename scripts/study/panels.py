"""Generate children after family allocation and run observational and paired pixel probes."""

from . import binding
from .core import require, digest, file_hash, TASKS, normalized
from .adapters import image_file
from .learning import install, checked_state, evaluation_identity


def render_case(case):
    from binding_pilot import render, COLORS
    from PIL import ImageDraw

    # Hidden or repeated glyphs are explicitly represented; the base renderer accepts integer letters.
    letters = case["mapping"]
    image = render(dict(case, mapping=[0 if v is None or isinstance(v, str) else v for v in letters]))
    draw = ImageDraw.Draw(image)
    if "widths" in case:
        draw.rectangle((0, 0, 351, 305), fill="white")
        for i, (width, value) in enumerate(zip(case["widths"], case["values"], strict=True)):
            x = 44 + 88 * i
            draw.rectangle(
                (x - width // 2, 306 - value, x + (width - 1) // 2, 305),
                fill=COLORS[(i + case["family"]) % 4],
            )
    for i, v in enumerate(letters):
        if v is None or isinstance(v, str):
            x = 44 + 88 * i
            draw.rectangle((x - 43, 317, x + 43, 351), fill="white")
            if v:
                from PIL import Image, ImageFont

                layer = Image.new("L", (86, 30), 255)
                face = case.get("font")
                if face:
                    require(
                        file_hash(face["path"]) == face["sha256"], "open transcription font digest mismatch"
                    )
                    font = ImageFont.truetype(face["path"], face["size"])
                else:
                    font = ImageFont.load_default()
                ink = ImageDraw.Draw(layer)
                ink.text((43, 15), v, font=font, anchor="mm", fill=0)
                if case["style"] == "slanted":
                    layer = layer.transform(
                        layer.size, Image.Transform.AFFINE, (1, 0.12, -1.8, 0, 1, 0), fillcolor=255
                    )
                image.paste(layer.convert("RGB"), (x - 43, 317))
    if "occluded_slot" in case:
        x = 44 + 88 * case["occluded_slot"]
        draw.rectangle((x - 12, 321, x + 12, 347), fill="white")
    return image


def prepare(panel, roles, seed, run, kind, bank=None):
    count = binding.panel_size(panel)
    families = set(range(count["families"]))
    require(
        set(map(int, roles)) == families
        and all(
            v in ("training", "calibration", "development", "heldout_development", "final")
            for v in roles.values()
        ),
        "register one role per family before generation",
    )
    require("final" not in roles.values(), "sealed families require independent confirmation")
    require(
        kind in ("single", "relabel", "reorder", "restyle", "repeated", "missing", "open", "unreadable"),
        "unknown panel type",
    )
    require(
        panel != "independent" or set(roles.values()) == {"heldout_development"},
        "independent diagnostic families cannot train the student",
    )
    from .render import pixel_hash
    from .core import ROOT

    generator_sha = digest(
        [
            file_hash(ROOT / "scripts" / name)
            for name in ("binding_pilot.py", "study/binding.py", "study/panels.py")
        ]
    )
    from binding_pilot import GLYPHS

    font_sha = ((bank or {}).get("font") or {}).get("sha256") or digest(GLYPHS)
    lineage = []
    rows = []
    blind = []
    directory = run.path / "images"
    directory.mkdir(exist_ok=True)
    for original in binding.panel_cases(panel, seed):
        c = dict(original)
        if kind == "unreadable":
            c["occluded_slot"] = c["slots"][0]
        if kind in ("repeated", "missing"):
            c["mapping"] = list(c["mapping"])
            c["mapping"][1] = c["mapping"][0] if kind == "repeated" else None
        elif kind == "open":
            require(
                bank
                and len(bank["strings"]) == 4
                and all(isinstance(x, str) and normalized(x) for x in bank["strings"])
                and len(set(map(normalized, bank["strings"]))) == 4
                and bank["string_role"] in ("familiar", "heldout"),
                "invalid open string bank",
            )
            c["mapping"] = [bank["strings"][i] for i in c["mapping"]]
            c["font"] = bank.get("font")
        perm = [1, 0, 3, 2]
        if kind == "restyle" and c["style"] != "upright":
            continue
        if kind == "relabel" and tuple(c["mapping"]) > tuple(perm[i] for i in c["mapping"]):
            continue
        views = [c, binding.intervention(c, kind, perm)] if kind in ("relabel", "reorder", "restyle") else [c]
        family = (f"fresh-{seed}-" if panel == "independent" else "e7-") + str(c["family"])
        parent = digest([family, c["gap"], c["style"], original["mapping"], kind, bank])
        group = dict(
            id=parent,
            parent=parent,
            family=family,
            role=roles[str(c["family"])],
            views=[],
            permutation=perm,
            kind=kind,
            string_role=(bank or {}).get("string_role"),
            geometry_role="heldout" if panel == "independent" else "familiar",
            gap=c["gap"],
            font_style="/".join(dict.fromkeys(v["style"] for v in views)),
            max_position=c["slots"][0],
            min_position=c["slots"][1],
        )
        for n, v in enumerate(views):

            def create():
                img = render_case(v)
                rgb = digest([img.size, __import__("hashlib").sha256(img.tobytes()).hexdigest()])
                target = directory / (rgb + ".png")
                if not target.exists():
                    import tempfile, os

                    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as f:
                        img.save(f, format="PNG")
                    os.replace(f.name, target)
                return dict(image=str(target), image_sha=file_hash(target), pixel_sha=pixel_hash(img))

            asset = run.case(["render", parent, n], create)
            require(file_hash(asset["image"]) == asset["image_sha"], "existing panel image changed")
            view = dict(**asset, slots=v["slots"], mapping=v["mapping"], view=n)
            group["views"].append(view)
            blind.append(dict(id=parent, view=n, image=asset["image"], image_sha=asset["image_sha"]))
            lineage.append(
                dict(
                    id=parent,
                    view=n,
                    parent=parent,
                    source=original["id"],
                    group=family,
                    role=group["role"],
                    seed=seed,
                    generator_sha=generator_sha,
                    font_sha=font_sha,
                    image_sha=asset["image_sha"],
                    pixel_sha=asset["pixel_sha"],
                )
            )
        rows.append(group)
    registry = [
        dict(
            id=r["id"],
            parent=r["parent"],
            group=r["family"],
            role=r["role"],
            kind=r["kind"],
            views=list(range(len(r["views"]))),
            string_role=r["string_role"],
            geometry_role=r["geometry_role"],
            **{k: r[k] for k in ("gap", "font_style", "max_position", "min_position")},
        )
        for r in rows
    ]
    return dict(cohort=rows, inference=blind, registry=registry, lineage=lineage)


def for_role(blind, keys, role):
    from .core import unique

    require(
        role in ("calibration", "development", "heldout_development", "retention"), "invalid evaluation role"
    )
    registered = unique(keys, lambda r: r["id"])
    require(all(r["role"] != "final" for r in keys), "sealed family in development panel")
    require(
        set(unique(blind, lambda r: (r["id"], r["view"])))
        == {(i, v["view"]) for i, r in registered.items() for v in r["views"]},
        "incomplete panel manifest",
    )
    chosen = {i for i, r in registered.items() if r["role"] == role}
    require(chosen, "empty evaluation role")
    return [r for r in blind if r["id"] in chosen], [r for r in keys if r["id"] in chosen]


def load_evaluation(runtime, cfg):
    import torch

    head = cfg["arm"] in ("E", "zero_structure", "structure", "zero_residual")
    state = {}
    training_families = set()
    training_images = set()
    if cfg.get("checkpoint"):
        params = install(runtime, head)
        state = checked_state(torch, cfg["checkpoint"])
        if head and "structural_setting" in state:
            require(
                [cfg["scale"], cfg["bound"]] == state["structural_setting"],
                "structural checkpoint setting differs",
            )
        require(
            state["cursor"] == cfg.get("checkpoint_step", 32)
            and state["identity"] == cfg["checkpoint_identity"]
            and set(params) == set(state["parameters"]),
            "wrong evaluation checkpoint",
        )
        training_families = {r["family"] for r in state["history"]}
        training_images = {i for r in state["history"] for i in r["views"]}
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state["parameters"][n].to(p.device))
    identity = evaluation_identity(runtime, cfg, state)
    return head, identity, training_families, training_images


def forward_view(runtime, row, cfg, prompts, head):
    import torch

    try:
        image = image_file(row)
        if cfg["alphabet"] == "open":
            words = runtime.generate(image, [*prompts, *binding.OPEN_SLOT_PROMPTS], cfg["max_new_tokens"])
            require(len(words) == 6, "incomplete open transcription")
            return dict(open=words[:2], open_slots=words[2:], structure=binding.pixel_structure(image))
        structure = binding.pixel_structure(image)
        with torch.inference_mode():
            logits, features = runtime.scores(
                image, list(prompts) + list(binding.SLOT_PROMPTS), features=head
            )
            residual = runtime.model.binding_residual(features[2:]).tolist() if head else None
        return dict(logits=logits.tolist(), structure=structure, residual=residual)
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        return dict(failure=type(exc).__name__)


def decode_view(pack, cfg, head):
    from binding_pilot import decode

    known = cfg["alphabet"] == "permutation"
    from math import tanh

    structure = pack["structure"]
    logits = pack["logits"]
    raw, distinct = decode(logits[:2])
    labels = [max(range(4), key=r.__getitem__) for r in logits[2:]]
    scores = structure["scores"]
    if head:
        scores = [
            [
                (0 if cfg["arm"] == "zero_structure" else cfg["scale"] * s)
                + (0 if cfg["arm"] in ("structure", "zero_residual") else cfg["bound"] * tanh(r))
                for s, r in zip(prior, res)
            ]
            for prior, res in zip(scores, pack["residual"])
        ]
    pixels = [max(range(4), key=s.__getitem__) for s in scores]

    def relabel(indices):
        return [pixels[i] if i in range(4) and structure["status"] == "ok" else None for i in indices]

    answers = {
        "direct": raw,
        "position_pixel": relabel(raw),
        "image_table": binding.decode_structure(structure, known),
        "slot_head": [labels[i] if i in range(4) else None for i in structure["slots"]],
        "structured": binding.decode_structure(dict(structure, scores=scores), known),
    }
    if known:
        answers.update(distinct=distinct, distinct_pixel=relabel(distinct))
    return answers, scores, labels, pixels


def sealed_predictions(runtime, blind, cfg):
    head, identity, families, images = load_evaluation(runtime, cfg)
    require(not cfg.get("checkpoint") or identity["seed"] == cfg["seed"], "wrong sealed checkpoint seed")
    require(
        all(r["group"] not in families and r["image_sha"] not in images for r in blind),
        "sealed inputs overlap checkpoint history",
    )
    out = []
    for r in blind:
        pack = forward_view(runtime, r, cfg, cfg["prompts"], head)
        answers = [None, None] if "failure" in pack else decode_view(pack, cfg, head)[0][cfg["decoder"]]
        for task, answer in zip(TASKS, answers, strict=True):
            out.append(
                dict(
                    id=r["id"],
                    view=r["view"],
                    task=task,
                    prediction=answer,
                    status="failed"
                    if "failure" in pack
                    else "completed"
                    if answer is not None
                    else "unreadable",
                    image_sha=r["image_sha"],
                    evaluation=identity,
                )
            )
    return out


def evaluate(runtime, blind, keys, cfg, run=None):
    from .core import unique

    truth = unique(keys, lambda r: r["id"])
    head, identity, training_families, training_images = load_evaluation(runtime, cfg)
    expected = {(k, i) for k, r in truth.items() for i in range(len(r["views"]))}
    require(
        set(unique(blind, lambda r: (r["id"], r["view"]))) == expected, "incomplete evaluation manifest"
    )
    questions = []
    details = []
    for row in blind:
        require(set(row) <= {"id", "view", "image", "image_sha", "prompts"}, "unblinded image manifest")
        k = row["id"]
        v = row["view"]
        data = truth[k]
        require(
            data["role"] in ("calibration", "development", "heldout_development", "retention"),
            "invalid diagnostic/training role",
        )
        require(
            data["family"] not in training_families and row["image_sha"] not in training_images,
            "training and diagnostic family overlap",
        )
        truth_view = data["views"][v]
        require(row["image_sha"] == truth_view["image_sha"], "scoring view mismatch")
        require(
            cfg["alphabet"] in ("open", "permutation", "four_choice", "unconstrained"),
            "unknown task alphabet",
        )
        known = cfg["alphabet"] == "permutation"
        defaults = binding.OPEN_PROMPTS if cfg["alphabet"] == "open" else binding.PROMPTS
        prompts = row.get("prompts", cfg.get("prompts", defaults))
        gold = truth_view["slots"]
        mapping = truth_view["mapping"]
        if cfg["alphabet"] == "open":
            mapping = ["ABCD"[v] if type(v) is int and v in range(4) else v for v in mapping]
        require(
            not known or (all(type(c) is int for c in mapping) and sorted(mapping) == list(range(4))),
            "one-to-one constraint outside its alphabet",
        )
        wanted = [mapping[i] if i in range(4) else None for i in gold]

        def infer():
            return forward_view(runtime, row, cfg, prompts, head)

        pack = (
            run.case(["diagnose", row["image_sha"], list(prompts), cfg["alphabet"]], infer)
            if run
            else infer()
        )
        if "failure" in pack:
            modes = (
                ["open"]
                if cfg["alphabet"] == "open"
                else [
                    "direct",
                    "position_pixel",
                    "image_table",
                    "gold_slot_diagnostic",
                    "slot_head",
                    "structured",
                ]
                + (["distinct", "distinct_pixel"] if known else [])
            )
            answers = {name: [None, None] for name in modes}
        elif "open" in pack:
            answers = {"open": pack["open"]}
            details.append(
                dict(
                    id=k,
                    view=v,
                    physical_slots=pack["structure"]["slots"],
                    gold_slots=gold,
                    readable=pack["structure"]["status"],
                    predicted_slots=pack["open_slots"],
                    gold_mapping=mapping,
                    family=data["family"],
                    role=data["role"],
                    letter_logits=[],
                    gold_extrema=wanted,
                )
            )
        else:
            answers, scores, labels, pixels = decode_view(pack, cfg, head)
            structure, logits = pack["structure"], pack["logits"]
            answers["gold_slot_diagnostic"] = [
                pixels[i] if i in range(4) and structure["status"] == "ok" else None for i in gold
            ]
            details.append(
                dict(
                    id=k,
                    view=v,
                    physical_slots=structure["slots"],
                    gold_slots=gold,
                    readable=structure["status"],
                    predicted_slots=labels,
                    structural_mapping=binding.structure_mapping(dict(structure, scores=scores), known),
                    gold_mapping=mapping,
                    letter_logits=logits[:2],
                    bound=cfg.get("bound"),
                    scale=cfg.get("scale"),
                    structural_scores=structure["scores"],
                    residual=pack["residual"],
                    gold_extrema=wanted,
                    family=data["family"],
                    role=data["role"],
                )
            )
        for name, answers_pair in answers.items():
            for t, p, g in zip(TASKS, answers_pair, wanted, strict=True):
                comparable = p is not None and g is not None
                equal = (
                    bool(normalized(p)) and normalized(p) == normalized(g)
                    if comparable and isinstance(g, str)
                    else p == g
                )
                questions.append(
                    dict(
                        id=k,
                        view=v,
                        task=t,
                        arm=name,
                        evaluation=identity,
                        alphabet=cfg["alphabet"],
                        prediction=p,
                        correct=bool(comparable and equal),
                        status="failed"
                        if "failure" in pack
                        else "completed"
                        if comparable
                        else "unreadable",
                        error=pack.get("failure"),
                        image_sha=row["image_sha"],
                        group=data["family"],
                        string_role=data.get("string_role"),
                        geometry_role=data.get("geometry_role"),
                    )
                )
    from collections import defaultdict, Counter
    from .statistics import calibration_nll

    hist = defaultdict(Counter)
    paired = defaultdict(dict)
    for q in questions:
        hist[q["arm"]][str(q["prediction"])] += 1
        paired[q["arm"], q["id"]][q["view"], q["task"]] = q
    counts = defaultdict(Counter)
    for (arm, k), out in paired.items():
        data = truth[k]
        table = counts[arm]
        table["registered"] += 1
        table["complete"] += all(q["correct"] for q in out.values())
        if len(data["views"]) == 2:
            if data.get("kind") == "relabel":
                table["relabel_pairs"] += 1
                usable = all(type(q["prediction"]) is int for q in out.values())
                if usable:
                    table["evaluated_pairs"] += 1
                    table["correspondence_errors"] += any(
                        data["permutation"][out[0, t]["prediction"]] != out[1, t]["prediction"] for t in TASKS
                    )
            for j, t in enumerate(TASKS):
                a, b = (out[v, t]["prediction"] for v in range(2))
                if data.get("kind") == "relabel" and type(a) is int and type(b) is int:
                    table["matched_letters"] += int(data["permutation"][a] == b)
                    table["relation_questions"] += 1
    spatial = defaultdict(list)
    for r in details:
        spatial[r["id"]].append(r)
    calibration = cfg.get("temperature_receipt")
    if calibration:
        require(
            not set(calibration["families"]) & {r["family"] for r in details},
            "calibration and evaluation intersect",
        )
    nll = [(x, y) for r in details for x, y in zip(r["letter_logits"], r["gold_extrema"]) if type(y) is int]
    return dict(
        questions=questions,
        details=details,
        alphabet=cfg["alphabet"],
        evaluation=identity,
        roles=sorted({r["role"] for r in truth.values()}),
        geometry_roles=sorted({r.get("geometry_role", "unrecorded") for r in truth.values()}),
        paired_counts=counts,
        uncalibrated_nll=sum(calibration_nll(x, y, 1.0) for x, y in nll) / len(nll) if nll else None,
        calibrated_nll=sum(calibration_nll(x, y, calibration["temperature"]) for x, y in nll) / len(nll)
        if nll and calibration
        else None,
        answer_histograms=hist,
        slot_correct=sum(
            (bool(normalized(a)) and normalized(a) == normalized(b))
            if isinstance(a, str) and isinstance(b, str)
            else (a is not None and a == b)
            for r in details
            for a, b in zip(r["predicted_slots"], r["gold_mapping"])
        ),
        slot_denominator=4 * len(blind),
        structural_setting=[cfg["scale"], cfg["bound"]] if head else None,
        structured_slot_correct=sum(
            a is not None and a == b
            for r in details
            for a, b in zip(r.get("structural_mapping", []), r["gold_mapping"])
        ),
        stable_extrema=sum(
            all(r["readable"] == "ok" for r in v)
            and all(r["physical_slots"] == r["gold_slots"] for r in v)
            and v[0]["physical_slots"] == v[1]["physical_slots"]
            for k, v in spatial.items()
            if len(v) == 2 and truth[k]["kind"] == "relabel"
        ),
        paired_geometry_denominator=sum(
            len(r["views"]) == 2 and r["kind"] == "relabel" for r in truth.values()
        ),
    )
