"""Complete teacher handoff, allocation and attribution. No model imports at module load."""

from collections import Counter
from math import exp, isfinite, log
from pathlib import Path
from random import Random
from .core import digest, require, unique, read, jsonl, file_hash, pin

FILES = {
    "e4": "teacher_e4/teacher_logits.jsonl",
    "e5": "teacher_e5/scored/teacher_logits.jsonl",
    "validation": "repeat_e4/record/teacher_logits.jsonl",
}


def validated_collection(rows, declared, originals, collection_id):
    require(len(originals) == len(set(originals)) == 32, "expected 32 training originals")
    actual = unique(rows, lambda r: (r["collection"], r["query_id"]))
    expected = unique(declared, lambda r: (r["collection"], r["query_id"]))
    require(set(actual) == set(expected) and bool(actual), "incomplete teacher query inventory")
    disposition = []
    targets = {}
    checks = []
    for key, e in expected.items():
        r = actual[key]
        require(
            r["image_id"] == e["image_id"]
            and r["code"] == e["code"]
            and r["rgb_sha"] == e["rgb_sha"]
            and r["prompt_sha"] == e["prompt_sha"],
            "teacher identity changed",
        )
        v = r["letter_logits"]
        require(len(v) == 4 and all(isfinite(x) for x in v), "malformed four-letter response")
        require(digest(r) == e["response_digest"], "teacher response digest differs")
        typ = e["disposition"]
        require(typ in ("training_target", "repeat_check", "unused_for_training"), "unknown disposition")
        if typ == "training_target":
            require(
                r["code"] == 0 and r["image_id"] in originals and r["image_id"] not in targets,
                "unexpected target",
            )
            targets[r["image_id"]] = dict(
                query_id=key[1],
                collection=key[0],
                rgb_sha=r["rgb_sha"],
                prompt_sha=r["prompt_sha"],
                logits=v,
                response_digest=e["response_digest"],
            )
        if typ == "repeat_check":
            refkey = tuple(e["repeat_of"])
            require(refkey in actual and refkey != key, "missing repeated query")
            other = actual[refkey]
            require(
                all(r[f] == other[f] for f in ("code", "image_id", "prompt_sha", "rgb_sha")),
                "repeat identity differs",
            )
            checks.append(
                dict(
                    key=key,
                    original=r["image_id"],
                    same_top=max(range(4), key=v.__getitem__)
                    == max(range(4), key=other["letter_logits"].__getitem__),
                    same_logits=v == other["letter_logits"],
                )
            )
        disposition.append(dict(key=key, original=r["image_id"], status=typ, digest=e["response_digest"]))
    require(set(targets) == set(originals) and checks, "missing learner targets or validation inventory")
    return dict(
        collection_id=collection_id,
        targets=targets,
        dispositions=disposition,
        repeats=checks,
        counts=dict(Counter(x["status"] for x in disposition)),
    )


def legacy_handoff(ref, directory, create=False):
    directory = Path(directory)
    ref = Path(ref)
    reference = {
        "e4": jsonl(ref / "G3_E3_E4_Reproducible_Evidence/evidence/teacher_logits_raw.jsonl"),
        "e5": jsonl(ref / "G3_E5_Experiments/results/teacher/teacher_logits.jsonl"),
    }
    originals = read(ref / "G3_E5_Experiments/protocol/qwen_lora_design.json")["order"]
    report = read(directory / "reproduction_comparison.json")
    checks = read(directory / "repeat_e4/teacher_recheck.json")
    protocol = read(ref / "G3_E3_E4_Reproducible_Evidence/evidence/design.json")
    expected_ids = [q["query_id"] for start in (0, 144, 380) for q in protocol["queries"][start : start + 4]]
    require(
        len(set(expected_ids)) == 12
        and checks["queries_repeated"] == 12
        and {q["query_id"] for q in checks["rows"]} == set(expected_ids),
        "teacher validation set mismatch",
    )
    e4 = unique(reference["e4"], lambda r: r["query_id"])
    reference["validation"] = [e4[i] for i in expected_ids]
    path = directory / "collection_freeze.json"
    hashes = {k: file_hash(directory / f) for k, f in FILES.items()}
    manifest = dict(
        run=directory.name,
        files=hashes,
        comparison=file_hash(directory / "reproduction_comparison.json"),
        validation=file_hash(directory / "repeat_e4/teacher_recheck.json"),
    )
    manifest["learner"] = file_hash(directory / "student_training_design.json")
    if path.exists():
        require(read(path) == manifest, "teacher collection changed after completion")
    rows = []
    declared = []
    for name, source in reference.items():
        actual = unique(jsonl(directory / FILES[name]), lambda r: r["query_id"])
        require(set(actual) == {r["query_id"] for r in source}, "partial or surplus collector rows")
        if name != "validation":
            diffs = [
                max(
                    abs(x - y)
                    for x, y in zip(r["letter_logits"], actual[r["query_id"]]["letter_logits"], strict=True)
                )
                for r in source
            ]
            same = sum(
                max(range(4), key=r["letter_logits"].__getitem__)
                == max(range(4), key=actual[r["query_id"]]["letter_logits"].__getitem__)
                for r in source
            )
            require(
                report[name]
                == dict(queries=len(source), equal_top1=same, maximum_absolute_logit_difference=max(diffs)),
                "teacher completion report mismatch",
            )
        for r in source:
            q = r["query_id"]
            a = actual[q]
            if not path.exists() and not create and name != "validation":
                require(
                    all(
                        a.get(f) == r.get(f) for f in ("letter_logits", "abcd_mass", "unrestricted_top_token")
                    ),
                    "unsealed historical collection needs byte-verified canonical responses",
                )
            row = dict(a, collection=name)
            validation = name == "validation" or q.endswith("_repeat")
            status = (
                "repeat_check"
                if validation
                else "training_target"
                if r["code"] == 0 and r["image_id"] in originals
                else "unused_for_training"
            )
            repeat = ["e4", q] if name == "validation" else [name, q.removesuffix("_repeat")]
            declared.append(
                dict(r, collection=name, disposition=status, repeat_of=repeat, response_digest=digest(row))
            )
            rows.append(row)
    checked = validated_collection(rows, declared, originals, directory.name)
    # Old kits store independently measured repeat differences. Verify the actual deltas, not just their count.
    repeats = unique(jsonl(directory / FILES["validation"]), lambda r: r["query_id"])
    primary = unique(jsonl(directory / FILES["e4"]), lambda r: r["query_id"])
    for q in checks["rows"]:
        k = q["query_id"]
        a = primary[k]
        b = repeats[k]
        require(
            max(abs(x - y) for x, y in zip(a["letter_logits"], b["letter_logits"]))
            == q["max_abs_logit_error"]
            and abs(a["abcd_mass"] - b["abcd_mass"]) == q["mass_error"]
            and q["top1_match"]
            == (
                max(range(4), key=a["letter_logits"].__getitem__)
                == max(range(4), key=b["letter_logits"].__getitem__)
            ),
            "teacher recheck differs",
        )
    learner = read(directory / "student_training_design.json")
    require(
        len(learner["order"]) == 32
        and set(learner["order"]) == set(checked["targets"]) == set(learner["train"])
        and all(learner["train"][i][1] == t["logits"] for i, t in checked["targets"].items()),
        "learner consumed different targets",
    )
    if create:
        pin(path, manifest)
    return checked


def assign(originals, policy, seed):
    require(len(originals) == 32 and len({r["id"] for r in originals}) == 32, "expected four complete blocks")
    return [
        r
        for block in range(4)
        for r in assign_block(originals[8 * block : 8 * block + 8], policy, seed, block)
    ]


def assign_block(group, policy, seed, block):
    require(len(group) == 8 and len({r["id"] for r in group}) == 8, "incomplete allocation block")
    out = []
    tie = lambda i: digest([seed, block, group[i]["id"]])
    order = sorted(range(8), key=tie)
    if policy == "uniform":
        Random(digest([seed, block])).shuffle(order)
    elif policy == "state":

        def ranks(field):
            ranking = sorted(order, key=lambda i: group[i][field])
            return [ranking.index(i) for i in range(8)]

        first, second = ranks("margin"), ranks("label_margin")
        order.sort(key=lambda i: first[i] + second[i])
    elif policy == "utility":
        order.sort(key=lambda i: -group[i]["utility"])
    else:
        require(policy in ("none", "full"), "unknown teacher policy")
    count = {"none": 0, "full": 8}.get(policy, 2)
    for rank, i in enumerate(order):
        out.append(
            dict(
                id=group[i]["id"],
                block=block,
                rank=rank,
                tie=tie(i),
                selected=rank < count,
                inclusion=0.25 if policy == "uniform" else float(rank < count),
            )
        )
    return out


def distribution(logits, truth, temperature=4):
    require(temperature > 0 and len(logits) == 4, "invalid temperature/teacher distribution")
    weights = [exp((v - max(logits)) / temperature) for v in logits]
    p = [w / sum(weights) for w in weights]
    return dict(
        p=p, entropy=-sum(x * log(x) for x in p if x), hard_correct=logits.index(max(logits)) == truth
    )


def advance(paired_gain, retention_delta, equal_budget, cost_ok, nll_gain):
    if paired_gain > 0 and retention_delta >= 0 and equal_budget and cost_ok:
        return "advance"
    return "nll_only" if nll_gain > 0 and paired_gain <= 0 else "hold"
