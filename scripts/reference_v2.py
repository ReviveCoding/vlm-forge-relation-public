"""Re-score immutable G3 predictions against physical units and positive unique extrema."""
import argparse
import csv
import hashlib
import json
import re
import tempfile
import unicodedata
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

TASKS = ("max", "min")
METHODS = ("ocr", "hybrid", "qwen")
SUGAR = "39067786005185"
SIGNED = "30922516017795"
ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def quantity(text):
    value = unicodedata.normalize("NFKC", str(text)).strip().lower()
    value = value.replace("−", "-").replace("–", "-").replace(",", "")
    value = re.sub(r"\s*\(\d{4}\)\s*$", "", value)
    value = re.sub(r"(?<=\d)\s+(?=\d{3}(?:\D|$))", "", value)
    match = re.fullmatch(r"([$£€]?)\s*([-+]?\d+(?:\.\d+)?)\s*(?:(thousand|million|billion|trillion)\s*)?([a-z0-9%/ ]*)", value)
    if not match:
        raise ValueError("Unrecognized annotation value: " + value)
    prefix, number, scale, unit = match.groups()
    powers = {None: 0, "thousand": 3, "million": 6, "billion": 9, "trillion": 12}
    return Decimal(number) * (Decimal(10) ** powers[scale]), prefix + unit.strip()


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    if not (all({r["task"] for r in pair} == set(TASKS) and len(pair) == 2 for pair in groups.values())):
        raise ValueError('Expected one max and one min question per chart')
    return {"charts": len(groups), "questions": len(rows),
            "correct": {m: sum(r[m + "_correct"] for r in rows) for m in METHODS},
            "both_correct": {m: sum(all(r[m + "_correct"] for r in pair) for pair in groups.values()) for m in METHODS},
            "calls": sum(r["called"] for r in rows),
            "charts_with_calls": sum(any(r["called"] for r in pair) for pair in groups.values())}


def build(work, target):
    import numpy as np
    e5 = work / "reference/G3_E5_Experiments"
    e6 = work / "reference/G3_E6"
    legacy = {r["id"]: r for r in read(e6 / "results/legacy_reader.json")}
    cohort = {}
    edits = []
    for split, folder, prefix in (("test", "test", ""), ("validation", "val", "validation")):
        for row in read(e5 / "results" / prefix / "external_cohort.json"):
            key = row["id"]
            annotation = read(work / "chartqa" / folder / "annotations" / (key + ".json"))
            model = annotation["models"][0]
            axis, width = ("x", "w") if annotation["type"] == "v_bar" else ("y", "h")
            bars = model["bboxes"]
            order = sorted(range(len(bars)), key=lambda i: bars[i][axis] + bars[i][width] / 2)
            numbers = [quantity(model["y"][i]) for i in order]
            values = [v for v, unit in numbers]
            labels = [row["category"][i] for i in row["slot_to_table"]]
            if not (len(numbers) == len(labels) == 4 and len({u for v, u in numbers}) == 1):
                raise ValueError('Expected four bars and labels with a common unit')
            if not (row["orientation"] == annotation["type"] and key not in cohort):
                raise ValueError('Orientation mismatch or duplicate chart ID')
            slots = [values.index(max(values)), values.index(min(values))]
            gold = [labels[i] for i in slots]
            original = [row[t + "_category"] for t in TASKS]
            eligible = min(values) > 0 and all(values.count(f(values)) == 1 for f in (min, max))
            if gold != original or not eligible:
                edits.append({"id": key, "split": split, "eligible": eligible, "old": original,
                              "unit_aware": gold, "categories_in_image_order": labels,
                              "values_in_common_units": [str(v) for v in values], "unit": numbers[0][1]})
            cohort[key] = dict(split=split, folder=folder, sha=row["sha"], slots=slots, gold=gold,
                               original=original, eligible=eligible)
    if not ({r["id"] for r in edits} == {SIGNED, SUGAR}):
        raise ValueError('Unexpected reference correction inventory')
    if not ([k for k, v in cohort.items() if not v["eligible"]] == [SIGNED]):
        raise ValueError('Unexpected ineligible chart inventory')
    if not (set(legacy) == set(cohort) and len(cohort) == 97):
        raise ValueError('Legacy and reference cohorts must match at 97 charts')
    frozen = []
    corrected = []
    with (e5 / "results/fallback_predictions.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            key, task = r["id"], r["task"]
            t = TASKS.index(task)
            c = cohort[key]
            if not (r["split"] == c["split"] and r["gold"] == c["original"][t]):
                raise ValueError('Prediction split or original gold mismatch')
            called = int(r["called"] == "True")
            if not ((r["called"] in ("True", "False")) and (bool(called) == (not r["cpu"].strip()))):
                raise ValueError('Invalid blank-only routing flag')
            item = dict(id=key, split=c["split"], task=task, sha256=c["sha"], called=called,
                        ocr=r["cpu"], hybrid=r["qwen"] if called else r["cpu"], qwen=r["qwen"],
                        gold_slot=c["slots"][t], predicted_slot=legacy[key]["results"]["frozen"]["position"][t])
            for collection, gold in ((frozen, r["gold"]), (corrected, c["gold"][t])):
                if collection is corrected and not c["eligible"]:
                    continue
                record = {**item, "gold": gold}
                for m in METHODS:
                    record[m + "_correct"] = int(bool(normalize(record[m])) and normalize(record[m]) == normalize(gold))
                collection.append(record)
    old, total = score(frozen), score(corrected)
    if not ((old["correct"]["hybrid"], old["questions"]) == (185,194)):
        raise ValueError('Archived hybrid reference totals differ')
    if not ((total["charts"], total["questions"], total["calls"], total["charts_with_calls"]) == (96,192,14,8)):
        raise ValueError('Corrected cohort or routing totals differ')
    if not (list(total["correct"].values()) == [172,186,187] and list(total["both_correct"].values()) == [84,92,92]):
        raise ValueError('Corrected accuracy totals differ')
    residuals = [r for r in corrected if not r["hybrid_correct"]]
    if not (len(residuals) == 6 and len({r["id"] for r in residuals}) == 4):
        raise ValueError('Unexpected hybrid residual inventory')
    if not (all(r["gold_slot"] == r["predicted_slot"] and r["qwen_correct"] for r in residuals)):
        raise ValueError('Residual geometry or archived Qwen mismatch')
    choices = {key: opts for key, sha, opts in read(e5 / "protocol/qwen_input.json")["ext"]}
    keys = read(e6 / "results/training_ledger.json")["keys"]
    if not (len(keys) == len(set(keys))):
        raise ValueError('Duplicate training ledger keys')
    ix = {key: i for i, key in enumerate(keys)}
    retention = []
    all_retention = read(e6 / "data/retention_gold.json")
    if not (len(all_retention) == 120):
        raise ValueError('Expected 120 retention questions')
    with np.load(e6 / "results/training_logits_bf16.npz", allow_pickle=False) as data:
        for name in sorted(tag for tag in data.files if not tag.endswith("_budget")):
            z = (data[name].astype("uint32") << 16).view("float32")
            original_hits = current_hits = n = 0
            for row in all_retention:
                key, task = row["id"], row["task"]
                answer = choices[key][int(z[ix[key + "#" + task]].argmax())]
                original_hits += int(normalize(answer) == normalize(row["gold"]))
                if cohort[key]["eligible"]:
                    n += 1
                    current_hits += int(normalize(answer) == normalize(cohort[key]["gold"][TASKS.index(task)]))
            retention.append(dict(fit=name, previous_correct=original_hits, previous_n=120,
                                  corrected_correct=current_hits, corrected_n=n))
    if not (len(retention) == 21 and all((r["previous_correct"],r["corrected_correct"],r["corrected_n"]) == (117,113,118) for r in retention)):
        raise ValueError('Retention fit count or scores differ')
    report = {"reference": "G3 ChartQA unit-aware positive four-bar cohort v2", "archived_97": old,
              "corrected_96": total, "by_existing_split": {s: score([r for r in corrected if r["split"] == s])
                                                            for s in ("test","validation")},
              "reference_changes": edits, "unresolved_questions": len(residuals), "unresolved_charts": 4,
              "unresolved_with_correct_bar_and_correct_archived_qwen": len(residuals),
              "retention": {"fits_including_native": 21, "previous": [117,120], "corrected": [113,118]}}
    table(target / "predictions.csv", corrected)
    table(target / "hybrid_residuals.csv", residuals)
    table(target / "retention_by_fit.csv", retention)
    (target / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (target / "SHA256SUMS").write_text("".join(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + p.name + "\n"
                                                 for p in sorted(target.iterdir())), encoding="utf-8")
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=ROOT / "work")
    ap.add_argument("--out", type=Path, default=ROOT / "results/reference_v2")
    args = ap.parse_args()
    dest = args.out.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "built"
        stage.mkdir()
        total = build(args.work, stage)
        if dest.exists():
            if {p.name: p.read_bytes() for p in dest.iterdir()} != {p.name: p.read_bytes() for p in stage.iterdir()}:
                raise ValueError("Existing reference differs. Choose a fresh --out directory to compare versions.")
        else:
            stage.rename(dest)
    print("Reference verified:", total["correct"], "/", total["questions"], "fixed fallback calls:", total["calls"])


if __name__ == "__main__":
    main()
