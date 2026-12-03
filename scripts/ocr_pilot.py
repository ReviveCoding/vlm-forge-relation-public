"""An image-only OCR candidate on the previously examined 96-chart cohort; CPU only."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from reference_v2 import ROOT, normalize, table
from run_state import RunState, atomic_json

TASKS = ("max", "min")
POLICIES = ("archived_ocr", "candidate_ocr", "archived_hybrid", "candidate_hybrid")
CONFIDENCE = 85.0
REFERENCE_SHA256 = "9b54242d99c0908e5b4e6368dbbcc75210b53ed18464e31a2355345693f098ba"


def read_csv(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Frozen reference CSV checksum differs")
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"), newline="")))


def publish_predictions(path, rows):
    if len(rows) != 192:
        raise ValueError("Expected 192 questions before publication")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".predictions-", suffix=".csv",
                                     delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        # table flushes and closes successfully before the final name is exposed.
        table(staged, rows)
        # Same-filesystem link creation is atomic and refuses an existing name.
        os.link(staged, path)
    finally:
        staged.unlink()


def validate_reference(items):
    groups = defaultdict(list)
    split_by_id = {}
    split_by_sha = {}
    for row in items:
        split, key = row["split"], row["id"]
        if split not in ("test", "validation"):
            raise ValueError("Unknown chart split")
        if split_by_id.setdefault(key, split) != split or split_by_sha.setdefault(row["sha256"], split) != split:
            raise ValueError("Chart ID or PNG occurs in multiple splits")
        called = not row["ocr"].strip()
        if row["called"] != str(int(called)) or row["hybrid"] != (row["qwen"] if called else row["ocr"]):
            raise ValueError("Reference row violates frozen blank-only routing")
        groups[(split, key)].append(row)
    if not (len(items) == 192 and len(groups) == 96):
        raise ValueError('Expected 96 charts and 192 questions')
    if not (sum(int(r["called"]) for r in items) == 14):
        raise ValueError('Expected exactly 14 fixed routed questions')
    for pair in groups.values():
        if not (sorted(r["task"] for r in pair) == sorted(TASKS)):
            raise ValueError('Expected one max and one min question per chart')
    return groups


def plan(root):
    work = Path(os.environ.get("G3_ASSET_ROOT",root)) / "work"
    groups = validate_reference(read_csv(work.parent / "results/reference_v2/predictions.csv"))
    cases = []
    for (split, key), pair in groups.items():
        folder = {"test": "test", "validation": "val"}[split]
        path = work / "chartqa" / folder / "png" / (key + ".png")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not (all(digest == row["sha256"] for row in pair)):
            raise ValueError(f"Image hash differs for {key}")
        cases.append((path, pair))
    check = subprocess.run([os.environ.get("G3_OCR_EXECUTABLE","tesseract"), "--version"], check=True, capture_output=True, text=True)
    version = check.stdout.splitlines()[:2]
    tessdata = Path(os.environ["TESSDATA_PREFIX"])
    model_hash = hashlib.sha256((tessdata / "eng.traineddata").read_bytes()).hexdigest()
    frozen_hash = json.loads((work / "reference/G3_E6/results/live.json").read_text())["english_model_sha"]
    if not (model_hash == frozen_hash):
        raise ValueError("OCR English data differs")
    return cases, version, model_hash


def prepare_line(crop):
    # Both passes see the same axis label. PSM 7 treats it as a
    # single line; PSM 6 permits multiple lines. A white margin preserves edge glyphs.
    gray = ImageOps.autocontrast(crop.convert("L"), cutoff=0)
    ink = gray.point(lambda x: 255 if x < 190 else 0).getbbox()
    if not ink:
        return None
    gray = gray.crop(ink)
    height = max(1, gray.height)
    scale = min(5, max(1, 70 / height))
    gray = gray.resize((max(1, round(gray.width * scale)), max(1, round(height * scale))), Image.Resampling.LANCZOS)
    gray = ImageOps.expand(gray, border=16, fill=255)
    buf = io.BytesIO()
    gray.save(buf, format="PNG")
    return buf.getvalue()


def read_prepared(payload, mode):
    if payload is None:
        return "", 0.0
    run = subprocess.run([os.environ.get("G3_OCR_EXECUTABLE", "tesseract"), "stdin", "stdout", "-l", "eng", "--psm", str(mode), "tsv"],
                         input=payload, capture_output=True, check=True, timeout=30)
    reader = csv.DictReader(io.StringIO(run.stdout.decode("utf-8")), delimiter="\t")
    required = {"level", "text", "conf"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Malformed OCR TSV header")
    records = list(reader)
    if any(None in row or any(row[key] is None for key in required) for row in records):
        raise ValueError("Malformed OCR TSV row")
    words = [r for r in records if r["level"] == "5" and r["text"].strip()]
    n = sum(len(r["text"].strip()) for r in words)
    if not n:
        return "", 0.0
    return " ".join(r["text"].strip() for r in words), sum(float(r["conf"]) * len(r["text"].strip()) for r in words) / n


def read_line(crop, mode):
    return read_prepared(prepare_line(crop), mode)


def consensus_reason(a, ca, b, cb):
    first, second = normalize(a), normalize(b)
    if not first and not second:
        return "no_text"
    if first != second:
        return "disagreement"
    if len(first) < 2:
        return "too_short"
    return "accepted" if min(ca, cb) >= CONFIDENCE else "low_confidence"


def candidates(path, geometry, regions, label_crops, first_block):
    with Image.open(path) as image:
        image = image.convert("RGB")
        orientation, boxes = regions(image)
        if not boxes:
            return {task: ("", -1, "", 0, "", 0, "no_bars") for task in TASKS}
        lengths = geometry(boxes, orientation).tolist()
        crops = label_crops(image, boxes, orientation)
        output = {}
        for task, extreme in zip(TASKS, (max(lengths), min(lengths))):
            if lengths.count(extreme) != 1:
                output[task] = ("", -1, "", 0, "", 0, "length_tie")
                continue
            idx = lengths.index(extreme)
            crop = first_block(crops[idx]) if orientation == "v_bar" else crops[idx]
            a, ca = read_line(crop, 7)
            b, cb = read_line(crop, 6)
            reason = consensus_reason(a, ca, b, cb)
            output[task] = (a if reason == "accepted" else "", idx, a, ca, b, cb, reason)
        return output


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["id"]].append(row)
    def correct(row, key):
        return bool(normalize(row[key])) and normalize(row[key]) == normalize(row["gold"])
    report = {"questions": len(rows), "charts": len(groups), "fixed_qwen_calls": sum(r["called"] for r in rows)}
    for policy in POLICIES:
        report[policy] = {"questions_correct": sum(correct(r,policy) for r in rows),
                          "charts_both_correct": sum(all(correct(r,policy) for r in pair) for pair in groups.values())}
    for name in ("ocr", "hybrid"):
        old, new = "archived_" + name, "candidate_" + name
        report[name + "_paired_changes"] = {
            "repairs": sum(not correct(r,old) and correct(r,new) for r in rows),
            "regressions": sum(correct(r,old) and not correct(r,new) for r in rows),
            "charts_repaired": sum(not all(correct(r,old) for r in pair) and all(correct(r,new) for r in pair)
                                   for pair in groups.values()),
            "charts_regressed": sum(all(correct(r,old) for r in pair) and not all(correct(r,new) for r in pair)
                                    for pair in groups.values())}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Validate cohort, images, OCR executable and English data.")
    group.add_argument("--run", metavar="NAME", help="Run into a new results/e7/NAME directory.")
    args = parser.parse_args()
    root = args.root.resolve()
    cases, version, model = plan(root)
    frozen = Path(os.environ.get("G3_ASSET_ROOT",root)) / "work/reference/G3_E6/code/frozen"
    sys.path.insert(0, str(frozen))
    from reader import geometry, regions, label_crops
    from ocr_repair import first_block
    if args.check:
        print("Ready: 96 image hashes, 192 reference rows, 14 fixed calls, frozen reader imports,", version[0], model)
        return
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.run):
        parser.error("Use a new plain directory name.")
    parent = root / "results/e7"
    parent.mkdir(exist_ok=True, parents=True)
    destination = parent / args.run
    if destination.exists():
        raise FileExistsError(destination)
    destination.mkdir()
    case_dir = destination / "cases"
    case_dir.mkdir()
    protocol = {"protocol": "G3 E7 exploratory OCR pilot v1", "confidence_threshold": CONFIDENCE,
                "tesseract": version, "english_model_sha256": model,
                "reference_sha256": REFERENCE_SHA256,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic_json(destination / "protocol.json", protocol)
    state = RunState(destination / "run_state.json", [pair[0]["split"] + "/" + pair[0]["id"] for _, pair in cases])
    with state.running():
        rows = []
        for index, (path, pair) in enumerate(cases):
            with state.case(pair[0]["split"] + "/" + pair[0]["id"]):
                case_rows = []
                outputs = candidates(path, geometry, regions, label_crops, first_block)
                # Reference text is consulted only below, after image-only candidate generation.
                for record in pair:
                    candidate, idx, a, ca, b, cb, reason = outputs[record["task"]]
                    old = record["ocr"]
                    new = candidate or old
                    called = int(record["called"])
                    case_rows.append(dict(id=record["id"], split=record["split"], task=record["task"],
                                     gold=record["gold"], called=called, archived_ocr=old, candidate_ocr=new,
                                     archived_hybrid=record["hybrid"], candidate_hybrid=record["qwen"] if called else new,
                                     slot=idx, psm7=a, conf7=round(ca,3), psm6=b, conf6=round(cb,3),
                                     candidate_accepted=int(bool(candidate)), candidate_reason=reason))
                atomic_json(case_dir / f"{index:03d}.json", case_rows)
                rows.extend(case_rows)
        report = {**protocol,
                  "all": summarize(rows), "existing_splits": {k: summarize([r for r in rows if r["split"] == k])
                                                             for k in ("test","validation")}}
        publish_predictions(destination / "predictions.csv", rows)
        atomic_json(destination / "summary.json", report)
        state.finish()
    print(destination)


if __name__ == "__main__":
    main()
