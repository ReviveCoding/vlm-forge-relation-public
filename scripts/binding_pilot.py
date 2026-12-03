"""Frozen native Qwen3-VL geometry/label binding probe. Never used for model fitting."""
import argparse
import fcntl
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from PIL import Image, ImageDraw

from run_state import RunState, atomic_json
from study.core import file_hash as digest

ROOT = Path(__file__).resolve().parents[1]
LETTERS = "ABCD"
GLYPHS = [
    ("01110","10001","10001","11111","10001","10001","10001"),
    ("11110","10001","10001","11110","10001","10001","11110"),
    ("01111","10000","10000","10000","10000","10000","01111"),
    ("11110","10001","10001","10001","10001","10001","11110"),
]
ORDERED_SLOTS = tuple(itertools.permutations(range(4), 2))
PERMUTATIONS = tuple(itertools.permutations(range(4)))
COLORS = ("#32738a","#517db0","#429075","#ac6854")
PREVIOUS_BINDING_SCRIPT = "478fa91bf538ad17100ae273ad14c3fdf4557b7e7fd185e549835e59eb7eeeea"
PASS2_BINDING_SCRIPT = "4c28c471929a7a26e3d6399d441f13c9c546bfabdca390468d2381d9cb550ae3"
BINDING_PROTOCOL = "G3 E7 untrained native binding probe"


def cases(families):
    for family in range(families):
        high, low = ORDERED_SLOTS[family]
        mid = [s for s in range(4) if s not in (high,low)]
        if family % 2:
            mid.reverse()
        for gap_name, gap in (("near",2),("far",20)):
            values = [0] * 4
            values[low] = 108 + family
            values[high] = 233 - family
            values[mid[0]] = values[low] + gap
            values[mid[1]] = values[high] - gap
            for style in ("upright","slanted"):
                for perm in PERMUTATIONS:
                    code = "".join(LETTERS[i] for i in perm)
                    yield dict(id=f"f{family:02d}_{gap_name}_{style}_{code}", family=family, gap=gap_name,
                               style=style, mapping=perm, values=values, slots=[high,low])


def render(case):
    image = Image.new("RGB",(352,352),"white")
    draw = ImageDraw.Draw(image)
    draw.line((10,307,342,307), fill="#414141", width=2)
    for pos, (value, letter) in enumerate(zip(case["values"],case["mapping"])):
        x = 44 + 88 * pos
        width = 44 + (7 * (pos + case["family"]) % 17)
        draw.rectangle((x - width//2,306-value,x+(width-1)//2,305),fill=COLORS[(pos+case["family"])%4])
        for yy, line in enumerate(GLYPHS[letter]):
            for xx, bit in enumerate(line):
                if bit == "1":
                    left = x - 8 + 3*xx + (yy//4 if case["style"] == "slanted" else 0)
                    top = 323 + 3*yy
                    draw.rectangle((left,top,left+2,top+2),fill="#171717")
    return image


def decode(logits):
    if not isinstance(logits, (list, tuple)) or len(logits) != 2 or any(
        not isinstance(row, (list, tuple)) or len(row) != 4 or any(
            type(value) not in (int, float) or not math.isfinite(value) for value in row)
        for row in logits
    ):
        raise ValueError("Expected exactly two rows of four finite numeric scores")
    raw = [max(range(4), key=row.__getitem__) for row in logits]
    if raw[0] != raw[1]:
        return raw, raw
    best = max(ORDERED_SLOTS, key=lambda ij: logits[0][ij[0]] + logits[1][ij[1]])
    return raw, list(best)


def validate_checkpoint(row, case):
    if not isinstance(row, dict):
        raise ValueError("Expected a checkpoint object")
    for key, value in case.items():
        expected = list(value) if isinstance(value, tuple) else value
        if json.dumps(row.get(key), allow_nan=False) != json.dumps(expected, allow_nan=False):
            raise ValueError(f"Checkpoint {case['id']} differs in {key}")
    expected_hash = hashlib.sha256(render(case).tobytes()).hexdigest()
    if row.get("rgb_sha256") != expected_hash:
        raise ValueError(f"Checkpoint {case['id']} differs in rendered RGB identity")
    decode(row.get("logits"))


def summarize(rows):
    totals = defaultdict(Counter)
    for row in rows:
        wanted = [row["mapping"][slot] for slot in row["slots"]]
        raw, distinct = decode(row["logits"])
        for name, prediction in (("independent",raw),("distinct",distinct)):
            for split in ("overall","family_"+str(row["family"]),row["gap"]+"_"+row["style"]):
                cell = totals[split + "/" + name]
                cell["charts"] += 1
                cell["questions_correct"] += sum(p==g for p,g in zip(prediction,wanted))
                cell["charts_both_correct"] += int(prediction == wanted)
                cell["answers_matching_spatial_slot_index"] += sum(p==s for p,s in zip(prediction,row["slots"]))
    return dict(sorted(totals.items()))


def guard():
    info = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free,temperature.gpu",
                                    "--format=csv,noheader,nounits"], text=True).strip().splitlines()[0]
    return tuple(map(int, info.split(",")))


def verified_manifest(weights, pinned):
    manifest = (weights / "source_manifest.json").read_bytes()
    entries = json.loads(manifest)
    if not entries or entries != json.loads(pinned.read_bytes()):
        raise ValueError("Student manifest differs from the pinned reference")
    names = {entry["rfilename"] for entry in entries}
    extra = {p.name for p in weights.iterdir()} - names - {"source_manifest.json"}
    if extra:
        raise ValueError(f"Unlisted files in student model directory: {sorted(extra)}")
    for entry in entries:
        name = entry["rfilename"]
        if name.startswith(".") or name.endswith(".md"):
            continue
        path = weights / name
        size = entry["size"]
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing or incorrect student asset: {name}")
        if entry.get("lfs"):
            actual, expected = digest(path), entry["lfs"]["sha256"]
        else:
            # Small Hugging Face files use Git blob identities in this manifest.
            actual = hashlib.sha1(f"blob {size}\0".encode() + path.read_bytes()).hexdigest()
            expected = entry["blobId"]
        if actual != expected:
            raise ValueError(f"Student asset checksum differs: {name}")
    return hashlib.sha256(manifest).hexdigest()


def inference_runtime():
    packages = ("torch", "torchvision", "transformers", "accelerate", "tokenizers",
                "huggingface-hub", "safetensors", "numpy", "pillow")
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"],
        text=True, timeout=15).splitlines()
    return {"python": sys.version, "packages": {p: version(p) for p in packages},
            "devices": devices, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}


def finalize_published(dest, inventory, diagnostic):
    rows = []
    for case in inventory:
        row = json.loads((dest / "cases" / (case["id"] + ".json")).read_text())
        validate_checkpoint(row, case)
        rows.append(row)
    published = json.loads((dest / "summary.json").read_text())
    if json.dumps(published, sort_keys=True) != json.dumps(summarize(rows), sort_keys=True):
        raise ValueError("Published summary differs from case checkpoints")
    expected = {"charts": len(rows), "questions": 2 * len(rows)}
    counts = {name: expected if name == "completed" else {"charts": 0, "questions": 0}
              for name in ("completed", "failed", "deferred", "pending")}
    if (diagnostic.get("kind") != "pilot_diagnostics_v1" or diagnostic.get("expected") != expected
            or diagnostic.get("counts") != counts or diagnostic.get("cases") !=
            [{"id": case["id"], "state": "completed"} for case in inventory]):
        raise ValueError("Incomplete diagnostics differ from published case inventory")
    atomic_json(dest / "run_state.json", {**diagnostic, "status": "complete", "run_error": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--run",metavar="NAME")
    parser.add_argument("--families",type=int,choices=(1,12),default=1)
    args = parser.parse_args()
    inventory = list(cases(args.families))
    if not (len(inventory) == 96 * args.families and len({r["id"] for r in inventory}) == len(inventory)):
        raise ValueError('Unexpected binding inventory size or duplicate case IDs')
    for family in range(args.families):
        cells = Counter((r["gap"],r["style"]) for r in inventory if r["family"] == family)
        if not (len(cells) == 4 and set(cells.values()) == {24}):
            raise ValueError('Expected 24 permutations per gap/style cell')
    if args.families == 12:
        if not ({tuple(r["slots"]) for r in inventory} == set(ORDERED_SLOTS)):
            raise ValueError('Incomplete ordered slot coverage')
    sample = render(inventory[0])
    if not (sample.size == (352,352)):
        raise ValueError('Unexpected rendered image size')
    if not (decode([[1,0,0,0],[3,2.5,0,0]]) == ([0,0],[0,1])):
        raise ValueError('Unexpected distinct decoder result')
    if args.check:
        print(f"Design verified: {len(inventory)} images, {len(inventory)*2} questions; 24 label orders per gap/style cell.")
        return
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", args.run):
        parser.error("Use a plain run directory name.")
    dest = ROOT/"results/e7"/args.run
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        published = (dest/"summary.json").exists()
        if published:
            diagnostic_path = dest/"run_state.json"
            diagnostic = json.loads(diagnostic_path.read_text()) if diagnostic_path.is_file() else {}
            if diagnostic.get("status") != "incomplete" or not (dest/"protocol.json").is_file():
                raise FileExistsError("Completed or unrecognized run; choose a fresh name.")
            # Only finish publication. No logits will be generated or combined.
            stored = json.loads((dest/"protocol.json").read_text())
            if (stored.get("protocol") != BINDING_PROTOCOL or stored.get("families") != args.families
                    or stored.get("script_sha256") not in (digest(Path(__file__)), PREVIOUS_BINDING_SCRIPT, PASS2_BINDING_SCRIPT)):
                raise ValueError("Unrecognized published binding protocol")
            finalize_published(dest, inventory, diagnostic)
            print(dest/"summary.json")
            return
        case_dir = dest/"cases"
        case_dir.mkdir(exist_ok=True)
        config_file = dest/"protocol.json"
        asset_root = Path(os.environ.get("G3_ASSET_ROOT", ROOT))
        source = asset_root/"work/reference/G3_E6/data/training.json"
        training = json.loads(source.read_text())
        weights = asset_root/"work/models/student"
        config = dict(protocol=BINDING_PROTOCOL,families=args.families,revision=training["revision"],
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),max_prompt=training["prompt"],
                      weights_manifest_sha256=verified_manifest(weights, source.parent/"training_source/weight_manifest.json"),
                      inference_runtime=inference_runtime())
        if config_file.exists():
            if json.loads(config_file.read_text()) != config:
                raise ValueError("Different protocol in this run; choose a fresh name.")
        elif list(case_dir.iterdir()) or any(q.name not in (".lock","cases") for q in dest.iterdir()):
            raise ValueError("Run directory belongs to another experiment.")
        else:
            atomic_json(config_file,config)
        state = RunState(dest/"run_state.json", [c["id"] for c in inventory])
        with state.running():
            pending = []
            for case in inventory:
                path = case_dir/(case["id"]+".json")
                if path.exists():
                    with state.case(case["id"]):
                        validate_checkpoint(json.loads(path.read_text()), case)
                else:
                    pending.append(case)
            if pending:
                free_mib, temp_c = guard()
                if free_mib < 6000 or temp_c >= 84:
                    state.defer_pending("GPU admission threshold")
                    raise RuntimeError(f"GPU busy or warm ({free_mib} MiB free, {temp_c} C). Resume later with the same run name.")
                import torch
                from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
                torch.set_num_threads(2)
                processor = AutoProcessor.from_pretrained(weights, local_files_only=True)
                processor.tokenizer.padding_side = "left"
                tokens = [processor.tokenizer.encode(k, add_special_tokens=False)[0] for k in LETTERS]
                if not (tokens == [32,33,34,35]):
                    raise ValueError('Unexpected letter token IDs')
                model = Qwen3VLForConditionalGeneration.from_pretrained(weights, local_files_only=True, dtype=torch.bfloat16,
                    attn_implementation="sdpa",device_map={"":"cuda"}).eval()
                prompts = (training["prompt"],training["prompt"].replace("tallest","shortest"))
                if not (prompts[0] != prompts[1]):
                    raise ValueError('Maximum and minimum prompts must differ')
                for index, case in enumerate(pending):
                    if index % 8 == 0:
                        free_mib, temp_c = guard()
                        if free_mib < 650 or temp_c >= 84:
                            state.defer_pending("GPU resource threshold")
                            raise RuntimeError("GPU resource threshold reached. Resume with the same command.")
                    with state.case(case["id"]):
                        image = render(case)
                        logits = []
                        for prompt in prompts:
                            msg = [{"role":"user","content":[{"type":"image"},{"type":"text","text":prompt}]}]
                            text = processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
                            batch = processor(text=[text],images=[image],return_tensors="pt").to("cuda")
                            with torch.inference_mode():
                                scores = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1,tokens].float().cpu().tolist()
                            logits.append(scores)
                        decode(logits)
                        atomic_json(case_dir/(case["id"]+".json"),{**case,"rgb_sha256":hashlib.sha256(image.tobytes()).hexdigest(),"logits":logits})
            rows = []
            for case in inventory:
                with state.case(case["id"]):
                    row = json.loads((case_dir/(case["id"]+".json")).read_text())
                    validate_checkpoint(row, case)
                    rows.append(row)
            atomic_json(dest/"summary.json",summarize(rows))
            state.finish()
        print(dest/"summary.json")


if __name__ == "__main__":
    main()
