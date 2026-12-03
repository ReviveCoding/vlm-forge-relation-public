"""I/O boundaries for explicitly selected study executions."""

from pathlib import Path
import hashlib
import importlib.util
import os
import subprocess
import sys
from types import SimpleNamespace

from .core import file_hash, read, require, normalized
from .statistics import Costs


class ImageIdentityError(ValueError):
    """The selected image differs from its registered bytes or decoded pixels."""


def image_file(row):
    from PIL import Image

    path = Path(row["image"])
    from io import BytesIO

    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != row["image_sha"]:
        raise ImageIdentityError("image digest mismatch")
    with Image.open(BytesIO(payload)) as image:
        rgb = image.convert("RGB")
    if row.get("pixel_sha"):
        from .render import pixel_hash

        if pixel_hash(rgb) != row["pixel_sha"]:
            raise ImageIdentityError("decoded RGB digest mismatch")
    return rgb


def collect_source(spec, directory):
    from urllib.parse import urlparse

    url = spec["url"]

    def official(value):
        parsed = urlparse(value)
        return parsed.scheme == "https" and parsed.hostname in spec["publisher_hosts"]

    require(official(url) and spec.get("revision"), "unregistered publisher or revision")
    path = directory / (spec["original_sha"] + ".source")
    require(
        len(spec["original_sha"]) == 64 and all(c in "0123456789abcdef" for c in spec["original_sha"]),
        "invalid digest",
    )
    if not path.exists():
        import tempfile
        from urllib.request import HTTPRedirectHandler, build_opener

        class OfficialRedirect(HTTPRedirectHandler):
            def redirect_request(self, req, fp, code, msg, headers, newurl):
                require(official(newurl), "redirect outside publisher")
                return super().redirect_request(req, fp, code, msg, headers, newurl)

        with build_opener(OfficialRedirect()).open(url, timeout=30) as stream:
            data = stream.read(32 * 1024 * 1024 + 1)
        require(
            len(data) <= 32 * 1024 * 1024 and hashlib.sha256(data).hexdigest() == spec["original_sha"],
            "publisher content changed",
        )
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, path)
    require(file_hash(path) == spec["original_sha"], "cached original changed")
    return str(path)


class Reader:
    """Use the released image-only functions under their original import names."""

    def __init__(self, assets, exe, costs=None):
        self.costs = costs or Costs()
        code = Path(assets) / "work/reference/G3_E6/code"
        self.release_digest = {
            str(p.relative_to(code)): file_hash(p)
            for p in [
                code / "read_charts.py",
                *(code / "frozen" / f for f in ("reader.py", "ocr_repair.py", "core.py")),
            ]
        }
        spec = importlib.util.spec_from_file_location("g3_publisher_reader", code / "read_charts.py")
        module = importlib.util.module_from_spec(spec)
        # Released modules import each other by their historical top-level names.
        # Keep each arm's OCR cache, exception monitor and counters independent.
        names = ("reader", "core", "ocr_repair")
        previous = {name: sys.modules.pop(name) for name in names if name in sys.modules}
        old_path = list(sys.path)
        try:
            spec.loader.exec_module(module)
            repair = sys.modules["ocr_repair"]
        finally:
            sys.path[:] = old_path
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(previous)
        self.module = module
        from ocr_pilot import prepare_line, read_prepared

        self.prepare = prepare_line
        self.read = read_prepared
        os.environ["G3_OCR_EXECUTABLE"] = str(exe)

        def invoke(command, **kwargs):
            with self.costs.stage("ocr_subprocess"):
                try:
                    return subprocess.run([str(exe), *command[1:]], **kwargs)
                except subprocess.SubprocessError as exc:
                    raise OSError(type(exc).__name__) from exc

        proxy = SimpleNamespace(
            run=invoke,
            PIPE=subprocess.PIPE,
            DEVNULL=subprocess.DEVNULL,
            TimeoutExpired=subprocess.TimeoutExpired,
            CalledProcessError=subprocess.CalledProcessError,
        )
        for part in (module, module.reader, repair):
            part.subprocess = proxy

    def regions(self, image):
        self.module.reader.OCR.clear()
        return self.module.regions(image)

    def alternate(self, image):
        return self.module.alternate(image)

    def endpoints(self, image, boxes, vertical):
        # Integrate colored-pixel coverage along the central third of each bar.
        # Equal rasterized coverage cannot identify the order within a tie.
        import numpy as np

        arr = np.asarray(image.convert("RGB"), dtype=float)
        result = []
        for x, y, X, Y in boxes:
            patch = (
                arr[max(0, y - 1) : Y + 1, x + (X - x) // 3 : max(x + (X - x) // 3 + 1, X - (X - x) // 3)]
                if vertical
                else arr[
                    y + (Y - y) // 3 : max(y + (Y - y) // 3 + 1, Y - (Y - y) // 3), max(0, x - 1) : X + 1
                ]
            )
            if not patch.size:
                return None
            chroma = np.ptp(patch, axis=2)
            solid = np.quantile(chroma, 0.8)
            if solid < 38:
                return None
            coverage = np.clip(chroma / solid, 0.0, 1.0)
            result.append(float(np.median(coverage.sum(axis=0 if vertical else 1))))
        return result

    def word_regions(self, image):
        return [tuple(w[:4]) for w in self.module.word_boxes(image) if w[5] >= 65 and normalized(w[4])]

    def numeric(self, image, boxes, vertical):
        return self.module.adjacent(self.module.word_boxes(image), boxes, vertical, image)[1]

    def frozen(self, crop, vertical):
        if not vertical:
            text = self.module.read_name(crop, False)
            return text, text
        clipped = self.module.first_block(crop)
        first = self.module.scan(clipped, 0)
        choices = [first]
        if first[1] < 78 or len(normalized(first[0])) < 2:
            choices.extend(self.module.scan(clipped, a) for a in (-45, 45, -90, 90))
        return first[0], max(choices, key=lambda v: v[1])[0]

    def reread(self, crop, vertical, shared):
        crop = self.module.first_block(crop) if vertical else crop
        p = self.prepare(crop)
        with self.costs.stage("ocr_subprocess"):
            a, ca = self.read(p, 7)
        with self.costs.stage("ocr_subprocess"):
            b, cb = self.read(p if shared else self.prepare(crop), 6)
        return a, ca, b, cb

    def suffix(self, crop):
        part = crop.crop((crop.width // 2, 0, crop.width, crop.height))
        a, ca, b, cb = self.reread(part, False, True)
        return a if normalized(a) == normalized(b) and min(ca, cb) >= 85 else ""


def device_status(spec):
    # A queue reader is mandatory at execution time, including single-user machines.
    from datetime import datetime, timezone

    queue = read(spec["queue_receipt"])
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(queue["observed_at"])).total_seconds()
    require(
        0 <= age <= spec.get("queue_ttl_seconds", 300) and queue["available"] and not queue["jobs"],
        "shared queue unavailable",
    )

    def query(flag, fields):
        return subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                str(spec["device"]),
                f"--query-{flag}={fields}",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        ).strip()

    require(not query("compute-apps", "pid"), "device has active compute processes")
    uuid, name, temp, watts, free = query("gpu", "uuid,name,temperature.gpu,power.draw,memory.free").split(
        ", "
    )
    require(
        int(temp) < spec["max_temperature"]
        and int(free) >= spec["min_free_mib"]
        and float(watts) <= spec["max_idle_watts"],
        "device admission failed",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == uuid, "set CUDA_VISIBLE_DEVICES to the admitted device UUID"
    )
    return dict(
        uuid=uuid,
        name=name,
        temperature=int(temp),
        watts=float(watts),
        free_mib=int(free),
        queue_observed=queue["observed_at"],
    )


def student_spec(asset, config):
    return dict(
        config,
        release_manifest=str(Path(asset) / "work/reference/G3_E6/data/training_source/weight_manifest.json"),
    )


class Qwen:
    def __init__(self, model_spec, costs=None):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        from binding_pilot import verified_manifest

        self.costs = costs or Costs()
        model, processor = (Path(model_spec[k]) for k in ("model", "processor"))
        canonical = read(model_spec["release_manifest"])
        require(
            canonical
            and all(read(model_spec[k]) == canonical for k in ("model_manifest", "processor_manifest")),
            "student/processor manifest differs from the released 2B reference",
        )
        self.model_digest = verified_manifest(model, Path(model_spec["model_manifest"]))
        self.processor_digest = verified_manifest(processor, Path(model_spec["processor_manifest"]))
        require(
            self.model_digest == model_spec["model_digest"]
            and self.processor_digest == model_spec["processor_digest"],
            "model/processor pins differ",
        )
        self.processor = AutoProcessor.from_pretrained(processor, local_files_only=True)
        self.processor.tokenizer.padding_side = "left"
        require(
            [self.processor.tokenizer.encode(c, add_special_tokens=False) for c in "ABCD"]
            == [[32], [33], [34], [35]],
            "letter vocabulary mismatch",
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model,
            local_files_only=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": "cuda"},
        ).eval()
        self.torch = torch
        from functools import wraps

        def instrument(module, stage):
            original = module.forward

            @wraps(original)
            def measured(*args, **kwargs):
                with self.costs.stage(stage) as event:
                    value = original(*args, **kwargs)
                    torch.cuda.synchronize()
                    event["peak_memory"] = torch.cuda.max_memory_allocated()
                    return value

            module.forward = measured

        instrument(self.model, "forward")
        instrument(self.model.model.visual, "vision_encode")

    def batch(self, image, prompts):
        from .questions import resolve

        prompts = [resolve(value) for value in prompts]
        with self.costs.stage("encode"):
            texts = [
                self.processor.apply_chat_template(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": s}]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for s in prompts
            ]
            return self.processor(
                text=texts, images=[image] * len(texts), padding=True, return_tensors="pt"
            ).to("cuda")

    def scores(self, image, prompts, features=False):
        batch = self.batch(image, prompts)
        with self.costs.stage("letter_scores", questions=len(prompts)) as e:
            out = self.model(**batch, use_cache=False, logits_to_keep=1, output_hidden_states=features)
            self.torch.cuda.synchronize()
            e["peak_memory"] = self.torch.cuda.max_memory_allocated()
        return out.logits[:, -1, 32:36].float(), out.hidden_states[-1][:, -1].float() if features else None

    def generate(self, image, prompts, tokens):
        b = self.batch(image, prompts)
        with self.torch.inference_mode(), self.costs.stage("generate", questions=len(prompts)) as e:
            out = self.model.generate(**b, do_sample=False, max_new_tokens=tokens)
            suffix = out[:, b.input_ids.shape[1] :]
            e["tokens"] = sum(int(s.ne(self.processor.tokenizer.pad_token_id).sum()) for s in suffix)
            e["peak_memory"] = self.torch.cuda.max_memory_allocated()
            return [s.strip() for s in self.processor.batch_decode(suffix, skip_special_tokens=True)]

    def predict(self, row, identity):
        return self.predict_answers(row, identity)[identity["prompt"]]

    def predict_answers(self, row, identity):
        require(
            identity["model"] == self.model_digest and identity["processor"] == self.processor_digest,
            "context model mismatch",
        )
        require(
            identity["decode"]["method"] == "greedy" and identity["batch"] in ("single", "both"),
            "unsupported decoding context",
        )
        with self.costs.stage("image_decode"):
            image = image_file(row)
        if identity["zoom"] != "full":
            require(identity["zoom"] == "crop" and row.get("bounds"), "missing zoom crop")
            image = image.crop(row["bounds"])
        prompts = [identity["prompt"]]
        if identity["batch"] == "both":
            prompts = [*identity["batch_prompts"]]
        require(len(set(prompts)) == len(prompts), "max/min prompts must differ")
        return dict(
            zip(prompts, self.generate(image, prompts, identity["decode"]["max_new_tokens"]), strict=True)
        )


def collect_teacher(asset, dest, model, manifest):
    """Stage the reviewed legacy collector against the independently selected checkout and assets."""
    import shutil, tempfile
    from staged_release import apply_patch, SCRIPTS
    from binding_pilot import verified_manifest
    from .teacher import legacy_handoff

    expected = Path(asset) / "work/reference/G3_E3_E4_Reproducible_Evidence/evidence/source_manifest.json"
    require(read(manifest) == read(expected), "teacher manifest differs from the released 4B reference")
    verified_manifest(model, manifest)
    kit = asset / "reference_kit"
    dest.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        for f in ("gpu.py", "reproduce.py"):
            shutil.copyfile(kit / f, stage / f)
        for change in ("drivers", "handoff"):
            apply_patch(stage, change)
        # Fresh interpreter isolates the release's imports from the study and its read-only source.
        program = (
            "from pathlib import Path; import sys; from study.collector import run_collection; "
            "run_collection(*map(Path,sys.argv[1:]))"
        )
        env = dict(
            os.environ,
            G3_ORIGINAL_KIT=str(kit),
            PYTHONPATH=os.pathsep.join([str(SCRIPTS), os.environ.get("PYTHONPATH", "")]),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONOPTIMIZE="0",
        )
        subprocess.run(
            [sys.executable, "-B", "-c", program, str(asset / "work/reference"), str(dest), str(model)],
            cwd=stage,
            env=env,
            check=True,
        )
    verified = legacy_handoff(asset / "work/reference", dest, create=True)
    from release_accounting import summarize_journal

    return dict(
        collection=str(dest),
        counts=verified["counts"],
        files={
            str(p.relative_to(dest)): file_hash(p)
            for p in dest.rglob("*")
            if p.is_file() and p.suffix in (".jsonl", ".json")
        },
        receipts={
            str(p.relative_to(dest)): summarize_journal(p) for p in dest.rglob("teacher_attempts.jsonl")
        },
    )


def measured_admission(spec, clock=None, wait=None):
    import time

    clock = clock or time.monotonic
    wait = wait or time.sleep
    deadline = clock() + spec.get("max_queue_wait_seconds", 0)
    while True:
        try:
            return device_status(spec)
        except ValueError:
            remaining = deadline - clock()
            if remaining <= 0:
                raise
            wait(min(remaining, 10))
